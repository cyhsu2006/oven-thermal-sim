"""
3D 熱傳求解器
顯式有限差分法（Explicit FDM）+ Upwind 對流 + 中央差分擴散
支援 CuPy GPU 加速，自動 fallback 到 NumPy
熱源核預計算，加速時間推進
"""

import numpy as np

try:
    import cupy as cp
    HAS_GPU = True
    print("✓ CuPy 可用，使用 GPU 加速")
except ImportError:
    cp = np
    HAS_GPU = False
    print("⚠ CuPy 不可用，使用 CPU (NumPy)")


def _xp():
    return cp if HAS_GPU else np


def _to_gpu(arr):
    return cp.array(arr) if HAS_GPU else arr


class ThermalSolver:
    def __init__(self, config):
        from src.physics import gaussian_jet_velocity
        oven = config['oven']
        self.dx_mm = oven['grid_spacing']
        self.dx = self.dx_mm / 1000.0    # m
        sz = oven['size']
        self.nx = int(sz[0] / self.dx_mm)
        self.ny = int(sz[1] / self.dx_mm)
        self.nz = int(sz[2] / self.dx_mm)
        self.shape = (self.nx, self.ny, self.nz)
        self.T_amb = float(oven['ambient_temp'])
        self.h_wall = float(oven['wall_temp_loss'])
        self.config = config
        xp = _xp()

        # 溫度場
        self.T = xp.full(self.shape, self.T_amb, dtype=np.float32)

        # 網格座標（mm，用於速度場）
        x = np.arange(self.nx) * self.dx_mm
        y = np.arange(self.ny) * self.dx_mm
        z = np.arange(self.nz) * self.dx_mm
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

        # ── 速度場（一次性計算）───────────────────────────────────────────
        Ux = np.zeros(self.shape, dtype=np.float32)
        Uy = np.zeros(self.shape, dtype=np.float32)
        Uz = np.zeros(self.shape, dtype=np.float32)
        for fan in config['fans']:
            ux, uy, uz = gaussian_jet_velocity(X, Y, Z, fan, self.dx_mm)
            Ux += ux.astype(np.float32)
            Uy += uy.astype(np.float32)
            Uz += uz.astype(np.float32)
        self.Ux = _to_gpu(Ux)
        self.Uy = _to_gpu(Uy)
        self.Uz = _to_gpu(Uz)

        heater_cfgs = config['heaters']
        self.heater_cfgs = heater_cfgs

        # ── 預計算加熱絲 voxel mask（用於溫度上限約束） ──────────────────
        self._heater_masks = []   # list of (mask_gpu, surface_temp)
        for h in heater_cfgs:
            p0 = np.array(h['start'], dtype=float) / 1000.0
            p1 = np.array(h['end'], dtype=float) / 1000.0
            dx = self.dx
            ix_g, iy_g, iz_g = np.mgrid[0:self.nx, 0:self.ny, 0:self.nz]
            Xm = ix_g * dx; Ym = iy_g * dx; Zm = iz_g * dx
            n_pts = max(2, int(np.linalg.norm(p1-p0) / (dx*0.5)))
            mask = np.zeros(self.shape, dtype=bool)
            for i in range(n_pts):
                pt = p0 + (p1 - p0) * i / (n_pts - 1)
                dist = np.sqrt((Xm-pt[0])**2 + (Ym-pt[1])**2 + (Zm-pt[2])**2)
                mask |= dist <= dx * 0.7   # 0.7 cell：只蓋住電熱絲實際穿過的 voxel
            T_surf = float(h.get('surface_temp', 600))
            self._heater_masks.append((_to_gpu(mask), T_surf))

        # ── 滯後帶溫控器（bang-bang with hysteresis）───────────────────
        thermo = config.get('thermostat', {})
        self._setpoint   = float(thermo.get('setpoint',   200.0))
        self._hysteresis = float(thermo.get('hysteresis',  10.0))
        self.heater_on   = True   # 初始開機加熱

        vmax = float(_xp().sqrt(self.Ux**2 + self.Uy**2 + self.Uz**2).max())
        print(f"網格：{self.nx}×{self.ny}×{self.nz} = {self.nx*self.ny*self.nz:,} cells")
        print(f"風扇最大速度：{vmax:.2f} m/s")

    def max_velocity(self):
        return float(_xp().sqrt(self.Ux**2 + self.Uy**2 + self.Uz**2).max())

    def cfl_dt(self, alpha_max=5e-5):
        v_max = max(self.max_velocity(), 0.01)
        # 自然對流：用典型對流速度估算（ΔT=腔內平均溫差，非電熱絲表面溫）
        beta_est = 1.0 / (100.0 + 273.15)
        v_buoy_est = min(float(np.sqrt(2 * 9.81 * beta_est * 80 * self.nz * self.dx)), 0.3)
        v_max = max(v_max, v_buoy_est)
        dt_conv = self.dx / v_max * 0.4
        dt_diff = self.dx**2 / (6 * alpha_max) * 0.5
        return min(dt_conv, dt_diff)

    def _bang_bang_update(self, T_mean):
        """滯後帶控制：到達設定點關閉，降低 hysteresis 度後重啟"""
        if self.heater_on:
            if T_mean >= self._setpoint:
                self.heater_on = False
        else:
            if T_mean <= self._setpoint - self._hysteresis:
                self.heater_on = True
        return 1.0 if self.heater_on else 0.0

    def step(self, dt, t):
        from src.physics import air_thermal_diffusivity, air_cp, air_density
        xp = _xp()
        dx = self.dx
        T = self.T

        # 空氣物性（用場平均溫度）
        T_mean = float(T.mean())
        alpha = float(air_thermal_diffusivity(T_mean))
        rho = float(air_density(T_mean))
        cp_air = float(air_cp(T_mean))

        # ── 溫控器（bang-bang）───────────────────────────────────────────
        ratio = self._bang_bang_update(T_mean)

        # ── 壁面 padding（zero-gradient，非週期）─────────────────────────
        # 每個方向頭尾複製邊界值，避免 roll 造成週期性繞回
        Txm = xp.concatenate([T[:1],   T[:-1]], axis=0)   # x-1（左壁）
        Txp = xp.concatenate([T[1:],   T[-1:]], axis=0)   # x+1（右壁）
        Tym = xp.concatenate([T[:, :1],   T[:, :-1]], axis=1)
        Typ = xp.concatenate([T[:, 1:],   T[:, -1:]], axis=1)
        Tzm = xp.concatenate([T[:, :, :1],   T[:, :, :-1]], axis=2)
        Tzp = xp.concatenate([T[:, :, 1:],   T[:, :, -1:]], axis=2)

        # ── Laplacian（擴散） ─────────────────────────────────────────────
        lap = (Txp + Txm + Typ + Tym + Tzp + Tzm - 6.0 * T) / dx**2

        # ── 自然對流（梯度型 Boussinesq）────────────────────────────────
        # 只在「往上降溫」的不穩定層觸發向上對流（底熱 → 上冷 → 翻轉）
        beta = 1.0 / (T_mean + 273.15)
        H = float(self.nz * self.dx)
        # 垂直溫度梯度：負值 = 往上降溫（不穩定，觸發對流）
        dT_dz = (Tzp - Tzm) / (2.0 * dx)
        unstable = xp.maximum(-dT_dz, 0.0)          # K/m
        Uz_buoy = xp.sqrt(2.0 * 9.81 * beta * unstable * dx * H)
        Uz_buoy = xp.clip(Uz_buoy, 0.0, 0.3)        # 只往上，最大 0.3 m/s
        Uz_eff = self.Uz + Uz_buoy

        # ── Upwind 對流 ───────────────────────────────────────────────────
        dTdx = xp.where(self.Ux > 0, T - Txm, Txp - T) / dx
        dTdy = xp.where(self.Uy > 0, T - Tym, Typ - T) / dx
        dTdz = xp.where(Uz_eff  > 0, T - Tzm, Tzp - T) / dx
        conv = self.Ux * dTdx + self.Uy * dTdy + Uz_eff * dTdz

        # ── 時間推進（純擴散 + 對流）────────────────────────────────────
        self.T = T + dt * (alpha * lap - conv)

        # ── 加熱絲 Dirichlet BC（PID 比例控制）─────────────────────────
        # ratio=1 → 全功率（T_surf）；ratio=0 → 斷電（環境溫度）
        for mask_gpu, T_surf in self._heater_masks:
            xp = _xp()
            T_wire = self.T_amb + ratio * (float(T_surf) - self.T_amb)
            self.T = xp.where(mask_gpu, T_wire, self.T)

        # ── 壁面邊界條件（對流散熱，Newton 冷卻）────────────────────────
        coeff = self.h_wall / (rho * cp_air * dx)
        T_a = self.T_amb
        for sl in [
            (0,  slice(None), slice(None)),
            (-1, slice(None), slice(None)),
            (slice(None), 0,  slice(None)),
            (slice(None), -1, slice(None)),
            (slice(None), slice(None), 0),
            (slice(None), slice(None), -1),
        ]:
            self.T[sl] += dt * coeff * (T_a - self.T[sl])

    def get_T_numpy(self):
        if HAS_GPU:
            return cp.asnumpy(self.T)
        return np.array(self.T)

    def get_velocity_numpy(self):
        if HAS_GPU:
            return cp.asnumpy(self.Ux), cp.asnumpy(self.Uy), cp.asnumpy(self.Uz)
        return np.array(self.Ux), np.array(self.Uy), np.array(self.Uz)
