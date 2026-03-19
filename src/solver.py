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
        from src.physics import (gaussian_jet_velocity,
                                  build_heater_kernel, build_radiation_kernel)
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

        # ── 熱源空間核（預計算） ──────────────────────────────────────────
        print("預計算熱源空間分佈...")
        heater_cfgs = config['heaters']
        self.heater_kernels = [_to_gpu(k)
                                for k in build_heater_kernel(self.shape, heater_cfgs, self.dx_mm)]
        self.rad_kernels = [_to_gpu(k)
                             for k in build_radiation_kernel(self.shape, heater_cfgs, self.dx_mm)]
        self.heater_cfgs = heater_cfgs

        # ── 溫控器狀態 ───────────────────────────────────────────────────
        self.setpoint_curve = np.array(config.get('setpoint_curve',
                                                    [[0, 25], [600, 220]]))
        self._pid_integral = 0.0
        self._pid_prev_error = 0.0
        self._heater_ratio = 0.0   # 0~1，當前加熱功率比例

        vmax = float(_xp().sqrt(self.Ux**2 + self.Uy**2 + self.Uz**2).max())
        print(f"網格：{self.nx}×{self.ny}×{self.nz} = {self.nx*self.ny*self.nz:,} cells")
        print(f"風扇最大速度：{vmax:.2f} m/s")

    def max_velocity(self):
        return float(_xp().sqrt(self.Ux**2 + self.Uy**2 + self.Uz**2).max())

    def cfl_dt(self, alpha_max=5e-5):
        v_max = max(self.max_velocity(), 0.01)
        dt_conv = self.dx / v_max * 0.3
        dt_diff = self.dx**2 / (6 * alpha_max) * 0.5
        return min(dt_conv, dt_diff)

    def _pid_update(self, T_mean, t, dt):
        """PI 溫控器，回傳加熱功率比例 0~1"""
        setpoint = float(np.interp(t, self.setpoint_curve[:, 0],
                                       self.setpoint_curve[:, 1]))
        error = setpoint - T_mean
        # 只在需要加熱時積分（防止 overshoot 積分飽和）
        if error > 0 or self._pid_integral > 0:
            self._pid_integral += error * dt
        self._pid_integral = np.clip(self._pid_integral, 0, 500)
        Kp, Ki = 0.02, 0.001
        ratio = Kp * error + Ki * self._pid_integral
        self._heater_ratio = float(np.clip(ratio, 0.0, 1.0))
        return self._heater_ratio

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

        # ── 溫控器 ────────────────────────────────────────────────────────
        ratio = self._pid_update(T_mean, t, dt)

        # ── Laplacian（擴散） ─────────────────────────────────────────────
        lap = (
            xp.roll(T, -1, 0) + xp.roll(T, 1, 0)
            + xp.roll(T, -1, 1) + xp.roll(T, 1, 1)
            + xp.roll(T, -1, 2) + xp.roll(T, 1, 2)
            - 6.0 * T
        ) / dx**2

        # ── Upwind 對流 ───────────────────────────────────────────────────
        dTdx = xp.where(self.Ux > 0,
                         T - xp.roll(T, 1, 0),
                         xp.roll(T, -1, 0) - T) / dx
        dTdy = xp.where(self.Uy > 0,
                         T - xp.roll(T, 1, 1),
                         xp.roll(T, -1, 1) - T) / dx
        dTdz = xp.where(self.Uz > 0,
                         T - xp.roll(T, 1, 2),
                         xp.roll(T, -1, 2) - T) / dx
        conv = self.Ux * dTdx + self.Uy * dTdy + self.Uz * dTdz

        # ── 熱源（PID 控制功率比例）──────────────────────────────────────
        Q = xp.zeros(self.shape, dtype=np.float32)
        for i, h in enumerate(self.heater_cfgs):
            power = h['max_power'] * ratio
            Q += self.heater_kernels[i] * (power * 0.70)
            Q += self.rad_kernels[i] * (power * 0.30)
        Q_src = Q / (rho * cp_air)                      # K/s

        # ── 時間推進 ─────────────────────────────────────────────────────
        self.T = T + dt * (alpha * lap - conv + Q_src)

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
