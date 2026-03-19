"""
空氣物性（溫度相依）及預計算熱源空間分佈
"""

import numpy as np

try:
    import cupy as cp
    HAS_GPU = True
except ImportError:
    cp = np
    HAS_GPU = False


# ─── 空氣物性 ─────────────────────────────────────────────────────────────────

def air_density(T_C):
    T_K = T_C + 273.15
    return 1.293 * (273.15 / T_K)

def air_thermal_diffusivity(T_C):
    k = 0.0241 + 7.18e-5 * T_C
    cp_v = air_cp(T_C)
    rho = air_density(T_C)
    return k / (rho * cp_v)

def air_cp(T_C):
    return 1006.0 + 0.0346 * T_C

def air_k(T_C):
    return 0.0241 + 7.18e-5 * T_C


# ─── 風扇速度場 ────────────────────────────────────────────────────────────────

def gaussian_jet_velocity(X, Y, Z, fan_cfg, dx):
    """
    Gaussian jet 模型：軸流風扇速度場（mm 座標輸入，dx 單位 mm）
    回傳 (Ux, Uy, Uz) m/s
    """
    pos = np.array(fan_cfg['position'], dtype=float)  # mm
    direc = np.array(fan_cfg['direction'], dtype=float)
    direc = direc / np.linalg.norm(direc)
    R = float(fan_cfg['radius'])        # mm
    Q = float(fan_cfg['flow_rate'])     # m³/s
    A = np.pi * (R / 1000.0)**2         # m²
    V0 = Q / A                          # m/s 中心速度

    rx = X - pos[0]
    ry = Y - pos[1]
    rz = Z - pos[2]
    axial_mm = rx * direc[0] + ry * direc[1] + rz * direc[2]

    lat_x = rx - axial_mm * direc[0]
    lat_y = ry - axial_mm * direc[1]
    lat_z = rz - axial_mm * direc[2]
    radial_mm = np.sqrt(lat_x**2 + lat_y**2 + lat_z**2)

    mask = axial_mm > 0
    sigma = R * (1.0 + 0.12 * axial_mm / (R + 1e-9))
    V = np.where(mask,
                 V0 * np.exp(-radial_mm**2 / (2.0 * sigma**2))
                 / (1.0 + axial_mm / (R + 1e-9)),
                 0.0)

    return V * direc[0], V * direc[1], V * direc[2]


# ─── 熱源空間核（預計算，加速推進）───────────────────────────────────────────

def heater_power_at_time(heater_cfg, t):
    """（舊版相容）根據加熱曲線插值計算當前功率（W）"""
    if 'power_curve' not in heater_cfg:
        return heater_cfg['max_power']
    curve = np.array(heater_cfg['power_curve'])
    ratio = np.interp(t, curve[:, 0], curve[:, 1])
    return heater_cfg['max_power'] * ratio


def build_heater_kernel(shape, heater_cfgs, dx_mm, sigma_cells=5.0):
    """
    預計算每個加熱絲的歸一化空間分佈核（單位：m⁻³）。
    使用 Gaussian 擴散，避免點源爆炸。
    回傳 list of kernels（NumPy float32 array），每個對應一個 heater。
    """
    nx, ny, nz = shape
    dx = dx_mm / 1000.0  # m
    sigma = sigma_cells * dx  # m

    ix_g, iy_g, iz_g = np.mgrid[0:nx, 0:ny, 0:nz]
    Xm = ix_g.astype(np.float32) * dx
    Ym = iy_g.astype(np.float32) * dx
    Zm = iz_g.astype(np.float32) * dx

    kernels = []
    for h in heater_cfgs:
        p0 = np.array(h['start'], dtype=float) / 1000.0  # m
        p1 = np.array(h['end'], dtype=float) / 1000.0
        length = np.linalg.norm(p1 - p0)
        n_pts = max(2, int(length / (dx * 0.5)))

        K = np.zeros((nx, ny, nz), dtype=np.float32)
        for i in range(n_pts):
            pt = p0 + (p1 - p0) * i / (n_pts - 1)
            dist2 = ((Xm - pt[0])**2 + (Ym - pt[1])**2 + (Zm - pt[2])**2)
            K += np.exp(-dist2 / (2 * sigma**2)).astype(np.float32)

        # 歸一化：K 積分 * dx³ = 1（代表 1W 的空間分佈）
        K_sum = K.sum() * dx**3
        if K_sum > 0:
            K /= K_sum
        kernels.append(K)
    return kernels


def build_radiation_kernel(shape, heater_cfgs, dx_mm, r_scale=6.0):
    """
    輻射熱核：以加熱絲為中心，用距離平方衰減，
    只在加熱絲功率比例的 30% 作為輻射。
    """
    nx, ny, nz = shape
    dx = dx_mm / 1000.0
    sigma = r_scale * dx

    ix_g, iy_g, iz_g = np.mgrid[0:nx, 0:ny, 0:nz]
    Xm = ix_g.astype(np.float32) * dx
    Ym = iy_g.astype(np.float32) * dx
    Zm = iz_g.astype(np.float32) * dx

    kernels = []
    for h in heater_cfgs:
        p0 = np.array(h['start'], dtype=float) / 1000.0
        p1 = np.array(h['end'], dtype=float) / 1000.0
        length = np.linalg.norm(p1 - p0)
        n_pts = max(2, int(length / (dx * 0.5)))

        K = np.zeros((nx, ny, nz), dtype=np.float32)
        for i in range(n_pts):
            pt = p0 + (p1 - p0) * i / (n_pts - 1)
            dist2 = ((Xm - pt[0])**2 + (Ym - pt[1])**2 + (Zm - pt[2])**2) + (dx * 0.5)**2
            K += (1.0 / dist2).astype(np.float32)

        K_sum = K.sum() * dx**3
        if K_sum > 0:
            K /= K_sum
        kernels.append(K)
    return kernels


def heater_power_at_time(heater_cfg, t):
    """根據加熱曲線插值計算當前功率（W）"""
    curve = np.array(heater_cfg['power_curve'])
    ratio = np.interp(t, curve[:, 0], curve[:, 1])
    return heater_cfg['max_power'] * ratio
