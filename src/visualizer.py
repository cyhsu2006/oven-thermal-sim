"""
視覺化模組：PyVista 3D 渲染 + 動畫輸出
"""

import os
os.environ.setdefault('PYVISTA_OFF_SCREEN', 'true')

import numpy as np
import pyvista as pv
import imageio
import matplotlib.pyplot as plt
import matplotlib.cm as mcm
import matplotlib.colors as mcolors
from pathlib import Path


CMAP = 'jet'   # 藍(冷) → 綠 → 黃 → 紅(熱)


def _load_velocity(snapshots_dir):
    vpath = Path(snapshots_dir) / 'velocity.npz'
    if not vpath.exists():
        return None, None, None
    d = np.load(vpath)
    return d['Ux'], d['Uy'], d['Uz']


def _build_streamlines(Ux, Uy, Uz, dx, oven_size, config, n_seeds=80):
    nx, ny, nz = Ux.shape
    pts_grid = pv.ImageData()
    pts_grid.dimensions = (nx, ny, nz)
    pts_grid.spacing = (dx, dx, dx)
    vel = np.stack([Ux.flatten(order='F'),
                    Uy.flatten(order='F'),
                    Uz.flatten(order='F')], axis=-1).astype(np.float32)
    pts_grid.point_data['velocity'] = vel

    seed_points = []
    for fan in config['fans']:
        pos = np.array(fan['position'], dtype=float)
        normal = np.array(fan['direction'], dtype=float)
        normal /= np.linalg.norm(normal)
        R = float(fan['radius'])
        n_fan = n_seeds // len(config['fans'])
        tmp = np.array([1, 0, 0]) if abs(normal[1]) > 0.9 else np.array([0, 1, 0])
        ax1 = np.cross(normal, tmp); ax1 /= np.linalg.norm(ax1)
        ax2 = np.cross(normal, ax1)
        rng = np.random.default_rng(42)
        for _ in range(n_fan):
            r = R * np.sqrt(rng.uniform(0, 1))
            theta = rng.uniform(0, 2 * np.pi)
            pt = pos + r * (np.cos(theta) * ax1 + np.sin(theta) * ax2)
            pt = np.clip(pt, [dx, dx, dx],
                         [oven_size[0]-dx, oven_size[1]-dx, oven_size[2]-dx])
            seed_points.append(pt)

    seeds = pv.PolyData(np.array(seed_points, dtype=float))
    try:
        return pts_grid.streamlines_from_source(
            seeds, vectors='velocity',
            max_time=2.0, initial_step_length=0.5,
            integration_direction='forward',
        )
    except Exception:
        return None


def snapshots_to_animation_fast(snapshots_dir, output_file, config, fps=30):
    """雙面板快速渲染：左=XZ溫度截面，右=XY蛇行管俯視圖"""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    files = sorted(Path(snapshots_dir).glob("snap_*.npz"))
    if not files:
        print("沒有找到快照檔案")
        return

    oven   = config['oven']
    dx     = oven['grid_spacing']
    sz     = oven['size']           # [X, Y, Z] mm
    ny     = int(sz[1] / dx)
    iy_mid = ny // 2
    T_min_disp, T_max_disp = 25.0, 250.0
    heaters = config['heaters']
    thermostat = config.get('thermostat', {})
    sp = thermostat.get('setpoint',  200.0)
    hy = thermostat.get('hysteresis', 10.0)

    # ── Figure 佈局 ──────────────────────────────────────────────────────
    # 左：XZ 截面（500mm×1000mm → 寬:高 = 1:2）
    # 右：XY 俯視（500mm×500mm → 正方形）＋ 資訊區
    # 整體比例：寬13，高10
    fig    = Figure(figsize=(13, 10), dpi=100, facecolor='white')
    canvas = FigureCanvasAgg(fig)

    # 左側 XZ 溫度面板
    ax_xz = fig.add_axes([0.06, 0.08, 0.32, 0.84])
    cax   = fig.add_axes([0.40, 0.08, 0.022, 0.84])

    # 右側 XY 蛇行管面板（正方形，居中）
    # sz[0]=500, sz[1]=500 → 正方形
    ax_xy = fig.add_axes([0.52, 0.28, 0.40, 0.50])

    # ── XZ 溫度 imshow ────────────────────────────────────────────────────
    d0      = np.load(files[0])
    T_slice = d0['T'][:, iy_mid, :].T    # (nz, nx)
    im = ax_xz.imshow(T_slice, origin='lower', aspect='auto',
                      cmap='jet', vmin=T_min_disp, vmax=T_max_disp,
                      extent=[0, sz[0], 0, sz[2]])
    fig.colorbar(im, cax=cax, label='Temp (°C)')
    ax_xz.set_xlabel('X (mm)', color='black')
    ax_xz.set_ylabel('Z (mm)', color='black')
    ax_xz.set_title('Temperature XZ (side view)', color='black', fontsize=10, pad=4)
    ax_xz.tick_params(colors='black')
    for sp_ in ax_xz.spines.values():
        sp_.set_edgecolor('#aaaaaa')

    # XZ 面板底部加熱絲位置線
    heater_zs    = list(set(h['start'][2] for h in heaters))
    xz_hlines    = [ax_xz.axhline(y=z, linewidth=3, color='red')
                    for z in heater_zs]

    title_xz = ax_xz.text(0.5, 1.01, '', transform=ax_xz.transAxes,
                           ha='center', va='bottom', fontsize=10, color='black')

    # ── XY 蛇行管俯視圖 ───────────────────────────────────────────────────
    ax_xy.set_facecolor('white')
    ax_xy.set_xlim(-10, sz[0] + 10)
    ax_xy.set_ylim(-10, sz[1] + 10)
    ax_xy.set_aspect('equal')
    ax_xy.set_xlabel('X (mm)', color='black')
    ax_xy.set_ylabel('Y (mm)', color='black')
    ax_xy.set_title('Serpentine Heater - Bottom View (XY)', color='black', fontsize=10, pad=4)
    ax_xy.tick_params(colors='black')
    for sp_ in ax_xy.spines.values():
        sp_.set_edgecolor('#aaaaaa')

    # 烤箱外框（淡灰）
    from matplotlib.patches import Rectangle
    ax_xy.add_patch(Rectangle((0, 0), sz[0], sz[1],
                               fill=False, edgecolor='#aaaaaa',
                               linewidth=1.5, linestyle='--'))

    # 蛇行管線段（動態顏色，粗線 + 圓端點）
    xy_lines = []
    for h in heaters:
        x0, y0 = h['start'][0], h['start'][1]
        x1, y1 = h['end'][0],   h['end'][1]
        line, = ax_xy.plot([x0, x1], [y0, y1],
                           color='#cc2200', linewidth=6,
                           solid_capstyle='round', solid_joinstyle='round')
        xy_lines.append(line)
        # 端點圓點
        ax_xy.plot(x0, y0, 'o', color='#cc2200', markersize=6)
        ax_xy.plot(x1, y1, 'o', color='#cc2200', markersize=6)

    # 端點圓點也需動態更新顏色 → 改用 scatter（可更新顏色）
    # 先刪掉靜態圓點，改用 scatter
    # （已用 plot 的端點不易動態更新；改在 xy_lines 後面加 scatter）
    end_pts_x = [h['start'][0] for h in heaters] + [h['end'][0] for h in heaters]
    end_pts_y = [h['start'][1] for h in heaters] + [h['end'][1] for h in heaters]
    sc_ends = ax_xy.scatter(end_pts_x, end_pts_y, s=40,
                             c=['#cc2200'] * len(end_pts_x), zorder=5)

    # 加熱管標題（ON/OFF 狀態）
    heater_status = ax_xy.text(0.5, 1.07, '● HEATER ON',
                                transform=ax_xy.transAxes,
                                ha='center', va='bottom',
                                fontsize=13, fontweight='bold', color='#cc2200')

    # 設定點資訊
    fig.text(0.52, 0.16, f'Setpoint {sp:.0f}°C  ±  hysteresis {hy:.0f}°C',
             ha='left', va='top', fontsize=9, color='#555555')

    # 全局標題
    title_main = fig.text(0.5, 0.97, '', ha='center', va='top',
                          fontsize=13, color='black', fontweight='bold')

    # ── 渲染主迴圈 ────────────────────────────────────────────────────────
    print(f"共 {len(files)} 張快照，開始快速渲染（雙面板）...")
    writer = imageio.get_writer(output_file, fps=fps, quality=8,
                                macro_block_size=None)
    for i, fpath in enumerate(files):
        data      = np.load(fpath)
        T         = data['T']
        t_sec     = float(data['t'])
        heater_on = bool(data['heater_on']) if 'heater_on' in data else True

        # 更新 XZ 溫度
        im.set_data(T[:, iy_mid, :].T)

        # 更新標題
        mins, secs = int(t_sec) // 60, int(t_sec) % 60
        title_main.set_text(
            f't = {mins:02d}:{secs:02d}   Avg = {T.mean():.1f}°C   Max = {T.max():.1f}°C')

        # 更新加熱絲顏色
        color_heat = '#cc2200' if heater_on else '#333333'
        for line in xz_hlines:
            line.set_color(color_heat)
        for line in xy_lines:
            line.set_color(color_heat)
        sc_ends.set_facecolor([color_heat] * len(end_pts_x))

        label = '● HEATER ON' if heater_on else '○ HEATER OFF'
        heater_status.set_text(label)
        heater_status.set_color(color_heat)

        canvas.draw()
        frame = np.asarray(canvas.buffer_rgba())[:, :, :3]
        writer.append_data(frame)

        if (i + 1) % 2000 == 0:
            print(f"  渲染進度：{i+1}/{len(files)}")

    writer.close()
    print(f"✓ 動畫儲存至：{output_file}")


def snapshots_to_animation(snapshots_dir, output_file, config, fps=15):
    files = sorted(Path(snapshots_dir).glob("snap_*.npz"))
    if not files:
        print("沒有找到快照檔案")
        return

    oven = config['oven']
    dx = oven['grid_spacing']
    sz = oven['size']

    T_all_min = float(np.load(files[0])['T'].min())
    T_p97 = 0.0
    for f in files:
        # 用 50~97 百分位：排除電熱絲超高溫（top 3%），讓腔室色溫飽滿
        T_p97 = max(T_p97, float(np.percentile(np.load(f)['T'], 97)))
    T_min, T_max = T_all_min, max(T_p97, T_all_min + 1.0)
    # 色尺上限不超過 450°C，讓腔室溫度變化清晰可見
    T_max = min(T_max, 450.0)
    print(f"溫度範圍（色尺）：{T_min:.1f} ~ {T_max:.1f} °C（電熱絲超出部分顯示為深紅）")

    Ux, Uy, Uz = _load_velocity(snapshots_dir)
    streamlines = None
    if Ux is not None:
        print("建立氣流流線...")
        streamlines = _build_streamlines(Ux, Uy, Uz, dx, sz, config)
        if streamlines and streamlines.n_points > 0:
            # 計算流線上的速度大小
            pts = streamlines.points
            nx_, ny_, nz_ = Ux.shape
            ix = np.clip((pts[:, 0] / dx).astype(int), 0, nx_-1)
            iy = np.clip((pts[:, 1] / dx).astype(int), 0, ny_-1)
            iz = np.clip((pts[:, 2] / dx).astype(int), 0, nz_-1)
            v_mag = np.sqrt(Ux[ix,iy,iz]**2 + Uy[ix,iy,iz]**2 + Uz[ix,iy,iz]**2)
            streamlines.point_data['speed'] = v_mag.astype(np.float32)
            print(f"  流線：{streamlines.n_lines} 條")
        else:
            streamlines = None

    pv.global_theme.background = 'white'
    print(f"共 {len(files)} 張快照，開始渲染...")

    frames = []
    for i, fpath in enumerate(files):
        data = np.load(fpath)
        T, t_sec = data['T'], float(data['t'])
        heater_on = bool(data['heater_on']) if 'heater_on' in data else True
        frame = _render_frame(T, t_sec, T_min, T_max, dx, sz, config, streamlines,
                              heater_on=heater_on)
        frames.append(frame)
        if (i + 1) % 10 == 0:
            print(f"  渲染進度：{i+1}/{len(files)}")

    print("輸出動畫...")
    imageio.mimwrite(output_file, frames, fps=fps, quality=8, macro_block_size=None)
    print(f"✓ 動畫儲存至：{output_file}")


def _render_frame(T, t_sec, T_min, T_max, dx, oven_size, config, streamlines=None, heater_on=True):
    nx, ny, nz = T.shape

    # ── 溫度場 ────────────────────────────────────────────────────────────
    grid = pv.ImageData()
    grid.dimensions = (nx+1, ny+1, nz+1)
    grid.spacing = (dx, dx, dx)
    grid.cell_data['Temperature'] = T.flatten(order='F')

    pl = pv.Plotter(off_screen=True, window_size=[720, 1280])
    pl.background_color = 'white'

    # ── 體積渲染 ──────────────────────────────────────────────────────────
    pl.add_volume(grid, scalars='Temperature', cmap=CMAP,
                  clim=[T_min, T_max],
                  opacity=[0.0, 0.0, 0.02, 0.08, 0.2, 0.4],
                  shade=True, mapper='smart', show_scalar_bar=False)


    # ── 氣流流線 ───────────────────────────────────────────────────────────
    if streamlines is not None and streamlines.n_points > 0:
        v_max = float(streamlines.point_data['speed'].max()) or 1.0
        pl.add_mesh(streamlines, scalars='speed', cmap='cool',
                    clim=[0, v_max], line_width=2.5, opacity=0.9,
                    show_scalar_bar=False)

    # ── 加熱絲（蛇形連續管）─────────────────────────────────────────────────
    # 將 id 前綴相同的 heater 段合併成連續 polyline（bot_* 和 top_*）
    def _draw_serpentine(heaters, prefix, color):
        pts = []
        for h in heaters:
            if h['id'].startswith(prefix):
                if not pts:
                    pts.append(np.array(h['start'], float))
                pts.append(np.array(h['end'], float))
        if len(pts) >= 2:
            pts_arr = np.array(pts, dtype=float)
            n = len(pts_arr)
            lines = np.hstack([[2, i, i+1] for i in range(n-1)])
            poly = pv.PolyData(pts_arr)
            poly.lines = lines
            pl.add_mesh(poly, color=color, line_width=5, render_lines_as_tubes=True)

    heater_color = '#cc2200' if heater_on else '#222222'
    _draw_serpentine(config['heaters'], 'bot_', heater_color)
    _draw_serpentine(config['heaters'], 'top_', heater_color)

    # ── 風扇（藍色圓盤 + 方向箭頭） ───────────────────────────────────────
    for fan in config['fans']:
        pos = np.array(fan['position'], dtype=float)
        direc = np.array(fan['direction'], dtype=float)
        disk = pv.Disc(center=pos, normal=direc,
                       inner=fan['radius'] * 0.85, outer=fan['radius'], r_res=1, c_res=32)
        pl.add_mesh(disk, color='#4488ff', opacity=0.6, style='wireframe')
        arrow = pv.Arrow(start=pos, direction=direc * fan['radius'] * 1.5,
                         tip_length=0.35, tip_radius=0.12, shaft_radius=0.05)
        pl.add_mesh(arrow, color='#66aaff', opacity=0.7)

    # ── 烤箱外框 ───────────────────────────────────────────────────────────
    box = pv.Box(bounds=(0, oven_size[0], 0, oven_size[1], 0, oven_size[2]))
    pl.add_mesh(box, style='wireframe', color='#334466', line_width=1.5, opacity=0.6)

    # 隱藏 PyVista 內建色條（方向不可靠）
    pass

    # ── HUD ────────────────────────────────────────────────────────────────
    mins, secs = int(t_sec) // 60, int(t_sec) % 60
    heater_label = "ON" if heater_on else "OFF"
    pl.add_text(f"t={mins:02d}:{secs:02d}  Avg={T.mean():.1f}C  Heater:{heater_label}",
                position='upper_left', font_size=14, color='black')
    pl.add_text(f"Setpoint 200C  |  Hysteresis 10C",
                position='lower_left', font_size=11, color='#444444')

    # ── 攝影機：正側面（y 軸方向），看到完整高度 x-z 截面 ───────────────
    cx, cy, cz = oven_size[0]/2, oven_size[1]/2, oven_size[2]/2
    # 距離由高度決定，確保 z 軸（1000mm）完整入鏡
    dist = oven_size[2] * 2.0
    pl.camera_position = [
        (cx, cy - dist, cz),
        (cx, cy, cz),
        (0, 0, 1),
    ]
    pl.camera.zoom(0.85)

    img = pl.screenshot(return_img=True)
    pl.close()

    # ── 自製色條（matplotlib，高溫在上）──────────────────────────────────
    img = _add_colorbar(img, T_min, T_max)
    return img


def _add_colorbar(img, T_min, T_max):
    """在影像右側貼上 matplotlib 色條（高溫在上，低溫在下）"""
    H, W = img.shape[:2]
    bar_w = 80   # 色條區寬度（像素）

    fig, ax = plt.subplots(figsize=(bar_w / 100, H / 100), dpi=100)  # noqa: E501
    fig.patch.set_facecolor('white')
    norm = mcolors.Normalize(vmin=T_min, vmax=T_max)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation='vertical', fraction=1.0, pad=0)
    cbar.set_label('Temp (°C)', color='black', fontsize=10)
    cbar.ax.yaxis.set_tick_params(color='black', labelcolor='black', labelsize=9)
    cbar.ax.set_facecolor('white')
    ax.remove()
    fig.subplots_adjust(left=0.4, right=0.7, top=0.97, bottom=0.03)

    import io
    buf = io.BytesIO()
    fig.savefig(buf, format='png', facecolor='white')
    buf.seek(0)
    from PIL import Image as PILImage2
    bar_rgba = np.array(PILImage2.open(buf).convert('RGB'))
    plt.close(fig)

    # 縮放色條高度至影像高度
    from PIL import Image as PILImage
    bar_img = PILImage.fromarray(bar_rgba).resize((bar_w, H), PILImage.LANCZOS)
    bar_arr = np.array(bar_img)

    # 橫向拼接
    return np.concatenate([img, bar_arr], axis=1)
