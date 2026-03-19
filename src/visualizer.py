"""
視覺化模組：PyVista 3D 渲染 + 動畫輸出
"""

import os
os.environ.setdefault('PYVISTA_OFF_SCREEN', 'true')

import numpy as np
import pyvista as pv
import imageio
from pathlib import Path


CMAP = 'plasma'   # 溫度色彩映射


def snapshots_to_animation(snapshots_dir, output_file, config, fps=15):
    """
    讀取所有快照，渲染成 MP4 動畫。
    snapshots_dir: 存放 .npz 快照的目錄
    """
    files = sorted(Path(snapshots_dir).glob("snap_*.npz"))
    if not files:
        print("沒有找到快照檔案")
        return

    oven = config['oven']
    dx = oven['grid_spacing']   # mm
    sz = oven['size']            # mm

    # 用百分位數決定色彩範圍（避免加熱絲高溫點主導色彩）
    sample = np.load(files[0])
    T_all_min = float(sample['T'].min())
    T_p95_max = 0.0
    for f in files:
        d = np.load(f)
        T_p95_max = max(T_p95_max, float(np.percentile(d['T'], 97)))
    T_min = T_all_min
    T_max = max(T_p95_max, T_all_min + 1.0)

    print(f"溫度範圍：{T_min:.1f} ~ {T_max:.1f} °C")
    print(f"共 {len(files)} 張快照，開始渲染...")

    pv.global_theme.background = '#0a0a1a'

    frames = []
    for i, fpath in enumerate(files):
        data = np.load(fpath)
        T = data['T']            # shape (nx, ny, nz)
        t_sec = float(data['t'])

        frame = _render_frame(T, t_sec, T_min, T_max, dx, sz, config)
        frames.append(frame)

        if (i + 1) % 10 == 0:
            print(f"  渲染進度：{i+1}/{len(files)}")

    print("輸出動畫...")
    imageio.mimwrite(output_file, frames, fps=fps, quality=8, macro_block_size=None)
    print(f"✓ 動畫儲存至：{output_file}")


def _render_frame(T, t_sec, T_min, T_max, dx, oven_size, config):
    """渲染單一幀，回傳 RGB numpy array"""
    nx, ny, nz = T.shape

    # 建立 PyVista UniformGrid
    grid = pv.ImageData()
    grid.dimensions = (nx + 1, ny + 1, nz + 1)
    grid.spacing = (dx, dx, dx)
    grid.origin = (0, 0, 0)

    # cell data
    grid.cell_data['Temperature'] = T.flatten(order='F')

    pl = pv.Plotter(off_screen=True, window_size=[1280, 720])
    pl.background_color = '#0a0a1a'

    # ── 體積渲染（溫度雲）──────────────────────────────────────────────────
    opacity_transfer = [0.0, 0.0, 0.05, 0.2, 0.5, 0.9]
    pl.add_volume(
        grid, scalars='Temperature',
        cmap=CMAP,
        clim=[T_min, T_max],
        opacity=opacity_transfer,
        shade=True,
        mapper='smart',
    )

    # ── XZ 中間切面（Y 中央）───────────────────────────────────────────────
    mid_y = ny // 2
    slice_xz = grid.slice(normal='y', origin=(0, mid_y * dx, 0))
    pl.add_mesh(slice_xz, scalars='Temperature', cmap=CMAP,
                clim=[T_min, T_max], opacity=0.6, show_scalar_bar=False)

    # ── 加熱絲（紅線）─────────────────────────────────────────────────────
    for h in config['heaters']:
        p0 = np.array(h['start'], dtype=float)
        p1 = np.array(h['end'], dtype=float)
        line = pv.Line(p0, p1, resolution=20)
        pl.add_mesh(line, color='#ff4444', line_width=4, label=h['id'])

    # ── 風扇（藍色圓盤）───────────────────────────────────────────────────
    for fan in config['fans']:
        pos = np.array(fan['position'], dtype=float)
        normal = np.array(fan['direction'], dtype=float)
        disk = pv.Disc(center=pos, normal=normal,
                       inner=0, outer=fan['radius'],
                       r_res=1, c_res=32)
        pl.add_mesh(disk, color='#4488ff', opacity=0.7)

    # ── 烤箱外框（線框）───────────────────────────────────────────────────
    box = pv.Box(bounds=(0, oven_size[0], 0, oven_size[1], 0, oven_size[2]))
    pl.add_mesh(box, style='wireframe', color='#aaaacc', line_width=1.5, opacity=0.4)

    # ── 色條 + 標題 ────────────────────────────────────────────────────────
    pl.add_scalar_bar(
        title='Temp (C)', n_labels=6,
        vertical=True, position_x=0.88, position_y=0.1,
        color='white', title_font_size=18, label_font_size=14,
        fmt='%.0f',
    )

    mins = int(t_sec) // 60
    secs = int(t_sec) % 60
    T_avg = T.mean()
    T_max_cur = T.max()
    pl.add_text(
        f"t={mins:02d}:{secs:02d}  Avg={T_avg:.1f}C  Max={T_max_cur:.1f}C",
        position='upper_left', font_size=14, color='white',
    )

    # ── 攝影機角度 ─────────────────────────────────────────────────────────
    cx, cy, cz = oven_size[0]/2, oven_size[1]/2, oven_size[2]/2
    pl.camera_position = [
        (cx * 3.2, -cy * 2.0, cz * 3.5),
        (cx, cy, cz),
        (0, 0, 1),
    ]

    img = pl.screenshot(return_img=True)
    pl.close()
    return img
