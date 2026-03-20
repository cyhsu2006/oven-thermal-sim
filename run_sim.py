#!/usr/bin/env python3
"""
烤箱熱流模擬主程式
使用方式：python3 run_sim.py [--config config.yaml] [--render-only]
"""

import argparse
import os
import sys
import time
import numpy as np
import yaml
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))


def run_simulation(config, output_dir):
    from src.solver import ThermalSolver

    solver = ThermalSolver(config)
    sim = config['simulation']
    duration = sim['duration']
    dt_cfg = sim['dt']
    save_interval = sim['save_interval']

    # 確認 CFL 穩定性
    dt_cfl = solver.cfl_dt()
    dt = min(dt_cfg, dt_cfl)
    if dt < dt_cfg:
        print(f"⚠ 時間步由 {dt_cfg}s 調整為 {dt:.4f}s（CFL 穩定性）")
    else:
        print(f"時間步：{dt}s")

    n_steps = int(duration / dt)
    save_every = max(1, int(save_interval / dt))

    os.makedirs(output_dir, exist_ok=True)

    # 速度場是靜態的，儲存一次供視覺化使用
    Ux, Uy, Uz = solver.get_velocity_numpy()
    np.savez_compressed(os.path.join(output_dir, 'velocity.npz'),
                        Ux=Ux, Uy=Uy, Uz=Uz,
                        dx_mm=config['oven']['grid_spacing'])

    snap_count = 0
    t = 0.0
    t_start = time.time()

    print(f"\n開始模擬：總時間 {duration}s，{n_steps} 步")
    print("─" * 50)

    for step in tqdm(range(n_steps), desc="模擬進度", unit="step"):
        solver.step(dt, t)
        t += dt

        if step % save_every == 0 or step == n_steps - 1:
            T_np = solver.get_T_numpy()
            snap_path = os.path.join(output_dir, f"snap_{snap_count:04d}.npz")
            np.savez_compressed(snap_path, T=T_np.astype(np.float32), t=t,
                                heater_on=solver.heater_on)
            snap_count += 1

            # 即時統計
            if step % (save_every * 10) == 0:
                elapsed = time.time() - t_start
                tqdm.write(
                    f"  t={t:.1f}s | "
                    f"T_avg={T_np.mean():.1f}°C | "
                    f"T_max={T_np.max():.1f}°C | "
                    f"耗時 {elapsed:.0f}s"
                )

    elapsed = time.time() - t_start
    print(f"\n✓ 模擬完成，{snap_count} 張快照，耗時 {elapsed:.1f}s")
    return snap_count


def run_render(config, output_dir):
    from src.visualizer import snapshots_to_animation_fast

    anim_cfg = config['output']
    out_file = os.path.join(output_dir, anim_cfg['animation_file'])
    fps = anim_cfg['animation_fps']

    print(f"\n開始渲染動畫...")
    snapshots_to_animation_fast(output_dir, out_file, config, fps=fps)


def main():
    parser = argparse.ArgumentParser(description='烤箱熱流模擬')
    parser.add_argument('--config', default='config.yaml', help='設定檔路徑')
    parser.add_argument('--render-only', action='store_true', help='只渲染動畫（跳過模擬）')
    parser.add_argument('--sim-only', action='store_true', help='只執行模擬（不渲染）')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    output_dir = config['output']['path']

    if not args.render_only:
        run_simulation(config, output_dir)

    if not args.sim_only:
        run_render(config, output_dir)


if __name__ == '__main__':
    main()
