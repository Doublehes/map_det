"""可视化规划 anchor (3, num_mode, 6, 2), ego 系 x 前 / y 左.

来源优先级:
  --checkpoint  → 从 ckpt 的 planning_head.plan_anchor buffer 抠出
  --anchor-npy  → 加载离线 kmeans .npy
  (都不给)       → 直接画 fallback 几何弧形先验
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')          # 无头后端, 避免 OpenCV Qt 插件与 matplotlib Qt 后端冲突
import matplotlib.pyplot as plt

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(ROOT))

from data.planning_utils import fallback_planning_anchors, NUM_COMMAND

CMD_NAMES = ['直行', '左转', '右转']
PC_RANGE = [-10, -10, -3, 30, 10, 5]   # 与 planning_head 默认一致

def get_anchor(args):
    if args.checkpoint:
        import torch
        ckpt = torch.load(args.checkpoint, map_location='cpu')
        state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
        key = 'planning_head.plan_anchor'
        if key not in state:
            raise KeyError(f'ckpt 中找不到 {key}（旧 ckpt 不含 planning buffer）')
        return state[key].detach().cpu().numpy()
    if args.anchor_npy:
        return np.load(args.anchor_npy)
    return fallback_planning_anchors()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=str, default='')
    ap.add_argument('--anchor-npy', type=str, default='')
    ap.add_argument('--save', type=str, default='', help='保存 PNG 路径, 默认 anchors.png')
    args = ap.parse_args()

    anchor = get_anchor(args)                     # (3, M, 6, 2)
    assert anchor.ndim == 4 and anchor.shape[-1] == 2, f'anchor 形状异常: {anchor.shape}'
    num_mode = anchor.shape[1]

    src = (args.checkpoint or args.anchor_npy or 'fallback 几何先验')
    print(f'[anchor 来源] {src}')
    print(f'[anchor 形状] {anchor.shape}  (command={anchor.shape[0]}, mode={num_mode}, ts={anchor.shape[2]})')
    print('\n[各 mode 终点位移 (m)]')
    for c in range(anchor.shape[0]):
        ends = anchor[c, :, -1, :]                # (M, 2)
        dr = np.linalg.norm(ends, axis=1)
        print(f'  cmd={c} {CMD_NAMES[c]:<2}: ' +
              ', '.join(f'm{m}=({ends[m,0]:+6.2f},{ends[m,1]:+6.2f}) |d|={dr[m]:.2f}'
                        for m in range(num_mode)))

    x_min, y_min, _, x_max, y_max, _ = PC_RANGE
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    for c in range(anchor.shape[0]):
        ax = axes[c]
        cmap = plt.cm.viridis(np.linspace(0, 1, num_mode))
        for m in range(num_mode):
            traj = anchor[c, m]                    # (6,2) 已经是从原点出发的绝对轨迹
            ax.plot(traj[:, 0], traj[:, 1], '-o', ms=3, lw=1.5,
                    color=cmap[m], label=f'mode{m}')
        ax.plot(0, 0, 'k*', ms=14)                 # ego 原点
        ax.set_title(f'cmd={c}  {CMD_NAMES[c]}')
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc='best')
        ax.set_xlabel('x (forward, m)')
        ax.set_ylabel('y (left, m)')
    fig.suptitle(f'planning anchors  |  source: {src}')
    plt.tight_layout()
    out = args.save or 'anchors.png'
    plt.savefig(out, dpi=150)
    print(f'\n[保存] {out}')

if __name__ == '__main__':
    main()