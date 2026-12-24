"""交互式规划推理可视化: 窗口停在当前帧, 按键切换导航命令 / 调整自车状态.

每帧数据默认从 pkl 读取 (图像 / map / ego_status / cmd GT 均不变). 交互只作用于
"展示哪个 command 分支" 与 "ego_status 数值微调".

按键:
  n / SPACE : 下一帧        p : 上一帧
  1 / 2 / 3 : 强制展示 直行/左转/右转 分支     0 / a : 回到 AUTO(argmax)
  [ / ]     : 循环选中要调整的自车字段
  - / =     : 当前字段 步进 -/+ (改后自动重跑前向)
  `         : 复位自车状态到 pkl 原值
  g         : 开关 GT 叠加    s : 保存当前帧 PNG
  q / Esc   : 退出
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TOOLS_DIR))

import infer_planning as ip          # 复用渲染 / 解码 / 加载函数
from data.dataset import MapTRDataset, collate_fn
from tools.planning_vis import CMD_NAMES, decode_planning

WINDOW_NAME = 'planning_interactive'

# (ego_status 原始维度索引, 字段名, 单位, 步进量)
EGO_FIELDS = [
    (0, 'ax', 'm/s2', 0.5),
    (1, 'ay', 'm/s2', 0.5),
    (5, 'yaw_rate', 'rad/s', 0.1),
    (6, 'vx', 'm/s', 1.0),
    (7, 'vy', 'm/s', 0.5),
    (9, 'yaw', 'rad', 0.1),
]
HINTS = 'n:next p:prev 1/2/3:cmd 0:auto [/]:field -/=:step `:reset g:gt s:save q:quit'

def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Interactive planning BEV + 6-camera viewer')
    p.add_argument('config', type=str)
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--stride', type=int, default=10, help='每隔多少原始样本取一帧')
    p.add_argument('--score-thresh', type=float, default=0.7)
    p.add_argument('--show-gt', action='store_true')
    p.add_argument('--save-dir', type=str, default='work_dirs/infer_planning_interactive')
    p.add_argument('--no-show', action='store_true')
    return p.parse_args(argv)

class State:
    def __init__(self, ds, indices, model, cfg):
        self.ds = ds
        self.indices = indices
        self.model = model
        self.cfg = cfg
        self.pos = 0                 # 在 indices 列表中的位置
        self.forced_cmd = -1         # -1=auto(argmax), 0/1/2 强制分支
        self.field_sel = 0           # EGO_FIELDS 下标
        self.ego_overrides = {}      # raw_idx -> 绝对值
        self.orig_idx = None
        self.batch = None
        self.base_ego = None         # pkl 原始 ego_status (numpy)
        self.pout = None
        self.cls_scores = None
        self.reg_preds = None

def forward(state):
    """把 ego_overrides 写进 batch, 重跑一次前向 (batch=1)."""
    batch = state.batch
    for raw_idx, val in state.ego_overrides.items():
        batch['ego_status'][0, raw_idx] = float(val)
    dev = state.cfg.device
    imgs = batch['imgs'].to(dev)
    K = batch['intrinsics'].to(dev)
    E = batch['extrinsics'].to(dev)
    with torch.no_grad():
        cls_scores, reg_preds, _, _, _ = state.model(imgs, K, E, batch=batch)
    state.pout = state.model._planning_out
    state.cls_scores = cls_scores
    state.reg_preds = reg_preds

def load_frame(state):
    """从 pkl 重新取一帧 (ego_overrides 清零), 并前向."""
    state.orig_idx = state.indices[state.pos]
    sample = state.ds[state.orig_idx]
    state.batch = collate_fn([sample])
    state.base_ego = state.batch['ego_status'][0].detach().cpu().numpy().copy()
    state.ego_overrides = {}
    forward(state)

def step_field(state, sign):
    raw_idx, name, unit, step = EGO_FIELDS[state.field_sel]
    cur = state.ego_overrides.get(raw_idx, float(state.base_ego[raw_idx]))
    state.ego_overrides[raw_idx] = cur + sign * step
    forward(state)

def decode_forced(pvis, forced_cmd):
    """强制展示某 command 分支: 覆盖 sel_cmd / sel_mode (仅可视化, 不重跑)."""
    if forced_cmd < 0:
        return pvis
    pvis = dict(pvis)
    pvis['sel_cmd'] = int(forced_cmd)
    pvis['sel_mode'] = int(np.argmax(pvis['mode_score'][forced_cmd]))
    return pvis

def draw_hud(bev_panel, state):
    raw_idx, name, unit, step = EGO_FIELDS[state.field_sel]
    base = float(state.base_ego[raw_idx])
    cur = state.ego_overrides.get(raw_idx, base)
    modified = raw_idx in state.ego_overrides
    cmd_str = CMD_NAMES[state.forced_cmd] if state.forced_cmd >= 0 else 'AUTO(argmax)'
    lines = [
        (f'Frame {state.pos + 1}/{len(state.indices)}  idx={state.orig_idx}', (220, 220, 220)),
        (f'CMD: {cmd_str}', (255, 0, 0) if state.forced_cmd >= 0 else (190, 190, 190)),
        (f'Field[{state.field_sel}]: {name} ({unit})', (200, 200, 200)),
        (f'  cur={cur:+.3f}  base={base:+.3f}  step={step}' + ('  *MOD' if modified else ''),
         (0, 255, 255) if modified else (170, 170, 170)),
        (HINTS, (120, 120, 120)),
    ]
    y = 70
    for text, color in lines:
        ip._put_text_box(bev_panel, text, (8, y), 0.40, color, thickness=1, alpha=0.6)
        y += 20

def render(state, args, mean, std, layout, num_slots):
    cfg = state.cfg
    pc_range = cfg.data.pc_range
    batch = state.batch

    pvis = decode_planning(state.pout, batch)
    pvis = decode_forced(pvis, state.forced_cmd)

    map_pred = []
    if getattr(state.model, 'head', None) is not None:
        map_pred = ip.decode_map_predictions(
            state.cls_scores[0], state.reg_preds[0],
            cfg.data.roi_size, pc_range, args.score_thresh)
    map_gt = []
    if args.show_gt and 'vectors' in batch:
        map_gt = ip.gt_vectors_to_ego(batch['vectors'][0], cfg.data.roi_size, pc_range)
    overlays = ip.collect_overlays(map_pred, map_gt, pvis, args.show_gt)

    imgs_cpu = batch['imgs'][0].detach().cpu()
    Ks = batch['intrinsics'][0].detach().cpu().numpy()
    Es = batch['extrinsics'][0].detach().cpu().numpy()
    n_avail = min(int(imgs_cpu.shape[0]), num_slots)
    dummy_flags = [True] * num_slots
    for ci in range(n_avail):
        dummy_flags[ci] = bool(torch.equal(imgs_cpu[ci], torch.zeros_like(imgs_cpu[ci])))
    labels = ip.resolve_camera_labels(state.ds, state.orig_idx, num_slots, dummy_flags)

    bev_w, bev_h, bev_y0 = layout['bev_w'], layout['bev_h'], layout['bev_y0']
    cam_w, cam_h, gap, cams_x = layout['cam_w'], layout['cam_h'], layout['gap'], layout['cams_x']
    canvas = np.full((layout['total_h'], layout['total_w'], 3), ip.COL_BG, dtype=np.uint8)

    bev_panel = canvas[bev_y0:bev_y0 + bev_h, 0:bev_w]
    ip.draw_bev_panel(bev_panel, pc_range, overlays, pvis=pvis, show_gt=args.show_gt)
    draw_hud(bev_panel, state)

    for ci in range(num_slots):
        row, col = divmod(ci, ip.CAM_COLS)
        cx = cams_x + col * (cam_w + gap)
        cy = row * (cam_h + gap)
        panel = canvas[cy:cy + cam_h, cx:cx + cam_w]
        if ci >= n_avail:
            panel[:] = ip.COL_BG
            ip._put_label(panel, f'{ci}: unused', x=8, y=24)
            continue
        ip.draw_camera_panel(
            panel, imgs_cpu[ci], Ks[ci], Es[ci], overlays, f'{ci}: {labels[ci]}',
            is_dummy=dummy_flags[ci], img_mean=mean, img_std=std)
    return canvas

def main(argv=None):
    args = parse_args(argv)
    from configs.loader import load_config

    cfg = load_config(args.config)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model, epoch = ip.load_model(cfg, args.checkpoint)
    ds = MapTRDataset(cfg.data.val_ann_file, cfg.data.data_root, cfg.data, is_train=False)
    indices = list(range(0, len(ds), args.stride))
    if not indices:
        raise RuntimeError('数据集为空, 无可浏览样本')
    print(f'[加载] {args.checkpoint} epoch={epoch}  planning_enabled={cfg.data.planning_enabled}')
    print(f'[数据] {len(ds)} 样本, 可浏览 {len(indices)} 帧 (stride={args.stride})')
    print(f'[按键] {HINTS}')

    pc_range = cfg.data.pc_range
    layout = ip.compute_layout(pc_range)
    mean = np.array(cfg.data.img_norm['mean'], dtype=np.float32).reshape(1, 1, 3)
    std = np.array(cfg.data.img_norm['std'], dtype=np.float32).reshape(1, 1, 3)
    num_slots = ip.CAM_ROWS * ip.CAM_COLS

    state = State(ds, indices, model, cfg)
    load_frame(state)

    show = not args.no_show
    if show:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    while True:
        canvas = render(state, args, mean, std, layout, num_slots)
        if not show:
            out = save_dir / f'frame_{state.orig_idx:04d}.png'
            cv2.imwrite(str(out), canvas)
            print(f'[保存] {out} (无显示环境, 仅存首帧)')
            break

        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKey(0) & 0xFF
        try:
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

        if key in (27, ord('q')):
            break
        elif key in (ord('n'), ord(' ')):
            state.pos = (state.pos + 1) % len(state.indices)
            load_frame(state)
        elif key == ord('p'):
            state.pos = (state.pos - 1) % len(state.indices)
            load_frame(state)
        elif key == ord('1'):
            state.forced_cmd = 0
        elif key == ord('2'):
            state.forced_cmd = 1
        elif key == ord('3'):
            state.forced_cmd = 2
        elif key in (ord('0'), ord('a')):
            state.forced_cmd = -1
        elif key == ord(']'):
            state.field_sel = (state.field_sel + 1) % len(EGO_FIELDS)
        elif key == ord('['):
            state.field_sel = (state.field_sel - 1) % len(EGO_FIELDS)
        elif key == ord('-'):
            step_field(state, -1)
        elif key == ord('='):
            step_field(state, +1)
        elif key == ord('`'):
            state.ego_overrides = {}
            forward(state)
        elif key == ord('g'):
            args.show_gt = not args.show_gt
        elif key == ord('s'):
            out = save_dir / f'frame_{state.orig_idx:04d}.png'
            cv2.imwrite(str(out), canvas)
            print(f'[保存] {out}')

    if show:
        cv2.destroyAllWindows()
    print('[退出]')

if __name__ == '__main__':
    main()