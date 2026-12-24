"""规划优先的单帧推理可视化: 左侧竖版 BEV + 右侧 2x3 六相机视图.

- BEV 方向: +X 朝上 (车前方), +Y 朝左 (车左侧), 13 px/m
- 同一张 BEV 与六张相机图上同时叠加 map 检测结果 (细、暗) 与 planning 结果 (主次分明)
- 只输出一张拼接图: [BEV] | [6 camera panels]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.dataset import MapTRDataset, collate_fn
from data.planning_utils import resolve_planning_enabled
from models.maptr import MapTR
from models.planning_head import check_planning_missing_keys
from tools.planning_vis import CMD_NAMES, decode_planning

# ---- layout -----------------------------------------------------------------
BEV_SCALE = 13.0          # px per meter (x and y equal, no anisotropic stretch)
CAM_W, CAM_H = 520, 260
CAM_GAP = 15
CAM_COLS, CAM_ROWS = 3, 2
WINDOW_NAME = 'planning_infer'

# ---- colors (BGR) -----------------------------------------------------------
COL_BG = (25, 25, 25)
COL_GRID = (50, 50, 50)
COL_MAP_PRED = (20, 70, 120)     # dark amber/orange, thin (distinct from planning blue)
COL_MAP_GT = (0, 255, 0)         # green, thin
COL_PLAN_SEL = (255, 0, 0)       # bright blue, thick
COL_PLAN_MODE = (110, 70, 0)     # dim blue, thin
COL_PLAN_OTHER = (90, 90, 90)    # gray, thin
COL_PLAN_GT = (0, 255, 0)        # green, thick
COL_CAR = (180, 180, 180)
COL_AXIS = (120, 120, 120)
COL_LABEL = (190, 190, 190)

FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---- CLI --------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Planning-centric BEV + 6-camera inference visualization')
    parser.add_argument('config', type=str, help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='包含 planning_head 的 checkpoint')
    parser.add_argument('--num-samples', type=int, default=10,
                        help='最多显示的帧数')
    parser.add_argument('--stride', type=int, default=10,
                        help='每隔多少个原始样本取一帧 (默认 10, 与 infer.py 抽样一致)')
    parser.add_argument('--score-thresh', type=float, default=0.7,
                        help='地图检测 query 分数阈值')
    parser.add_argument('--show-gt', action='store_true',
                        help='叠加地图 GT 与规划 GT (绿色)')
    parser.add_argument('--save-dir', type=str, default='work_dirs/infer_planning',
                        help='PNG 保存目录')
    parser.add_argument('--no-show', action='store_true',
                        help='只保存 PNG, 不打开窗口 (无显示环境用)')
    args = parser.parse_args(argv)
    if args.num_samples <= 0:
        parser.error('--num-samples 必须为正整数')
    if args.stride <= 0:
        parser.error('--stride 必须为正整数')
    return args


# ---- loading ----------------------------------------------------------------

def load_model(cfg, checkpoint):
    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f'checkpoint 不存在: {ckpt_path}')
    if getattr(cfg.model, 'planning_head', None) is None or \
            not cfg.model.planning_head.get('enabled', False):
        raise RuntimeError('配置未启用 model.planning_head.enabled, 无法运行 infer_planning.py')

    cfg.data.planning_enabled = resolve_planning_enabled(cfg.model)
    model = MapTR(cfg.model).to(cfg.device)
    if getattr(model, 'planning_head', None) is None:
        raise RuntimeError('模型未构建 planning_head, 请检查配置')

    ckpt = torch.load(str(ckpt_path), map_location='cpu')
    state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    missing, _ = model.load_state_dict(state, strict=False)
    check_planning_missing_keys(missing, require_planning_head=True)
    model.eval()
    epoch = ckpt.get('epoch', '?') if isinstance(ckpt, dict) else '?'
    return model, epoch


def build_loader(cfg, stride):
    ds = MapTRDataset(cfg.data.val_ann_file, cfg.data.data_root, cfg.data, is_train=False)
    indices = list(range(0, len(ds), stride))
    if not indices:
        raise RuntimeError('数据集为空, 无可显示样本')
    subset = Subset(ds, indices)
    loader = DataLoader(subset, batch_size=1, shuffle=False,
                        num_workers=2, collate_fn=collate_fn)
    return ds, indices, loader


# ---- decoding ---------------------------------------------------------------

def decode_map_predictions(cls_scores, reg_preds, roi_size, pc_range, score_thresh):
    """map 检测 query -> 米制 ego 折线列表 (仅保留过阈值的 query)."""
    cls = cls_scores.sigmoid().detach().cpu().numpy()
    reg = reg_preds.detach().cpu().numpy()
    roi = np.array([roi_size[0], roi_size[1]], dtype=np.float32)
    lines = []
    for qi in range(cls.shape[0]):
        if float(cls[qi].max()) < score_thresh:
            continue
        line = reg[qi].astype(np.float32).copy() * roi
        line[:, 0] += pc_range[0]
        line[:, 1] += pc_range[1]
        lines.append(line)
    return lines


def _to_numpy(x):
    if hasattr(x, 'detach'):
        x = x.detach()
    if hasattr(x, 'cpu'):
        x = x.cpu()
    if hasattr(x, 'numpy'):
        x = x.numpy()
    return np.asarray(x)


def gt_vectors_to_ego(vec_dict, roi_size, pc_range):
    """batch['vectors'][0] (归一化 GT) -> 米制 ego 折线列表."""
    lines = []
    if not vec_dict:
        return lines
    roi = np.array([roi_size[0], roi_size[1]], dtype=np.float32)
    for _, arr in vec_dict.items():
        arr = _to_numpy(arr)
        if arr.size == 0 or arr.ndim < 2:
            continue
        if arr.ndim == 4:      # (N, 2, P, 2) -> 只取第一个方向排列
            arr = arr[:, 0]
        elif arr.ndim == 2:    # (P, 2) -> 单条线
            arr = arr[None]
        if arr.ndim != 3:
            continue
        for line in arr:
            pts = np.asarray(line, dtype=np.float32)[:, :2].copy()
            if pts.shape[0] < 2:
                continue
            pts[:, 0] = pts[:, 0] * roi[0] + pc_range[0]
            pts[:, 1] = pts[:, 1] * roi[1] + pc_range[1]
            lines.append(pts)
    return lines


def collect_overlays(map_pred, map_gt, pvis, show_gt):
    """返回按绘制顺序排列的 [(pts_xy, color, width), ...]; 后画的在上层."""
    overlays = []
    if show_gt:
        for line in map_gt:
            overlays.append((line, COL_MAP_GT, 1))
    for line in map_pred:
        overlays.append((line, COL_MAP_PRED, 1))

    plan_abs = pvis['plan_abs']            # (3, 6, 7, 2)
    mode_score = pvis['mode_score']        # (3, 6)
    sel_cmd, sel_mode = pvis['sel_cmd'], pvis['sel_mode']

    # 其他 command: 各画其最优 mode 一条灰线
    for cmd in range(plan_abs.shape[0]):
        if cmd == sel_cmd:
            continue
        best_mode = int(np.argmax(mode_score[cmd]))
        overlays.append((plan_abs[cmd, best_mode], COL_PLAN_OTHER, 1))
    # 选中 command: 其余 mode 暗蓝细线
    for mode in range(plan_abs.shape[1]):
        if mode == sel_mode:
            continue
        overlays.append((plan_abs[sel_cmd, mode], COL_PLAN_MODE, 1))
    # 最终选中的那条轨迹
    overlays.append((plan_abs[sel_cmd, sel_mode], COL_PLAN_SEL, 2))
    if show_gt and pvis.get('has_gt') and pvis.get('gt_abs') is not None:
        overlays.append((pvis['gt_abs'], COL_PLAN_GT, 2))
    return overlays


# ---- geometry ---------------------------------------------------------------

def compute_layout(pc_range):
    x_span = float(pc_range[3] - pc_range[0])
    y_span = float(pc_range[4] - pc_range[1])
    bev_w = int(round(y_span * BEV_SCALE))
    bev_h = int(round(x_span * BEV_SCALE))
    cam_block_w = CAM_COLS * CAM_W + (CAM_COLS - 1) * CAM_GAP
    cam_block_h = CAM_ROWS * CAM_H + (CAM_ROWS - 1) * CAM_GAP
    cams_x = bev_w + CAM_GAP
    total_w = cams_x + cam_block_w
    total_h = max(bev_h, cam_block_h)
    return {
        'bev_w': bev_w,
        'bev_h': bev_h,
        'bev_y0': (total_h - bev_h) // 2,
        'cams_x': cams_x,
        'cam_w': CAM_W,
        'cam_h': CAM_H,
        'gap': CAM_GAP,
        'total_w': total_w,
        'total_h': total_h,
    }


def bev_uv(pts, pc_range, pw, ph):
    """ego 坐标 (x 前, y 左) -> 新方向 BEV 像素: +X 朝上, +Y 朝左."""
    pts = np.asarray(pts, dtype=np.float64)[:, :2]
    x_min, y_min, _, x_max, y_max, _ = [float(v) for v in pc_range]
    col = (y_max - pts[:, 1]) / (y_max - y_min) * pw
    row = (x_max - pts[:, 0]) / (x_max - x_min) * ph
    return np.stack([col, row], axis=1)


def project_to_cam(pts_xy, K, extr, z_plane=-0.1, z_eps=1e-3):
    """ego 平面点 (默认 z=-0.1m) -> 相机像素 uv, 并返回相机前方有效掩码."""
    pts = np.asarray(pts_xy, dtype=np.float64)[:, :2]
    n = pts.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=bool)
    hom = np.concatenate([
        pts, np.full((n, 1), z_plane, dtype=np.float64),
        np.ones((n, 1), dtype=np.float64),
    ], axis=1)
    cam = hom @ np.asarray(extr, dtype=np.float64).T
    z = cam[:, 2]
    valid = np.isfinite(z) & (z > z_eps)
    uv = np.full((n, 2), np.nan, dtype=np.float64)
    if valid.any():
        proj = cam[valid, :3] @ np.asarray(K, dtype=np.float64).T
        uv[valid, 0] = proj[:, 0] / z[valid]
        uv[valid, 1] = proj[:, 1] / z[valid]
    return uv, valid


def clip_segment(p0, p1, xmin, ymin, xmax, ymax):
    """Liang-Barsky 浮点线段裁剪; 返回 (q0, q1) 或 None."""
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    if not (np.isfinite(x0) and np.isfinite(y0) and np.isfinite(x1) and np.isfinite(y1)):
        return None
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0),
                 (-dy, y0 - ymin), (dy, ymax - y0)):
        if p == 0.0:
            if q < 0.0:
                return None
            continue
        r = q / p
        if p < 0.0:
            if r > t1:
                return None
            if r > t0:
                t0 = r
        else:
            if r < t0:
                return None
            if r < t1:
                t1 = r
    if t0 > t1:
        return None
    return (x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy)


def _round_pt(pt, w, h):
    x = int(round(min(max(float(pt[0]), 0.0), float(w - 1))))
    y = int(round(min(max(float(pt[1]), 0.0), float(h - 1))))
    return x, y


def draw_polyline_clipped(panel, uv, valid, color, width):
    """只按原始相邻点对逐段裁剪绘制, 不跨无效/画外点连线."""
    if uv is None or len(uv) < 2:
        return
    h, w = panel.shape[:2]
    uv = np.asarray(uv, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    for i in range(len(uv) - 1):
        if not (valid[i] and valid[i + 1]):
            continue
        seg = clip_segment(uv[i], uv[i + 1], 0.0, 0.0, float(w - 1), float(h - 1))
        if seg is None:
            continue
        p0 = _round_pt(seg[0], w, h)
        p1 = _round_pt(seg[1], w, h)
        if p0 == p1:
            continue
        cv2.line(panel, p0, p1, color, width, lineType=cv2.LINE_AA)


# ---- rendering --------------------------------------------------------------

def _draw_grid(panel, pc_range):
    h, w = panel.shape[:2]
    x_min, y_min, _, x_max, y_max, _ = [float(v) for v in pc_range]
    # 竖直网格线: 常数 y -> 列坐标 (y 向左增大 => y_max 在最左)
    y0 = int(np.ceil(y_min / 5.0) * 5)
    y1 = int(np.floor(y_max / 5.0) * 5)
    for y in range(y0, y1 + 1, 5):
        col = int(round((y_max - y) / (y_max - y_min) * w))
        col = min(max(col, 0), w - 1)
        cv2.line(panel, (col, 0), (col, h - 1), COL_GRID, 1)
    # 水平网格线: 常数 x -> 行坐标 (x 向上增大 => x_max 在最上)
    x0 = int(np.ceil(x_min / 5.0) * 5)
    x1 = int(np.floor(x_max / 5.0) * 5)
    for x in range(x0, x1 + 1, 5):
        row = int(round((x_max - x) / (x_max - x_min) * h))
        row = min(max(row, 0), h - 1)
        cv2.line(panel, (0, row), (w - 1, row), COL_GRID, 1)


def _put_text_box(panel, text, org, scale, color, thickness=1, pad=2, alpha=0.6):
    """Draw text once over a translucent dark box (ASCII only, no ghost outline)."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = int(org[0]), int(org[1])
    x0 = max(0, x - pad)
    y0 = max(0, y - th - pad)
    x1 = min(panel.shape[1] - 1, x + tw + pad)
    y1 = min(panel.shape[0] - 1, y + base + pad)
    overlay = panel.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), COL_BG, -1)
    cv2.addWeighted(overlay, alpha, panel, 1.0 - alpha, 0, panel)
    cv2.putText(panel, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def _draw_bev_status(panel, pvis, show_gt):
    """BEV 右上角: 选中 command / mode 以及 (可选) GT command."""
    if pvis is None:
        return
    sel_cmd = int(pvis['sel_cmd'])
    sel_mode = int(pvis['sel_mode'])
    cmd_name = CMD_NAMES[sel_cmd] if 0 <= sel_cmd < len(CMD_NAMES) else str(sel_cmd)
    lines = [(f'CMD: {cmd_name} M{sel_mode}', COL_LABEL)]
    if show_gt and pvis.get('has_gt') and pvis.get('gt_cmd') is not None:
        gt_cmd = int(pvis['gt_cmd'])
        gt_name = CMD_NAMES[gt_cmd] if 0 <= gt_cmd < len(CMD_NAMES) else str(gt_cmd)
        lines.append((f'GT: {gt_name}', COL_PLAN_GT))
    scale, thickness = 0.42, 1
    w = panel.shape[1]
    y = 22
    for text, color in lines:
        (tw, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
        x = w - 6 - tw
        _put_text_box(panel, text, (x, y), scale, color,
                      thickness=thickness, alpha=0.65)
        y += 24


def _draw_bev_legend(panel, show_gt):
    """BEV 底部紧凑颜色图例 (色线段 + ASCII 标签)."""
    h = panel.shape[0]
    rows = [
        [(COL_MAP_PRED, 1, 'Map'), (COL_PLAN_SEL, 2, 'Sel'), (COL_PLAN_MODE, 1, 'Alt')],
        [(COL_PLAN_OTHER, 1, 'Other')] + ([(COL_PLAN_GT, 2, 'GT')] if show_gt else []),
    ]
    scale, line_h = 0.36, 20
    y_bottom = h - 6
    box_h = line_h * len(rows) + 6
    overlay = panel.copy()
    cv2.rectangle(overlay, (2, y_bottom - box_h), (panel.shape[1] - 3, y_bottom),
                  COL_BG, -1)
    cv2.addWeighted(overlay, 0.65, panel, 0.35, 0, panel)
    for ri, row in enumerate(rows):
        y = y_bottom - box_h + 16 + ri * line_h
        x = 8
        for color, width, text in row:
            cv2.line(panel, (x, y - 4), (x + 14, y - 4), color, width, lineType=cv2.LINE_AA)
            x += 18
            cv2.putText(panel, text, (x, y), FONT, scale, COL_LABEL, 1, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(text, FONT, scale, 1)
            x += tw + 12


def draw_bev_panel(panel, pc_range, overlays, pvis=None, show_gt=False):
    panel[:] = COL_BG
    _draw_grid(panel, pc_range)
    w, h = panel.shape[1], panel.shape[0]
    for pts, color, width in overlays:
        uv = bev_uv(pts, pc_range, w, h)
        valid = np.all(np.isfinite(uv), axis=1)
        draw_polyline_clipped(panel, uv, valid, color, width)

    # 自车 (0,0): +X 朝上, 三角和箭头都朝上
    origin = bev_uv(np.array([[0.0, 0.0]], dtype=np.float64), pc_range, w, h)[0]
    ex, ey = int(round(origin[0])), int(round(origin[1]))
    cv2.arrowedLine(panel, (ex, ey - 10), (ex, ey - 42), COL_AXIS, 2, tipLength=0.32)
    tri = np.array([[ex, ey - 12], [ex - 7, ey + 6], [ex + 7, ey + 6]], dtype=np.int32)
    cv2.fillPoly(panel, [tri], COL_CAR)

    # 左上角小型方向指示: X 向上, Y 向左
    ax, ay = 26, 40
    cv2.arrowedLine(panel, (ax, ay), (ax, ay - 24), COL_AXIS, 1, tipLength=0.3)
    cv2.putText(panel, 'X', (ax + 5, ay - 14), FONT, 0.4, COL_LABEL, 1, cv2.LINE_AA)
    cv2.arrowedLine(panel, (ax, ay), (ax - 20, ay), COL_AXIS, 1, tipLength=0.3)
    cv2.putText(panel, 'Y', (ax - 20, ay + 14), FONT, 0.4, COL_LABEL, 1, cv2.LINE_AA)

    _draw_bev_status(panel, pvis, show_gt)
    _draw_bev_legend(panel, show_gt)


def _put_label(panel, text, x=8, y=20):
    _put_text_box(panel, text, (x, y), 0.45, COL_LABEL, thickness=1, alpha=0.6)


def draw_camera_panel(panel, img_t, K, extr, overlays, label,
                      is_dummy=False, img_mean=None, img_std=None):
    """img_t: (3, H, W) 归一化 tensor (CPU); panel 由调用方切片, 原地绘制."""
    ph, pw = panel.shape[:2]
    if is_dummy:
        panel[:] = COL_BG
        _put_label(panel, label, x=8, y=24)
        return

    img = img_t.detach().cpu().numpy().transpose(1, 2, 0)
    img = np.clip(img * img_std + img_mean, 0, 255).astype(np.uint8)
    base = cv2.resize(np.ascontiguousarray(img), (pw, ph), interpolation=cv2.INTER_LINEAR)
    panel[:] = base

    src_h, src_w = img.shape[:2]
    sx, sy = pw / float(src_w), ph / float(src_h)
    for pts, color, width in overlays:
        uv, valid = project_to_cam(pts, K, extr)
        if valid.any():
            uv_panel = uv * np.array([sx, sy], dtype=np.float64)
            draw_polyline_clipped(panel, uv_panel, valid, color, width)
    _put_label(panel, label)


def resolve_camera_labels(ds, orig_idx, num_slots, dummy_flags):
    """按 dataset 的加载顺序 (sorted camera names) 生成标签; 不一致时退回 camN."""
    sample = ds.samples[orig_idx]
    cams = sample.get('cams', {}) if isinstance(sample, dict) else {}
    names = sorted(k for k, v in cams.items() if v.get('img_fpath') is not None)
    real_count = sum(1 for ci in range(num_slots) if not dummy_flags[ci])
    if len(names) == real_count:
        labels = list(names) + ['dummy'] * (num_slots - len(names))
    else:
        labels = [f'cam{ci}' for ci in range(num_slots)]
    return labels[:num_slots]


# ---- main -------------------------------------------------------------------

def main(argv=None):
    args = parse_args(argv)
    from configs.loader import load_config

    cfg = load_config(args.config)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model, epoch = load_model(cfg, args.checkpoint)
    ds, indices, loader = build_loader(cfg, args.stride)
    print(f'[加载] {args.checkpoint} epoch={epoch}  planning_enabled={cfg.data.planning_enabled}')
    print(f'[数据] {len(ds)} 样本, 显示 {min(args.num_samples, len(indices))} 帧 (stride={args.stride})')

    pc_range = cfg.data.pc_range
    layout = compute_layout(pc_range)
    total_w, total_h = layout['total_w'], layout['total_h']
    bev_w, bev_h, bev_y0 = layout['bev_w'], layout['bev_h'], layout['bev_y0']
    cam_w, cam_h, gap, cams_x = layout['cam_w'], layout['cam_h'], layout['gap'], layout['cams_x']

    mean = np.array(cfg.data.img_norm['mean'], dtype=np.float32).reshape(1, 1, 3)
    std = np.array(cfg.data.img_norm['std'], dtype=np.float32).reshape(1, 1, 3)
    num_slots = CAM_ROWS * CAM_COLS

    show = not args.no_show
    if show:
        try:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        except cv2.error as exc:
            print(f'[警告] 无法创建窗口 ({exc}); 改为只保存 PNG')
            show = False

    rendered = 0
    for k, batch in enumerate(loader):
        if rendered >= args.num_samples:
            break
        orig_idx = indices[k]

        imgs = batch['imgs'].to(cfg.device)
        intrinsics = batch['intrinsics'].to(cfg.device)
        extrinsics = batch['extrinsics'].to(cfg.device)

        with torch.no_grad():
            cls_scores, reg_preds, _, _, _ = model(
                imgs, intrinsics, extrinsics, batch=batch)

        pout = getattr(model, '_planning_out', None)
        if pout is None:
            print(f'[警告] idx={orig_idx} planning_head 无输出, 跳过')
            continue
        pvis = decode_planning(pout, batch)

        map_pred = []
        if getattr(model, 'head', None) is None:
            print(f'[警告] idx={orig_idx} 检测头已禁用, 仅显示规划结果')
        else:
            map_pred = decode_map_predictions(
                cls_scores[0], reg_preds[0], cfg.data.roi_size, pc_range, args.score_thresh)

        map_gt = []
        if args.show_gt and 'vectors' in batch:
            map_gt = gt_vectors_to_ego(batch['vectors'][0], cfg.data.roi_size, pc_range)

        overlays = collect_overlays(map_pred, map_gt, pvis, args.show_gt)

        imgs_cpu = batch['imgs'][0].detach().cpu()
        Ks = batch['intrinsics'][0].detach().cpu().numpy()
        Es = batch['extrinsics'][0].detach().cpu().numpy()
        n_avail = min(int(imgs_cpu.shape[0]), num_slots)
        dummy_flags = [True] * num_slots
        for ci in range(n_avail):
            dummy_flags[ci] = bool(torch.equal(imgs_cpu[ci], torch.zeros_like(imgs_cpu[ci])))
        labels = resolve_camera_labels(ds, orig_idx, num_slots, dummy_flags)

        canvas = np.full((total_h, total_w, 3), COL_BG, dtype=np.uint8)
        draw_bev_panel(canvas[bev_y0:bev_y0 + bev_h, 0:bev_w], pc_range, overlays,
                       pvis=pvis, show_gt=args.show_gt)

        for ci in range(num_slots):
            row, col = divmod(ci, CAM_COLS)
            cx = cams_x + col * (cam_w + gap)
            cy = row * (cam_h + gap)
            panel = canvas[cy:cy + cam_h, cx:cx + cam_w]
            if ci >= n_avail:
                panel[:] = COL_BG
                _put_label(panel, f'{ci}: unused', x=8, y=24)
                continue
            label = f'{ci}: {labels[ci]}'
            draw_camera_panel(
                panel, imgs_cpu[ci], Ks[ci], Es[ci], overlays, label,
                is_dummy=dummy_flags[ci], img_mean=mean, img_std=std)

        out_path = save_dir / f'planning_{orig_idx:04d}.png'
        if not cv2.imwrite(str(out_path), canvas):
            raise RuntimeError(f'PNG 保存失败: {out_path}')
        print(f'[保存] {out_path}  shape={canvas.shape}  '
              f'cmd={pvis["sel_cmd"]} mode={pvis["sel_mode"]}')
        rendered += 1

        if show:
            try:
                cv2.imshow(WINDOW_NAME, canvas)
                key = cv2.waitKey(1) & 0xFF
            except cv2.error as exc:
                print(f'[警告] 无法显示窗口 ({exc}); 后续只保存 PNG')
                show = False
                continue
            if key in (27, ord('q')):
                break
            try:
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                pass

    if show:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    print(f'[完成] 共 {rendered} 张, 保存至 {save_dir}')


if __name__ == '__main__':
    main()
