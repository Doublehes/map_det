"""从 ROS bag 读取 6 路相机图像 + 标定, 实时推理并可视化 (OpenCV).

与 tools/infer.py 的区别只在数据来源:
    infer.py     : 标注 pkl + 图像文件 + pkl 内参/外参
    infer_bag.py : ROS bag compressed images + tms3_block 标定

预处理与训练保持一致:
    原始图像 -> 虚拟针孔 remap(640x352, f=300) -> resize 176x320 -> normalize
    外参使用 ego(base_link) -> camera, 与训练 pkl 的 extrinsics 同义.

用法:
    conda run -n deeptouchpro python tools/infer_bag.py \
        --bag /home/flow/Code/bag_data/20260416_02_02.bag

    # 每 2 帧取 1 帧, 约可跟 bag 的 30Hz 实时
    ... --stride 2

    # 从第 500 个同步帧开始看 100 帧
    ... --start 500 --max-frames 100

依赖 (deeptouchpro 环境):
    pip install pycryptodomex python-gnupg rospkg catkin_pkg
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import infer as infer_vis                      # 复用可视化函数
from data.pipeline import normalize_image, resize_image, resize_intrinsics

# 训练 pkl 的 6 路相机按名字排序后的槽位顺序.
# BEV encoder 有 per-slot cams_embeds, 槽位顺序必须与训练一致:
#   pinhole_backward_left/mid/right, pinhole_forward_left/mid/right
SLOT_ORDER = ['mid_lb', 'mid_b', 'mid_rb', 'mid_lf', 'mid_f', 'mid_rf']

TRAIN_KEYS = {
    'mid_lb': 'pinhole_backward_left',
    'mid_b': 'pinhole_backward_mid',
    'mid_rb': 'pinhole_backward_right',
    'mid_lf': 'pinhole_forward_left',
    'mid_f': 'pinhole_forward_mid',
    'mid_rf': 'pinhole_forward_right',
}

DEFAULT_TOPICS = {
    '/camera79/compressed': 'mid_f',
    '/camera75/compressed': 'mid_lf',
    '/camera76/compressed': 'mid_lb',
    '/camera77/compressed': 'mid_rf',
    '/camera78/compressed': 'mid_rb',
    '/camera80/compressed': 'mid_b',
}

EMPTY_GT = {0: [], 1: []}
PRED_COLORS = infer_vis.PRED_COLORS


# ---------------------------------------------------------------- calibration
class CameraCalib:
    """加载 tms3_block 相机标定.

    yml 中 R 实际是 base_link -> camera, T 是相机在 base_link 下的位置.
    cam2base = [R.T, T], ego/base_link -> camera = inv(cam2base).
    与训练 pkl 里的 extrinsics 数值一致.
    """

    def __init__(self, calib_dir):
        self.calib_dir = Path(calib_dir)
        self.params = {cam: self._load_cam(cam) for cam in SLOT_ORDER}
        self.ego2cam = {}
        for cam in SLOT_ORDER:
            p = self.params[cam]
            cam2base = np.eye(4, dtype=np.float64)
            cam2base[:3, :3] = p['R'].T
            cam2base[:3, 3] = p['T']
            self.ego2cam[cam] = np.linalg.inv(cam2base).astype(np.float32)

    def _load_cam(self, cam):
        path = self.calib_dir / 'camera' / f'{cam}.yml'
        if not path.exists():
            raise FileNotFoundError(f'相机标定不存在: {path}')
        fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
        params = {
            'K': fs.getNode('K').mat(),
            'R': fs.getNode('R').mat(),
            'D': fs.getNode('D').mat().reshape(-1),
            'T': fs.getNode('T').mat().reshape(-1),
            'imgw': fs.getNode('imgw').real(),
            'imgh': fs.getNode('imgh').real(),
        }
        fs.release()
        if params['T'][2] > 10:  # 部分标定单位是 cm
            params['T'] = params['T'] * 0.01
        return params


class CameraRemapper:
    """复现 step1_bag_extract.ImageRemaper 的虚拟针孔 remap, 并缓存映射表."""

    def __init__(self, calib, norm_config):
        self.calib = calib
        v = norm_config['v_K']['F']
        self.fx, self.fy, self.cx, self.cy = [float(x) for x in v]
        self.norm_w, self.norm_h = [int(x) for x in norm_config['norm_size']]
        self._maps = {}

    @property
    def vK(self):
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32)

    def _build_maps(self, cam, src_shape):
        p = self.calib.params[cam]
        h, w = self.norm_h, self.norm_w
        us, vs = np.meshgrid(np.arange(w), np.arange(h))
        us = ((us - self.cx) / self.fx).reshape(1, -1)
        vs = ((vs - self.cy) / self.fy).reshape(1, -1)
        ones = np.ones_like(us)
        pixel_coords = np.concatenate([us, vs, ones], axis=0).astype(np.float32)

        camera_type = p.get('camera_type')
        if camera_type is None:
            camera_type = 'fish' if 'fish' in cam else 'mid'
        if camera_type == 'fish':
            new_coord, _ = cv2.fisheye.projectPoints(
                pixel_coords.T, np.zeros((3, 1)), np.zeros((3, 1)), p['K'], p['D'])
        else:
            new_coord, _ = cv2.projectPoints(
                pixel_coords.T, np.zeros((3, 1)), np.zeros((3, 1)), p['K'], p['D'])

        # 与参考实现一致: 投影坐标按 实际图像尺寸/标定尺寸 缩放
        scale_u = src_shape[0] / p['imgh']
        scale_v = src_shape[1] / p['imgw']
        map_x = np.float32((new_coord[:, 0, 0] * scale_u).reshape(h, w))
        map_y = np.float32((new_coord[:, 0, 1] * scale_v).reshape(h, w))
        return map_x, map_y

    def remap(self, cam, img):
        key = (cam, img.shape[0], img.shape[1])
        if key not in self._maps:
            self._maps[key] = self._build_maps(cam, img.shape[:2])
        map_x, map_y = self._maps[key]
        return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR)


# ------------------------------------------------------------------- bag I/O
def decode_compressed(msg):
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f'图像解码失败: format={getattr(msg, "format", "?")}')
    return img


def stamp_key(ts):
    return int(round(float(ts) * 1e6))


def collect_stamps(bag, topic_to_cam):
    stamps = {cam: [] for cam in set(topic_to_cam.values())}
    for topic, msg, _ in bag.read_messages(topics=list(topic_to_cam)):
        stamps[topic_to_cam[topic]].append(float(msg.header.stamp.to_sec()))
    for cam in stamps:
        stamps[cam].sort()
    return stamps


def build_synced_frames(stamps, main_cam, tol_ms, stride, start, max_frames):
    main_stamps = np.asarray(stamps[main_cam], dtype=np.float64)
    others = {cam: np.asarray(v, dtype=np.float64)
              for cam, v in stamps.items() if cam != main_cam}
    tol = tol_ms / 1000.0

    frames = []
    for i in range(0, len(main_stamps), stride):
        s = float(main_stamps[i])
        sel = {main_cam: s}
        ok = True
        for cam, arr in others.items():
            if arr.size == 0:
                ok = False
                break
            j = int(np.searchsorted(arr, s))
            cand = []
            if j < arr.size:
                cand.append(arr[j])
            if j > 0:
                cand.append(arr[j - 1])
            best = min(cand, key=lambda x: abs(x - s))
            if abs(best - s) > tol:
                ok = False
                break
            sel[cam] = float(best)
        if ok:
            frames.append(sel)

    if start > 0:
        frames = frames[start:]
    if max_frames > 0:
        frames = frames[:max_frames]
    return frames


def load_frame_images(bag, topic_to_cam, frames, verbose=True):
    """第二遍读取: 只解码被选中的消息, 按帧完整顺序 yield (idx, {cam: img})."""
    need = {cam: {} for cam in set(topic_to_cam.values())}
    for idx, sel in enumerate(frames):
        for cam, ts in sel.items():
            need[cam].setdefault(stamp_key(ts), []).append(idx)

    cams = list(SLOT_ORDER)
    pending = {}
    next_idx = 0
    total = len(frames)

    def ready(idx):
        return idx in pending and all(c in pending[idx] for c in cams)

    for topic, msg, _ in bag.read_messages(topics=list(topic_to_cam)):
        cam = topic_to_cam[topic]
        key = stamp_key(msg.header.stamp.to_sec())
        idxs = need[cam].pop(key, None)
        if not idxs:
            continue
        img = decode_compressed(msg)
        for idx in idxs:
            pending.setdefault(idx, {})[cam] = img

        while next_idx < total and ready(next_idx):
            data = pending.pop(next_idx)
            if verbose and next_idx % 50 == 0:
                print(f'[bag] 已解码 {next_idx}/{total} 帧')
            yield next_idx, data, total
            next_idx += 1

    if next_idx < total:
        skipped = total - next_idx
        print(f'[警告] {skipped} 帧数据不完整, 已跳过 (下一帧 idx={next_idx})')


# --------------------------------------------------------------- model input
def prepare_inputs(frame_imgs, remapper, calib, cfg):
    imgs, intrinsics, extrinsics = [], [], []
    for cam in SLOT_ORDER:
        remapped = remapper.remap(cam, frame_imgs[cam])
        img = remapped.astype(np.float32)
        orig_h, orig_w = img.shape[:2]

        img = resize_image(img, (cfg.data.img_h, cfg.data.img_w))
        img = normalize_image(img, cfg.data.img_norm['mean'], cfg.data.img_norm['std'])
        img = torch.from_numpy(img).permute(2, 0, 1).contiguous().float()

        K = resize_intrinsics(remapper.vK.copy(), (orig_h, orig_w),
                              (cfg.data.img_h, cfg.data.img_w))
        imgs.append(img)
        intrinsics.append(K.astype(np.float32))
        extrinsics.append(calib.ego2cam[cam])

    imgs = torch.stack(imgs, dim=0).unsqueeze(0)
    intrinsics = torch.from_numpy(np.stack(intrinsics, axis=0)).unsqueeze(0)
    extrinsics = torch.from_numpy(np.stack(extrinsics, axis=0)).unsqueeze(0)
    return imgs, intrinsics, extrinsics


# ------------------------------------------------------------------- display
def render_bev_activation(bev_feat, pred_lines, frame_idx):
    pc_min_x, pc_min_y, _, pc_max_x, pc_max_y, _ = infer_vis.cfg.data.pc_range
    bev_avg = bev_feat[0].mean(dim=0).cpu().numpy()
    bev_norm = (bev_avg - bev_avg.min()) / (bev_avg.max() - bev_avg.min() + 1e-6)
    bev_big = cv2.resize(bev_norm, (400, 200), interpolation=cv2.INTER_LINEAR)
    bev_color = cv2.applyColorMap((bev_big * 255).astype(np.uint8), cv2.COLORMAP_JET)

    for cls_id, lines in pred_lines.items():
        color = PRED_COLORS.get(cls_id, (200, 200, 200))
        for pts_list in lines:
            pts = np.asarray(pts_list, dtype=np.float32)
            if pts.shape[1] < 2:
                continue
            px = ((pts[:, 0] - pc_min_x) / (pc_max_x - pc_min_x) * 400).astype(np.int32)
            py = ((pc_max_y - pts[:, 1]) / (pc_max_y - pc_min_y) * 200).astype(np.int32)
            pix = np.stack([px, py], axis=1)
            cv2.polylines(bev_color, [pix], False, color, 1, lineType=cv2.LINE_AA)
            cv2.circle(bev_color, tuple(pix[0]), 2, color, -1)
    cv2.putText(bev_color, f'BEV Activation  idx={frame_idx}', (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return bev_color


def render_frame(imgs, intrinsics, extrinsics, pred_lines, pred_mask, bev_feat,
                 cam_names, frame_idx, total, score_thr, seg_thr, t_rel=None):
    cfg = infer_vis.cfg
    pw, ph = 520, 260
    gap = 15
    canvas_w = pw * 3 + gap * 2
    total_h = ph + gap + ph * 2 + 20
    canvas = np.zeros((total_h, canvas_w, 3), dtype=np.uint8)

    # 左上: BEV 预测 (bag 无 GT)
    infer_vis.draw_bev_panel(canvas[:ph, :pw], cfg.data.pc_range, EMPTY_GT, pred_lines)
    cv2.putText(canvas, 'bag: no GT', (8, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 140, 140), 1)

    # 中上: 预测分割掩码
    mid_slice = canvas[:ph, pw + gap:pw * 2 + gap]
    if pred_mask is not None:
        pred_bin = (pred_mask > seg_thr).astype(np.float32)
        infer_vis.draw_mask_panel(mid_slice, pred_bin, f'Pred Mask  >{seg_thr}', flip_v=False)
    else:
        infer_vis.draw_disabled_panel(mid_slice, 'Seg head disabled')

    # 右上: BEV 透视 (相机图像反向采样)
    mean = np.array(cfg.data.img_norm['mean'], dtype=np.float32)
    std = np.array(cfg.data.img_norm['std'], dtype=np.float32)
    imgs_bgr = []
    for ci in range(cfg.data.num_cams):
        img = imgs[0, ci].cpu().numpy().transpose(1, 2, 0)
        img = np.clip(img * std + mean, 0, 255).astype(np.uint8)
        imgs_bgr.append(np.ascontiguousarray(img))

    intrinsics_np = intrinsics[0].cpu().numpy()
    extrinsics_np = extrinsics[0].cpu().numpy()
    bev_warp = infer_vis.render_bev_perspective(
        imgs_bgr, intrinsics_np, extrinsics_np, cfg.data.pc_range, pw, ph)

    pc_min_x, pc_min_y, _, pc_max_x, pc_max_y, _ = cfg.data.pc_range
    for cls_id, lines in pred_lines.items():
        color = PRED_COLORS.get(cls_id, (200, 200, 200))
        for pts_list in lines:
            pts = np.asarray(pts_list, dtype=np.float32)
            if pts.shape[1] < 2:
                continue
            pix = infer_vis.world_to_panel(
                pts[:, :2], pc_min_x, pc_min_y, pc_max_x, pc_max_y, pw, ph)
            cv2.polylines(bev_warp, [pix], False, color, 2, lineType=cv2.LINE_AA)
            cv2.circle(bev_warp, tuple(pix[0]), 3, color, -1)
            cv2.circle(bev_warp, tuple(pix[-1]), 3, color, -1)
    cv2.putText(bev_warp, 'BEV Perspective  Pred(blue)', (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    canvas[:ph, pw * 2 + gap * 2:pw * 3 + gap * 2] = bev_warp

    # 下方: 6 路相机视图 + 预测线投影
    infer_vis.draw_cam_panels(
        canvas, imgs[0], intrinsics[0], extrinsics[0], EMPTY_GT, pred_lines,
        cam_names, start_y=ph + gap, cam_w=pw, cam_h=ph, gap=gap)

    title = (f'frame {frame_idx + 1}/{total}'
             + (f'  t={t_rel:.1f}s' if t_rel is not None else '')
             + f'  score>{score_thr}  seg>{seg_thr}  cams={",".join(cam_names)}')
    cv2.putText(canvas, title, (8, total_h - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 140, 140), 1)

    bev_act = render_bev_activation(bev_feat, pred_lines, frame_idx)
    return canvas, bev_act


# ---------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser('从 ROS bag 实时推理可视化')
    parser.add_argument('--bag', type=str,
                        default='/home/flow/Code/bag_data/20260416_02_02.bag')
    parser.add_argument('--config', type=str,
                        default='work_dirs/stage2_joint_freeze_ec2_e72_d3/config.py')
    parser.add_argument('--checkpoint', type=str,
                        default='work_dirs/stage2_joint_freeze_ec2_e72_d3/epoch_72.pth')
    parser.add_argument('--calib-dir', type=str,
                        default='/home/flow/Code/MilitaryModel/adt-wukong3/opt/config/calibration/tms3_block')
    parser.add_argument('--norm-config', type=str,
                        default='/home/flow/Code/MilitaryModel/maptracker_multiview/tools/data_line/norm_config_f300.yaml')
    parser.add_argument('--score-thresh', type=float, default=None,
                        help='默认使用 config.score_thr')
    parser.add_argument('--seg-thresh', type=float, default=0.4)
    parser.add_argument('--sync-tol-ms', type=float, default=40.0)
    parser.add_argument('--stride', type=int, default=3, help='每隔 N 个同步帧取 1 帧')
    parser.add_argument('--start', type=int, default=0, help='跳过前 N 个同步帧')
    parser.add_argument('--max-frames', type=int, default=0, help='0 表示处理全部')
    parser.add_argument('--wait-ms', type=int, default=1, help='cv2.waitKey 延时, 0=按键继续')
    parser.add_argument('--main-cam', type=str, default='mid_f')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--no-show', action='store_true', help='不弹窗, 仅用于无显示环境自检')
    args = parser.parse_args()

    try:
        import rosbag
    except ImportError as e:
        raise SystemExit(
            '无法导入 rosbag. 请在 deeptouchpro 环境安装:\n'
            '    pip install pycryptodomex python-gnupg rospkg catkin_pkg\n'
            f'原始错误: {e}')
    import yaml
    from configs.loader import load_config
    from models.maptr import MapTR

    cfg = load_config(args.config)
    if args.device:
        cfg.device = torch.device(args.device)
    infer_vis.cfg = cfg

    calib = CameraCalib(args.calib_dir)
    with open(args.norm_config, 'r') as f:
        norm_cfg = yaml.safe_load(f)
    remapper = CameraRemapper(calib, norm_cfg)

    print(f'[模型] {args.config}')
    model = MapTR(cfg.model).to(cfg.device)
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    state = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    from models.planning_head import check_planning_missing_keys
    check_planning_missing_keys(missing, require_planning_head=model.planning_head is not None)
    model.eval()
    print(f'[模型] 加载 {args.checkpoint}  epoch={ckpt.get("epoch", "?") if isinstance(ckpt, dict) else "?"}')
    if missing or unexpected:
        print(f'[模型] missing={len(missing)} unexpected={len(unexpected)}')

    score_thr = cfg.score_thr if args.score_thresh is None else args.score_thresh
    cam_names = list(SLOT_ORDER)
    print('[相机] 槽位顺序(与训练一致): ' + ', '.join(
        f'{i}:{c}/{TRAIN_KEYS[c]}' for i, c in enumerate(SLOT_ORDER)))

    print(f'[bag] {args.bag}')
    t0 = time.time()
    with rosbag.Bag(args.bag, 'r') as bag:
        stamps = collect_stamps(bag, DEFAULT_TOPICS)
        frames = build_synced_frames(
            stamps, args.main_cam, args.sync_tol_ms, args.stride,
            args.start, args.max_frames)
        print(f'[bag] 同步帧 {len(frames)}  (耗时 {time.time() - t0:.1f}s)')
        if not frames:
            print('[bag] 没有可用同步帧')
            return

        rendered = 0
        quit_flag = False
        base_ts = frames[0][args.main_cam]
        for idx, frame_imgs, total in load_frame_images(bag, DEFAULT_TOPICS, frames):
            t_start = time.time()
            imgs, intrinsics, extrinsics = prepare_inputs(frame_imgs, remapper, calib, cfg)

            with torch.no_grad():
                imgs = imgs.to(cfg.device)
                intrinsics = intrinsics.to(cfg.device)
                extrinsics = extrinsics.to(cfg.device)
                cls_scores, reg_preds, seg_preds, _, bev_feat = model(
                    imgs, intrinsics, extrinsics, batch=None)

            pred_lines = {0: [], 1: []}
            if cls_scores is not None:
                pred_lines, _ = infer_vis.decode_predictions(
                    cls_scores[0], reg_preds[0], cfg.data.roi_size,
                    cfg.data.pc_range, score_thr)
            pred_mask = seg_preds[0].sigmoid().cpu().numpy() if seg_preds is not None else None

            canvas, bev_act = render_frame(
                imgs.cpu(), intrinsics.cpu(), extrinsics.cpu(),
                pred_lines, pred_mask, bev_feat.cpu(), cam_names,
                idx, total, score_thr, args.seg_thresh,
                t_rel=frames[idx][args.main_cam] - base_ts)

            dt = time.time() - t_start
            n_lines = len(pred_lines[0]) + len(pred_lines[1])
            print(f'[推理] frame {idx + 1}/{total}  lines={n_lines}  {dt * 1000:.0f}ms')

            if not args.no_show:
                cv2.imshow('infer_bag', canvas)
                cv2.imshow('bev_act', bev_act)
                key = cv2.waitKey(args.wait_ms) & 0xFF
                if key in (27, ord('q')):
                    break
                if key == ord(' '):
                    while True:
                        key = cv2.waitKey(0) & 0xFF
                        if key in (27, ord('q')):
                            quit_flag = True
                            break
                        if key == ord(' '):
                            break
                if quit_flag:
                    break
            rendered += 1

        print(f'[完成] 渲染 {rendered} 帧')

    if not args.no_show:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
