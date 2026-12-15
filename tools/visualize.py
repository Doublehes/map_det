"""可视化数据集: BEV + BEV掩码 + 多相机图像上的GT线投影 (纯OpenCV)"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.dataset import MapTRDataset

cfg = None

CAT_NAMES = {0: 'guide_line', 1: 'boundary'}
CAT_COLORS = {0: (0, 255, 0), 1: (0, 0, 255)}  # BGR


def vectors_to_world(vec_dict, roi_size, pc_min_x, pc_min_y):
    """归一化 vector → 世界坐标 dict-of-lists"""
    out = {}
    for cls_id, arr in vec_dict.items():
        lines = []
        for i in range(arr.shape[0]):
            pts = arr[i, 0].copy()
            pts[:, 0] = pts[:, 0] * roi_size[0] + pc_min_x
            pts[:, 1] = pts[:, 1] * roi_size[1] + pc_min_y
            lines.append(pts)
        out[cls_id] = lines
    return out


def project_to_image(pts_3d, K, extr):
    """3D点(车辆坐标系) → 图像像素坐标"""
    if pts_3d.ndim == 2 and pts_3d.shape[1] == 2:
        z = np.zeros((pts_3d.shape[0], 1), dtype=np.float32)
        pts_3d = np.concatenate([pts_3d, z], axis=-1)
    N = pts_3d.shape[0]
    ones = np.ones((N, 1), dtype=np.float32)
    homo = np.concatenate([pts_3d, ones], axis=-1)
    cam_pts = (extr @ homo.T).T
    cam_pts = cam_pts[:, :3]
    valid = cam_pts[:, 2] > 0.001
    z = np.clip(cam_pts[:, 2:3], 1e-6, None)
    uv = (K @ np.concatenate([cam_pts[:, :2] / z, np.ones((N, 1))], axis=-1).T).T
    return uv[:, :2], valid


def render_heatmap_curve(soft_heatmap, vectors_raw, pc_range, save_path, idx, scene_name,
                         max_sigma=5.0):
    """保存热力图+剖面曲线的单独图片

    Layout:
        Top: heatmap 顺时针旋转90° (前向朝下, 左侧在左)
             横线标注 1/4(x=0m,青), 1/2(x=10m,黄), 3/4(x=20m,品红)
        Bottom: 3条横截面曲线, X轴与热力图左右对齐
        Info bar
    """
    pc_min_x, pc_min_y, _, pc_max_x, pc_max_y, _ = pc_range
    x_range = pc_max_x - pc_min_x
    y_range = pc_max_y - pc_min_y

    heat = soft_heatmap[0].numpy()
    heat_rot = heat.T[::-1, ::]
    hm_rows, hm_cols = heat_rot.shape  # (160, 80)

    slice_dists = [0.0, 10.0, 20.0]
    slice_colors = [(255, 255, 0), (0, 255, 255), (255, 0, 255)]
    slice_rows = [int((d - pc_min_x) / x_range * 160) for d in slice_dists]

    Y_LABEL_W = 70
    mr = 20
    HM_W, HM_H = 360, 720
    CV_H = 220
    INFO_H = 30
    MARGIN = 10
    GAP = 20
    total_W = MARGIN + Y_LABEL_W + HM_W + mr + MARGIN
    total_H = MARGIN + HM_H + GAP + CV_H + GAP + INFO_H

    canvas = np.zeros((total_H, total_W, 3), dtype=np.uint8)

    hm_left = MARGIN + Y_LABEL_W
    hm_top = MARGIN

    # ===== Top: rotated heatmap =====
    hm_raw = (heat_rot * 255).astype(np.uint8)
    hm_big = cv2.resize(hm_raw, (HM_W, HM_H), interpolation=cv2.INTER_LINEAR)
    hm_color = cv2.applyColorMap(hm_big, cv2.COLORMAP_JET)
    mask_white = hm_big < 0.05
    hm_color[mask_white] = (255, 255, 255)
    canvas[hm_top:hm_top + HM_H, hm_left:hm_left + HM_W] = hm_color

    for cls_id, lines in vectors_raw.items():
        color = CAT_COLORS.get(cls_id, (200, 200, 200))
        for pts_list in lines:
            pts = np.array(pts_list, dtype=np.float32)
            if pts.shape[1] < 2:
                continue
            xy = pts[:, :2]
            dx = ((pc_max_x - xy[:, 0]) / x_range * HM_H).astype(np.int32)
            dy = ((pc_max_y - xy[:, 1]) / y_range * HM_W).astype(np.int32)
            pix = np.stack([dy, dx], axis=1) + np.array([hm_left, hm_top])
            if cls_id == 0:
                for i in range(len(pix) - 1):
                    cv2.arrowedLine(canvas, tuple(pix[i]), tuple(pix[i + 1]),
                                    color, 1, tipLength=0.25)
            else:
                cv2.polylines(canvas, [pix], False, color, 1, lineType=cv2.LINE_AA)

    for i, (d, row_i, sc) in enumerate(zip(slice_dists, slice_rows, slice_colors)):
        line_y = hm_top + int((160 - row_i) / 160 * HM_H)
        for x in range(hm_left, hm_left + HM_W, 8):
            cv2.line(canvas, (x, line_y), (min(x + 4, hm_left + HM_W - 1), line_y), sc, 2)
        label = f'x={d:.0f}m'
        cv2.putText(canvas, label, (hm_left + HM_W - 70, line_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, sc, 1)

    cv2.putText(canvas, f'Soft Heatmap (rotated)  idx={idx}  {scene_name}',
                (hm_left + 5, hm_top + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(canvas, 'front (x=30m)',
                (hm_left + HM_W // 2 - 45, hm_top + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    cv2.putText(canvas, 'rear (x=-10m)', (hm_left + HM_W // 2 - 45, hm_top + HM_H - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    # ===== Bottom: cross-section curves (plot area aligns with heatmap edges) =====
    cv_top = MARGIN + HM_H + GAP
    mt, mb = 30, 45
    ph = CV_H - mt - mb
    pw = HM_W

    bg_left = hm_left
    bg_right = hm_left + HM_W
    cv2.rectangle(canvas, (bg_left, cv_top), (bg_right, cv_top + CV_H), (25, 25, 25), -1)

    for val, label in [(0.0, '0.0'), (0.25, ''), (0.5, '0.5'), (0.75, ''), (1.0, '1.0')]:
        gy = cv_top + mt + int((1.0 - val) * ph)
        cv2.line(canvas, (bg_left, gy), (bg_right, gy), (40, 40, 40), 1)
        if label:
            cv2.putText(canvas, label, (MARGIN + 2, gy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)

    for label, frac in [('left', 0), ('-5', 0.25), ('0', 0.5), ('5', 0.75), ('right', 1.0)]:
        gx = bg_left + int(frac * pw)
        cv2.line(canvas, (gx, cv_top + mt + ph), (gx, cv_top + mt + ph + 6), (80, 80, 80), 1)
        cv2.putText(canvas, label, (gx - 12, cv_top + mt + ph + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)

    cv2.putText(canvas, 'Cross-Section Profiles',
                (bg_left + 5, cv_top + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    for i, (d, row_i, sc) in enumerate(zip(slice_dists, slice_rows, slice_colors)):
        flip_row = np.clip(159 - row_i, 0, 159)
        vals = heat_rot[flip_row, :]
        pts = []
        for ci in range(hm_cols):
            v = vals[ci]
            cx = bg_left + int(ci / (hm_cols - 1) * pw)
            cy = cv_top + mt + int((1.0 - v) * ph)
            cy = int(np.clip(cy, cv_top + mt, cv_top + mt + ph))
            pts.append((cx, cy))

        for j in range(len(pts) - 1):
            cv2.line(canvas, pts[j], pts[j + 1], sc, 2, lineType=cv2.LINE_AA)

        mid_ci = hm_cols // 2
        cv2.circle(canvas, pts[mid_ci], 4, sc, -1)

    center_vals = [heat_rot[np.clip(159 - ri, 0, 159), hm_cols // 2] for ri in slice_rows]
    legend_y = cv_top + mt + ph + 22
    for i, (d, sc, cv_mid) in enumerate(zip(slice_dists, slice_colors, center_vals)):
        lx = bg_left + i * (pw // 3)
        cv2.line(canvas, (lx, legend_y), (lx + 25, legend_y), sc, 2)
        cv2.putText(canvas, f'x={d:.0f}m  c={cv_mid:.3f}',
                    (lx + 30, legend_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, sc, 1)

    # ===== Info bar =====
    info_y = cv_top + CV_H + GAP
    cv2.putText(canvas[info_y:],
                f'params: adaptive Gaussian  max_sigma={max_sigma:.1f}m',
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    return canvas


def visualize_sample(sample_idx, save_dir, is_train=False):
    dataset = MapTRDataset(
        ann_file=cfg.data.train_ann_file,
        data_root=cfg.data.data_root,
        cfg=cfg.data,
        is_train=is_train,
    )
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    pc_min_x, pc_min_y, _, pc_max_x, pc_max_y, _ = cfg.data.pc_range
    x_range = pc_max_x - pc_min_x  # 40
    y_range = pc_max_y - pc_min_y  # 20

    BEV_W, BEV_H = 800, 400       # BEV/掩码面板尺寸
    GAP = 20
    CANVAS_W = BEV_W * 2 + GAP     # 1620
    CAM_W, CAM_H = 530, 260
    CAM_GAP = 15

    if sample_idx == -1:
        print(f'Sample_idx is -1, visualize all {len(dataset)} samples')
        sample_idx = range(len(dataset))

    for idx in sample_idx:
        item = dataset[idx]
        sample = dataset.samples[idx]

        imgs = item['imgs']
        intrinsics = item['intrinsics']
        extrinsics = item['extrinsics']
        sem_mask = item.get('semantic_mask')
        soft_heatmap = item.get('soft_heatmap')
        vectors_raw = vectors_to_world(
            item['vectors'], cfg.data.roi_size, cfg.data.pc_range[0], cfg.data.pc_range[1])

        available_cams = sorted(k for k, v in sample['cams'].items() if v['img_fpath'] is not None)

        total_h = BEV_H + GAP + CAM_H * 2 + CAM_GAP + 20
        canvas = np.zeros((total_h, CANVAS_W, 3), dtype=np.uint8)

        # ========== BEV 俯视图 (左) ==========
        bev = canvas[:BEV_H, :BEV_W]

        # 网格
        for x in range(-10, 31, 5):
            px = int((x - pc_min_x) / x_range * BEV_W)
            cv2.line(bev, (px, 0), (px, BEV_H), (50, 50, 50), 1)
        for y in range(-10, 11, 5):
            py = int((pc_max_y - y) / y_range * BEV_H)
            cv2.line(bev, (0, py), (BEV_W, py), (50, 50, 50), 1)

        # 自车
        ex = int((0 - pc_min_x) / x_range * BEV_W)
        ey = int((pc_max_y - 0) / y_range * BEV_H)
        tri = np.array([
            [ex, ey - 10], [ex - 7, ey + 6], [ex + 7, ey + 6]
        ], dtype=np.int32)
        cv2.fillPoly(bev, [tri], (180, 180, 180))
        cv2.arrowedLine(bev, (ex, ey), (ex + 40, ey), (100, 100, 100), 2, tipLength=0.3)

        # GT 线 (guide_line 用箭头显示方向, boundary 用实线)
        for cls_id, lines in vectors_raw.items():
            color = CAT_COLORS.get(cls_id, (200, 200, 200))
            for pts_list in lines:
                pts = np.array(pts_list, dtype=np.float32)
                if pts.shape[1] < 2:
                    continue
                xy = pts[:, :2]
                col = ((xy[:, 0] - pc_min_x) / x_range * BEV_W).astype(np.int32)
                row = ((pc_max_y - xy[:, 1]) / y_range * BEV_H).astype(np.int32)
                pix = np.stack([col, row], axis=1)
                if cls_id == 0:
                    for i in range(len(pix) - 1):
                        cv2.arrowedLine(bev, tuple(pix[i]), tuple(pix[i + 1]),
                                        color, 2, tipLength=0.25)
                else:
                    cv2.polylines(bev, [pix], False, color, 2, lineType=cv2.LINE_AA)
                cv2.circle(bev, tuple(pix[0]), 4, color, -1)
                cv2.circle(bev, tuple(pix[-1]), 4, color, -1)

        cv2.putText(bev, f'BEV  idx={idx}  {sample["scene_name"]}', (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
        cv2.putText(bev, 'X(前)', (BEV_W - 50, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
        cv2.putText(bev, 'Y(左)', (4, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

        # ========== BEV 掩码 (右) ==========
        mask_panel = canvas[:BEV_H, BEV_W + GAP:BEV_W * 2 + GAP]

        if sem_mask is not None:
            sem_np = sem_mask.numpy()  # (num_classes, H, W)
            mask_panel[:] = (25, 25, 25)
            occupied = np.zeros((BEV_H, BEV_W), dtype=bool)
            for c in range(sem_np.shape[0]):
                ch = sem_np[c]
                disp = cv2.resize(ch, (BEV_W, BEV_H),
                                  interpolation=cv2.INTER_NEAREST)
                new = (disp > 0) & ~occupied
                color = CAT_COLORS.get(c, (200, 200, 200))
                for i in range(3):
                    mask_panel[..., i][new] = color[i]
                occupied |= (disp > 0)
            cv2.putText(mask_panel, f'BEV Mask (5x nearest)  shape={list(sem_np.shape)}', (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        else:
            mask_panel[:] = (25, 25, 25)
            cv2.putText(mask_panel, 'No mask (eval mode)', (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

        # ========== 相机视图 ==========
        mean = np.array(cfg.data.img_norm['mean'], dtype=np.float32)
        std = np.array(cfg.data.img_norm['std'], dtype=np.float32)
        cam_start_y = BEV_H + GAP
        num_cams = min(len(available_cams), cfg.data.num_cams)

        for ci in range(num_cams):
            row = ci // 3
            col = ci % 3
            cx = col * (CAM_W + CAM_GAP)
            cy = cam_start_y + row * (CAM_H + CAM_GAP)
            panel = canvas[cy:cy + CAM_H, cx:cx + CAM_W]

            # 反归一化
            img = imgs[ci].numpy().transpose(1, 2, 0)
            img = img * std + mean
            img = np.clip(img, 0, 255).astype(np.uint8)
            # img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = np.ascontiguousarray(img)

            # 投影 GT 线 (guide_line 用箭头显示方向)
            Ki = intrinsics[ci]
            extri = extrinsics[ci]
            for cls_id, lines in vectors_raw.items():
                color = CAT_COLORS.get(cls_id, (200, 200, 200))
                for pts_list in lines:
                    pts = np.array(pts_list, dtype=np.float32)
                    uv, valid = project_to_image(pts, Ki, extri)
                    if valid.sum() < 2:
                        continue
                    in_img = (uv[:, 0] >= 0) & (uv[:, 0] < cfg.data.img_w) & \
                             (uv[:, 1] >= 0) & (uv[:, 1] < cfg.data.img_h) & valid
                    if in_img.sum() < 2:
                        continue
                    uv_proj = uv[in_img].astype(np.int32)
                    if cls_id == 0:
                        for j in range(len(uv_proj) - 1):
                            cv2.arrowedLine(img, tuple(uv_proj[j]), tuple(uv_proj[j + 1]),
                                            color, 2, tipLength=0.25)
                    else:
                        cv2.polylines(img, [uv_proj], False, color, 2, lineType=cv2.LINE_AA)
                    cv2.circle(img, tuple(uv_proj[0]), 3, color, -1)
                    cv2.circle(img, tuple(uv_proj[-1]), 3, color, -1)

            img_resized = cv2.resize(img, (CAM_W, CAM_H), interpolation=cv2.INTER_LINEAR)
            panel[:] = img_resized
            cv2.putText(panel, f'{ci}: {available_cams[ci]}', (5, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        # ========== 拼接保存 ==========
        heat_canvas = render_heatmap_curve(
            soft_heatmap, vectors_raw, cfg.data.pc_range, "",
            idx, sample['scene_name'],
            max_sigma=getattr(cfg, 'heatmap_max_sigma', 5.0),
        ) if soft_heatmap is not None else None

        if heat_canvas is not None:
            hh, hw = heat_canvas.shape[:2]
            new_h = canvas.shape[0]
            new_w = int(hw * new_h / hh)
            heat_resized = cv2.resize(heat_canvas, (new_w, new_h))
            result = np.concatenate([canvas, heat_resized], axis=1)
        else:
            result = canvas

        flip_tag = 'FLIP' if item.get('flip', False) else 'NoFlip'
        rot_deg = np.degrees(item.get('rot_angle', 0.0))
        dx_val = item.get('dx', 0.0)
        dy_val = item.get('dy', 0.0)
        info = f'{flip_tag} rot={rot_deg:.1f} tx={dx_val:.2f} ty={dy_val:.2f}'
        cv2.putText(result, info, (canvas.shape[1] + 10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        out_path = Path(save_dir) / f'vis_{idx:04d}.png'
        # cv2.imwrite(str(out_path), result)
        cv2.imshow('result', result)
        cv2.waitKey(0)
        print(f'[可视化] 已保存 {out_path}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='MapTR数据可视化 (OpenCV)')
    parser.add_argument('config', type=str, help='配置文件路径')
    parser.add_argument('--indices', type=int, nargs='+', default=-1,
                        help='要可视化的样本索引')
    parser.add_argument('--save-dir', type=str, default='work_dirs/vis',
                        help='保存目录')
    parser.add_argument('--is-train', action='store_true', default=False,
                        help='使用训练模式 (包含分割掩码)')
    args = parser.parse_args()

    from configs.loader import load_config
    cfg = load_config(args.config)

    visualize_sample(args.indices, args.save_dir, args.is_train)
