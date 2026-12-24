import pickle
import sys
import copy
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from shapely.geometry import LineString
from torch.utils.data import Dataset
import torch
import random

MAPTR_DIR = str(Path(__file__).resolve().parent.parent / '../MapTracker')
if MAPTR_DIR not in sys.path:
    sys.path.insert(0, MAPTR_DIR)

from .pipeline import (
    normalize_image, resize_image, resize_intrinsics,
    vectorize_map, rasterize_map, compute_soft_heatmap
)
from .planning_utils import (
    build_planning_gt, build_ego_status, raw_to_semantic_cmd,
)

import random as _random


def _photo_metric_distortion(img, brightness_delta=32, contrast_range=(0.5, 1.5),
                              saturation_range=(0.5, 1.5), hue_delta=18):
    """像素级光度增强: brightness, contrast, saturation, hue (不影响 3D 信息)"""
    # 随机亮度
    if _random.randint(0, 1):
        delta = _random.uniform(-brightness_delta, brightness_delta)
        img += delta

    mode = _random.randint(0, 1)
    # mode=1 时先做对比度
    if mode == 1 and _random.randint(0, 1):
        alpha = _random.uniform(*contrast_range)
        img *= alpha

    # BGR → HSV
    img_hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)

    # 随机饱和度
    if _random.randint(0, 1):
        img_hsv[..., 1] *= _random.uniform(*saturation_range)

    # 随机色相
    if _random.randint(0, 1):
        img_hsv[..., 0] += _random.uniform(-hue_delta, hue_delta)
        img_hsv[..., 0][img_hsv[..., 0] > 360] -= 360
        img_hsv[..., 0][img_hsv[..., 0] < 0] += 360

    # HSV → BGR
    img = cv2.cvtColor(img_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    # mode=0 时后做对比度
    if mode == 0 and _random.randint(0, 1):
        alpha = _random.uniform(*contrast_range)
        img *= alpha

    return img


class MapTRDataset(Dataset):
    """MapTR数据集: 从pkl加载多视角图像 + 道路线标注"""

    def __init__(self, ann_file, data_root, cfg, is_train=True):
        self.cfg = cfg
        self.data_root = Path(data_root)
        self.is_train = is_train

        with open(ann_file, 'rb') as f:
            self.samples = pickle.load(f)

        # ── 规划头开关 (单一数据源: 由 cfg.model.planning_head.enabled 推导后写入 cfg.data) ──
        self.planning_enabled = bool(getattr(cfg, 'planning_enabled', False))
        self.cmd_targets = None
        if self.planning_enabled:
            # 规划训练不做 BEV 几何增广: 断言 4 个几何参数全 0 (保留图像光度增强)
            for key in ('bev_flip_prob', 'bev_rot_angle', 'bev_trans_x', 'bev_trans_y'):
                val = float(getattr(cfg, key, 0.0))
                if abs(val) > 1e-8:
                    raise AssertionError(
                        f'规划训练要求 {key}=0 (不做 BEV 几何增广), 当前={val}')
            # 采样器 / loss 共用的样本级语义 command 目标
            self.cmd_targets = [
                raw_to_semantic_cmd(
                    int(np.asarray(s['planning_commands']).reshape(-1)[0]))
                for s in self.samples
            ]

        print(f'[MapTRDataset] 加载 {len(self.samples)} 个样本'
              + (' [planning_enabled]' if self.planning_enabled else ''))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """返回一个样本: 多相机图像 + 内参外参 + 向量化线 + 分割掩码(训练)"""
        sample = self.samples[idx]

        do_flip = False
        rot_angle = 0.0
        dx, dy = 0.0, 0.0
        need_copy = False
        if self.is_train and random.random() < getattr(self.cfg, 'bev_flip_prob', 0.0):
            sample = copy.deepcopy(sample)
            need_copy = True
            do_flip = True
            pc1 = self.cfg.pc_range[1]
            for cls_id in sample['map_geom']:
                for line in sample['map_geom'][cls_id]:
                    for pt in line:
                        pt[1] = -pt[1]

        if self.is_train:
            max_angle = getattr(self.cfg, 'bev_rot_angle', 0.0)
            if max_angle > 0 and random.random() < 0.5:
                angle_deg = random.uniform(-max_angle, max_angle)
                rot_angle = np.radians(angle_deg)
                if not need_copy:
                    sample = copy.deepcopy(sample)
                    need_copy = True
                c, s = np.cos(rot_angle), np.sin(rot_angle)
                pc0, pc1 = self.cfg.pc_range[0], self.cfg.pc_range[1]
                for cls_id in sample['map_geom']:
                    for line in sample['map_geom'][cls_id]:
                        for pt in line:
                            x, y = pt[0], pt[1]
                            pt[0] = x * c - y * s
                            pt[1] = x * s + y * c

        if self.is_train:
            trans_x = getattr(self.cfg, 'bev_trans_x', 0.0)
            trans_y = getattr(self.cfg, 'bev_trans_y', 0.0)
            if (trans_x > 0 or trans_y > 0) and random.random() < 0.5:
                dx = random.uniform(-trans_x, trans_x) if trans_x > 0 else 0.0
                dy = random.uniform(-trans_y, trans_y) if trans_y > 0 else 0.0
                if not need_copy:
                    sample = copy.deepcopy(sample)
                    need_copy = True
                for cls_id in sample['map_geom']:
                    for line in sample['map_geom'][cls_id]:
                        for pt in line:
                            pt[0] += dx
                            pt[1] += dy

        if need_copy:
            x_min, y_min, _, x_max, y_max, _ = self.cfg.pc_range
            for cls_id in list(sample['map_geom'].keys()):
                new_lines = []
                for line in sample['map_geom'][cls_id]:
                    filtered = [pt for pt in line if x_min <= pt[0] <= x_max and y_min <= pt[1] <= y_max]
                    if len(filtered) >= 2:
                        new_lines.append(filtered)
                sample['map_geom'][cls_id] = new_lines

        imgs, intrinsics, extrinsics = self._load_images(sample)
        map_vectors = self._load_map(sample)

        ret = {
            'imgs': imgs,                     # (6, 3, 176, 320)
            'intrinsics': intrinsics,          # (6, 3, 3)
            'extrinsics': extrinsics,          # (6, 4, 4)
            'vectors': map_vectors,            # dict {cls_id: (N, 2, 16, 2)}
            'token': sample['token'],
            'scene_name': sample['scene_name'],
            'sample_idx': sample['sample_idx'],
        }

        ret['semantic_mask'] = self._load_semantic_mask(sample, map_vectors)  # (1, 80, 160)

        if getattr(self.cfg, 'compute_heatmap', True):
            ret['soft_heatmap'] = self._load_soft_heatmap(sample, map_vectors)  # (1, 80, 160)

        ret['flip'] = do_flip
        ret['rot_angle'] = rot_angle
        ret['dx'] = dx
        ret['dy'] = dy

        if self.planning_enabled:
            # 规划 GT: 直接取原始字段 (规划训练不做任何镜像/几何增广)
            gt = build_planning_gt(sample)
            ego_status, ego_status_valid = build_ego_status(sample)
            ret['plan_delta_gt'] = torch.from_numpy(gt['plan_delta_gt'])      # (6, 2) float32
            ret['plan_abs_gt'] = torch.from_numpy(gt['plan_abs_gt'])          # (7, 2) float32
            ret['cmd_gt'] = int(gt['cmd_gt'])                                 # 语义序 0=直/1=左/2=右
            ret['ego_status'] = torch.from_numpy(ego_status)                  # (10,) float32
            ret['ego_status_valid'] = torch.from_numpy(ego_status_valid)      # (10,) float32

        return ret

    def _load_images(self, sample):
        """
        加载多相机图像, 统一按相机名排序, 不足6个补dummy

        样本可能有4或6个相机, 统一输出到6个槽位
        dummy相机(零图像 + 远距离外参)在BEV编码时被valid_mask过滤掉
        """
        num_cams = self.cfg.num_cams
        available = {}
        for cam_name, cam_data in sample['cams'].items():
            if cam_data['img_fpath'] is not None:
                available[cam_name] = cam_data

        sorted_cam_names = sorted(available.keys())
        # sorted_cam_names = available.keys()

        imgs, intrinsics_list, extrinsics_list = [], [], []
        for cam_name in sorted_cam_names:
            cam_data = available[cam_name]
            img_path = self.data_root / cam_data['img_fpath']
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = img.astype(np.float32)
            orig_h, orig_w = img.shape[:2]

            # resize + photometric augmentation (train only) + normalize
            img = resize_image(img, (self.cfg.img_h, self.cfg.img_w))
            if self.is_train:
                img = _photo_metric_distortion(img)
            img = normalize_image(img, self.cfg.img_norm['mean'], self.cfg.img_norm['std'])
            img = torch.from_numpy(img).permute(2, 0, 1)

            K = np.array(cam_data['intrinsics'], dtype=np.float32).copy()
            K = resize_intrinsics(K, (orig_h, orig_w), (self.cfg.img_h, self.cfg.img_w))

            extr = np.array(cam_data['extrinsics'], dtype=np.float32).copy()

            imgs.append(img)
            intrinsics_list.append(K)
            extrinsics_list.append(extr)

        # 不足 num_cams 的补 dummy (零图像 + identity内参 + 远处外参)
        while len(imgs) < num_cams:
            dummy_img = torch.zeros((3, self.cfg.img_h, self.cfg.img_w), dtype=torch.float32)
            dummy_K = np.eye(3, dtype=np.float32)
            dummy_extr = np.array([
                [0, -1, 0, 1000000],
                [0, 0, -1, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 1]
            ], dtype=np.float32)
            imgs.append(dummy_img)
            intrinsics_list.append(dummy_K)
            extrinsics_list.append(dummy_extr)

        imgs = torch.stack(imgs[:num_cams], dim=0)
        intrinsics = np.stack(intrinsics_list[:num_cams], axis=0)
        extrinsics = np.stack(extrinsics_list[:num_cams], axis=0)
        return imgs, intrinsics, extrinsics

    def _load_map(self, sample):
        map_geoms = {i: [] for i in range(self.cfg.num_classes)}
        pc0, pc1 = self.cfg.pc_range[0], self.cfg.pc_range[1]
        for cls_id_s, lines in sample['map_geom'].items():
            cls_id = int(cls_id_s)
            if cls_id not in map_geoms:
                continue
            for line in lines:
                if len(line) >= 2:
                    pts = np.array(line, dtype=np.float32)
                    pts[:, 0] -= pc0
                    pts[:, 1] -= pc1
                    map_geoms[cls_id].append(LineString(pts[:, :2]))

        vectors = vectorize_map(
            map_geoms,
            roi_size=self.cfg.roi_size,    # (40, 20)
            num_points=self.cfg.num_points, # 16
            normalize=True,
            permute={1},  # 仅boundary做方向增强; guide_line保留原始方向
        )
        return vectors

    def _load_semantic_mask(self, sample, vectors=None):
        """将向量线栅格化为分割掩码 (辅助监督)"""
        if vectors is None:
            vectors = self._load_map(sample)
        sem_mask = rasterize_map(
            vectors,
            canvas_size=self.cfg.canvas_size,  # (80, 160) = (H=行/Y, W=列/X)
            roi_size=self.cfg.roi_size,        # (40, 20)
            thickness=2,
            num_classes=self.cfg.num_classes,
        )
        return torch.from_numpy(sem_mask).float().flip(dims=[1])

    def _load_soft_heatmap(self, sample, vectors=None):
        """计算BEV自适应高斯热力图: sigma=min(d_center+d_boundary, 5m)"""
        if vectors is None:
            vectors = self._load_map(sample)
        heatmap = compute_soft_heatmap(
            vectors,
            canvas_size=self.cfg.canvas_size,
            roi_size=self.cfg.roi_size,
            max_sigma=getattr(self.cfg, 'heatmap_max_sigma', 5.0),
        )
        return torch.from_numpy(heatmap).float().flip(dims=[1])


def collate_fn(batch):
    """将batch内多个样本合并为一个batch tensor

    图像/内参/外参: stack → (B, 6, ...)
    向量线: 保持dict格式, 每个样本一个 {cls_id: tensor(N, 2, 16, 2)}
    """
    imgs = torch.stack([b['imgs'] for b in batch], dim=0)
    intrinsics = torch.from_numpy(np.stack([b['intrinsics'] for b in batch], axis=0))
    extrinsics = torch.from_numpy(np.stack([b['extrinsics'] for b in batch], axis=0))

    vec_list = []
    for b in batch:
        v = b['vectors']
        cls_vecs = {}
        for cid, arr in v.items():
            cls_vecs[int(cid)] = torch.from_numpy(arr)
        vec_list.append(cls_vecs)

    ret = {
        'imgs': imgs,                    # (B, 6, 3, 176, 320)
        'intrinsics': intrinsics,        # (B, 6, 3, 3)
        'extrinsics': extrinsics,        # (B, 6, 4, 4)
        'vectors': vec_list,             # list of dict
        'token': [b['token'] for b in batch],
        'scene_name': [b['scene_name'] for b in batch],
    }

    if 'semantic_mask' in batch[0]:
        sem_masks = torch.stack([b['semantic_mask'] for b in batch], dim=0)
        ret['semantic_mask'] = sem_masks  # (B, 1, 80, 160)

    if 'soft_heatmap' in batch[0]:
        heatmaps = torch.stack([b['soft_heatmap'] for b in batch], dim=0)
        ret['soft_heatmap'] = heatmaps  # (B, 1, 80, 160)

    # 保留 Python 值, 供 BEVTransform 使用 (避免 tensor->bool 同步)
    ret['flip'] = [bool(b.get('flip', False)) for b in batch]
    ret['rot_angle'] = [float(b.get('rot_angle', 0.0)) for b in batch]
    ret['dx'] = [float(b.get('dx', 0.0)) for b in batch]
    ret['dy'] = [float(b.get('dy', 0.0)) for b in batch]

    # 规划字段: 条件添加 (兼容未启用 planning 的数据集 / 推理旧数据)
    if 'ego_status' in batch[0]:
        ret['ego_status'] = torch.stack(
            [torch.as_tensor(b['ego_status'], dtype=torch.float32) for b in batch], dim=0)
        ret['ego_status_valid'] = torch.stack(
            [torch.as_tensor(b['ego_status_valid'], dtype=torch.float32) for b in batch], dim=0)
        ret['plan_delta_gt'] = torch.stack(
            [torch.as_tensor(b['plan_delta_gt'], dtype=torch.float32) for b in batch], dim=0)
        ret['plan_abs_gt'] = torch.stack(
            [torch.as_tensor(b['plan_abs_gt'], dtype=torch.float32) for b in batch], dim=0)
        # cmd_gt 是 Python int, 不能 stack; 使用 long
        ret['cmd_gt'] = torch.tensor(
            [int(b['cmd_gt']) for b in batch], dtype=torch.long)
    return ret
