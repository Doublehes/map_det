import torch
import copy

try:
    import torch_npu  # noqa: F401  注册 NPU 后端
except ImportError:
    pass


def _select_device():
    """自动选择训练设备: NPU > CUDA > CPU"""
    if hasattr(torch, 'npu') and torch.npu.is_available():
        return torch.device('npu:0')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


class AttrDict(dict):
    def __getattr__(self, key):
        if key in self:
            return self[key]
        raise AttributeError(key)

    def __setattr__(self, key, val):
        self[key] = val


def update_config(config, update_items):
    for k, v in update_items.items():
        if isinstance(v, dict):
            update_config(config[k], update_items[k])
        else:
            config[k] = v


# ══════════════════════════════════════════════════
#  默认配置
# ══════════════════════════════════════════════════

# 基础配置
device = _select_device()
num_cams = 6
bev_h = 40
bev_w = 80
pc_range = [-10, -10, -3, 30, 10, 5]
img_h = 176
img_w = 320
batch_size = 2
num_workers = 4
cat2id = {'guide_line': 0, 'boundary': 1}
num_classes = len(cat2id)
canvas_size = (80, 160)
num_points = 16

data = AttrDict({
    # ── 数据 ──
    # 'data_root': "/home/flow/Code/data_small/trainlabel_line_data_multiview",
    # 'train_ann_file': "/home/flow/Code/data_small/trainlabel_line_multiview/sample_own_map_infos_merge_extra_train_len27139.pkl",
    # 'val_ann_file': "/home/flow/Code/data_small/trainlabel_line_multiview/sample_own_map_infos_merge_extra_val_len272.pkl",
    # 'val_ann_file': "/home/flow/Code/data_small/trainlabel_line_multiview/x30_jialing_road.pkl",

    'data_root': "/mnt/hard_disk/data/trainlabel_line_data_multiview",
    'val_ann_file':   "/mnt/hard_disk/data/trainlabel_line_multiview/origin_label/owndata_line_only/tms_dazu_2026_halfscene.pkl",
    'cat2id': cat2id,
    'num_classes': num_classes,
    'num_points': num_points,
    'img_h': img_h,
    'img_w': img_w,
    'img_org_h': 352,
    'img_org_w': 640,
    'num_cams': num_cams,
    'img_norm': dict(mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0]),
    'pc_range': pc_range,
    'roi_size': (40, 20),
    'bev_h': bev_h,
    'bev_w': bev_w,
    'canvas_size': canvas_size,
    'batch_size': batch_size,
    'num_workers': num_workers,

    # ######### bev augmentation #########
    'bev_flip_prob': 0.0,    # BEV 左右翻转概率, 0=关闭, 0.5=50%
    'bev_rot_angle': 0.0,    # BEV 最大旋转角度(度), 0=关闭
    'bev_trans_x': 0.0,       # BEV 最大平移距离(米), x方向, 0=关闭
    'bev_trans_y': 0.0,       # BEV 最大平移距离(米), y方向, 0=关闭
})

num_feat_levels = 2
fpn_out_channels = 256
bev_embed_dims = 256
model = AttrDict({
    'img_backbone': AttrDict({
        'type': 'resnet',
        'depth': 50,
        'weights': '',   # 本地权重路径, 空=用 torchvision 默认(需外网或缓存)
        'fpn': AttrDict({
            'in_channels': [512, 1024, 2048],
            'out_channels': fpn_out_channels,
        }),
        'num_feat_levels': num_feat_levels,
    }),

    'bev_encoder': AttrDict({
        'type': 'bevformer',
        'num_cams': num_cams,
        'pc_range': pc_range,
        'bev_h': bev_h,
        'bev_w': bev_w,
        'img_h': img_h,
        'img_w': img_w,

        'fpn_out_channels': fpn_out_channels,  # input projection
        'num_points_in_pillar': 4,
        'bev_embed_dims': bev_embed_dims,
        'num_feat_levels': num_feat_levels,
        'num_layers': 1,
        'num_heads': 8,
        'num_sampling_points': 8,
        'dropout': 0.1,
        'ffn_channels': 512,

        # 性能相关实现开关 (默认向量化, 与原实现数值等价)
        'point_sampling_impl': 'vectorized',   # 'vectorized' | 'legacy'
        'cross_attn_impl': 'vectorized',       # 'vectorized' | 'legacy'
        'cross_attn_len_bucket': 0,            # 0=动态; >0 时长度向上对齐到桶
        'cross_attn_cam_grouping': True,       # 按相机可见 query 数分组, 避免 padding 浪费
    }),

    'map_det_head': AttrDict({
        'enabled': True,
        'type': 'maptr',
        'num_classes': num_classes,
        'num_queries': 32,
        'num_points': num_points,
        'embed_dims': 256,
        'bev_embed_dims': bev_embed_dims,
        'num_heads': 8,
        'num_decoder_layers': 1,
        'dropout': 0.1,
        'ffn_channels': 512,

        # 解码头参考点 / head 结构开关
        'ref_init': 'mlp',          # 'mlp' | 'learnable' | 'line'（直线 grid 初始化 + 可学习）
        'predict_refine': False,    # False=绝对回归(现状); True=delta 细化(类 MapTR)
        'different_heads': False,   # False=各层共享 cls/reg head; True=每层独立

        'bev_feat_net': AttrDict({
            'enabled': False,     # 默认关闭, 需显式开启
            'type': 'residual',   # 目前仅支持 residual
            'num_layers': 2,      # 残差块数量
            'hidden_dims': 256,   # 建议 = embed_dims, 不等时末端自动加 1x1 投影
        }),

        'matcher_cls_weight': 5.0,
        'matcher_reg_weight': 50.0,
        'loss_cls_weight': 5.0,
        'loss_reg_weight': 50.0,
        'focal_gamma': 2.0,
        'focal_alpha': 0.25,
        'l1_beta': 0.01,
        'aux_loss': False,   # 多层解码时是否每层监督, 需显式开启
        'aux_weight': 1.0,   # 中间层损失权重, 最后一层恒为 1.0

        # One-to-Many 辅助分支配置
        'one2many_num_aux_queries': 0,  # 辅助 Query 数量（训练专用，推理时不参与）
        'one2many_k': 5,                  # 每条 GT 匹配的最近 Query 数
        'one2many_loss_weight': 1.0,     # 辅助分支 loss 权重

        # SGQ 架构开关 (False=原版MapTR, True=Scatter-and-Gather Query)
        'use_sgq': False,
        'point_pos_encoding': 'legacy',  # 'legacy' | 'dab'（DAB/MapQR 标准 sine PE）
        'gather_mlp_dims': 512,         # Gather MLP 隐藏层维度
        'gather_residual': 'none',      # Gather 残差模式: 'none'=无残差 / 'mean'=点均值残差 / 'identity'=实例query残差(对齐原版MapQR)
    }),
    'map_seg_head': AttrDict({
        'enabled': True,
        'type': 'mapseg',
        'bev_embed_dims': bev_embed_dims,
        'num_classes': num_classes,
        'loss_seg_weight': 100.0,
        'loss_dice_weight': 1.0,
        'focal_gamma': 2.0,
        'focal_alpha': 0.25,
    }),
    'heatmap_head': AttrDict({
        'enabled': True,
        'bev_embed_dims': bev_embed_dims,
        'loss_heatmap_weight': 10.0,
        'loss_threshold': 0.05,
        'loss_beta': 0.01,
    }),
    # ── 规划头 (默认关闭, 不影响现有训练/评测行为) ──
    'planning_head': AttrDict({
        'enabled': False,
        'feature_source': 'map',    # 'bev' | 'map' | 'both'
        'num_command': 3,           # 语义序 [0=直, 1=左, 2=右]
        'num_mode': 6,
        'ego_fut_ts': 6,            # 0.5s 步长 → 3s
        'num_bev_levels': 1,        # BEVFeatureEncoder stride-2 下采样层数 (40x80 → 20x40 = 800 token)
        'embed_dims': 256,
        'num_heads': 8,
        'dropout': 0.0,
        'ffn_channels': 512,
        'num_decoder_layers': 1,
        'anchor_path': '',          # 空=确定性几何弧形先验 fallback; 非空=加载离线 kmeans .npy (3,6,6,2)
        'pc_range': pc_range,       # 用于把米制 anchor 归一化到 BEV [0,1]
        'non_causal_oracle': True,  # 当前帧 vel_steering[0]/accels[0] 属未来量
        'loss_cls_weight': 0.5,
        'loss_reg_weight': 1.0,
        'loss_status_weight': 1.0,
        'loss_cmd_weight': 0.2,
        'loss_div_weight': 0.1,
        'div_margin': 1.0,          # diversity loss: 终点两两距离 hinge margin (m)
        'cmd_balance': [0.70, 0.15, 0.15],  # 语义序 [直, 左, 右] 分层采样配额
    }),
})



config_default = AttrDict({
    'data': data,
    'model': model,

    # ── 训练超参数 ──
    'num_epochs': 3,
    'seed': None,   # None=保持旧行为; int=固定 random/numpy/torch 种子
    'lr': 5e-4,
    'backbone_lr_mult': 0.1,
    'weight_decay': 1e-2,
    'grad_clip_max_norm': 35.0,
    'scheduler': 'cosine',
    'lr_milestones': [1, 2, 3],
    'lr_gamma': 0.1,
    'warmup_iters': 500,
    'warmup_ratio': 1.0 / 3,
    'min_lr_ratio': 1e-2,
    'log_interval': 50,

    # ── 训练入口配置 (原 CLI 参数) ──
    'work_dir': '',          # 空=未指定, train.py 自动以配置文件名为 work_dir
    'pretrained': '',        # 预训练权重路径, 空=不加载
    'freeze_backbone': False,  # 冻结 backbone
    'resume': '',            # 恢复训练的 checkpoint, 空=不恢复
    'eval_interval': 1,      # 每 N 个 epoch 评测一次
    'checkpoint_interval': 6,  # 每 N 个 epoch 保存一次 checkpoint

    # ── 冻结配置 ──
    'freeze_modules': [],   # 冻结的模块前缀列表, 空=不冻结. 例: ['backbone.', 'bev_encoder.', 'seg_head.', 'heatmap_head.'] = 只训练检测头

    # ── 评测 ──
    'score_thr': 0.3,
    'eval_thresholds': [0.5, 1.0, 1.5],

    # ── 性能 / 兼容性开关 (默认关闭, 不影响原有训练行为) ──
    'amp': False,              # 混合精度 (NPU/CUDA 自适应)
    'amp_dtype': 'float16',    # 'float16' | 'bfloat16'
    'npu_jit_compile': False,  # 仅 NPU: torch.npu.set_compile_mode(jit_compile=True)
    'worker_num_threads': 1,   # DataLoader worker 内 torch 线程数 (两平台生效)
})

# 派生字段
config_default['device'] = device


# ══════════════════════════════════════════════════
#  配置变体
# ══════════════════════════════════════════════════
config_tiny = AttrDict(copy.deepcopy(config_default))
config_tiny.num_queries = 16
config_tiny.num_points = 8
config_tiny.num_epochs = 5
