"""
Stage-2 联合训练 + planning head 配置 (feature_source=map, 默认几何先验 anchor).

派生自 configs_4090/stage2_joint_freeze_ec2_e72_d3.py:
- 保留 map_det_head (det) + seg_head 训练, 冻结 backbone/BEV encoder/seg_head/heatmap_head
- 开启 planning_head; 规划分支特征与 map query 均 detach, 不回传 map_det_head
- 规划训练不做任何 BEV 几何增强 (dataset.__init__ 会断言 4 项全 0); 保留图像光度增强
- 使用有放回分层采样 PlanningCommandSampler (straight/left/right = 0.70/0.15/0.15)
- 加载 stage2 map 权重 (缺 planning_head.* 允许, 见 models/planning_head.py 断言策略)

使用:
    python train.py configs_4090/stage2_joint_freeze_ec2_e72_d3_planning_map.py
"""
import copy

from configs.default import config_default as base_cfg
from configs.loader import AttrDict, update_config

config_default = AttrDict(copy.deepcopy(base_cfg))

# ── 模型: 检测头 + 分割头, 关闭热力图头 ──
config_default.model.map_det_head.enabled = True
config_default.model.map_det_head.aux_loss = True
config_default.model.map_det_head.num_decoder_layers = 3
config_default.model.map_seg_head.enabled = True
config_default.model.heatmap_head.enabled = False
config_default.model.map_det_head.bev_feat_net.enabled = True

# ── planning head ──
config_default.model.planning_head.enabled = True
config_default.model.planning_head.feature_source = 'map'   # 'bev' | 'map' | 'both'
config_default.model.planning_head.anchor_path = ''         # 空=确定性几何弧形先验 fallback
config_default.model.planning_head.non_causal_oracle = True  # vel_steering[0]/accels[0] 为未来量

config_default.freeze_modules = ['backbone.', 'bev_encoder.', 'seg_head.', 'heatmap_head.']

# ── 数据: 关闭全部 BEV 几何增强 (规划训练硬约束) ──
config_default.data.batch_size = 16
config_default.data.bev_flip_prob = 0.0
config_default.data.bev_rot_angle = 0.0
config_default.data.bev_trans_x = 0.0
config_default.data.bev_trans_y = 0.0

# ── 训练入口 ──
config_default.work_dir = ''
config_default.pretrained = './work_dirs/stage2_joint_freeze_ec2_e72_d3/latest.pth'
config_default.freeze_backbone = False
config_default.num_epochs = 72
