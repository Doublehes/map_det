"""Planning head (地图条件开环自车轨迹预测).

对应设计文档 docs/planning_head_design.md §1/§4.
- 18 个 mode query = 3 command (语义序 [0=直,1=左,2=右]) × 6 mode
- 共享一套 decoder 参数 + 无 mode-query self-attn (SparseDrive 式共享主干)
- 特征源三选一: feature_source in {'bev','map','both'}; both 时 serial cross-attn (BEV-first)
- 输出: plan_cls (B,3,6) | plan_delta (B,3,6,6,2) | cmd_logits (B,3) | plan_status (B,10)
- GT 监督只作用于 GT command 分支的 6 个 mode + WTA best mode
"""
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.planning_utils import (
    NUM_COMMAND, EGO_FUT_TS, fallback_planning_anchors,
)
from .losses import focal_loss


def check_planning_missing_keys(missing_keys, require_planning_head):
    """strict=False 加载点统一断言: 若要求含规划头, missing 中不得有 planning_head.* 键.

    覆盖 plan_anchor buffer (register_buffer(persistent=True) → 进 state_dict).
    """
    if not require_planning_head:
        return
    missing = [k for k in (missing_keys or []) if str(k).startswith('planning_head.')]
    if missing:
        raise RuntimeError(
            'checkpoint 缺少 planning_head 参数 (旧 checkpoint 不能用于规划评测/推理): '
            f'{missing[:8]} ... 共 {len(missing)} 个')


# ──────────────────────────────────────────────────────────────
# 位置编码 / 特征编码器
# ──────────────────────────────────────────────────────────────

class SinusoidalPE2D(nn.Module):
    """2D 正弦位置编码: 输入归一化 xy in [0,1] (or any real), 输出 (..., embed_dims).

    x / y 各占 embed_dims//2 维; 使用 DAB 风格 base=10000, scale=2*pi.
    """

    def __init__(self, embed_dims, base=10000.0, scale=2.0 * math.pi):
        super().__init__()
        if embed_dims % 4 != 0:
            raise ValueError(f'embed_dims 需为 4 的倍数: {embed_dims}')
        self.embed_dims = embed_dims
        self.half_dim = embed_dims // 2
        self.base = float(base)
        self.scale = float(scale)

    def _encode_1d(self, pos):
        # pos: (...)
        dim = self.half_dim
        dim_t = torch.arange(dim, device=pos.device, dtype=torch.float32)
        dim_t = self.base ** (2 * (dim_t // 2) / dim)
        e = (pos.float() * self.scale).unsqueeze(-1) / dim_t
        return torch.stack(
            (e[..., 0::2].sin(), e[..., 1::2].cos()), dim=-1).flatten(-2)

    def forward(self, xy):
        # xy: (..., 2)
        x = xy[..., 0]
        y = xy[..., 1]
        return torch.cat([self._encode_1d(x), self._encode_1d(y)], dim=-1)


class EgoEncoder(nn.Module):
    """ego_status(10) → ego_feature(embed_dims)."""

    def __init__(self, embed_dims, in_dims=10, hidden_dims=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dims, hidden_dims),
            nn.LayerNorm(hidden_dims),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dims, embed_dims),
        )

    def forward(self, ego_status):
        return self.net(ego_status)


class BEVFeatureEncoder(nn.Module):
    """BEV dense feature (B,C,H,W) → token (B,H'*W',D).

    - num_levels 个 stride-2 conv 下采样 (默认 1: 40x80 → 20x40 = 800 token)
    - 通道数从输入 shape 读取校验; H/W 动态计算
    - 2D 正弦 PE 按正确 BEV 轴: H → y (20m, y+ 在顶部), W → x (40m)
    - 用 GroupNorm 避免 BatchNorm running stats 依赖 batch/冻结状态
    """

    def __init__(self, embed_dims, num_levels=1, ffn_channels=512):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_levels = int(num_levels)
        layers = []
        for _ in range(self.num_levels):
            layers += [
                nn.Conv2d(embed_dims, embed_dims, kernel_size=3, stride=2,
                          padding=1, bias=False),
                nn.GroupNorm(min(32, embed_dims), embed_dims),
                nn.ReLU(inplace=True),
            ]
        self.layers = nn.Sequential(*layers) if layers else nn.Identity()
        self.pe = SinusoidalPE2D(embed_dims)
        self.out_proj = nn.Linear(embed_dims, embed_dims)
        self.norm = nn.LayerNorm(embed_dims)

    def forward(self, bev_feat):
        if bev_feat.shape[1] != self.embed_dims:
            raise ValueError(
                f'BEVFeatureEncoder 输入通道 {bev_feat.shape[1]} != embed_dims {self.embed_dims}')
        x = self.layers(bev_feat)
        B, C, H, W = x.shape
        device, dtype = x.device, x.dtype

        # H 轴对应 y (反向), W 轴对应 x; 用各自归一化坐标生成 2D sine PE
        ys = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) / max(H, 1)
        xs = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) / max(W, 1)
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')
        xy = torch.stack([gx, gy], dim=-1).reshape(-1, 2)   # (H*W, 2)
        pe = self.pe(xy).unsqueeze(0).to(dtype=dtype)        # (1, H*W, D)

        tokens = x.flatten(2).transpose(1, 2)                # (B, H*W, C)
        return self.norm(self.out_proj(tokens) + pe)


class MapQueryEncoder(nn.Module):
    """map queries (B,N,D) + map_refs (B,N,P,2) → map_kv (B,N,D).

    锚点 PE 用 16 点参考点的均值 (归一化 [0,1]).
    """

    def __init__(self, embed_dims):
        super().__init__()
        self.pe = SinusoidalPE2D(embed_dims)
        self.in_proj = nn.Linear(embed_dims, embed_dims)
        self.pe_proj = nn.Linear(embed_dims, embed_dims)
        self.norm = nn.LayerNorm(embed_dims)

    def forward(self, map_queries, map_refs):
        if map_refs is None:
            raise ValueError('MapQueryEncoder 需要 map_refs (B,N,P,2)')
        ref_xy = map_refs.mean(dim=2)                        # (B,N,2) 16 点均值
        pe = self.pe_proj(self.pe(ref_xy).to(dtype=map_queries.dtype))
        return self.norm(self.in_proj(map_queries) + pe)


class PlanningDecoderLayer(nn.Module):
    """单个 planner decoder layer: pre-norm residual.

    顺序: (cross_BEV) → (cross_map) → FFN, 无 mode-query self-attn.
    cross_bev / cross_map 权重独立 (区分两个特征源).
    """

    def __init__(self, embed_dims, num_heads, dropout=0.0,
                 use_bev=True, use_map=True, ffn_channels=512):
        super().__init__()
        self.use_bev = bool(use_bev)
        self.use_map = bool(use_map)
        if not (self.use_bev or self.use_map):
            raise ValueError('PlanningDecoderLayer 至少需要 bev 或 map 之一')

        if self.use_bev:
            self.norm_bev = nn.LayerNorm(embed_dims)
            self.cross_bev = nn.MultiheadAttention(
                embed_dims, num_heads, dropout=dropout, batch_first=True)
        if self.use_map:
            self.norm_map = nn.LayerNorm(embed_dims)
            self.cross_map = nn.MultiheadAttention(
                embed_dims, num_heads, dropout=dropout, batch_first=True)

        self.norm_ffn = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, ffn_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(ffn_channels, embed_dims),
        )

    def forward(self, x, bev_kv=None, map_kv=None):
        # x: (B, 18, D)
        if self.use_bev:
            if bev_kv is None:
                raise ValueError('bev_kv is required for use_bev=True')
            h = self.norm_bev(x)
            attn, _ = self.cross_bev(h, bev_kv, bev_kv, need_weights=False)
            x = x + attn
        if self.use_map:
            if map_kv is None:
                raise ValueError('map_kv is required for use_map=True')
            h = self.norm_map(x)
            attn, _ = self.cross_map(h, map_kv, map_kv, need_weights=False)
            x = x + attn
        x = x + self.ffn(self.norm_ffn(x))
        return x


class PlanningHead(nn.Module):
    """自车规划头 (SparseDrive 式共享主干 + 三特征源可配置 serial cross-attn)."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.num_command = int(cfg.get('num_command', NUM_COMMAND))
        self.num_mode = int(cfg.get('num_mode', 6))
        self.ego_fut_ts = int(cfg.get('ego_fut_ts', EGO_FUT_TS))
        self.num_bev_levels = int(cfg.get('num_bev_levels', 1))
        self.embed_dims = int(cfg.get('embed_dims', 256))
        self.num_heads = int(cfg.get('num_heads', 8))
        self.dropout = float(cfg.get('dropout', 0.0))
        self.ffn_channels = int(cfg.get('ffn_channels', 512))
        self.num_decoder_layers = int(cfg.get('num_decoder_layers', 1))
        self.non_causal_oracle = bool(cfg.get('non_causal_oracle', True))

        feature_source = str(cfg.get('feature_source', 'map'))
        if feature_source not in ('bev', 'map', 'both'):
            raise ValueError(f'feature_source 必须为 bev/map/both, got {feature_source}')
        self.feature_source = feature_source
        self.use_bev = feature_source in ('bev', 'both')
        self.use_map = feature_source in ('map', 'both')

        self.pc_range = list(cfg.get('pc_range', [-10, -10, -3, 30, 10, 5]))

        # loss 权重
        self.loss_cls_weight = float(cfg.get('loss_cls_weight', 0.5))
        self.loss_reg_weight = float(cfg.get('loss_reg_weight', 1.0))
        self.loss_status_weight = float(cfg.get('loss_status_weight', 1.0))
        self.loss_cmd_weight = float(cfg.get('loss_cmd_weight', 0.2))
        self.loss_div_weight = float(cfg.get('loss_div_weight', 0.1))
        self.div_margin = float(cfg.get('div_margin', 1.0))
        self.focal_gamma = float(cfg.get('focal_gamma', 2.0))
        self.focal_alpha = float(cfg.get('focal_alpha', 0.25))

        # anchors: (num_command, num_mode, T, 2) 绝对 ego 米制轨迹
        anchor = self._load_anchor(cfg.get('anchor_path', ''))
        self.register_buffer('plan_anchor', anchor, persistent=True)

        # encoders
        self.ego_encoder = EgoEncoder(self.embed_dims)
        self.cmd_embedding = nn.Embedding(self.num_command, self.embed_dims)
        self.anchor_pe = SinusoidalPE2D(self.embed_dims)
        self.anchor_pe_proj = nn.Linear(self.embed_dims, self.embed_dims)

        self.bev_encoder = (
            BEVFeatureEncoder(self.embed_dims, self.num_bev_levels)
            if self.use_bev else None)
        self.map_encoder = (
            MapQueryEncoder(self.embed_dims) if self.use_map else None)

        self.decoder_layers = nn.ModuleList([
            PlanningDecoderLayer(
                self.embed_dims, self.num_heads, dropout=self.dropout,
                use_bev=self.use_bev, use_map=self.use_map,
                ffn_channels=self.ffn_channels)
            for _ in range(self.num_decoder_layers)
        ])

        # 输出头 (per mode query)
        self.plan_cls_head = nn.Linear(self.embed_dims, 1)
        self.plan_reg_head = nn.Sequential(
            nn.Linear(self.embed_dims, self.embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dims, self.embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dims, self.ego_fut_ts * 2),
        )
        # batch 级辅助头: 18 query mean-pool → MLP
        self.cmd_head = nn.Linear(self.embed_dims, self.num_command)
        self.status_head = nn.Sequential(
            nn.Linear(self.embed_dims, self.embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dims, 10),
        )

        self.init_weights()

    # ---------- anchor ----------
    def _load_anchor(self, anchor_path):
        if anchor_path:
            if not os.path.exists(anchor_path):
                raise FileNotFoundError(f'planning anchor_path 不存在: {anchor_path}')
            arr = np.load(anchor_path)
            expected = (self.num_command, self.num_mode, self.ego_fut_ts, 2)
            if tuple(arr.shape) != expected:
                raise ValueError(
                    f'anchor shape {tuple(arr.shape)} != expected {expected}')
            arr = torch.as_tensor(arr, dtype=torch.float32)
        else:
            arr = torch.as_tensor(
                fallback_planning_anchors(
                    self.num_command, self.num_mode, self.ego_fut_ts),
                dtype=torch.float32)
        if not torch.isfinite(arr).all():
            raise ValueError('planning anchor 存在非有限值')
        return arr

    def get_anchor_normalized_endpoints(self):
        """返回归一化到 BEV [0,1] 的 anchor 终点 (3,6,2) (供 PE 使用)."""
        end = self.plan_anchor[..., -1, :]      # (3,6,2) meters
        x_min, x_max = self.pc_range[0], self.pc_range[3]
        y_min, y_max = self.pc_range[1], self.pc_range[4]
        nx = (end[..., 0] - x_min) / max(x_max - x_min, 1e-6)
        ny = (end[..., 1] - y_min) / max(y_max - y_min, 1e-6)
        return torch.stack([nx, ny], dim=-1)

    # ---------- init ----------
    def init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # plan_cls bias: 初始前景概率 ~0.01 (与 map head 的 focal bias init 一致)
        bias_init = math.log(0.01 / 0.99)
        nn.init.constant_(self.plan_cls_head.bias, bias_init)

    # ---------- query 构造 ----------
    def _build_mode_query(self, ego_status, device, dtype):
        B = ego_status.shape[0]
        ego_feat = self.ego_encoder(
            torch.as_tensor(ego_status, device=device, dtype=torch.float32)).to(dtype)
        # (B, D)

        endpoints = self.get_anchor_normalized_endpoints().to(device=device, dtype=torch.float32)
        pe = self.anchor_pe_proj(
            self.anchor_pe(endpoints).to(device=device, dtype=dtype)).to(dtype)
        # pe: (3, 6, D)

        cmd_ids = torch.arange(
            self.num_command, device=device).repeat_interleave(self.num_mode)
        cmd_emb = self.cmd_embedding(cmd_ids).to(dtype)   # (18, D)

        mode_q = pe.reshape(self.num_command * self.num_mode, self.embed_dims) + cmd_emb
        mode_q = mode_q.unsqueeze(0) + ego_feat.unsqueeze(1)   # (B, 18, D)
        return mode_q

    # ---------- forward ----------
    def forward(self, bev_feat=None, map_queries=None, map_refs=None, batch=None):
        if batch is None or 'ego_status' not in batch:
            raise ValueError('PlanningHead.forward 需要 batch["ego_status"]')

        ref = bev_feat if self.use_bev else map_queries
        if ref is None:
            missing = 'bev_feat' if self.use_bev else 'map_queries'
            raise ValueError(f'feature_source={self.feature_source} 需要 {missing}')
        device, dtype = ref.device, ref.dtype

        # 1. 编码特征源
        bev_kv = None
        if self.use_bev:
            if bev_feat is None:
                raise ValueError("feature_source 含 bev 但未传入 bev_feat")
            bev_kv = self.bev_encoder(bev_feat.to(device=device, dtype=dtype))
        map_kv = None
        if self.use_map:
            if map_queries is None or map_refs is None:
                raise ValueError("feature_source 含 map 但未传入 map_queries/map_refs")
            map_kv = self.map_encoder(
                map_queries.to(device=device, dtype=dtype),
                map_refs.to(device=device, dtype=dtype))

        # 2. mode query (anchor 终点 PE + cmd_embedding + ego_feature)
        x = self._build_mode_query(batch['ego_status'], device, dtype)

        # 3. decoder: serial cross-attn (BEV-first) + FFN, 无 self-attn
        for layer in self.decoder_layers:
            x = layer(x, bev_kv=bev_kv, map_kv=map_kv)

        B = x.shape[0]
        # 4. 输出
        plan_cls = self.plan_cls_head(x).squeeze(-1).view(
            B, self.num_command, self.num_mode)                       # (B,3,6) logits
        plan_delta = self.plan_reg_head(x).view(
            B, self.num_command, self.num_mode, self.ego_fut_ts, 2)   # (B,3,6,6,2)

        pooled = x.mean(dim=1)                                        # (B,D)
        cmd_logits = self.cmd_head(pooled)                            # (B,3)
        plan_status = self.status_head(pooled)                        # (B,10)

        return {
            'plan_cls': plan_cls,
            'plan_delta': plan_delta,
            'cmd_logits': cmd_logits,
            'plan_status': plan_status,
        }

    # ---------- loss (WTA, 纯 PyTorch) ----------
    def loss(self, planning_out, batch):
        plan_cls = planning_out['plan_cls']       # (B, 3, 6) logits
        plan_delta = planning_out['plan_delta']   # (B, 3, 6, T, 2)
        cmd_logits = planning_out['cmd_logits']   # (B, 3)
        plan_status = planning_out['plan_status'] # (B, 10)

        device = plan_cls.device
        dtype = plan_cls.dtype
        B = plan_cls.shape[0]
        M = self.num_mode

        cmd_gt = torch.as_tensor(
            batch['cmd_gt'], device=device, dtype=torch.long).reshape(-1)
        delta_gt = torch.as_tensor(
            batch['plan_delta_gt'], device=device, dtype=dtype)
        ego_gt = torch.as_tensor(
            batch['ego_status'], device=device, dtype=dtype)
        ego_valid = torch.as_tensor(
            batch['ego_status_valid'], device=device, dtype=dtype)

        if cmd_gt.shape[0] != B:
            raise ValueError(
                f'cmd_gt batch 维度 {cmd_gt.shape[0]} != plan_cls B {B}')

        bs_idx = torch.arange(B, device=device)
        cmd_safe = cmd_gt.clamp(0, self.num_command - 1)

        # ── GT command 分支精确 gather (非 GT 12 个 mode 不进 reg/div loss) ──
        cls_gt_cmd = plan_cls[bs_idx, cmd_safe]       # (B, 6)
        reg_gt_cmd = plan_delta[bs_idx, cmd_safe]     # (B, 6, T, 2)

        # WTA: 在 cumsum 还原的绝对 xy 上逐 mode 算 L2 (mean over T) → argmin
        # 注意 pred_abs 需保留在计算图中供 diversity loss 使用, 仅 WTA 匹配处 detach
        pred_abs = reg_gt_cmd.cumsum(dim=-2)          # (B, M, T, 2)
        with torch.no_grad():
            gt_abs = delta_gt.cumsum(dim=-2)          # (B, T, 2)
            dist = (pred_abs.detach() - gt_abs.unsqueeze(1)).norm(dim=-1).mean(dim=-1)  # (B, M)
            mode_idx = dist.argmin(dim=-1)            # (B,)

        # 1) plan cls loss: one-hot WTA target, focal (use_sigmoid)
        cls_target = torch.zeros_like(cls_gt_cmd)
        cls_target[bs_idx, mode_idx] = 1.0
        cls_loss = focal_loss(
            cls_gt_cmd, cls_target, self.focal_gamma, self.focal_alpha,
            reduction='mean') * self.loss_cls_weight

        # 2) plan reg loss: WTA best mode 的逐段增量 L1 (reduction=mean)
        best_delta = reg_gt_cmd[bs_idx, mode_idx]     # (B, T, 2)
        reg_loss = F.l1_loss(
            best_delta, delta_gt.to(dtype), reduction='mean') * self.loss_reg_weight

        # 3) plan status loss: 按 ego_status_valid mask 加权, 除以 valid 元素数
        status_diff = (plan_status - ego_gt).abs() * ego_valid
        denom = ego_valid.sum().clamp(min=1.0)
        status_loss = (status_diff.sum() / denom) * self.loss_status_weight

        # 4) cmd loss: 不设 per-class 权重 CE
        cmd_loss = F.cross_entropy(cmd_logits, cmd_gt) * self.loss_cmd_weight

        # 5) diversity loss: 仅 GT 分支 6 mode 终点两两距离 hinge
        if self.loss_div_weight > 0 and self.num_mode > 1:
            endpoints = pred_abs[:, :, -1, :]         # (B, M, 2)
            pair_i, pair_j = torch.triu_indices(
                self.num_mode, self.num_mode, offset=1, device=device)
            d = (endpoints[:, pair_i, :] - endpoints[:, pair_j, :]).norm(dim=-1)
            div_loss = F.relu(self.div_margin - d).mean() * self.loss_div_weight
        else:
            div_loss = cls_loss.new_zeros(())

        return {
            'planning_cls_loss': cls_loss,
            'planning_reg_loss': reg_loss,
            'planning_status_loss': status_loss,
            'cmd_loss': cmd_loss,
            'planning_div_loss': div_loss,
        }
