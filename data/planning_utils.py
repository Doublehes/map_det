"""Planning head 数据侧工具: GT 构造、ego_status、分层采样器、anchor 生成.

约定 (与 configs/default.py / 文档 docs/planning_head_design.md 一致):
- command 语义序: 0=直行, 1=左转, 2=右转
- 原始 planning_commands 编码: 0=右转, 1=左转, 2=直行  => semantic = 2 - raw
- planning_sdc (H, 4) = ego 系逐段增量 [dx, dy, dz, dyaw], 0.5s/步, 未归一化
- 全链路统一截取前 6 步 (3s): plan_delta_gt (6,2) = sdc[:6, :2]
"""
import numpy as np
import torch
from torch.utils.data import Sampler

# ego_status 10 维有效索引 (ax, ay, yaw_rate, vx, vy, yaw)
EGO_STATUS_VALID_IDX = (0, 1, 5, 6, 7, 9)
EGO_STATUS_INVALID_IDX = (2, 3, 4, 8)
EGO_STATUS_DIM = 10
NUM_COMMAND = 3          # semantic order [straight, left, right]
EGO_FUT_TS = 6           # 3s / 0.5s


def raw_to_semantic_cmd(raw_cmd):
    """原始 command 编码 (0=右/1=左/2=直) → 语义序 (0=直/1=左/2=右)."""
    return 2 - int(raw_cmd)


def resolve_planning_enabled(model_cfg):
    """规划开关单一数据源: cfg.model.planning_head.enabled → bool.

    兼容旧配置 (无 planning_head 键) → False.
    """
    if model_cfg is None:
        return False
    plan_cfg = model_cfg.get('planning_head', {}) if hasattr(model_cfg, 'get') else {}
    if not isinstance(plan_cfg, dict):
        plan_cfg = {}
    return bool(plan_cfg.get('enabled', False))


def _unwrap_angle(delta):
    """把角度增量 wrap 到 [-pi, pi), 消除 ±2pi 伪影."""
    return (delta + np.pi) % (2.0 * np.pi) - np.pi


def build_planning_gt(sample, num_ts=EGO_FUT_TS):
    """从 pkl 样本构造规划 GT (纯函数, 不修改入参).

    Returns:
        dict:
            cmd_gt: int, 语义序 0=直/1=左/2=右
            plan_delta_gt: np.ndarray (num_ts,2) float32, 逐段增量
            plan_abs_gt:   np.ndarray (num_ts+1,2) float32, [0,0]+cumsum(delta)
    """
    sdc = np.asarray(sample['planning_sdc'], dtype=np.float32)
    if sdc.ndim != 2 or sdc.shape[1] != 4:
        raise ValueError(f'planning_sdc 形状异常: {sdc.shape}')
    if sdc.shape[0] < num_ts:
        raise ValueError(f'planning_sdc 步数不足 {num_ts}: {sdc.shape[0]}')

    delta = np.array(sdc[:num_ts, :2], dtype=np.float32, copy=True)
    abs_gt = np.concatenate(
        [np.zeros((1, 2), dtype=np.float32), np.cumsum(delta, axis=0)], axis=0)

    raw_cmd = int(np.asarray(sample['planning_commands']).reshape(-1)[0])
    cmd_gt = raw_to_semantic_cmd(raw_cmd)
    if cmd_gt not in (0, 1, 2):
        raise ValueError(f'planning_commands[0] 非法: {raw_cmd}')

    return {
        'cmd_gt': cmd_gt,
        'plan_delta_gt': delta,
        'plan_abs_gt': abs_gt,
    }


def build_ego_status(sample):
    """构造当前帧 ego_status (10,) 与 valid mask (10,).

    时间口径 (non_causal_oracle, 见 docs/planning_head_design.md §0):
    - planning_vel_steering[0] = 2 * planning_sdc[0], 是未来 [0, 0.5]s 的平均量
    - planning_accels[0] = (vs[1]-vs[0])/0.5, 是未来 [0.5, 1.0]s 的量
    为与原方案一致直接取当前帧字段; 必须显式标注 non_causal_oracle=True.

    维度:
        [0:3] accel = [ax, ay, 0]
        [3:6] rotation_rate = [0, 0, yaw_rate]
        [6:9] vel = [vx, vy, 0]
        [9]   yaw = 解缠后 dyaw.sum() 的 3s 标量
    """
    vs = np.asarray(sample['planning_vel_steering'], dtype=np.float32)
    acc = np.asarray(sample['planning_accels'], dtype=np.float32)
    sdc = np.asarray(sample['planning_sdc'], dtype=np.float32)

    ax, ay = float(acc[0, 0]), float(acc[0, 1])
    vx, vy = float(vs[0, 0]), float(vs[0, 1])
    yaw_rate = float(_unwrap_angle(float(vs[0, 2])))  # 去 ±2π 伪影
    # dyaw 先解缠再求和 (不能在 cumsum 之后取标量)
    dyaw = _unwrap_angle(sdc[:EGO_FUT_TS, 3].astype(np.float64))
    yaw = float(dyaw.sum())

    status = np.zeros(EGO_STATUS_DIM, dtype=np.float32)
    status[0:3] = (ax, ay, 0.0)
    status[3:6] = (0.0, 0.0, yaw_rate)
    status[6:9] = (vx, vy, 0.0)
    status[9] = yaw

    valid = np.zeros(EGO_STATUS_DIM, dtype=np.float32)
    valid[list(EGO_STATUS_VALID_IDX)] = 1.0

    return status, valid


class PlanningCommandSampler(Sampler):
    """按 command 语义类别分层有放回采样 (0=直/1=左/2=右).

    - 配额默认 (0.70, 0.15, 0.15), 不设 per-class loss 权重
    - 有放回: 转弯样本极少 (train 仅 162 个索引)
    - __len__ 固定为 len(dataset), 保证 len(loader) / scheduler total_iters 不变
    - set_epoch(epoch) 派生 RNG, 避免每个 epoch 顺序完全相同
    """

    def __init__(self, dataset, balance=(0.70, 0.15, 0.15), seed=0):
        self.dataset = dataset
        self.num_samples = len(dataset)
        self.balance = [float(b) for b in balance]
        if len(self.balance) != NUM_COMMAND:
            raise ValueError(f'cmd_balance 长度应为 {NUM_COMMAND}: {balance}')
        if self.num_samples <= 0:
            raise ValueError('dataset 为空')
        self.seed = int(seed) if seed is not None else 0
        self.epoch = 0
        self._cache = None

        targets = getattr(dataset, 'cmd_targets', None)
        if targets is None:
            raise AttributeError(
                'PlanningCommandSampler 需要 dataset.cmd_targets (规划数据集 __init__ 预计算)')
        self.indices_by_cmd = [[] for _ in range(NUM_COMMAND)]
        for i, c in enumerate(targets):
            c = int(c)
            if 0 <= c < NUM_COMMAND:
                self.indices_by_cmd[c].append(i)
        non_empty = [c for c in range(NUM_COMMAND) if self.indices_by_cmd[c]]
        if not non_empty:
            raise ValueError('cmd_targets 中没有任何有效 command')

    def set_epoch(self, epoch):
        epoch = int(epoch)
        if epoch != self.epoch:
            self.epoch = epoch
            self._cache = None

    def _quota(self):
        """每类配额; 若某类为空则按比例重分配到非空类."""
        N = self.num_samples
        non_empty = [c for c in range(NUM_COMMAND) if self.indices_by_cmd[c]]
        if len(non_empty) == NUM_COMMAND:
            weights = self.balance
        else:
            total = sum(self.balance[c] for c in non_empty)
            weights = [self.balance[c] / total if c in non_empty else 0.0
                       for c in range(NUM_COMMAND)]
        counts = [int(round(N * w)) for w in weights]
        # 保证总数恰为 N
        counts[non_empty[-1]] += N - sum(counts)
        return counts

    def _build(self):
        rng = np.random.RandomState((self.seed + self.epoch) % (2 ** 31 - 1))
        counts = self._quota()
        parts = []
        for c, cnt in enumerate(counts):
            pool = self.indices_by_cmd[c]
            if cnt > 0 and pool:
                parts.append(rng.choice(np.asarray(pool, dtype=np.int64),
                                        size=int(cnt), replace=True))
        if not parts:
            raise ValueError('采样失败: 没有可用索引')
        idx = np.concatenate(parts)
        rng.shuffle(idx)
        return idx

    def __iter__(self):
        if self._cache is None:
            self._cache = self._build()
        return iter(self._cache.tolist())

    def __len__(self):
        return self.num_samples


# ──────────────────────────────────────────────────────────────
# Anchor: 确定性几何弧形先验 + 离线 kmeans 拟合
# ──────────────────────────────────────────────────────────────

def _integrate_yaw_rate(omegas, speed=8.0, dt=0.5, num_ts=EGO_FUT_TS):
    """用恒定角速度积分生成 M 条绝对轨迹 (M, num_ts, 2), ego 系 x 前 / y 左."""
    omegas = np.asarray(omegas, dtype=np.float64).reshape(-1)
    M = omegas.shape[0]
    traj = np.zeros((M, num_ts, 2), dtype=np.float32)
    x = np.zeros(M, dtype=np.float64)
    y = np.zeros(M, dtype=np.float64)
    theta = np.zeros(M, dtype=np.float64)
    for t in range(num_ts):
        theta = theta + omegas * dt
        x = x + speed * dt * np.cos(theta)
        y = y + speed * dt * np.sin(theta)
        traj[:, t, 0] = x
        traj[:, t, 1] = y
    return traj


def fallback_planning_anchors(num_command=NUM_COMMAND, num_mode=6, num_ts=EGO_FUT_TS):
    """确定性几何先验 anchor (3, num_mode, num_ts, 2), 绝对 ego 米制轨迹.

    语义序 [0=直, 1=左, 2=右]; 左转 y>0, 右转 y<0.
    """
    if num_command != 3:
        raise ValueError(f'fallback anchor 仅支持 num_command=3, got {num_command}')
    straight = _integrate_yaw_rate(np.linspace(-0.075, 0.075, num_mode), num_ts=num_ts)
    left = _integrate_yaw_rate(np.linspace(0.08, 0.52, num_mode), num_ts=num_ts)
    right = _integrate_yaw_rate(-np.linspace(0.08, 0.52, num_mode), num_ts=num_ts)
    return np.stack([straight, left, right], axis=0).astype(np.float32)


def kmeans_anchors(trajs, num_mode=6, num_ts=EGO_FUT_TS, max_iter=50, tol=1e-4):
    """确定性 kmeans 拟合 (N, num_ts, 2) → (num_mode, num_ts, 2).

    初始化用最远点采样 (deterministic), 无随机性.
    """
    X = np.asarray(trajs, dtype=np.float64).reshape(-1, num_ts * 2)
    N = X.shape[0]
    if N == 0:
        raise ValueError('kmeans 输入为空')
    # 去重 (按 cm 精度), 避免大量重复轨迹主导中心
    X_unique = np.unique(np.round(X, 2), axis=0)
    X = X_unique if X_unique.shape[0] >= num_mode else X

    # 最远点初始化: 从距均值最远点开始, 依次选距已有中心最远的样本
    mean = X.mean(axis=0, keepdims=True)
    first = int(np.argmax(((X - mean) ** 2).sum(axis=1)))
    centers = [X[first].copy()]
    for _ in range(1, num_mode):
        d = np.min(
            [((X - c) ** 2).sum(axis=1) for c in centers], axis=0)
        idx = int(np.argmax(d))
        centers.append(X[idx].copy())
    centers = np.stack(centers, axis=0)  # (K, 2T)

    for _ in range(max_iter):
        dist2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)  # (N, K)
        assign = dist2.argmin(axis=1)
        new_centers = centers.copy()
        for k in range(num_mode):
            m = X[assign == k]
            if m.shape[0] > 0:
                new_centers[k] = m.mean(axis=0)
            # empty cluster: keep previous center
        shift = np.abs(new_centers - centers).max()
        centers = new_centers
        if shift < tol:
            break

    return centers.reshape(num_mode, num_ts, 2).astype(np.float32)


def build_planning_anchors(trajs_by_cmd, num_mode=6, num_ts=EGO_FUT_TS,
                           min_endpoint_disp=0.5, min_path_len=1.0):
    """由各 command 的历史绝对轨迹拟合 anchor, 近静止/退化 anchor 用几何先验补位.

    Args:
        trajs_by_cmd: dict {cmd: np.ndarray (N_i, num_ts, 2)} in absolute ego meters
    Returns:
        anchors: (3, num_mode, num_ts, 2) float32
    """
    fb = fallback_planning_anchors(NUM_COMMAND, num_mode, num_ts)
    out = fb.copy()
    for c in range(NUM_COMMAND):
        trajs = trajs_by_cmd.get(c)
        if trajs is None or len(trajs) < num_mode:
            # 数据不足 → 保留几何先验
            continue
        anchors = kmeans_anchors(trajs, num_mode=num_mode, num_ts=num_ts)
        for m in range(num_mode):
            end_disp = float(np.linalg.norm(anchors[m, -1]))
            pts = np.concatenate(
                [np.zeros((1, 2), dtype=np.float32), anchors[m]], axis=0)
            path_len = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
            if end_disp < min_endpoint_disp or path_len < min_path_len:
                anchors[m] = fb[c, m]
        out[c] = anchors
    return out.astype(np.float32)


def summarize_anchors(anchors, tag='anchors'):
    """返回按 command 分组的终点位移摘要 (用于 M0 检查/打印)."""
    lines = [f'[{tag}] anchor shape={tuple(np.asarray(anchors).shape)}']
    a = np.asarray(anchors)
    for c, name in enumerate(('straight', 'left', 'right')):
        if c >= a.shape[0]:
            break
        ends = a[c, :, -1, :]
        disp = np.linalg.norm(ends, axis=-1)
        lines.append(
            f'  {name}: endpoint_disp={np.round(disp, 2).tolist()} '
            f'y_sign={np.sign(ends[:, 1]).astype(int).tolist()}')
    return '\n'.join(lines)
