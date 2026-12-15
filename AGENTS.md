# AGENTS.md

## Python environment

- 本项目统一使用 conda 环境 **`deeptouchpro`** 运行 Python（脚本、训练、调试均用该环境）。
- 示例：`conda run -n deeptouchpro python model_slim2/vis_dist_field.py`
- 不要使用 base / 其他环境（如 `deeptouch`、`workspace`）。

## 项目与实验约定

- 训练入口：`python train.py <config>`；批量训练使用 `train.sh`。
- 正式实验配置放 `configs_4090/`；短周期 A/B 实验放 `configs_4090/ab_*ep/`，并使用独立 `work_dir`。
- 不要覆盖已有 `work_dirs`；新增训练前先确认目标 `work_dir` 是否已存在。
- 当前检测/分割 A/B 一律使用 `amp=False`：seg head 在 fp16 下会溢出并污染 BatchNorm running stats，导致 loss NaN。
- 不要跨模式 `resume`：`ref_init`、`predict_refine`、`different_heads` 会改变参数语义或 `state_dict`。
- 评测必须使用对应 run 的 `work_dirs/<run>/config.py`；`load_state_dict(strict=False)` 会静默忽略不匹配的 key。
- 已支持 `cfg.seed`（`configs/default.py`，默认 `None`）；但当前同 seed 仍不能精确复现（GPU 非确定算子），见「3-seed 复现与随机性」。正式结论需多 seed 平均，单次运行 epoch-1 mAP 波动约 ±0.02，不要只看单点。

## 解码头开关（2026-11-20）

`configs/default.py` 的 `map_det_head` 新增：

```python
'ref_init': 'mlp',          # 'mlp' | 'learnable' | 'line'
'predict_refine': False,    # False=绝对回归; True=delta 细化(类 MapTR)
'different_heads': False,   # False=各层共享 cls/reg head; True=每层独立
```

- `ref_init='mlp'`：保持原实现，`sigmoid(Linear(query))`。
- `ref_init='learnable'`：每个 query 一套可学习 `(num_points*2)` logits，xavier 初始化。
- `ref_init='line'`：可学习参数，但初始化为 4×8 直线 grid：
  - `x = linspace(0.01, 0.99, 16)`
  - `y0 ∈ linspace(0.15, 0.85, 4)`
  - `slope ∈ linspace(-0.6, 0.6, 8)`
  - `y = clamp(y0 + slope * x, 0.01, 0.99)`
  - 覆盖度：mean 0.0135，约 **94.5% < 0.02**（1214 条 GT 线）
  - 初始化在 xavier 循环之后覆盖，避免被冲掉。
- `predict_refine=True`：`new_ref = sigmoid(delta + inverse_sigmoid(ref_last))`。
- `different_heads=True`：每层 `cls/reg` head 使用 `copy.deepcopy` 独立；默认共享。

代码位置：

- `configs/default.py`：开关默认值；
- `models/decoder.py`：`inverse_sigmoid`、delta 分支；
- `models/head.py`：learnable/line 参数化、line grid 初始化、独立 head。

## 实验结果（2026-11-20）

### 1 epoch（`work_dirs/ab_1ep/`）

| run | mAP | guide @1.0 | boundary @1.0 |
|---|---|---|---|
| baseline | 0.7828 | 0.8029 | 0.8509 |
| learnable | 0.7998 | 0.8012 | 0.8736 |
| refine | 0.7311 | 0.7593 | 0.8005 |
| learnable_refine | 0.7456 | 0.7766 | 0.8166 |
| learnable_refine_dh | 0.7401 | 0.7417 | 0.8157 |

### 5 epoch（`work_dirs/ab_5ep/`）

| run | ep1 | ep2 | ep3 | ep4 | ep5 | loss@5 |
|---|---|---|---|---|---|---|
| baseline | 0.7860 | 0.8701 | 0.8969 | 0.9321 | 0.9346 | 1.6258 |
| learnable | 0.7903 | 0.8730 | 0.9215 | 0.9336 | 0.9406 | 1.6286 |
| refine | 0.7589 | 0.8193 | 0.8879 | 0.9094 | 0.9018 | 1.7571 |
| learnable_refine | 0.7504 | 0.8419 | 0.8851 | 0.9108 | 0.9112 | 1.7778 |
| learnable_refine_dh | 0.7499 | 0.8221 | 0.8939 | 0.9158 | 0.9172 | 1.7683 |
| line | 0.7862 | 0.8730 | 0.9145 | 0.9249 | 0.9375 | 1.6618 |
| line_refine | 0.6343 | 0.8351 | 0.8784 | 0.8976 | 0.9058 | 1.9268 |

### epoch 5 per-class AP

| run | guide @0.5 | guide @1.0 | guide @1.5 | boundary @0.5 | boundary @1.0 | boundary @1.5 |
|---|---|---|---|---|---|---|
| baseline | 0.8698 | 0.9329 | 0.9400 | 0.9096 | 0.9713 | 0.9841 |
| learnable | 0.8825 | 0.9388 | 0.9552 | 0.9161 | 0.9702 | 0.9806 |
| refine | 0.8257 | 0.8917 | 0.9169 | 0.8575 | 0.9449 | 0.9742 |
| learnable_refine | 0.8359 | 0.9151 | 0.9435 | 0.8472 | 0.9576 | 0.9678 |
| learnable_refine_dh | 0.8509 | 0.9011 | 0.9267 | 0.8876 | 0.9642 | 0.9724 |
| line | 0.8858 | 0.9414 | 0.9544 | 0.8856 | 0.9697 | 0.9884 |
| line_refine | 0.8117 | 0.9017 | 0.9296 | 0.8687 | 0.9511 | 0.9722 |

### 8 × 72 epoch（已完成）

8 组均已完成（`epoch_72.pth`）。val 集 `metrics/mAP`：

| run | last10 平均 | best |
|---|---|---|
| baseline | 0.9873 | **0.9955** |
| learnable | 0.9894 | 0.9945 |
| refine | 0.9884 | 0.9905 |
| learnable_refine | 0.9876 | 0.9891 |
| learnable_refine_dh | 0.9841 | 0.9923 |
| line | **0.9914** | 0.9930 |
| line_refine | 0.9879 | 0.9913 |
| line_refine_dh | 0.9905 | 0.9922 |

结论：`line` 稳定期最好且方差最小；`baseline` 峰值最高但单点波动大；delta 系列未超过 absolute，但差距已缩小到噪声范围。

### SGQ / PE / refine 5 epoch（2026-11-23）

| 实验 | mAP@5 |
|---|---|
| SGQ identity + legacy PE + absolute | **0.9747** |
| SGQ identity + DAB PE + absolute | 0.9726 |
| SGQ identity + legacy PE + refine | 0.9720 |

- DAB PE 在 5 epoch 未带来提升；
- SGQ + refine 5 epoch 略低 -0.0027，冷启动慢，未证明收益；
- 均无 NaN/OOM。

### 3-seed 复现与随机性（2026-12-15，`work_dirs/ab_3seed/`）

设置：4 组配置 × seed 0/1/2，训练 72 epoch；另对 `nosgq_abs_s0` 追加 3 次同 seed 复现（`nosgq_abs_s0_repro_1/2/3`）。配置见 `configs_4090/ab_3seed/`，外部评测 `road` / `loop2` 的 ep60/66/72。

#### 同 seed 不能精确复现

`nosgq_abs_s0` 与 3 次 repro 的训练 val last10：

| run | last10 | best |
|---|---|---|
| `nosgq_abs_s0` | 0.9892 | 0.9920 |
| `nosgq_abs_s0_repro_1` | 0.9885 | 0.9924 |
| `nosgq_abs_s0_repro_2` | **0.9718** | 0.9866 |
| `nosgq_abs_s0_repro_3` | 0.9875 | 0.9918 |

- last10 极差 **0.0174**，逐 epoch 的 max-min 平均约 **0.016**。
- 4 次运行第 0 个 batch loss 完全一致；第 50 个 batch 时 seg loss 仍一致，但 cls loss 已分叉（121.4 / 137.8 / 104.5 / 115.5）。
- 原因：`train.py` 未设置 `cudnn.deterministic` / `torch.use_deterministic_algorithms`，deformable attention 的 scatter_add、grid_sample backward 等 GPU 算子非确定，早期大 cls loss 放大数值差。
- 含义：`cfg.seed` 只固定初始化与采样，不能保证同 seed 重跑一致；单 seed 的 <0.01 差异不可作为结论。

#### 3-seed 训练 val mAP（mean±std）

| 配置 | ep1 | ep20 | last10 | best |
|---|---|---|---|---|
| `nosgq_abs` | 0.795±0.017 | 0.966±0.008 | 0.988±0.006 | 0.991±0.004 |
| `nosgq_ref` | 0.719±0.011 | 0.971±0.004 | 0.990±0.003 | 0.991±0.003 |
| `sgq_abs` | **0.915±0.003** | 0.981±0.017 | **0.996±0.0006** | **0.998±0.0007** |
| `sgq_ref` | 0.897±0.019 | **0.983±0.007** | 0.995±0.005 | 0.996±0.003 |

#### 外部场景 ep72（mean±std）

| 配置 | loop2 mAP | road mAP |
|---|---|---|
| `nosgq_abs` | **0.9519±0.0014** | 0.2541±0.0018 |
| `nosgq_ref` | 0.9473±0.0079 | 0.2475±0.0044 |
| `sgq_abs` | 0.9468±0.0035 | 0.2489±0.0060 |
| `sgq_ref` | 0.9493±0.0027 | **0.2585±0.0018** |

结论：

- SGQ 在同域 val 上优势明显且方差更小；但 loop2 无显著迁移，road 仅 `sgq_ref` 平均略优（约 +0.004~0.011），n=3 不足以确认。
- refine 在外部域无一致收益：`nosgq_ref` 的 road/loop2 均低于 `nosgq_abs`。
- road 仍在 0.248~0.260，远低于 loop2 0.95，主要瓶颈仍是数据/域，不是 SGQ/refine。
- 后续 A/B 至少 3~5 seed，报 mean±std；先修复确定性（`cudnn.deterministic`、`torch.use_deterministic_algorithms`、`CUBLAS_WORKSPACE_CONFIG`、关 TF32），再比较 <0.01 的改动。

### 真实场景诊断（2026-11-23）

| 指标 | train | loop2 | road |
|---|---|---|---|
| straight < 0.95 | 12.2% | 9.6% | **60.8%** |
| straight < 0.80 | 1.3% | 0.1% | **24.5%** |
| x 跨度均值 | 36.4m | 38.4m | **26.9m** |
| 方向角 p90 | 20.9° | 9.2° | **45.9°** |
| mAP | — | 0.947 | **0.230** |

road 在 @1.5m 也只有 0.365，主要瓶颈是弯道/路口几何分布，而不是 backbone/BEV 容量。

## 分析结论

- 72 epoch 后所有配置都收敛到 ~0.984–0.993；`line` 稳定期最好（last10 0.9914，方差最小），`baseline` 峰值最高（0.9955），`learnable` 次之（0.9945）。差异在无 seed 的单次波动范围内。
- 5 epoch 内 `learnable` 最优（0.9406），`line` 次之（0.9375）且 guide AP 最强；baseline 0.9346。
- delta 系列（`refine`、`learnable_refine`、`line_refine`）在 5 epoch 内均未超过绝对回归；72 epoch 后仍未超过，但差距缩小。
- `line_refine` 的问题集中在 AP@0.5：epoch 1 时 guide AP@0.5=0.249、AP@1.0=0.754、AP@1.5=0.794；预测在 anchor 附近，亚米级精度不够，不是整体坐标错位。
- 共享 reg head 与 delta 不匹配：原版 MapTR `with_box_refine=True` 使用 `_get_clones(reg_branch, num_pred)` 的每层独立 head，且使用 point-level query；当前仓库是 instance-level 16 点 + 默认共享 head + 3 层。
- MapQR 调研：论文是 instance-level query + SGQ；官方代码同时还用了 `with_box_refine=True`、每层独立 head、6 层。我们的 SGQ 与其差异：FFN 在 gather 之前（MapQR 在 gather 之后、instance-level）、point PE 的 base/2π 与注入位置不同、默认共享 head、3 层。你的 SGQ 已证明有效；DAB PE 5-epoch 未带来提升。
- `point_pos_embed` 的实现与标准 DAB 有偏差：base 用 2（标准 10000）、缺 2π、PE 加在 norm 之前；这是实现差异，不是 y_flip frame bug，也不是当前主要瓶颈。
- `y_flip=True` 不是原因：BEV encoder 的 y 网格反向，semantic mask 显式 `.flip(dims=[1])` 对齐；decoder 只在 cross-attn 采样时翻转 ref。若 y_flip 错，AP@1.0/1.5 也会崩，而实测正常。真正的 y_flip ablation 需要同时翻转 BEV feature 并设 `y_flip=False`。
- 真实场景的最大瓶颈是数据/域：road 60.8% 的线 `straight<0.95`，训练集只有 12.2%；road mAP 0.230，loop2 0.947。优先补弯道/路口数据、开启 stage2 BEV 增强、解冻 BEV encoder，而不是先换 backbone/提高 BEV 分辨率。
- 没有固定 seed，单次 ±0.01~0.02 波动；结论应看趋势、last10 和 AP@0.5。

## 关键路径

- 代码：
  - `configs/default.py`
  - `models/decoder.py`
  - `models/head.py`
- 配置：
  - `configs_4090/stage2_joint_freeze_ec2_e72_d3_*.py`
  - `configs_4090/ab_1ep/`
  - `configs_4090/ab_5ep/`
  - `configs_4090/ab_5ep/ab_5ep_sgq_identity_legacype.py`
  - `configs_4090/ab_5ep/ab_5ep_sgq_identity_dabpe.py`
  - `configs_4090/ab_5ep/ab_5ep_sgq_identity_refine.py`
- 结果：
  - `work_dirs/ab_1ep/`
  - `work_dirs/ab_5ep/`
  - `work_dirs/ab_5ep/sgq_identity_legacype/`
  - `work_dirs/ab_5ep/sgq_identity_dabpe/`
  - `work_dirs/ab_5ep/sgq_identity_refine/`
  - `work_dirs/stage2_joint_freeze_ec2_e72_d3_*/`
- 日志：
  - `work_dirs/ab_5ep/logs/*.log`
  - `work_dirs/<run>/logs/`（TensorBoard）

## 后续优先级（2026-11-23）

1. 数据/域：补弯道/路口数据；按 scene 划分 train/val；曲率加权；开启 stage2 BEV/图像增强；难例挖掘。
2. 解冻 BEV encoder：低 lr 微调 encoder（可只解冻 encoder / 最后 backbone 层），配合 det+seg loss。
3. 分辨率/backbone/BEV：图像 352×640；BEV 60×120/80×160；R101/ConvNeXt/Swin-T；BEVFormer 2–3 层、GKT-h、时序融合。
4. Head/Loss：aux queries、更多点、edge direction loss、TTA/ensemble。
5. 若继续 SGQ/refine：先对齐 MapQR 的 FFN 位置、独立 head、6 层。

## Agent 行为约定

- 不要主动启动完整训练；需要跑实验时先确认配置、`work_dir` 和预计时长。
- 不要修改或覆盖已有 `work_dirs`；短周期实验使用 `configs_4090/ab_*ep/` 和独立 `work_dir`。
- 修改 `ref_init` / `predict_refine` / `different_heads` 后，必须重新验证初始化、前向/反向和 checkpoint 兼容性。
- 评测/推理必须使用与训练一致的 `config.py`，不要用默认配置加载不同模式的 checkpoint。
- 除非用户明确要求，不要提交 commit。
