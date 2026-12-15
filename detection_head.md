# 检测头方案记录

本文记录四部分内容：

1. **当前检测头的实现方式**（`MapTRHead`，现状基线）；
2. **新想法 A**：边界线沿用当前 multi-query multi-target 检测，中心线改为单个 instance + 左转/直行/右转三个模态（multi-mode）输出；
3. **新想法 B**：中心线改用 **conditional flow matching** 生成候选线，**不受“单 instance + 左转/直行/右转三模态”限制**；边界线仍保持当前回归检测；
4. **新想法 C（简版）**：在 BEV 空间学习稠密速度场，把每个位置的粒子拉向中心线。

> 说明：本文是设计记录，用于后续讨论与实现对齐；文中的“模态（mode）”指**同一中心线 instance 的多个备选/分支几何**，与轨迹规划里的多模态规划同构，但不是传感器模态融合。

---

## 1. 当前检测头的方式

### 1.1 整体链路

```
6 路环视图像
  → Backbone (img_backbone)
  → BEVFormerEncoder（多视角 → 单张 BEV 特征）
  → bev_feat: (B, bev_embed_dims, H, W)，默认 H=40, W=80
  → MapTRHead（本文主角）
       → cls_scores (B, Q, C)
       → reg_preds  (B, Q, P, 2)
  → 同时并行：MapSegHead（语义分割）、BEVHeatMapHead（热力图）
```

- 代码位置：`models/maptr.py`（`MapTR.forward`）、`models/head.py`（`MapTRHead`）、`models/decoder.py`（`MapTransformerDecoder`）。
- 检测头只接收**一个** BEV 特征张量；多相机在 BEV encoder 内部已经融合完成，因此这不是“多模态输入”，而是多视角融合。

### 1.2 `MapTRHead` 结构

`models/head.py` 中的 `MapTRHead`：

1. **BEV 位置编码**
   - `SinePositionalEncoding` 生成 2D sine pos embed；
   - `input_proj`（1×1 conv）把 `bev_embed_dims` 投影到 `embed_dims`（默认 256）；
   - 可选 `bev_feat_net`（残差块堆叠，默认关闭）。
2. **Query 与参考点**
   - `query_embedding`：`nn.Embedding(num_queries, embed_dims)`，默认 `num_queries=32`；
   - 参考点 `reference_points`：每个 query 一组 `num_points×2` 的点坐标（默认 `num_points=16`）；
   - `ref_init` 三种初始化：
     - `mlp`：`Linear(query)` → 每 query 独立参考点（默认）；
     - `learnable`：每个 query 一套可学习 logits；
     - `line`：可学习，但初始化为 4×8 的直线 grid（`x=linspace(0.01,0.99,16)`，`y0`、`slope` 网格）。
3. **Decoder**（`MapTransformerDecoder`）
   - `num_decoder_layers` 层，默认 1 层；
   - 每层两种路径：
     - 原版（`use_sgq=False`）：`self_attn → deformable cross_attn → ffn`，query 是 **instance 粒度**；
     - SGQ（`use_sgq=True`）：`self_attn → scatter 到点粒度 → point-level deformable cross_attn → ffn → gather 回 instance`；
   - 每层后接 `reg_branches[l]` 输出点坐标，作为下一层参考点：
     - `predict_refine=False`：`new_ref = sigmoid(reg)`（绝对回归，默认）；
     - `predict_refine=True`：`new_ref = sigmoid(reg + inverse_sigmoid(ref))`（delta 细化）。
4. **预测头**
   - `cls_branches[l]`：`Linear(embed_dims, num_classes)`，默认 `num_classes=2`（`guide_line=0`、`boundary=1`）；
   - `reg_branches[l]`：3 层 Linear + LayerNorm + ReLU，末层输出 `num_points*2`；
   - `different_heads=False` 时各层共享同一组 cls/reg head（默认），`True` 时 `copy.deepcopy` 成每层独立。

### 1.3 输出张量与语义（关键）

| 输出 | 形状 | 语义 |
|---|---|---|
| `cls_scores` | `(B, 32, 2)` | 32 个 query 各自对 `guide_line / boundary` 的 logits |
| `reg_preds` | `(B, 32, 16, 2)` | 32 个 query 各自回归的一条 16 点折线，归一化到 `[0,1]` |

要点：

- **每个 query 只输出 1 个类别分布 + 1 条线**，没有 `num_modes` 维度；
- 32 个 query 是**32 个独立 instance**（BEV 中不同的道路线），彼此是集合关系，不是同一目标的多个候选；
- 类别 `guide_line / boundary` 是**语义类别**，不是 mode；
- 因此现状是 **multi-query multi-instance set prediction，single-hypothesis per query**，**不是**轨迹规划意义上的多模态输出。

### 1.4 匹配与损失

`models/losses.py` + `MapTRHead.loss`：

1. **Hungarian 一对一匹配**（`HungarianMatcher`）
   - 用最后一层的 `(cls, reg)` 与 GT 做匹配，代价 = `cls_weight * cls_cost + reg_weight * reg_cost`（默认 5.0 / 50.0）；
   - 每条 GT 至多匹配 1 个 query，未匹配 query 全部算负样本。
2. **分类损失**：`focal_loss`（`gamma=2.0`、`alpha=0.25`），所有 query 都参与，正样本 one-hot、负样本全 0。
3. **回归损失**：`l1_loss`（SmoothL1，`beta=0.01`），只对匹配上的 query 计算。
4. **方向二义性**：每条 GT 线有两种点的排列方向 `(2, P, 2)`，匹配时取 `best_perm`，回归时只监督更近的那个方向。
5. **多层监督**：`aux_loss=True` 时对中间层也加同样损失（权重 `aux_weight`），最后一层权重恒为 1.0。
6. **One-to-Many 辅助分支**（`one2many_num_aux_queries > 0`，默认 0）
   - 额外的 `num_aux_queries` 个 query，每条 GT 用 `one_to_many_match` 匹配最近的 K 个（`one2many_k=5`）；
   - **只在训练时存在**，`MapTR.forward` 把辅助输出放在 `self._aux_outputs`，仅 `compute_loss` 使用；
   - 推理时返回的只有主分支输出，辅助 query 不参与。

### 1.5 推理与评测

- `eval.py::run_eval`：对每个 query 取 `sigmoid(cls_scores)`，`max_score < score_thr` 的丢弃，再 `argmax` 取类别，把对应的 `reg_preds` 当一条预测线送进 evaluator；
- `tools/infer.py::decode_predictions`：同样的逐 query 解码逻辑，用于可视化；
- 评测指标为基于 Chamfer/Frechet 距离的 mAP（阈值 0.5 / 1.0 / 1.5 m），按类别分别统计。

即：**每个 query 就是一条预测，不做 mode 选择/融合/去重**。同一条 GT 若被两个 query 重复预测，第二个会被当作重复检测参与 AP 计算（通常视为误检）。

### 1.6 现有开关为什么都不是“多模态”

| 开关/结构 | 实际作用 | 是否多模态输出 |
|---|---|---|
| `num_queries=32` | 32 个独立 instance query | 否，多实例 |
| `ref_init ∈ {mlp, learnable, line}` | 参考点初始化方式 | 否，仍是单假设 |
| `predict_refine` | 绝对回归 vs delta 细化 | 否，仍是单假设 |
| `different_heads` | 每层独立 cls/reg head | 否，是层间结构 |
| `aux_loss` / `return_all_layers` | 中间层辅助监督 | 否，推理只用最后一层 |
| `one2many_num_aux_queries` | 训练期一对多正样本分配 | 否，推理丢弃 |
| `use_sgq` | query 粒度 scatter/gather | 否，是注意力结构 |
| `seg_head` / `heatmap_head` | 多任务辅助监督 | 否，是多任务而非多模态 |
| `num_classes=2` + sigmoid | 理论上可多标签，推理只 argmax | 否，是多标签能力 |

### 1.7 现状的局限

- **一个 query 只能表达一条几何线**：路口分叉、中心线多分支这类“同一入口多个去向”的结构无法在单 query 内表达，只能靠多个独立 query 分别回归，再由后处理/人工判断归属；
- **没有 mode 置信度**：无法区分“这条分支我很确定”与“这是备选之一”；
- **没有分支归属关系**：32 个 query 之间没有 instance 分组/拓扑连接，分叉后的多条线在输出上是互不相干的实例；
- **评测只按实例 mAP**：不评估“同一入口的分支是否齐全”，分支漏检和普通漏检等价。

---

## 2. 新方法：边界线检测 + 中心线单 instance 三模态

### 2.1 动机

- **边界线**：几何确定、边界之间并列独立，本质是标准多实例检测，不需要每个 instance 多 mode；
- **中心线**：在岔路口会分叉，同一进入方向存在左转/直行/右转多个去向，更接近“同一 instance 的多个模态”，适合显式建模；
- 因此把两类目标**解耦**：边界线沿用现状，中心线单独做成 multi-mode 输出。

### 2.2 数据现状（已核对 pkl）

`map_geom[0]`（`guide_line`）每帧条数分布：

| 数据集 | 0 条 | 1 条 | 2 条 | 3 条 | 4~5 条 |
|---|---|---|---|---|---|
| train (27139) | 1111 (4.1%) | 23275 (85.8%) | 2119 (7.8%) | 629 (2.3%) | 5 |
| val (272) | 16 (5.9%) | 227 (83.5%) | 19 (7.0%) | 10 (3.7%) | 0 |
| road (2017) | 0 | 913 (45.3%) | 469 (23.3%) | 476 (23.6%) | 159 (7.9%) |
| loop2 (4482) | 0 | 4387 (97.9%) | 95 (2.1%) | 0 | 0 |

其它可用标注：

- `branch_info`：分叉点信息，元素形如 `[x, y, angle, flag]`（如 `[14.36, 2.56, 0.272, 1.0]`）；总量 train 2675 / val 31 / road 1416 / loop2 126；
- `binding_info`：每帧一个列表（如 `[1]`、`[1, 0]`），疑似中心线与边界线的绑定关系，尚未在代码中使用；
- `planning_commands`：每帧 6 个值，绝大多数为 `2`（val 中 271/272 帧），少数含 `0`/`1`，可能是高层驾驶命令（直行/左转/右转）——**需确认编码含义**，若确认可直接用于弱监督 mode 标签；
- 现有代码**完全没有使用** `branch_info` / `binding_info` / `routing_info` / `planning_sdc`。

结论：多数帧确实只有 1 条中心线（85.8% train、97.9% loop2），但 train 有 7.8% 两分支、2.3% 三分支，road 更夸张（23.3% 两分支、23.6% 三分支），说明“单 instance 三模态”的假设覆盖主流量，但**多分支帧与空帧需要有明确处理策略**。

### 2.3 目标任务定义（本阶段假设）

- **边界线**：保持现状，32 个 query，一对一 Hungarian，输出 `(B, 32, 2)` + `(B, 32, 16, 2)`；
- **中心线**：**每帧 1 个中心线 instance**，该 instance 内部分成 3 个模态：

| mode | 语义 | 备注 |
|---|---|---|
| 0 | 左转 | 分叉后向左的去向 |
| 1 | 直行 | 沿当前方向继续 |
| 2 | 右转 | 分叉后向右的去向 |

输出：

```
mode_traj:  (B, 3, P, 2)   # 每个 mode 一条 16 点线，归一化 [0,1]
mode_logits:(B, 3)         # 每个 mode 的存在/置信度 logits
```

- 训练时 mode 的存在与否由 GT 分支几何决定（见 2.5），**不是**简单的“只挑一个最像的”（WTA），因为岔路口的多条分支在标注里是**同时存在**的；
- 只有“互斥备选”场景（同一入口只可能走一支，如被遮挡时的单分支选择）才适用 WTA。

### 2.4 网络结构设计

```
bev_feat ──┬─→（现有）MapTRHead（边界线多实例检测）
           │
           └─→ CenterlineHead（新增）
                 ├─ ego/centerline query（1 个可学习 query，可拼接 ego 状态/命令 embedding）
                 ├─ 1~2 层 decoder（复用 MapTransformerLayer / SGQ 路径）
                 ├─ mode embedding × 3（左/直/右），与 centerline query 组合
                 └─ 每个 mode 一组 reg head → mode_traj (B, 3, P, 2)
                    mode 存在 head → mode_logits (B, 3)
```

设计要点：

- **共享 BEV 特征**：`CenterlineHead` 与 `MapTRHead` 共用 `bev_feat`，不重复跑 backbone/BEV encoder；
- **query 形态**：`centerline_query` 1 个实例 query + 3 个 mode token（可用 `nn.Embedding(3, embed_dims)`），拼成 `(1×3)` 个 query 一起过 decoder，或先过实例级 decoder 再展开成 3 个 mode 分支（后者更省算力）；
- **参考点初始化**：3 个 mode 可用几何 anchor 初始化（左/直/右各一组直线或圆弧先验），也可继续 `ref_init='line'`，避免冷启动；
- **回归头**：每个 mode 输出 `P×2`，建议 mode 之间**不共享**最后的 Linear（否则容易坍缩成同一条线）；前面的特征提取层可共享；
- **多样性约束**：可加 diversity/repulsion loss，防止 3 个 mode 收敛到同一条几何；
- **辅助监督（可选）**：预测 `branch_info` 的分叉点位置/角度作为辅助任务，帮助 mode 分工；第一版可先不加。

### 2.5 损失设计

记一帧的有效 mode 集合为 `M_valid ⊆ {0,1,2}`：

1. **mode 存在损失（分类）**
   - 对 3 个 mode 做 **multi-label BCE / focal**，`M_valid` 内为 1，其余为 0；
   - 若最终的标注策略确认“一帧最多一条/互斥”，再改为 softmax + CE（或 WTA）。
2. **mode 几何损失（回归）**
   - 只对 `M_valid` 内的 mode 计算 `l1_loss(mode_traj[m], gt_line[m])`；
   - 与主检测头一致，GT 仍有两种点序，取 `min` 或匹配后再算；
   - 空帧（0 条中心线）时只有存在损失，无几何损失。
3. **多样性损失（可选）**
   - 对 3 个 mode 两两计算点距离，若过近则惩罚，防止 mode collapse；
   - 权重需 A/B 确定，过大反而会牺牲精度。
4. **与现有损失的关系**
   - 边界线损失完全沿用现状（Hungarian + focal + L1）；
   - 中心线损失作为**独立 loss 项**加入 `compute_loss`，分别记录日志（`center_cls_loss` / `center_reg_loss`），便于观察两项是否互相干扰。

### 2.6 推理与评测

- **推理**
  - 边界线：沿用现状 `sigmoid → argmax → score_thr`；
  - 中心线：输出 3 个 mode，按 `mode_logits` 阈值/`top-k` 保留；可选按置信度取 Top-1 作为“唯一执行线”，其余作为备选；
  - `tools/infer.py` 增加 3 个 mode 的叠加可视化（不同颜色 + 概率标注）。
- **评测指标（中心线单独一套）**
  - 每个 mode 的 ADE/FDE 或 Chamfer 距离（在有效 mode 上统计）；
  - mode 存在预测的 Precision / Recall / F1；
  - 左/直/右三分类准确率（对单分支帧）；
  - 可选：把所有有效 mode 当作实例算一遍 branch mAP，与边界线 mAP 对比；
  - **不建议**直接沿用现有 mAP 主指标作为唯一依据，否则无法体现 mode 的收益。

### 2.7 与现状代码的改动清单

| 模块 | 改动 |
|---|---|
| `configs/default.py` | 新增 `map_center_head` 配置块：`enabled`、`num_modes=3`、`num_points`、`loss weights`、`diversity_weight`、`mode_label_rule` 等；`cat2id` 是否拆分类别待定 |
| `models/head.py` | 新增 `CenterlineHead`；`MapTRHead` 保持边界线逻辑（可加 `class_ids` 过滤只保留 boundary） |
| `models/maptr.py` | `forward` 增加中心线输出；`compute_loss` 增加中心线 loss；注意 `_aux_outputs` 机制不要与中心线输出混淆 |
| `models/losses.py` | 新增 multi-label mode 匹配/损失、可选 diversity loss |
| `data/dataset.py` / `data/pipeline.py` | 生成 3 个 mode 的 GT：从 `map_geom[0]` 按分支几何拆分/归类；输出 `center_modes (3, P, 2)` + `center_valid (3,)` |
| `eval.py` | 新增中心线 mode 评测分支与指标记录 |
| `tools/infer.py` | 中心线 3 mode 可视化 |
| `train.py` | loss 日志、checkpoint 兼容性、`amp=False`（沿用现有约定） |

注意事项：

- **checkpoint 不兼容**：新增 head 会改变 `state_dict`，不能与现有单头 checkpoint 直接 `resume`；新实验使用独立 `work_dir`；
- **不要覆盖已有 `work_dirs`**；
- 训练保持 `amp=False`（seg head 在 fp16 下会溢出并污染 BN running stats）；
- 评测必须使用对应 run 的 `config.py`。

### 2.8 待确认项

1. **左/直/右标签规则**
   - 单分支帧（无分叉）标 `straight`，还是按线的走向（相对 ego 朝向的角度）实时判定 left/straight/right？
   - 多分支帧（2~3 条）如何与 3 个 mode 对应：按分叉后方向角排序？按相对 ego 的横向偏移？还是用 `branch_info` 的 `angle`？
   - `planning_commands` 的编码是否就是 left/straight/right（`0/1/2`）？若确认，可作为弱标签或一致性约束。
2. **多分支 vs 互斥**
   - 岔路口的分支在当前标注里是**同时存在**（multi-label）还是“只标最终选择”（互斥）？
   - 若是 multi-label，则用 2.5 的 multi-label 监督；若是互斥，则用 softmax + WTA，且评测用 min-over-modes。
3. **空帧与超 3 分支**
   - 0 条中心线的帧（train 4.1%、val 5.9%）：全部 mode 为负样本，还是直接过滤该帧的中心线监督？
   - `road` 中 4~5 条的帧（7.9%）：截断到 3 个 mode、按角度合并，还是单独过滤？
4. **中心线 instance 粒度**
   - 若后续发现“每帧 1 个中心线 instance”不足以覆盖 road 的多分支场景，是否退回“每个中心线 instance 各带 3 mode”（即 `Q_c` 个 instance × 3 mode）？
5. **是否引入 `branch_info` 辅助监督**、是否使用 `binding_info` 做边界-中心绑定。

### 2.9 建议实施顺序

1. **数据侧**：写脚本生成 3 mode 标签，统计 `M_valid` 分布、空帧、超 3 分支的处理结果，核对与 `branch_info` / `planning_commands` 的一致性；
2. **单测级验证**：`CenterlineHead` 前向 shape `(B,3,P,2)` / `(B,3)`，反向无 NaN，`amp=False`；
3. **训练接入**：loss 分层记录，短周期（1~5 epoch）观察 mode 是否分工（3 条线是否明显分离、mode 概率是否合理）；
4. **评测接入**：中心线独立指标 + 可视化；
5. **短周期 A/B**：对比“现状单头”与“边界+中心线三模态”，至少 3 seed，报 mean±std（参考 `AGENTS.md` 的随机性结论，单次 <0.01 的差异不可作为结论）；
6. 稳定后再考虑：多样性损失调参、`branch_info` 辅助任务、SGQ/refine 组合、是否扩展到每 instance 3 mode。

---

## 3. 新方法 B：中心线 Flow Matching

> 与第 2 节的关系：第 2 节的“单 instance + 左/直/右三模态”是**显式 mode 建模**，需要 mode 标签、mode 存在性监督和固定的 3 个槽位；本节 flow matching 方案**不要求左/直/右语义标签，也不固定 3 个 mode**，候选数量 K 可配置，通过生成式建模表达中心线的多分支/多假设。

### 3.1 定位与结论

- **边界线**：保持当前 `MapTRHead` 回归检测不变（Hungarian + focal + L1），mAP 口径不变；
- **中心线**：改为 conditional flow matching 生成候选线；
- **不建议**第一版就替换边界线（理由见 3.2）；
- Flow matching 的收益定位是**多假设/分支表达与几何不确定性建模**，不是直接解决 `road` 域偏移；`road` 的主要瓶颈仍是数据分布（见 `AGENTS.md`）。

### 3.2 为什么只用于中心线

| 维度 | 中心线 | 边界线 |
|---|---|---|
| 几何性质 | 岔路口存在多个分支/去向，天然多假设 | 几何确定，基本是单假设 |
| 数量与结构 | 每帧约 1 条，容易用少量候选 slot 组织 | 每帧约 2 条，但现有头用 32 个无序 query 做集合预测 |
| 生成式建模成本 | 1 个 instance × K 候选，张量很小 | 32 个无序 query 联合生成，匹配与训练成本高 |
| 对主指标的影响 | 可单独评测中心线 | 占现有 mAP 大头（val 526 条 boundary vs 295 条 guide_line），改动会干扰主指标归因 |

补充：`road` 的瓶颈是弯道/路口/短跨度分布缺失（straight<0.95 占 60.8%，train 仅 12.2%），换生成头不会自动改善域偏移；若后续 flow matching 在中心线上被证明有效，再考虑“边界线回归主干 + 轻量 flow 细化”，而不是直接替换。

### 3.3 方法本体

记一条线为 `x1 ∈ R^(P×2)`（`P=16`，归一化到 `[0,1]`），条件为 `c`。

**训练（conditional flow matching / rectified flow 形式）**

```
x0 ~ N(0, I)
t  ~ U(0, 1)            # 可用 logit-normal 采样，偏向中间时刻
x_t = (1 - t) * x0 + t * x1
u_t = x1 - x0           # 目标速度场
L_fm = || v_θ(x_t, t, c) - u_t ||²
```

- `v_θ` 只负责回归速度场，不需要噪声调度和前向加噪公式；
- 可在 `L_fm` 之外加一个辅助直接预测 `x1` 的 L1 loss，帮助冷启动与稳定收敛；
- 训练时对同一帧的多条 GT 分支分别计算 `L_fm` 再聚合，**不需要左/直/右标签**。

**推理（ODE 采样）**

```
x_0 ~ N(0, I)
for t in 0 → 1 (Euler / RK4, N_steps 可配):
    x ← x + dt * v_θ(x, t, c)
输出 x_1 作为一条候选线
```

- 每条线只有 `P×2=32` 维，采样计算量远小于 backbone/BEV；
- 固定 `x0` 与步数可得到确定性输出，便于复现和 mAP 评测；换不同 `x0` 可采样多条候选；
- 后续可用 rectified flow reflow / 蒸馏压到 1~4 步。

**关键实现点**

1. **条件只算一次**：先用 decoder/cross-attention 从 BEV 得到 condition token 并缓存，denoising 每一步只跑小的 velocity MLP（输入 `x_t`、时间编码、condition），不要每步重跑整个 decoder；
2. **时间编码**：sinusoidal / Fourier features + MLP；
3. **归一化**：`x0`、`x1`、速度场都在同一归一化坐标空间，避免尺度不一致；
4. **输出与检测框架对齐**：生成式头本身不产生检测置信度，需要额外的存在性/质量打分头（见 3.4）。

### 3.4 两种候选组织方式

#### 方案 1（推荐）：K 个无标签候选 slot + flow matching

- K 个可学习 slot query（**无左/直/右语义**），每个 slot 输出：
  - 一条线（由 flow matching 生成）；
  - 一个存在置信度 `(1,)`；
- 训练：
  - K 个 slot 与 GT 分支做 Hungarian / best-mode 匹配（多分支帧每条 GT 分给一个 slot，未匹配 slot 为负样本）；
  - 匹配上的 slot 用 `L_fm` 监督几何，存在性用 focal/BCE；
  - 不再需要 3 个固定 mode，也不要求 WTA 只监督一条；
- 推理：每个 slot 输出一条线和置信度，可直接接入现有 `sigmoid → score_thr` 的评测流程；
- K 初始建议 `K=4`（train 最多 4 条、val 最多 3 条、road 最多 5 条，road 可单独调大），实际以数据统计为准。

优点：与现有检测匹配/评测体系兼容，训练稳定，能给出每条候选的置信度。
缺点：slot 数量固定；单分支帧（85.8%）大部分 slot 是负样本，生成式多样性收益有限。

#### 方案 2：单条件自由采样 K 条

- 只有一个中心线 condition，推理时采样 K 条候选，用 scoring head / 去重 / 多样性选择；
- 更接近“真正的生成式多模态”，不限制候选数量；
- 但训练时没有 slot 与 GT 的稳定对应，评测需要额外定义（采样 K 条后与 GT 做匹配、minADE 等），且可能出现重复线；
- 建议作为方案 1 之后的消融，不作为第一版。

### 3.5 与第 2 节三模态方案的关系

| 项目 | 第 2 节：显式三模态 | 第 3 节：Flow Matching |
|---|---|---|
| mode 数量 | 固定 3 个（左/直/右） | K 可配置（推荐 slot 版 K=4） |
| mode 语义 | 有明确左/直/右标签 | 无标签，slot 自行分工 |
| 监督 | mode 存在性 multi-label + 几何回归 | slot 匹配 + flow matching 几何损失 |
| 多分支处理 | 按标签映射到 3 个 mode | 多条 GT 分别监督/匹配，不要求互斥 |
| 输出多样性 | 由 3 个 mode 显式提供 | 由 flow 采样/slot 提供 |
| 主要风险 | 标签规则与多分支映射 | 单峰帧退化、采样随机性、推理延迟 |

两者可以共存做 A/B；第 3 节不要求先完成第 2 节的三模态标签。

### 3.6 损失与训练协议

- **几何**：`L_fm`（速度场 MSE，可加 Huber）；可选辅助 `L1(x1_pred, x1)`；
- **存在性**：slot 级 focal / BCE，正样本为匹配到 GT 的 slot；
- **多样性（可选）**：slot 间线距离过近时加 repulsion，防止坍缩；权重需 A/B；
- **总损失**：边界线损失保持现状，中心线损失独立记录（`center_fm_loss`、`center_cls_loss`），便于观察互相干扰；
- **训练约束**：`amp=False`；新实验独立 `work_dir`；不能与现有单头 checkpoint 直接 `resume`（`state_dict` 语义变化）；
- **随机性**：flow 采样会引入额外随机性，评测必须固定 `x0` 种子、采样步数和是否多次采样取最优；对比实验按 `AGENTS.md` 要求至少 3 seed，报 mean±std。

### 3.7 推理与评测

- **边界线**：沿用现状；
- **中心线**：
  - 每个 slot 输出一条线 + 置信度，按阈值筛选；
  - 或采样多条候选后按置信度/去重/多样性选择；
- **中心线指标（独立于边界线）**：
  - 每条候选/最优候选的 ADE、FDE、Chamfer 距离；
  - slot 存在性 Precision / Recall / F1；
  - 分支召回率：岔路口帧的 GT 分支被覆盖的比例；
  - 可选：中心线单独 mAP（把候选当实例）；
- **边界线指标**：保持现有 mAP，用于确认改动没有破坏主检测能力。

### 3.8 改动清单（仅设计，不含实现）

| 模块 | 改动 |
|---|---|
| `configs/default.py` | 新增 `map_center_flow_head`：`enabled`、`num_slots`、`num_points`、`sampling_steps`、`fm_loss_weight`、`aux_x1_weight`、`diversity_weight`、`time_embed_dims` 等 |
| `models/head.py` | 新增 `CenterlineFlowHead`（slot query + condition + velocity MLP + 存在性头）；`MapTRHead` 只负责边界线（需过滤 guide_line 监督，避免重复） |
| `models/maptr.py` | `forward` 增加中心线 flow 输出；`compute_loss` 增加 flow/存在性 loss；不要与 `_aux_outputs` 混淆 |
| `models/losses.py` | 新增 flow matching loss、slot 匹配（复用/扩展 Hungarian）、可选 diversity loss |
| `data/dataset.py` / `pipeline.py` | 中心线 GT 直接提供每条 `guide_line` 及可变数量 mask，不做左/直/右分类；处理 0 条/多条分支 |
| `eval.py` | 中心线候选解码、采样协议、独立指标记录 |
| `tools/infer.py` | 中心线多候选可视化（不同颜色/置信度） |
| `train.py` | loss 日志、checkpoint 兼容性、`amp=False` |

### 3.9 A/B 实验矩阵

1. **B0 基线**：当前整个 head（边界 + 中心线都走回归）；
2. **C1 对照**：边界线当前回归 + 中心线 K 个无标签 slot **直接回归**（与 flow 同结构，但不用 flow matching）；
3. **C2 主实验**：边界线当前回归 + 中心线 K 个无标签 slot **flow matching**；
4. **C3（可选）**：中心线单条件自由采样 flow matching；
5. **B1（后续）**：边界线是否引入 flow 细化。

C1 与 C2 必须共享 backbone/BEV/query 结构、数据、seed，才能把收益归因到 flow matching 本身，而不是“中心线独立分支/取消三模态限制”。

### 3.10 风险与待确认项

1. **单峰退化**：train 85.8%、loop2 97.9% 的帧只有 1 条中心线，条件分布接近单峰，flow matching 可能退化为带噪声的回归；需通过 C1/C2 对比确认是否值得。
2. **采样随机性**：同一 checkpoint 不同 `x0` 输出不同，必须固定评测协议；多 seed 训练 + 固定采样种子。
3. **推理延迟**：采样步数 × K 个 slot，需实测；优先缓存 condition，只跑小 MLP。
4. **评测口径**：生成式输出没有天然检测分数，需要存在性头或 scoring head；mAP 与 minADE 类指标要分开报告。
5. **边界线不参与**：第一版不改边界线；若后续要改，优先做“回归主干 + 轻量 flow 细化”，而不是整体替换。
6. **数据侧**：0 条中心线帧（train 4.1%、val 5.9%）、road 4~5 分支帧（7.9%）如何处理；多分支帧的 slot 匹配策略；是否需要 `branch_info` 辅助。

### 3.11 实施顺序

1. 数据侧：提供中心线 GT（可变条数、无左/直/右标签），统计分支数与空帧；
2. 实现 `CenterlineFlowHead` + K slot 匹配 + `L_fm`，做前向/反向/NaN/`amp=False` smoke test；
3. 接入 `MapTR.forward` / `compute_loss` / 日志，确保边界线输出与损失完全不变；
4. 接入评测与可视化，固定采样协议；
5. 跑 C1（直接回归对照）与 C2（flow matching）短周期 A/B，3 seed，报 mean±std；
6. 有稳定收益后再试 C3（自由采样）、rectified flow 少步采样、边界线 flow 细化。

---

## 4. 新方法 C（简版）：BEV 稠密速度场

### 4.1 思路

在 BEV 平面上学习一个稠密速度场：每个位置 `p` 都有一个二维速度 `v(p)`，把粒子拉向中心线。它不需要固定 slot 数、Hungarian 匹配或左/直/右标签，天然覆盖 0~多条中心线和分叉。

### 4.2 输出

- `velocity`: `(B, 2, H', W')`，每个 BEV 位置的二维速度；
- `occupancy`（可选）: `(B, 1, H', W')`，中心线存在概率，用于置信度过滤和无中心线帧判断。

### 4.3 训练

对每个 BEV 位置 `p`，找最近 GT 中心线点 `q*(p)`，监督：

```
v*(p) = q*(p) - p
```

- 可用单位方向 `(q*-p)/||q*-p||` 或截断位移，避免远场速度过大；
- 距离加权：`w(p) = exp(-d² / 2σ²)`，或只取 `d < R` 的像素；
- 0 条中心线的帧（train 4.1%、val 5.9%）mask 掉速度场 loss，由 occupancy 判断无中心线；
- 只取 `map_geom[0]`（`guide_line`），边界线不参与。

### 4.4 推理

```
BEV 采样粒子 → 按 v(p) 积分（Euler，5~20 步）
→ 粒子栅格化 → 骨架化/图追踪 → 拟合 16 点折线
```

- 速度场可一次前向算好，粒子积分时查表，成本低；
- 矢量化是成败关键，建议先用 GT 栅格做一次 oracle 测试，确认矢量化上限。

### 4.5 范围与定位

- **只用于中心线**；边界线保持当前 `MapTRHead` 回归检测不变；
- 先做“吸引场”baseline，验证稠密场 + 矢量化流程；后续再升级为时间条件 CFM（源分布 → 中心线密度）。

### 4.6 A/B 与验证

1. **D0**：当前基线；
2. **D1**：仅 occupancy 热力图（无速度场）；
3. **D2**：稠密吸引场（`v*(p)=q*(p)-p`）；
4. 对比场级指标（Chamfer、分支召回）、矢量化后中心线 mAP、推理耗时；
5. 按 `AGENTS.md` 约定至少 3 seed、`amp=False`、独立 `work_dir`，边界线 mAP 保持不变。

### 4.7 主要风险

- 矢量化精度可能吞掉速度场收益；
- 背景/远场监督意义有限，分叉和交叉处速度不连续；
- 纯速度场没有每条线的检测分数，需要 occupancy/scoring 头；
- 确定性 2D 场不能从同一点分叉，分支依赖不同源区域分别流向不同分支。
