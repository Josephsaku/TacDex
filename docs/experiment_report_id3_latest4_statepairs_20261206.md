# ID3 最新版本实验报告：状态伪配对与 TactSpace 预训练

## 1. 实验目标

本实验基于新的状态伪配对脚本，重新构造真机 ID3 触觉与 MuJoCo replay 仿真数据，并训练一版跨域表示模型。目标是让真机触觉力序列与仿真深度/合力序列进入同一个 latent space，同时保留局部 taxel 与合力信息，供后续下游任务使用。

本版本的下游任务只做了 120 个 taxel 的仿真深度重建 probe。当前数据没有压头形状标签，也没有独立的真机深度真值，因此该 probe 结果只能作为表示重建能力检查，不能作为完整的形状泛化结论。

## 2. 数据与伪配对方法

| 项目 | 本次实验 |
|---|---:|
| 数据集 | id3_latest4_20261202_statepairs_v1 |
| 总 episode 数 | 40 |
| 总有效帧数 | 7,399 |
| 对齐训练 | 30 episodes，5,653 frames，5,113 history windows |
| 对齐验证 | 10 episodes，1,746 frames，1,566 history windows |
| 划分方式 | 3 个 session 训练，1 个 session 验证 |
| taxel 数量 | 120 |
| 真机输入 | ID3 120×3 三轴 taxel 力 + 三轴合力 |
| 仿真输入 | 120 维 taxel penetration depth + 三轴仿真合力 |

伪配对由 pair_id3_state.py 生成。不使用真机与仿真的跨域时间戳，而是按当前和前一时刻的 23 维关节状态进行匹配：

$$
D(i,j)=\lVert q^{sim}_j-q^{real}_i\rVert_2+
0.5\lVert q^{sim}_{j-1}-q^{real}_{i-1}\rVert_2
$$

本次配置为：

- history weight λ=0.5
- top-k=1
- state distance threshold=0.25 rad
- 观察到的最大距离约 0.119 rad
- 训练集接触状态不一致比例约 2.4%
- 验证集接触状态不一致比例约 2.5%

## 3. 预训练流程

~~~mermaid
flowchart LR
    A[真机 ID3 触觉<br/>120×3 taxel force<br/>三轴 real force] --> P[状态伪配对<br/>当前+前一关节状态<br/>lambda=0.5, top-k=1]
    B[MuJoCo replay<br/>120 维 penetration depth<br/>三轴 sim force] --> P
    P --> W[按 episode 构造<br/>causal history windows]
    W --> ER[Real Encoder]
    W --> ES[Simulation Encoder]
    ER --> ZR[Real latent]
    ES --> ZS[Simulation latent]
    ZR --> N[Symmetric paired InfoNCE<br/>temperature=0.1]
    ZS --> N
    ZR --> D[Shared decoder]
    ZS --> D
    D --> R[四条 self/cross reconstruction paths<br/>taxel MSE + force MSE]
    N --> L[Total loss<br/>InfoNCE + reconstruction]
    R --> L
    L --> C[保存 best.pt<br/>按 align_val total 选择]
    C --> F[冻结 encoder]
    F --> Q[Depth probe<br/>预测 120 taxel 仿真深度]
~~~

预训练使用：

- alignment=infonce
- positive_mode=paired
- exclude_overlapping_windows=true
- exclude_background_pairs=true
- exclude_identical_inputs=true
- temperature=0.1
- reconstruction 包含 real→real、real→sim、sim→real、sim→sim 四条路径
- reconstruction 同时计算 taxel MSE 和三轴 force MSE

这里的 reconstruction loss 是训练归一化空间中的 MSE 型损失，数值不能直接解释为微米误差。

## 4. 预训练结果

模型训练 20 个 epoch，使用 CUDA。最佳 checkpoint 按 align_val.total 选择，出现在第 1 个 epoch。

| 指标 | Epoch 1，训练集 | Epoch 1，验证集 | Epoch 20，训练集 | Epoch 20，验证集 |
|---|---:|---:|---:|---:|
| Total loss | 1.4883 | **1.0539** | 0.2168 | 1.4348 |
| InfoNCE alignment loss | 0.6007 | **0.5170** | 0.1102 | 0.6034 |
| Reconstruction MSE loss | 0.8875 | **0.5369** | 0.1066 | 0.8314 |
| Paired latent cosine | — | **0.8708** | — | 0.8082 |
| InfoNCE eligible anchor fraction | 1.0000 | 1.0000 | 0.9998 | 1.0000 |
| 平均有效负样本数 | 12.30 | 12.29 | 12.27 | 12.29 |

第 20 个 epoch 的训练损失继续下降，但验证集 total loss 从第 1 个 epoch 的 1.0539 上升到 1.4348，说明后期出现明显过拟合。因此正式使用：

- alignment/best.pt
- best epoch：1
- best validation total：1.0539

新伪配对版本相比此前版本的最佳验证 total loss：

- 旧版：1.4312
- 新版：1.0539

验证集 paired latent cosine 从旧版约 0.638 提升到 0.871，说明状态伪配对确实帮助模型学习到了更强的真机/仿真对应关系。

## 5. 下游深度 probe

当前数据可直接训练的下游任务是 120-taxel 仿真深度重建。probe 使用冻结的最佳预训练 encoder，只训练 task head，并复用 align_train/align_val 作为 probe 的训练/验证划分。

| 指标 | 最佳 Epoch 1 | Epoch 100 |
|---|---:|---:|
| Probe train loss | 0.7233 | 0.0263 |
| Probe validation loss | **1.1339** | 1.4415 |

验证 session 上换算到深度单位后的结果：

| 输入分支 | 全部 taxel MAE | 接触 taxel MAE |
|---|---:|---:|
| 仿真输入 | 0.0532 μm | 11.95 μm |
| 真机输入 | 0.0535 μm | 12.13 μm |
| 零深度 baseline | 0.0233 μm | 12.42 μm |

由于正深度单元只占验证集约 0.168%，整体 MAE 强烈受零背景影响，零深度 baseline 的整体 MAE 反而更低。因此接触 taxel MAE 更有参考意义：

- 真机输入：12.13 μm
- 零深度 baseline：12.42 μm
- 相对改善约 2.3%

当前 probe 不能证明真实深度重建或压头形状泛化，因为数据没有独立真机深度标签，也没有不同压头形状的标签。

## 6. 核心结论

1. 新的状态伪配对方法是有效的。它降低了最佳验证集 InfoNCE/总损失，并明显提高了 paired latent cosine。
2. 预训练和下游 probe 都在后期出现过拟合，应使用验证集最佳 checkpoint，而不是最后一个 epoch。
3. 当前下游深度任务的标签定义不足：仿真深度来自 replay，真实输入没有独立深度真值，probe 更接近仿真重建检查。
4. 当前数据主要覆盖单一压头/单一接触运动，无法评估形状泛化。
5. 下一阶段应补充不同压头形状、尺寸、姿态、接触位置和力范围，并按压头形状隔离 train/validation/test。
6. 更合适的首个有监督下游任务是压头形状分类，因为 shape_id 可以直接作为清晰标签；深度回归应配合接触加权损失和接触窗口过采样。

## 7. 推荐的下一步实验

- 采集至少 3–5 种不同压头形状，每种形状多次重复。
- 为每个 episode 保存 shape_id、形状几何版本、接触位置、方向、力范围和运动轨迹。
- 以 shape holdout 方式划分数据，至少保留一个未见形状作为测试集。
- 对深度任务使用“接触分类 + 接触深度回归”的双头 loss。
- 对伪配对增加仿真行唯一性和时间连续性约束。
- 重新做下游 probe，并同时报告 overall MAE、contact MAE、接触 precision/recall 和未见形状性能。

## 8. 生图 prompt

下面的 prompt 可用于基于现有 pipeline 图生成一张报告用的实验流程图。建议保留原图的三路输入、latent space、decoder 和 downstream task 布局，但将文字替换为本次 TacDex ID3 实验内容：

> Create a clean publication-quality scientific pipeline infographic in the same visual style as the provided tactile sim-to-real pipeline reference. Use a white background, thin black arrows, rounded boxes, pastel pink/yellow/green/blue modules, and a left-to-right layout. Show two main input streams: “Real ID3 tactile force: 120×3 taxel force + 3-axis resultant” and “MuJoCo replay: 120 taxel penetration depth + 3-axis simulation force”. Between them and the encoders, add a clearly highlighted orange box labeled “State Pseudo-Pairing”, with the subtitle “current + previous 23-joint pose, lambda=0.5, top-k=1, threshold=0.25 rad; no cross-domain timestamp matching”. Show separate “Real Encoder” and “Simulation Encoder” blocks feeding a shared latent space. Add a prominent pink loss box labeled “Paired InfoNCE” with “temperature=0.1, positive_mode=paired”. Add a second loss box labeled “Reconstruction MSE” with “four self/cross paths: taxel MSE + force MSE”. Add a final “Total Loss = InfoNCE + Reconstruction” box. Place a metrics panel next to the pretraining stage with exact text: “40 episodes / 7,399 valid frames”, “align train: 30 episodes, align val: 10 episodes”, “best epoch: 1”, “best val InfoNCE: 0.517”, “best val reconstruction MSE: 0.537”, “best val total: 1.054”, “paired latent cosine: 0.871”. Add a small warning callout: “epoch 20: train total 0.217, val total 1.435 — overfitting”. On the right, show a frozen encoder feeding a green “Depth Probe” task head that predicts “120-taxel simulation depth”. Add a downstream metrics panel: “real-input contact MAE: 12.13 μm”, “zero-depth baseline: 12.42 μm”, “improvement: 2.3%”, and “no independent real-depth labels; no shape-holdout test yet”. Clearly mark the orange state pseudo-pairing box with a small tag “Pseudo-pairs, not strict temporal synchronization”. Keep all text crisp, aligned, readable, and suitable for a research report figure. Do not add decorative elements or unsupported metrics.

## 9. 文件位置

- 预训练模型：runs/id3_latest4_statepairs_pretrain_v1/alignment/best.pt
- 预训练指标：runs/id3_latest4_statepairs_pretrain_v1/alignment/metrics.json
- 下游模型：runs/id3_latest4_statepairs_pretrain_v1/depth_probe/best.pt
- 下游评估：runs/id3_latest4_statepairs_pretrain_v1/depth_probe/evaluation_align_val.json
- 数据清单：configs/experiments/id3_latest4_statepairs_pretrain_v1/manifest.json

