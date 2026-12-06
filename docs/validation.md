# 当前验证记录

## 2026-11-21 不可区分负样本修正

第一轮真实配对预训练实际上已于 2026-11-18 完成 20 epochs（退出码 0）；下面的“尚未训练”描述是启动前的历史记录。现有 `best.pt` 为 epoch 1，跨 session 接触深度重建尚未通过验证，详见 `runs/id3_latest4_pretrain_v1/diagnostics/assessment.zh-CN.md`。

本次修正 paired InfoNCE：在原重叠窗口／双背景规则基础上，只要任一域编码器输入完全相同，就对称排除该对负样本。比较包含完整历史、启用的合力、有效 taxel 的几何与掩码；无效 taxel 的数值和几何不参与比较。使用精确相等，不按近似相似度或 embedding 判断。原始配对正样本保留，不创建额外正样本，所有窗口仍参与原来的 reconstruction。无有效负样本的 anchor 沿用可微零对比项。

新训练默认启用 `loss.exclude_identical_inputs=true`，并将生效值保存到运行配置和 checkpoint。显式设为 false 可复现旧规则。诊断脚本对没有该字段的旧 checkpoint 配置使用旧规则，避免把改变负样本后的 loss 与旧训练日志误比。此次没有重新训练或改变已有权重，也没有修改输入历史长度和数据划分。

`OMP_NUM_THREADS=2 /home/joe/dexman_mujoco_replay/.venv/bin/python -m pytest -q`：**56 项测试通过**。覆盖背景／real_only、非零重复输入、两域对称过滤、历史／合力／几何／mask 差异、无合力消融、近似但不相同的输入、原始正样本以及重建梯度。

真实数据独立广播比较复核，固定种子一次完整 DataLoader 遍历：

| 分区 | 窗口 | 排除的不可区分有向负样本配对 | 修正后残留 | 平均有效负样本数 | 有负样本的 anchor |
|---|---:|---:|---:|---:|---:|
| 训练 | 5,113 | 6,550 | 0 | 12.2061 | 100% |
| 验证 | 1,566 | 2,298 | 0 | 12.1737 | 100% |

计数为有向矩阵元素，不是删去的数据窗口数；随 batch 组成会变化。另完成每个分区一次无梯度模型前向，数值有限。报告：`runs/id3_latest4_pretrain_v1/negative_rule_check_20261121.json`。这些结果证明规则修正通过检查，不是重训后的性能结果。

复核命令（`--out` 必须为不存在的文件）：

```bash
OMP_NUM_THREADS=2 PYTHONPATH=src /home/joe/dexman_mujoco_replay/.venv/bin/python scripts/check_paired_infonce.py \
  --experiment configs/experiments/id3_latest4_pretrain_v1 \
  --out runs/id3_latest4_pretrain_v1/negative_rule_check_20261121.json
```

## 2026-11-18 SSH 训练监控

已加入可选 TensorBoard 日志和 tmux 启动脚本，当前实验配置开启监控。**45 项测试通过**，包括事件步数、训练/验证分开的同名曲线、嵌套指标与异常时刷新。另用固定标量构造临时事件文件，实际启动临时 TensorBoard，通过 HTTP 成功读取两条 run 的曲线；用独立 tmux server 和替身命令验证后台启动、日志、退出码及防重复启动。临时服务均已停止。

真实启动脚本 `--check` 已通过；没有启动正式训练，也未创建正式 runs 目录。监控配置未更改 InfoNCE 和 reconstruction 的定义或权重。

## 2026-11-18 配对 InfoNCE 恢复

本次实验已恢复 `alignment=infonce, positive_mode=paired`，正样本由 episode＋原始触觉事件 ID 定义，不要求额外刺激类别标签。重建项保持四条自／交叉路径和合力误差。相邻重叠窗口和双背景组合被排除出负样本，验证批次采用固定混合顺序。

全套测试 **42 项通过**，新增对称交叉熵等价性、候选负样本屏蔽、无负样本时可微零对比项、验证顺序稳定性，以及同 session 内精确配对 InfoNCE 的反向验证。

`scripts/check_paired_infonce.py --experiment configs/experiments/id3_latest4_pretrain_v1` 完成一个固定种子的 DataLoader 遍历，以及每个分区一次无梯度前向。训练 5,113 个窗口、验证 1,566 个窗口在此次遍历中均有有效负样本，平均每个 anchor 分别约 13.49、13.64 个；没有无负样本批次。没有运行优化器，也没有保存权重。预检数值不代表训练性能，后续随机批次的负样本数可能变化。

结果保存在实验目录 `infonce_check.json`，包含配置／manifest 哈希。以下 MSE 接入检查属于之前的结构验证记录，不是当前试训练目标。

## 2026-11-18 replay 适配验证

`OMP_NUM_THREADS=2 /home/joe/dexman_mujoco_replay/.venv/bin/python -m pytest -q`：**36 项通过**，包含原有模型测试、replay 导入/文件损坏/时间插值/断帧/符号约定测试和 2 项可选射线工具测试。

实际 `id3_paired_latest4_sessions_20261118.zip` 的 580 项 SHA-256 全部通过。40 段导出为 v2，7,399 帧，6,679 个连续历史窗口；`validate` 通过。所有窗口经过有限值检查，并从每段选择背景和接触窗口，共 80 个窗口，使用默认 120 点/10 帧/96 宽度/3 层模型在 CPU 上完成前向、MSE 对齐与四条重建路径反向检查。两域输入投影和合力头均有有限且非零的梯度信号。没有更新权重，也没有报告训练性能。

产物在 `data/id3_latest4_adapted_20261118/`，使用方法见 [适配说明](replay_adapter.md)。此次输入使用 SDK 压缩为正特征约定，不虚构物理轴向标定。下述 GPU 记录为此前合成数据验证，不能视作本次实测数据训练结果。

## 先前的合成数据验证

日期：2026-11-09。数据契约 v2；真机 taxel 三轴力与合力、仿真深度与合力均接入模型。

## 离线数据与模型

`python -m pytest tests/test_core.py -q`：**23 项通过**。覆盖：

- 因果窗口中两种合力与对应 taxel 时间一致；仿真历史长度可独立配置。
- 缺失／非有限仿真合力、错误坐标系、RBF taxel 力来源和单轴真机 taxel 输入被拒绝。
- 仿真合力改变时编码表示发生变化；默认缺失合力无法编码。
- 两个力 token 投影、两个力输出头，以及四条力重建路径均得到梯度。
- 下游加载器只暴露仿真输入，编码器保持冻结；无合力消融仍可用。
- 上游同时输出过 RBF 数据，不妨碍复用其中保存的直接模块合力。

16 个合成 episode 通过数据校验。合成标识必须保留；生产记录不能使用合成来源标签。

## GPU 流程测试

使用 RTX 4060 Laptop GPU 和项目 Python 环境，运行 `smoke_pretrain.json` 的 8 轮表示训练，再运行 `smoke_probe.json` 的 12 轮任务头训练。已完成 checkpoint 保存、重载以及两个输入域的评估。每轮检查冻结编码器参数未改变。

输出保存在 `runs/smoke_v2/`：

- `alignment/metrics.json`：对齐、taxel 重建、合力重建分项损失。
- `alignment/best.pt`：含 v2 模型配置、归一化尺度和权重。
- `probe/best.pt`：按仿真验证误差选择的任务头及冻结编码器。
- `evaluation.json`：62 个测试窗口、2 个合成测试 episode。

本次合成测试深度 MAE：仿真输入 66.78 μm，合成真机输入 65.72 μm，全零深度基线 68.32 μm。改进很小，只能确认程序闭环，不能据此宣称真实迁移有效或模型已经收敛。

## 可选仿真工具与范围

本次完整测试命令还尝试了 `tests/test_simulation.py` 的 2 项旧射线工具测试；它们因当前 Windows 应用控制阻止 MuJoCo `_errors` 动态库加载而失败，未进入仿真断言。当前不能报告全套 25 项均通过。此工具不在离线训练调用链中，本次没有修改其采集逻辑。

尚未在真实 ID3 配对数据上训练，也尚未验证 SDK 专有原始消息格式。源标签只声明数据来源，不能替代对采集程序、标定和配对质量的审核。
