# ID3 replay 输入适配

`import-replay` 读取 `id3_paired_sessions_v1` 交付 ZIP 或已解压目录，导出模型可读取的 v2 episode NPZ、manifest 和采集质量报告。只使用 NumPy 与项目现有依赖；不启动 MuJoCo，不执行压缩包中的脚本。

```bash
PYTHONPATH=src /home/joe/dexman_mujoco_replay/.venv/bin/python -m tacdex import-replay \
  --source /home/joe/dexman_mujoco_replay/deliverables/id3_paired_latest4_sessions_20261118.zip \
  --geometry /home/joe/dexman_mujoco_replay/configs/taxel_templates/DP_M2826.csv \
  --out data/id3_latest4_adapted_20261118

PYTHONPATH=src /home/joe/dexman_mujoco_replay/.venv/bin/python -m tacdex validate \
  --manifest data/id3_latest4_adapted_20261118/manifest.json
```

输出必须是新目录。整包校验、逐段导出和 manifest 验证完成后才发布输出目录；失败不留下半份输出。输入 ZIP 或原始记录不会被修改。ZIP 缺少位置/法向表，因此 `--geometry` 必需，必须传与此传感器对应的模板，不能随意换同为 120 点的 CSV。输出会复制此表并保存哈希，之后读取不再依赖 replay 仓库。

## 数值映射

| 输入 | 输出 | 处理 |
|---|---|---|
| `taxel_real_sdk_N[T,120,3]` | `real_taxel_N` | 保留全部三轴、现有顺序和 N 单位 |
| `force_real_sdk_N[T,3]` | `real_force_N` | 保留独立 SDK 模块合力，不用逐点求和替代 |
| `depth_m[T,120]` | `sim_depth_m` | 保留凸单元几何相交深度，单位 m |
| `force_sim_N[T,3]` | `sim_force_N` | `[raw X, raw Y, abs(raw Z)]`，压缩为正 |
| `force_sim_raw_sensor_N` | `sim_force_raw_sensor_N` | 保留有符号原始求解器力以便追溯 |
| 显式提供的几何 CSV | `geometry[120,6]` | xyz 从 mm 转 m，法向归一化，不重排 |

不自动修改轴向、不进行峰值位置配对、不调整力幅值、不再次乘 SDK 的 0.1 换算系数、不把零响应当作坏 taxel。当前数据全部通道数值有限且无已知坏点清单，掩码先全为 true，此政策明确写入元数据。发现 NaN 或 Inf 会拒绝导出，而不是静默置零。

采用 `force_frame=sdk_compression_positive`、`force_convention=sdk_compression_positive_v1`；这是明确的特征约定，不等价于标定后的三维向量坐标旋转。保留 `axis_calibrated=false`、`pairing_verified=false`，用 `numerical_pairing_verified=true` 单独表示数值来源和时间配对已验证。taxel 对应采用本次用户确认的 identity 顺序，不再要求额外排列标定文件。

深度方法 `taxel_convex_cell_distance` 表示逐单元 `max(0,-min mj_geomDistance)`；它是本任务的仿真几何目标。不能与其他深度定义或力约定混合放入同一 manifest。

## 时间与质量

1. 校验 `SHA256SUMS` 覆盖全部文件、原始 recording 哈希及 session bias 哈希。
2. 对照原始有效行，核对真机逐点力、模块力、纳秒时间戳和阶段标签；核对合并数组的 episode 边界和分段数值。
3. 按 ROS 触觉发布事件去重；相同读数不等于重复事件。重复 ID 携带冲突数据时拒绝导出。没有设备包编号，因此不声称验证了硬件采样独立性。
4. 保留原有线性插值。用保存的 100 Hz 数组独立重建并检查；保存左右索引、时间和右侧权重。`pair_error_s` 为最近仿真源时刻减触觉时刻，不因为插值目标时间相同而填零。
5. 越界或插值跨度 >25 ms、最近仿真误差 >20 ms、真机模块力与 detail 时间差 >20 ms 的帧不能进入窗口。无法重建声明的插值数据直接报错。
6. `history_break_before` 标记 episode 起点、缺失原始记录行和 >0.25 s 间隔。窗口不跨断点，也不跨无效帧。模型仍输入 10 个真实历史事件，不扩增为 100 Hz 伪触觉帧。
7. 保留接触、非接触及过渡帧，报告 `both_contact/real_only/sim_only/both_background`。不自动删去高误差或接触不一致帧来美化指标。

输出包括 `audit.json`（完整逐段/阶段统计）、`episodes.csv`、`assessment.zh-CN.md`、`geometry.csv`、`split_plan.json`、`manifest.json`、`episodes/<session>/<episode>.npz`。

## 分区与模型验证

默认全部放入 `align_train`，不自动发明独立测试集。可通过 `--split-plan plan.json` 指定完整的 session→split 映射，例如若已确定训练/验证用途，可以把某些完整 session 设为 `align_val`。同 session 和同 bias 组不跨分区。缺少 location 标签时只采用 session 分组并明确标注，不声称物理位置互斥；已知相同位置跨分区会被拒绝。

本包每组用自己的数据估计 TCP bias，因此独立测试资格为 false，不能直接分配到 `test_*`。这个限制不阻止输入适配或探索性训练。独立测试需要固定校准组的 bias 后重新回放新录制，不能只更改元数据标志。

`stimulus_id` 保留 session 分组；Dataset 另提供 `pair_id=episode_id:raw_event_id`。`configs/replay_pretrain.json` 使用 `alignment=infonce, positive_mode=paired`：同一记录的真机／仿真为正样本，其他记录为候选负样本，不需要人工类别标签。默认排除同 episode 的重叠历史窗口，以及两条均无接触的背景记录之间的负样本。正样本始终保留。无有效负样本的 anchor 只参与重建，不自动改用 MSE；指标记录有效 anchor 比例及平均负样本数。不同 episode 的相似接触仍可能是假负样本，这套规则不声称消除了所有歧义。

验证批次使用固定种子的一次随机排列，每轮顺序相同，避免连续背景／相邻窗口挤在同一批次。训练每轮正常打乱，四条重建路径及合力损失保持原有定义。旧版 NPZ 中 `recommended_alignment=mse` 是先前导入时的建议，当前实验以配置为准；无需改写原始配对数据。

正式 `pretrain` 命令需要 `align_train` 和 `align_val`，本次默认 manifest 仅用于输入检查与准备，不能直接完成两阶段正式训练。验证模型接入时，对所有导出窗口检查数值，再从每段选接触窗口运行双分支前向/反向；这种检查不产生模型性能结论。

```bash
PYTHONPATH=src python scripts/verify_replay_inputs.py \
  --manifest data/id3_latest4_adapted_20261118/manifest.json \
  --out data/id3_latest4_adapted_20261118/input_check.json

# 可选图表，需要 matplotlib；图表和验证输出同样不覆盖已有文件。
python scripts/plot_replay_audit.py --data data/id3_latest4_adapted_20261118
```

本机命令中的 `python` 可替换为 `/home/joe/dexman_mujoco_replay/.venv/bin/python`。

## 2026-11-18 实际数据

40 段、7,399 帧，580 项哈希通过；10 帧连续窗口 6,679。真机 >0.1 N 接触 1,672 帧（22.6%），其中 1,466 帧同时有 >1 μm 的仿真深度（87.7%）。活跃仿真单元为 49、60、61、72、73。

40 个时间缺口均在 idle 阶段，20 个原始无效帧已由上游排除。只有真机接触的 206 帧中，157 帧在卸载、48 帧在加载、1 帧在 idle；保持阶段没有该类不一致。按上述阈值，仿真最后接触样本比真机早约 0.3–0.5 s，不能通过统一平移来同时修正起点与终点。

第二个 session 接触子集模长 RMSE 约 1.723 N，且包含全部 6 段 TCP 修正后全段误差变差的记录，建议优先检查。当前数据适合管线验证和少数接触位置的探索训练；增加全表面覆盖、独立校准/验证录制比继续在相同位置重复采集更有价值。
