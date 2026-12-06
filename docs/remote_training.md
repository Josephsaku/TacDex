# SSH 后台训练与 loss 面板

已经准备好 tmux 启动脚本和 TensorBoard 日志。正式训练由用户执行，配置仍是 InfoNCE＋四条重建路径，20 epochs，未改变数据划分或损失权重。

## 在服务器上启动

```bash
cd /home/joe/TacDex

# 可选：只检查，不创建任务或输出目录。
bash scripts/start_pretrain.sh --check

# 一次启动后台训练和 TensorBoard。
bash scripts/start_pretrain.sh
```

脚本创建独立的 tmux session `tacdex-id3`，内有 `train` 和 `board` 两个窗口。启动后返回 SSH 提示符，关闭这个 SSH 终端不会停止 tmux 中的训练。无需保持本机在线。脚本会拒绝重复 session 或已有输出目录，防止重复启动或覆盖结果。

默认 Python 为 `/home/joe/dexman_mujoco_replay/.venv/bin/python`，PyTorch 为 CPU 版。已安装 TensorBoard 2.21.0。启动时 CPU 的 OMP/MKL 线程数默认 4；如果已有相应环境变量，则保留原值。

## 在本机打开面板

下面命令在你自己的电脑执行，不是在服务器的 SSH shell 内执行。把 `joe@服务器地址` 替换成你平时登录的目标；也可以直接使用 SSH config 中的主机别名，端口、密钥等沿用原配置。

```bash
ssh -N -L 6006:127.0.0.1:6006 joe@服务器地址
```

保持这个转发终端打开，然后本机浏览器访问：

```text
http://127.0.0.1:6006
```

TensorBoard 只监听服务器的 `127.0.0.1`。如果本机 6006 已被占用，可以使用 `-L 16006:127.0.0.1:6006`，浏览器访问 `http://127.0.0.1:16006`。

关闭转发终端只会使面板暂时无法访问，服务器仍会训练并写入曲线；重连转发后可以看到期间保存的数据。训练结束后 TensorBoard 会继续运行，便于检查历史曲线。

## 看哪些曲线

在 TensorBoard 的 Scalars 或 Time Series 中选择 `align_train`、`align_val` 两个 run：

| Tag | 含义 |
|---|---|
| `epoch/total` | 每轮训练／验证总 loss，可在同图比较 |
| `epoch/alignment` | InfoNCE |
| `epoch/reconstruction` | 四条重建路径的平均损失 |
| `epoch/real_to_real` 等 | 各条自／交叉重建路径 |
| `epoch/*_taxels`、`epoch/*_force` | 局部观测和合力重建分项 |
| `epoch/alignment_anchor_fraction` | 有有效负样本的 anchor 比例 |
| `epoch/alignment_negative_count` | 每个 anchor 的平均负样本数 |
| `epoch/latent_std/real`、`sim` | 验证表示的离散程度 |
| `batch/total` 等 | 第一个 batch 及之后每 10 个 batch 的 loss |

事件缓冲每约 5 秒刷新，每个分区一轮结束后立即 flush。最初还在载入数据时面板可能没有曲线；至少处理完一个 batch 后才会出现。epoch 曲线一轮完成才新增点。batch 曲线的横轴是各自分区累计 batch 数，比较训练与验证时优先看 epoch 曲线。

## 日志、状态与停止

```bash
# 从任何新 SSH 会话查看日志；Ctrl+C 只退出 tail，不会停止训练。
tail -f /home/joe/TacDex/runs/id3_latest4_pretrain_v1/train.log

# 查看状态和最终退出码。
cat /home/joe/TacDex/runs/id3_latest4_pretrain_v1/status
cat /home/joe/TacDex/runs/id3_latest4_pretrain_v1/exit_code

# 重新进入训练终端。
tmux attach -t tacdex-id3
```

`exit_code` 在进程退出后生成，0 表示正常完成；非 0 表示出错或中断。详细 traceback 在 train.log。进入 tmux 后，按 `Ctrl+B`，松开，再按 `D`，可以离开 tmux 而保持任务运行。若在训练窗口按 `Ctrl+C`，则会中断训练。

也可以显式停止训练，保留面板：

```bash
tmux send-keys -t tacdex-id3:train C-c
```

确认不再需要任何任务后，关闭整个 session（这也会停止仍在运行的训练）：

```bash
tmux kill-session -t tacdex-id3
```

输出结构：

```text
runs/id3_latest4_pretrain_v1/
├── train.log
├── tensorboard.log
├── status
├── exit_code                 # 退出后生成
└── alignment/
    ├── config.json
    ├── metrics.json
    ├── best.pt               # 验证总 loss 最佳的完整 epoch
    ├── last.pt               # 最近完成的完整 epoch
    └── tensorboard/
        ├── align_train/
        └── align_val/
```

tmux 保护的是普通 SSH 断开，不会防止服务器重启、OOM 或人为杀进程。当前每轮保存 checkpoint，未实现自动恢复训练；不要把重新执行启动脚本当成续训。

## 换环境或再开一次实验

脚本支持环境变量覆盖，不需要修改数据：

```bash
TACDEX_PYTHON=/你的/conda环境/bin/python \
TACDEX_DEVICE=cuda \
TACDEX_RUN_NAME=id3_latest4_pretrain_v2 \
TACDEX_SESSION=tacdex-id3-v2 \
TACDEX_PORT=6007 \
bash scripts/start_pretrain.sh
```

新 Python 环境需要本项目依赖和 TensorBoard，可通过 `python -m pip install -e '.[monitor]'` 安装。使用新端口时，本机转发的服务器端口也要相应修改。损失和轮数仍由 `configs/experiments/id3_latest4_pretrain_v1/pretrain.json` 控制；启动前自行核对。
