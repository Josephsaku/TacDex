# ID3 state pseudo-pair pretraining v1

This experiment uses `id3_latest4_20261202_statepairs_v1`, generated from the
2026-12-01/02 state pseudo-pair outputs. Each real ID3 packet is joined to one
100 Hz simulation row by current and previous 23-joint pose distance; no
cross-domain timestamp interpolation is used. The four sessions remain split
chronologically: three sessions for alignment training and one for validation.

Run:

```bash
PYTHONPATH=src python -m tacdex pretrain \
  --manifest configs/experiments/id3_latest4_statepairs_pretrain_v1/manifest.json \
  --config configs/experiments/id3_latest4_statepairs_pretrain_v1/pretrain.json \
  --out runs/id3_latest4_statepairs_pretrain_v1/alignment --device cuda
```

## 下游深度 probe

当前数据没有分类或独立回归标签，因此可直接训练的是 120-taxel 仿真深度重建。`depth_probe.json` 使用冻结的 `alignment/best.pt`，并复用 `align_train/align_val` 作为 probe 的训练/验证划分；这用于检查表示的重建能力，不能替代独立真机测试。

```bash
PYTHONPATH=src python -m tacdex probe \
  --manifest configs/experiments/id3_latest4_statepairs_pretrain_v1/manifest.json \
  --pretrained runs/id3_latest4_statepairs_pretrain_v1/alignment/best.pt \
  --config configs/experiments/id3_latest4_statepairs_pretrain_v1/depth_probe.json \
  --out runs/id3_latest4_statepairs_pretrain_v1/depth_probe --device cuda
```
