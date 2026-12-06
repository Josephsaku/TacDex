# ID3 latest4：第一次表示學習試訓練

狀態：資料劃分與 DataLoader 檢查完成；尚未啟動訓練。本實驗僅準備第一階段的雙分支表示學習，不執行第二階段 probe 或獨立測試。

## 資料位置

- 原始交付包：`data/raw/id3_paired_latest4_sessions_20261118.zip`，已複製歸檔並確認與 replay 交付包 SHA-256 相同。
- 唯一一份適配資料：`data/datasets/id3_latest4_20261118_v1/episodes/<session>/<episode>.npz`。
- 實驗劃分：本目錄 `manifest.json`，以相對路徑引用上述資料，不複製 NPZ。
- 訓練配置：本目錄 `pretrain.json`。
- 預檢結果：本目錄 `preflight.json`，記錄分區數量、覆蓋、全零基線及僅用訓練集擬合的尺度。
- 預計輸出：`runs/id3_latest4_pretrain_v1/alignment/`，由你執行訓練後才建立。

資料集內原有 `manifest.json` 和 NPZ 中的 `metadata.split` 保留最初導入時全部作為 align_train 的來源紀錄。**本次執行時，以本實驗的 manifest 為劃分依據**；不要把資料集的原始清單誤當成本次實驗清單。

## 劃分規則

按 session 採集時間，前三組訓練、最後一組驗證，沒有按誤差挑選組別或隨機拆幀。

| 分區 | session 尾號 | 段數 | 幀數 | 10 幀歷史窗口 |
|---|---|---:|---:|---:|
| align_train | 521de363、042f37a5、45689566 | 30 | 5,653 | 5,113 |
| align_val | 3c359e56 | 10 | 1,746 | 1,566 |

同一 session、軌跡、TCP bias 組沒有跨分區。歸一化只擬合 align_train，驗證共用其尺度。batch_size=32 時每輪訓練 160 批、驗證 49 批，沒有丟掉尾部窗口。

這是跨 session 的探索性驗證。每組的 TCP bias 仍由其自身錄製估計，不能當作獨立校準之後的測試；沒有設置 test 分區。最後一組只激活深度單元 60，而訓練組也包含 60，因此不是未見 taxel 的空間泛化驗證。

## 為什麼只有 5 個 taxel 有正深度

這裡的「激活」是仿真 `sim_depth_m > 0`，不是模型只讀取 5 點，也不表示真機只有 5 點輸出。逐組統計如下，真機判據為逐 taxel 三軸力模長 >0.1 N，表示至少一幀達到此值：

| session 尾號 | 仿真正深度單元 | 真機有響應 taxel 數 |
|---|---|---:|
| 521de363 | 49、61 | 25 |
| 042f37a5 | 60、72 | 24 |
| 45689566 | 61、72、73 | 24 |
| 3c359e56 | 60 | 28 |

全部資料真機響應單元的並集為 36 點；仿真深度並集為 5 點。剛體局部幾何相交與真實皮膚受力分布不同，這不要求更改已確認的 taxel 對應。

訓練集全部「幀×taxel」元素中，僅 0.241% 深度 >0。全零深度預測的基線為：

| 分區 | 全圖 MAE μm | 接觸單元 MAE μm（目標深度 >1 μm） |
|---|---:|---:|
| 訓練 | 0.02586 | 11.05697 |
| 驗證 | 0.02024 | 12.29062 |

這是全部分區幀的描述統計，不是窗口末端加權的模型評估分數。現有 RMS 正規化後，訓練集全零深度的平均 MSE 約為 1，因此不能把上述很小的物理單位 MAE 直接等同於很小的訓練 loss。

本次保持完整 120 點，採用 InfoNCE＋原有四條重建路徑，作為首次基線。看結果時應同時觀察重建分項、接觸區域誤差、表示標準差，以及預測是否接近全零。InfoNCE 的下降本身不足以證明學到了跨域表示；也不能宣稱覆蓋了其餘 115 個從未出現正深度的單元。

後續資料應優先增加中心、邊緣與不同方向的已知接觸位置，配合不同壓入量、速度及獨立重複，而非只增加相同位置的錄製長度。接觸加權／分層採樣可作下一次對照實驗，但不能補出未採集位置的資訊。

## 配置及執行

SSH 長時間執行請優先使用 `bash scripts/start_pretrain.sh`，一次啟動脫離 SSH 的 tmux 訓練和 TensorBoard 面板。完整的本機端口轉發、日誌、停止方式見 [遠端訓練說明](../../../docs/remote_training.md)。本次配置已開啟 TensorBoard，每 10 個 batch 記錄一次，並保存每輪訓練／驗證曲線。以下直接 Python 命令是前台執行方式，適合在已建立的 tmux 裡調試。

預設 20 epochs、batch_size 32、seed 7；真機歷史 10 幀，仿真歷史 1 幀；模型 width=96、layers=3、heads=4、latent=64。使用兩路合力和自／交叉重建，對齊方式為 InfoNCE，temperature=0.1，positive_mode=paired。已配對的真機／仿真樣本就是正樣本，無需額外類別標籤。

同一 episode 的重疊歷史窗口及兩條均無接觸的背景記錄不互為負樣本；它們也不會因此被改成正樣本。無接觸判據是當前真機合力 ≤0.1 N 且仿真有效單元最大深度 ≤1 μm。同一記錄的正樣本始終保留，所有窗口仍參與 reconstruction。若某個 anchor 沒有有效負樣本，只跳過其對比項，不回退到 MSE。不同 episode 的相似接觸仍可能是假負樣本，這是本次規則的限制。

訓練每輪打亂；驗證使用 seed=7 產生的固定混合順序，每輪保持一致，避免按 episode 連續讀取導致一批全是相鄰背景窗口。metrics.json 新增 alignment_anchor_fraction 和 alignment_negative_count，分別表示有效對比 anchor 比例及每個 anchor 的平均負樣本數。

資料集原始 NPZ 的 recommended_alignment=mse 是舊版導入建議；本次實際目標由 pretrain.json 決定，配對數值與劃分均未修改。原先的 MSE 預檢屬歷史記錄，當前 InfoNCE 預檢見 infonce_check.json。

先核對 `manifest.json`、`session_split.json`、`pretrain.json`。以下指令從倉庫根目錄執行：

```bash
cd /home/joe/TacDex

# 只校驗資料，不啟動訓練。
PYTHONPATH=src /home/joe/dexman_mujoco_replay/.venv/bin/python -m tacdex validate \
  --manifest configs/experiments/id3_latest4_pretrain_v1/manifest.json

# 核對完成後，由你自行執行此段。
PYTHONPATH=src /home/joe/dexman_mujoco_replay/.venv/bin/python -m tacdex pretrain \
  --manifest configs/experiments/id3_latest4_pretrain_v1/manifest.json \
  --config configs/experiments/id3_latest4_pretrain_v1/pretrain.json \
  --out runs/id3_latest4_pretrain_v1/alignment \
  --device cpu
```

已驗證的上述環境為 PyTorch 2.15.0+cpu，不支援 CUDA。若你改用已裝 CUDA 版 PyTorch 的環境，請替換 Python 路徑並設 `--device cuda`。不需要更改資料。

訓練會輸出 `config.json`、`metrics.json`、`best.pt`、`last.pt`；best 按 align_val 的總 loss 選取，不是獨立測試最佳模型。修改配置重跑時使用新實驗名稱／輸出目錄，避免覆蓋前一次結果。
