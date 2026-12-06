# 資料與實驗目錄

採用「原始交付包一次歸檔、適配資料按版本保存、實驗只引用清單」的方式。每個 episode 的真機與仿真資料保存在同一個 NPZ，避免分開移動後配對錯位；歷史窗口由 Dataset 即時生成，不預先儲存大量重疊窗口。

```text
TacDex/
├── data/
│   ├── raw/
│   │   └── id3_paired_latest4_sessions_20261118.zip
│   ├── datasets/
│   │   └── id3_latest4_20261118_v1/
│   │       ├── dataset.json          # 原始 ZIP 和逐 episode 哈希、版本說明
│   │       ├── episodes/<session>/<episode>.npz
│   │       ├── geometry.csv
│   │       ├── manifest.json         # 最初導入清單，非本次實驗劃分
│   │       ├── audit.json
│   │       └── assessment.zh-CN.md
│   └── id3_latest4_adapted_20261118 -> datasets/id3_latest4_20261118_v1
├── configs/experiments/
│   └── id3_latest4_pretrain_v1/
│       ├── manifest.json            # 本次訓練／驗證的實際劃分
│       ├── session_split.json
│       ├── pretrain.json
│       ├── preflight.json
│       └── README.md
└── runs/
    └── id3_latest4_pretrain_v1/alignment/  # 訓練啟動後才建立
```

目前適配 NPZ、圖表和品質資料總量約 2 MB，逐 episode 的 NPZ 已足夠，不必先轉成資料庫、HDF5 或 Parquet。將來當隨機讀取大量 episode 成為瓶頸，再按 profiling 結果考慮分片儲存。

原始交付包已複製至本倉庫 data/raw，與外部 replay 的交付 ZIP 哈希一致。適配 NPZ 僅移動目錄，沒有改動內容；舊路徑保留相對符號連結，因此先前的文件連結仍可使用。

每份新資料或適配規則變更應建立新版本，例如 `_v2`；不要就地修改已用於實驗的 episode。每次新的劃分、配置或訓練建立新實驗目錄；只新增 manifest 引用相同 episode，不複製訓練／驗證子集。`dataset.json` 記錄內容哈希，可以檢查是否被修改。

`data/` 與 `runs/` 已由 Git 忽略；程式、說明和 `configs/experiments/` 中的清單／配置可以版本管理。分享時攜帶 raw、dataset、實驗清單及所需權重，或單獨備份到資料儲存空間；不要只分享指向本機的連結。

第一次試訓練的完整劃分、覆蓋限制及可自行執行的命令見 [實驗說明](../configs/experiments/id3_latest4_pretrain_v1/README.md)。
