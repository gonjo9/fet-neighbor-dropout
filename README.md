資工四A 111502529 蔡承恩
資工四B 111502023 葛亭妤

# fet-neighbor-dropout

在 [Federated Transformer (FeT)](https://github.com/Xtra-Computing/FeT) 上實作並評估 **Neighbor Dropout**（多方 Vertical FL、fuzzy linkage 正規化）。本 repo **不含資料與實驗 log**，clone 後需依下方流程自行準備。

## Fork 說明

本 repo 為 **[Xtra-Computing/FeT](https://github.com/Xtra-Computing/FeT)** 的 **fork / derivative work**（NeurIPS 2024），以 monorepo 形式維護：

| 項目 | 說明 |
|------|------|
| **上游** | [https://github.com/Xtra-Computing/FeT](https://github.com/Xtra-Computing/FeT) |
| **本專題新增** | Neighbor Dropout（`FeT/src/model/FeT.py`、`--neighbor-dropout`）、實驗腳本（`FeT/scripts/`）、Windows 相容 shim |
| **授權** | 沿用上游 **Apache License 2.0**（見 `FeT/LICENSE`） |
| **未包含** | 上游完整實驗矩陣 log、資料集、FedSim 原始碼（請自行 clone） |

若需對照原始論文實作，請以上游 repo 為準；本 repo 聚焦 **Neighbor Dropout 擴充與專題復現流程**。

| 文件 | 內容 |
|------|------|
| `FeT/REPRODUCTION.md` | 環境、Step 0 baseline、Git 說明 |
| `FeT/README.md` | 上游 FeT 說明 |

---

## 目錄結構

```
fet-neighbor-dropout/          # 本 repo（monorepo）
├── FeT/                       # FeT + Neighbor Dropout 實作
│   ├── src/
│   ├── scripts/
│   └── REPRODUCTION.md
└── README.md                  # 本檔
```

FedSim 為**獨立上游**（取真實資料用），請自行 `git clone`，不包含在本 repo。

## 1. 環境

```powershell
cd FeT
py -3.11 -m venv .env
.\.env\Scripts\pip install -r requirements.txt

# GPU（CUDA 12.1，與論文一致）
.\.env\Scripts\pip uninstall torch torchvision -y
.\.env\Scripts\pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
```

Smoke test：

```powershell
.\scripts\run_baseline_step0.ps1 -Dataset gisette -Parties 10 -Seed 0 -Gpu -1 -Smoke
```

---

## 2. 資料準備

所有資料請放在 **`FeT/data/`** 下。repo 內**沒有**這些檔案。

### 2.1 合成資料：gisette、MNIST

與上游 FeT 相同：先下載 libsvm，再切成多方 pkl。

**步驟 A — 下載原始 libsvm**

在 **Git Bash**（或 WSL）於 `FeT/` 目錄：

```bash
bash src/script/download_dataset.sh
```

等價於：

- `data/syn/gisette/gisette.libsvm` ← [gisette_scale.bz2](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/gisette_scale.bz2)
- `data/syn/mnist/mnist.libsvm` ← [mnist.bz2](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/mnist.bz2)

**步驟 B — 多方分割（noise=0.05）**

必須用 **`FeT/.env`** 的 Python（NumPy 版本需與訓練一致）：

```powershell
cd FeT
.\.env\Scripts\python.exe run_splits.py
```

產出：`data/syn/{gisette,mnist}/noise0.05/party{10,20,30,40,50}/*.pkl`（各 150 檔）。

專題主實驗只需 **party=10**；其餘 party 數為 scale 實驗用。

---

### 2.2 真實資料：house、hdb、taxi

與 [FedSim](https://github.com/Xtra-Computing/FedSim) 論文設定相同。FeT 預期路徑：

| 資料集 | 必要檔案 | 路徑 |
|--------|----------|------|
| house | `house_clean.csv`、`airbnb_clean.csv` | `FeT/data/house/` |
| hdb | `hdb_clean.csv`、`school_clean.csv` | `FeT/data/hdb/` |
| taxi | `bike_201606_clean_sample_2e5.pkl`、`taxi_201606_clean_sample_1e5.pkl` | `FeT/data/nytaxi/` |

#### 方式 A — 從 FedSim repo 複製

```powershell
# 在 paper/ 同層或 paper/FedSim 已存在時
git clone https://github.com/Xtra-Computing/FedSim.git FedSim

New-Item -ItemType Directory -Force -Path FeT\data\house, FeT\data\hdb, FeT\data\nytaxi

Copy-Item FedSim\data\house\*.csv      FeT\data\house\
Copy-Item FedSim\data\hdb\*.csv        FeT\data\hdb\
Copy-Item FedSim\data\nytaxi\*.pkl     FeT\data\nytaxi\   # 若 FedSim 有提供 pkl
```

若 FedSim 公開 repo **未含** 大型 taxi pkl，改走方式 B。

#### 方式 B — 自行前處理 taxi

1. 下載 NYC 2016-06 原始 CSV 至 `FeT/data/nytaxi/`：
   - Citibike：`201606-citibike-tripdata.csv`
   - Yellow taxi：`yellow_tripdata_2016-06.csv`（約 1 GB+）
2. 在 `FeT/` 執行前處理腳本（需先 `cd` 至腳本預期工作目錄，或依腳本內 `chdir` 調整）：

```powershell
cd FeT
.\.env\Scripts\python.exe src\preprocess\nytaxi\clean_citibike.py
.\.env\Scripts\python.exe src\preprocess\nytaxi\clean_tlc.py
```

產出：`bike_201606_clean_sample_2e5.pkl`、`taxi_201606_clean_sample_1e5.pkl`。

house / hdb 若 FedSim 無 csv，需依 `FeT/src/preprocess/house/`、`FeT/src/preprocess/hdb/` 內腳本從原始來源清洗（hdb 需 OneMap API）。

---

### 2.3 檢查資料是否齊全

```powershell
cd FeT
# 合成：至少要有 gisette party10
Test-Path data\syn\gisette\noise0.05\party10\0.pkl
# 真實（跑 Phase 2c 才需要）
Test-Path data\house\house_clean.csv
Test-Path data\hdb\hdb_clean.csv
Test-Path data\nytaxi\bike_201606_clean_sample_2e5.pkl
```

---

## 3. 實驗（執行產物亦不入 Git）

log 與圖表預設寫入 `FeT/out/`（已在 `.gitignore`）。

```powershell
cd FeT

# Step 0 baseline
.\scripts\run_baseline_step0.ps1 -Dataset gisette -Parties 10 -Seed 0 -Gpu 0

# Phase 2 Supplement（Neighbor Dropout 跨資料集）
.\scripts\run_project_pipeline.ps1 -Supplement

# 從 log 產生 overfitting / t 檢定摘要
.\.env\Scripts\python.exe scripts\analyze_phase2_evidence.py

# Attention 機制分析（需另訓練 checkpoint，輸出至 out/analysis/attention/）
.\.env\Scripts\python.exe scripts\export_attention_stats.py -g 0
```

---

## 4. 參考

- **上游（fork 來源）**：[Xtra-Computing/FeT](https://github.com/Xtra-Computing/FeT)
- 論文：*Federated Transformer: Multi-Party Vertical Federated Learning on Practical Fuzzily Linked Data* (NeurIPS 2024) · [arXiv:2410.17986](https://arxiv.org/pdf/2410.17986)
- 真實資料來源說明：[Xtra-Computing/FedSim](https://github.com/Xtra-Computing/FedSim)
