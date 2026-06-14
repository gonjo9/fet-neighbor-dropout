# FeT 復刻流程（Step 0 → Phase 1/2）

## 環境（一律在 `.env`）

```powershell
cd C:\Users\Ke\Desktop\paper\FeT
py -3.11 -m venv .env
.\.env\Scripts\pip install -r requirements.txt
# GPU（RTX 4060 等）：將 CPU 版 torch 換成 CUDA 12.1（與論文一致）
.\.env\Scripts\pip uninstall torch torchvision -y
.\.env\Scripts\pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
```

- 論文建議 Python 3.10；Windows 上可用 **3.11**（已驗證可安裝 `torch==2.1.2`）。
- 舊的 `fet_env`（Python 3.14）請勿再用於訓練。

## 資料集

```powershell
# 分割必須用 .env 執行（與 pickle / numpy 1.24 一致；勿用 fet_env / Python 3.14）
.\.env\Scripts\python run_splits.py
```

輸出：`data/syn/{gisette,mnist}/noise0.05/*.pkl`（與 `split_scale.sh` 一致）。

若曾用其他 Python 版本分割，請重新執行 `run_splits.py`，否則訓練會出現 `No module named 'numpy._core'`。

## Git（monorepo）

本專題以 **repo 根目錄** 為單一 Git 仓库（含 `FeT/` 與 Neighbor Dropout 改動）。上游 FeT：[Xtra-Computing/FeT](https://github.com/Xtra-Computing/FeT)。

```powershell
# 在 repo 根目錄（非 FeT/ 子目錄）
git remote add origin https://github.com/<你的帳號>/fet-neighbor-dropout.git
git push -u origin main
```

FedSim 為獨立上游，請自行 clone，不包含在本 repo（見根目錄 `README.md`）。

## Step 0：Baseline（完美復刻原始行為）

使用與 `src/script/run_scale.sh` 相同超參（單次 smoke 或完整實驗）。

```powershell
# Smoke：2 epochs，確認 pipeline（CPU/GPU 皆可）
.\scripts\run_baseline_step0.ps1 -Dataset gisette -Parties 10 -Seed 0 -Gpu -1 -Smoke

# 正式單次 FeT（預設 100 epochs，與論文腳本一致）
.\scripts\run_baseline_step0.ps1 -Dataset gisette -Parties 10 -Seed 0 -Gpu 0

# Solo baseline
.\scripts\run_baseline_step0.ps1 -Dataset gisette -Parties 10 -Seed 0 -Gpu 0 -Solo
```

完整 scale 矩陣（5 seeds × 5 party counts × 2 datasets）請在 Linux/GPU 環境執行 `bash src/script/run_scale.sh`，或自行迴圈呼叫 `scripts/run_baseline_step0.py`。

**驗收**：test accuracy 與論文 Figure 7 / `run_scale.sh` 輸出同數量級；Step 0 通過後才合併 Phase 1。

## Phase 1 / 2

見專題計畫 `../復刻與優化計畫.MD`。僅在 `phase1-engineering` 分支修改 `train_fet.py`、`Fit.py` 等。
