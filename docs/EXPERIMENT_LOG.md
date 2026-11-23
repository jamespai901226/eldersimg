# 實驗紀錄：高齡皮膚癌輔助篩檢（臨床代價獎勵 × GRPO）

> 本文件記錄每一步實作的做法、設定、結果與設計理由，供撰寫期末報告使用。
> 數字皆來自實際執行輸出；尚未執行的項目標示「待補」。

---

## 0. 時程

| 階段 | 日期 | 目標 | 狀態 |
|---|---|---|---|
| 第 1 週 | 11/19–11/25 | 環境、資料、Baseline A、VLM 選型 | 進行中（Baseline A、零樣本測試已完成 11/19） |
| 第 2 週 | 11/26–12/2 | GRPO（Baseline B、臨床獎勵） | 未開始 |
| 第 3 週 | 12/3–12/9 | 影像前處理、消融實驗 A–E | 未開始 |
| 緩衝 | 12/10–12/13 | 補實驗、圖表 | 未開始 |
| 簡報 | 12/14 起 | 撰寫期末簡報 | 未開始 |

---

## 1. 實驗環境（2026-11-19）

| 項目 | 規格 |
|---|---|
| 作業系統 | Windows 11 + WSL2（Ubuntu 24.04 LTS） |
| GPU | NVIDIA GeForce RTX 5080，16 GB VRAM |
| 驅動 | 610.88（支援 CUDA 13.3） |
| Python | 3.11.18（uv 建立虛擬環境 `~/venvs/elders`） |
| PyTorch | 2.11.0+cu128，torchvision 0.26.0+cu128 |
| 版本（關鍵） | transformers 5.23.0、trl 1.18.1、peft 0.21.3 |
| 其他套件 | pandas、scikit-learn、matplotlib、tqdm、opencv-python-headless、transformers、trl、peft、accelerate、datasets、qwen-vl-utils |

**選擇 WSL2 的理由：** GRPO 相關套件（TRL、bitsandbytes、vLLM）在 Linux 上支援較完整；程式碼放在 Windows 資料夾 `C:\Users\james\Desktop\eldersimg`，WSL 以 `/mnt/c/...` 存取。

**安裝備註：** PyTorch 初次安裝時 `nvidia-nccl-cu12` 下載逾時，設定 `UV_HTTP_TIMEOUT=600`、`UV_CONCURRENT_DOWNLOADS=2` 後成功。

---

## 2. 資料集：HAM10000

- **出處：** Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161. https://doi.org/10.1038/sdata.2018.161
- **下載來源：** Harvard Dataverse（doi:10.7910/DVN/DBW86T）
- **下載檔案：**
  - `HAM10000_images_part_1.zip`（1.37 GB）
  - `HAM10000_images_part_2.zip`（1.40 GB）
  - `HAM10000_metadata`（CSV 格式，無副檔名，690 KB）
- **存放位置：** `data/HAM10000/images/ISIC_xxxxxxx.jpg`、`data/HAM10000/HAM10000_metadata`
- **metadata 欄位：** `lesion_id, image_id, dx, dx_type, age, sex, localization, dataset`
- **規模：** 10,015 張皮膚鏡影像、7,470 個病灶（同一病灶可能有多張照片）

### 2.1 類別分布（全資料）

| 縮寫 | 英文 | 中文 | 三分類 | 張數 |
|---|---|---|---|---|
| mel | Melanoma | 黑色素瘤 | 惡性 | 1,113 |
| bcc | Basal cell carcinoma | 基底細胞癌 | 惡性 | 514 |
| akiec | Actinic keratosis / intraepithelial carcinoma | 光化性角化症／上皮內癌 | 癌前 | 327 |
| nv | Melanocytic nevus | 黑色素細胞痣 | 良性 | 6,705 |
| bkl | Benign keratosis-like lesion | 良性角化病變 | 良性 | 1,099 |
| df | Dermatofibroma | 皮膚纖維瘤 | 良性 | 115 |
| vasc | Vascular lesion | 血管病變 | 良性 | 142 |

**觀察：** 類別嚴重不平衡，nv 占 67%，df 只有 1.1%。訓練時需處理（Baseline A 使用加權交叉熵）。

---

## 3. 資料切分（`scripts/prepare_data.py`，2026-11-19）

### 3.1 做法

1. 讀取 metadata，檢查 10,015 張影像檔案全部存在（若有缺漏會直接報錯中止）。
2. **以病灶（lesion_id）為單位切分**：先把 7,470 個病灶各取其診斷，再切分病灶，最後把影像依所屬病灶分配到集合。
3. **分層抽樣（stratify by dx）**：先切 70%（train）/ 30%，再把 30% 對半切成 val / test，各集合類別比例一致。
4. 隨機種子固定為 42，確保可重現。
5. 切分後檢查：每個 lesion_id 只出現在一個集合（assert）。
6. 新增欄位：
   - `group`：三分類（malignant = mel、bcc；precancer = akiec；benign = nv、bkl、df、vasc），供臨床代價獎勵使用
   - `label`：7 類編號，順序固定為 mel, bcc, akiec, nv, bkl, df, vasc
   - `elderly`：age ≥ 65 為 1，否則為 0（年齡缺失視為 0），供高齡子群分析
   - `dx_en`、`dx_zh`：類別英文與中文名稱
   - `path`：影像相對路徑
7. 輸出 `data/splits/train.csv`、`val.csv`、`test.csv`。

### 3.2 為什麼以病灶切分

HAM10000 中同一病灶常有多張照片（角度、時間不同）。若以影像隨機切分，同一病灶可能同時出現在訓練與測試集，模型等於「看過考題」，測試分數會被高估（資料洩漏）。以 lesion_id 切分可避免此問題。

### 3.3 切分結果

| 集合 | 影像數 | 病灶數 |
|---|---|---|
| train | 6,981 | 5,229 |
| val | 1,532 | 1,120 |
| test | 1,502 | 1,121 |

**各類別 × 集合：**

| dx | train | val | test |
|---|---|---|---|
| mel | 773 | 173 | 167 |
| bcc | 361 | 82 | 71 |
| akiec | 222 | 53 | 52 |
| nv | 4,683 | 1,018 | 1,004 |
| bkl | 772 | 160 | 167 |
| df | 71 | 24 | 20 |
| vasc | 99 | 22 | 21 |

**三分類 × 集合：**

| group | train | val | test |
|---|---|---|---|
| benign | 5,625 | 1,224 | 1,212 |
| malignant | 1,134 | 255 | 238 |
| precancer | 222 | 53 | 52 |

### 3.4 高齡子群（age ≥ 65）

| 集合 | 高齡影像數 | 良性 | 惡性 | 癌前 | 年齡缺失 |
|---|---|---|---|---|---|
| train | 1,966 | 1,213 | 614 | 139 | 38 |
| val | 433 | 240 | 161 | 32 | 10 |
| test | 400 | 227 | 141 | 32 | 9 |

**觀察（可放報告）：** 測試集整體的惡性比例為 238 / 1,502 ≈ 15.8%，但 65 歲以上子群為 141 / 400 ≈ 35.3%，**高齡族群的惡性比例約為整體的 2.2 倍**，支持「高齡族群更需要降低惡性漏判」的研究動機。

---

## 4. Baseline A：MobileNetV2 監督式分類（`scripts/train_cnn.py`）

### 4.1 設定

| 項目 | 設定 |
|---|---|
| 模型 | MobileNetV2，ImageNet 預訓練（torchvision `IMAGENET1K_V2`），分類層改為 7 類 |
| 參考論文 | Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks," CVPR 2018. https://arxiv.org/abs/1801.04381 |
| 輸入 | 影像先縮為 256×256 存成快取（`data/cache/`），訓練時再裁成 224×224 |
| 資料增強（訓練） | RandomResizedCrop(224, scale 0.7–1.0)、水平／垂直翻轉、旋轉 ±30°、亮度／對比 ±0.1 |
| 損失函數 | 加權交叉熵，類別權重 = N / (K × n_c)（N 訓練總數、K=7、n_c 該類數量） |
| 最佳化 | AdamW，lr 3e-4，weight decay 1e-4，Cosine 學習率排程 |
| 訓練 | 25 epochs，batch size 64，bf16 混合精度 |
| 模型選擇 | 驗證集 balanced accuracy 最高的 epoch |
| 隨機種子 | 42 |

### 4.2 評估指標

- Accuracy、Balanced accuracy、Macro-F1
- 7 類各自的敏感度（recall），重點看 mel、bcc
- **惡性敏感度**：真實為惡性（mel、bcc）且預測為惡性的比例（三分類層級）
- **惡性漏判成良性比例**：真實惡性被判為良性的比例（最危險的錯誤）
- **平均臨床獎勵**：依下方代價矩陣計算每張影像的獎勵後取平均（越高越好）
- 以上指標另外在 65 歲以上子群計算

**臨床代價矩陣（列 = 真實，欄 = 預測）：**

| 真實＼預測 | 惡性 | 癌前 | 良性 |
|---|---|---|---|
| 惡性 | +1 | −0.5 | −2 |
| 癌前 | +0.3 | +1 | −1 |
| 良性 | −0.3 | −0.2 | +1 |

### 4.3 輸出檔案

- `checkpoints/baseline_a_best.pt`：最佳模型權重
- `outputs/baseline_a/metrics.json`：所有指標、訓練歷程、設定
- `outputs/baseline_a/test_predictions.csv`：每張測試影像的預測與 7 類機率
- `outputs/baseline_a/confusion_7.png`、`confusion_3.png`：混淆矩陣圖

### 4.4 結果（2026-11-19）

- 訓練時間：2.6 分鐘（25 epochs）；首次建立影像快取另需約 11 秒
- 最佳模型：第 20 個 epoch，驗證集 balanced accuracy = 0.7390
- 類別權重：mel 1.29、bcc 2.76、akiec 4.49、nv 0.21、bkl 1.29、df 14.05、vasc 10.07

**測試集整體（n = 1,502）vs. 65 歲以上子群（n = 400）：**

| 指標 | 整體 | 65 歲以上 |
|---|---|---|
| Accuracy | 0.8076 | 0.6775 |
| Balanced accuracy | 0.7063 | 0.6107 |
| Macro-F1 | 0.6882 | 0.6150 |
| 惡性敏感度（mel+bcc → 判為惡性） | 0.7017 | 0.7163 |
| **惡性漏判成良性** | **0.2437** | **0.2199** |
| 平均臨床獎勵 | 0.7475 | 0.5125 |

**7 類敏感度：**

| 類別 | 整體 | 65 歲以上 |
|---|---|---|
| mel 黑色素瘤 | 0.635 | 0.636 |
| bcc 基底細胞癌 | 0.803 | 0.849 |
| akiec 光化性角化症 | 0.808 | 0.719 |
| nv 痣 | 0.887 | 0.744 |
| bkl 良性角化 | 0.545 | 0.541 |
| df 皮膚纖維瘤 | 0.600 | 0.286 |
| vasc 血管病變 | 0.667 | 0.500 |

**三分類混淆矩陣（列 = 真實，欄 = 預測：惡性／癌前／良性）：**

| 真實＼預測 | 惡性 | 癌前 | 良性 |
|---|---|---|---|
| 惡性（238） | 167 | 13 | **58** |
| 癌前（52） | 5 | 42 | 5 |
| 良性（1,212） | 115 | 19 | 1,078 |

65 歲以上子群：惡性 [101, 9, **31**]、癌前 [4, 23, 5]、良性 [49, 10, 168]。

### 4.5 觀察與討論（可放報告）

1. **惡性漏判嚴重：** 238 個惡性病例中有 58 個（24.4%）被判為良性，約每 4 個癌症就漏掉 1 個；黑色素瘤敏感度只有 0.635。這正是本研究要用臨床代價獎勵解決的問題。
2. **高齡子群表現明顯較差：** balanced accuracy 從 0.706 降到 0.611，平均臨床獎勵從 0.748 降到 0.513。原因之一是高齡子群惡性比例較高（35.3%），漏判造成的扣分更多；另外良性類別（nv、df、vasc）在高齡子群的敏感度也明顯下降。
3. **加權交叉熵的代價：** 為了照顧少數類別，有 115 個良性病例被判為惡性（過度轉診）。在臨床代價矩陣中這只扣 0.3 分，代價遠低於漏判。
4. **過擬合跡象：** 訓練 loss 持續下降到 0.09，但驗證 balanced accuracy 在第 9 個 epoch 後大致持平於 0.70–0.74，之後的訓練幫助有限。

### 4.6 輸出檔案位置

`outputs/baseline_a/metrics.json`、`test_predictions.csv`、`confusion_7.png`、`confusion_3.png`；權重 `checkpoints/baseline_a_best.pt`。

---

## 5. VLM 零樣本測試（`scripts/vlm_zeroshot.py`）

### 5.1 目的

GRPO 只能強化模型「已經偶爾做得到」的行為。若 VLM 在未訓練時完全看不懂皮膚鏡影像、或不照指定格式回答，GRPO 的獎勵幾乎全為 0，組內無差異、優勢值為 0，模型學不起來。因此先測零樣本能力，決定是否需要先做監督式微調（SFT）暖身。

### 5.2 設定

| 項目 | 設定 |
|---|---|
| 模型 | Qwen2-VL-2B-Instruct（MedVLM-R1 使用的同一模型），bf16 |
| 樣本 | 驗證集每類最多 30 張（df、vasc 不足 30 張則全取），seed 42，共約 196 張 |
| 影像 | 原始影像縮放為 448×448 |
| 題型 | 7 選 1（A mel、B bcc、C akiec、D nv、E bkl、F df、G vasc） |
| 輸出格式 | `<think>推理</think><answer>字母</answer>` |
| 解碼 | greedy（do_sample=False），最多 256 tokens |
| 無法解析的回應 | 視為預測 nv（良性），為對漏判最不利的保守處理 |

**Prompt：**

```
You are a dermatology assistant. Look at this dermoscopic image of a skin lesion and choose the most likely diagnosis.
A. melanoma
B. basal cell carcinoma
C. actinic keratosis / intraepithelial carcinoma
D. melanocytic nevus
E. benign keratosis
F. dermatofibroma
G. vascular lesion
First describe the key visual features and your reasoning inside <think> </think>, then give only the option letter inside <answer> </answer>.
```

### 5.3 評估項目

格式完全正確率、可解析答案率、預測分布（檢查是否總是回答同一個選項）、7 類準確率（隨機猜約 0.143）、balanced accuracy、惡性敏感度、平均臨床獎勵。

### 5.4 結果：Qwen2-VL-2B-Instruct（2026-11-19）

- 樣本：196 張（akiec 30、bcc 30、bkl 30、mel 30、nv 30、df 24、vasc 22）；推論 0.2 分鐘
- 模型下載：約 4.4 GB，存放於 WSL `~/.cache/huggingface/`

| 指標 | 結果 |
|---|---|
| 格式完全正確率（`<think>…</think><answer>X</answer>`） | **0.000** |
| 可解析答案率（有 `<answer>X`） | **0.000** |
| 7 類準確率（無法解析視為 nv） | 0.153 |
| 惡性敏感度 | 0.000 |

**回應內容統計（人工檢視 `responses.jsonl`）：**

| 回應 | 次數 |
|---|---|
| `A. melanoma` | 122 |
| `A.` | 48 |
| `C.` | 14 |
| `G.`／`G. vascular lesion`／`G` | 12 |

- 回應最長僅 18 個字元，**完全沒有輸出推理過程，也沒有使用 `<answer>` 標籤**，只回答選項字母。
- 若改用寬鬆解析（取回應開頭的字母），預測分布為 mel 170、akiec 14、vasc 12，**87% 回答 A**，準確率 0.189，僅略高於隨機（0.143），屬於選項位置偏誤（傾向選第一個選項），而非真正辨識病灶。

### 5.4b 結果：Qwen3-VL-2B-Instruct 與 Qwen2.5-VL-3B-Instruct（2026-11-19）

同一份 196 張樣本、同一個 prompt、greedy 解碼、最多 256 tokens。

**三個模型比較：**

| 指標 | Qwen2-VL-2B | Qwen3-VL-2B | Qwen2.5-VL-3B |
|---|---|---|---|
| 下載大小 | 4.4 GB | 4.3 GB | 7.5 GB |
| 推論時間（196 張） | 0.2 分鐘 | 2.4 分鐘 | 1.4 分鐘 |
| 回應長度中位數（字元） | 約 10 | 1,176 | 362 |
| 含 `<think>` 的回應 | 0 | 0 | **196（100%）** |
| 格式完全正確率 | 0.000 | 0.000 | **0.990** |
| 可解析答案率 | 0.000 | 0.403 | **0.990** |
| 預測分布（主要） | 87% 回答 A（寬鬆解析） | nv 73、無法解析 117 | **mel 177（90%）** |
| 7 類準確率 | 0.153 | 0.153 | 0.153 |
| Balanced accuracy | 0.143 | 0.143 | 0.143 |
| 惡性敏感度 | 0.000 | 0.017 | 0.950 |
| 平均臨床獎勵 | −0.225 | −0.216 | 0.170 |

**各模型行為：**

- **Qwen3-VL-2B：** 會寫很長的特徵描述（例如顏色、網狀結構、血管），但**不使用 `<think>` 標籤**；117 筆在 256 tokens 內寫不完就被截斷，沒有給出答案。有給答案的 79 筆幾乎都選 nv。
- **Qwen2.5-VL-3B：** **幾乎完美遵守 `<think>…</think><answer>X</answer>` 格式**，推理內容也提到 irregular borders、uneven pigmentation 等皮膚鏡術語；但 90% 判為黑色素瘤，惡性敏感度 0.95 只是因為「什麼都判惡性」，balanced accuracy 仍等於隨機（0.143）。

### 5.5 討論

1. **三個模型在零樣本下都不具皮膚鏡判讀能力**（balanced accuracy 皆等於隨機 0.143），各自偏向單一答案（A／nv／mel）。差異在於「是否遵守輸出格式」：只有 Qwen2.5-VL-3B 做得到。
2. 若直接用此模型做 GRPO：格式獎勵幾乎全為 0、答案獎勵主要來自猜 A，組內獎勵差異小，訓練訊號弱，風險高。
3. 這與 Skin-R1（ECCV 2026）的做法一致：先以 SFT 建立基本能力與輸出格式，再以 GRPO 強化。
4. 後續處理見 5.6。

### 5.6 後續決策（暫定，待確認）

- **候選主模型：Qwen2.5-VL-3B-Instruct。** 理由：格式遵守率 99%，GRPO 的格式獎勵與答案解析可以直接運作；推理文字已具皮膚鏡術語，符合「輸出判斷理由」的目標。
- **風險：** 3B 模型在 16 GB 顯存上做 GRPO 較緊，需 LoRA、gradient checkpointing、每題 4 個回答、限制輸出長度。
- **待決定：** 是否先做 SFT 暖身。零樣本已能照格式回答，GRPO 取樣（temperature > 0）時組內答案會不同，理論上有學習訊號；若 GRPO 試跑（約 200 步）獎勵沒有上升，再改為先 SFT 後 GRPO。

---

## 6. Baseline B：標準 GRPO（0/1 獎勵）

待補。

## 7. 改良一：影像前處理（色彩恆常化、毛髮去除）

待補。

## 8. 改良二：臨床代價獎勵 GRPO

待補。

## 9. 消融實驗 A–E

待補。

---

## 附錄：檔案變更紀錄

| 日期 | 檔案 | 內容 |
|---|---|---|
| 2026-11-19 | `.gitignore` | 新增排除 `data/`、`outputs/`、`checkpoints/`、`*.safetensors`、`*.pt`、`*.pth` |
| 2026-11-19 | `scripts/prepare_data.py` | 新增：HAM10000 依病灶分層切分 |
| 2026-11-19 | `scripts/train_cnn.py` | 新增：Baseline A 訓練與評估 |
| 2026-11-19 | `docs/EXPERIMENT_LOG.md` | 新增：本紀錄文件 |
| 2026-11-19 | `docs/EXPERIMENT_LOG.md` | 更新：Baseline A 結果與討論（4.4–4.6） |
| 2026-11-19 | `scripts/vlm_zeroshot.py` | 新增：VLM 零樣本測試 |
| 2026-11-19 | `scripts/vlm_zeroshot.py` | 修正：抽樣改用 `pd.concat` 逐類抽樣（新版 pandas 的 `groupby().apply()` 會移除分組欄位 `dx`，導致 KeyError） |
| 2026-11-19 | `docs/EXPERIMENT_LOG.md` | 更新：VLM 零樣本結果與討論（5.4–5.5） |
| 2026-11-19 | `docs/EXPERIMENT_LOG.md` | 更新：Qwen3-VL-2B、Qwen2.5-VL-3B 零樣本結果與暫定決策（5.4b、5.5、5.6） |
