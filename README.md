# 高齡皮膚癌輔助篩檢：影像前處理 × 臨床代價決策 × GRPO 強化學習

影像處理期末專題（高齡科技與智慧健康）｜指導教授：夏至賢｜GitHub：https://github.com/jamespai901226/eldersimg

本專題針對 65 歲以上族群的皮膚病灶影像，比較兩種把「漏判惡性比誤報嚴重」的臨床代價放進模型的方式：

- **放進訓練**：以臨床代價矩陣作為 GRPO 強化學習的獎勵（CNN 與 VLM 兩條路線）
- **放進決策**：不重新訓練，直接以期望代價決策 `argmax(p · R)` 選擇診斷

並評估影像前處理（色彩恆常化、毛髮去除）、手機照片跨域與少量調適，以及以 ABCD 影像特徵產生可驗證的判斷理由。

> 研究用途，非醫療診斷。

---

## 主要結果（HAM10000 測試集，色彩恆常化，5 個種子平均）

| 方法 | 惡性漏判 | 過度轉診 | balanced acc | 65 歲以上漏判 |
|---|---|---|---|---|
| A　MobileNetV2（Baseline） | 0.287 | 0.114 | 0.725 | 0.235 |
| A＋期望代價決策 | **0.222** | 0.154 | 0.717 | 0.176 |
| B　GRPO binary | 0.229 | 0.134 | 0.695 | 0.194 |
| GRPO clinical（臨床代價獎勵） | 0.255 | 0.121 | 0.679 | 0.203 |
| GRPO barata（Barata 2023 專家獎勵表） | 0.218 | 0.143 | 0.686 | 0.176 |
| GRPO barata＋溫度校正＋Barata 決策 | **0.130** | 0.227 | 0.663 | **0.101** |

- 期望代價決策在 4 個情境都顯著降低漏判（配對 bootstrap，p < 0.001），且 balanced accuracy 不變；GRPO 不穩定，自訂臨床矩陣作為獎勵反而比 binary 多漏判。
- 色彩恆常化使 65 歲以上子群 balanced accuracy +0.073（Holm 校正後 p < 0.001）；毛髮去除無顯著幫助。
- 皮膚鏡模型直接用於手機照片（PAD-UFES-20），三分類 balanced accuracy 約 0.77 → 0.45；只要 50 張手機照片調適即升到 0.61–0.69。
- EfficientNet-B0 與 MobileNetV2 無顯著差異；VLM（Qwen2.5-VL-3B）balanced accuracy 約 0.42–0.46，遠低於 CNN。

完整數字、設定與每一步的錯誤紀錄見 `docs/EXPERIMENT_LOG.md`。

---

## 資料夾結構

```
eldersimg/
├── README.md                 本檔
├── requirements.txt          Python 套件
├── scripts/                  全部程式（33 個，約 5,900 行）
├── docs/
│   ├── EXPERIMENT_LOG.md     實驗紀錄（設定、結果、錯誤與處理）
│   ├── 期末書面報告_論文格式.docx
│   ├── 高齡皮膚癌輔助篩檢_期末報告.docx   技術補充版（47 頁）
│   ├── DEMO_拍攝清單與旁白稿.docx
│   ├── figures/              報告與簡報用圖（fig1–fig14）
│   └── demo_examples/        展示介面用的 14 張範例影像（皆取自測試集）
├── outputs/                  實驗結果摘要（summary.md／.json；不含大型中間檔）
├── data/                     資料集（不隨程式碼提供，見下方「資料下載」）
└── checkpoints/              模型權重（不隨程式碼提供，另附 demo 權重壓縮檔）
```

---

## 環境

| 項目 | 版本 |
|---|---|
| 作業系統 | Windows 11 + WSL2（Ubuntu 24.04） |
| GPU | NVIDIA RTX 5080 16 GB（CUDA 12.8） |
| Python | 3.11 |
| PyTorch | 2.11.0+cu128、torchvision 0.26.0+cu128 |
| 其他 | transformers 5.23.0、trl 1.18.1、peft 0.21.3、gradio 6.32.0 |

```bash
uv venv ~/venvs/elders --python 3.11
source ~/venvs/elders/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
```

---

## 資料下載

| 資料集 | 來源 | 放置位置 |
|---|---|---|
| HAM10000（10,015 張皮膚鏡影像） | Harvard Dataverse，doi:10.7910/DVN/DBW86T | `data/HAM10000/images/ISIC_*.jpg`、`data/HAM10000/HAM10000_metadata` |
| PAD-UFES-20（2,298 張手機照片） | https://data.mendeley.com/datasets/zr7vgbcyr2/1 | `data/pad_ufes/`（`metadata.csv` 與 `images/` 下的 png） |

資料切分檔 `data/splits/*.csv` 已隨附（依病灶／病人切分，seed 42）；若重新執行 `prepare_data.py` 會得到相同結果。

---

## 執行順序（皆在專案根目錄執行）

| 步驟 | 指令 | 說明 |
|---|---|---|
| 1. 資料切分 | `python scripts/prepare_data.py --rl_frac 0.3` | 依病灶切 70／15／15；訓練集再分 SL／RL 子集 |
| 2. 前處理快取 | `python scripts/preprocess.py` | 色彩恆常化、毛髮去除、兩者 |
| 3. 消融實驗 | `SEEDS="1 2 3 4 5" CACHE_TAG=cc bash scripts/run_ablation.sh` | A、A＋決策、GRPO binary、GRPO clinical；`CACHE_TAG` 可為空／cc／hair／both |
| 4. Barata 獎勵 | `bash scripts/run_barata_grpo.sh`，再 `python scripts/barata_reward.py` | 專家獎勵表用於 GRPO 與決策 |
| 5. 校正與操作點 | `python scripts/calibrate.py`、`python scripts/penalty_sweep.py` | 溫度校正；漏判懲罰 −1～−12 |
| 6. 統計檢定 | `python scripts/bootstrap_ci.py`、`python scripts/bootstrap_prep.py` | 配對 bootstrap＋Holm 校正 |
| 7. 跨域與調適 | `python scripts/eval_pad.py`、`python scripts/pad_finetune.py`、`bash scripts/run_bc.sh` | 手機照片測試、學習曲線、EfficientNet-B0 |
| 8. VLM 路線 | `bash scripts/run_route2.sh`、`bash scripts/run_reason.sh`、`bash scripts/run_reason2.sh` | Qwen2.5-VL-3B：SFT → GRPO；ABCD 推理 |
| 9. 可解釋性 | `python scripts/abcd_features.py`、`python scripts/gradcam.py`、`python scripts/explain.py` | ABCD 特徵、Grad-CAM、文字理由 |
| 10. 圖表 | `python scripts/make_figures.py` | 輸出到 `docs/figures/` |

各程式的參數說明：`python scripts/<名稱>.py -h`，或見程式開頭的說明。

---

## 互動展示介面（Gradio）

```bash
python scripts/demo_app.py --no_vlm   # 只用 CNN（需 checkpoints/v2_cc_A_s1–5.pt）
python scripts/demo_app.py            # 含 VLM 分頁（需 VLM LoRA 權重與約 8–9 GB 顯存）
```

瀏覽器開啟 http://127.0.0.1:7860。分頁：① 影像分析（前處理、5 種子集成、溫度校正、期望代價決策、漏判懲罰滑桿、Grad-CAM、ABCD 與文字理由）② VLM 推理與理由核對表 ③ 漏判懲罰與操作點 ④ 實驗結果圖表 ⑤ 關於。

若只想執行展示，解壓 `checkpoints_demo.zip` 到專案根目錄即可（MobileNetV2 皮膚鏡模型與手機照片模型各 5 個種子），不需重新訓練。

---

## 程式一覽（`scripts/`）

| 類別 | 程式 |
|---|---|
| 資料與前處理 | `prepare_data.py`、`preprocess.py` |
| CNN 訓練 | `train_cnn.py`（MobileNetV2／EfficientNet-B0）、`train_cnn_grpo.py`（CNN-GRPO） |
| VLM | `vlm_zeroshot.py`、`train_sft.py`、`train_grpo.py`、`eval_vlm.py`、`make_reason_data.py`、`eval_reasoning.py`、`combine_lora.py` |
| 決策與校正 | `eval_decision.py`、`calibrate.py`、`penalty_sweep.py`、`barata_table.py`、`barata_reward.py` |
| 統計 | `bootstrap_ci.py`、`bootstrap_prep.py` |
| 跨域 | `eval_pad.py`、`pad_finetune.py`、`pad_learning_curve.py` |
| 可解釋性 | `abcd_features.py`、`abcd_text.py`、`gradcam.py`、`explain.py` |
| 展示與圖表 | `demo_app.py`、`make_figures.py` |
| 批次腳本 | `run_ablation.sh`、`run_barata_grpo.sh`、`run_bc.sh`、`run_route2.sh`、`run_reason.sh`、`run_reason2.sh` |

---

## 參考

- Barata et al., A reinforcement learning model for AI-based decision support in skin cancer, *Nature Medicine*, 2023（專家獎勵表數值取自作者公開程式 https://github.com/catarina-barata/Skin_RL，Apache-2.0）
- Shao et al., DeepSeekMath（GRPO），2024；Liu et al., Visual-RFT, ICCV 2025
- Tschandl et al., HAM10000, *Scientific Data*, 2018；Pacheco et al., PAD-UFES-20, *Data in Brief*, 2020
- 完整參考文獻見 `docs/期末書面報告_論文格式.docx`

## 限制

代價矩陣為自訂、未經皮膚科醫師校正；GPU 訓練不可完全重現（以 5 個種子＋bootstrap 呈現變異）；高齡測試樣本 400 張；手機照片來自單一醫院；VLM 推理文字由 ABCD 特徵自動產生，非醫師撰寫。
