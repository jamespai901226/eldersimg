# 期末報告大綱：高齡皮膚癌輔助篩檢——把臨床代價放進決策

> 本文件由 `docs/EXPERIMENT_LOG.md` 整理而成（2026-11-24）。所有數字以實驗紀錄為準，括號內為對應章節（§）與圖。
> 用途：撰寫期末報告與 8 分鐘口頭報告的骨架。報告中的數字請回到紀錄文件核對後再引用。

---

## 0. 一句話主旨

> 在高齡族群（惡性比例是整體的 2.2 倍）的皮膚癌篩檢中，**把「漏判癌症比過度轉診嚴重」的臨床代價放進決策**，比把它寫進強化學習（GRPO）的獎勵更穩定、更便宜；色彩恆常化可提升高齡子群的判讀；換到手機照片時必須先用少量當地影像調適。

---

## 1. 主要結論與證據

| # | 結論 | 關鍵數字 | 證據（§／圖） | 穩健程度 |
|---|---|---|---|---|
| C1 | **期望代價決策穩定降低惡性漏判**（不需重新訓練） | HAM 整體漏判 0.290 → 0.215（無前處理）、0.287 → 0.222（色彩恆常化）；4 種前處理全部下降；配對 bootstrap 4 個情境皆 p < 0.001 | §10.8、§10.9；fig1、fig3 | ★★★ 最穩健 |
| C1b | 此效果在**三種情境都成立**：HAM10000、PAD 直接預測、PAD 調適後 | PAD 直接預測 0.453 → 0.387；PAD 調適後 0.092 → 0.042（懲罰 −5） | §10.10、§10.13；fig8 | ★★★ |
| C2 | **溫度校正＋期望代價決策**漏判最低 | HAM 整體 Baseline A 0.223 → 0.205；GRPO binary 0.207 → 0.167；PAD 0.453 → 0.367 | §10.11 | ★★ |
| C3 | **色彩恆常化提升高齡子群判讀** | Baseline A balanced acc 0.697 → 0.725；65 歲以上 0.609 → 0.682 | §10.6、§10.8；fig2 | ★★（跨域時只有小幅幫助） |
| C4 | **漏判懲罰是可在部署時調整的旋鈕**；原設定 −2 在 HAM 盛行率下偏寬鬆 | 65 歲以上：T＋懲罰 −5 漏判 0.106（原設定未校正 0.177），代價過度轉診 0.316 | §10.12；fig9 | ★★ |
| C5 | **CNN-GRPO 沒有穩定優於基準**；clinical 獎勵沒有優於 binary 獎勵（原假設不成立） | 色彩恆常化下 GRPO 顯著降漏判但 balanced acc 也顯著下降；clinical 漏判比 binary 高 0.026（p = 0.006） | §10.6–10.9；fig4、fig7 | 負面結果，誠實報告 |
| C6 | **GRPO 讓模型嚴重過度自信** | 擬合溫度 T ≈ 3.2–3.4（Baseline A 約 1.2）；ECE 0.19 vs. 0.06 | §10.11 | ★★ 新發現 |
| C7 | **VLM 路線（Qwen2.5-VL-3B SFT → GRPO）未達競爭力** | SFT balanced acc 0.424；GRPO clinical 漏判升到 0.605；沒有產生推理文字 | §5、§6、§9；fig6 | 負面結果 |
| C8 | **跨域到手機照片表現大幅下降**；少量當地影像調適後回升 | 三分類 balanced acc 約 0.45 → 約 0.77；漏判 0.43 → 0.06–0.09 | §10.10、§10.13；fig8、fig11 | ★★（同一醫院、不同病人） |
| C9 | HAM10000 預訓練對手機照片**沒有明顯幫助** | 只用 PAD 訓練與 HAM→PAD 微調相近（0.769–0.775 vs. 0.756–0.773） | §10.13 | 負面結果 |
| C10 | Grad-CAM：手機照片上 HAM 模型**注意區域偏離病灶**，調適後對準病灶 | BCC 熱圖落在病灶外；MEL 以 1.00 判成 bkl | §10.14；fig10、fig11 | 定性（每類 1 張） |

---

## 2. 已被後續實驗修正的說法（報告中避免前後矛盾）

| 舊說法 | 修正後 | 出處 |
|---|---|---|
| 3 seeds 時「色彩恆常化＋GRPO clinical 是最佳組合」 | GPU 非決定性，重跑不成立；以 5 seeds 為準，GRPO 未穩定優於基準 | §10.3 → §10.5、§10.6 |
| 「GRPO 與 Baseline A 的差距在標準差內」（以 seed 標準差判斷） | 配對 bootstrap：色彩恆常化下 GRPO **顯著**降低漏判，但 balanced acc 也顯著下降，屬取捨而非改善 | §10.8 → §10.9 |
| 期望代價決策是「期望代價最佳解」 | 未校正機率下是「加權 CE＋決策」的雙重偏向惡性；真正的期望獎勵最佳解（BCTS）在 HAM 上漏判反而較高 | §10.9 → §10.11 |
| BCTS 在 PAD 上有害 | 只是原設定 −2 的操作點不利；加重懲罰後 BCTS 的取捨曲線與 T 相近甚至略佳 | §10.11 → §10.12 |
| 「不能用於手機初篩」 | 直接使用不行；用約 1,400 張當地影像調適後可回到約 0.77 | §10.10 → §10.13 |

---

## 3. 書面報告章節大綱

### 3.1 摘要（約 250 字）
- 動機、方法（色彩恆常化、期望代價決策、GRPO、跨域測試）、主要數字（C1、C3、C5、C8）、結論。

### 3.2 緒論
- 高齡族群皮膚癌：HAM10000 測試集 65 歲以上惡性比例 35.3%，整體 15.8%（約 2.2 倍）（§3.4）。
- 臨床上漏判（延誤治療）遠比過度轉診嚴重；一般分類器把所有錯誤一視同仁。
- Baseline A 每 4 個癌症就漏掉 1 個（漏判 0.244，§4.5）。
- 研究問題：
  1. 影像前處理能否提升高齡子群的判讀？
  2. 把臨床代價放進「訓練」（GRPO 獎勵）還是「決策」（期望代價）比較有效？
  3. 模型能否用在長照場域常見的手機照片？

### 3.3 相關研究
- MobileNetV2（Sandler et al., CVPR 2018）：輕量 CNN，適合行動裝置。
- HAM10000（Tschandl et al., *Scientific Data* 2018）；PAD-UFES-20（Pacheco et al., *Data in Brief* 2020）。
- GRPO：DeepSeek-R1（Nature 2025）；Skin-R1（ECCV 2026）先 SFT 再 GRPO，獎勵無負分，作者將「依嚴重程度區分錯誤」列為未來工作 → 本研究的研究缺口（§11.1）。
- Barata et al.（2023）以強化學習做皮膚癌決策支援；臨床代價矩陣參考其精神（矩陣數值為本研究自訂，§11.1）。
- 色彩恆常化：Shades of Gray（Finlayson & Trezzi, 2004）；Barata et al., IEEE JBHI 2015。毛髮去除：DullRazor（Lee et al., 1997）。
- 機率校正：Guo et al., ICML 2017；Alexandari et al., ICML 2020。Grad-CAM：Selvaraju et al., ICCV 2017。

### 3.4 資料
- HAM10000：10,015 張、7 類；依病灶切分 70／15／15、依類別分層（§3）；訓練集再切 SL 70%（4,893）／RL 30%（2,088）（§7.7）。
- 三分類：惡性（mel、bcc）、癌前（akiec）、良性（nv、bkl、df、vasc）；高齡 = 年齡 ≥ 65。
- PAD-UFES-20：2,298 張手機照片、1,373 位病人；跨域測試用全部影像（§10.10），調適實驗依病人切分 60／20／20（§10.13）。

### 3.5 方法
1. **影像前處理（影像處理核心）**（§8）
   - Shades of Gray 色彩恆常化（p = 6）。
   - 類 DullRazor 毛髮去除：black-hat（17×17 十字）→ 門檻 15 → 連通元件過濾（面積 ≥ 80、最長邊 ≥ 50）→ 3×3 膨脹 → Telea inpainting；參數選擇過程放三張對照圖（`preprocess_examples_*.png`）。
2. **Baseline A**：MobileNetV2、加權交叉熵、25 epochs、以驗證集 balanced acc 選模型（§4）。
3. **臨床代價矩陣**（列 = 真實、欄 = 預測：惡性／癌前／良性）：惡性 [+1, −0.5, **−2**]、癌前 [+0.3, +1, −1]、良性 [−0.3, −0.2, +1]（自訂設計）。
4. **臨床代價放進訓練：GRPO**
   - 路線 1：CNN 的 softmax 當策略，G = 8 取樣、組內正規化優勢值、精確 KL（§7）。
   - 路線 2：Qwen2.5-VL-3B，SFT → GRPO，LoRA、k3 KL（§6、§9）。
   - binary 獎勵（只看對錯）vs. clinical 獎勵（加上代價矩陣）。
5. **臨床代價放進決策：期望代價決策** pred = argmax(p · R)（§7.7）。
6. **機率校正**：溫度校正（T）、BCTS（§10.11）；**漏判懲罰敏感度**（§10.12）。
7. **跨域與調適**：PAD-UFES-20 直接測試、依病人切分微調（§10.10、§10.13）。
8. **可解釋性**：Grad-CAM（§10.14）。
9. **統計**：5 seeds 平均 ± 標準差；配對 bootstrap（B = 2,000）（§10.9）。

### 3.6 實驗設定
- 環境：WSL2 Ubuntu 24.04、PyTorch（CUDA 12.8）、RTX 5080 16GB、bf16（§1）。
- 指標：balanced accuracy、惡性敏感度、**漏判成良性**（主要）、良性判惡性（過度轉診）、平均臨床獎勵；整體與 65 歲以上分開報告。

### 3.7 結果（建議順序）
1. Baseline A 與高齡子群的落差（§4.4）。
2. 前處理消融：4 種前處理 × 4 種方法（fig1、fig2；§10.8）。
3. 期望代價決策 vs. GRPO（fig3、fig4；bootstrap 表 §10.9）。
4. GRPO 不穩定與過度自信（fig7；§10.7、§10.11）。
5. 校正與漏判懲罰（fig9；§10.11、§10.12）。
6. VLM 路線（fig6；§9）。
7. 跨域與調適（fig8、fig11；§10.10、§10.13）。

### 3.8 討論
- 為什麼決策比訓練有效：不需重新訓練、可依場域盛行率與臨床偏好調整、結果穩定。
- 為什麼 GRPO 在這裡不穩：RL 子集只有約 2,100 張、類別平均取樣與獎勵效果混淆、訓練後機率過度自信（§10.6）。
- 獎勵矩陣與盛行率共同決定操作點（§10.11、§10.12）。
- 為什麼 VLM 失敗：零樣本無皮膚鏡判讀能力，GRPO 只能強化已有的能力；SFT 模板無法產生推理（§6.9、§9.6）。

### 3.9 限制（§11.5，共 8 點，報告時精簡為 5 點）
1. 臨床代價矩陣為自訂，未經皮膚科醫師校正。
2. GPU 訓練不可完全重現；以 5 seeds 為準。
3. 高齡子群樣本小（HAM 400 張、PAD 測試 200 張）。
4. PAD 調適與測試來自同一家醫院；MEL 在手機照片上最弱（訓練集只有 31 張）。
5. VLM 的推理文字為模板，未達可解釋性目標。

### 3.10 未來工作
- 由皮膚科醫師校正代價矩陣與漏判懲罰。
- 多機構手機影像、外部驗證。
- 以真實推理資料（如教科書推理軌跡）做 VLM SFT。
- 依場域盛行率自動調整先驗（prior shift 校正）。

### 3.11 結論
- 回應三個研究問題，各一句。

---

## 4. 8 分鐘口頭報告架構（約 12–14 頁）

| 時間 | 頁 | 內容 | 圖 |
|---|---|---|---|
| 0:00–0:45 | 1–2 | 題目；問題：高齡惡性比例 2.2 倍、每 4 個癌症漏 1 個 | Baseline A 三分類混淆矩陣（§4.4）或 fig5 |
| 0:45–1:45 | 3–4 | 方法總覽：前處理 → MobileNetV2 → 兩種放入臨床代價的方式（GRPO 訓練 vs. 期望代價決策） | 流程圖（自繪）＋代價矩陣 |
| 1:45–2:30 | 5 | 影像前處理：色彩恆常化、毛髮去除與參數選擇 | `preprocess_examples_thr15_a80_l50.png` |
| 2:30–3:30 | 6 | 結果①：色彩恆常化提升高齡子群 | fig2 |
| 3:30–4:45 | 7–8 | 結果②：期望代價決策穩定降漏判；GRPO 未穩定勝出 | fig3、fig1（或 bootstrap 表） |
| 4:45–5:30 | 9 | 漏判懲罰是可調的旋鈕；校正的影響 | fig9 |
| 5:30–6:45 | 10–11 | 結果③：手機照片跨域失敗 → 少量調適後回升；Grad-CAM | fig8、fig11 |
| 6:45–7:30 | 12 | 負面結果與原因：GRPO 不穩、過度自信；VLM 未達標 | fig7（或 fig6） |
| 7:30–8:00 | 13 | 結論、限制、未來工作 | — |

**現場展示（可選，約 1 分鐘）：** 用 `python scripts/demo_app.py` 在第 9 頁（懲罰旋鈕）或結論前展示：選一張高齡黑色素瘤範例 → 拖動漏判懲罰滑桿看決策如何改變（事先挑一張會改變的範例） → Grad-CAM。建議預錄螢幕影片當備案，避免現場環境出問題。

備用頁（問答時用）：fig4（seed 變異）、fig5（混淆矩陣）、fig6（VLM）、fig10（HAM Grad-CAM）、bootstrap 完整表。

---

## 5. 圖表選用

| 圖 | 主文 | 簡報 | 說明 |
|---|---|---|---|
| fig1_ablation | ✓ | 可選 | 完整消融 |
| fig2_cc_elderly | ✓ | ✓ | 色彩恆常化 × 高齡 |
| fig3_tradeoff | ✓ | ✓ | 漏判 vs. 過度轉診 |
| fig4_seed_variance | 附錄 | 備用 | 不可重現性 |
| fig5_confusion | ✓ | 可選 | 錯誤型態 |
| fig6_route2 | ✓ | 備用 | VLM 負面結果 |
| fig7_grpo_stability | ✓ | 可選 | GRPO 不穩定 |
| fig8_cross_domain | ✓ | ✓ | 跨域 |
| fig9_penalty_sweep | ✓ | ✓ | 懲罰旋鈕 |
| fig10_gradcam_ham | 附錄 | 備用 | HAM 熱圖 |
| fig11_gradcam_pad | ✓ | ✓ | 手機照片熱圖 |
| preprocess_examples_*（3 張） | ✓ | 1 張 | 參數選擇 |

**目前還沒有的圖（如需要可再做）：** 方法流程圖、PAD 調適前後的對照圖（§10.13 目前只有表格）。

---

## 6. 程式架構

### 6.1 資料流

```
HAM10000 原始影像 + metadata
   │  prepare_data.py（依病灶切分、SL/RL 子集）
   ▼
data/splits/*.csv ──► preprocess.py ──► data/cache/ham10000_256{,_cc,_hair,_both}.npy
   │                                     （train_cnn.load_cache 第一次也會建立原始快取）
   ▼
train_cnn.py（Baseline A） ──► checkpoints/v2*_A_s{seed}.pt、outputs/v2*/A_s*/test_predictions.csv
   │
   ├─► eval_decision.py（期望代價決策，只讀預測機率）
   ├─► train_cnn_grpo.py（路線 1 GRPO）──► checkpoints/cnn_grpo_*.pt、outputs/cnn_grpo/*
   │        （run_ablation.sh 串起：A → 決策 → GRPO binary／clinical，每個 seed）
   ├─► bootstrap_ci.py（配對 bootstrap，讀 test_predictions.csv）
   ├─► calibrate.py、penalty_sweep.py（讀權重，重算 logits；不訓練）
   ├─► eval_pad.py（跨域，讀權重）──► pad_finetune.py（依病人切分、微調）
   ├─► gradcam.py（讀權重，畫熱圖）
   └─► make_figures.py（只讀 outputs/，畫 fig1–fig9）

VLM 路線（路線 2）：vlm_zeroshot.py → train_grpo.py（直接 GRPO，失敗）
                     train_sft.py → train_grpo.py --adapter → eval_vlm.py（run_route2.sh 串起）
```

### 6.2 各程式重點

| 程式 | 角色 | 實作重點（報告可寫） |
|---|---|---|
| `prepare_data.py` | 資料切分 | **依 lesion_id 切分**，避免同一病灶的多張照片同時出現在訓練與測試（資料洩漏）；依類別分層；`--rl_frac 0.3` 再切出 GRPO 用的 RL 子集，讓 GRPO 看到 Baseline A 沒看過的資料 |
| `preprocess.py` | 影像處理 | Shades of Gray（Minkowski p 範數估光源）；black-hat 形態學抓細長深色結構＋連通元件過濾＋Telea inpainting；在原始解析度處理後才縮到 256；多行程平行 |
| `train_cnn.py` | Baseline A ＋ 共用函式庫 | 影像快取成 numpy（訓練 25 epochs 只要約 2.6 分鐘）；加權 CE；`compute_metrics` 統一定義所有指標（漏判、臨床獎勵、三分類混淆矩陣），其他程式都 import 它 |
| `train_cnn_grpo.py` | 路線 1 GRPO | 把 softmax 當策略；每張影像取樣 G = 8 個診斷；組內正規化優勢值；7 類離散分布可算**精確 KL**；參考模型為凍結的 Baseline A；BatchNorm 固定 |
| `eval_decision.py` | 期望代價決策 | 一行核心：`(probs @ R).argmax(1)`；R = 單位矩陣 ＋ 依三分類展開的代價矩陣 |
| `run_ablation.sh` | 批次實驗 | 環境變數控制 seeds 與前處理；自動彙整 summary.md |
| `bootstrap_ci.py` | 統計檢定 | 配對重抽樣（兩方法用同一組影像），每次重抽先算 5 個 seed 的差異再平均；檢查各模型的影像順序一致 |
| `eval_pad.py` | 跨域測試 | PAD 類別對應到 HAM；SCC 只算三分類惡性；同時以相同定義重算 HAM 結果做對照 |
| `calibrate.py` | 機率校正 | LBFGS 最小化 NLL 擬合 T（與每類偏移 b）；只用驗證集；ECE 15 bins |
| `penalty_sweep.py` | 敏感度分析 | 只改代價矩陣一格；獎勵一律用原矩陣算，讓不同設定可比較 |
| `pad_finetune.py` | 領域調適 | `StratifiedGroupKFold` 依病人切分（assert 檢查不重疊）；分類層改 6 類時沿用 HAM 對應權重列，SCC 以 BCC 列初始化 |
| `gradcam.py` | 可解釋性 | 自行實作 Grad-CAM：對最後特徵圖取梯度平均當權重；影像挑選不看模型結果 |
| `demo_app.py` | 互動展示（Gradio） | 5 個分頁：影像分析（前處理、5 seeds 集成、溫度校正、漏判懲罰滑桿、三分類建議卡、Grad-CAM）、VLM 推理、懲罰操作點、圖表、關於；只讀權重；VLM 以 adapter 切換三種版本（§13） |
| `make_figures.py` | 圖表 | 只讀 outputs/；固定順序配色（色盲驗證）；圖內英文 |
| `vlm_zeroshot.py`、`train_sft.py`、`train_grpo.py`、`eval_vlm.py`、`run_route2.sh` | 路線 2（VLM） | 自行實作 GRPO 迴圈（不用 TRL）：G 個回答、格式＋類別＋臨床獎勵、k3 KL、參考模型 = 關閉 LoRA 的原模型（省顯存）；SFT 後先合併 LoRA 再加新的 LoRA 做 GRPO |

### 6.3 設計原則（報告「實作」一節可提）
1. **不重新訓練就能做的分析都不重新訓練**（決策、校正、懲罰掃描、跨域、Grad-CAM 只讀權重）。
2. **防止資料洩漏**：HAM 依病灶、PAD 依病人切分；校正參數只用驗證集擬合。
3. **可重現**：固定 seed、5 seeds 平均；所有數字寫入 `outputs/*/summary.md` 與 json；紀錄文件記錄每一步。
4. **公平比較**：GRPO 與 Baseline A 用相同前處理與評估程式；懲罰掃描的獎勵一律以原矩陣計算；跨域比較時 HAM 與 PAD 用相同的三分類定義。

### 6.4 從頭重現的順序

```bash
python scripts/prepare_data.py --rl_frac 0.3
python scripts/preprocess.py --thr 15
SEEDS="1 2 3 4 5" bash scripts/run_ablation.sh                 # 無前處理
SEEDS="1 2 3 4 5" CACHE_TAG=cc bash scripts/run_ablation.sh    # 另有 hair、both
python scripts/bootstrap_ci.py
python scripts/eval_pad.py
python scripts/calibrate.py
python scripts/penalty_sweep.py
python scripts/pad_finetune.py
python scripts/gradcam.py
python scripts/make_figures.py
```

（穩定化 GRPO 的指令與路線 2 見紀錄文件 §10.7、§9.3。）

---

## 7. 撰寫前待確認

- [ ] 簡報字型與配色沿用提案簡報（中文標楷體、英文 Times New Roman、亮色背景）。
- [ ] 參考文獻完整書目與網址：以提案簡報與紀錄文件 §4.1、§8.1 為準；Skin-R1、Barata 2023 的完整書目請從提案簡報複製。
- [ ] 是否需要補「方法流程圖」與「PAD 調適前後」圖。
