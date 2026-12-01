"""
互動展示介面（Gradio）：高齡皮膚癌輔助篩檢

分頁：
  ① 影像分析：上傳或選範例 → 前處理（色彩恆常化、毛髮去除遮罩）→ CNN 5 seeds 集成 → 溫度校正 →
     argmax vs. 期望代價決策（漏判懲罰可調）→ 三分類建議卡 → 文字判斷理由（explain.py：模型判斷、ABCD、
     Grad-CAM 病灶內比例、決策說明、一致性提醒）→ Grad-CAM 熱圖 → 病灶輪廓與 ABCD 表 → 期望獎勵表
     影像類型：皮膚鏡（HAM10000 模型）／手機照片（PAD-UFES-20 調適模型）
  ② VLM 推理（路線 2）：Qwen2.5-VL-3B 五個版本——SFT 固定模板、＋GRPO binary、＋GRPO clinical、
     B2 SFT 推理、B2＋GRPO（§10.18），可勾選比較；顯示 <think> 與 <answer>；B2 另附「理由核對表」
     （VLM 說的 5 項 ABCD 等級 vs. 影像處理算出的等級）。第一次使用時才載入（約 8–9 GB 顯存）。
     基底模型不合併，五個版本都是可切換的 LoRA；「SFT＋GRPO」由 combine_lora.py 接成單一 LoRA
     （checkpoints/vlm_combined/，數學上等同先合併 SFT 再加 GRPO）
  ③ 漏判懲罰與操作點：讀 outputs/penalty_sweep 的實驗結果，互動查看各懲罰值的漏判／過度轉診
  ④ 實驗結果圖表：docs/figures 的所有圖
  ⑤ 關於：方法摘要與免責聲明

只讀取已訓練的權重與 outputs/，不修改任何檔案。研究用途，非醫療診斷。
安裝：uv pip install gradio
用法：python scripts/demo_app.py            （瀏覽器開 http://127.0.0.1:7860）
      python scripts/demo_app.py --no_vlm   （不提供 VLM 分頁，啟動更快）
"""
import argparse
import html
import json
import sys
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import explain as ex  # noqa: E402
import abcd_text as T  # noqa: E402
import preprocess as pp  # noqa: E402
from pad_finetune import PAD6, matrix6  # noqa: E402
from penalty_sweep import matrix as matrix7  # noqa: E402
from train_cnn import DX_ORDER, GROUP_OF, GROUPS, eval_tf  # noqa: E402
from train_cnn_grpo import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [1, 2, 3, 4, 5]
pp.HAIR["thr"] = 15  # 與全資料前處理相同（§8.5）

ZH = {"mel": "黑色素瘤 Melanoma", "bcc": "基底細胞癌 BCC", "scc": "鱗狀細胞癌 SCC",
      "akiec": "光化性角化症／上皮內癌 AK", "nv": "黑色素細胞痣 Nevus", "bkl": "良性角化病變 BKL／SEK",
      "df": "皮膚纖維瘤 DF", "vasc": "血管病變 Vascular"}
GROUP6 = {"mel": "malignant", "bcc": "malignant", "scc": "malignant", "akiec": "precancer",
          "nv": "benign", "bkl": "benign"}
CARD = {
    "malignant": ("#c62828", "#fdecea", "惡性（疑似皮膚癌）", "建議盡速轉診皮膚科，進一步檢查（如皮膚鏡、切片）。"),
    "precancer": ("#ef6c00", "#fff3e0", "癌前病變", "建議安排皮膚科門診評估與追蹤。"),
    "benign": ("#2e7d32", "#e8f5e9", "良性", "目前傾向良性；建議定期自我觀察，若變大、變色、出血或潰瘍請就醫。"),
}
GROUP_ZH = {"malignant": "惡性", "precancer": "癌前", "benign": "良性"}


# ---------------- 模型 ----------------
def temperatures(csv, filt, n_default=1.0):
    try:
        d = pd.read_csv(ROOT / csv)
        for k, v in filt.items():
            d = d[d[k] == v]
        return {int(s): float(t) for s, t in d.groupby("seed")["T"].first().items()}
    except Exception:
        return {s: n_default for s in SEEDS}


def load_cnn(path, n_cls):
    m = build_model()
    if n_cls != 7:
        m.classifier[1] = nn.Linear(m.last_channel, n_cls)
    m.load_state_dict(torch.load(ROOT / path, map_location=DEVICE))
    return m.to(DEVICE).eval()


def load_suite(kind):
    if kind == "ham":
        Ts = temperatures("outputs/calibration/per_seed.csv",
                          {"dataset": "HAM10000", "prep": "cc", "model": "Baseline A", "calib": "T"})
        ms = [(load_cnn(f"checkpoints/v2_cc_A_s{s}.pt", 7), Ts.get(s, 1.0)) for s in SEEDS
              if (ROOT / f"checkpoints/v2_cc_A_s{s}.pt").exists()]
        return {"models": ms, "classes": DX_ORDER, "groups": GROUP_OF, "matrix": matrix7,
                "name": "MobileNetV2 Baseline A（色彩恆常化，HAM10000 皮膚鏡訓練）"}
    Ts = temperatures("outputs/pad_finetune/per_seed.csv", {"prep": "cc", "setting": "imagenet", "calib": "T"})
    ms = [(load_cnn(f"checkpoints/pad_ft_cc_imagenet_s{s}.pt", 6), Ts.get(s, 1.0)) for s in SEEDS
          if (ROOT / f"checkpoints/pad_ft_cc_imagenet_s{s}.pt").exists()]
    return {"models": ms, "classes": PAD6, "groups": GROUP6, "matrix": matrix6,
            "name": "MobileNetV2（色彩恆常化，PAD-UFES-20 手機照片訓練，§10.13）"}


SUITES = {}


def suite(kind):
    if kind not in SUITES:
        SUITES[kind] = load_suite(kind)
    return SUITES[kind]


# ---------------- 影像處理 ----------------
def limit_size(img, max_side=900):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = np.asarray(Image.fromarray(img).resize((int(w * s), int(h * s)), Image.BICUBIC))
    return img


def to256(img):
    return np.asarray(Image.fromarray(img).resize((256, 256), Image.BICUBIC))


def overlay(base_u8, cam):
    base = np.asarray(Image.fromarray(base_u8).resize((224, 224), Image.BICUBIC)).astype(np.float32) / 255
    heat = matplotlib.colormaps["inferno"](cam)[..., :3]
    return (np.clip(0.5 * base + 0.5 * heat, 0, 1) * 255).astype(np.uint8)


def forward_cam(model, img256, target):
    x = eval_tf(torch.from_numpy(img256).permute(2, 0, 1)).unsqueeze(0).to(DEVICE)
    feats = model.features(x)
    logits = model.classifier(torch.flatten(F.adaptive_avg_pool2d(feats, 1), 1))
    if target is None:
        return logits.detach()[0].double().cpu(), None
    g = torch.autograd.grad(logits[0, target], feats)[0]
    cam = F.relu((g.mean((2, 3), keepdim=True) * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].detach()
    return logits.detach()[0].double().cpu(), cam.cpu().numpy()


# ---------------- 分頁 ① ----------------
def analyze(img, kind_label, penalty, calibrated, age):
    if img is None:
        raise gr.Error("請先上傳影像或選擇範例")
    kind = "ham" if kind_label.startswith("皮膚鏡") else "pad"
    S = suite(kind)
    if not S["models"]:
        raise gr.Error("找不到模型權重（checkpoints/）")
    img = limit_size(np.asarray(Image.fromarray(img).convert("RGB")))
    cls, R = S["classes"], S["matrix"](penalty)
    # 模型判斷、Grad-CAM、ABCD（explain.py，§10.16）
    r = ex.analyze_case(img, S["models"], cls, S["groups"], R, calibrated)
    p, exp_r, k_arg, k_dec, cam = r["p"], r["exp_r"], r["k_arg"], r["k_dec"], r["cam224"]
    reason, items, k = ex.build_explanation(r, penalty, kind, calibrated, age)

    g_dec = S["groups"][cls[k_dec]]
    color, bg, gname, advice = CARD[g_dec]
    changed = "（決策改變了 argmax 的結果）" if k_arg != k_dec else ""
    elderly = ""
    if age and age >= 65:  # Gradio 6 的空白年齡會顯示為 0，視為未填
        elderly = ("<p style='margin:6px 0 0;color:#1f2328 !important'>👵 <b style='color:#1f2328 !important'>65 歲以上：</b>HAM10000 中高齡族群的惡性比例約為整體的 2.2 倍，"
                   "可考慮把漏判懲罰調到 −5 左右（見「漏判懲罰與操作點」分頁）。</p>")
    p_mal = sum(p[i] for i, c in enumerate(cls) if S["groups"][c] == "malignant")
    ink = "color:#1f2328 !important"  # 深色主題會覆蓋子元素文字顏色，逐一指定
    card = f"""
<div style="border-left:8px solid {color};background:{bg};padding:14px 18px;border-radius:8px;{ink}">
  <div style="font-size:1.35em;font-weight:700;color:{color} !important">{gname}</div>
  <div style="font-size:1.1em;margin-top:4px;{ink}">期望代價決策：<b style="{ink}">{ZH[cls[k_dec]]}</b> <span style="{ink}">{changed}</span></div>
  <div style="margin-top:4px;{ink}">一般分類（argmax）：{ZH[cls[k_arg]]}（機率 {p[k_arg]:.2f}）｜惡性總機率 {p_mal:.2f}</div>
  <p style="margin:8px 0 0;{ink}">{advice}</p>{elderly}
  <p style="margin:8px 0 0;font-size:0.85em;color:#5b6168 !important">模型：{S['name']}；{len(S['models'])} 個 seed 平均；
  {'溫度校正' if calibrated else '未校正'}；漏判懲罰 {penalty}。研究用途，非醫療診斷。</p>
</div>"""
    label = {ZH[c]: float(v) for c, v in zip(cls, p)}
    table = pd.DataFrame({"類別": [ZH[c] for c in cls], "三分類": [GROUP_ZH[S["groups"][c]] for c in cls],
                          "機率": np.round(p, 3), "期望獎勵 p·R": np.round(exp_r, 3)}
                         ).sort_values("期望獎勵 p·R", ascending=False)
    # 病灶輪廓與 ABCD 表
    seg = r["x_abcd"].copy()
    if r["mask"] is not None:
        cnts, _ = cv2.findContours(r["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(seg, cnts, -1, (0, 255, 255), 2)
    if items:
        abcd_df = pd.DataFrame({"特徵": [o["name"] for o in items], "數值": [o["value"] for o in items],
                                "偏高": ["是" if o["high"] else "否" for o in items], "判讀": [o["zh"] for o in items]})
    else:
        abcd_df = pd.DataFrame({"說明": ["手機照片或分割失敗：不提供 ABCD 特徵（§10.16）"]})
    hair, mask = pp.remove_hair(img)
    cc = pp.shades_of_gray(img)
    hair_vis = img.copy()
    hair_vis[mask > 0] = [0, 255, 255]
    note = (f"毛髮遮罩占 {100 * (mask > 0).mean():.1f}% 的像素（青色）。模型輸入只使用色彩恆常化"
            "（實驗中去毛髮沒有幫助，§10.8）；ABCD 分析使用去毛髮＋色彩恆常化後的影像。")
    return (card, reason, label, overlay(r["x256"], cam), seg, abcd_df, table, img, cc, hair_vis, hair, note)


# ---------------- 分頁 ② VLM ----------------
VLM = {}


def load_vlm():
    if "model" in VLM:
        return VLM
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    base = "Qwen/Qwen2.5-VL-3B-Instruct"
    proc = AutoProcessor.from_pretrained(base)
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda",
                                                        attn_implementation="sdpa")
    comb = ROOT / "checkpoints/vlm_combined"
    if not all((comb / n / "adapter_model.safetensors").exists() for n in ["binary", "clinical", "reason2_grpo"]):
        import combine_lora
        for n, (a, b) in combine_lora.PAIRS.items():
            combine_lora.combine(a, b, comb / n)
    model = PeftModel.from_pretrained(model, str(ROOT / "checkpoints/vlm/sft_cc"), adapter_name="sft")
    for name, path in [("binary", comb / "binary"), ("clinical", comb / "clinical"),
                       ("reason2", ROOT / "checkpoints/vlm/sft_reason2"), ("reason2_grpo", comb / "reason2_grpo")]:
        model.load_adapter(str(path), adapter_name=name)
    model.eval()
    VLM.update(model=model, proc=proc)
    return VLM


def vlm_once(img, variant):
    from vlm_zeroshot import LETTERS, PROMPT, parse
    V = load_vlm()
    model, proc = V["model"], V["proc"]
    pil = Image.fromarray(pp.shades_of_gray(limit_size(np.asarray(Image.fromarray(img).convert("RGB")))))
    pil = pil.resize((448, 448), Image.BICUBIC)
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[pil], return_tensors="pt").to("cuda")
    with torch.no_grad():
        model.set_adapter(variant)
        out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    resp = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    letter, strict = parse(resp)
    dx = DX_ORDER[LETTERS.index(letter)] if letter else None
    return resp, dx, strict


VLM_NAMES = {"sft": "SFT（固定模板）", "binary": "SFT＋GRPO（binary 獎勵）",
             "clinical": "SFT＋GRPO（clinical 臨床代價獎勵）",
             "reason2": "B2：SFT 推理（描述 ABCD 特徵）", "reason2_grpo": "B2：SFT 推理＋GRPO（平衡理由獎勵）"}
VLM_DEFAULT = [VLM_NAMES["sft"], VLM_NAMES["reason2_grpo"]]
LV_ZH = {1: "偏高", 0: "一般", None: "未提到"}


def reason_check(resp, items):
    """B2 理由核對表：VLM 說的等級 vs. 影像處理算出的等級（HTML）"""
    said = T.parse_levels(resp)
    rows, hit = [], 0
    for o in items:
        s, t = said[o["key"]], int(o["high"])
        ok = s == t
        hit += ok
        mark = "✓" if ok else "✗"
        col = "#2e7d32" if ok else "#c62828"
        td = "style='color:#1f2328 !important;background:#ffffff !important;padding:2px 8px'"
        rows.append(f"<tr><td {td}>{o['name']}</td><td {td}>{LV_ZH[s]}</td>"
                    f"<td {td}>{LV_ZH[t]}：{html.escape(str(o['value']))}</td>"
                    f"<td style='color:{col} !important;background:#ffffff !important;font-weight:700;padding:2px 8px'>{mark}</td></tr>")
    th = ("style='text-align:left;padding:2px 8px;border-bottom:1px solid #d0d7de;"
          "color:#1f2328 !important;background:#f6f8fa !important'")
    return (f"<table style='margin-top:6px;font-size:0.9em;color:#1f2328 !important;border-collapse:collapse'>"
            f"<tr><th {th}>特徵</th><th {th}>VLM 說</th><th {th}>影像處理算出</th><th {th}>一致</th></tr>"
            + "".join(rows) + f"</table><div style='font-size:0.85em;color:#5b6168 !important;margin-top:4px'>"
            f"理由核對：5 項中 {hit} 項一致。測試集平均約 0.70（偏高、一般各占一半），只比依類別套句型高 2–4 個百分點（§10.18）；"
            f"影像處理特徵本身也有分割誤差，手機照片不可靠。</div>")


def vlm_run(img, choices, progress=gr.Progress()):
    if img is None:
        raise gr.Error("請先上傳影像或選擇範例")
    if not choices:
        raise gr.Error("請至少勾選一個模型")
    progress(0, desc="載入 VLM（第一次約 30–60 秒）")
    load_vlm()
    variants = [k for k, v in VLM_NAMES.items() if v in choices]
    items = None
    if any(v.startswith("reason2") for v in variants):
        try:
            _, _, feats = ex.af.analyze_image(limit_size(np.asarray(Image.fromarray(img).convert("RGB"))))
            if feats.get("seg_ok") == 1:
                items, _ = T.describe(feats, T.load_thresholds())
        except Exception as e:  # noqa: BLE001
            print("ABCD 計算失敗：", e)
    blocks = []
    for i, v in enumerate(variants):
        progress((i + 0.5) / len(variants), desc=f"推論：{VLM_NAMES[v]}")
        resp, dx, strict = vlm_once(img, v)
        g = GROUP_OF.get(dx) if dx else None
        color = CARD[g][0] if g else "#5b6168"
        head = f"{ZH[dx]}（{GROUP_ZH[g]}）" if dx else "無法解析答案"
        blocks.append(f"""<div style="border:1px solid #d0d7de;border-left:6px solid {color};border-radius:8px;padding:12px 16px;margin-bottom:10px;background:#ffffff;color:#1f2328">
<div style="font-weight:700;color:#1f2328">{VLM_NAMES[v]}</div>
<div style="margin:4px 0;color:{color};font-size:1.1em"><b style="color:{color}">{head}</b>　<span style="font-size:0.8em;color:#5b6168">格式{'正確' if strict else '不完整'}</span></div>
<pre style="white-space:pre-wrap;background:#f6f8fa;color:#1f2328;padding:8px;border-radius:6px;margin:6px 0 0;font-size:0.95em">{html.escape(resp)}</pre>"""
                      + ((reason_check(resp, items) if items else
                          "<div style='font-size:0.85em;color:#5b6168;margin-top:4px'>病灶分割失敗，無法核對理由。</div>")
                         if v.startswith("reason2") else "") + "</div>")
    return "".join(blocks)


# ---------------- 分頁 ③ 懲罰掃描 ----------------
def sweep_table(calib):
    f = ROOT / "outputs/penalty_sweep/summary.json"
    if not f.exists():
        return pd.DataFrame({"訊息": ["找不到 outputs/penalty_sweep/summary.json，請先執行 penalty_sweep.py"]})
    d = json.loads(f.read_text(encoding="utf-8"))
    rows = []
    for pen in [-1, -2, -3, -5, -8, -12]:
        r = {"漏判懲罰": f"{pen}{'（原設定）' if pen == -2 else ''}"}
        for ds, sub, zh in [("HAM10000", "all", "HAM 整體"), ("HAM10000", "elderly", "HAM ≥65"),
                            ("PAD-UFES-20", "all", "PAD 整體")]:
            v = d.get(f"{ds}|{sub}|cc|{calib}|{pen}")
            if v:
                r[f"{zh} 漏判"] = round(v["miss"][0], 3)
                r[f"{zh} 過度轉診"] = round(v["over"][0], 3)
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------- 範例影像 ----------------
def examples():
    ex = {}
    # 精選範例（docs/demo_examples/examples.csv，§13）：放在選單最前面
    try:
        d = ROOT / "docs/demo_examples"
        for r in pd.read_csv(d / "examples.csv").itertuples():
            kind = "皮膚鏡（HAM10000 模型）" if r.type == "皮膚鏡" else "手機照片（PAD-UFES-20 模型）"
            ex[f"{r.code}｜{r.type}｜{r.dx}｜{r.age} 歲｜{r.note}"] = (str(d / r.file), kind, r.dx)
    except Exception as e:
        print("精選範例載入失敗：", e)
    try:
        t = pd.read_csv(ROOT / "data/splits/test.csv").set_index("image_id")
        for iid in pd.read_csv(ROOT / "outputs/gradcam/selected_ham.csv")["image_id"]:
            r = t.loc[iid]
            ex[f"皮膚鏡｜{r.dx}｜{r.age:.0f} 歲｜{iid}"] = (str(ROOT / r.path), "皮膚鏡（HAM10000 模型）", r.dx)
    except Exception as e:
        print("HAM 範例載入失敗：", e)
    try:
        sel = pd.read_csv(ROOT / "outputs/gradcam/selected_pad.csv")
        files = {p.name: p for p in (ROOT / "data/pad_ufes").rglob("*.png") if p.name in set(sel["img_id"])}
        dmap = {"MEL": "mel", "BCC": "bcc", "SCC": "scc", "ACK": "akiec", "NEV": "nv", "SEK": "bkl"}
        for r in sel.itertuples():
            if r.img_id in files:
                ex[f"手機照片｜{r.diagnostic}｜{r.age:.0f} 歲｜{r.img_id}"] = (str(files[r.img_id]),
                                                                          "手機照片（PAD-UFES-20 模型）", dmap[r.diagnostic])
    except Exception as e:
        print("PAD 範例載入失敗：", e)
    return ex


FIGS = [
    ("fig1_ablation.png", "消融實驗：4 種前處理 × 4 種方法（§10.8）"),
    ("fig2_cc_elderly.png", "色彩恆常化對高齡子群的提升（§10.6）"),
    ("fig3_tradeoff.png", "漏判 vs. 過度轉診（§10.6）"),
    ("fig4_seed_variance.png", "各 seed 的漏判變異（§10.5）"),
    ("fig5_confusion.png", "三分類混淆矩陣"),
    ("fig6_route2.png", "VLM 路線 vs. CNN 路線（§9）"),
    ("fig7_grpo_stability.png", "GRPO 訓練穩定性（§10.7）"),
    ("fig8_cross_domain.png", "跨域：HAM10000 vs. PAD-UFES-20（§10.10）"),
    ("fig9_penalty_sweep.png", "漏判懲罰敏感度（§10.12）"),
    ("fig10_gradcam_ham.png", "Grad-CAM：HAM10000（§10.14）"),
    ("fig11_gradcam_pad.png", "Grad-CAM：手機照片（§10.14）"),
    ("preprocess_examples_thr15_a80_l50.png", "毛髮去除參數（最終版，§8.5）"),
]

ABOUT = """
## 高齡皮膚癌輔助篩檢：把臨床代價放進決策

**問題：** HAM10000 測試集中，65 歲以上的惡性比例（35.3%）約為整體（15.8%）的 2.2 倍；一般分類器約每 4 個癌症漏掉 1 個。

**流程：** 影像 → **Shades of Gray 色彩恆常化** → MobileNetV2（5 seeds 集成）→ **溫度校正** → **期望代價決策** argmax(p · R) → 三分類建議

**臨床代價矩陣**（列 = 真實、欄 = 預測）：

| 真實＼預測 | 惡性 | 癌前 | 良性 |
|---|---|---|---|
| 惡性 | +1 | −0.5 | **−2（可調）** |
| 癌前 | +0.3 | +1 | −1 |
| 良性 | −0.3 | −0.2 | +1 |

**主要結果（詳見 docs/EXPERIMENT_LOG.md、REPORT_OUTLINE.md）：**
- 期望代價決策在 HAM10000、PAD 直接預測、PAD 調適後三種情境都降低漏判（HAM 整體 0.287 → 0.222；配對 bootstrap p < 0.001）。
- 色彩恆常化提升高齡子群 balanced accuracy（0.609 → 0.682）。
- 把臨床代價寫進 GRPO 獎勵沒有穩定優於基準；GRPO 也讓模型過度自信（溫度 T ≈ 3.3）。
- 皮膚鏡模型直接用在手機照片上表現大幅下降；以約 1,400 張手機照片訓練後三分類 balanced accuracy 約 0.77。
- VLM（Qwen2.5-VL-3B）路線 balanced accuracy 約 0.39–0.46；原版推理文字為模板，B2 版會描述 ABCD 特徵，但只比依類別套句型略好（§10.18），僅供展示。

**⚠️ 研究用途展示，非醫療診斷。任何皮膚異常請諮詢皮膚科醫師。**
"""


def build(no_vlm):
    EX = examples()
    with gr.Blocks(title="高齡皮膚癌輔助篩檢 Demo") as demo:
        gr.Markdown("# 🩺 高齡皮膚癌輔助篩檢 Demo\n影像前處理 × CNN × 臨床代價決策 × Grad-CAM × VLM　｜　"
                    "**研究用途，非醫療診斷**")
        with gr.Tab("① 影像分析"):
            with gr.Row():
                with gr.Column(scale=1):
                    img = gr.Image(label="上傳病灶影像", type="numpy", height=320, format="png")
                    with gr.Row():
                        ex_dd = gr.Dropdown(choices=list(EX), value=None, label="或選擇測試集範例（未參與訓練）",
                                            scale=3)
                        ex_btn = gr.Button("📂 載入範例並分析", scale=1)
                    truth = gr.Markdown()
                    kind = gr.Radio(["皮膚鏡（HAM10000 模型）", "手機照片（PAD-UFES-20 模型）"],
                                    value="皮膚鏡（HAM10000 模型）", label="影像類型 → 使用的模型")
                    penalty = gr.Slider(-12, -1, value=-2, step=1, label="漏判懲罰（惡性判成良性的扣分；越負越保守）")
                    calibrated = gr.Checkbox(value=True, label="溫度校正（§10.11）")
                    age = gr.Number(value=None, minimum=0, label="年齡（選填，0 表示未填；≥65 會顯示高齡提醒）")
                    btn = gr.Button("🔍 分析", variant="primary")
                with gr.Column(scale=2):
                    card = gr.HTML()
                    reason = gr.Markdown()
                    with gr.Row():
                        probs = gr.Label(num_top_classes=7, label="各類別機率（5 seeds 平均）")
                        cam = gr.Image(label="Grad-CAM：模型注意區域（決策類別）", height=300)
                    with gr.Row():
                        seg_img = gr.Image(label="病灶分割（青色輪廓；ABCD 依此計算）", height=260)
                        abcd_tbl = gr.Dataframe(value=pd.DataFrame(columns=["特徵", "數值", "偏高", "判讀"]),
                                                label="ABCD 影像特徵（與驗證集良性病灶比較）", interactive=False)
                    table = gr.Dataframe(value=pd.DataFrame(columns=["類別", "三分類", "機率", "期望獎勵 p·R"]),
                                         label="期望代價決策：選期望獎勵最高的類別", interactive=False)
            gr.Markdown("### 影像前處理")
            with gr.Row():
                im_o = gr.Image(label="原始", height=220)
                im_cc = gr.Image(label="Shades of Gray 色彩恆常化（模型輸入）", height=220)
                im_m = gr.Image(label="毛髮偵測遮罩（black-hat ＋ 連通元件）", height=220)
                im_h = gr.Image(label="毛髮去除（Telea inpainting）", height=220)
            hair_note = gr.Markdown()

            def pick(name):
                if not name:
                    return gr.update(), gr.update(), ""
                path, k, dx = EX[name]
                return np.asarray(Image.open(path).convert("RGB")), k, f"**真實診斷：** {ZH[dx]}（{GROUP_ZH[GROUP6.get(dx, GROUP_OF.get(dx))]}）"

            outs = [card, reason, probs, cam, seg_img, abcd_tbl, table, im_o, im_cc, im_m, im_h, hair_note]
            ins = [img, kind, penalty, calibrated, age]
            # Gradio 6：下拉選單選取時才觸發；按鈕可重新載入同一個範例並直接分析
            ex_dd.input(pick, ex_dd, [img, kind, truth])
            ex_btn.click(pick, ex_dd, [img, kind, truth]).then(analyze, ins, outs)
            btn.click(analyze, ins, outs)
            for c in [penalty, calibrated, kind]:
                c.change(lambda *a: analyze(*a) if a[0] is not None else [gr.update()] * len(outs), ins, outs)

        if not no_vlm:
            with gr.Tab("② VLM 推理（路線 2）"):
                gr.Markdown("Qwen2.5-VL-3B：先 SFT，再以 GRPO 強化。前三個版本的 `<think>` 是模板句（不描述影像）；"
                            "**B2** 版本學會描述 5 項 ABCD 特徵，並附「理由核對表」與影像處理算出的特徵逐項對照（§10.18）。"
                            "⚠️ 所有 VLM 的 balanced accuracy 約 0.39–0.46，B2 的理由也只比依類別套句型略好，"
                            "**僅展示路線 2 的成果與限制，判讀請以 CNN 為準**。VLM 以皮膚鏡影像訓練，手機照片屬於域外。"
                            "第一次使用需載入模型（約 8–9 GB 顯存）。")
                with gr.Row():
                    with gr.Column(scale=1):
                        vimg = gr.Image(label="病灶影像", type="numpy", height=320, format="png")
                        vex = gr.Dropdown(choices=list(EX), value=None, label="或選擇範例")
                        vtruth = gr.Markdown()
                        vchoice = gr.CheckboxGroup(list(VLM_NAMES.values()), value=VLM_DEFAULT,
                                                   label="模型（可複選，每個約 5–10 秒）")
                        vbtn = gr.Button("🧠 產生回答", variant="primary")
                        copy = gr.Button("使用「影像分析」分頁的影像")
                    with gr.Column(scale=2):
                        vout = gr.HTML()
                vex.input(lambda n: (pick(n)[0], pick(n)[2]) if n else (gr.update(), ""), vex, [vimg, vtruth])
                copy.click(lambda x: x, img, vimg)
                vbtn.click(vlm_run, [vimg, vchoice], vout)

        with gr.Tab("③ 漏判懲罰與操作點"):
            gr.Markdown("改變臨床代價矩陣中「惡性 → 良性」的懲罰，重新做期望代價決策（Baseline A，色彩恆常化，5 seeds 平均；"
                        "測試集實驗結果，§10.12）。懲罰越重，漏判越少、過度轉診越多。")
            sc = gr.Radio(["raw", "T", "BCTS"], value="T", label="機率校正（raw＝未校正、T＝溫度校正、BCTS＝溫度＋類別偏移）")
            st = gr.Dataframe(value=sweep_table("T"), interactive=False)
            sc.change(sweep_table, sc, st)
            if (ROOT / "docs/figures/fig9_penalty_sweep.png").exists():
                gr.Image(str(ROOT / "docs/figures/fig9_penalty_sweep.png"), label="fig9", show_label=True)

        with gr.Tab("④ 實驗結果圖表"):
            items = [(str(ROOT / "docs/figures" / f), c) for f, c in FIGS if (ROOT / "docs/figures" / f).exists()]
            gr.Gallery(value=items, columns=3, label="點擊放大")

        with gr.Tab("⑤ 關於"):
            gr.Markdown(ABOUT)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_vlm", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="產生 Gradio 公開連結（預設關閉）")
    args = ap.parse_args()
    print("載入 CNN 模型…")
    suite("ham")
    suite("pad")
    build(args.no_vlm).launch(server_name="127.0.0.1", server_port=args.port, share=args.share)
