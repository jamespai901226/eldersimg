"""
文字判斷理由產生器（目標三「可解釋」，§10.16 的第二批）

把四種資訊組成一段可讀的判斷理由：
  ① 模型判斷：5 seeds 平均機率（可選溫度校正）的前幾名與惡性總機率
  ② 影像特徵：ABCD（abcd_features.analyze_image；與驗證集良性病灶比較，abcd_text.describe）——只用於皮膚鏡影像
  ③ 模型注意區域：Grad-CAM 熱度落在病灶內的比例
  ④ 決策說明：期望代價決策與 argmax 的差異、期望獎勵、漏判懲罰
  ＋ 一致性提醒：模型判良性但 ABCD 可疑、或模型判惡性但 ABCD 不可疑時，引用測試集驗證結果（outputs/abcd/validation.json）；
    判為癌前者已建議門診追蹤，不提醒
手機照片：病灶分割不可靠（§10.16），不提供 ABCD，只保留 ①③④ 並說明原因。

函式 analyze_case() 與 build_explanation() 供 demo_app.py 使用。
命令列：替 docs/demo_examples 的 14 張範例產生理由 → outputs/abcd/explanations.md、explanations.json
用法：python scripts/explain.py [--penalty -2] [--no_calib]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abcd_features as af  # noqa: E402
import abcd_text as at  # noqa: E402
import preprocess as pp  # noqa: E402
from train_cnn import eval_tf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ZH = {"mel": "黑色素瘤", "bcc": "基底細胞癌", "scc": "鱗狀細胞癌", "akiec": "光化性角化症／上皮內癌",
      "nv": "痣", "bkl": "良性角化病變", "df": "皮膚纖維瘤", "vasc": "血管病變"}
GROUP_ZH = {"malignant": "惡性", "precancer": "癌前", "benign": "良性"}
ADVICE = {"malignant": "建議盡速轉診皮膚科", "precancer": "建議安排皮膚科門診追蹤", "benign": "傾向良性，建議定期自我觀察"}


def _forward(model, x256, target=None):
    x = eval_tf(torch.from_numpy(x256).permute(2, 0, 1)).unsqueeze(0).to(DEVICE)
    feats = model.features(x)
    logits = model.classifier(torch.flatten(F.adaptive_avg_pool2d(feats, 1), 1))
    if target is None:
        return logits.detach()[0].double().cpu(), None
    g = torch.autograd.grad(logits[0, target], feats)[0]
    cam = F.relu((g.mean((2, 3), keepdim=True) * feats).sum(1, keepdim=True))
    return logits.detach()[0].double().cpu(), cam.detach()


def analyze_case(img, models, classes, groups, R, calibrated=True):
    """img：RGB uint8；models：[(model, T)]；回傳 dict（機率、決策、Grad-CAM、ABCD）"""
    cc = pp.shades_of_gray(img)
    x256 = np.asarray(Image.fromarray(cc).resize((256, 256), Image.BICUBIC))
    probs = []
    for m, T in models:
        logit, _ = _forward(m, x256)
        probs.append(torch.softmax(logit / (T if calibrated else 1.0), 0).numpy())
    p = np.mean(probs, 0)
    exp_r = p @ R
    k_arg, k_dec = int(p.argmax()), int(exp_r.argmax())
    cams = [_forward(m, x256, k_dec)[1] for m, _ in models]
    cam = torch.stack(cams).mean(0)  # (1, 1, 7, 7)
    cam224 = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    cam224 = (cam224 - cam224.min()) / (cam224.max() - cam224.min() + 1e-8)
    xa, mask, feats = af.analyze_image(img)
    cam_in = area = None
    if mask is not None:
        cm = F.interpolate(cam, size=mask.shape, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        cam_in = float(cm[mask > 0].sum() / max(cm.sum(), 1e-8))
        area = float(mask.mean() / 255)
    return {"p": p, "exp_r": exp_r, "k_arg": k_arg, "k_dec": k_dec, "cam224": cam224, "x256": x256,
            "x_abcd": xa, "mask": mask, "feats": feats, "cam_in": cam_in, "area": area,
            "classes": classes, "groups": groups}


def build_explanation(r, penalty, kind, calibrated=True, age=None):
    """回傳 (markdown 文字, ABCD 項目 list 或 None, 偏高數 k 或 None)"""
    cls, grp, p, er = r["classes"], r["groups"], r["p"], r["exp_r"]
    ka, kd = r["k_arg"], r["k_dec"]
    g_dec = grp[cls[kd]]
    model_mal = g_dec == "malignant"
    lines = [f"### 結論：{ADVICE[g_dec]}（期望代價決策：{ZH[cls[kd]]}，{GROUP_ZH[g_dec]}）", ""]

    # ① 模型判斷
    order = np.argsort(-p)[:3]
    p_mal = sum(p[i] for i, c in enumerate(cls) if grp[c] == "malignant")
    top = "、".join(f"{ZH[cls[i]]} {p[i]:.2f}" for i in order)
    lines += ["**① 模型判斷**", "",
              f"最可能的三個類別：{top}；惡性總機率 {p_mal:.2f}"
              f"（5 個模型平均{'，溫度校正' if calibrated else ''}）。", ""]

    # ② ABCD
    items, k = None, None
    if kind == "ham":
        f = r["feats"]
        if f.get("seg_ok") == 1:
            thr = at.load_thresholds()
            items, k = at.describe(f, thr)
            lines += ["**② 影像特徵（ABCD，與驗證集良性病灶比較）**", "",
                      "| 特徵 | 數值 | 判讀 |", "|---|---|---|"]
            for o in items:
                lines.append(f"| {o['name']} | {o['value']} | {'**偏高**：' if o['high'] else ''}{o['zh']} |")
            verdict = "**影像特徵支持惡性**" if k >= at.SUSPICIOUS_K else "影像特徵不明顯"
            lines += ["", f"→ 5 項中有 {k} 項偏高，{verdict}（「偏高」= 高於 75% 的良性病灶）。", ""]
        else:
            lines += ["**② 影像特徵（ABCD）**", "", f"病灶分割失敗（{f.get('seg_fail', '')}），不提供影像特徵。", ""]
    else:
        lines += ["**② 影像特徵（ABCD）**", "",
                  "手機照片的背景與光線變化大，病灶分割不可靠（測試中 6 張範例有 5 張分割錯誤），因此不提供影像特徵。", ""]

    # ③ Grad-CAM
    if r["cam_in"] is not None:
        note = "" if kind == "ham" else "（手機照片的病灶輪廓不可靠，此比例僅供參考）"
        lines += ["**③ 模型注意區域**", "",
                  f"Grad-CAM 熱度有 {100 * r['cam_in']:.0f}% 落在病灶內（病灶只占影像 {100 * r['area']:.0f}%）{note}。", ""]

    # ④ 決策說明
    lines += ["**④ 決策說明**", ""]
    if ka != kd:
        lines.append(f"單看機率最可能是{ZH[cls[ka]]}（{p[ka]:.2f}）；但依臨床代價計算，判為{ZH[cls[kd]]}的期望獎勵"
                     f"（{er[kd]:.2f}）高於判為{ZH[cls[ka]]}（{er[ka]:.2f}）。"
                     f"原因是漏判惡性的代價較高（漏判懲罰 {penalty}），因此採用{ZH[cls[kd]]}。")
    else:
        lines.append(f"期望代價決策與機率最高的類別一致：{ZH[cls[kd]]}（期望獎勵 {er[kd]:.2f}；漏判懲罰 {penalty}）。")
    lines.append("")

    # 一致性提醒（只用於皮膚鏡；數字取自測試集驗證）
    if k is not None:
        val = at.load_validation().get("consistency", {})
        sub = "65 歲以上" if (age and age >= 65) else "整體"
        if g_dec == "benign" and k >= at.SUSPICIOUS_K:  # 判為癌前者已建議門診追蹤，不提醒
            a = val.get(f"{sub}|model_良性|abcd_可疑", {}).get("mal_rate")
            b = val.get(f"{sub}|model_良性|abcd_不可疑", {}).get("mal_rate")
            if a is not None and b is not None:
                lines += [f"> ⚠️ **影像特徵可疑，與模型判斷不一致。** 測試集中這類情況（{sub}）的真實惡性比例約 {100 * a:.0f}%，"
                          f"是特徵不可疑時（{100 * b:.0f}%）的 {a / max(b, 1e-6):.1f} 倍，建議由醫師確認。", ""]
        elif model_mal and k < at.SUSPICIOUS_K:
            a = val.get(f"{sub}|model_惡性|abcd_不可疑", {}).get("mal_rate")
            if a is not None:
                lines += [f"> 影像特徵不明顯（測試集中這類情況的真實惡性比例約 {100 * a:.0f}%），轉診時可一併告知醫師。", ""]

    lines.append("<sub>影像特徵由傳統影像處理計算，不一定是模型實際的判斷依據。研究用途，非醫療診斷。</sub>")
    return "\n".join(lines), items, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--penalty", type=int, default=-2)
    ap.add_argument("--no_calib", action="store_true")
    args = ap.parse_args()
    import pandas as pd
    import demo_app as da  # 載入模型與矩陣（不會啟動介面）
    ex = pd.read_csv(ROOT / "docs/demo_examples/examples.csv")
    out_md = ["# 判斷理由範例（docs/demo_examples，14 張測試集影像）", "",
              f"漏判懲罰 {args.penalty}；{'未校正' if args.no_calib else '溫度校正'}；皮膚鏡用 HAM10000 色彩恆常化 Baseline A，"
              "手機照片用 PAD 調適模型（皆 5 seeds 平均）。", ""]
    rec = []
    for r in ex.itertuples():
        kind = "ham" if r.type == "皮膚鏡" else "pad"
        S = da.suite(kind)
        img = da.limit_size(np.asarray(Image.open(ROOT / "docs/demo_examples" / r.file).convert("RGB")))
        res = analyze_case(img, S["models"], S["classes"], S["groups"], S["matrix"](args.penalty), not args.no_calib)
        md, items, k = build_explanation(res, args.penalty, kind, not args.no_calib, age=r.age)
        out_md += [f"## {r.code}｜{r.type}｜真實：{ZH.get(r.dx, r.dx)}｜{r.age} 歲｜{r.note}", "", md, "", "---", ""]
        rec.append({"code": r.code, "true": r.dx, "argmax": S["classes"][res["k_arg"]],
                    "decision": S["classes"][res["k_dec"]], "abcd_high": k, "cam_in": res["cam_in"],
                    "items": [{x: o[x] for x in ["key", "value", "high"]} for o in items] if items else None})
        print(f"{r.code}: 真實 {r.dx} → argmax {rec[-1]['argmax']}、決策 {rec[-1]['decision']}、ABCD 偏高 {k}")
    out = ROOT / "outputs" / "abcd"
    (out / "explanations.md").write_text("\n".join(out_md), encoding="utf-8")
    (out / "explanations.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print("已輸出", out / "explanations.md")


if __name__ == "__main__":
    main()
