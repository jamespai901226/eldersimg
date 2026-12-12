"""
影像前處理的配對 bootstrap 檢定（回應期中提問「光源校正真的可以用嗎？」與「毛髮預處理」，§17）

問題：色彩恆常化（Shades of Gray）、毛髮去除帶來的差異，是真的還是測試集抽樣的運氣？
資料：已存的 Baseline A（MobileNetV2）5 個種子的測試集預測，不需重新訓練、不需 GPU
  HAM10000 測試集（1,502 張）：outputs/{v2, v2_cc, v2_hair, v2_both}/A_s{seed}/test_predictions.csv
  PAD-UFES-20（2,298 張手機照片）：outputs/pad_ufes/pad_predictions_argmax.csv（只有「無」與「色彩恆常化」）
比較（差異 = 前者 − 後者）：
  色彩恆常化 − 無、去毛髮 − 無、兩者 − 無、兩者 − 色彩恆常化（色彩恆常化之外，再去毛髮有沒有額外幫助）
  PAD：色彩恆常化 − 無
決策規則：argmax（單純看前處理的效果，主要結果）；HAM 另附期望代價決策（clinical 矩陣）
指標：HAM——7 類 balanced accuracy、漏判成良性、良性判惡性；PAD——三分類 balanced accuracy、漏判、良性判惡性
方法：與 bootstrap_ci.py 相同。每次重抽樣兩種前處理用同一組影像（配對），5 個種子的差異取平均；
     B = 2000，95% CI 取 2.5／97.5 百分位，雙尾 p 值。
多重比較：主要結果（argmax）的每個指標，對所有「比較 × 子集」做 Holm 校正，報告校正後 p 值。
架構比較（2026-12-11，§17.3）：若 outputs/v2_cc_effb0/A_s*/ 存在，另做「EfficientNet-B0 − MobileNetV2」
  （兩者皆色彩恆常化），獨立成一個 Holm 家族，不影響前處理比較的校正後 p 值。
輸出 outputs/stats/prep_bootstrap.md、prep_bootstrap.json

用法（在專案根目錄 eldersimg/ 執行）：
    python scripts/bootstrap_prep.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_ci import load_preds, stats  # noqa: E402
from train_cnn import DX_ORDER, GROUP_OF, GROUPS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
G7 = np.array([GROUPS.index(GROUP_OF[d]) for d in DX_ORDER])
PREP = {"none": ("v2", "無"), "cc": ("v2_cc", "色彩恆常化"), "hair": ("v2_hair", "去毛髮"),
        "both": ("v2_both", "色彩恆常化＋去毛髮")}
HAM_PAIRS = [("cc", "none"), ("hair", "none"), ("both", "none"), ("both", "cc")]
ARCH = {"effb0": ("v2_cc_effb0", "EfficientNet-B0")}
ARCH_PAIRS = [("effb0", "cc")]
HAM_METRICS = [("bal_acc", "Balanced acc（7 類）"), ("miss", "漏判成良性"), ("over", "良性判惡性")]
PAD_METRICS = [("bal3", "Balanced acc（三分類）"), ("miss", "漏判成良性"), ("over", "良性判惡性")]


def pad_stats(g, pred_g, idx):
    """PAD：三分類指標；g、pred_g 為 0 惡性／1 癌前／2 良性"""
    yy, pp = g[idx], pred_g[idx]
    mal, ben = yy == 0, yy == 2
    rec = []
    for k in range(3):
        mk = yy == k
        cnt = mk.sum(1)
        rec.append(np.where(cnt > 0, ((pp == k) & mk).sum(1) / np.maximum(cnt, 1), np.nan))
    return {"bal3": np.nanmean(np.stack(rec, 1), 1),
            "miss": ((pp == 2) & mal).sum(1) / np.maximum(mal.sum(1), 1),
            "over": ((pp == 0) & ben).sum(1) / np.maximum(ben.sum(1), 1)}


def compare(fn, a_preds, b_preds, idx, full, metrics):
    """a_preds、b_preds：各種子的預測（list）；回傳各指標的點估計、CI、p"""
    S = len(a_preds)
    boot = {k: np.zeros(idx.shape[0]) for k, _ in metrics}
    point = {k: 0.0 for k, _ in metrics}
    for pa, pb in zip(a_preds, b_preds):
        sa, sb, fa, fb = fn(pa, idx), fn(pb, idx), fn(pa, full), fn(pb, full)
        for k, _ in metrics:
            boot[k] += (sa[k] - sb[k]) / S
            point[k] += float(fa[k][0] - fb[k][0]) / S
    out = {}
    for k, _ in metrics:
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        p = min(1.0, 2 * min((boot[k] <= 0).mean(), (boot[k] >= 0).mean()))
        out[k] = {"diff": point[k], "ci95": [float(lo), float(hi)], "p": float(p)}
    return out


def holm(ps):
    """Holm 校正：輸入 p 值 list，回傳校正後 p 值（同順序）"""
    m = len(ps)
    order = np.argsort(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def fmt_p(p, B):
    return f"< {1 / B:.4f}" if p == 0 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--rng", type=int, default=0)
    args = ap.parse_args()
    out_dir = ROOT / "outputs" / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []  # (資料集, 規則, 子集, n, 比較, 指標 key, 指標名稱, 結果 dict, 家族)

    # ---- HAM10000 ----
    preds = {k: {m: [load_preds(PREP[k][0], m, s) for s in args.seeds] for m in ["A", "dec"]} for k in PREP}
    names = {k: v[1] for k, v in PREP.items()}
    arch_ok = []
    for k, (prefix, name) in ARCH.items():
        if all((ROOT / "outputs" / prefix / f"A_s{s}" / "test_predictions.csv").exists() for s in args.seeds):
            preds[k] = {m: [load_preds(prefix, m, s) for s in args.seeds] for m in ["A", "dec"]}
            names[k] = name
            arch_ok.append(k)
    if arch_ok:
        names["cc"] = "MobileNetV2"
    ids0, y, eld = preds["none"]["A"][0][0], preds["none"]["A"][0][1], preds["none"]["A"][0][2] == 1
    for k in preds:
        for m in ["A", "dec"]:
            for t in preds[k][m]:
                assert (t[0] == ids0).all(), f"{k} {m} 影像順序不一致"
    for rule, m in [("argmax", "A"), ("期望代價決策", "dec")]:
        for part, mask in [("整體", np.ones_like(eld)), ("65 歲以上", eld)]:
            pop = np.where(mask)[0]
            rng = np.random.default_rng(args.rng)
            idx = pop[rng.integers(0, len(pop), (args.B, len(pop)))]
            full = pop[None, :]
            pairs = [(a, b, "prep") for a, b in HAM_PAIRS] + [(a, b, "arch") for a, b in ARCH_PAIRS if a in arch_ok]
            for a, b, famname in pairs:
                res = compare(lambda p, ix: stats(y, p, ix), [t[3] for t in preds[a][m]],
                              [t[3] for t in preds[b][m]], idx, full, HAM_METRICS)
                if famname == "prep":
                    comp = f"{PREP[a][1]} − {PREP[b][1]}"
                else:
                    comp = f"{names[a]} − {names[b]}（皆色彩恆常化）"
                for key, name in HAM_METRICS:
                    rows.append(("HAM10000", rule, part, len(pop), comp, key, name, res[key], famname))

    # ---- PAD-UFES-20（argmax）----
    pad = pd.read_csv(ROOT / "outputs" / "pad_ufes" / "pad_predictions_argmax.csv")
    g = pad["group"].to_numpy(int)
    peld = pad["elderly"].to_numpy() == 1

    def pad_pred(prefix, s):
        col = f"{prefix}|Baseline A|s{s}|argmax"
        return G7[pad[col].map(DX_ORDER.index).to_numpy()]
    pa = [pad_pred("v2_cc", s) for s in args.seeds]
    pb = [pad_pred("v2", s) for s in args.seeds]
    for part, mask in [("整體", np.ones_like(peld)), ("65 歲以上", peld)]:
        pop = np.where(mask)[0]
        rng = np.random.default_rng(args.rng)
        idx = pop[rng.integers(0, len(pop), (args.B, len(pop)))]
        full = pop[None, :]
        res = compare(lambda p, ix: pad_stats(g, p, ix), pa, pb, idx, full, PAD_METRICS)
        for key, name in PAD_METRICS:
            rows.append(("PAD-UFES-20", "argmax", part, len(pop), "色彩恆常化 − 無", key, name, res[key], "prep"))

    # ---- Holm 校正：主要結果（argmax），每個指標各自一個家族 ----
    fam = {}
    for i, r in enumerate(rows):
        if r[1] == "argmax":
            fam.setdefault((r[8], r[5] if r[5] != "bal3" else "bal_acc"), []).append(i)
    for key, ids in fam.items():
        adj = holm([rows[i][7]["p"] for i in ids])
        for i, a in zip(ids, adj):
            rows[i][7]["p_holm"] = a

    # ---- 輸出 ----
    md = ["# 影像前處理的配對 bootstrap 檢定\n",
          f"Baseline A（MobileNetV2），seeds {' '.join(map(str, args.seeds))} 平均，B = {args.B}；差異 = 前者 − 後者。"
          "漏判、良性判惡性越低越好（負的差異 = 改善）。",
          "* = 95% 信賴區間不含 0；Holm p = 主要結果（argmax）每個指標對所有比較 × 子集做 Holm 校正後的 p 值；"
          f"p 值解析度為 1/B（{1 / args.B:.4f}）。信賴區間只反映測試影像抽樣的不確定性，種子間的訓練變異已透過取平均納入點估計。\n"]
    js = []
    sections = [("HAM10000", "argmax", "prep"), ("PAD-UFES-20", "argmax", "prep"), ("HAM10000", "期望代價決策", "prep"),
                ("HAM10000", "argmax", "arch"), ("HAM10000", "期望代價決策", "arch")]
    for ds, rule, famname in sections:
        sub = [r for r in rows if r[0] == ds and r[1] == rule and r[8] == famname]
        if not sub:
            continue
        metrics = PAD_METRICS if ds == "PAD-UFES-20" else HAM_METRICS
        title = "前處理" if famname == "prep" else "架構比較（§17.3；獨立的 Holm 家族）"
        md += [f"## {title}｜{ds}｜{rule}{'（主要結果）' if rule == 'argmax' else '（補充）'}\n"]
        for part in ["整體", "65 歲以上"]:
            ps = [r for r in sub if r[2] == part]
            md += [f"### {part}（n = {ps[0][3]}）\n",
                   "| 比較 | " + " | ".join(n for _, n in metrics) + " |", "|---" * (len(metrics) + 1) + "|"]
            for comp in dict.fromkeys(r[4] for r in ps):
                cells = []
                for key, _ in metrics:
                    x = next(r[7] for r in ps if r[4] == comp and r[5] == key)
                    sig = " *" if (x["ci95"][0] > 0 or x["ci95"][1] < 0) else ""
                    hp = f"；Holm p {fmt_p(x['p_holm'], args.B)}" if "p_holm" in x else ""
                    cells.append(f"{x['diff']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]{sig}<br>p {fmt_p(x['p'], args.B)}{hp}")
                md.append(f"| {comp} | " + " | ".join(cells) + " |")
            md.append("")
    for r in rows:
        js.append({"family": r[8], "dataset": r[0], "rule": r[1], "subset": r[2], "n": r[3], "comparison": r[4],
                   "metric": r[5], **r[7]})
    text = "\n".join(md)
    (out_dir / "prep_bootstrap.md").write_text(text, encoding="utf-8")
    (out_dir / "prep_bootstrap.json").write_text(json.dumps(js, indent=2, ensure_ascii=False), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
