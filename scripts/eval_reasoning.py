"""
B ③：VLM 推理理由的「忠實度」評估（§10.17）

問題：模型 <think> 裡描述的 ABCD 特徵，和該影像實際算出的特徵一致嗎？還是只是依「預測類別」套句型？

輸入
  outputs/vlm_eval/<name>/predictions.csv   eval_vlm.py 的輸出（含完整回應）
  data/reason/reason_levels_eval.csv        測試集每張影像實際的 5 項特徵等級（make_reason_data.py）
  data/reason/reason_targets.csv            訓練集特徵等級（用來建立「類別先驗」對照基準）

指標（每項特徵與 5 項平均）
  提及率        <think> 中有用固定片語描述該項的比例
  相符率        描述等級 = 實際等級的比例（沒提到算錯）
  Cohen's kappa 只在有提到的影像上計算，扣除碰巧一致
  類內 kappa    在「同一個預測類別」內計算 kappa 再依人數加權平均：排除「依類別套特徵」的效果，
                > 0 才代表模型真的依影像在描述
對照基準
  類別先驗（預測類別）：只看模型預測的類別，套訓練集中該類別最常見的等級（模型若只會背規律，就會等於它）
  類別先驗（真實類別）：同上但用真實診斷（知道答案時，背規律最多能做到多好）
  多數等級：全部回答訓練集最常見的等級（通常是「一般」）
  另以 paired bootstrap（B = 2000）估計「模型相符率 − 類別先驗（預測類別）相符率」的 95% 信賴區間
多樣性：不同的 <think> 文字數、不同的 5 項等級組合數

輸出 outputs/reason/faithfulness.md、faithfulness.json、per_image_<name>.csv

用法：
    python scripts/eval_reasoning.py                       # 自動評估所有已存在的模型
    python scripts/eval_reasoning.py --names sft_reason r2_reason
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abcd_text as T  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "reason"
DX_ORDER = ["mel", "bcc", "akiec", "nv", "bkl", "df", "vasc"]
DEFAULT_NAMES = [("sft_cc", "SFT（固定模板）"), ("r2_binary", "SFT＋GRPO binary"),
                 ("r2_clinical", "SFT＋GRPO clinical"), ("sft_reason", "SFT 推理文字（B）"),
                 ("r2_reason", "SFT 推理＋GRPO barata_reason（B）")]
KEYS = T.REASON_KEYS


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) == 0:
        return None
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe >= 1 - 1e-12 else (po - pe) / (1 - pe)


def within_class_kappa(said, true, cls):
    num, den = 0.0, 0
    for c in np.unique(cls):
        m = cls == c
        k = kappa(said[m], true[m])
        if k is not None and m.sum() >= 10:
            num += k * m.sum()
            den += m.sum()
    return None if den == 0 else num / den


def think_of(t):
    m = re.search(r"<think>(.*?)</think>", str(t), re.S)
    return (m.group(1) if m else str(t)).strip()


def evaluate(name, lv_test, prior, majority, B, rng):
    f = ROOT / "outputs" / "vlm_eval" / name / "predictions.csv"
    if not f.exists():
        return None
    p = pd.read_csv(f).merge(lv_test, on="image_id", how="inner", suffixes=("", "_t"))
    p["pred_f"] = p["pred"].fillna("nv")
    said = pd.DataFrame([T.parse_levels(str(t)) for t in p["response"]])
    res = {"n": len(p), "features": {}}
    agree_m, agree_pp = [], []
    for k in KEYS:
        tru = p[f"lv_{k}"].to_numpy(int)
        s = said[k]
        ment = s.notna().to_numpy()
        s_f = s.astype(float).fillna(-1).to_numpy(int)
        hit = (s_f == tru)
        pp = p["pred_f"].map(lambda d: prior[d][k]).to_numpy(int)
        pt = p["dx"].map(lambda d: prior[d][k]).to_numpy(int)
        cls = p["pred_f"].to_numpy()
        res["features"][k] = {
            "true_high_rate": float(tru.mean()),
            "mention_rate": float(ment.mean()),
            "said_high_rate": float((s_f == 1)[ment].mean()) if ment.any() else None,
            "agreement": float(hit.mean()),
            "kappa": kappa(s_f[ment], tru[ment]) if ment.sum() >= 10 else None,
            "within_class_kappa": within_class_kappa(s_f[ment], tru[ment], cls[ment]) if ment.sum() >= 10 else None,
            "prior_pred_agreement": float((pp == tru).mean()),
            "prior_pred_kappa": kappa(pp, tru),
            "prior_true_agreement": float((pt == tru).mean()),
            "majority_agreement": float((majority[k] == tru).mean()),
        }
        agree_m.append(hit)
        agree_pp.append(pp == tru)
    am = np.mean(agree_m, 0)  # 每張影像 5 項的平均相符率
    ap_ = np.mean(agree_pp, 0)
    diff = am - ap_
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(B)]
    feats = res["features"].values()

    def avg(key):
        v = [x[key] for x in feats if x[key] is not None]
        return float(np.mean(v)) if v else None
    res["mean"] = {key: avg(key) for key in ["mention_rate", "agreement", "kappa", "within_class_kappa",
                                              "prior_pred_agreement", "prior_pred_kappa",
                                              "prior_true_agreement", "majority_agreement"]}
    res["diff_vs_prior_pred"] = {"mean": float(diff.mean()), "ci95": [float(np.percentile(boot, 2.5)),
                                                                       float(np.percentile(boot, 97.5))]}
    th = p["response"].map(think_of)
    res["unique_think"] = int(th.nunique())
    combos = said[KEYS].dropna()
    res["unique_level_combos"] = int(combos.drop_duplicates().shape[0])
    res["fully_described_rate"] = float(said[KEYS].notna().all(1).mean())
    out = pd.concat([p[["image_id", "dx", "pred", "elderly"]], p[[f"lv_{k}" for k in KEYS]],
                     said.add_prefix("said_"), th.rename("think")], axis=1)
    out.to_csv(OUT / f"per_image_{name}.csv", index=False)
    return res


def fmt(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    lv_all = pd.read_csv(ROOT / "data" / "reason" / "reason_levels_eval.csv")
    lv_test = lv_all[lv_all["split"] == args.split][["image_id"] + [f"lv_{k}" for k in KEYS]]
    tr = pd.read_csv(ROOT / "data" / "reason" / "reason_targets.csv")
    prior = {dx: {k: int(tr.loc[tr["dx"] == dx, f"lv_{k}"].mean() >= 0.5) for k in KEYS} for dx in DX_ORDER}
    majority = {k: int(tr[f"lv_{k}"].mean() >= 0.5) for k in KEYS}

    names = [(n, dict(DEFAULT_NAMES).get(n, n)) for n in args.names] if args.names else DEFAULT_NAMES
    allres = {}
    for n, label in names:
        r = evaluate(n, lv_test, prior, majority, args.B, rng)
        if r is None:
            print(f"略過 {n}（找不到 outputs/vlm_eval/{n}/predictions.csv）")
            continue
        r["label"] = label
        allres[n] = r
        print(f"{label}: 提及率 {fmt(r['mean']['mention_rate'])} 相符率 {fmt(r['mean']['agreement'])} "
              f"kappa {fmt(r['mean']['kappa'])} 類內 kappa {fmt(r['mean']['within_class_kappa'])} | "
              f"類別先驗 {fmt(r['mean']['prior_pred_agreement'])} | 差 {r['diff_vs_prior_pred']['mean']:+.3f} "
              f"[{r['diff_vs_prior_pred']['ci95'][0]:+.3f}, {r['diff_vs_prior_pred']['ci95'][1]:+.3f}] | "
              f"不同理由 {r['unique_think']} 種")

    md = ["# B：VLM 推理理由忠實度（測試集）\n",
          "相符率：描述等級與實際 ABCD 等級一致（沒提到算錯）；kappa 只在有提到的影像上算；"
          "類內 kappa：同一預測類別內的 kappa（排除依類別套句型）。\n",
          "類別先驗對照各類別最常見等級（訓練集）："
          + "；".join(f"{dx} " + "".join(str(prior[dx][k]) for k in KEYS) for dx in DX_ORDER)
          + f"（順序 {', '.join(KEYS)}；1 = 偏高）\n",
          "## 5 項平均\n",
          "| 模型 | 提及率 | 相符率 | kappa | 類內 kappa | 類別先驗（預測）相符率 | 相符率差（95% CI） | 類別先驗（真實） | 多數等級 | 不同理由數 | 等級組合數 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in allres.items():
        m, d = r["mean"], r["diff_vs_prior_pred"]
        md.append(f"| {r['label']} | {fmt(m['mention_rate'])} | {fmt(m['agreement'])} | {fmt(m['kappa'])} | "
                  f"{fmt(m['within_class_kappa'])} | {fmt(m['prior_pred_agreement'])} | "
                  f"{d['mean']:+.3f}（{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}） | {fmt(m['prior_true_agreement'])} | "
                  f"{fmt(m['majority_agreement'])} | {r['unique_think']} | {r['unique_level_combos']} |")
    for n, r in allres.items():
        if r["mean"]["mention_rate"] is None or r["mean"]["mention_rate"] < 0.5:
            continue
        md += [f"\n## {r['label']}：各項特徵\n",
               "| 特徵 | 實際偏高比例 | 模型說偏高比例 | 提及率 | 相符率 | kappa | 類內 kappa | 類別先驗相符率 |",
               "|---|---|---|---|---|---|---|---|"]
        for k, x in r["features"].items():
            md.append(f"| {k} | {fmt(x['true_high_rate'])} | {fmt(x['said_high_rate'])} | {fmt(x['mention_rate'])} | "
                      f"{fmt(x['agreement'])} | {fmt(x['kappa'])} | {fmt(x['within_class_kappa'])} | "
                      f"{fmt(x['prior_pred_agreement'])} |")
    text = "\n".join(md) + "\n"
    (OUT / "faithfulness.md").write_text(text, encoding="utf-8")
    (OUT / "faithfulness.json").write_text(json.dumps({"prior": prior, "majority": majority, "results": allres},
                                                      indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
