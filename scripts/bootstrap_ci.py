"""
配對 bootstrap 信賴區間：檢驗兩個方法之間的差異是否顯著

- 對測試集（或 65 歲以上子群）的影像重抽樣 B 次（有放回）
- 每次重抽樣，兩個方法使用「同一組影像」（配對），計算指標差異
- 多個 seed：每次重抽樣先算各 seed 的差異，再取平均 → 得到「seed 平均差異」的分布
- 報告：點估計（完整測試集上各 seed 差異的平均）、95% CI（2.5／97.5 百分位）、雙尾 p 值
- 指標：漏判成良性、良性判惡性、balanced accuracy（7 類 recall 平均）、平均臨床獎勵（三分類矩陣）

讀取各模型的 test_predictions.csv（含 7 類機率），不需重新推論。

用法（在專案根目錄 eldersimg/ 執行）：
    python scripts/bootstrap_ci.py
    python scripts/bootstrap_ci.py --prefixes v2 v2_cc --B 2000
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_decision import clinical_matrix  # noqa: E402
from train_cnn import CLINICAL_REWARD, DX_ORDER, GROUP_OF, GROUPS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
G = np.array([GROUPS.index(GROUP_OF[d]) for d in DX_ORDER])  # 類別 → 三分類（0 惡性、1 癌前、2 良性）
NAMES = {"A": "Baseline A", "dec": "A＋期望代價決策", "B": "GRPO binary", "D": "GRPO clinical",
         "Bs": "GRPO binary（穩定化）", "Ds": "GRPO clinical（穩定化）"}
SUFFIX = {"B": "binary", "D": "clinical", "Bs": "stab_binary", "Ds": "stab_clinical"}
PAIRS = [("dec", "A"), ("D", "A"), ("B", "A"), ("D", "B"), ("dec", "D"), ("Ds", "A")]
METRICS = [("miss", "漏判成良性"), ("over", "良性判惡性"), ("bal_acc", "Balanced acc"), ("reward", "臨床獎勵")]


def load_preds(prefix, method, s):
    if method in ("A", "dec"):
        f = ROOT / "outputs" / prefix / f"A_s{s}" / "test_predictions.csv"
    else:
        f = ROOT / "outputs" / "cnn_grpo" / f"{prefix}_{SUFFIX[method]}_s{s}" / "test_predictions.csv"
    df = pd.read_csv(f)
    probs = df[[f"prob_{d}" for d in DX_ORDER]].to_numpy()
    pred = (probs @ clinical_matrix()).argmax(1) if method == "dec" else probs.argmax(1)
    return df["image_id"].to_numpy(), df["label"].to_numpy(), df["elderly"].to_numpy(), pred


def stats(y, p, idx):
    """idx: (B, n) 重抽樣索引；回傳各指標 (B,) 陣列"""
    yy, pp = y[idx], p[idx]
    gy, gp = G[yy], G[pp]
    mal, ben = gy == 0, gy == 2
    out = {
        "miss": ((gp == 2) & mal).sum(1) / np.maximum(mal.sum(1), 1),
        "over": ((gp == 0) & ben).sum(1) / np.maximum(ben.sum(1), 1),
        "reward": CLINICAL_REWARD[gy, gp].mean(1),
    }
    rec = []
    for k in range(len(DX_ORDER)):
        mk = yy == k
        cnt = mk.sum(1)
        rec.append(np.where(cnt > 0, ((pp == k) & mk).sum(1) / np.maximum(cnt, 1), np.nan))
    out["bal_acc"] = np.nanmean(np.stack(rec, 1), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefixes", nargs="+", default=["v2", "v2_cc"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--rng", type=int, default=0)
    args = ap.parse_args()
    out_dir = ROOT / "outputs" / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_md, all_json = [], {}
    for prefix in args.prefixes:
        preds = {}
        for m in NAMES:
            try:
                preds[m] = {s: load_preds(prefix, m, s) for s in args.seeds}
            except FileNotFoundError:
                pass
        ids0 = preds["A"][args.seeds[0]][0]
        for m in preds:  # 確認所有模型的測試影像順序一致（配對）
            for s in args.seeds:
                assert (preds[m][s][0] == ids0).all(), f"{prefix} {m} s{s} 影像順序不一致"
        y = preds["A"][args.seeds[0]][1]
        eld = preds["A"][args.seeds[0]][2] == 1

        all_md.append(f"## {prefix}（seeds {' '.join(map(str, args.seeds))}，B = {args.B}，差異 = 前者 − 後者）\n")
        for part, mask in [("整體", np.ones_like(eld)), ("65 歲以上", eld)]:
            pop = np.where(mask)[0]
            rng = np.random.default_rng(args.rng)
            idx = pop[rng.integers(0, len(pop), (args.B, len(pop)))]
            full = pop[None, :]
            all_md += [f"### {part}（n = {len(pop)}）\n",
                       "| 比較 | " + " | ".join(f"{n}：差異 [95% CI] p" for _, n in METRICS) + " |",
                       "|---" * (len(METRICS) + 1) + "|"]
            for a, b in PAIRS:
                if a not in preds or b not in preds:
                    continue
                boot = {k: np.zeros(args.B) for k, _ in METRICS}
                point = {k: 0.0 for k, _ in METRICS}
                for s in args.seeds:
                    sa, sb = stats(y, preds[a][s][3], idx), stats(y, preds[b][s][3], idx)
                    fa, fb = stats(y, preds[a][s][3], full), stats(y, preds[b][s][3], full)
                    for k, _ in METRICS:
                        boot[k] += (sa[k] - sb[k]) / len(args.seeds)
                        point[k] += float(fa[k][0] - fb[k][0]) / len(args.seeds)
                cells, rec = [], {}
                for k, _ in METRICS:
                    lo, hi = np.percentile(boot[k], [2.5, 97.5])
                    pval = min(1.0, 2 * min((boot[k] <= 0).mean(), (boot[k] >= 0).mean()))
                    sig = " *" if (lo > 0 or hi < 0) else ""
                    cells.append(f"{point[k]:+.3f} [{lo:+.3f}, {hi:+.3f}] p={pval:.3f}{sig}")
                    rec[k] = {"diff": point[k], "ci95": [float(lo), float(hi)], "p": float(pval)}
                all_md.append(f"| {NAMES[a]} − {NAMES[b]} | " + " | ".join(cells) + " |")
                all_json.setdefault(prefix, {}).setdefault(part, {})[f"{a}-{b}"] = rec
            all_md.append("")
    text = ("# 配對 bootstrap 檢定\n\n* 表示 95% 信賴區間不含 0。注意：此信賴區間只反映「測試影像抽樣」的不確定性，"
            "seed 之間的訓練變異已透過取平均納入點估計，但未另外計入區間。\n\n" + "\n".join(all_md))
    (out_dir / "bootstrap.md").write_text(text, encoding="utf-8")
    (out_dir / "bootstrap.json").write_text(json.dumps(all_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
