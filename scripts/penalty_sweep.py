"""
漏判懲罰敏感度分析（不重新訓練）

只改臨床獎勵矩陣中「真實惡性 → 預測良性」一格的懲罰（目前 −2），其餘不變，
依序設為 PENALTIES，重新套用期望代價決策 argmax(p @ R)，觀察漏判與過度轉診的取捨。
機率比較 raw／T／BCTS（同 calibrate.py：只在 HAM10000 驗證集擬合）。
平均臨床獎勵一律以「原始矩陣」計算，讓不同懲罰設定可以公平比較。

模型：Baseline A（無前處理、色彩恆常化），5 seeds。
輸出：outputs/penalty_sweep/summary.md、summary.json、per_seed.csv
用法：python scripts/penalty_sweep.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import G7, apply, fit, logits_of  # noqa: E402
from eval_pad import group_metrics, load_meta  # noqa: E402
from eval_pad import load_cache as load_pad_cache  # noqa: E402
from train_cnn import CLINICAL_REWARD, DX_ORDER, SPLIT_DIR, HamDataset, eval_tf, load_cache  # noqa: E402
from train_cnn_grpo import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PENALTIES = [-1, -2, -3, -5, -8, -12]
MODELS = [("none", "Baseline A", "checkpoints/v2_A_s{s}.pt"), ("cc", "Baseline A", "checkpoints/v2_cc_A_s{s}.pt")]


def matrix(pen):
    """7x7 決策矩陣：單位矩陣 ＋ 依組別展開的臨床矩陣，其中 [惡性, 良性] 改為 pen"""
    C = CLINICAL_REWARD.copy()
    C[0, 2] = pen
    return np.eye(len(DX_ORDER)) + C[np.ix_(G7, G7)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1 2 3 4 5")
    ap.add_argument("--pad_dir", default="data/pad_ufes")
    ap.add_argument("--out", default="outputs/penalty_sweep")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    dfs = {s: pd.read_csv(SPLIT_DIR / f"{s}.csv") for s in ["val", "test"]}
    y_val, y_test = dfs["val"]["label"].to_numpy(), dfs["test"]["label"].to_numpy()
    eld_test = dfs["test"]["elderly"].to_numpy() == 1
    meta = load_meta(ROOT / args.pad_dir)
    pad_g, pad_eld = meta["group"].to_numpy(), meta["elderly"].to_numpy() == 1

    rows = []
    for prep, name, ckpt_t in MODELS:
        tag = "" if prep == "none" else "cc"
        arr, index = load_cache(pd.concat(dfs.values(), ignore_index=True), tag)
        loaders = {s: DataLoader(HamDataset(dfs[s], arr, index, eval_tf), batch_size=128, num_workers=4)
                   for s in ["val", "test"]}
        pad_loader = DataLoader(TensorDataset(torch.from_numpy(load_pad_cache(meta, tag))), batch_size=128)
        for s in seeds:
            model = build_model()
            model.load_state_dict(torch.load(ROOT / ckpt_t.format(s=s), map_location=device))
            model.to(device).eval()
            lv, lt, lp = (logits_of(model, ld, device) for ld in [loaders["val"], loaders["test"], pad_loader])
            T1, _ = fit(lv, y_val, bias=False)
            T2, b2 = fit(lv, y_val, bias=True)
            for calib, (T, b) in {"raw": (1.0, np.zeros(7)), "T": (T1, np.zeros(7)), "BCTS": (T2, b2)}.items():
                pt, pp = apply(lt, T, b), apply(lp, T, b)
                for pen in PENALTIES:
                    R = matrix(pen)
                    pred_t, pred_p = (pt @ R).argmax(1), (pp @ R).argmax(1)
                    base = {"prep": prep, "model": name, "seed": s, "calib": calib, "penalty": pen}
                    for subset, m in [("all", np.ones_like(eld_test)), ("elderly", eld_test)]:
                        rows.append({**base, "dataset": "HAM10000", "subset": subset,
                                     **group_metrics(G7[y_test[m]], pred_t[m]),
                                     "bal7": float(balanced_accuracy_score(y_test[m], pred_t[m]))})
                    for subset, m in [("all", np.ones_like(pad_eld)), ("elderly", pad_eld)]:
                        rows.append({**base, "dataset": "PAD-UFES-20", "subset": subset,
                                     **group_metrics(pad_g[m], pred_p[m])})
            print(f"完成 {prep} {name} seed {s}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_seed.csv", index=False)
    cols = ["miss", "over", "bal7", "bal3", "reward"]
    keys = ["dataset", "subset", "prep", "calib", "penalty"]
    agg = df.groupby(keys, sort=False)[cols].agg(["mean", "std"])
    (out / "summary.json").write_text(json.dumps(
        {"|".join(map(str, k)): {c: [float(agg.loc[k, (c, "mean")]), float(agg.loc[k, (c, "std")])] for c in cols}
         for k in agg.index}, indent=2, ensure_ascii=False), encoding="utf-8")

    def cell(k, c):
        mu, sd = agg.loc[k, (c, "mean")], agg.loc[k, (c, "std")]
        return "—" if pd.isna(mu) else (f"{mu:.3f} ± {sd:.3f}" if c == "miss" else f"{mu:.3f}")

    lines = ["# 漏判懲罰敏感度分析（Baseline A，期望代價決策）", "",
             f"只改「真實惡性 → 預測良性」的懲罰（原設定 −2）；{len(seeds)} seeds 平均。"
             "平均臨床獎勵以原始矩陣計算。", ""]
    for ds in ["HAM10000", "PAD-UFES-20"]:
        show = ["miss", "over", "bal7" if ds == "HAM10000" else "bal3", "reward"]
        for subset, zh in [("all", "整體"), ("elderly", "65 歲以上")]:
            lines += [f"## {ds}｜{zh}", "", "| 前處理 | 校正 | 漏判懲罰 | " + " | ".join(show) + " |",
                      "|" + "---|" * (3 + len(show))]
            for prep, _, _ in MODELS:
                for calib in ["raw", "T", "BCTS"]:
                    for pen in PENALTIES:
                        k = (ds, subset, prep, calib, pen)
                        lines.append(f"| {'無' if prep == 'none' else '色彩恆常化'} | {calib} | {pen}"
                                     f"{'（原設定）' if pen == -2 else ''} | " + " | ".join(cell(k, c) for c in show) + " |")
            lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
