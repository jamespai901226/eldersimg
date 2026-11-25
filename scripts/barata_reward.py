"""
補做期中提案的兩項：(1) 高齡常見病變（BCC、AKIEC）提高權重；(2) 參考 Barata 2023 專家獎勵表

比較三種決策矩陣（見 barata_table.py）用於期望代價決策 argmax(p @ R)：ours、ours_eld、barata；
機率：raw、T（溫度只在 HAM10000 驗證集擬合）。不重新訓練，只讀權重。
模型：Baseline A（無前處理、色彩恆常化）、GRPO clinical（色彩恆常化）、GRPO barata（色彩恆常化，需先執行 run_barata_grpo.sh；找不到則略過）
資料：HAM10000 測試集（整體、65 歲以上）、PAD-UFES-20 全部影像（直接預測，跨域）
指標：漏判成良性、良性判惡性、balanced accuracy（HAM 7 類／PAD 三分類）、MEL／BCC／AKIEC 敏感度、
      平均臨床獎勵（本專題矩陣，三分類）、平均 Barata 獎勵（7 類專家表；PAD 的 SCC 依 Barata 併入 akiec）
輸出：outputs/barata/summary.md、summary.json、per_seed.csv
用法：python scripts/barata_reward.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from barata_table import G7, MATRICES, barata  # noqa: E402
from calibrate import apply, fit, logits_of  # noqa: E402
from eval_pad import load_meta  # noqa: E402
from eval_pad import load_cache as load_pad_cache  # noqa: E402
from train_cnn import CLINICAL_REWARD, DX_ORDER, SPLIT_DIR, HamDataset, eval_tf, load_cache  # noqa: E402
from train_cnn_grpo import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [1, 2, 3, 4, 5]
MODELS = [("none", "Baseline A", "checkpoints/v2_A_s{s}.pt"),
          ("cc", "Baseline A", "checkpoints/v2_cc_A_s{s}.pt"),
          ("cc", "GRPO clinical", "checkpoints/cnn_grpo_v2_cc_clinical_s{s}.pt"),
          ("cc", "GRPO barata", "checkpoints/cnn_grpo_v2_cc_barata_s{s}.pt")]
PAD2DX = {"MEL": "mel", "BCC": "bcc", "SCC": "akiec", "ACK": "akiec", "NEV": "nv", "SEK": "bkl"}
B = barata()


def evaluate(y7, g_true, pred):
    gp = G7[pred]
    mal, ben = g_true == 0, g_true == 2
    out = {"miss": float((gp[mal] == 2).mean()), "over": float((gp[ben] == 0).mean()),
           "bal3": float(np.mean([(gp[g_true == k] == k).mean() for k in range(3) if (g_true == k).any()])),
           "reward_ours": float(CLINICAL_REWARD[g_true, gp].mean()), "reward_barata": float(B[y7, pred].mean())}
    for dx in ["mel", "bcc", "akiec"]:
        k = DX_ORDER.index(dx)
        m = y7 == k
        out[f"sens_{dx}"] = float((pred[m] == k).mean()) if m.any() else float("nan")
    return out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "outputs" / "barata"
    out.mkdir(parents=True, exist_ok=True)
    dfs = {s: pd.read_csv(SPLIT_DIR / f"{s}.csv") for s in ["val", "test"]}
    y_val, y_test = dfs["val"]["label"].to_numpy(), dfs["test"]["label"].to_numpy()
    eld_test = dfs["test"]["elderly"].to_numpy() == 1
    meta = load_meta(ROOT / "data/pad_ufes")
    pad_y7 = meta["diagnostic"].map(lambda d: DX_ORDER.index(PAD2DX[d])).to_numpy()
    pad_g = meta["group"].to_numpy()
    pad_eld = meta["elderly"].to_numpy() == 1
    for k, f in MATRICES.items():
        print(k, "\n", np.round(f(), 2))

    caches, rows = {}, []
    for prep, name, ckpt_t in MODELS:
        tag = "" if prep == "none" else "cc"
        if tag not in caches:
            arr, index = load_cache(pd.concat(dfs.values(), ignore_index=True), tag)
            caches[tag] = ({s: DataLoader(HamDataset(dfs[s], arr, index, eval_tf), batch_size=128, num_workers=4)
                            for s in ["val", "test"]},
                           DataLoader(TensorDataset(torch.from_numpy(load_pad_cache(meta, tag))), batch_size=128))
        loaders, pad_loader = caches[tag]
        for s in SEEDS:
            ck = ROOT / ckpt_t.format(s=s)
            if not ck.exists():
                print(f"略過（找不到 {ck.name}）")
                continue
            model = build_model()
            model.load_state_dict(torch.load(ck, map_location=device))
            model.to(device).eval()
            lv, lt, lp = (logits_of(model, ld, device) for ld in [loaders["val"], loaders["test"], pad_loader])
            T, _ = fit(lv, y_val, bias=False)
            for calib, TT in [("raw", 1.0), ("T", T)]:
                pt, pp = apply(lt, TT, np.zeros(7)), apply(lp, TT, np.zeros(7))
                rules = {"argmax": None, **{f"decision_{k}": f() for k, f in MATRICES.items()}}
                for rule, R in rules.items():
                    if calib == "T" and rule == "argmax":
                        continue  # 溫度不改變 argmax
                    pr_t = pt.argmax(1) if R is None else (pt @ R).argmax(1)
                    pr_p = pp.argmax(1) if R is None else (pp @ R).argmax(1)
                    base = {"prep": prep, "model": name, "seed": s, "calib": calib, "rule": rule, "T": T}
                    for subset, m in [("all", np.ones_like(eld_test)), ("elderly", eld_test)]:
                        rows.append({**base, "dataset": "HAM10000", "subset": subset,
                                     **evaluate(y_test[m], G7[y_test[m]], pr_t[m]),
                                     "bal7": float(balanced_accuracy_score(y_test[m], pr_t[m]))})
                    for subset, m in [("all", np.ones_like(pad_eld)), ("elderly", pad_eld)]:
                        rows.append({**base, "dataset": "PAD-UFES-20", "subset": subset,
                                     **evaluate(pad_y7[m], pad_g[m], pr_p[m])})
            print(f"完成 {prep} {name} seed {s}（T = {T:.2f}）")

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_seed.csv", index=False)
    cols = ["miss", "over", "bal7", "bal3", "sens_mel", "sens_bcc", "sens_akiec", "reward_ours", "reward_barata"]
    keys = ["dataset", "subset", "prep", "model", "calib", "rule"]
    agg = df.groupby(keys, sort=False)[cols].agg(["mean", "std"])
    (out / "summary.json").write_text(json.dumps(
        {"|".join(map(str, k)): {c: [float(agg.loc[k, (c, "mean")]), float(agg.loc[k, (c, "std")])] for c in cols}
         for k in agg.index}, indent=2, ensure_ascii=False), encoding="utf-8")

    rz = {"argmax": "argmax", "decision_ours": "決策：本專題矩陣", "decision_ours_eld": "決策：高齡病變加權",
          "decision_barata": "決策：Barata 專家表"}
    lines = ["# 補做：高齡常見病變加權、Barata 2023 專家獎勵表", "",
             "5 seeds 平均（漏判附標準差）。T＝溫度校正（HAM10000 驗證集擬合）。PAD 為直接預測（跨域）。", ""]
    for ds in ["HAM10000", "PAD-UFES-20"]:
        bal = "bal7" if ds == "HAM10000" else "bal3"
        show = ["miss", "over", bal, "sens_mel", "sens_bcc", "sens_akiec", "reward_ours", "reward_barata"]
        for subset, zh in [("all", "整體"), ("elderly", "65 歲以上")]:
            lines += [f"## {ds}｜{zh}", "", "| 前處理 | 模型 | 校正 | 規則 | " + " | ".join(show) + " |",
                      "|" + "---|" * (4 + len(show))]
            for prep, name, _ in MODELS:
                for calib in ["raw", "T"]:
                    for rule in rz:
                        k = (ds, subset, prep, name, calib, rule)
                        if k not in agg.index:
                            continue
                        cells = []
                        for c in show:
                            mu, sd = agg.loc[k, (c, "mean")], agg.loc[k, (c, "std")]
                            cells.append("—" if pd.isna(mu) else (f"{mu:.3f} ± {sd:.3f}" if c == "miss" else f"{mu:.3f}"))
                        lines.append(f"| {'無' if prep == 'none' else '色彩恆常化'} | {name} | {calib} | {rz[rule]} | "
                                     + " | ".join(cells) + " |")
            lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
