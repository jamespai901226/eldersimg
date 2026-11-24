"""
機率校正 ＋ 期望代價決策（不重新訓練，只讀已存的權重）

模型以加權 CE 訓練，輸出機率未經校正；期望代價決策 argmax(p @ R) 依賴機率的數值，
因此比較三種機率：
  raw   ：未校正
  T     ：temperature scaling（Guo et al., ICML 2017），logits / T
  BCTS  ：bias-corrected temperature scaling（Alexandari et al., ICML 2020），logits / T + b（每類一個偏移）
校正參數只在 HAM10000 驗證集上以 NLL 擬合，再套到 HAM10000 測試集與 PAD-UFES-20（跨域，不重新擬合）。

指標：
  HAM10000：ECE（top-label，15 bins）、NLL、漏判成良性、良性判惡性、7 類 balanced acc、三分類 balanced acc、平均臨床獎勵
  PAD-UFES-20：三分類指標（定義同 eval_pad.py；SCC 只算惡性，故不計 7 類 ECE／NLL）
輸出：outputs/calibration/summary.md、summary.json、per_seed.csv
用法：python scripts/calibrate.py   （需先執行過 eval_pad.py 以建立 PAD 快取；找不到 PAD 資料時只做 HAM10000）
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_decision import clinical_matrix  # noqa: E402
from eval_pad import MODELS, group_metrics, load_meta  # noqa: E402
from eval_pad import load_cache as load_pad_cache  # noqa: E402
from train_cnn import DX_ORDER, GROUP_OF, GROUPS, SPLIT_DIR, HamDataset, eval_tf, load_cache  # noqa: E402
from train_cnn_grpo import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CALIBS = ["raw", "T", "BCTS"]


@torch.no_grad()
def logits_of(model, loader, device):
    out = []
    for batch in loader:
        x = batch[0]
        if x.dtype == torch.uint8:  # PAD：uint8 NHWC
            x = eval_tf(x.permute(0, 3, 1, 2))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            out.append(model(x.to(device)).float().cpu())
    return torch.cat(out).double()


def fit(logits, y, bias):
    """以 NLL 擬合 log T（與 bias）；LBFGS，全批次"""
    logT = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(logits.shape[1], dtype=torch.float64, requires_grad=bias)
    params = [logT, b] if bias else [logT]
    opt = torch.optim.LBFGS(params, lr=0.1, max_iter=500, line_search_fn="strong_wolfe")
    y = torch.as_tensor(y)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / logT.exp() + b, y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(logT.exp()), b.detach().numpy()


def apply(logits, T, b):
    return torch.softmax(logits / T + torch.as_tensor(b), 1).numpy()


def ece(probs, y, n_bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    acc = pred == y
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


G7 = np.array([GROUPS.index(GROUP_OF[d]) for d in DX_ORDER])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1 2 3 4 5")
    ap.add_argument("--pad_dir", default="data/pad_ufes")
    ap.add_argument("--out", default="outputs/calibration")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    R = clinical_matrix()

    dfs = {s: pd.read_csv(SPLIT_DIR / f"{s}.csv") for s in ["val", "test"]}
    y_val, y_test = dfs["val"]["label"].to_numpy(), dfs["test"]["label"].to_numpy()
    g_test = G7[y_test]
    eld_test = dfs["test"]["elderly"].to_numpy() == 1
    ham = {}
    for tag in ["", "cc"]:
        arr, index = load_cache(pd.concat(dfs.values(), ignore_index=True), tag)
        ham[tag] = {s: DataLoader(HamDataset(dfs[s], arr, index, eval_tf), batch_size=128, num_workers=4)
                    for s in ["val", "test"]}

    pad = None
    if (ROOT / args.pad_dir / "metadata.csv").exists():
        meta = load_meta(ROOT / args.pad_dir)
        pad = {"g": meta["group"].to_numpy(), "eld": meta["elderly"].to_numpy() == 1,
               "none": torch.from_numpy(load_pad_cache(meta, "")), "cc": torch.from_numpy(load_pad_cache(meta, "cc"))}
    else:
        print("找不到 PAD-UFES-20，只評估 HAM10000")

    rows = []
    for prep, pfx, name, ckpt_t, _ in MODELS:
        tag = "" if prep == "none" else "cc"
        for s in seeds:
            ckpt = ROOT / ckpt_t.format(s=s)
            if not ckpt.exists():
                print(f"略過（找不到 {ckpt}）")
                continue
            model = build_model()
            model.load_state_dict(torch.load(ckpt, map_location=device))
            model.to(device).eval()
            lv = logits_of(model, ham[tag]["val"], device)
            lt = logits_of(model, ham[tag]["test"], device)
            lp = logits_of(model, DataLoader(TensorDataset(pad[prep]), batch_size=128), device) if pad else None

            T1, _ = fit(lv, y_val, bias=False)
            T2, b2 = fit(lv, y_val, bias=True)
            params = {"raw": (1.0, np.zeros(7)), "T": (T1, np.zeros(7)), "BCTS": (T2, b2)}
            for calib, (T, b) in params.items():
                pv, pt = apply(lv, T, b), apply(lt, T, b)
                base = {"prep": prep, "model": name, "seed": s, "calib": calib, "T": T,
                        "bias": json.dumps([round(float(v), 4) for v in b])}
                cal = {"ece_val": ece(pv, y_val), "ece": ece(pt, y_test),
                       "nll": float(-np.log(np.clip(pt[np.arange(len(y_test)), y_test], 1e-12, None)).mean())}
                for rule, pred in [("argmax", pt.argmax(1)), ("decision", (pt @ R).argmax(1))]:
                    for subset, m in [("all", np.ones_like(eld_test)), ("elderly", eld_test)]:
                        gm = group_metrics(g_test[m], pred[m])
                        rows.append({**base, "dataset": "HAM10000", "rule": rule, "subset": subset, **gm,
                                     "bal7": float(balanced_accuracy_score(y_test[m], pred[m])),
                                     **(cal if subset == "all" else {})})
                if pad:
                    pp = apply(lp, T, b)
                    for rule, pred in [("argmax", pp.argmax(1)), ("decision", (pp @ R).argmax(1))]:
                        for subset, m in [("all", np.ones_like(pad["eld"])), ("elderly", pad["eld"])]:
                            rows.append({**base, "dataset": "PAD-UFES-20", "rule": rule, "subset": subset,
                                         **group_metrics(pad["g"][m], pred[m])})
            print(f"完成 {pfx} {name} seed {s}：T = {T1:.3f}；BCTS T = {T2:.3f}，bias = {np.round(b2, 2).tolist()}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_seed.csv", index=False)
    cols = ["T", "ece", "nll", "miss", "over", "bal7", "bal3", "reward"]
    keys = ["dataset", "subset", "prep", "model", "calib", "rule"]
    agg = df.groupby(keys, sort=False)[cols].agg(["mean", "std"])
    (out / "summary.json").write_text(json.dumps(
        {"|".join(map(str, k)): {c: [float(agg.loc[k, (c, "mean")]), float(agg.loc[k, (c, "std")])] for c in cols}
         for k in agg.index}, indent=2, ensure_ascii=False), encoding="utf-8")

    def cell(k, c):
        mu, sd = agg.loc[k, (c, "mean")], agg.loc[k, (c, "std")]
        return "—" if pd.isna(mu) else f"{mu:.3f} ± {sd:.3f}"

    lines = ["# 機率校正 ＋ 期望代價決策", "",
             f"校正參數只在 HAM10000 驗證集擬合；{len(seeds)} seeds 平均 ± 標準差。"
             "argmax 在 raw 與 T 下相同（溫度不改變排序）。ECE／NLL 為 HAM10000 測試集 7 類。", ""]
    for ds in df["dataset"].unique():
        for subset, zh in [("all", "整體"), ("elderly", "65 歲以上")]:
            show = ["T", "ece", "nll"] if (ds == "HAM10000" and subset == "all") else []
            show += ["miss", "over"] + (["bal7"] if ds == "HAM10000" else []) + ["bal3", "reward"]
            lines += [f"## {ds}｜{zh}", "", "| 前處理 | 模型 | 校正 | 規則 | " + " | ".join(show) + " |",
                      "|" + "---|" * (4 + len(show))]
            for prep, _, name, _, _ in MODELS:
                for calib in CALIBS:
                    for rule in ["argmax", "decision"]:
                        k = (ds, subset, prep, name, calib, rule)
                        if k not in agg.index:
                            continue
                        lines.append(f"| {'無' if prep == 'none' else '色彩恆常化'} | {name} | {calib} | "
                                     f"{'argmax' if rule == 'argmax' else '期望代價決策'} | "
                                     + " | ".join(cell(k, c) for c in show) + " |")
            lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
