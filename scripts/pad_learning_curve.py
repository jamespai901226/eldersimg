"""
補做 B（§17.2）：手機照片（PAD-UFES-20）的學習曲線——要多少張手機照片才夠？

回應期中提問「少量訓練」，並部分回應「Meta-learning」（比較 HAM 皮膚鏡預訓練在少量資料時的遷移效果）。

設定
- 訓練張數 N：50、100、200、400、800、全部（1,378），從 pad_finetune.py 的 PAD 訓練集（依病人切分）抽樣；
  驗證集（460）與測試集（460）不變
- 抽樣：依診斷分層、每類至少 1 張；同一個種子下為巢狀子集（N 小的子集包含在 N 大的子集內）
- 起點：ham_ft（HAM10000 Baseline A 色彩恆常化權重，分類層 7 → 6 類）vs. imagenet；前處理：色彩恆常化
- 訓練：與 pad_finetune.py 相同（加權 CE、AdamW、cosine；ham_ft lr 1e-4、imagenet lr 3e-4），
  但各 N 的總步數約相同（≈ 全部資料 20 epochs 的步數），小資料的 epoch 數隨之增加；
  批次大小 = min(64, N)（pad_finetune 的 drop_last 在 N < 64 時會沒有任何批次）；
  依驗證集 6 類 balanced accuracy 選最佳權重（存在記憶體，不寫檔、不覆蓋展示介面用的權重）
- 評估：PAD 測試集整體／65 歲以上；argmax（未校正）與「溫度校正（T 在驗證集擬合）＋期望代價決策（−2、−5）」
- 參考線：HAM 模型直接預測（不調適，outputs/pad_finetune 的 zeroshot 結果）

輸出 outputs/pad_curve/per_run.csv、summary.md、summary.json；docs/figures/fig14_learning_curve.png
用法（在專案根目錄 eldersimg/ 執行）：
    python scripts/pad_learning_curve.py                 # 全部（GPU，約 20–40 分鐘）
    python scripts/pad_learning_curve.py --plot_only     # 只用 per_run.csv 重畫圖與彙整表
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "pad_curve"
FIG = ROOT / "docs" / "figures" / "fig14_learning_curve.png"
SIZES = [50, 100, 200, 400, 800, 0]  # 0 = 全部
INITS = ["ham_ft", "imagenet"]
INIT_ZH = {"ham_ft": "HAM 預訓練 → PAD 微調", "imagenet": "ImageNet → PAD 訓練"}
BASE_STEPS_EPOCHS = 20  # 全部資料時的 epoch 數（與 pad_finetune.py 相同）


def nested_subsets(y_train, sizes, seed):
    """依類別分層、每類至少 1 張、巢狀；回傳 {N: 訓練集內的位置索引}"""
    rng = np.random.default_rng(seed)
    n_all = len(y_train)
    classes = np.unique(y_train)
    order = {c: rng.permutation(np.where(y_train == c)[0]) for c in classes}
    frac = {c: len(order[c]) / n_all for c in classes}
    out, prev = {}, {c: 0 for c in classes}
    for N in sorted(s if s else n_all for s in sizes):
        if N >= n_all:
            out[N] = np.arange(n_all)
            continue
        cnt = {c: min(len(order[c]), max(1, prev[c], int(round(N * frac[c])))) for c in classes}
        # 調整到總數 ≈ N：多的從最大類扣、少的補到最大類（保持巢狀：不低於上一個 N 的數量）
        big = max(classes, key=lambda c: len(order[c]))
        cnt[big] = max(prev[big], min(len(order[big]), cnt[big] + N - sum(cnt.values())))
        out[N] = np.sort(np.concatenate([order[c][:cnt[c]] for c in classes]))
        prev = cnt
    return out


def schedule(n, n_full, bs_max=64):
    """回傳（批次大小、是否丟棄最後不滿的批次、epoch 數、每 epoch 步數）；各 N 的總步數約相同"""
    bs = min(bs_max, n)
    drop_last = n > bs  # 只有一批時不丟（避免 0 批）；多批時丟掉最後不滿的批次（避免 BatchNorm 遇到 1 張）
    spe = n // bs if drop_last else 1
    target = BASE_STEPS_EPOCHS * (n_full // bs_max)
    return bs, drop_last, max(BASE_STEPS_EPOCHS, math.ceil(target / spe)), spe


def train_subset(init, seed, data, sub_rows, sub_y, device):
    import torch
    import torch.nn as nn
    from sklearn.metrics import balanced_accuracy_score
    from torch.utils.data import DataLoader
    from calibrate import logits_of
    from pad_finetune import PadDataset, init_model
    from train_cnn import train_tf
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = init_model(init, "cc", seed, device)
    counts = np.bincount(sub_y, minlength=6)
    w = torch.tensor(counts.sum() / (6 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    w[torch.from_numpy(counts == 0).to(device)] = 0.0
    crit = nn.CrossEntropyLoss(weight=w)
    lr = 1e-4 if init == "ham_ft" else 3e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    bs, drop_last, epochs, spe = schedule(len(sub_rows), data["n_full"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr = DataLoader(PadDataset(data["arr"], sub_rows, sub_y, train_tf), batch_size=bs, shuffle=True,
                    num_workers=4, drop_last=drop_last, persistent_workers=True)
    every = max(1, epochs // 20)  # 約驗證 20 次
    best, best_ep, best_state, t0 = -1.0, 0, None, time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        if ep % every == 0 or ep == epochs:
            model.eval()
            pv = logits_of(model, data["loader"]["val"], device).argmax(1).numpy()
            ba = balanced_accuracy_score(data["y"]["val"], pv)
            if ba > best:
                best, best_ep, best_state = ba, ep, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    info = {"bs": bs, "epochs": epochs, "steps": epochs * spe, "best_epoch": best_ep, "val_bal6": float(best),
            "sec": round(time.time() - t0, 1)}
    return model, info


def run(args):
    import torch
    from torch.utils.data import DataLoader
    from calibrate import apply, fit, logits_of
    from eval_pad import load_cache, load_meta
    from pad_finetune import PAD6, PAD_DIAG, PadDataset, evaluate, make_split, matrix6
    from train_cnn import eval_tf
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    meta = load_meta(ROOT / "data" / "pad_ufes")
    meta["y6"] = meta["diagnostic"].map(lambda d: PAD6.index(PAD_DIAG[d]))
    split = make_split(meta)
    pos = {iid: i for i, iid in enumerate(meta["img_id"])}
    rows = {s: np.array([pos[i] for i in ids]) for s, ids in split.items()}
    arr = load_cache(meta, "cc")
    y = {s: meta.iloc[rows[s]]["y6"].to_numpy() for s in rows}
    data = {"arr": arr, "y": y, "n_full": len(rows["train"]),
            "loader": {s: DataLoader(PadDataset(arr, rows[s], y[s], eval_tf), batch_size=128, num_workers=4)
                       for s in ["val", "test"]}}
    te = meta.iloc[rows["test"]]
    g_te, y6_te, eld_te = te["group"].to_numpy(), te["y6"].to_numpy(), te["elderly"].to_numpy() == 1
    seeds = [int(s) for s in args.seeds.split()]
    OUT.mkdir(parents=True, exist_ok=True)
    recs = []
    for s in seeds:
        subs = nested_subsets(y["train"], SIZES, s)
        for N, idx in subs.items():
            sub_rows, sub_y = rows["train"][idx], y["train"][idx]
            for init in INITS:
                model, info = train_subset(init, s, data, sub_rows, sub_y, device)
                lv = logits_of(model, data["loader"]["val"], device)
                lt = logits_of(model, data["loader"]["test"], device)
                T, _ = fit(lv, y["val"], bias=False)
                for calib, TT in [("raw", 1.0), ("T", T)]:
                    res = evaluate(apply(lt, TT, np.zeros(6)), matrix6, g_te, y6_te, eld_te, 6)
                    for (rule, subset), m in res.items():
                        recs.append({"seed": s, "N": N, "n_actual": len(idx), "init": init, "calib": calib, "rule": rule,
                                     "subset": subset, "T": float(TT), **info, **m})
                print(f"seed {s} | N {len(idx):4d} | {init:8s} | bs {info['bs']:2d} epochs {info['epochs']:3d} "
                      f"steps {info['steps']} | val bal6 {info['val_bal6']:.3f} | {info['sec']:.0f}s", flush=True)
                del model
                torch.cuda.empty_cache()
        pd.DataFrame(recs).to_csv(OUT / "per_run.csv", index=False)  # 每個種子存一次，中斷時保留進度
    return pd.DataFrame(recs)


def zeroshot_ref():
    """HAM 模型直接預測 PAD 測試集（色彩恆常化、argmax）的平均，作為參考線"""
    f = ROOT / "outputs" / "pad_finetune" / "summary.json"
    if not f.exists():
        return {}
    d = json.loads(f.read_text(encoding="utf-8"))
    out = {}
    for subset in ["all", "elderly"]:
        k = f"{subset}|cc|zeroshot|raw|argmax"
        if k in d:
            out[subset] = {"bal3": d[k]["bal3"][0], "miss": d[k]["miss"][0]}
    return out


def summarize(df):
    cols = ["bal3", "bal6", "miss", "over"]
    picks = [("raw", "argmax", "未校正 argmax"), ("T", "decision-2", "溫度校正＋決策（−2）"),
             ("T", "decision-5", "溫度校正＋決策（−5）")]
    agg = df.groupby(["subset", "calib", "rule", "init", "N"])[cols + ["n_actual"]].agg(["mean", "std"])
    js = {"|".join(map(str, k)): {c: [float(agg.loc[k, (c, "mean")]), float(agg.loc[k, (c, "std")])]
                                  for c in cols + ["n_actual"]} for k in agg.index}
    (OUT / "summary.json").write_text(json.dumps(js, indent=2, ensure_ascii=False), encoding="utf-8")
    seeds = sorted(df["seed"].unique())
    ref = zeroshot_ref()
    md = ["# PAD-UFES-20 學習曲線（色彩恆常化；PAD 測試集 460 張）\n",
          f"種子 {', '.join(map(str, seeds))}，平均 ± 標準差。N = 訓練用的手機照片張數（依診斷分層、巢狀抽樣）。"
          "各 N 的總訓練步數約相同；以驗證集 6 類 balanced accuracy 選最佳權重。\n"]
    if ref:
        md.append("參考：HAM 模型直接預測（不調適，argmax）—— 整體 三分類 bal. acc "
                  f"{ref['all']['bal3']:.3f}、漏判 {ref['all']['miss']:.3f}\n")
    for subset, szh in [("all", "整體"), ("elderly", "65 歲以上")]:
        for calib, rule, rzh in picks:
            md += [f"## {szh}｜{rzh}\n", "| N | 起點 | 三分類 bal. acc | 6 類 bal. acc | 漏判成良性 | 良性判惡性 |",
                   "|---|---|---|---|---|---|"]
            for N in sorted(df["N"].unique()):
                for init in INITS:
                    k = (subset, calib, rule, init, N)
                    if k not in agg.index:
                        continue
                    cell = [f"{agg.loc[k, (c, 'mean')]:.3f} ± {agg.loc[k, (c, 'std')]:.3f}" for c in cols]
                    md.append(f"| {int(agg.loc[k, ('n_actual', 'mean')])} | {INIT_ZH[init]} | " + " | ".join(cell) + " |")
            md.append("")
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    return agg, ref


def plot(df, ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    color = {"ham_ft": "#A9531A", "imagenet": "#1F6F78"}
    marker = {"ham_ft": "o", "imagenet": "s"}
    panels = [("bal3", "raw", "argmax", "3-class balanced accuracy (argmax)", "bal3"),
              ("miss", "raw", "argmax", "Malignant missed as benign (argmax)", "miss"),
              ("miss", "T", "decision-2", "Missed as benign (calibrated + decision −2)", None)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150)
    for ax, (col, calib, rule, title, refkey) in zip(axes, panels):
        for init in INITS:
            d = df[(df.subset == "all") & (df.calib == calib) & (df.rule == rule) & (df.init == init)]
            g = d.groupby("n_actual")[col].agg(["mean", "std"]).reset_index().sort_values("n_actual")
            label = {"ham_ft": "HAM pretrained → PAD", "imagenet": "ImageNet → PAD"}[init]
            ax.plot(g["n_actual"], g["mean"], color=color[init], marker=marker[init], lw=2, ms=6, label=label)
            ax.fill_between(g["n_actual"], g["mean"] - g["std"], g["mean"] + g["std"], color=color[init], alpha=0.15, lw=0)
        if ref and refkey:
            ax.axhline(ref["all"][refkey], color="#4A5866", ls="--", lw=1.2, label="HAM model, no adaptation")
        ax.set_xscale("log")
        ax.set_xticks([50, 100, 200, 400, 800, 1378])
        ax.set_xticklabels(["50", "100", "200", "400", "800", "1378"])
        ax.set_xlabel("Phone photos used for training (N)")
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3, lw=0.6)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("PAD-UFES-20 learning curve (color constancy; test n = 460; mean ± std over seeds). "
                 "Higher accuracy / lower miss is better.", fontsize=11)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG)
    print("圖：", FIG)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1 2 3")
    ap.add_argument("--plot_only", action="store_true")
    args = ap.parse_args()
    df = pd.read_csv(OUT / "per_run.csv") if args.plot_only else run(args)
    agg, ref = summarize(df)
    plot(df, ref)
    print((OUT / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
