"""
產生報告用圖表（只讀取 outputs/ 的結果，不修改任何資料）→ docs/figures/

  fig1_ablation.png           4 種前處理 × 4 種方法：漏判率、balanced accuracy（平均 ± 標準差）
  fig2_cc_elderly.png         色彩恆常化對 Baseline A 的影響：整體 vs. 65 歲以上
  fig3_tradeoff.png           漏判 vs. 過度轉診的取捨（色彩恆常化，5 seeds）
  fig4_seed_variance.png      各 seed 的漏判率（色彩恆常化），顯示變異
  fig5_confusion.png          三分類混淆矩陣（列正規化）：CNN 三種方法 ＋ VLM
  fig6_route2.png             路線 2（VLM）與路線 1（CNN）比較
  fig7_grpo_stability.png     CNN-GRPO 驗證集漏判率隨 epoch 變化：原設定 vs. 穩定化設定
  fig8_cross_domain.png       跨域測試：HAM10000 vs. PAD-UFES-20（色彩恆常化，5 seeds；讀 outputs/pad_ufes/per_seed.csv）
  fig9_penalty_sweep.png      漏判懲罰敏感度：漏判 vs. 過度轉診曲線（raw／T／BCTS；讀 outputs/penalty_sweep/per_seed.csv）

圖中文字使用英文，避免 WSL 缺少中文字型造成亂碼。
用法（在專案根目錄 eldersimg/ 執行）：
    python scripts/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# 類別色（固定順序，已用 dataviz 驗證器檢查 CVD 分離度）
C = {"A": "#2a78d6", "dec": "#eb6834", "B": "#1baf7a", "D": "#eda100", "Bs": "#e87ba4", "Ds": "#008300"}
LABEL = {"A": "Baseline A", "dec": "A + expected-cost decision", "B": "GRPO binary", "D": "GRPO clinical",
         "Bs": "GRPO binary (stable)", "Ds": "GRPO clinical (stable)"}
NEUTRAL, INK, MUTED = "#9aa0a6", "#1f2328", "#5b6168"
PREP = [("v2", "None"), ("v2_cc", "Color constancy"), ("v2_hair", "Hair removal"), ("v2_both", "Both")]

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "axes.edgecolor": "#c9ced4",
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e8eb",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
})


def jload(p):
    return json.load(open(p, encoding="utf-8"))


def metric(m, k):
    if k == "over_referral":
        c = m["confusion_3"][2]
        return c[0] / sum(c)
    return m[k]


def seeds_of(prefix):
    return sorted(int(p.name.split("_s")[-1]) for p in (OUT / prefix).glob("A_s*") if p.is_dir())


def load(prefix, method, s):
    if method == "A":
        return jload(OUT / prefix / f"A_s{s}" / "metrics.json")
    if method == "dec":
        return jload(OUT / prefix / f"A_s{s}" / "decision_metrics.json")["decision"]
    if method in ("B", "D"):
        return jload(OUT / "cnn_grpo" / f"{prefix}_{'binary' if method == 'B' else 'clinical'}_s{s}" / "metrics.json")
    r = "binary" if method == "Bs" else "clinical"
    return jload(OUT / "cnn_grpo" / f"{prefix}_stab_{r}_s{s}" / "metrics.json")


def collect(prefix, method, part, k, seeds=None):
    seeds = seeds or seeds_of(prefix)
    vals = []
    for s in seeds:
        try:
            vals.append(metric(load(prefix, method, s)[part], k))
        except FileNotFoundError:
            pass
    return np.array(vals)


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("已輸出", FIG / name)


def fig1():
    methods = ["A", "dec", "B", "D"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (k, title) in zip(axes, [("malignant_missed_as_benign", "Malignant missed as benign (lower is better)"),
                                     ("balanced_accuracy", "Balanced accuracy (higher is better)")]):
        x = np.arange(len(PREP))
        w = 0.19
        for i, m in enumerate(methods):
            mu, sd = [], []
            for p, _ in PREP:
                v = collect(p, m, "test", k)
                mu.append(v.mean())
                sd.append(v.std())
            ax.bar(x + (i - 1.5) * w, mu, w * 0.92, yerr=sd, color=C[m], label=LABEL[m],
                   error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 2})
        ax.set_xticks(x, [f"{n}\n(n={len(seeds_of(p))} seeds)" for p, n in PREP])
        ax.set_title(title, loc="left", color=INK)
        ax.set_ylim(0.15 if "missed" in k else 0.6, 0.40 if "missed" in k else 0.77)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.11), fontsize=9)
    fig.suptitle("Route 1 ablation: preprocessing x method (test set, n = 1,502; mean ± std over seeds)",
                 x=0.01, ha="left", color=INK)
    save(fig, "fig1_ablation.png")


def fig2():
    ks = [("balanced_accuracy", "Balanced accuracy"), ("malignant_missed_as_benign", "Missed malignant"),
          ("mean_clinical_reward", "Mean clinical reward")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (k, title) in zip(axes, ks):
        x = np.arange(2)
        for i, (p, n, col) in enumerate([("v2", "No preprocessing", NEUTRAL), ("v2_cc", "Color constancy", C["A"])]):
            mu = [collect(p, "A", part, k).mean() for part in ["test", "test_elderly_65plus"]]
            sd = [collect(p, "A", part, k).std() for part in ["test", "test_elderly_65plus"]]
            bars = ax.bar(x + (i - 0.5) * 0.36, mu, 0.33, yerr=sd, color=col, label=n,
                          error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 2})
            for b, v, e in zip(bars, mu, sd):
                ax.text(b.get_x() + b.get_width() / 2, v + e + 0.01, f"{v:.3f}", ha="center", fontsize=8, color=INK)
        ax.set_xticks(x, ["All (n=1,502)", "Age >= 65 (n=400)"])
        ax.set_title(title, loc="left", color=INK)
        ax.margins(y=0.12)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08), fontsize=9)
    fig.suptitle("Baseline A (MobileNetV2): effect of Shades-of-Gray color constancy (5 seeds, mean ± std)",
                 x=0.01, ha="left", color=INK)
    save(fig, "fig2_cc_elderly.png")


def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (part, title) in zip(axes, [("test", "All (n = 1,502)"), ("test_elderly_65plus", "Age >= 65 (n = 400)")]):
        for m in ["A", "dec", "B", "D"]:  # 穩定化設定見 fig4、fig7
            xs = collect("v2_cc", m, part, "over_referral")
            ys = collect("v2_cc", m, part, "malignant_missed_as_benign")
            if len(xs) == 0:
                continue
            ax.errorbar(xs.mean(), ys.mean(), xerr=xs.std(), yerr=ys.std(), fmt="o", ms=8, color=C[m],
                        mec="white", mew=1.5, ecolor=C[m], elinewidth=1, alpha=0.95, label=LABEL[m])
            ax.annotate(LABEL[m], (xs.mean(), ys.mean()), xytext=(6, 5), textcoords="offset points",
                        fontsize=8, color=INK)
        ax.set_xlabel("Benign referred as malignant (over-referral)")
        ax.set_ylabel("Malignant missed as benign")
        ax.set_title(title, loc="left", color=INK)
        ax.grid(True, axis="both")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07), fontsize=9)
    fig.suptitle("Trade-off between missed cancers and over-referral (color constancy, 5 seeds, mean ± std). "
                 "Lower-left is better.", x=0.01, ha="left", color=INK)
    save(fig, "fig3_tradeoff.png")


def fig4():
    methods = ["A", "dec", "B", "D", "Bs", "Ds"]
    fig, ax = plt.subplots(figsize=(10, 4))
    rng = np.random.default_rng(0)
    for i, m in enumerate(methods):
        v = collect("v2_cc", m, "test", "malignant_missed_as_benign")
        if len(v) == 0:
            continue
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=48, color=C[m], edgecolor="white", linewidth=1.2, zorder=3)
        ax.hlines(v.mean(), i - 0.25, i + 0.25, color=INK, linewidth=2, zorder=4)
        ax.text(i + 0.28, v.mean(), f"{v.mean():.3f}", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(methods)), [LABEL[m].replace(" + ", "\n+ ").replace(" (", "\n(") for m in methods])
    ax.set_ylabel("Malignant missed as benign")
    ax.set_title("Per-seed variation (color constancy, seeds 1-5; dots = seeds, bar = mean)", loc="left", color=INK)
    save(fig, "fig4_seed_variance.png")


def fig5():
    panels = [("CNN Baseline A", load("v2_cc", "A", 1)["test"]),
              ("CNN A + expected-cost decision", load("v2_cc", "dec", 1)["test"]),
              ("CNN GRPO clinical", load("v2_cc", "D", 1)["test"])]
    vp = OUT / "vlm_eval" / "r2_binary" / "metrics.json"
    if vp.exists():
        panels.append(("VLM SFT + GRPO binary", jload(vp)["test"]))
    names = ["Malignant", "Precancer", "Benign"]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.4))
    for ax, (title, m) in zip(axes, panels):
        cm = np.array(m["confusion_3"], dtype=float)
        nrm = cm / cm.sum(1, keepdims=True)
        ax.imshow(nrm, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{nrm[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=8,
                        color="white" if nrm[i, j] > 0.55 else INK)
        ax.set_xticks(range(3), names, fontsize=8)
        ax.set_yticks(range(3), names if ax is axes[0] else [], fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_title(title, fontsize=9.5, color=INK)
    axes[0].set_ylabel("True")
    fig.suptitle("3-group confusion matrices, test set (row-normalized; CNN: color constancy, seed 1)",
                 x=0.01, ha="left", color=INK)
    save(fig, "fig5_confusion.png")


def fig6():
    rows = [("CNN Baseline A", collect("v2_cc", "A", "test", "balanced_accuracy"),
             collect("v2_cc", "A", "test", "malignant_missed_as_benign"), C["A"]),
            ("CNN A + decision", collect("v2_cc", "dec", "test", "balanced_accuracy"),
             collect("v2_cc", "dec", "test", "malignant_missed_as_benign"), C["dec"])]
    for name, d, col in [("VLM SFT", "sft_cc", NEUTRAL), ("VLM SFT + GRPO binary", "r2_binary", C["B"]),
                         ("VLM SFT + GRPO clinical", "r2_clinical", C["D"])]:
        p = OUT / "vlm_eval" / d / "metrics.json"
        if p.exists():
            t = jload(p)["test"]
            rows.append((name, np.array([t["balanced_accuracy"]]), np.array([t["malignant_missed_as_benign"]]), col))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, idx, title in [(axes[0], 1, "Balanced accuracy"), (axes[1], 2, "Malignant missed as benign")]:
        x = np.arange(len(rows))
        mu = [r[idx].mean() for r in rows]
        sd = [r[idx].std() for r in rows]
        bars = ax.bar(x, mu, 0.6, yerr=sd, color=[r[3] for r in rows], error_kw={"ecolor": MUTED, "capsize": 2})
        for b, v, e in zip(bars, mu, sd):
            ax.text(b.get_x() + b.get_width() / 2, v + e + 0.012, f"{v:.3f}", ha="center", fontsize=8, color=INK)
        ax.set_xticks(x, [r[0].replace(" + ", "\n+ ").replace("+ GRPO ", "+ GRPO\n") for r in rows], fontsize=8)
        ax.margins(y=0.1)
        ax.set_title(title, loc="left", color=INK)
    fig.suptitle("Route 2 (Qwen2.5-VL-3B, 1 seed) vs. Route 1 (MobileNetV2, 5 seeds), color constancy, test set",
                 x=0.01, ha="left", color=INK)
    save(fig, "fig6_route2.png")


def fig7():
    fig, ax = plt.subplots(figsize=(9, 4))
    for tag, prefix, col, lab in [("orig", "v2_cc_clinical", C["D"], "GRPO clinical (lr 3e-5, beta 0.02)"),
                                  ("stab", "v2_cc_stab_clinical", C["Ds"], "GRPO clinical (lr 1e-5, beta 0.1)")]:
        curves = []
        for s in seeds_of("v2_cc"):
            p = OUT / "cnn_grpo" / f"{prefix}_s{s}" / "metrics.json"
            if p.exists():
                curves.append([h["val"]["malignant_missed_as_benign"] for h in jload(p)["history"]])
        if not curves:
            continue
        a = np.array(curves)
        ep = np.arange(a.shape[1])
        ax.plot(ep, a.mean(0), color=col, linewidth=2, label=f"{lab}, mean of {len(a)} seeds")
        ax.fill_between(ep, a.min(0), a.max(0), color=col, alpha=0.15, linewidth=0)
    ax.set_xlabel("Epoch (0 = Baseline A)")
    ax.set_ylabel("Validation: malignant missed as benign")
    ax.set_title("CNN-GRPO training stability on the validation set (band = min-max over seeds)", loc="left", color=INK)
    ax.legend(fontsize=9)
    save(fig, "fig7_grpo_stability.png")


def fig8():
    import pandas as pd
    f = OUT / "pad_ufes" / "per_seed.csv"
    if not f.exists():
        print("略過 fig8（找不到", f, "）")
        return
    df = pd.read_csv(f)
    df = df[df["prep"] == "cc"]
    # (方法代碼, 模型名稱, 規則)
    methods = [("A", "Baseline A", "argmax"), ("dec", "Baseline A", "decision"),
               ("B", "GRPO binary", "argmax"), ("D", "GRPO clinical", "argmax")]
    panels = [("all", "miss", "Missed malignant, all (lower is better)"),
              ("elderly", "miss", "Missed malignant, age >= 65 (lower is better)"),
              ("all", "reward", "Mean clinical reward, all (higher is better)")]
    datasets = [("HAM10000", "HAM10000\n(dermoscopy)"), ("PAD-UFES-20", "PAD-UFES-20\n(smartphone)")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (subset, k, title) in zip(axes, panels):
        x = np.arange(len(datasets))
        w = 0.19
        for i, (m, model, rule) in enumerate(methods):
            mu, sd = [], []
            for ds, _ in datasets:
                v = df[(df["dataset"] == ds) & (df["model"] == model) & (df["rule"] == rule)
                       & (df["subset"] == subset)][k].to_numpy()
                mu.append(v.mean())
                sd.append(v.std())
            bars = ax.bar(x + (i - 1.5) * w, mu, w * 0.92, yerr=sd, color=C[m], label=LABEL[m],
                          error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 2})
            for b, v, e in zip(bars, mu, sd):
                y = v + e + 0.01 if v >= 0 else v - e - 0.01
                ax.text(b.get_x() + b.get_width() / 2, y, f"{v:.2f}", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK)
        ax.set_xticks(x, [n for _, n in datasets])
        ax.set_title(title, loc="left", color=INK)
        if k == "reward":
            ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.margins(y=0.15)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.09), fontsize=9)
    fig.suptitle("Cross-domain test without retraining: HAM10000 test (n = 1,502) vs. PAD-UFES-20 (n = 2,298); "
                 "color constancy, 3-class metrics, 5 seeds, mean ± std", x=0.01, ha="left", color=INK)
    save(fig, "fig8_cross_domain.png")


def fig9():
    import pandas as pd
    f = OUT / "penalty_sweep" / "per_seed.csv"
    if not f.exists():
        print("略過 fig9（找不到", f, "）")
        return
    df = pd.read_csv(f)
    df = df[df["prep"] == "cc"]
    calibs = [("raw", "Uncalibrated", C["A"]), ("T", "Temperature scaling", C["dec"]), ("BCTS", "BCTS", C["B"])]
    panels = [("HAM10000", "all", "HAM10000, all (n = 1,502)"), ("HAM10000", "elderly", "HAM10000, age >= 65 (n = 400)"),
              ("PAD-UFES-20", "all", "PAD-UFES-20, all (n = 2,298)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (ds, subset, title) in zip(axes, panels):
        d = df[(df["dataset"] == ds) & (df["subset"] == subset)]
        for calib, lab, col in calibs:
            g = d[d["calib"] == calib].groupby("penalty")[["over", "miss"]].mean().sort_index(ascending=False)
            ax.plot(g["over"], g["miss"], "-o", color=col, lw=2, ms=6, mec="white", mew=1.2, label=lab)
            for pen, r in g.iterrows():
                if calib != "raw":  # raw 與 T 曲線幾乎重疊，只標 T 與 BCTS 避免文字重疊
                    dy = 4 if calib == "T" else -11
                    ax.annotate(f"{pen:g}", (r["over"], r["miss"]), xytext=(5, dy), textcoords="offset points",
                                fontsize=7.5, color=col, fontweight="bold" if pen == -2 else "normal")
                if pen == -2:
                    ax.plot(r["over"], r["miss"], "o", ms=11, mfc="none", mec=INK, mew=1.2)
        ax.set_xlabel("Benign referred as malignant (over-referral)")
        ax.set_ylabel("Malignant missed as benign")
        ax.set_title(title, loc="left", color=INK)
        ax.grid(True, axis="both")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08), fontsize=9)
    fig.suptitle("Sensitivity to the missed-cancer penalty (labels = penalty, shown for T and BCTS; circled = current -2). "
                 "Baseline A, color constancy, expected-cost decision, 5 seeds mean", x=0.01, ha="left", color=INK)
    save(fig, "fig9_penalty_sweep.png")


if __name__ == "__main__":
    for f in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9]:
        f()
