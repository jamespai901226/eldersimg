"""
B ①：產生「每張影像各自的推理文字」（§10.17）

1. 計算 train_sl.csv＋train_rl.csv 每張影像的 ABCD 特徵（快取到 outputs/abcd/features_train.csv，
   已算過的影像不重算；val/test 的特徵沿用 outputs/abcd/features_ham.csv）
2. 用 abcd_text.describe()（門檻＝驗證集良性第 75 百分位數，與 A 相同）把 5 項特徵分成「偏高／一般」
3. 組成目標文字：<think>{特徵描述} {結論句} Overall, ... {診斷}.</think><answer>{字母}</answer>
4. 輸出
   data/reason/reason_targets.csv   train_sl＋train_rl：image_id, split, dx, lv_*（0/1）, k, target
   data/reason/reason_levels_eval.csv val＋test 的特徵等級（GRPO 驗證與 eval_reasoning.py 使用）
   outputs/reason/data_summary.md   等級分布、各類別「特徵支持診斷」比例、文字種類數、範例

分割失敗的影像不產生推理文字（SFT/GRPO 會略過）。

用法（在專案根目錄 eldersimg/ 執行，不需要 GPU，約 5–10 分鐘）：
    python scripts/make_reason_data.py --workers 8
    python scripts/make_reason_data.py --style plain   # B2：不加結論句 → reason_targets_plain.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abcd_text as T  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"
FEAT_TRAIN = ROOT / "outputs" / "abcd" / "features_train.csv"
FEAT_EVAL = ROOT / "outputs" / "abcd" / "features_ham.csv"
OUT_DATA = ROOT / "data" / "reason"
OUT_SUM = ROOT / "outputs" / "reason"
LETTERS = "ABCDEFG"
DX_ORDER = ["mel", "bcc", "akiec", "nv", "bkl", "df", "vasc"]
FEAT_COLS = ["seg_ok", "area_frac", "asym", "border", "n_colors", "color_std", "blue_black", "diameter",
             "c_black", "c_white", "c_blue_gray", "c_red", "c_dark_brown", "c_light_brown", "seg_fail"]


def compute_train_features(workers):
    from abcd_features import run  # 需要 cv2；只在要重算時才載入
    df = pd.concat([pd.read_csv(SPLIT_DIR / f"{s}.csv") for s in ["train_sl", "train_rl"]], ignore_index=True)
    df["split"] = ["train_sl"] * len(pd.read_csv(SPLIT_DIR / "train_sl.csv")) + \
                  ["train_rl"] * (len(df) - len(pd.read_csv(SPLIT_DIR / "train_sl.csv")))
    old = pd.read_csv(FEAT_TRAIN) if FEAT_TRAIN.exists() else None
    todo = df if old is None else df[~df["image_id"].isin(old["image_id"])]
    if len(todo):
        print(f"計算 ABCD：{len(todo)} 張（快取已有 {0 if old is None else len(old)} 張）")
        feats = run([str(ROOT / p) for p in todo["path"]], workers)
        new = pd.concat([todo[["image_id", "path", "dx", "age", "elderly", "split"]].reset_index(drop=True),
                         pd.DataFrame(feats)], axis=1)
        allf = new if old is None else pd.concat([old, new], ignore_index=True)
        allf.to_csv(FEAT_TRAIN, index=False)
    else:
        print("ABCD 快取完整：", FEAT_TRAIN)
        allf = old
    return allf


def add_levels(feat, thr, with_text, style="full"):
    rows = []
    for _, r in feat.iterrows():
        if r.get("seg_ok", 0) != 1:
            continue
        items, k = T.describe(r.to_dict(), thr)
        lv = T.levels(items)
        rec = {"image_id": r["image_id"], "split": r["split"], "dx": r["dx"], "elderly": int(r["elderly"]),
               **{f"lv_{key}": v for key, v in lv.items()}, "k": k}
        if with_text:
            think = T.reason_text(items, k, r["dx"], style)
            rec["think"] = think
            rec["target"] = f"<think>{think}</think>\n<answer>{LETTERS[DX_ORDER.index(r['dx'])]}</answer>"
        rows.append(rec)
    return pd.DataFrame(rows)


def summary(tr, ev):
    lv_cols = [f"lv_{k}" for k in T.REASON_KEYS]
    out = ["# B：推理文字資料摘要\n",
           f"- 訓練影像（train_sl＋train_rl）有推理文字：{len(tr)} 張；val＋test 有特徵等級：{len(ev)} 張",
           f"- 不同的推理文字（<think>）共 {tr['think'].nunique()} 種；5 項等級組合 {tr[lv_cols].drop_duplicates().shape[0]} 種",
           "- 舊的 SFT 目標每個類別只有 1 種句子（共 7 種）\n",
           "## 各類別特徵「偏高」比例（train_sl＋train_rl）\n",
           "| 類別 | n | " + " | ".join(T.REASON_KEYS) + " | ABCD 可疑（k≥2） | 特徵支持診斷 |",
           "|---" * (len(lv_cols) + 4) + "|"]
    for dx in DX_ORDER:
        g = tr[tr["dx"] == dx]
        sus = (g["k"] >= T.SUSPICIOUS_K).mean()
        grp = T.DX_GROUP[dx]
        agree = sus if grp in ("malignant", "precancer") else 1 - sus
        out.append(f"| {dx} | {len(g)} | " + " | ".join(f"{g[c].mean():.2f}" for c in lv_cols)
                   + f" | {sus:.2f} | {agree:.2f} |")
    out += ["\n「特徵支持診斷」：惡性／癌前為 k≥2 的比例，良性為 k<2 的比例；不支持時文字改用 Although… 句型。\n",
            "## 範例\n"]
    for dx in ["mel", "nv", "bcc"]:
        for _, r in tr[tr["dx"] == dx].head(2).iterrows():
            out.append(f"- **{dx}**（{r['image_id']}）：`{r['target']}`")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--style", choices=["full", "plain"], default="full")
    args = ap.parse_args()
    suf = "" if args.style == "full" else f"_{args.style}"
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_SUM.mkdir(parents=True, exist_ok=True)
    thr = T.load_thresholds()

    feat = compute_train_features(args.workers)
    tr = add_levels(feat, thr, with_text=True, style=args.style)
    tr.to_csv(OUT_DATA / f"reason_targets{suf}.csv", index=False)
    print(f"推理文字：{len(tr)} 張（分割失敗略過 {len(feat) - len(tr)} 張）→ {OUT_DATA / f'reason_targets{suf}.csv'}")

    ev = add_levels(pd.read_csv(FEAT_EVAL), thr, with_text=False)
    ev.to_csv(OUT_DATA / "reason_levels_eval.csv", index=False)
    print(f"val＋test 特徵等級：{len(ev)} 張 → {OUT_DATA / 'reason_levels_eval.csv'}")

    text = summary(tr, ev)
    (OUT_SUM / f"data_summary{suf}.md").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
