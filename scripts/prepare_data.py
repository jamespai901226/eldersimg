"""
HAM10000 資料切分
- 依 lesion_id 切分（同一病灶只會出現在同一個集合，避免資料洩漏）
- 依診斷類別分層，比例 70 / 15 / 15
- 新增三分類欄位 group（malignant / precancer / benign），給臨床代價獎勵使用
- 新增 elderly 欄位（age >= 65），給高齡子群分析使用

用法（在專案根目錄 eldersimg/ 執行）：
    python scripts/prepare_data.py
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "HAM10000"
META_PATH = DATA_DIR / "HAM10000_metadata"
OUT_DIR = ROOT / "data" / "splits"
SEED = 42

# 7 類 → 中英名稱與三分類
DX_INFO = {
    "mel":   ("melanoma",              "黑色素瘤",         "malignant"),
    "bcc":   ("basal cell carcinoma",  "基底細胞癌",       "malignant"),
    "akiec": ("actinic keratosis",     "光化性角化症",     "precancer"),
    "nv":    ("melanocytic nevus",     "黑色素細胞痣",     "benign"),
    "bkl":   ("benign keratosis",      "良性角化病變",     "benign"),
    "df":    ("dermatofibroma",        "皮膚纖維瘤",       "benign"),
    "vasc":  ("vascular lesion",       "血管病變",         "benign"),
}
DX_ORDER = list(DX_INFO.keys())  # 類別編號固定順序


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl_frac", type=float, default=0.0,
                    help="大於 0 時，另把 train 依病灶切成 train_sl.csv（監督式）與 train_rl.csv（GRPO），此為 RL 部分比例")
    args = ap.parse_args()

    df = pd.read_csv(META_PATH)
    df["path"] = "data/HAM10000/images/" + df["image_id"] + ".jpg"
    df["dx_en"] = df["dx"].map(lambda d: DX_INFO[d][0])
    df["dx_zh"] = df["dx"].map(lambda d: DX_INFO[d][1])
    df["group"] = df["dx"].map(lambda d: DX_INFO[d][2])
    df["label"] = df["dx"].map(DX_ORDER.index)
    df["elderly"] = (df["age"] >= 65).astype(int)

    # 確認影像都存在
    missing = [p for p in df["path"] if not (ROOT / p).exists()]
    if missing:
        raise FileNotFoundError(f"找不到 {len(missing)} 張影像，例如 {missing[:3]}")

    # 以病灶為單位切分（每個病灶只有一個診斷）
    lesions = df.groupby("lesion_id")["dx"].first().reset_index()
    train_l, temp_l = train_test_split(
        lesions, test_size=0.30, stratify=lesions["dx"], random_state=SEED)
    val_l, test_l = train_test_split(
        temp_l, test_size=0.50, stratify=temp_l["dx"], random_state=SEED)

    split_of = {}
    for name, part in [("train", train_l), ("val", val_l), ("test", test_l)]:
        for lid in part["lesion_id"]:
            split_of[lid] = name
    df["split"] = df["lesion_id"].map(split_of)

    # 檢查：沒有病灶跨集合
    assert df.groupby("lesion_id")["split"].nunique().max() == 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["image_id", "path", "lesion_id", "dx", "dx_en", "dx_zh", "group",
            "label", "age", "sex", "localization", "elderly", "split"]
    for name in ["train", "val", "test"]:
        df.loc[df["split"] == name, cols].to_csv(OUT_DIR / f"{name}.csv", index=False)

    # 摘要
    print("=== 各集合影像數 ===")
    print(df["split"].value_counts().reindex(["train", "val", "test"]).to_string())
    print("\n=== 各集合 × 類別 ===")
    print(pd.crosstab(df["dx"], df["split"])[["train", "val", "test"]].reindex(DX_ORDER).to_string())
    print("\n=== 各集合 × 三分類 ===")
    print(pd.crosstab(df["group"], df["split"])[["train", "val", "test"]].to_string())
    print(f"\n已輸出到 {OUT_DIR}")

    # ---- 選用：train 再切成監督式（SL）與 GRPO（RL）兩部分，同樣依病灶、依類別分層 ----
    if args.rl_frac > 0:
        sl_l, rl_l = train_test_split(
            train_l, test_size=args.rl_frac, stratify=train_l["dx"], random_state=SEED)
        tr = df[df["split"] == "train"]
        sl_ids, rl_ids = set(sl_l["lesion_id"]), set(rl_l["lesion_id"])
        assert not (sl_ids & rl_ids)
        tr[tr["lesion_id"].isin(sl_ids)][cols].to_csv(OUT_DIR / "train_sl.csv", index=False)
        tr[tr["lesion_id"].isin(rl_ids)][cols].to_csv(OUT_DIR / "train_rl.csv", index=False)
        print(f"\n=== train 再切分（RL 比例 {args.rl_frac}）===")
        sub = tr.assign(part=tr["lesion_id"].map(lambda l: "train_sl" if l in sl_ids else "train_rl"))
        print(pd.crosstab(sub["dx"], sub["part"])[["train_sl", "train_rl"]].reindex(DX_ORDER).to_string())
        print(sub.groupby("part")["lesion_id"].nunique().to_string())
        print(sub["part"].value_counts().to_string())


if __name__ == "__main__":
    main()
