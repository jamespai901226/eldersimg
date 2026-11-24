"""
影像前處理：色彩恆常化（Shades of Gray）與毛髮去除（類 DullRazor）

產生三種快取（皆為 256x256，與原始快取相同的縮放方式：PIL bicubic）：
  data/cache/ham10000_256_cc.npy     只做色彩恆常化
  data/cache/ham10000_256_hair.npy   只做毛髮去除
  data/cache/ham10000_256_both.npy   先去毛髮，再做色彩恆常化
處理皆在原始解析度（600x450）上進行，最後才縮放。

方法：
  色彩恆常化（Finlayson & Trezzi, 2004）
    以 Minkowski p 範數估計光源 e_c = (mean(I_c^p))^(1/p)，p = 6
    將 e 正規化為 ||e|| = sqrt(3)（中性灰時 e = [1,1,1]），I'_c = I_c / e_c
  毛髮去除（類 DullRazor：Lee et al., 1997）
    灰階 → black-hat 形態學（十字形結構元素 17x17）凸顯細長深色毛髮
    → 門檻 25 二值化 → 連通元件過濾（面積 ≥ 80、外框最長邊 ≥ 50 像素）
    → 3x3 膨脹 → Telea inpainting（半徑 3）以周圍皮膚補回
    （v1 參數：門檻 10、不過濾；會誤抓皮膚紋理與病灶內網狀結構，見實驗紀錄 8.4）

另輸出：
  outputs/preprocess/examples_<參數>.png  前後對照圖（報告用），固定使用 example_ids.csv 的 8 張影像
  outputs/preprocess/stats.json        參數、耗時、毛髮遮罩面積統計（依類別）

用法（在專案根目錄 eldersimg/ 執行）：
    python scripts/preprocess.py --examples_only   # 只畫對照圖，先檢查參數（約 1 分鐘）
    python scripts/preprocess.py --examples_only --thr 30 --min_area 100 --min_len 60   # 試其他參數
    python scripts/preprocess.py                   # 處理全部 10,015 張
"""
import argparse
import json
import random
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"
CACHE_DIR = ROOT / "data" / "cache"
OUT_DIR = ROOT / "outputs" / "preprocess"
SIZE = 256
TAGS = ["cc", "hair", "both"]

P_NORM = 6          # Shades of Gray 的 Minkowski p
BH_KERNEL = 17      # black-hat 結構元素大小（十字形）
DILATE = 3          # 遮罩膨脹核大小
INPAINT_R = 3       # Telea inpainting 半徑
# 以下三個可由命令列調整（--thr、--min_area、--min_len）；在 main() 中設定，子行程會繼承
HAIR = {"thr": 25, "min_area": 80, "min_len": 50}
# HAIR["thr"]      black-hat 響應門檻（v1 為 10）
# HAIR["min_area"] 連通元件最小面積（像素，原始解析度）；0 = 不過濾
# HAIR["min_len"]  連通元件外框最長邊下限（像素）；0 = 不過濾


def shades_of_gray(img, p=P_NORM):
    x = img.astype(np.float32)
    e = np.power(np.mean(np.power(x, p), axis=(0, 1)), 1.0 / p)
    e = e / (np.linalg.norm(e) + 1e-6) * np.sqrt(3.0)
    return np.clip(x / e[None, None, :], 0, 255).astype(np.uint8)


def remove_hair(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (BH_KERNEL, BH_KERNEL))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, mask = cv2.threshold(blackhat, HAIR["thr"], 255, cv2.THRESH_BINARY)
    if HAIR["min_area"] > 0 or HAIR["min_len"] > 0:
        # 只保留「夠大又夠長」的連通元件（細長毛髮），排除零散斑點、毛孔與小片紋理
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        area = st[:, cv2.CC_STAT_AREA]
        longest = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
        keep = (area >= HAIR["min_area"]) & (longest >= HAIR["min_len"])
        keep[0] = False  # 背景
        mask = np.where(keep[lab], 255, 0).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((DILATE, DILATE), np.uint8))
    out = cv2.inpaint(img, mask, INPAINT_R, cv2.INPAINT_TELEA)
    return out, mask


def resize(img):
    return np.asarray(Image.fromarray(img).resize((SIZE, SIZE), Image.BICUBIC))


def process(path):
    img = np.asarray(Image.open(ROOT / path).convert("RGB"))
    hair, mask = remove_hair(img)
    cc = shades_of_gray(img)
    both = shades_of_gray(hair)
    return resize(cc), resize(hair), resize(both), float((mask > 0).mean())


def param_tag():
    return f"thr{HAIR['thr']}_a{HAIR['min_area']}_l{HAIR['min_len']}"


def make_examples(df, n_random=4, n_hairy=4, seed=0):
    # 固定使用 outputs/preprocess/example_ids.csv 中的影像，方便不同參數之間比較
    ids_file = OUT_DIR / "example_ids.csv"
    if ids_file.exists():
        rows = df.set_index("image_id").loc[pd.read_csv(ids_file)["image_id"]].reset_index()
        return draw_examples(rows, ids_file)
    rng = random.Random(seed)
    pool_rows = df.sample(300, random_state=seed)
    ratios = []
    for p in pool_rows["path"]:
        img = np.asarray(Image.open(ROOT / p).convert("RGB"))
        ratios.append(float((remove_hair(img)[1] > 0).mean()))
    pool_rows = pool_rows.assign(hair_ratio=ratios)
    hairy = pool_rows.sort_values("hair_ratio", ascending=False).head(n_hairy)
    rest = pool_rows.drop(hairy.index)
    rand = rest.loc[rng.sample(list(rest.index), n_random)]
    rows = pd.concat([rand, hairy])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows[["image_id"]].to_csv(ids_file, index=False)
    return draw_examples(rows, ids_file)


def draw_examples(rows, ids_file):
    cols = ["Original", "Hair mask", "Hair removed", "Color constancy", "Both"]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(3 * len(cols), 2.4 * len(rows)))
    for i, (_, r) in enumerate(rows.iterrows()):
        img = np.asarray(Image.open(ROOT / r["path"]).convert("RGB"))
        hair, mask = remove_hair(img)
        ratio = float((mask > 0).mean())
        ims = [img, mask, hair, shades_of_gray(img), shades_of_gray(hair)]
        for j, (im, c) in enumerate(zip(ims, cols)):
            ax = axes[i, j]
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(c, fontsize=11)
        axes[i, 0].set_ylabel(f"{r['dx']}\nmask {ratio*100:.1f}%", fontsize=9)
    fig.suptitle(f"hair: {param_tag()}", fontsize=12)
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"examples_{param_tag()}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"對照圖：{out}（影像清單 {ids_file}）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples_only", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--thr", type=int, default=HAIR["thr"])
    ap.add_argument("--min_area", type=int, default=HAIR["min_area"])
    ap.add_argument("--min_len", type=int, default=HAIR["min_len"])
    args = ap.parse_args()
    HAIR.update(thr=args.thr, min_area=args.min_area, min_len=args.min_len)
    print(f"毛髮偵測參數：{HAIR}")

    df = pd.concat([pd.read_csv(SPLIT_DIR / f"{s}.csv") for s in ["train", "val", "test"]], ignore_index=True)
    make_examples(df)
    if args.examples_only:
        return

    ids_src = CACHE_DIR / f"ham10000_{SIZE}_ids.csv"
    if ids_src.exists():  # 與原始快取相同的影像順序
        order = pd.read_csv(ids_src)["image_id"].tolist()
        df = df.set_index("image_id").loc[order].reset_index()
    N = len(df)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mms = {t: np.lib.format.open_memmap(CACHE_DIR / f"ham10000_{SIZE}_{t}.npy", mode="w+",
                                         dtype=np.uint8, shape=(N, SIZE, SIZE, 3)) for t in TAGS}
    ratios = np.zeros(N, dtype=np.float32)
    t0 = time.time()
    with Pool(args.workers) as pool:
        for k, (cc, hair, both, ratio) in enumerate(tqdm(pool.imap(process, df["path"].tolist(), chunksize=16),
                                                         total=N, desc="前處理")):
            mms["cc"][k], mms["hair"][k], mms["both"][k] = cc, hair, both
            ratios[k] = ratio
    for t in TAGS:
        mms[t].flush()
        df[["image_id"]].to_csv(CACHE_DIR / f"ham10000_{SIZE}_{t}_ids.csv", index=False)
    minutes = (time.time() - t0) / 60

    df["hair_ratio"] = ratios
    by_dx = df.groupby("dx")["hair_ratio"].describe(percentiles=[0.5, 0.9])[["mean", "50%", "90%", "max"]]
    stats = {
        "params": {"P_NORM": P_NORM, "BH_KERNEL": BH_KERNEL, "BH_SHAPE": "cross", "HAIR_THR": HAIR["thr"],
                   "MIN_AREA": HAIR["min_area"], "MIN_LEN": HAIR["min_len"],
                   "DILATE": DILATE, "INPAINT_R": INPAINT_R, "INPAINT": "Telea", "SIZE": SIZE},
        "n_images": N, "minutes": round(minutes, 1),
        "hair_mask_ratio_overall": {"mean": float(ratios.mean()), "median": float(np.median(ratios)),
                                    "p90": float(np.percentile(ratios, 90)), "max": float(ratios.max()),
                                    "frac_images_over_5pct": float((ratios > 0.05).mean())},
        "hair_mask_ratio_by_dx": by_dx.round(4).to_dict(orient="index"),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    df[["image_id", "dx", "hair_ratio"]].to_csv(OUT_DIR / "hair_ratio.csv", index=False)
    print(f"\n完成 {N} 張，{minutes:.1f} 分鐘")
    print(f"毛髮遮罩面積比例：平均 {ratios.mean()*100:.2f}%，中位數 {np.median(ratios)*100:.2f}%，"
          f"90 百分位 {np.percentile(ratios, 90)*100:.2f}%，>5% 的影像占 {(ratios > 0.05).mean()*100:.1f}%")
    print("依類別（平均／中位數／90 百分位／最大）：")
    print((by_dx * 100).round(2).to_string())


if __name__ == "__main__":
    main()
