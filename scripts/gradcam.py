"""
Grad-CAM 熱圖（Selvaraju et al., ICCV 2017）：模型判斷時看的是影像哪個區域（定性分析，不重新訓練）

對 MobileNetV2 最後一層特徵圖（features 輸出，1280 × 7 × 7）計算 Grad-CAM，目標類別為模型的預測類別。
  fig10_gradcam_ham.png：HAM10000 測試集（65 歲以上），每類 1 張（mel、bcc、akiec、nv、bkl、df）
      列：原始影像｜Baseline A 無前處理｜Baseline A 色彩恆常化（熱圖疊在各自的輸入影像上）
  fig11_gradcam_pad.png：PAD-UFES-20 測試集（10.13 的依病人切分，65 歲以上優先），每類 1 張（MEL、BCC、SCC、ACK、NEV、SEK）
      列：原始影像｜HAM 直接預測｜HAM → PAD 微調｜只用 PAD 訓練（皆為色彩恆常化、seed 1）
影像挑選：每類在符合條件的影像中以固定亂數種子 0 抽 1 張（不看模型結果），清單存到 outputs/gradcam/。
用法：python scripts/gradcam.py [--seed 1]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_pad import load_meta  # noqa: E402
from eval_pad import load_cache as load_pad_cache  # noqa: E402
from train_cnn import DX_ORDER, SPLIT_DIR, eval_tf, load_cache  # noqa: E402
from train_cnn_grpo import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
PAD6 = ["mel", "bcc", "scc", "akiec", "nv", "bkl"]
INK = "#1f2328"


def load_model(path, n_cls, device):
    m = build_model()
    if n_cls != len(DX_ORDER):
        m.classifier[1] = nn.Linear(m.last_channel, n_cls)
    m.load_state_dict(torch.load(ROOT / path, map_location=device))
    return m.to(device).eval()


def gradcam(model, img_u8, device):
    """img_u8：HWC uint8（256）→ (cam 224×224 [0,1], 預測類別, 機率)"""
    x = eval_tf(torch.from_numpy(img_u8).permute(2, 0, 1)).unsqueeze(0).to(device)
    feats = model.features(x)
    logits = model.classifier(torch.flatten(F.adaptive_avg_pool2d(feats, 1), 1))
    probs = torch.softmax(logits, 1)[0]
    c = int(probs.argmax())
    grad = torch.autograd.grad(logits[0, c], feats)[0]
    cam = F.relu((grad.mean((2, 3), keepdim=True) * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy(), c, float(probs[c])


def show(img_u8):
    return np.asarray(torch.nn.functional.interpolate(
        torch.from_numpy(img_u8).permute(2, 0, 1)[None].float(), size=(224, 224), mode="bilinear",
        align_corners=False)[0].permute(1, 2, 0).clamp(0, 255).byte())


def pick(df, col, classes, rng, prefer_elderly=True):
    rows = []
    for c in classes:
        sub = df[df[col] == c]
        if prefer_elderly and (sub["elderly"] == 1).any():
            sub = sub[sub["elderly"] == 1]
        rows.append(sub.iloc[rng.integers(len(sub))])
    return pd.DataFrame(rows)


def draw(images, titles, rows, path, suptitle):
    """images[r][c]：(底圖, cam 或 None, 文字)"""
    nr, nc = len(rows), len(titles)
    fig, axes = plt.subplots(nr, nc, figsize=(2.3 * nc, 2.45 * nr))
    for r in range(nr):
        for c in range(nc):
            ax = axes[r, c]
            base, cam, txt = images[r][c]
            ax.imshow(base)
            if cam is not None:
                ax.imshow(cam, cmap="inferno", alpha=0.5, vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if txt:
                ax.set_xlabel(txt, fontsize=8, color=INK)
            if r == 0:
                ax.set_title(titles[c], fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(rows[r], fontsize=9, color=INK)
    fig.suptitle(suptitle, x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("已輸出", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1, help="使用哪個 seed 的模型")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "outputs" / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    s = args.seed

    # ---------- HAM10000 ----------
    dfs = {k: pd.read_csv(SPLIT_DIR / f"{k}.csv") for k in ["val", "test"]}
    all_df = pd.concat(dfs.values(), ignore_index=True)
    arr_raw, idx_raw = load_cache(all_df, "")
    arr_cc, idx_cc = load_cache(all_df, "cc")
    ham_cls = ["mel", "bcc", "akiec", "nv", "bkl", "df"]
    sel = pick(dfs["test"], "dx", ham_cls, np.random.default_rng(0))
    sel[["image_id", "dx", "age", "elderly"]].to_csv(out / "selected_ham.csv", index=False)
    models_ham = [("Baseline A, no preprocessing", load_model(f"checkpoints/v2_A_s{s}.pt", 7, device), "raw"),
                  ("Baseline A, color constancy", load_model(f"checkpoints/v2_cc_A_s{s}.pt", 7, device), "cc")]
    grid = [[(show(arr_raw[idx_raw[r.image_id]]), None, f"true: {r.dx}, age {r.age:.0f}") for r in sel.itertuples()]]
    for _, m, tag in models_ham:
        row = []
        for r in sel.itertuples():
            img = (arr_raw if tag == "raw" else arr_cc)[(idx_raw if tag == "raw" else idx_cc)[r.image_id]]
            cam, c, p = gradcam(m, img, device)
            row.append((show(img), cam, f"pred: {DX_ORDER[c]} ({p:.2f})"))
        grid.append(row)
    draw(grid, [d for d in ham_cls], ["Original"] + [n for n, _, _ in models_ham], FIG / "fig10_gradcam_ham.png",
         f"Grad-CAM on HAM10000 test images (age >= 65 where available; seed {s} models; target = predicted class)")

    # ---------- PAD-UFES-20 ----------
    meta = load_meta(ROOT / "data/pad_ufes")
    test_ids = set(pd.read_csv(SPLIT_DIR / "pad_test.csv")["img_id"])
    pos = {iid: i for i, iid in enumerate(meta["img_id"])}
    te = meta[meta["img_id"].isin(test_ids)]
    pad_cls = ["MEL", "BCC", "SCC", "ACK", "NEV", "SEK"]
    psel = pick(te, "diagnostic", pad_cls, np.random.default_rng(0))
    psel[["img_id", "patient_id", "diagnostic", "age", "elderly"]].to_csv(out / "selected_pad.csv", index=False)
    parr_raw, parr_cc = load_pad_cache(meta, ""), load_pad_cache(meta, "cc")
    models_pad = [("HAM model, no adaptation", load_model(f"checkpoints/v2_cc_A_s{s}.pt", 7, device), DX_ORDER),
                  ("HAM -> PAD fine-tuned", load_model(f"checkpoints/pad_ft_cc_ham_ft_s{s}.pt", 6, device), PAD6),
                  ("PAD only (ImageNet init)", load_model(f"checkpoints/pad_ft_cc_imagenet_s{s}.pt", 6, device), PAD6)]
    grid = [[(show(parr_raw[pos[r.img_id]]), None, f"true: {r.diagnostic}, age {r.age:.0f}") for r in psel.itertuples()]]
    for _, m, names in models_pad:
        row = []
        for r in psel.itertuples():
            img = parr_cc[pos[r.img_id]]
            cam, c, p = gradcam(m, img, device)
            row.append((show(img), cam, f"pred: {names[c]} ({p:.2f})"))
        grid.append(row)
    draw(grid, pad_cls, ["Original"] + [n for n, _, _ in models_pad], FIG / "fig11_gradcam_pad.png",
         f"Grad-CAM on PAD-UFES-20 smartphone test images (patient-level split; color constancy; seed {s})")


if __name__ == "__main__":
    main()
