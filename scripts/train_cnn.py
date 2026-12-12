"""
Baseline A：MobileNetV2 監督式分類（HAM10000，7 類）

- ImageNet 預訓練權重（torchvision IMAGENET1K_V2），最後一層換成 7 類
- 第一次執行會把所有影像縮成 256x256 存成 data/cache/*.npy，之後直接讀快取
- 加權交叉熵處理類別不平衡（權重 = N / (K * n_c)）
- 依驗證集 balanced accuracy 保留最佳模型
- 測試集輸出：7 類敏感度、balanced accuracy、macro-F1、惡性敏感度、
  惡性漏判成良性比例、平均臨床獎勵、混淆矩陣；另外輸出 65 歲以上子群結果

- --arch（2026-12-11，§17.3）：mobilenet_v2（預設，原行為不變）或 efficientnet_b0（較新架構對照）；
  metrics.json 另記參數量與單張推論時間

用法（在專案根目錄 eldersimg/ 執行）：
    python scripts/train_cnn.py
    python scripts/train_cnn.py --epochs 30 --bs 64 --lr 3e-4
    python scripts/train_cnn.py --arch efficientnet_b0 --train_csv train_sl.csv --cache_tag cc --seed 1 \
        --out outputs/v2_cc_effb0/A_s1 --ckpt v2_cc_effb0_A_s1.pt
"""
import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             f1_score, recall_score)
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"
CACHE_DIR = ROOT / "data" / "cache"
CACHE_SIZE = 256

DX_ORDER = ["mel", "bcc", "akiec", "nv", "bkl", "df", "vasc"]
GROUP_OF = {"mel": "malignant", "bcc": "malignant", "akiec": "precancer",
            "nv": "benign", "bkl": "benign", "df": "benign", "vasc": "benign"}
GROUPS = ["malignant", "precancer", "benign"]
# 臨床代價矩陣：列 = 真實，欄 = 預測（malignant, precancer, benign）
CLINICAL_REWARD = np.array([
    [1.0, -0.5, -2.0],   # 真實惡性：漏判成良性重罰
    [0.3,  1.0, -1.0],   # 真實癌前
    [-0.3, -0.2, 1.0],   # 真實良性：過度轉診輕罰
])
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


# ---------------- 資料 ----------------
def load_cache(df_all, tag=""):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    npy = CACHE_DIR / f"ham10000_{CACHE_SIZE}{suffix}.npy"
    ids_csv = CACHE_DIR / f"ham10000_{CACHE_SIZE}{suffix}_ids.csv"
    if tag and not (npy.exists() and ids_csv.exists()):
        raise FileNotFoundError(f"找不到前處理快取 {npy}，請先執行 python scripts/preprocess.py")
    if npy.exists() and ids_csv.exists():
        print(f"讀取快取 {npy}")
        arr = np.load(npy)
        id_list = pd.read_csv(ids_csv)["image_id"].tolist()
    else:
        id_list = df_all["image_id"].tolist()
        paths = df_all["path"].tolist()

        def load(p):
            img = Image.open(ROOT / p).convert("RGB")
            return np.asarray(img.resize((CACHE_SIZE, CACHE_SIZE), Image.BICUBIC))

        with ThreadPoolExecutor(16) as ex:
            imgs = list(tqdm(ex.map(load, paths), total=len(paths), desc="建立影像快取"))
        arr = np.stack(imgs)
        np.save(npy, arr)
        pd.DataFrame({"image_id": id_list}).to_csv(ids_csv, index=False)
    return arr, {iid: k for k, iid in enumerate(id_list)}


class HamDataset(Dataset):
    def __init__(self, df, arr, index, tf):
        self.rows = [index[i] for i in df["image_id"]]
        self.labels = df["label"].to_numpy()
        self.arr, self.tf = arr, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = torch.from_numpy(self.arr[self.rows[i]]).permute(2, 0, 1)  # uint8 CHW
        return self.tf(img), int(self.labels[i])


train_tf = v2.Compose([
    v2.RandomResizedCrop(224, scale=(0.7, 1.0), antialias=True),
    v2.RandomHorizontalFlip(),
    v2.RandomVerticalFlip(),
    v2.RandomRotation(30),
    v2.ColorJitter(brightness=0.1, contrast=0.1),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
])
eval_tf = v2.Compose([
    v2.Resize((224, 224), antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
])


# ---------------- 評估 ----------------
def compute_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(DX_ORDER)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    g_true = np.array([GROUPS.index(GROUP_OF[DX_ORDER[t]]) for t in y_true])
    g_pred = np.array([GROUPS.index(GROUP_OF[DX_ORDER[p]]) for p in y_pred])
    cm3 = confusion_matrix(g_true, g_pred, labels=[0, 1, 2])
    n_mal = cm3[0].sum()
    return {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "sensitivity": {dx: float(r) for dx, r in zip(DX_ORDER, rec)},
        "malignant_sensitivity": float(cm3[0, 0] / n_mal) if n_mal else None,
        "malignant_missed_as_benign": float(cm3[0, 2] / n_mal) if n_mal else None,
        "mean_clinical_reward": float(CLINICAL_REWARD[g_true, g_pred].mean()),
        "confusion_7": cm.tolist(),
        "confusion_3": cm3.tolist(),
    }


@torch.no_grad()
def make_model(arch, pretrained=True):
    """建立 7 類分類模型；mobilenet_v2 與原本完全相同"""
    if arch == "mobilenet_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None)
        m.classifier[1] = nn.Linear(m.last_channel, len(DX_ORDER))
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(DX_ORDER))
    else:
        raise ValueError(arch)
    return m


@torch.no_grad()  # 2026-12-11：原本沒有關閉梯度，驗證時計算圖累積；EfficientNet-B0 因此顯存不足（數值不受影響）
def predict(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), 1).cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def plot_confusion(cm, names, path, title):
    cm = np.asarray(cm, dtype=float)
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------- 主程式 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs/baseline_a")
    ap.add_argument("--train_csv", default="train.csv", help="data/splits/ 底下的訓練檔名")
    ap.add_argument("--ckpt", default="baseline_a_best.pt", help="checkpoints/ 底下的權重檔名")
    ap.add_argument("--cache_tag", default="", help="前處理快取：空白=原始、cc、hair、both")
    ap.add_argument("--arch", default="mobilenet_v2", choices=["mobilenet_v2", "efficientnet_b0"])
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = "cuda"

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / args.ckpt

    dfs = {s: pd.read_csv(SPLIT_DIR / f"{s}.csv") for s in ["val", "test"]}
    dfs["train"] = pd.read_csv(SPLIT_DIR / args.train_csv)
    print(f"訓練資料：{args.train_csv}（{len(dfs['train'])} 張）")
    arr, index = load_cache(pd.concat(dfs.values(), ignore_index=True), args.cache_tag)

    loaders = {
        "train": DataLoader(HamDataset(dfs["train"], arr, index, train_tf), batch_size=args.bs,
                            shuffle=True, num_workers=args.workers, pin_memory=True,
                            drop_last=True, persistent_workers=args.workers > 0),
        "val": DataLoader(HamDataset(dfs["val"], arr, index, eval_tf), batch_size=128,
                          num_workers=args.workers, pin_memory=True),
        "test": DataLoader(HamDataset(dfs["test"], arr, index, eval_tf), batch_size=128,
                           num_workers=args.workers, pin_memory=True),
    }

    counts = np.bincount(dfs["train"]["label"], minlength=len(DX_ORDER))
    class_w = torch.tensor(counts.sum() / (len(DX_ORDER) * counts), dtype=torch.float32)
    print("類別權重：", dict(zip(DX_ORDER, class_w.round(decimals=2).tolist())))

    model = make_model(args.arch)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"架構 {args.arch}，參數量 {n_params / 1e6:.2f} M")

    criterion = nn.CrossEntropyLoss(weight=class_w.to(device))
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)

    best, history = -1.0, []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in tqdm(loaders["train"], desc=f"Epoch {ep}/{args.epochs}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = criterion(model(x), y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()

        probs, ys = predict(model, loaders["val"], device)
        m = compute_metrics(ys, probs.argmax(1))
        history.append({"epoch": ep, "train_loss": tot / n, "val_bal_acc": m["balanced_accuracy"],
                        "val_mal_sens": m["malignant_sensitivity"], "val_mel_sens": m["sensitivity"]["mel"]})
        flag = ""
        if m["balanced_accuracy"] > best:
            best = m["balanced_accuracy"]
            torch.save(model.state_dict(), ckpt_path)
            flag = "  ← best"
        print(f"Epoch {ep:2d} | loss {tot / n:.4f} | val bal_acc {m['balanced_accuracy']:.4f} | "
              f"val 惡性敏感度 {m['malignant_sensitivity']:.4f} | {time.time() - t0:.0f}s{flag}")

    # ---- 測試 ----
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    torch.cuda.synchronize()
    t_inf = time.time()
    probs, ys = predict(model, loaders["test"], device)
    torch.cuda.synchronize()
    ms_per_img = (time.time() - t_inf) * 1000 / len(ys)
    preds = probs.argmax(1)
    test_df = dfs["test"].copy()
    test_df["pred"] = [DX_ORDER[p] for p in preds]
    for k, dx in enumerate(DX_ORDER):
        test_df[f"prob_{dx}"] = probs[:, k]
    test_df.to_csv(out_dir / "test_predictions.csv", index=False)

    eld = test_df["elderly"].to_numpy() == 1
    results = {
        "config": vars(args),
        "class_weights": dict(zip(DX_ORDER, class_w.tolist())),
        "best_val_balanced_accuracy": best,
        "arch": args.arch,
        "params": int(n_params),
        "test_ms_per_image": round(ms_per_img, 3),
        "train_minutes": round((time.time() - t0) / 60, 1),
        "test": compute_metrics(ys, preds),
        "test_elderly_65plus": compute_metrics(ys[eld], preds[eld]),
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_confusion(results["test"]["confusion_7"], DX_ORDER, out_dir / "confusion_7.png", "Baseline A - test (7 classes)")
    plot_confusion(results["test"]["confusion_3"], GROUPS, out_dir / "confusion_3.png", "Baseline A - test (3 groups)")

    t = results["test"]
    e = results["test_elderly_65plus"]
    print("\n=========== Baseline A 測試結果 ===========")
    print(f"Accuracy           {t['accuracy']:.4f}")
    print(f"Balanced accuracy  {t['balanced_accuracy']:.4f}")
    print(f"Macro-F1           {t['macro_f1']:.4f}")
    print("各類別敏感度       " + "  ".join(f"{k}={v:.3f}" for k, v in t["sensitivity"].items()))
    print(f"惡性敏感度         {t['malignant_sensitivity']:.4f}")
    print(f"惡性漏判成良性     {t['malignant_missed_as_benign']:.4f}")
    print(f"平均臨床獎勵       {t['mean_clinical_reward']:.4f}")
    print(f"--- 65 歲以上子群（n={e['n']}）---")
    print(f"Balanced accuracy  {e['balanced_accuracy']:.4f} | 惡性敏感度 {e['malignant_sensitivity']:.4f} | "
          f"惡性漏判成良性 {e['malignant_missed_as_benign']:.4f}")
    print(f"\n結果已存到 {out_dir}")


if __name__ == "__main__":
    main()
