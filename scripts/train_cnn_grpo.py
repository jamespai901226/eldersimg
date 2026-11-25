"""
路線 1：在 CNN（MobileNetV2）上做 GRPO

- 策略（policy）：Baseline A 的 MobileNetV2，7 類 softmax 即為動作機率 π(a|x)
- 參考模型（ref）：Baseline A 的凍結副本
- 每張影像從 π 取樣 G 個診斷 a_1..a_G，計算獎勵 r_i
- 組內優勢值 A_i = (r_i - mean) / (std + 1e-4)
- loss = -mean(A_i * log π(a_i|x)) + β * KL(π || π_ref)
  （7 類離散分布，KL 直接精確計算，不需估計式）
- BatchNorm 固定（eval 模式），只更新權重
- 類別平均取樣（WeightedRandomSampler），避免 nv 主導獎勵

獎勵（--reward）：
  binary   : 答對 1，答錯 0                          → 消融 B
  clinical : 答對 1 + 臨床代價矩陣（三分類）          → 消融 D（本研究方法）
  barata   : Barata et al. 2023 專家獎勵表（7 類，見 barata_table.py；2026-11-25 新增）

測試集評估方式與 Baseline A 完全相同（greedy＝argmax），使用最後一個 epoch 的模型。

用法（在專案根目錄 eldersimg/ 執行）：
    python scripts/train_cnn_grpo.py --reward binary   --name binary
    python scripts/train_cnn_grpo.py --reward clinical --name clinical
"""
import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cnn import (CLINICAL_REWARD, DX_ORDER, GROUP_OF, GROUPS, SPLIT_DIR,  # noqa: E402
                       HamDataset, compute_metrics, eval_tf, load_cache,
                       plot_confusion, predict, train_tf)

ROOT = Path(__file__).resolve().parents[1]


def reward_matrix(mode):
    """R[真實類別, 預測類別]，7x7"""
    K = len(DX_ORDER)
    R = np.eye(K)
    if mode == "barata":
        from barata_table import barata
        return torch.tensor(barata(), dtype=torch.float32)
    if mode == "clinical":
        g = [GROUPS.index(GROUP_OF[d]) for d in DX_ORDER]
        R = R + CLINICAL_REWARD[np.ix_(g, g)]
    return torch.tensor(R, dtype=torch.float32)


def build_model():
    m = models.mobilenet_v2()
    m.classifier[1] = nn.Linear(m.last_channel, len(DX_ORDER))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reward", choices=["binary", "clinical", "barata"], required=True)
    ap.add_argument("--init", default="checkpoints/baseline_a_best.pt")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default=None)
    ap.add_argument("--train_csv", default="train.csv", help="data/splits/ 底下的 GRPO 訓練檔名")
    ap.add_argument("--cache_tag", default="", help="前處理快取：空白=原始、cc、hair、both")
    args = ap.parse_args()
    name = args.name or args.reward

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    out_dir = ROOT / "outputs" / "cnn_grpo" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ROOT / "checkpoints" / f"cnn_grpo_{name}.pt"

    dfs = {s: pd.read_csv(SPLIT_DIR / f"{s}.csv") for s in ["val", "test"]}
    dfs["train"] = pd.read_csv(SPLIT_DIR / args.train_csv)
    print(f"GRPO 訓練資料：{args.train_csv}（{len(dfs['train'])} 張），初始權重：{args.init}")
    arr, index = load_cache(pd.concat(dfs.values(), ignore_index=True), args.cache_tag)

    counts = np.bincount(dfs["train"]["label"], minlength=len(DX_ORDER))
    w = 1.0 / counts[dfs["train"]["label"].to_numpy()]
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(w), replacement=True)
    train_loader = DataLoader(HamDataset(dfs["train"], arr, index, train_tf), batch_size=args.bs,
                              sampler=sampler, num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(HamDataset(dfs["val"], arr, index, eval_tf), batch_size=128,
                            num_workers=args.workers, pin_memory=True)
    test_loader = DataLoader(HamDataset(dfs["test"], arr, index, eval_tf), batch_size=128,
                             num_workers=args.workers, pin_memory=True)

    state = torch.load(ROOT / args.init, map_location=device)
    policy, ref = build_model().to(device), build_model().to(device)
    policy.load_state_dict(state)
    ref.load_state_dict(state)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    policy.eval()  # BatchNorm 統計量固定

    R = reward_matrix(args.reward).to(device)
    print(f"獎勵矩陣（{args.reward}，列=真實、欄=預測，順序 {DX_ORDER}）：\n{R.cpu().numpy()}")
    optim = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.0)

    def val_eval(ep):
        probs, ys = predict(policy, val_loader, device)
        m = compute_metrics(ys, probs.argmax(1))
        print(f"[VAL ep {ep}] bal_acc {m['balanced_accuracy']:.4f} | 惡性敏感度 {m['malignant_sensitivity']:.4f} | "
              f"漏判成良性 {m['malignant_missed_as_benign']:.4f} | 臨床獎勵 {m['mean_clinical_reward']:.4f} | "
              f"mel {m['sensitivity']['mel']:.3f} bcc {m['sensitivity']['bcc']:.3f}")
        return m

    history = [{"epoch": 0, "val": val_eval(0)}]
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        rs, kls, accs = [], [], []
        for x, y in tqdm(train_loader, desc=f"Epoch {ep}/{args.epochs}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = policy(x)
            logp = torch.log_softmax(logits.float() / args.temperature, 1)
            with torch.no_grad():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ref_logits = ref(x)
                ref_logp = torch.log_softmax(ref_logits.float() / args.temperature, 1)
                a = torch.multinomial(logp.exp(), args.G, replacement=True)          # (N, G)
                r = R[y.unsqueeze(1).expand_as(a), a]                                 # (N, G)
                adv = (r - r.mean(1, keepdim=True)) / (r.std(1, unbiased=False, keepdim=True) + 1e-4)
            pg = -(adv * logp.gather(1, a)).mean()
            kl = (logp.exp() * (logp - ref_logp)).sum(1).mean()
            loss = pg + args.beta * kl
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optim.step()
            rs.append(r.mean().item())
            kls.append(kl.item())
            accs.append((a == y.unsqueeze(1)).float().mean().item())
        m = val_eval(ep)
        history.append({"epoch": ep, "train_reward": float(np.mean(rs)), "train_kl": float(np.mean(kls)),
                        "train_sample_acc": float(np.mean(accs)), "val": m})
        print(f"Epoch {ep} | 平均獎勵 {np.mean(rs):+.4f} | KL {np.mean(kls):.4f} | 取樣答對 {np.mean(accs):.3f} | "
              f"{time.time() - t0:.0f}s")
    torch.save(policy.state_dict(), ckpt_path)

    # ---- 測試（最後一個 epoch）----
    probs, ys = predict(policy, test_loader, device)
    preds = probs.argmax(1)
    test_df = dfs["test"].copy()
    test_df["pred"] = [DX_ORDER[p] for p in preds]
    for k, dx in enumerate(DX_ORDER):
        test_df[f"prob_{dx}"] = probs[:, k]
    test_df.to_csv(out_dir / "test_predictions.csv", index=False)
    eld = test_df["elderly"].to_numpy() == 1
    results = {
        "config": vars(args),
        "train_minutes": round((time.time() - t0) / 60, 1),
        "test": compute_metrics(ys, preds),
        "test_elderly_65plus": compute_metrics(ys[eld], preds[eld]),
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_confusion(results["test"]["confusion_7"], DX_ORDER, out_dir / "confusion_7.png", f"CNN-GRPO {name} (7 classes)")
    plot_confusion(results["test"]["confusion_3"], GROUPS, out_dir / "confusion_3.png", f"CNN-GRPO {name} (3 groups)")

    t, e = results["test"], results["test_elderly_65plus"]
    print(f"\n=========== CNN-GRPO（{name}）測試結果 ===========")
    print(f"Accuracy           {t['accuracy']:.4f}")
    print(f"Balanced accuracy  {t['balanced_accuracy']:.4f}")
    print(f"Macro-F1           {t['macro_f1']:.4f}")
    print("各類別敏感度       " + "  ".join(f"{k}={v:.3f}" for k, v in t["sensitivity"].items()))
    print(f"惡性敏感度         {t['malignant_sensitivity']:.4f}")
    print(f"惡性漏判成良性     {t['malignant_missed_as_benign']:.4f}")
    print(f"平均臨床獎勵       {t['mean_clinical_reward']:.4f}")
    print(f"--- 65 歲以上子群（n={e['n']}）---")
    print(f"Balanced accuracy  {e['balanced_accuracy']:.4f} | 惡性敏感度 {e['malignant_sensitivity']:.4f} | "
          f"漏判成良性 {e['malignant_missed_as_benign']:.4f} | 臨床獎勵 {e['mean_clinical_reward']:.4f}")
    print(f"\n結果已存到 {out_dir}")


if __name__ == "__main__":
    main()
