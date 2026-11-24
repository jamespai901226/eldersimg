"""
PAD-UFES-20 領域調適：用少量手機照片微調 HAM10000 模型

資料切分（依病人，同一病人不會同時出現在訓練與測試）：
  StratifiedGroupKFold（5 折，依 diagnostic 分層、patient_id 分組，seed 42）：
  第 0 折 → 測試、第 1 折 → 驗證、其餘 → 訓練（約 60／20／20）。寫到 data/splits/pad_{train,val,test}.csv。

類別：PAD 的 6 類 [mel, bcc, scc, akiec, nv, bkl]（三分類：惡性 mel/bcc/scc、癌前 akiec、良性 nv/bkl）。

比較的設定（前處理：無、色彩恆常化；各 5 seeds）：
  zeroshot ：HAM10000 Baseline A 直接預測（7 類，同 10.10），不訓練
  ham_ft   ：從 HAM10000 Baseline A 權重微調；分類層改 6 類，mel/bcc/akiec/nv/bkl 沿用 HAM 對應列，scc 以 bcc 列初始化
  imagenet ：只用 ImageNet 預訓練、直接在 PAD 訓練集上訓練（不使用 HAM10000）
訓練：加權 CE、AdamW、cosine、20 epochs（ham_ft lr 1e-4，imagenet lr 3e-4）、以驗證集 6 類 balanced acc 選最佳 epoch。
評估（PAD 測試集，整體與 65 歲以上）：argmax、期望代價決策（漏判懲罰 −2、−5）、
  溫度校正（T 在 PAD 驗證集擬合）＋期望代價決策（−2、−5）。zeroshot 只做 argmax 與未校正決策。
輸出：outputs/pad_finetune/summary.md、summary.json、per_seed.csv；權重 checkpoints/pad_ft_<prep>_<init>_s<seed>.pt
用法：python scripts/pad_finetune.py
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import apply, fit, logits_of  # noqa: E402
from eval_pad import group_metrics, load_meta  # noqa: E402
from eval_pad import load_cache as load_pad_cache  # noqa: E402
from penalty_sweep import matrix as matrix7  # noqa: E402
from train_cnn import CLINICAL_REWARD, DX_ORDER, eval_tf, train_tf  # noqa: E402
from train_cnn_grpo import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"
PAD6 = ["mel", "bcc", "scc", "akiec", "nv", "bkl"]
PAD_DIAG = {"MEL": "mel", "BCC": "bcc", "SCC": "scc", "ACK": "akiec", "NEV": "nv", "SEK": "bkl"}
G6 = np.array([0, 0, 0, 1, 2, 2])
PENALTIES = [-2, -5]


def matrix6(pen):
    C = CLINICAL_REWARD.copy()
    C[0, 2] = pen
    return np.eye(6) + C[np.ix_(G6, G6)]


def make_split(meta, seed=42):
    files = {s: SPLIT_DIR / f"pad_{s}.csv" for s in ["train", "val", "test"]}
    if all(f.exists() for f in files.values()):
        return {s: pd.read_csv(f)["img_id"].tolist() for s, f in files.items()}
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = [te for _, te in sgkf.split(meta, meta["diagnostic"], meta["patient_id"])]
    idx = {"test": folds[0], "val": folds[1], "train": np.concatenate(folds[2:])}
    out = {}
    for s, ii in idx.items():
        meta.iloc[ii][["img_id", "patient_id", "diagnostic", "age", "elderly", "group"]].to_csv(files[s], index=False)
        out[s] = meta.iloc[ii]["img_id"].tolist()
    return out


class PadDataset(Dataset):
    def __init__(self, arr, rows, labels, tf):
        self.arr, self.rows, self.labels, self.tf = arr, rows, labels, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.tf(torch.from_numpy(self.arr[self.rows[i]]).permute(2, 0, 1)), int(self.labels[i])


def init_model(init, prep, seed, device):
    if init == "ham_ft":
        ham = build_model()
        ham.load_state_dict(torch.load(ROOT / f"checkpoints/{'v2' if prep == 'none' else 'v2_cc'}_A_s{seed}.pt",
                                       map_location="cpu"))
        old = ham.classifier[1]
        new = nn.Linear(ham.last_channel, 6)
        src = [DX_ORDER.index(d if d != "scc" else "bcc") for d in PAD6]
        with torch.no_grad():
            new.weight.copy_(old.weight[src])
            new.bias.copy_(old.bias[src])
        ham.classifier[1] = new
        return ham.to(device)
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)
    m.classifier[1] = nn.Linear(m.last_channel, 6)
    return m.to(device)


def train_one(init, prep, seed, data, epochs, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = init_model(init, prep, seed, device)
    y_tr = data["y"]["train"]
    counts = np.bincount(y_tr, minlength=6)
    w = torch.tensor(counts.sum() / (6 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    lr = 1e-4 if init == "ham_ft" else 3e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr = DataLoader(PadDataset(data["arr"], data["rows"]["train"], y_tr, train_tf), batch_size=64,
                    shuffle=True, num_workers=4, drop_last=True)
    ckpt = ROOT / "checkpoints" / f"pad_ft_{prep}_{init}_s{seed}.pt"
    best, t0 = -1.0, time.time()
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
        model.eval()
        pv = logits_of(model, data["loader"]["val"], device).argmax(1).numpy()
        ba = balanced_accuracy_score(data["y"]["val"], pv)
        if ba > best:
            best, best_ep = ba, ep
            torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    print(f"  {prep} {init} seed {seed}：最佳 epoch {best_ep}，val 6 類 bal acc {best:.3f}，{time.time() - t0:.0f}s")
    return model, best, best_ep


def evaluate(probs, R_of, g_true, y6, eld, n_cls):
    """回傳各規則在整體／高齡的指標；y6 為 6 類標籤（n_cls=7 的 zeroshot 不算 bal6）"""
    out = {}
    G = G6 if n_cls == 6 else np.array([0, 0, 1, 2, 2, 2, 2])
    rules = {"argmax": probs.argmax(1)}
    for pen in PENALTIES:
        rules[f"decision{pen}"] = (probs @ R_of(pen)).argmax(1)
    for rule, pred in rules.items():
        for subset, m in [("all", np.ones_like(eld)), ("elderly", eld)]:
            r = group_metrics(g_true[m], pred[m]) if n_cls == 7 else _gm6(g_true[m], pred[m])
            if n_cls == 6:
                r["bal6"] = float(balanced_accuracy_score(y6[m], pred[m]))
            out[(rule, subset)] = r
    return out


def _gm6(g_true, pred6):
    """與 eval_pad.group_metrics 相同定義，但預測為 6 類"""
    gp = G6[pred6]
    mal, ben = g_true == 0, g_true == 2
    recalls = [(gp[g_true == k] == k).mean() for k in range(3) if (g_true == k).any()]
    return {"n": int(len(g_true)), "n_malignant": int(mal.sum()), "miss": float((gp[mal] == 2).mean()),
            "over": float((gp[ben] == 0).mean()), "mal_sens": float((gp[mal] == 0).mean()),
            "bal3": float(np.mean(recalls)), "reward": float(CLINICAL_REWARD[g_true, gp].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1 2 3 4 5")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--pad_dir", default="data/pad_ufes")
    ap.add_argument("--out", default="outputs/pad_finetune")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    meta = load_meta(ROOT / args.pad_dir)
    meta["y6"] = meta["diagnostic"].map(lambda d: PAD6.index(PAD_DIAG[d]))
    split = make_split(meta)
    pos = {iid: i for i, iid in enumerate(meta["img_id"])}
    rows = {s: np.array([pos[i] for i in ids]) for s, ids in split.items()}
    for s in ["train", "val", "test"]:
        sub = meta.iloc[rows[s]]
        print(f"{s}：{len(sub)} 張、{sub['patient_id'].nunique()} 位病人；{sub['diagnostic'].value_counts().to_dict()}；"
              f"65 歲以上 {int(sub['elderly'].sum())}")
    assert not (set(meta.iloc[rows["train"]]["patient_id"]) & set(meta.iloc[rows["test"]]["patient_id"]))

    te = meta.iloc[rows["test"]]
    g_te, y6_te, eld_te = te["group"].to_numpy(), te["y6"].to_numpy(), te["elderly"].to_numpy() == 1
    records = []

    def add(prep, setting, calib, s, res, extra=None):
        for (rule, subset), m in res.items():
            records.append({"prep": prep, "setting": setting, "calib": calib, "seed": s,
                            "rule": rule, "subset": subset, **m, **(extra or {})})

    for prep in ["none", "cc"]:
        arr = load_pad_cache(meta, "" if prep == "none" else "cc")
        data = {"arr": arr, "rows": rows, "y": {s: meta.iloc[rows[s]]["y6"].to_numpy() for s in rows}}
        data["loader"] = {s: DataLoader(PadDataset(arr, rows[s], data["y"][s], eval_tf), batch_size=128, num_workers=4)
                          for s in ["val", "test"]}
        for s in seeds:
            # zeroshot：HAM 模型直接預測（7 類）
            ham = build_model()
            ham.load_state_dict(torch.load(ROOT / f"checkpoints/{'v2' if prep == 'none' else 'v2_cc'}_A_s{s}.pt",
                                           map_location=device))
            ham.to(device).eval()
            pz = torch.softmax(logits_of(ham, data["loader"]["test"], device), 1).numpy()
            add(prep, "zeroshot", "raw", s, evaluate(pz, matrix7, g_te, y6_te, eld_te, 7))
            for init in ["ham_ft", "imagenet"]:
                model, vba, bep = train_one(init, prep, s, data, args.epochs, device)
                lv = logits_of(model, data["loader"]["val"], device)
                lt = logits_of(model, data["loader"]["test"], device)
                T, _ = fit(lv, data["y"]["val"], bias=False)
                for calib, TT in [("raw", 1.0), ("T", T)]:
                    pt = apply(lt, TT, np.zeros(6))
                    add(prep, init, calib, s, evaluate(pt, matrix6, g_te, y6_te, eld_te, 6),
                        {"T": TT, "val_bal6": vba, "best_epoch": bep})
            print(f"完成 {prep} seed {s}")

    df = pd.DataFrame(records)
    df.to_csv(out / "per_seed.csv", index=False)
    cols = ["miss", "over", "mal_sens", "bal3", "bal6", "reward"]
    keys = ["subset", "prep", "setting", "calib", "rule"]
    agg = df.groupby(keys, sort=False)[cols].agg(["mean", "std"])
    (out / "summary.json").write_text(json.dumps(
        {"|".join(map(str, k)): {c: [float(agg.loc[k, (c, "mean")]), float(agg.loc[k, (c, "std")])] for c in cols}
         for k in agg.index}, indent=2, ensure_ascii=False), encoding="utf-8")

    def cell(k, c):
        mu, sd = agg.loc[k, (c, "mean")], agg.loc[k, (c, "std")]
        return "—" if pd.isna(mu) else f"{mu:.3f} ± {sd:.3f}"

    zh = {"zeroshot": "HAM 直接預測", "ham_ft": "HAM → PAD 微調", "imagenet": "只用 PAD 訓練"}
    rz = {"argmax": "argmax", "decision-2": "決策（−2）", "decision-5": "決策（−5）"}
    lines = ["# PAD-UFES-20 領域調適（依病人切分；測試集）", "",
             f"測試集 {len(te)} 張（惡性 {(g_te == 0).sum()}、癌前 {(g_te == 1).sum()}、良性 {(g_te == 2).sum()}；"
             f"65 歲以上 {eld_te.sum()}）；{len(seeds)} seeds 平均 ± 標準差。T 在 PAD 驗證集擬合。", ""]
    for subset, szh in [("all", "整體"), ("elderly", "65 歲以上")]:
        lines += [f"## {szh}", "", "| 前處理 | 設定 | 校正 | 規則 | 漏判成良性 | 良性判惡性 | 惡性敏感度 | 三分類 bal. acc | 6 類 bal. acc | 平均臨床獎勵 |",
                  "|" + "---|" * 10]
        for prep in ["none", "cc"]:
            for setting in ["zeroshot", "ham_ft", "imagenet"]:
                for calib in ["raw", "T"]:
                    for rule in ["argmax", "decision-2", "decision-5"]:
                        k = (subset, prep, setting, calib, rule)
                        if k not in agg.index:
                            continue
                        lines.append(f"| {'無' if prep == 'none' else '色彩恆常化'} | {zh[setting]} | {calib} | {rz[rule]} | "
                                     + " | ".join(cell(k, c) for c in cols) + " |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
