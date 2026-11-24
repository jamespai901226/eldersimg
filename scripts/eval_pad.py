"""
跨域測試：把在 HAM10000（皮膚鏡）上訓練好的模型，直接拿到 PAD-UFES-20（手機臨床照片）上評估，不重新訓練。

PAD-UFES-20：Pacheco et al., Data in Brief 2020；https://data.mendeley.com/datasets/zr7vgbcyr2/1
解壓縮後放在 data/pad_ufes/（metadata.csv + images/ 底下的 png，子資料夾不限）。

類別對應（PAD → HAM10000）：
  MEL→mel、BCC→bcc、ACK→akiec、NEV→nv、SEK→bkl；SCC 無對應類別，只在三分類層級算「惡性」。
三分類：惡性（MEL、BCC、SCC）、癌前（ACK）、良性（NEV、SEK）。

評估的模型（每種 5 個 seed，各自 argmax 與期望代價決策）：
  無前處理（v2）：Baseline A、GRPO binary、GRPO clinical
  色彩恆常化（v2_cc）：Baseline A、GRPO binary、GRPO clinical、GRPO clinical（穩定化）
同時用相同的三分類指標重算 HAM10000 測試集結果，作為對照。

輸出：outputs/pad_ufes/summary.md、summary.json、per_seed.csv
用法：python scripts/eval_pad.py   （第一次執行會建立 data/cache/pad_256{,_cc}.npy）
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_decision import clinical_matrix  # noqa: E402
from preprocess import shades_of_gray  # noqa: E402
from train_cnn import CACHE_DIR, CACHE_SIZE, CLINICAL_REWARD, DX_ORDER, GROUP_OF, GROUPS, eval_tf  # noqa: E402
from train_cnn_grpo import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAD_TO_DX = {"MEL": "mel", "BCC": "bcc", "ACK": "akiec", "NEV": "nv", "SEK": "bkl", "SCC": None}
PAD_GROUP = {"MEL": 0, "BCC": 0, "SCC": 0, "ACK": 1, "NEV": 2, "SEK": 2}

# (前處理標籤, 前綴, 模型名稱, HAM 權重檔樣板, HAM 測試預測資料夾樣板)
MODELS = [
    ("none", "v2", "Baseline A", "checkpoints/v2_A_s{s}.pt", "outputs/v2/A_s{s}"),
    ("none", "v2", "GRPO binary", "checkpoints/cnn_grpo_v2_binary_s{s}.pt", "outputs/cnn_grpo/v2_binary_s{s}"),
    ("none", "v2", "GRPO clinical", "checkpoints/cnn_grpo_v2_clinical_s{s}.pt", "outputs/cnn_grpo/v2_clinical_s{s}"),
    ("cc", "v2_cc", "Baseline A", "checkpoints/v2_cc_A_s{s}.pt", "outputs/v2_cc/A_s{s}"),
    ("cc", "v2_cc", "GRPO binary", "checkpoints/cnn_grpo_v2_cc_binary_s{s}.pt", "outputs/cnn_grpo/v2_cc_binary_s{s}"),
    ("cc", "v2_cc", "GRPO clinical", "checkpoints/cnn_grpo_v2_cc_clinical_s{s}.pt", "outputs/cnn_grpo/v2_cc_clinical_s{s}"),
    ("cc", "v2_cc", "GRPO clinical（穩定化）", "checkpoints/cnn_grpo_v2_cc_stab_clinical_s{s}.pt", "outputs/cnn_grpo/v2_cc_stab_clinical_s{s}"),
]
METRICS = [("miss", "漏判成良性"), ("over", "良性判惡性"), ("mal_sens", "惡性敏感度"),
           ("bal3", "三分類 balanced acc"), ("reward", "平均臨床獎勵")]


def load_meta(pad_dir):
    meta = pd.read_csv(pad_dir / "metadata.csv")
    files = {p.name: p for p in pad_dir.rglob("*.png")}
    meta["path"] = meta["img_id"].map(lambda x: files.get(x))
    missing = meta["path"].isna().sum()
    print(f"metadata {len(meta)} 筆，找到影像 {len(meta) - missing} 張，缺少 {missing} 張")
    meta = meta[meta["path"].notna()].reset_index(drop=True)
    meta["group"] = meta["diagnostic"].map(PAD_GROUP)
    meta["elderly"] = (meta["age"] >= 65).astype(int)
    return meta


def _load(args):
    path, cc = args
    img = np.asarray(Image.open(path).convert("RGB"))
    if cc:
        img = shades_of_gray(img)
    return np.asarray(Image.fromarray(img).resize((CACHE_SIZE, CACHE_SIZE), Image.BICUBIC))


def load_cache(meta, tag):
    npy = CACHE_DIR / f"pad_{CACHE_SIZE}{'_' + tag if tag else ''}.npy"
    ids_csv = npy.with_name(npy.stem + "_ids.csv")
    if npy.exists() and ids_csv.exists() and pd.read_csv(ids_csv)["img_id"].tolist() == meta["img_id"].tolist():
        print(f"讀取快取 {npy}")
        return np.load(npy)
    with Pool(8) as pool:
        imgs = list(tqdm(pool.imap(_load, [(str(p), tag == "cc") for p in meta["path"]], chunksize=8),
                         total=len(meta), desc=f"建立 PAD 快取（{tag or '原始'}）"))
    arr = np.stack(imgs)
    np.save(npy, arr)
    meta[["img_id"]].to_csv(ids_csv, index=False)
    return arr


@torch.no_grad()
def predict_probs(ckpt, x_u8, device):
    model = build_model()
    model.load_state_dict(torch.load(ROOT / ckpt, map_location=device))
    model.to(device).eval()
    out = []
    for (xb,) in DataLoader(TensorDataset(x_u8), batch_size=128):
        xb = eval_tf(xb.permute(0, 3, 1, 2)).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            out.append(torch.softmax(model(xb).float(), 1).cpu())
    return torch.cat(out).numpy()


G7 = np.array([GROUPS.index(GROUP_OF[d]) for d in DX_ORDER])


def group_metrics(g_true, pred7):
    gp = G7[pred7]
    mal, ben = g_true == 0, g_true == 2
    recalls = [(gp[g_true == k] == k).mean() for k in range(3) if (g_true == k).any()]
    return {
        "n": int(len(g_true)), "n_malignant": int(mal.sum()),
        "miss": float((gp[mal] == 2).mean()), "over": float((gp[ben] == 0).mean()),
        "mal_sens": float((gp[mal] == 0).mean()), "bal3": float(np.mean(recalls)),
        "reward": float(CLINICAL_REWARD[g_true, gp].mean()),
    }


def evaluate(probs, g_true, elderly, R):
    out = {}
    for rule, pred in [("argmax", probs.argmax(1)), ("decision", (probs @ R).argmax(1))]:
        out[rule] = {"all": group_metrics(g_true, pred), "elderly": group_metrics(g_true[elderly], pred[elderly])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pad_dir", default="data/pad_ufes")
    ap.add_argument("--seeds", default="1 2 3 4 5")
    ap.add_argument("--out", default="outputs/pad_ufes")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    R = clinical_matrix()

    meta = load_meta(ROOT / args.pad_dir)
    g_true = meta["group"].to_numpy()
    eld = meta["elderly"].to_numpy() == 1
    print("診斷分布：", meta["diagnostic"].value_counts().to_dict())
    print(f"65 歲以上：{eld.sum()} 張（惡性 {(g_true[eld] == 0).sum()}）")
    caches = {"none": torch.from_numpy(load_cache(meta, "")), "cc": torch.from_numpy(load_cache(meta, "cc"))}

    rows, pad_preds = [], meta[["img_id", "patient_id", "diagnostic", "age", "elderly", "group"]].copy()
    for prep, pfx, name, ckpt_t, ham_t in MODELS:
        for s in seeds:
            ckpt = ckpt_t.format(s=s)
            if not (ROOT / ckpt).exists():
                print(f"略過（找不到 {ckpt}）")
                continue
            probs = predict_probs(ckpt, caches[prep], device)
            pad_preds[f"{pfx}|{name}|s{s}|argmax"] = [DX_ORDER[i] for i in probs.argmax(1)]
            res = {"PAD-UFES-20": evaluate(probs, g_true, eld, R)}
            ham_csv = ROOT / ham_t.format(s=s) / "test_predictions.csv"
            if ham_csv.exists():
                h = pd.read_csv(ham_csv)
                hp = h[[f"prob_{d}" for d in DX_ORDER]].to_numpy()
                hg = np.array([GROUPS.index(GROUP_OF[d]) for d in h["dx"]])
                res["HAM10000"] = evaluate(hp, hg, h["elderly"].to_numpy() == 1, R)
            for ds, r in res.items():
                for rule, parts in r.items():
                    for part, m in parts.items():
                        rows.append({"dataset": ds, "prep": prep, "model": name, "seed": s,
                                     "rule": rule, "subset": part, **m})
            print(f"完成 {pfx} {name} seed {s}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_seed.csv", index=False)
    pad_preds.to_csv(out / "pad_predictions_argmax.csv", index=False)
    keys = ["dataset", "prep", "model", "rule", "subset"]
    agg = df.groupby(keys, sort=False)[[k for k, _ in METRICS]].agg(["mean", "std"])
    (out / "summary.json").write_text(json.dumps(
        {"|".join(k): {m: [float(agg.loc[k, (m, "mean")]), float(agg.loc[k, (m, "std")])] for m, _ in METRICS}
         for k in agg.index}, indent=2, ensure_ascii=False), encoding="utf-8")

    rule_zh = {"argmax": "argmax", "decision": "期望代價決策"}
    lines = ["# 跨域測試：HAM10000 → PAD-UFES-20（不重新訓練）", "",
             f"PAD-UFES-20：{len(meta)} 張；惡性 {(g_true == 0).sum()}、癌前 {(g_true == 1).sum()}、良性 {(g_true == 2).sum()}；"
             f"65 歲以上 {eld.sum()} 張（惡性 {(g_true[eld] == 0).sum()}）。數值為 {len(seeds)} 個 seed 的平均 ± 標準差。", "",
             "指標皆為三分類層級（惡性／癌前／良性）；HAM10000 欄位為同一模型在 HAM10000 測試集上以相同定義重算的對照。", ""]
    for subset, zh in [("all", "整體"), ("elderly", "65 歲以上")]:
        lines += [f"## {zh}", "", "| 前處理 | 模型 | 規則 | " + " | ".join(f"{n}（PAD）| {n}（HAM）" for _, n in METRICS) + " |",
                  "|" + "---|" * (3 + 2 * len(METRICS))]
        for prep, _, name, _, _ in MODELS:
            for rule in ["argmax", "decision"]:
                cells = []
                for m, _ in METRICS:
                    for ds in ["PAD-UFES-20", "HAM10000"]:
                        k = (ds, prep, name, rule, subset)
                        cells.append(f"{agg.loc[k, (m, 'mean')]:.3f} ± {agg.loc[k, (m, 'std')]:.3f}" if k in agg.index else "—")
                lines.append(f"| {'無' if prep == 'none' else '色彩恆常化'} | {name} | {rule_zh[rule]} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
