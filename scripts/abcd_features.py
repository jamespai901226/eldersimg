"""
ABCD 影像特徵：病灶分割 → 不對稱度、邊界不規則度、顏色、相對大小 → 驗證鑑別力（2026-11-25）

目的：替模型判斷提供「影像上看到了什麼」的具體理由（目標三「可解釋」）。先驗證特徵能否區分惡性與良性，
再由 explain.py 組合成文字理由。不訓練任何模型。

前處理：毛髮去除（preprocess.remove_hair，門檻 15）→ Shades of Gray 色彩恆常化 → 縮到長邊 400 像素
分割：灰階＋高斯模糊 → 排除與影像邊緣相連、明顯比中央暗的區域（皮膚鏡暗角）→ Otsu（病灶較暗）→ 形態學開／閉 → 補洞
      → 選「面積 × 中心權重」最大的區塊（大片碰到邊緣或暗角者降權）；面積占比不在 0.3%–90% 視為分割失敗
特徵：
  A asym      ：依主軸旋正後，左右、上下對摺的不重疊面積比例（|M △ flip(M)| ÷ 2|M|）的平均，0–1
  B border    ：緊緻度 周長² ÷ (4π × 面積)，正圓 = 1
  C n_colors  ：病灶中占 ≥ 5% 像素的典型顏色數（白、紅、淺棕、深棕、藍灰、黑；Lab 門檻為本專題自訂）
    color_std ：病灶內 L*、a*、b* 標準差的平均（連續的顏色變異度）
    blue_black：是否含藍灰或黑色（≥ 5%）
  D diameter  ：病灶長軸 ÷ 影像寬度（無比例尺，只能相對大小）
驗證：HAM10000 驗證集＋測試集、PAD-UFES-20 全部影像；以驗證集良性病灶第 75 百分位數為「偏高」門檻（不碰測試集）；
      測試集 AUC（惡性 vs 良性、mel vs nv）、整體與 65 歲以上；分割成功率
選用 --cam：計算 Grad-CAM（色彩恆常化 Baseline A，5 seeds 平均熱圖，目標 = 預測類別）落在病灶內的比例（需 GPU）
一致性：ABCD 可疑（偏高特徵數 ≥ 2）與模型判斷（5 seeds 平均機率的期望代價決策；惡性 vs 良性，判為癌前者不列入）是否一致，比較各組的惡性比例
輸出：outputs/abcd/（features_ham.csv、features_pad.csv、thresholds.json、validation.md／json、cam_in_lesion.csv）、
      docs/figures/fig12_abcd_validation.png、fig13_abcd_segmentation.png
用法：python scripts/abcd_features.py [--cam] [--workers 8]
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess as pp  # noqa: E402

pp.HAIR["thr"] = 15
ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"
OUT = ROOT / "outputs" / "abcd"
FIG = ROOT / "docs" / "figures"
MAX_SIDE = 400
DX_ORDER = ["mel", "bcc", "akiec", "nv", "bkl", "df", "vasc"]
GROUP = {"mel": 0, "bcc": 0, "akiec": 1, "nv": 2, "bkl": 2, "df": 2, "vasc": 2}
COLORS = ["black", "white", "blue_gray", "red", "dark_brown", "light_brown"]
COLOR_ZH = {"black": "黑", "white": "白", "blue_gray": "藍灰", "red": "紅", "dark_brown": "深棕", "light_brown": "淺棕"}
FEATS = ["asym", "border", "n_colors", "color_std", "diameter"]
FEAT_ZH = {"asym": "A 不對稱度", "border": "B 邊界不規則度", "n_colors": "C 顏色數", "color_std": "C 顏色變異度",
           "diameter": "D 相對大小"}


# ---------------- 影像處理 ----------------
def prepare(img):
    """毛髮去除 → 色彩恆常化 → 長邊 400"""
    hair, _ = pp.remove_hair(img)
    x = pp.shades_of_gray(hair)
    h, w = x.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        x = cv2.resize(x, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return x


def fill_holes(m):
    """補洞：外圍先補一圈 0，從角落灌水，灌不到的背景即為洞（避免病灶碰到角落時整張被填滿）"""
    h, w = m.shape
    ff = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 255)
    return m | cv2.bitwise_not(ff[1:-1, 1:-1])


def segment(x):
    """回傳 (mask uint8 0/255 或 None, 失敗原因)"""
    h, w = x.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    # 皮膚鏡暗角：與影像邊緣相連、明顯比中央暗的區域（膨脹 7 像素去掉邊緣光暈），不列入病灶候選
    center = gray[h // 4:3 * h // 4, w // 4:3 * w // 4]
    dark = (gray < max(35, 0.55 * float(np.median(center)))).astype(np.uint8)
    n, lab = cv2.connectedComponents(dark)
    border_labels = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    vignette = np.isin(lab, list(border_labels)).astype(np.uint8)
    vignette = cv2.dilate(vignette, np.ones((7, 7), np.uint8)) > 0
    valid = ~vignette
    if valid.mean() < 0.3:
        return None, "有效區域太小"
    t, _ = cv2.threshold(gray[valid].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = ((gray <= t) & valid).astype(np.uint8) * 255
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k5)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k9)
    m = fill_holes(m)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None, "找不到病灶"
    diag = np.hypot(h, w)
    edge = np.zeros((h, w), bool)
    edge[:2, :] = edge[-2:, :] = edge[:, :2] = edge[:, -2:] = True
    edge |= cv2.dilate(vignette.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    best, score = 0, -1
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        if area < 0.002 * h * w:
            continue
        d = np.hypot(cen[i][0] - w / 2, cen[i][1] - h / 2) / diag
        sc = area * np.exp(-(d / 0.25) ** 2)
        comp = lab == i
        touch = (comp & edge).sum() / max(np.sqrt(area), 1)  # 碰到影像邊緣或暗角的程度
        if touch > 0.5:
            sc *= 0.35  # 病灶通常位於中央；大片碰到邊緣的多為背景或暗角
        if sc > score:
            best, score = i, sc
    if best == 0:
        return None, "找不到病灶"
    mask = (lab == best).astype(np.uint8) * 255
    frac = mask.mean() / 255
    if frac < 0.003:
        return None, "病灶太小"
    if frac > 0.90:
        return None, "病灶太大（可能超出視野）"
    return mask, ""


def lab_pixels(x, mask):
    lab = cv2.cvtColor(x, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] * 100 / 255
    a = lab[..., 1] - 128
    b = lab[..., 2] - 128
    sel = mask > 0
    return L[sel], a[sel], b[sel]


def color_fracs(L, a, b):
    """自訂 Lab 門檻（依優先順序指派，每個像素至多一種顏色）"""
    out = {}
    left = np.ones_like(L, dtype=bool)
    chroma = np.hypot(a, b)
    rules = [
        ("black", L < 20),
        ("white", (L > 75) & (chroma < 15)),
        ("blue_gray", (L >= 20) & (L < 70) & (b < 0)),
        ("red", (L >= 30) & (a > 25) & (a > b)),
        ("dark_brown", (L >= 20) & (L < 45) & (b >= 5)),
        ("light_brown", (L >= 45) & (L < 75) & (b >= 10)),
    ]
    for name, cond in rules:
        c = cond & left
        out[name] = float(c.mean())
        left &= ~c
    return out


def asymmetry(mask):
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = pts.mean(0)
    cov = np.cov((pts - c).T)
    ev, evec = np.linalg.eigh(cov)
    major = evec[:, 1]
    ang = np.degrees(np.arctan2(major[1], major[0]))
    h, w = mask.shape
    S = int(np.ceil(np.hypot(h, w))) + 4
    canvas = np.zeros((S, S), np.uint8)
    oy, ox = (S - h) // 2, (S - w) // 2
    canvas[oy:oy + h, ox:ox + w] = mask
    M = cv2.getRotationMatrix2D((c[0] + ox, c[1] + oy), ang, 1.0)
    M[0, 2] += S / 2 - (c[0] + ox)
    M[1, 2] += S / 2 - (c[1] + oy)
    r = cv2.warpAffine(canvas, M, (S, S), flags=cv2.INTER_NEAREST) > 0
    area = r.sum()
    a1 = np.logical_xor(r, r[::-1, :]).sum() / (2 * area)
    a2 = np.logical_xor(r, r[:, ::-1]).sum() / (2 * area)
    return float((a1 + a2) / 2), float(4 * np.sqrt(ev[1]))


def features(x, mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    area, per = cv2.contourArea(cnt), cv2.arcLength(cnt, True)
    asym, major = asymmetry(mask)
    L, a, b = lab_pixels(x, mask)
    cf = color_fracs(L, a, b)
    return {"seg_ok": 1, "area_frac": float(mask.mean() / 255), "asym": asym,
            "border": float(per ** 2 / (4 * np.pi * max(area, 1))),
            "n_colors": int(sum(v >= 0.05 for v in cf.values())),
            "color_std": float((L.std() + a.std() + b.std()) / 3),
            "blue_black": int(cf["blue_gray"] >= 0.05 or cf["black"] >= 0.05),
            "diameter": float(major / mask.shape[1]), **{f"c_{k}": v for k, v in cf.items()}}


def analyze_image(img):
    """供 explain.py／demo 使用：RGB uint8 → (處理後影像, mask, 特徵 dict)"""
    x = prepare(img)
    mask, why = segment(x)
    if mask is None:
        return x, None, {"seg_ok": 0, "seg_fail": why}
    return x, mask, features(x, mask)


def _work(path):
    try:
        img = np.asarray(Image.open(path).convert("RGB"))
        _, _, f = analyze_image(img)
    except Exception as e:  # noqa: BLE001
        f = {"seg_ok": 0, "seg_fail": f"錯誤：{e}"}
    return f


def run(paths, workers):
    from tqdm import tqdm
    with Pool(workers) as pool:
        return list(tqdm(pool.imap(_work, paths, chunksize=8), total=len(paths), desc="ABCD"))


# ---------------- 驗證 ----------------
def auc(y, s):
    """Mann–Whitney AUC（y=1 為陽性；s 越大越像陽性）"""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def suspicious_count(df, thr):
    k = np.zeros(len(df), int)
    for f in ["asym", "border", "color_std", "diameter"]:
        k += (df[f] > thr[f]).to_numpy()
    k += ((df["n_colors"] > thr["n_colors"]) | (df["blue_black"] == 1)).to_numpy()
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cam", action="store_true", help="計算 Grad-CAM 落在病灶內的比例（需 GPU）")
    ap.add_argument("--skip_pad", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- HAM10000 驗證集＋測試集 ----
    f_ham = OUT / "features_ham.csv"
    if f_ham.exists():
        ham = pd.read_csv(f_ham)
        print("讀取", f_ham)
    else:
        dfs = [pd.read_csv(SPLIT_DIR / f"{s}.csv") for s in ["val", "test"]]
        ham = pd.concat(dfs, ignore_index=True)
        feats = run([str(ROOT / p) for p in ham["path"]], args.workers)
        ham = pd.concat([ham[["image_id", "path", "dx", "age", "elderly", "split"]], pd.DataFrame(feats)], axis=1)
        ham.to_csv(f_ham, index=False)
    ham["group"] = ham["dx"].map(GROUP)

    # ---- PAD-UFES-20 ----
    pad = None
    if not args.skip_pad and (ROOT / "data/pad_ufes/metadata.csv").exists():
        f_pad = OUT / "features_pad.csv"
        if f_pad.exists():
            pad = pd.read_csv(f_pad)
        else:
            meta = pd.read_csv(ROOT / "data/pad_ufes/metadata.csv")
            files = {p.name: p for p in (ROOT / "data/pad_ufes").rglob("*.png")}
            meta = meta[meta["img_id"].isin(files)].reset_index(drop=True)
            feats = run([str(files[i]) for i in meta["img_id"]], args.workers)
            pad = pd.concat([meta[["img_id", "patient_id", "diagnostic", "age"]], pd.DataFrame(feats)], axis=1)
            pad.to_csv(f_pad, index=False)
        pad["group"] = pad["diagnostic"].map({"MEL": 0, "BCC": 0, "SCC": 0, "ACK": 1, "NEV": 2, "SEK": 2})
        pad["elderly"] = (pad["age"] >= 65).astype(int)

    # ---- 門檻：驗證集良性病灶的第 75 百分位數 ----
    vb = ham[(ham["split"] == "val") & (ham["group"] == 2) & (ham["seg_ok"] == 1)]
    thr = {f: float(np.percentile(vb[f], 75)) for f in FEATS}
    (OUT / "thresholds.json").write_text(json.dumps(thr, indent=2, ensure_ascii=False), encoding="utf-8")

    res = {"thresholds": thr, "seg_success": {}, "auc": {}}
    lines = ["# ABCD 特徵驗證", "", "「偏高」門檻 = HAM10000 **驗證集**良性病灶的第 75 百分位數；AUC 皆在**測試集**計算。", "",
             "## 分割成功率", "", "| 資料 | 子集 | 影像 | 成功率 | 主要失敗原因 |", "|---|---|---|---|---|"]
    sets = [("HAM10000 測試", ham[ham["split"] == "test"])]
    if pad is not None:
        sets.append(("PAD-UFES-20", pad))
    for name, d in sets:
        for sub, m in [("整體", np.ones(len(d), bool)), ("65 歲以上", d["elderly"].to_numpy() == 1)]:
            dd = d[m]
            fails = dd.loc[dd["seg_ok"] == 0, "seg_fail"].value_counts().head(2).to_dict() if "seg_fail" in dd else {}
            res["seg_success"][f"{name}|{sub}"] = float(dd["seg_ok"].mean())
            lines.append(f"| {name} | {sub} | {len(dd)} | {dd['seg_ok'].mean():.3f} | {fails} |")
    lines += ["", "## 門檻（驗證集良性第 75 百分位數）", "", "| 特徵 | 門檻 |", "|---|---|"]
    lines += [f"| {FEAT_ZH[f]} | {thr[f]:.3f} |" for f in FEATS]
    lines += ["", "## AUC（測試集；分割成功的影像）", "",
              "| 資料 | 子集 | 比較 | " + " | ".join(FEAT_ZH[f] for f in FEATS) + " | 含藍灰／黑 | 偏高特徵數 |",
              "|" + "---|" * (len(FEATS) + 5)]
    for name, d in sets:
        d = d[d["seg_ok"] == 1].copy()
        d["k"] = suspicious_count(d, thr)
        for sub, m in [("整體", np.ones(len(d), bool)), ("65 歲以上", d["elderly"].to_numpy() == 1)]:
            dd = d[m]
            comps = [("惡性 vs 良性", dd[dd["group"] != 1], lambda x: (x["group"] == 0).astype(int))]
            if name.startswith("HAM"):
                comps.append(("mel vs nv", dd[dd["dx"].isin(["mel", "nv"])], lambda x: (x["dx"] == "mel").astype(int)))
            else:
                comps.append(("MEL vs NEV", dd[dd["diagnostic"].isin(["MEL", "NEV"])],
                              lambda x: (x["diagnostic"] == "MEL").astype(int)))
            for cname, ds, yf in comps:
                y = yf(ds).to_numpy()
                vals = [auc(y, ds[f]) for f in FEATS] + [auc(y, ds["blue_black"]), auc(y, ds["k"])]
                res["auc"][f"{name}|{sub}|{cname}"] = dict(zip(FEATS + ["blue_black", "k"], vals))
                lines.append(f"| {name} | {sub} | {cname}（n = {len(ds)}） | " + " | ".join(f"{v:.3f}" for v in vals) + " |")

    # ---- 一致性：ABCD 可疑 vs. 模型判斷（HAM 測試集，色彩恆常化 Baseline A，5 seeds 平均機率） ----
    try:
        sys.path.insert(0, str(ROOT / "scripts"))
        from barata_table import ours
        ps = [pd.read_csv(ROOT / f"outputs/v2_cc/A_s{s}/test_predictions.csv") for s in range(1, 6)]
        P = np.mean([p[[f"prob_{d}" for d in DX_ORDER]].to_numpy() for p in ps], 0)
        pm = pd.DataFrame({"image_id": ps[0]["image_id"], "pred_dec": (P @ ours()).argmax(1)})
        te = ham[(ham["split"] == "test") & (ham["seg_ok"] == 1)].merge(pm, on="image_id")
        te["k"] = suspicious_count(te, thr)
        te["abcd_susp"] = (te["k"] >= 2).astype(int)
        te["model_grp"] = te["pred_dec"].map(lambda i: GROUP[DX_ORDER[i]])  # 0 惡性、1 癌前、2 良性
        lines += ["", "## 一致性：ABCD 可疑（偏高特徵數 ≥ 2）× 模型判斷（期望代價決策；判為癌前者不列入）", "",
                  "| 子集 | 模型判斷 | ABCD | 影像數 | 真實惡性比例 | 占全部真實惡性 |", "|---|---|---|---|---|---|"]
        res["consistency"] = {}
        for sub, m in [("整體", np.ones(len(te), bool)), ("65 歲以上", te["elderly"].to_numpy() == 1)]:
            t = te[m]
            n_mal = (t["group"] == 0).sum()
            for mm, mz in [(0, "惡性"), (2, "良性")]:
                for aa, az in [(1, "可疑"), (0, "不可疑")]:
                    g = t[(t["model_grp"] == mm) & (t["abcd_susp"] == aa)]
                    r = float((g["group"] == 0).mean()) if len(g) else float("nan")
                    share = float((g["group"] == 0).sum() / max(n_mal, 1))
                    res["consistency"][f"{sub}|model_{mz}|abcd_{az}"] = {"n": int(len(g)), "mal_rate": r, "mal_share": share}
                    lines.append(f"| {sub} | {mz} | {az} | {len(g)} | {r:.3f} | {share:.3f} |")
    except Exception as e:  # noqa: BLE001
        lines += ["", f"（一致性分析略過：{e}）"]

    # ---- 選用：Grad-CAM 落在病灶內的比例 ----
    if args.cam or (OUT / "cam_in_lesion.csv").exists():
        lines += cam_in_lesion(ham[ham["split"] == "test"], res)

    (OUT / "validation.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "validation.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    figures(ham, pad, thr)


def cam_in_lesion(te, res):
    if (OUT / "cam_in_lesion.csv").exists():  # 已算過則直接讀取
        d = pd.read_csv(OUT / "cam_in_lesion.csv")
        return _cam_summary(d, res)
    import torch
    import torch.nn.functional as F
    from train_cnn import eval_tf
    from train_cnn_grpo import build_model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = []
    for s in range(1, 6):
        m = build_model()
        m.load_state_dict(torch.load(ROOT / f"checkpoints/v2_cc_A_s{s}.pt", map_location=device))
        models.append(m.to(device).eval())
    rows = []
    from tqdm import tqdm
    for r in tqdm(te.itertuples(), total=len(te), desc="Grad-CAM"):
        if not r.seg_ok:
            continue
        img = np.asarray(Image.open(ROOT / r.path).convert("RGB"))
        x, mask, _ = analyze_image(img)
        if mask is None:
            continue
        inp = np.asarray(Image.fromarray(pp.shades_of_gray(img)).resize((256, 256), Image.BICUBIC))
        t = eval_tf(torch.from_numpy(inp).permute(2, 0, 1)).unsqueeze(0).to(device)
        cams, probs = [], []
        for m in models:
            feats = m.features(t)
            logits = m.classifier(torch.flatten(F.adaptive_avg_pool2d(feats, 1), 1))
            c = int(logits.argmax())
            g = torch.autograd.grad(logits[0, c], feats)[0]
            cam = F.relu((g.mean((2, 3), keepdim=True) * feats).sum(1, keepdim=True))
            cams.append(F.interpolate(cam, size=mask.shape, mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy())
            probs.append(torch.softmax(logits.detach(), 1)[0].cpu().numpy())
        cam = np.mean(cams, 0)
        inside = float(cam[mask > 0].sum() / max(cam.sum(), 1e-8))
        pred = int(np.mean(probs, 0).argmax())
        rows.append({"image_id": r.image_id, "dx": r.dx, "elderly": r.elderly, "cam_in": inside,
                     "area_frac": float(mask.mean() / 255), "correct": int(DX_ORDER[pred] == r.dx)})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "cam_in_lesion.csv", index=False)
    return _cam_summary(d, res)


def _cam_summary(d, res):
    res["cam"] = {"mean_in": float(d["cam_in"].mean()), "mean_area": float(d["area_frac"].mean()),
                  "in_correct": float(d.loc[d["correct"] == 1, "cam_in"].mean()),
                  "in_wrong": float(d.loc[d["correct"] == 0, "cam_in"].mean())}
    c = res["cam"]
    return ["", "## Grad-CAM 落在病灶內的比例（HAM 測試集，色彩恆常化 Baseline A，5 seeds 平均熱圖）", "",
            f"- 平均 {c['mean_in']:.3f}（病灶平均只占影像 {c['mean_area']:.3f}，隨機分布時期望值即為此面積比例）",
            f"- 判對 {c['in_correct']:.3f}；判錯 {c['in_wrong']:.3f}（n = {len(d)}）"]


def figures(ham, pad, thr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    te = ham[(ham["split"] == "test") & (ham["seg_ok"] == 1)]
    order = ["mel", "bcc", "akiec", "nv", "bkl", "df", "vasc"]
    col = {"mel": "#c62828", "bcc": "#e57373", "akiec": "#ef6c00", "nv": "#2e7d32", "bkl": "#66bb6a", "df": "#9ccc65", "vasc": "#a5d6a7"}
    names = {"asym": "A: asymmetry", "border": "B: border irregularity", "color_std": "C: color variation",
             "n_colors": "C: number of colors", "diameter": "D: relative size"}
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8))
    for ax, f in zip(axes, ["asym", "border", "n_colors", "color_std", "diameter"]):
        data = [te.loc[te["dx"] == d, f].dropna() for d in order]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
        for p, d in zip(bp["boxes"], order):
            p.set_facecolor(col[d])
            p.set_alpha(0.8)
        ax.axhline(thr[f], color="#5b6168", ls="--", lw=1)
        y = (te["group"] == 0).astype(int)[te["group"] != 1]
        a = auc(y, te.loc[te["group"] != 1, f])
        ax.set_title(f"{names[f]}\nAUC malignant vs benign = {a:.2f}", fontsize=9, loc="left")
        ax.set_xticks(range(1, 8), order, fontsize=8)
        ax.grid(axis="y", color="#e6e8eb")
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    fig.suptitle("ABCD features on HAM10000 test set by class (dashed = 75th percentile of benign lesions in validation set)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig12_abcd_validation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("已輸出", FIG / "fig12_abcd_validation.png")

    # 分割範例：demo 精選範例
    ex = ROOT / "docs/demo_examples/examples.csv"
    if not ex.exists():
        return
    e = pd.read_csv(ex)
    n = len(e)
    cols = 7
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 3.0 * rows))
    for ax, r in zip(axes.ravel(), e.itertuples()):
        img = np.asarray(Image.open(ROOT / "docs/demo_examples" / r.file).convert("RGB"))
        x, mask, f = analyze_image(img)
        vis = x.copy()
        if mask is not None:
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cnts, -1, (0, 255, 255), 2)
            txt = f"A {f['asym']:.2f}  B {f['border']:.2f}\nC {f['n_colors']} colors  D {f['diameter']:.2f}"
        else:
            txt = "segmentation failed"
        ax.imshow(vis)
        ax.set_title(f"{r.code} {r.dx}, {r.age}y", fontsize=8, loc="left")
        ax.set_xlabel(txt, fontsize=7.5)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Lesion segmentation (cyan contour) and ABCD features on demo examples (H = dermoscopy, P = smartphone)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig13_abcd_segmentation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("已輸出", FIG / "fig13_abcd_segmentation.png")


if __name__ == "__main__":
    main()
