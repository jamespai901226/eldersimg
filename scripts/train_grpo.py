"""
GRPO 訓練（自行實作，LoRA）：Qwen2.5-VL-3B 皮膚鏡 7 類診斷

每一步：
  1. 依「類別平均」從訓練集抽 B 張影像
  2. 每張影像取樣 G 個回答（temperature 1.0）
  3. 計算每個回答的獎勵 r
  4. 組內標準化優勢值 A = (r - mean) / (std + 1e-4)
  5. loss = mean_token[ -A * ratio + beta * KL(policy || ref) ]，ratio 在 on-policy 下為 1（只留梯度）
     KL 使用 k3 估計式：exp(ref - logp) - (ref - logp) - 1；ref = 關閉 LoRA 的原模型
  6. 只更新 LoRA 參數（僅語言模型層，視覺編碼器凍結）

獎勵（--reward）：
  binary   : 格式 0.5 + 類別答對 1                          → Baseline B
  clinical : 格式 0.5 + 類別答對 1 + 臨床代價矩陣（三分類）  → 本研究方法
             無法解析答案時，臨床項給該真實類別的最低分（視同漏判）
  barata_reason（B，§10.17）：格式 0.5 ＋ Barata 專家表 / 5（−1～+1）＋ reason_w × 理由正確度
             理由正確度 = <think> 中 5 項 ABCD 特徵的描述等級與該影像實際算出的等級相符的比例（0～1，
             沒提到的項目算錯）；特徵等級來自 data/reason/reason_targets.csv（make_reason_data.py）
             無法解析答案時，診斷項給該真實類別的最低分
             --reason_score balanced（B2，§10.18）：每項特徵依訓練集偏高比例 p 加權——實際偏高且說對得 0.5/p，
             實際一般且說對得 0.5/(1−p)，5 項平均；一律說「一般」或亂猜的期望值都是 0.5，完全說對的期望值為 1
--save_best：每次驗證另存 step_N 權重，主資料夾只保留驗證集 balanced accuracy 最高者（記錄於 best.json）

用法（在專案根目錄 eldersimg/ 執行）：
    python scripts/train_grpo.py --reward binary   --steps 200 --name pilot_binary
    python scripts/train_grpo.py --reward clinical --steps 200 --name pilot_clinical
    python scripts/train_grpo.py --reward barata_reason --adapter checkpoints/vlm/sft_reason \
        --train_csv train_rl.csv --cc --steps 300 --name r2_reason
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
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cnn import CLINICAL_REWARD, DX_ORDER, GROUP_OF, GROUPS, compute_metrics  # noqa: E402
from vlm_zeroshot import LETTERS, PROMPT, parse  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FORMAT_W, CLASS_W = 0.5, 1.0
LORA_TARGET = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
CC = {"on": False}
REASON = {"w": 1.0, "R": None, "mode": "acc", "p_high": None}  # barata_reason 用：理由權重、Barata 矩陣（main() 中設定）
LV_PREFIX = "lv_"


def reason_score(text, lv, mode="acc"):
    """lv：{key: 0/1} 實際等級 → (分數, 提到的項目數)
    mode="acc"：相符比例；mode="balanced"：依偏高比例加權（見檔頭說明）"""
    import abcd_text as T
    said = T.parse_levels(text)
    mentioned = sum(1 for k in T.REASON_KEYS if said[k] is not None)
    if mode == "balanced":
        ph = REASON["p_high"]
        sc = [(0.5 / (ph[k] if lv[k] == 1 else 1 - ph[k])) if said[k] == lv[k] else 0.0 for k in T.REASON_KEYS]
        return sum(sc) / len(T.REASON_KEYS), mentioned
    hit = sum(1 for k in T.REASON_KEYS if said[k] is not None and said[k] == lv[k])
    return hit / len(T.REASON_KEYS), mentioned  # --cc 時在 main() 中設為 True：影像先做 Shades of Gray 色彩恆常化


# ---------------- 獎勵 ----------------
def reward_fn(text, dx, mode, lv=None):
    letter, strict = parse(text)
    pred = DX_ORDER[LETTERS.index(letter)] if letter else None
    if mode == "barata_reason":
        R, i = REASON["R"], DX_ORDER.index(dx)
        diag = R[i].min() if pred is None else R[i, DX_ORDER.index(pred)]
        r = (FORMAT_W if strict else 0.0) + float(diag) / 5.0
        if lv is not None:
            r += REASON["w"] * reason_score(text, lv, REASON["mode"])[0]
        return float(r), pred, strict
    r = (FORMAT_W if strict else 0.0) + (CLASS_W if pred == dx else 0.0)
    if mode == "clinical":
        gt = GROUPS.index(GROUP_OF[dx])
        if pred is None:
            r += float(CLINICAL_REWARD[gt].min())
        else:
            r += float(CLINICAL_REWARD[gt, GROUPS.index(GROUP_OF[pred])])
    return float(r), pred, strict


# ---------------- 工具 ----------------
def load_img(path, size):
    img = Image.open(ROOT / path).convert("RGB")
    if CC["on"]:
        from preprocess import shades_of_gray
        img = Image.fromarray(shades_of_gray(np.asarray(img)))
    return img.resize((size, size), Image.BICUBIC)


@torch.no_grad()
def generate(model, inputs, max_new, sample, temperature=1.0):
    kw = dict(max_new_tokens=max_new, do_sample=sample, repetition_penalty=1.0, use_cache=True)
    if sample:
        kw.update(temperature=temperature, top_p=1.0, top_k=0)
    out = model.generate(**inputs, **kw)
    return out[:, inputs["input_ids"].shape[1]:]


def completion_mask(comp, eos_ids):
    is_eos = torch.zeros_like(comp, dtype=torch.bool)
    for e in eos_ids:
        is_eos |= comp == e
    L = comp.shape[1]
    first = torch.where(is_eos.any(1), is_eos.float().argmax(1),
                        torch.full((comp.shape[0],), L, device=comp.device))
    idx = torch.arange(L, device=comp.device).unsqueeze(0)
    return (idx <= first.unsqueeze(1)).long()  # 含第一個結束符號


def token_logps(model, inputs, comp, mask):
    C = comp.shape[1]
    ids = torch.cat([inputs["input_ids"], comp], 1)
    att = torch.cat([inputs["attention_mask"], mask], 1)
    extra = {}
    for k, v in inputs.items():
        if k in ("input_ids", "attention_mask"):
            continue
        # 每個 token 一個值的欄位（例如文字／影像 token 類型），補上回答長度的 0（回答都是文字）
        if torch.is_tensor(v) and v.dim() == 2 and v.shape[0] == ids.shape[0] \
                and v.shape[1] == inputs["input_ids"].shape[1]:
            v = torch.cat([v, torch.zeros_like(comp, dtype=v.dtype)], 1)
        extra[k] = v
    try:
        out = model(input_ids=ids, attention_mask=att, use_cache=False, logits_to_keep=C + 1, **extra)
    except TypeError:
        out = model(input_ids=ids, attention_mask=att, use_cache=False, **extra)
    logits = out.logits[:, -(C + 1):-1].float()
    return torch.log_softmax(logits, -1).gather(-1, comp.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def evaluate(model, processor, chat_text, df, args, device):
    model.eval()
    recs = []
    for i in range(0, len(df), 8):
        rows = df.iloc[i:i + 8]
        imgs = [load_img(p, args.img_size) for p in rows["path"]]
        inputs = processor(text=[chat_text] * len(imgs), images=imgs, return_tensors="pt", padding=True).to(device)
        comp = generate(model, inputs, args.max_new_tokens, sample=False)
        texts = processor.batch_decode(comp, skip_special_tokens=True)
        for (_, r), t in zip(rows.iterrows(), texts):
            rb, pred, strict = reward_fn(t, r["dx"], "binary")
            rc, _, _ = reward_fn(t, r["dx"], "clinical")
            rec = {"dx": r["dx"], "label": int(r["label"]), "pred": pred, "format_ok": strict,
                   "r_binary": rb, "r_clinical": rc, "text": t}
            if f"{LV_PREFIX}asym" in r.index and pd.notna(r[f"{LV_PREFIX}asym"]):
                import abcd_text as T
                rec["reason_acc"], rec["reason_mentioned"] = reason_score(
                    t, {k: int(r[LV_PREFIX + k]) for k in T.REASON_KEYS})
            recs.append(rec)
    e = pd.DataFrame(recs)
    y_pred = e["pred"].fillna("nv").map(DX_ORDER.index).to_numpy()
    m = compute_metrics(e["label"].to_numpy(), y_pred)
    return {
        "format_ok_rate": float(e["format_ok"].mean()),
        "parsable_rate": float(e["pred"].notna().mean()),
        "pred_distribution": e["pred"].fillna("UNPARSED").value_counts().to_dict(),
        "balanced_accuracy": m["balanced_accuracy"],
        "accuracy": m["accuracy"],
        "malignant_sensitivity": m["malignant_sensitivity"],
        "malignant_missed_as_benign": m["malignant_missed_as_benign"],
        "mean_clinical_reward_matrix": m["mean_clinical_reward"],
        "mean_r_binary": float(e["r_binary"].mean()),
        "mean_r_clinical": float(e["r_clinical"].mean()),
        "sensitivity": m["sensitivity"],
        "reason_acc": float(e["reason_acc"].mean()) if "reason_acc" in e else None,
        "reason_mentioned": float(e["reason_mentioned"].mean()) if "reason_mentioned" in e else None,
        "example": recs[0]["text"],
    }


# ---------------- 主程式 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--reward", choices=["binary", "clinical", "barata_reason"], required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=2, help="每步影像數 B")
    ap.add_argument("--G", type=int, default=4, help="每張影像取樣回答數")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--img_size", type=int, default=448)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--eval_per_class", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default=None)
    ap.add_argument("--train_csv", default="train.csv", help="data/splits/ 底下的 GRPO 訓練檔名")
    ap.add_argument("--adapter", default=None,
                    help="SFT 的 LoRA 權重；會先合併進基底模型，再加一組新的 LoRA 做 GRPO（參考模型 = SFT 模型）")
    ap.add_argument("--cc", action="store_true", help="色彩恆常化")
    ap.add_argument("--reason_w", type=float, default=1.0, help="barata_reason：理由正確度的權重")
    ap.add_argument("--reason_csv", default="data/reason/reason_targets.csv")
    ap.add_argument("--reason_eval_csv", default="data/reason/reason_levels_eval.csv")
    ap.add_argument("--reason_score", choices=["acc", "balanced"], default="acc")
    ap.add_argument("--save_best", action="store_true", help="主資料夾只保留驗證集 balanced accuracy 最高的權重")
    args = ap.parse_args()
    CC["on"] = args.cc
    if args.reward == "barata_reason":
        from barata_table import barata
        REASON["R"], REASON["w"], REASON["mode"] = barata(), args.reason_w, args.reason_score
    name = args.name or f"{args.reward}_{args.steps}"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"

    out_dir = ROOT / "outputs" / "grpo" / name
    ckpt_dir = ROOT / "checkpoints" / "grpo" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    log_f = open(out_dir / "log.jsonl", "a", encoding="utf-8")
    eval_f = open(out_dir / "eval.jsonl", "a", encoding="utf-8")
    sample_f = open(out_dir / "samples.jsonl", "a", encoding="utf-8")

    # 資料
    train = pd.read_csv(ROOT / "data" / "splits" / args.train_csv)
    lv_cols = None
    if args.reward == "barata_reason":
        import abcd_text as T
        lv_cols = [LV_PREFIX + k for k in T.REASON_KEYS]
        lv = pd.read_csv(ROOT / args.reason_csv)[["image_id"] + lv_cols]
        REASON["p_high"] = {c[len(LV_PREFIX):]: float(lv[c].mean()) for c in lv_cols}
        print("理由計分：", args.reason_score, "；訓練集偏高比例", {k: round(v, 3) for k, v in REASON["p_high"].items()})
        n0 = len(train)
        train = train.merge(lv, on="image_id", how="inner")
        print(f"有 ABCD 特徵等級的訓練影像：{len(train)}/{n0}，理由權重 {args.reason_w}")
    print(f"GRPO 訓練資料：{args.train_csv}（{len(train)} 張），色彩恆常化：{args.cc}")
    by_dx = {dx: g.reset_index(drop=True) for dx, g in train.groupby("dx")}
    val = pd.read_csv(ROOT / "data" / "splits" / "val.csv")
    val_sub = pd.concat([g.sample(min(len(g), args.eval_per_class), random_state=0)
                         for _, g in val.groupby("dx")], ignore_index=True)
    if (ROOT / args.reason_eval_csv).exists():
        import abcd_text as T
        lv_e = pd.read_csv(ROOT / args.reason_eval_csv)[["image_id"] + [LV_PREFIX + k for k in T.REASON_KEYS]]
        val_sub = val_sub.merge(lv_e, on="image_id", how="left")
    print(f"驗證子集 {len(val_sub)} 張")

    # 模型
    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa")
    if args.adapter:
        print(f"合併 SFT LoRA：{args.adapter}（之後關閉 GRPO LoRA 即為 SFT 模型，作為 KL 參考）")
        model = PeftModel.from_pretrained(model, str(ROOT / args.adapter)).merge_and_unload()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
        target_modules=LORA_TARGET, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    eos = model.generation_config.eos_token_id
    eos_ids = eos if isinstance(eos, list) else [eos]
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def run_eval(step):
        t = time.time()
        ev = evaluate(model, processor, chat_text, val_sub, args, device)
        ev.update(step=step, minutes=round((time.time() - t) / 60, 2))
        eval_f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        eval_f.flush()
        print(f"[EVAL step {step}] bal_acc {ev['balanced_accuracy']:.3f} | 格式 {ev['format_ok_rate']:.2f} | "
              f"惡性敏感度 {ev['malignant_sensitivity']:.3f} | 漏判成良性 {ev['malignant_missed_as_benign']:.3f} | "
              f"臨床獎勵 {ev['mean_clinical_reward_matrix']:.3f} | "
              + (f"理由正確度 {ev['reason_acc']:.3f}（提到 {ev['reason_mentioned']:.1f}/5 項）| "
                 if ev.get("reason_acc") is not None else "")
              + f"預測 {ev['pred_distribution']}")
        return ev

    best = {"step": None, "balanced_accuracy": -1.0}
    run_eval(0)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        ts = time.time()
        torch.cuda.reset_peak_memory_stats()
        optim.zero_grad(set_to_none=True)
        stats = {"r": [], "fmt": [], "acc": [], "len": [], "kl": [], "loss": 0.0, "skipped": 0, "reason": []}
        for b in range(args.batch):
            dx = random.choice(DX_ORDER)
            row = by_dx[dx].iloc[random.randrange(len(by_dx[dx]))]
            img = load_img(row["path"], args.img_size)
            inputs = processor(text=[chat_text] * args.G, images=[img] * args.G,
                               return_tensors="pt", padding=True).to(device)

            model.eval()
            comp = generate(model, inputs, args.max_new_tokens, sample=True, temperature=args.temperature)
            mask = completion_mask(comp, eos_ids)
            texts = processor.batch_decode(comp, skip_special_tokens=True)
            row_lv = {c[len(LV_PREFIX):]: int(row[c]) for c in lv_cols} if lv_cols else None
            res = [reward_fn(t, dx, args.reward, row_lv) for t in texts]
            if row_lv is not None:
                stats["reason"] += [reason_score(t, row_lv, REASON["mode"])[0] for t in texts]
            r = torch.tensor([x[0] for x in res], device=device)
            stats["r"] += r.tolist()
            stats["fmt"] += [float(x[2]) for x in res]
            stats["acc"] += [float(x[1] == dx) for x in res]
            stats["len"] += mask.sum(1).tolist()

            if step % 25 == 0 and b == 0:
                sample_f.write(json.dumps({"step": step, "dx": dx, "rewards": r.tolist(), "texts": texts},
                                          ensure_ascii=False) + "\n")
                sample_f.flush()

            std = r.std(unbiased=False)
            if std < 1e-6:  # 組內獎勵全部相同 → 優勢值為 0，沒有學習訊號
                stats["skipped"] += 1
                continue
            adv = (r - r.mean()) / (std + 1e-4)

            model.train()
            with torch.no_grad(), model.disable_adapter():
                ref = token_logps(model, inputs, comp, mask)
            logps = token_logps(model, inputs, comp, mask)
            kl = torch.exp(ref - logps) - (ref - logps) - 1
            per_tok = -torch.exp(logps - logps.detach()) * adv.unsqueeze(1) + args.beta * kl
            m = mask.float()
            loss = ((per_tok * m).sum(1) / m.sum(1).clamp(min=1)).mean() / args.batch
            loss.backward()
            stats["loss"] += loss.item()
            stats["kl"].append(((kl * m).sum() / m.sum()).item())
            del logps, ref, kl, per_tok, loss

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()

        rec = {
            "step": step,
            "reward_mean": float(np.mean(stats["r"])),
            "format_rate": float(np.mean(stats["fmt"])),
            "sample_acc": float(np.mean(stats["acc"])),
            "completion_len": float(np.mean(stats["len"])),
            "kl": float(np.mean(stats["kl"])) if stats["kl"] else None,
            "loss": stats["loss"],
            "skipped_groups": stats["skipped"],
            "reason_acc": float(np.mean(stats["reason"])) if stats["reason"] else None,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "sec": round(time.time() - ts, 1),
        }
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if step % 5 == 0 or step == 1:
            kl_s = f"{rec['kl']:.4f}" if rec["kl"] is not None else "-"
            print(f"step {step:4d} | reward {rec['reward_mean']:+.3f} | 格式 {rec['format_rate']:.2f} | "
                  f"取樣答對 {rec['sample_acc']:.2f} | "
                  + (f"理由 {rec['reason_acc']:.2f} | " if rec["reason_acc"] is not None else "")
                  + f"長度 {rec['completion_len']:.0f} | KL {kl_s} | "
                  f"略過 {rec['skipped_groups']}/{args.batch} | VRAM {rec['peak_vram_gb']}GB | "
                  f"{rec['sec']}s/步 | 累計 {(time.time() - t0) / 60:.1f} 分")

        if step % args.eval_every == 0 or step == args.steps:
            ev = run_eval(step)
            if args.save_best:
                model.save_pretrained(ckpt_dir / f"step_{step}")
                if ev["balanced_accuracy"] > best["balanced_accuracy"]:
                    best = {"step": step, "balanced_accuracy": ev["balanced_accuracy"],
                            "reason_acc": ev.get("reason_acc"),
                            "malignant_sensitivity": ev["malignant_sensitivity"]}
                    model.save_pretrained(ckpt_dir)
                    (out_dir / "best.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
                    print(f"  ↑ 目前最佳（驗證 bal_acc {best['balanced_accuracy']:.3f}），已存到 {ckpt_dir}")
            else:
                model.save_pretrained(ckpt_dir)

    if args.save_best:
        print(f"最佳步數 {best['step']}（驗證 bal_acc {best['balanced_accuracy']:.3f}）")
    print(f"\n完成，共 {(time.time() - t0) / 60:.1f} 分鐘。紀錄：{out_dir}　LoRA 權重：{ckpt_dir}")


if __name__ == "__main__":
    main()
