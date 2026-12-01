"""
路線 2 ①：VLM 監督式微調（SFT，LoRA）

- 模型：Qwen2.5-VL-3B-Instruct
- 資料：train_sl.csv，每類最多 --per_class 張（類別平均）
- 輸入：與 vlm_zeroshot.py 相同的 prompt；--cc 時影像先做 Shades of Gray 色彩恆常化
- 目標輸出（模板）：
    <think>The dermoscopic image is most consistent with {英文診斷}.</think>
    <answer>{選項字母}</answer>
  限制：沒有醫師撰寫的推理文字，<think> 只是固定模板，用來教會格式與判讀
- loss 只計算回答部分（prompt 與影像 token 的 label 設為 -100）
- LoRA 只套在語言模型層（與 train_grpo.py 相同），視覺編碼器凍結
- 權重存到 checkpoints/vlm/<name>/

- --target_csv（B，§10.17）：改用每張影像各自的推理文字當目標（data/reason/reason_targets.csv 的 target 欄位），
  只保留有推理文字的影像；不加此選項時行為與原本相同

用法（在專案根目錄 eldersimg/ 執行）：
    python scripts/train_sft.py --train_csv train_sl.csv --cc --name sft_cc
    python scripts/train_sft.py --train_csv train_sl.csv --cc --target_csv data/reason/reason_targets.csv --name sft_reason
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
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import shades_of_gray  # noqa: E402
from train_cnn import DX_ORDER  # noqa: E402
from train_grpo import LORA_TARGET  # noqa: E402
from vlm_zeroshot import LETTERS, OPTIONS, PROMPT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_img(path, size, cc):
    img = Image.open(ROOT / path).convert("RGB")
    if cc:
        img = Image.fromarray(shades_of_gray(np.asarray(img)))
    return img.resize((size, size), Image.BICUBIC)


def target_text(dx):
    k = DX_ORDER.index(dx)
    return f"<think>The dermoscopic image is most consistent with {OPTIONS[k]}.</think>\n<answer>{LETTERS[k]}</answer>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--train_csv", default="train_sl.csv")
    ap.add_argument("--per_class", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8, help="梯度累積步數（每次 1 張）")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--img_size", type=int, default=448)
    ap.add_argument("--cc", action="store_true", help="色彩恆常化")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default="sft")
    ap.add_argument("--target_csv", default=None, help="自訂目標文字（image_id, target）；B 的推理文字")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    out_dir = ROOT / "outputs" / "vlm_sft" / args.name
    ckpt_dir = ROOT / "checkpoints" / "vlm" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    df = pd.read_csv(ROOT / "data" / "splits" / args.train_csv)
    if args.target_csv:
        tg = pd.read_csv(ROOT / args.target_csv)[["image_id", "target"]]
        n0 = len(df)
        df = df.merge(tg, on="image_id", how="inner")
        print(f"使用自訂目標文字 {args.target_csv}：{len(df)}/{n0} 張有目標")
    data = pd.concat([g.sample(min(len(g), args.per_class), random_state=args.seed)
                      for _, g in df.groupby("dx")], ignore_index=True)
    print(f"SFT 資料（{args.train_csv}）：{len(data)} 張", data["dx"].value_counts().to_dict())

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
        target_modules=LORA_TARGET, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total_updates = args.epochs * (len(data) // args.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda u: min(1.0, (u + 1) / 20) * max(0.0, 1 - u / max(1, total_updates)))

    user_msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt_text = processor.apply_chat_template(user_msg, tokenize=False, add_generation_prompt=True)

    log_f = open(out_dir / "log.jsonl", "w", encoding="utf-8")
    model.train()
    t0, step, upd, run = time.time(), 0, 0, []
    for ep in range(1, args.epochs + 1):
        order = data.sample(frac=1, random_state=args.seed + ep).reset_index(drop=True)
        optim.zero_grad(set_to_none=True)
        for _, r in order.iterrows():
            img = load_img(r["path"], args.img_size, args.cc)
            full_msg = user_msg + [{"role": "assistant", "content": [{"type": "text", "text": r["target"] if args.target_csv else target_text(r["dx"])}]}]
            full_text = processor.apply_chat_template(full_msg, tokenize=False, add_generation_prompt=False)
            P = processor(text=[prompt_text], images=[img], return_tensors="pt")["input_ids"].shape[1]
            inputs = processor(text=[full_text], images=[img], return_tensors="pt").to(device)
            labels = inputs["input_ids"].clone()
            labels[:, :P] = -100
            loss = model(**inputs, labels=labels, use_cache=False).loss / args.accum
            loss.backward()
            run.append(loss.item() * args.accum)
            step += 1
            if step % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optim.step()
                sched.step()
                optim.zero_grad(set_to_none=True)
                upd += 1
                if upd % 10 == 0:
                    rec = {"epoch": ep, "update": upd, "loss": float(np.mean(run)), "lr": sched.get_last_lr()[0],
                           "minutes": round((time.time() - t0) / 60, 1)}
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    print(f"ep {ep} | update {upd}/{total_updates} | loss {rec['loss']:.4f} | "
                          f"lr {rec['lr']:.2e} | {rec['minutes']} 分")
                    run = []
        model.save_pretrained(ckpt_dir)
        print(f"epoch {ep} 完成，已存 {ckpt_dir}")
    print(f"SFT 完成，共 {(time.time() - t0) / 60:.1f} 分鐘")


if __name__ == "__main__":
    main()
