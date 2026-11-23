"""
VLM 零樣本（zero-shot）測試：模型沒經過任何訓練，直接看皮膚鏡影像回答

- 從驗證集每類最多抽 N 張（預設 30）
- 7 選 1（A–G），要求格式 <think>...</think><answer>X</answer>
- 統計：格式正確率、可解析率、7 類準確率、balanced accuracy、惡性敏感度、預測分布
- 無法解析答案的回應視為預測「nv（良性）」，這是最保守（對漏判最不利）的處理

用法（在專案根目錄 eldersimg/ 執行）：
    python scripts/vlm_zeroshot.py
    python scripts/vlm_zeroshot.py --model Qwen/Qwen2-VL-2B-Instruct --per_class 30 --bs 8
"""
import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cnn import DX_ORDER, compute_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LETTERS = "ABCDEFG"
OPTIONS = [
    "melanoma",
    "basal cell carcinoma",
    "actinic keratosis / intraepithelial carcinoma",
    "melanocytic nevus",
    "benign keratosis",
    "dermatofibroma",
    "vascular lesion",
]  # 順序與 DX_ORDER 相同：mel, bcc, akiec, nv, bkl, df, vasc

PROMPT = (
    "You are a dermatology assistant. Look at this dermoscopic image of a skin lesion "
    "and choose the most likely diagnosis.\n"
    + "\n".join(f"{l}. {o}" for l, o in zip(LETTERS, OPTIONS))
    + "\nFirst describe the key visual features and your reasoning inside <think> </think>, "
    "then give only the option letter inside <answer> </answer>."
)

STRICT_RE = re.compile(r"<think>.*?</think>\s*<answer>\s*([A-G])\s*</answer>", re.S)
ANSWER_RE = re.compile(r"<answer>\s*([A-G])", re.S)


def parse(text):
    m = STRICT_RE.search(text)
    if m:
        return m.group(1), True
    m = ANSWER_RE.search(text)
    if m:
        return m.group(1), False
    return None, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--per_class", type=int, default=30)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--img_size", type=int, default=448)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tag = args.model.split("/")[-1]
    out_dir = ROOT / "outputs" / "vlm_zeroshot" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    val = pd.read_csv(ROOT / "data" / "splits" / "val.csv")
    sample = pd.concat(
        [g.sample(min(len(g), args.per_class), random_state=args.seed) for _, g in val.groupby("dx")],
        ignore_index=True)
    print(f"抽樣 {len(sample)} 張：", sample["dx"].value_counts().to_dict())

    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.eval()

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    records = []
    t0 = time.time()
    for i in tqdm(range(0, len(sample), args.bs), desc="推論"):
        rows = sample.iloc[i:i + args.bs]
        imgs = [Image.open(ROOT / p).convert("RGB").resize((args.img_size, args.img_size), Image.BICUBIC)
                for p in rows["path"]]
        inputs = processor(text=[chat_text] * len(imgs), images=imgs, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        texts = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for (_, r), txt in zip(rows.iterrows(), texts):
            letter, strict = parse(txt)
            records.append({
                "image_id": r["image_id"], "dx": r["dx"], "label": int(r["label"]),
                "elderly": int(r["elderly"]), "response": txt,
                "answer_letter": letter, "format_ok": strict,
                "pred": DX_ORDER[LETTERS.index(letter)] if letter else None,
            })
    minutes = (time.time() - t0) / 60

    df = pd.DataFrame(records)
    df.to_json(out_dir / "responses.jsonl", orient="records", lines=True, force_ascii=False)

    parsed = df["pred"].notna()
    y_true = df["label"].to_numpy()
    y_pred = df["pred"].fillna("nv").map(DX_ORDER.index).to_numpy()  # 無法解析 → 視為 nv
    m = compute_metrics(y_true, y_pred)
    results = {
        "model": args.model, "n": len(df), "minutes": round(minutes, 1), "config": vars(args),
        "format_ok_rate": float(df["format_ok"].mean()),
        "parsable_rate": float(parsed.mean()),
        "pred_distribution": Counter(df["pred"].fillna("UNPARSED")).most_common(),
        "metrics_unparsed_as_nv": m,
        "prompt": PROMPT,
    }
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=========== VLM 零樣本結果：{args.model} ===========")
    print(f"樣本數             {len(df)}（{minutes:.1f} 分鐘）")
    print(f"格式完全正確率     {results['format_ok_rate']:.3f}")
    print(f"可解析答案率       {results['parsable_rate']:.3f}")
    print(f"預測分布           {results['pred_distribution']}")
    print(f"7 類準確率         {m['accuracy']:.4f}（隨機猜約 0.143）")
    print(f"Balanced accuracy  {m['balanced_accuracy']:.4f}")
    print("各類別敏感度       " + "  ".join(f"{k}={v:.2f}" for k, v in m["sensitivity"].items()))
    print(f"惡性敏感度         {m['malignant_sensitivity']:.4f}")
    print(f"平均臨床獎勵       {m['mean_clinical_reward']:.4f}")
    print("\n--- 回應範例（前 3 筆）---")
    for r in records[:3]:
        print(f"[{r['dx']}] {r['response'][:400]}\n")
    print(f"結果已存到 {out_dir}")


if __name__ == "__main__":
    main()
