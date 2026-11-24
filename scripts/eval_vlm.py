"""
路線 2 ③：在完整測試集（或驗證集）上評估 VLM

- 載入順序：基底模型 →（選用）--base_adapter 合併 →（選用）--adapter 合併
  例：SFT 模型      --adapter checkpoints/vlm/sft_cc
      SFT+GRPO 模型 --base_adapter checkpoints/vlm/sft_cc --adapter checkpoints/grpo/r2_clinical
- greedy 解碼；無法解析答案的回應視為 nv（對漏判最不利的保守處理）
- 指標與路線 1 相同（compute_metrics），另含高齡子群、格式正確率
- 輸出 outputs/vlm_eval/<name>/metrics.json、predictions.csv（含完整回應）

用法：
    python scripts/eval_vlm.py --adapter checkpoints/vlm/sft_cc --cc --name sft_cc
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cnn import DX_ORDER, compute_metrics  # noqa: E402
from train_sft import load_img  # noqa: E402
from vlm_zeroshot import LETTERS, PROMPT, parse  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--base_adapter", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--cc", action="store_true")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--img_size", type=int, default=448)
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0, help="只評估前 N 張（測試用）")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    out_dir = ROOT / "outputs" / "vlm_eval" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "splits" / f"{args.split}.csv")
    if args.limit:
        df = df.head(args.limit)

    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    for ad in [args.base_adapter, args.adapter]:
        if ad:
            print(f"合併 LoRA：{ad}")
            model = PeftModel.from_pretrained(model, str(ROOT / ad)).merge_and_unload()
    model.eval()

    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    chat_text = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

    recs, t0 = [], time.time()
    for i in tqdm(range(0, len(df), args.bs), desc=f"評估 {args.name}"):
        rows = df.iloc[i:i + args.bs]
        imgs = [load_img(p, args.img_size, args.cc) for p in rows["path"]]
        inputs = processor(text=[chat_text] * len(imgs), images=imgs, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        texts = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for (_, r), t in zip(rows.iterrows(), texts):
            letter, strict = parse(t)
            recs.append({"image_id": r["image_id"], "dx": r["dx"], "label": int(r["label"]),
                         "elderly": int(r["elderly"]), "pred": DX_ORDER[LETTERS.index(letter)] if letter else None,
                         "format_ok": strict, "response": t})
    e = pd.DataFrame(recs)
    e.to_csv(out_dir / "predictions.csv", index=False)
    y = e["label"].to_numpy()
    p = e["pred"].fillna("nv").map(DX_ORDER.index).to_numpy()
    eld = e["elderly"].to_numpy() == 1
    res = {"config": vars(args), "minutes": round((time.time() - t0) / 60, 1),
           "format_ok_rate": float(e["format_ok"].mean()), "parsable_rate": float(e["pred"].notna().mean()),
           "pred_distribution": e["pred"].fillna("UNPARSED").value_counts().to_dict(),
           "test": compute_metrics(y, p), "test_elderly_65plus": compute_metrics(y[eld], p[eld])}
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    t, el = res["test"], res["test_elderly_65plus"]

    def f(x):  # 某些子集沒有惡性病例時，指標為 None
        return "—" if x is None else f"{x:.4f}"
    print(f"\n=========== VLM 評估：{args.name}（{args.split}，n={len(e)}，{res['minutes']} 分）===========")
    print(f"格式正確率 {res['format_ok_rate']:.3f} | 可解析率 {res['parsable_rate']:.3f}")
    print(f"預測分布 {res['pred_distribution']}")
    print(f"Balanced accuracy  {f(t['balanced_accuracy'])} | Macro-F1 {f(t['macro_f1'])}")
    print("各類別敏感度       " + "  ".join(f"{k}={v:.3f}" for k, v in t["sensitivity"].items()))
    print(f"惡性敏感度 {f(t['malignant_sensitivity'])} | 漏判成良性 {f(t['malignant_missed_as_benign'])} | "
          f"臨床獎勵 {f(t['mean_clinical_reward'])}")
    print(f"--- 65 歲以上（n={el['n']}）bal_acc {f(el['balanced_accuracy'])} | 惡性敏感度 "
          f"{f(el['malignant_sensitivity'])} | 漏判成良性 {f(el['malignant_missed_as_benign'])} | "
          f"臨床獎勵 {f(el['mean_clinical_reward'])}")
    print("\n回應範例：", e["response"].iloc[0][:300])


if __name__ == "__main__":
    main()
