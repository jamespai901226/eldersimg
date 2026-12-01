"""
把「SFT LoRA ＋ GRPO LoRA」接成一組 LoRA（展示介面用，§13 更新 2026-12-02）

背景：GRPO 的 LoRA 是在「已合併 SFT LoRA 的模型」上訓練的。展示介面若要同時提供多個 SFT 出發點
（sft_cc 與 sft_reason2），就不能把某一個 SFT 合併進基底模型。兩組 LoRA 的修改量可以直接相加：
    ΔW = s₁·B₁A₁ + s₂·B₂A₂ = s·[B₁ B₂]·[A₁; A₂]      （s₁ = s₂ = s = lora_alpha / r = 2）
所以把 A 沿 rank 方向疊起來、B 沿 rank 方向並排，得到 rank 32、alpha 64（s 仍為 2）的單一 LoRA，
數學上與「先合併 SFT 再加 GRPO」相同（差異只來自 bf16 合併時的捨入）。

只用 numpy 讀寫 safetensors（F32），不需要 GPU。
輸出 checkpoints/vlm_combined/<名稱>/（adapter_model.safetensors、adapter_config.json）

用法（在專案根目錄 eldersimg/ 執行）：
    python scripts/combine_lora.py              # 產生 binary、clinical、reason2_grpo 三組
    python scripts/combine_lora.py --check      # 需要 GPU：比較「合併做法」與「接起來的 LoRA」在測試影像上的回答
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "checkpoints" / "vlm_combined"
PAIRS = {  # 名稱: (SFT LoRA, GRPO LoRA)
    "binary": ("checkpoints/vlm/sft_cc", "checkpoints/grpo/r2_binary"),
    "clinical": ("checkpoints/vlm/sft_cc", "checkpoints/grpo/r2_clinical"),
    "reason2_grpo": ("checkpoints/vlm/sft_reason2", "checkpoints/grpo/r2_reason2"),
}
DT = {"F32": np.float32, "F16": np.float16}


def read_st(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data = f.read()
    meta = hdr.pop("__metadata__", {})
    out = {}
    for k, v in hdr.items():
        if v["dtype"] not in DT:
            raise ValueError(f"不支援的 dtype {v['dtype']}（{k}）")
        s, e = v["data_offsets"]
        out[k] = np.frombuffer(data[s:e], dtype=DT[v["dtype"]]).reshape(v["shape"])
    return out, meta


def write_st(path, tensors, meta=None):
    hdr, off, blobs = {}, 0, []
    for k in sorted(tensors):
        a = np.ascontiguousarray(tensors[k])
        b = a.tobytes()
        hdr[k] = {"dtype": {np.float32: "F32", np.float16: "F16"}[a.dtype.type], "shape": list(a.shape),
                  "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    if meta:
        hdr["__metadata__"] = meta
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def combine(sft_dir, grpo_dir, out_dir):
    c1 = json.loads((ROOT / sft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    c2 = json.loads((ROOT / grpo_dir / "adapter_config.json").read_text(encoding="utf-8"))
    s1, s2 = c1["lora_alpha"] / c1["r"], c2["lora_alpha"] / c2["r"]
    assert abs(s1 - s2) < 1e-9, f"兩組 LoRA 的縮放不同（{s1} vs {s2}），不能直接疊接"
    assert c1["target_modules"] == c2["target_modules"]
    t1, meta = read_st(ROOT / sft_dir / "adapter_model.safetensors")
    t2, _ = read_st(ROOT / grpo_dir / "adapter_model.safetensors")
    assert set(t1) == set(t2), "兩組 LoRA 的參數名稱不同"
    out = {}
    for k in t1:
        if k.endswith("lora_A.weight"):
            out[k] = np.concatenate([t1[k], t2[k]], axis=0)  # (r1+r2, in)
        elif k.endswith("lora_B.weight"):
            out[k] = np.concatenate([t1[k], t2[k]], axis=1)  # (out, r1+r2)
        else:
            raise ValueError(f"未預期的參數 {k}")
    r = c1["r"] + c2["r"]
    cfg = dict(c1)
    cfg.update(r=r, lora_alpha=s1 * r, lora_dropout=0.0, inference_mode=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_st(out_dir / "adapter_model.safetensors", out, meta)
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out_dir / "SOURCE.txt").write_text(f"{sft_dir} + {grpo_dir}（rank {c1['r']}+{c2['r']}，縮放 {s1}）\n",
                                        encoding="utf-8")
    # 自我檢查：隨機一層，ΔW 是否等於兩組相加
    k = sorted(x for x in t1 if x.endswith("lora_A.weight"))[0]
    kb = k.replace("lora_A", "lora_B")
    d_sum = s1 * t1[kb] @ t1[k] + s2 * t2[kb] @ t2[k]
    d_new = s1 * out[kb] @ out[k]
    return float(np.abs(d_sum - d_new).max())


def check(n):
    """需要 GPU：舊做法（合併 SFT＋GRPO LoRA）vs. 新做法（未合併基底＋接起來的 LoRA）"""
    import sys
    import pandas as pd
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_sft import load_img
    from vlm_zeroshot import PROMPT, parse
    base = "Qwen/Qwen2.5-VL-3B-Instruct"
    proc = AutoProcessor.from_pretrained(base)
    proc.tokenizer.padding_side = "left"
    df = pd.read_csv(ROOT / "data/splits/test.csv").groupby("dx").head(max(1, n // 7)).head(n)
    imgs = [load_img(p, 448, True) for p in df["path"]]
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

    def gen(model):
        outs = []
        for i in range(0, len(imgs), 8):
            inp = proc(text=[text] * len(imgs[i:i + 8]), images=imgs[i:i + 8], return_tensors="pt",
                       padding=True).to("cuda")
            with torch.no_grad():
                o = model.generate(**inp, max_new_tokens=200, do_sample=False)
            outs += proc.batch_decode(o[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs

    def fresh():
        return AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda",
                                                           attn_implementation="sdpa")
    res = {}
    for name, (sft, grpo) in PAIRS.items():
        m = PeftModel.from_pretrained(fresh(), str(ROOT / sft)).merge_and_unload()
        m = PeftModel.from_pretrained(m, str(ROOT / grpo)).merge_and_unload().eval()
        old = gen(m)
        del m
        torch.cuda.empty_cache()
        m = PeftModel.from_pretrained(fresh(), str(OUT / name)).eval()
        new = gen(m)
        del m
        torch.cuda.empty_cache()
        same_ans = np.mean([parse(a)[0] == parse(b)[0] for a, b in zip(old, new)])
        same_txt = np.mean([a.strip() == b.strip() for a, b in zip(old, new)])
        res[name] = {"n": len(old), "same_answer": float(same_ans), "same_text": float(same_txt)}
        print(f"{name}: 答案相同 {same_ans:.2f}、全文相同 {same_txt:.2f}（n = {len(old)}）")
    (OUT / "check.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--n", type=int, default=35)
    args = ap.parse_args()
    for name, (sft, grpo) in PAIRS.items():
        if not (ROOT / grpo / "adapter_model.safetensors").exists():
            print(f"略過 {name}：找不到 {grpo}")
            continue
        err = combine(sft, grpo, OUT / name)
        print(f"{name}: {sft} + {grpo} → {OUT / name}（ΔW 檢查最大誤差 {err:.2e}）")
    if args.check:
        check(args.n)


if __name__ == "__main__":
    main()
