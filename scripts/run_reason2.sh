#!/usr/bin/env bash
# B2（§10.18）：修正 B 的三個問題
#   ① 推理文字不加結論句（--style plain），避免理由主導答案
#   ② GRPO 理由分數改為依偏高比例加權（--reason_score balanced），一律說「一般」只得 0.5
#   ③ GRPO 穩定化：每步 4 張、lr 1e-5、250 步、驗證 140 張（每類 20），保留驗證 bal_acc 最佳的權重（--save_best）
# 用法（在專案根目錄 eldersimg/ 執行，GPU 約 1.5–2 小時）：
#   bash scripts/run_reason2.sh
set -u
cd "$(dirname "$0")/.."
OUT="outputs/reason"
mkdir -p "$OUT"

python scripts/make_reason_data.py --style plain 2>&1 | tee "$OUT/make_data_plain.txt"

if [ ! -f checkpoints/vlm/sft_reason2/adapter_model.safetensors ]; then
  python scripts/train_sft.py --train_csv train_sl.csv --cc --target_csv data/reason/reason_targets_plain.csv \
      --name sft_reason2 2>&1 | tee "$OUT/sft2.txt"
fi
python scripts/eval_vlm.py --adapter checkpoints/vlm/sft_reason2 --cc --name sft_reason2 2>&1 | tee "$OUT/eval_sft2.txt"

python scripts/train_grpo.py --reward barata_reason --reason_score balanced --reason_w 1.0 \
    --reason_csv data/reason/reason_targets_plain.csv --adapter checkpoints/vlm/sft_reason2 \
    --train_csv train_rl.csv --cc --steps 250 --batch 4 --lr 1e-5 --eval_every 50 --eval_per_class 20 \
    --save_best --name r2_reason2 2>&1 | tee "$OUT/grpo_r2_reason2.txt"
python scripts/eval_vlm.py --base_adapter checkpoints/vlm/sft_reason2 --adapter checkpoints/grpo/r2_reason2 --cc \
    --name r2_reason2 2>&1 | tee "$OUT/eval_r2_reason2.txt"

python scripts/eval_reasoning.py 2>&1 | tee "$OUT/faithfulness.txt"

python - <<'PY'
import json
from pathlib import Path
rows = [("VLM SFT（固定模板）", "sft_cc"), ("VLM SFT＋GRPO binary", "r2_binary"),
        ("VLM SFT＋GRPO clinical", "r2_clinical"), ("VLM SFT 推理文字（B）", "sft_reason"),
        ("VLM SFT 推理＋GRPO barata_reason（B）", "r2_reason"),
        ("同上，理由權重 0.5", "r2_reason_w05"), ("同上，理由權重 2.0", "r2_reason_w2"),
        ("VLM SFT 推理・無結論句（B2）", "sft_reason2"), ("VLM SFT 推理＋GRPO 平衡理由獎勵（B2）", "r2_reason2")]
keys = [("balanced_accuracy", "Balanced acc"), ("malignant_sensitivity", "惡性敏感度"),
        ("malignant_missed_as_benign", "漏判成良性"), ("over_referral", "良性判惡性"), ("mean_clinical_reward", "臨床獎勵")]
def get(m, k):
    if k == "over_referral":
        c = m["confusion_3"][2]
        return c[0] / sum(c)
    return m[k]
out = []
for part, title in [("test", "測試集整體（n = 1,502）"), ("test_elderly_65plus", "65 歲以上子群（n = 400）")]:
    out += [f"### {title}\n", "| 設定 | 格式正確率 | " + " | ".join(n for _, n in keys) + " |", "|---" * (len(keys) + 2) + "|"]
    for name, d in rows:
        f = Path(f"outputs/vlm_eval/{d}/metrics.json")
        if not f.exists():
            continue
        m = json.load(open(f, encoding="utf-8"))
        out.append(f"| {name} | {m['format_ok_rate']:.3f} | " + " | ".join(f"{get(m[part], k):.3f}" for k, _ in keys) + " |")
    out.append("")
text = "## B／B2：VLM 判讀能力（色彩恆常化，seed 42）\n\n" + "\n".join(out)
Path("outputs/reason/summary.md").write_text(text, encoding="utf-8")
print("\n" + text)
PY
