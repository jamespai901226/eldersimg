#!/usr/bin/env bash
# B（§10.17）：讓 VLM 寫出可驗證的判斷理由，全部使用色彩恆常化影像、seed 42
#   ① 產生推理文字（ABCD；不需要 GPU，已算過會直接讀快取）
#   ② SFT（目標換成每張影像的推理文字）→ ③ 評估 SFT（測試集 1,502 張）
#   ④ GRPO barata_reason（從 sft_reason 出發，train_rl）→ ⑤ 評估
#   ⑥ 理由忠實度（含舊模型 sft_cc / r2_binary / r2_clinical 對照）
# 用法（在專案根目錄 eldersimg/ 執行）：
#   bash scripts/run_reason.sh
#   GRPO_STEPS=200 REASON_W=1.0 bash scripts/run_reason.sh
#   SWEEP=1 bash scripts/run_reason.sh   # 另外跑理由權重 0.5 與 2.0（每個多約 40 分鐘）
set -u
cd "$(dirname "$0")/.."
GRPO_STEPS="${GRPO_STEPS:-300}"
REASON_W="${REASON_W:-1.0}"
SWEEP="${SWEEP:-0}"
OUT="outputs/reason"
mkdir -p "$OUT"

python scripts/make_reason_data.py --workers 8 2>&1 | tee "$OUT/make_data.txt"

if [ ! -f checkpoints/vlm/sft_reason/adapter_model.safetensors ]; then
  python scripts/train_sft.py --train_csv train_sl.csv --cc --target_csv data/reason/reason_targets.csv \
      --name sft_reason 2>&1 | tee "$OUT/sft.txt"
fi
python scripts/eval_vlm.py --adapter checkpoints/vlm/sft_reason --cc --name sft_reason 2>&1 | tee "$OUT/eval_sft.txt"

run_grpo () {  # $1 = 理由權重, $2 = 名稱
  python scripts/train_grpo.py --reward barata_reason --reason_w "$1" --adapter checkpoints/vlm/sft_reason \
      --train_csv train_rl.csv --cc --steps "$GRPO_STEPS" --name "$2" 2>&1 | tee "$OUT/grpo_$2.txt"
  python scripts/eval_vlm.py --base_adapter checkpoints/vlm/sft_reason --adapter "checkpoints/grpo/$2" --cc \
      --name "$2" 2>&1 | tee "$OUT/eval_$2.txt"
}
run_grpo "$REASON_W" r2_reason
NAMES="sft_cc r2_binary r2_clinical sft_reason r2_reason"
if [ "$SWEEP" = "1" ]; then
  run_grpo 0.5 r2_reason_w05
  run_grpo 2.0 r2_reason_w2
  NAMES="$NAMES r2_reason_w05 r2_reason_w2"
fi

python scripts/eval_reasoning.py --names $NAMES 2>&1 | tee "$OUT/faithfulness.txt"

python - <<'PY'
import json
from pathlib import Path
rows = [("VLM SFT（固定模板）", "sft_cc"), ("VLM SFT＋GRPO binary", "r2_binary"),
        ("VLM SFT＋GRPO clinical", "r2_clinical"), ("VLM SFT 推理文字（B）", "sft_reason"),
        ("VLM SFT 推理＋GRPO barata_reason（B）", "r2_reason"),
        ("同上，理由權重 0.5", "r2_reason_w05"), ("同上，理由權重 2.0", "r2_reason_w2")]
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
text = "## B：VLM 判讀能力（色彩恆常化，seed 42）\n\n" + "\n".join(out)
Path("outputs/reason/summary.md").write_text(text, encoding="utf-8")
print("\n" + text)
PY
