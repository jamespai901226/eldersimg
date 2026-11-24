#!/usr/bin/env bash
# 路線 2：VLM（Qwen2.5-VL-3B）SFT → GRPO，全部使用色彩恆常化影像
#   ① SFT（train_sl，每類最多 200 張）→ ② 評估 SFT（完整測試集）
#   ③ GRPO binary／clinical（train_rl，從 SFT 出發）→ ④ 各自評估
#   ⑤ 彙整為 outputs/route2/summary.md
# 用法（在專案根目錄 eldersimg/ 執行）：
#   bash scripts/run_route2.sh
#   GRPO_STEPS=200 bash scripts/run_route2.sh
set -u
cd "$(dirname "$0")/.."
GRPO_STEPS="${GRPO_STEPS:-300}"
OUT="outputs/route2"
mkdir -p "$OUT"

python scripts/train_sft.py --train_csv train_sl.csv --cc --name sft_cc 2>&1 | tee "$OUT/sft.txt"
python scripts/eval_vlm.py --adapter checkpoints/vlm/sft_cc --cc --name sft_cc 2>&1 | tee "$OUT/eval_sft.txt"

for r in binary clinical; do
  python scripts/train_grpo.py --reward "$r" --adapter checkpoints/vlm/sft_cc --train_csv train_rl.csv --cc \
      --steps "$GRPO_STEPS" --name "r2_$r" 2>&1 | tee "$OUT/grpo_$r.txt"
  python scripts/eval_vlm.py --base_adapter checkpoints/vlm/sft_cc --adapter "checkpoints/grpo/r2_$r" --cc \
      --name "r2_$r" 2>&1 | tee "$OUT/eval_$r.txt"
done

python - <<'PY'
import json
from pathlib import Path
rows = [("VLM SFT", "sft_cc"), ("VLM SFT＋GRPO binary", "r2_binary"), ("VLM SFT＋GRPO clinical", "r2_clinical")]
keys = [("balanced_accuracy", "Balanced acc"), ("macro_f1", "Macro-F1"), ("malignant_sensitivity", "惡性敏感度"),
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
            out.append(f"| {name} | — |" + " — |" * len(keys))
            continue
        m = json.load(open(f, encoding="utf-8"))
        out.append(f"| {name} | {m['format_ok_rate']:.3f} | " + " | ".join(f"{get(m[part], k):.3f}" for k, _ in keys) + " |")
    out.append("")
text = "## 路線 2：VLM SFT → GRPO（色彩恆常化，seed 42）\n\n" + "\n".join(out)
Path("outputs/route2/summary.md").write_text(text, encoding="utf-8")
print("\n" + text)
PY
