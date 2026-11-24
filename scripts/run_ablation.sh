#!/usr/bin/env bash
# 路線 1 消融實驗 v2
#   - train 依病灶切成 train_sl（70%，監督式）與 train_rl（30%，GRPO）
#   - 每個 seed：A（MobileNetV2，train_sl）→ A＋期望代價決策 → B（GRPO binary，train_rl）→ D（GRPO clinical，train_rl）
#   - 最後彙整成 outputs/v2/summary.md
# 用法（在專案根目錄 eldersimg/ 執行）：
#   bash scripts/run_ablation.sh
#   SEEDS="1 2 3 4 5" bash scripts/run_ablation.sh
#   CACHE_TAG=both bash scripts/run_ablation.sh   # 使用前處理快取（cc／hair／both），輸出到 outputs/v2_both/
set -u
cd "$(dirname "$0")/.."
SEEDS="${SEEDS:-1 2 3}"
GRPO_EPOCHS="${GRPO_EPOCHS:-15}"
CACHE_TAG="${CACHE_TAG:-}"
P="v2${CACHE_TAG:+_$CACHE_TAG}"        # 實驗前綴：v2 或 v2_cc／v2_hair／v2_both
OUT="outputs/$P"
mkdir -p "$OUT"
echo "實驗前綴 $P，快取 ${CACHE_TAG:-原始}，seeds: $SEEDS"

python scripts/prepare_data.py --rl_frac 0.3 2>&1 | tee "$OUT/prepare_data.txt"

for s in $SEEDS; do
  python scripts/train_cnn.py --train_csv train_sl.csv --seed "$s" --cache_tag "$CACHE_TAG" \
      --out "$OUT/A_s$s" --ckpt "${P}_A_s$s.pt" 2>&1 | tee "$OUT/A_s$s.txt"
  python scripts/eval_decision.py --pred_dir "$OUT/A_s$s" 2>&1 | tee "$OUT/A_decision_s$s.txt"
  for r in binary clinical; do
    python scripts/train_cnn_grpo.py --reward "$r" --train_csv train_rl.csv --cache_tag "$CACHE_TAG" \
        --init "checkpoints/${P}_A_s$s.pt" --epochs "$GRPO_EPOCHS" --seed "$s" \
        --name "${P}_${r}_s$s" 2>&1 | tee "$OUT/${r}_s$s.txt"
  done
done

SEEDS="$SEEDS" P="$P" python - <<'PY'
import json, os
import numpy as np
from pathlib import Path

seeds = os.environ["SEEDS"].split()
P = os.environ["P"]
rows = [
    ("A：Baseline A（argmax）", lambda s: json.load(open(f"outputs/{P}/A_s{s}/metrics.json", encoding="utf-8"))),
    ("A＋期望代價決策", lambda s: json.load(open(f"outputs/{P}/A_s{s}/decision_metrics.json", encoding="utf-8"))["decision"]),
    ("B：GRPO binary", lambda s: json.load(open(f"outputs/cnn_grpo/{P}_binary_s{s}/metrics.json", encoding="utf-8"))),
    ("D：GRPO clinical", lambda s: json.load(open(f"outputs/cnn_grpo/{P}_clinical_s{s}/metrics.json", encoding="utf-8"))),
]
metrics = [("balanced_accuracy", "Balanced acc"), ("macro_f1", "Macro-F1"),
           ("malignant_sensitivity", "惡性敏感度"), ("malignant_missed_as_benign", "漏判成良性"),
           ("over_referral", "良性判惡性"), ("mean_clinical_reward", "臨床獎勵")]

def get(m, k):
    if k == "over_referral":
        c = m["confusion_3"][2]
        return c[0] / sum(c)
    return m[k]

out, summary = [], {}
for part, title in [("test", "測試集整體（n = 1,502）"), ("test_elderly_65plus", "65 歲以上子群（n = 400）")]:
    out.append(f"### {title}\n")
    out.append("| 設定 | " + " | ".join(n for _, n in metrics) + " |")
    out.append("|---" * (len(metrics) + 1) + "|")
    for name, load in rows:
        vals = {k: [] for k, _ in metrics}
        for s in seeds:
            try:
                m = load(s)[part]
            except FileNotFoundError:
                continue
            for k, _ in metrics:
                vals[k].append(get(m, k))
        cells = [f"{np.mean(v):.3f} ± {np.std(v):.3f}" if v else "—" for v in vals.values()]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
        summary.setdefault(part, {})[name] = {k: v for k, v in vals.items()}
    out.append("")
text = f"## 路線 1 消融 {P}（seeds: {' '.join(seeds)}，平均 ± 標準差）\n\n" + "\n".join(out)
Path(f"outputs/{P}/summary.md").write_text(text, encoding="utf-8")
Path(f"outputs/{P}/summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print("\n" + text)
PY
