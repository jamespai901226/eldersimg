#!/usr/bin/env bash
# 補做 B、C（§17.2、§17.3），回應期中提問「少量訓練」「Meta-learning」「CNN 較老」
#   B：PAD-UFES-20 手機照片學習曲線（50～1,378 張 × HAM 預訓練／ImageNet × 3 seeds）→ fig14
#   C：EfficientNet-B0 vs. MobileNetV2（HAM10000，色彩恆常化，5 seeds，設定同 Baseline A）
#      → 期望代價決策 → 配對 bootstrap（bootstrap_prep.py 架構比較）→ outputs/stats/arch_summary.md
# 用法（在專案根目錄 eldersimg/ 執行，GPU 約 1–1.5 小時）：
#   bash scripts/run_bc.sh
#   ONLY=B bash scripts/run_bc.sh     # 只跑 B
#   ONLY=C bash scripts/run_bc.sh     # 只跑 C
# 注意：不呼叫 prepare_data.py（避免重新切分資料）
set -u
cd "$(dirname "$0")/.."
ONLY="${ONLY:-}"
SEEDS_C="${SEEDS_C:-1 2 3 4 5}"

if [ -z "$ONLY" ] || [ "$ONLY" = "B" ]; then
  mkdir -p outputs/pad_curve
  python scripts/pad_learning_curve.py --seeds "1 2 3" 2>&1 | tee outputs/pad_curve/run.txt
fi

if [ -z "$ONLY" ] || [ "$ONLY" = "C" ]; then
  OUT="outputs/v2_cc_effb0"
  mkdir -p "$OUT"
  for s in $SEEDS_C; do
    python scripts/train_cnn.py --arch efficientnet_b0 --train_csv train_sl.csv --seed "$s" --cache_tag cc \
        --out "$OUT/A_s$s" --ckpt "v2_cc_effb0_A_s$s.pt" 2>&1 | tee "$OUT/A_s$s.txt"
    python scripts/eval_decision.py --pred_dir "$OUT/A_s$s" 2>&1 | tee "$OUT/A_decision_s$s.txt"
  done
  python scripts/bootstrap_prep.py 2>&1 | tee outputs/stats/prep_bootstrap.txt

  SEEDS_C="$SEEDS_C" python - <<'PY'
import json, os
from pathlib import Path
import numpy as np
seeds = os.environ["SEEDS_C"].split()
import sys
sys.path.insert(0, "scripts")
from train_cnn import make_model
def count(arch):
    return sum(p.numel() for p in make_model(arch, pretrained=False).parameters())
rows = [("MobileNetV2（2018）", "v2_cc", count("mobilenet_v2")), ("EfficientNet-B0（2019）", "v2_cc_effb0", count("efficientnet_b0"))]
out = ["## 架構比較：HAM10000 測試集（色彩恆常化，5 seeds 平均 ± 標準差）\n",
       "| 模型 | 參數量 | 單張推論（ms，含讀取） | 訓練（分／seed） | 規則 | 子集 | Balanced acc | 漏判成良性 |",
       "|---|---|---|---|---|---|---|---|"]
for name, p, params0 in rows:
    ms = [json.load(open(f"outputs/{p}/A_s{s}/metrics.json", encoding="utf-8")) for s in seeds]
    ds = [json.load(open(f"outputs/{p}/A_s{s}/decision_metrics.json", encoding="utf-8")) for s in seeds]
    params = ms[0].get("params", params0)
    t_inf = [m["test_ms_per_image"] for m in ms if "test_ms_per_image" in m]
    t_tr = np.mean([m["train_minutes"] for m in ms])
    for rule, src in [("argmax", [m for m in ms]), ("期望代價決策", [d["decision"] for d in ds])]:
        for sub, key in [("整體", "test"), ("65 歲以上", "test_elderly_65plus")]:
            ba = [x[key]["balanced_accuracy"] for x in src]
            mi = [x[key]["malignant_missed_as_benign"] for x in src]
            out.append(f"| {name} | {params / 1e6:.2f} M | {np.mean(t_inf):.2f} | {t_tr:.1f} | {rule} | {sub} | "
                       f"{np.mean(ba):.3f} ± {np.std(ba, ddof=1):.3f} | {np.mean(mi):.3f} ± {np.std(mi, ddof=1):.3f} |"
                       if t_inf else
                       f"| {name} | {params / 1e6:.2f} M | — | {t_tr:.1f} | {rule} | {sub} | "
                       f"{np.mean(ba):.3f} ± {np.std(ba, ddof=1):.3f} | {np.mean(mi):.3f} ± {np.std(mi, ddof=1):.3f} |")
out.append("\nMobileNetV2 的結果沿用 outputs/v2_cc（當時未記錄推論時間）；配對 bootstrap 見 outputs/stats/prep_bootstrap.md 的「架構比較」。")
text = "\n".join(out)
Path("outputs/stats/arch_summary.md").write_text(text, encoding="utf-8")
print("\n" + text)
PY
fi
echo "完成。B：outputs/pad_curve/summary.md、docs/figures/fig14_learning_curve.png；C：outputs/stats/arch_summary.md、prep_bootstrap.md"
