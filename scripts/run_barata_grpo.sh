#!/usr/bin/env bash
# 以 Barata 2023 專家獎勵表做 CNN-GRPO（色彩恆常化，5 seeds；其餘設定同 run_ablation.sh 的 clinical）
# 用法：bash scripts/run_barata_grpo.sh       之後執行 python scripts/barata_reward.py
set -e
SEEDS="${SEEDS:-1 2 3 4 5}"
OUT=outputs/v2_cc_barata
mkdir -p "$OUT"
for s in $SEEDS; do
  python scripts/train_cnn_grpo.py --reward barata --train_csv train_rl.csv --cache_tag cc \
      --init "checkpoints/v2_cc_A_s$s.pt" --epochs 15 --seed "$s" \
      --name "v2_cc_barata_s$s" 2>&1 | tee "$OUT/barata_s$s.txt"
done
echo "完成。接著執行：python scripts/barata_reward.py"
