"""
期望代價決策（Bayes 決策）：不重新訓練，直接改變「怎麼從機率選診斷」

對每張影像，預測類別 j 的期望臨床獎勵 = Σ_i p(i|x) · R[i, j]
R = 7×7 臨床獎勵矩陣（答對 1 ＋ 三分類臨床代價，與 GRPO clinical 相同）
選期望獎勵最高的 j 作為診斷（等同於依臨床代價調整判斷門檻）。

讀取某個模型輸出資料夾裡的 test_predictions.csv（需含 prob_<dx> 欄位），
輸出同資料夾的 decision_metrics.json。

用法：
    python scripts/eval_decision.py --pred_dir outputs/baseline_a
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cnn import CLINICAL_REWARD, DX_ORDER, GROUP_OF, GROUPS, compute_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def clinical_matrix():
    g = [GROUPS.index(GROUP_OF[d]) for d in DX_ORDER]
    return np.eye(len(DX_ORDER)) + CLINICAL_REWARD[np.ix_(g, g)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    args = ap.parse_args()
    d = ROOT / args.pred_dir
    df = pd.read_csv(d / "test_predictions.csv")
    probs = df[[f"prob_{dx}" for dx in DX_ORDER]].to_numpy()
    y = df["label"].to_numpy()
    R = clinical_matrix()

    pred_argmax = probs.argmax(1)
    pred_decision = (probs @ R).argmax(1)
    eld = df["elderly"].to_numpy() == 1

    res = {
        "pred_dir": args.pred_dir,
        "reward_matrix": R.tolist(),
        "n_changed": int((pred_argmax != pred_decision).sum()),
        "argmax": {"test": compute_metrics(y, pred_argmax), "test_elderly_65plus": compute_metrics(y[eld], pred_argmax[eld])},
        "decision": {"test": compute_metrics(y, pred_decision), "test_elderly_65plus": compute_metrics(y[eld], pred_decision[eld])},
    }
    (d / "decision_metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=========== 期望代價決策：{args.pred_dir} ===========")
    print(f"改變診斷的影像數：{res['n_changed']} / {len(df)}")
    for part, label in [("test", "整體"), ("test_elderly_65plus", "65 歲以上")]:
        a, b = res["argmax"][part], res["decision"][part]
        print(f"--- {label} ---")
        for k, name in [("balanced_accuracy", "Balanced accuracy"), ("malignant_sensitivity", "惡性敏感度"),
                        ("malignant_missed_as_benign", "惡性漏判成良性"), ("mean_clinical_reward", "平均臨床獎勵")]:
            print(f"{name:<18} argmax {a[k]:.4f}  →  決策 {b[k]:.4f}")


if __name__ == "__main__":
    main()
