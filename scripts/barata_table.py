"""
決策／獎勵矩陣（7×7，列 = 真實、欄 = 預測，順序同 train_cnn.DX_ORDER：mel, bcc, akiec, nv, bkl, df, vasc）

ours      ：本專題原矩陣 = 單位矩陣 ＋ 依三分類展開的 CLINICAL_REWARD（漏判 −2）
ours_eld  ：ours，但「高齡常見病變」BCC、AKIEC 判成良性的懲罰 × 1.5（期中提案規劃：BCC、AKIEC 提高權重）
            → bcc→良性 −2 → −3；akiec→良性 −1 → −1.5；其餘不變
barata    ：Barata et al., Nature Medicine 2023 的專家獎勵表（三位皮膚科醫師共識）
            數值取自作者公開程式 github.com/catarina-barata/Skin_RL（Apache-2.0），
            RL_Skin_Cancer_Demo_Diagnosis.py 的 Dermatologist.step（UNKN_reward = −1 版本；本專題不使用 unknown 動作）。
            原程式類別順序為 LabelEncoder 字母序 akiec, bcc, bkl, df, mel, nv, vasc，且 SCC 併入 akiec。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cnn import CLINICAL_REWARD, DX_ORDER, GROUP_OF, GROUPS  # noqa: E402

BARATA_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
BARATA_RAW = np.array([
    [2, -2, -3, -3, -2, -3, -3],   # akiec
    [-2, 3, -4, -4, -2, -4, -4],   # bcc
    [-2, -2, 1, -2, -3, -2, -2],   # bkl
    [-2, -2, -2, 1, -3, -2, -2],   # df
    [-4, -3, -5, -5, 5, -5, -5],   # mel
    [-2, -2, -2, -2, -3, 1, -2],   # nv
    [-2, -2, -2, -2, -3, -2, 1],   # vasc
], dtype=float)

G7 = np.array([GROUPS.index(GROUP_OF[d]) for d in DX_ORDER])


def ours():
    return np.eye(len(DX_ORDER)) + CLINICAL_REWARD[np.ix_(G7, G7)]


def ours_eld(factor=1.5):
    R = ours()
    for dx in ["bcc", "akiec"]:
        i = DX_ORDER.index(dx)
        for j, d in enumerate(DX_ORDER):
            if GROUP_OF[d] == "benign":
                R[i, j] *= factor
    return R


def barata():
    idx = [BARATA_ORDER.index(d) for d in DX_ORDER]
    return BARATA_RAW[np.ix_(idx, idx)]


MATRICES = {"ours": ours, "ours_eld": ours_eld, "barata": barata}

if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    for k, f in MATRICES.items():
        print(k, DX_ORDER)
        print(f())
