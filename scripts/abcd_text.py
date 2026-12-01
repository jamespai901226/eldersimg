"""
ABCD 特徵 → 文字描述（共用模組；explain.py 與後續 VLM 推理資料都會使用）

「偏高」= 高於 HAM10000 驗證集良性病灶的第 75 百分位數（outputs/abcd/thresholds.json，§10.16）。
使用 5 項（與 abcd_features.suspicious_count 的定義一致）：
  A 不對稱度、B 邊界不規則度、C 顏色變異度、C 特殊顏色（含藍灰／黑，或 4 種以上顏色）、D 相對大小
自訂的「顏色數」單獨的鑑別力不足（AUC 0.50），只併入「特殊顏色」一項。
ABCD 可疑 = 偏高項目數 ≥ 2。
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THR_FILE = ROOT / "outputs" / "abcd" / "thresholds.json"
VAL_FILE = ROOT / "outputs" / "abcd" / "validation.json"
SUSPICIOUS_K = 2

ITEMS = [  # key, 中文名稱, 偏高時的中文描述, 一般時的中文描述, 英文（偏高／一般）
    ("asym", "A 不對稱度", "明顯不對稱", "大致對稱", ("markedly asymmetric", "fairly symmetric")),
    ("border", "B 邊界不規則度", "邊界不規則", "邊界較規則", ("an irregular border", "a regular border")),
    ("color_std", "C 顏色變異度", "顏色變化大", "顏色較均勻", ("high color variation", "fairly uniform color")),
    ("special_color", "C 特殊顏色", "含藍灰或黑色（或 4 種以上顏色）", "無藍灰或黑色",
     ("blue-gray or black areas", "no blue-gray or black areas")),
    ("diameter", "D 相對大小", "相對較大", "大小一般", ("relatively large", "of ordinary size")),
]


def load_thresholds():
    return json.loads(THR_FILE.read_text(encoding="utf-8"))


def load_validation():
    try:
        return json.loads(VAL_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def describe(f, thr):
    """f：abcd_features.features() 的輸出；回傳每一項的 dict 與偏高項目數"""
    out = []
    for key, name, hi_zh, lo_zh, (hi_en, lo_en) in ITEMS:
        if key == "special_color":
            high = bool(f["blue_black"] == 1 or f["n_colors"] > thr["n_colors"])
            colors = [c for c in ["blue_gray", "black"] if f.get(f"c_{c}", 0) >= 0.05]
            value = ("含" + "、".join({"blue_gray": "藍灰", "black": "黑"}[c] for c in colors)) if colors else "無"
            value += f"（{f['n_colors']} 種顏色）"
            ref = "藍灰或黑色占病灶 ≥ 5%，或顏色數 > 3"
        else:
            high = bool(f[key] > thr[key])
            value = f"{f[key]:.2f}"
            ref = f"門檻 {thr[key]:.2f}"
        out.append({"key": key, "name": name, "value": value, "high": high, "ref": ref,
                    "zh": hi_zh if high else lo_zh, "en": hi_en if high else lo_en})
    k = sum(o["high"] for o in out)
    return out, k


def english_description(items):
    """供 VLM 推理資料使用：例如 'The lesion is markedly asymmetric with an irregular border ...'"""
    d = {o["key"]: o["en"] for o in items}
    return (f"The lesion is {d['asym']} with {d['border']}. It shows {d['color_std']}, with {d['special_color']}, "
            f"and is {d['diameter']}.")


# ---------------- B：VLM 推理文字（§10.17）----------------
REASON_KEYS = [it[0] for it in ITEMS]
DX_EN = {"mel": "melanoma", "bcc": "basal cell carcinoma",
         "akiec": "actinic keratosis / intraepithelial carcinoma", "nv": "melanocytic nevus",
         "bkl": "benign keratosis", "df": "dermatofibroma", "vasc": "vascular lesion"}
DX_GROUP = {"mel": "malignant", "bcc": "malignant", "akiec": "precancer",
            "nv": "benign", "bkl": "benign", "df": "benign", "vasc": "benign"}


def levels(items):
    """describe() 的輸出 → {key: 1（偏高）/0（一般）}"""
    return {o["key"]: int(o["high"]) for o in items}


def reason_text(items, k, dx, style="full"):
    """產生 SFT 目標的 <think> 內容（英文）。
    style="full"（B）：描述 ＋ 依 k 值變化的結論句（特徵與診斷不一致時用 Although…）＋ 診斷
    style="plain"（B2，§10.18）：只有描述 ＋ 診斷，結論句不隨 ABCD 改變，避免理由主導答案"""
    desc = english_description(items)
    if style == "plain":
        return f"{desc} Overall, the findings are most consistent with {DX_EN[dx]}."
    grp = DX_GROUP[dx]
    if grp == "malignant":
        mid = ("These features suggest a malignant lesion." if k >= SUSPICIOUS_K else
               "Although these features are not strongly suspicious, the overall pattern raises concern.")
    elif grp == "precancer":
        mid = ("These features suggest a lesion that needs attention." if k >= SUSPICIOUS_K else
               "These features are not strongly suspicious.")
    else:
        mid = ("Although some features are atypical, they are not decisive." if k >= SUSPICIOUS_K else
               "These features are reassuring.")
    return f"{desc} {mid} Overall, the findings are most consistent with {DX_EN[dx]}."


def parse_levels(text):
    """從模型回答（<think> 內）解析 5 項特徵等級：{key: 1/0/None}；None = 沒有提到。
    先比對「一般」的片語（special_color 的偏高片語是一般片語的子字串）。"""
    import re
    m = re.search(r"<think>(.*?)</think>", text, re.S)
    t = (m.group(1) if m else text).lower()
    out = {}
    for key, _, _, _, (hi, lo) in ITEMS:
        if lo.lower() in t:
            out[key] = 0
        elif hi.lower() in t:
            out[key] = 1
        else:
            out[key] = None
    return out
