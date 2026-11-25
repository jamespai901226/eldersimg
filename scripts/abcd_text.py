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
