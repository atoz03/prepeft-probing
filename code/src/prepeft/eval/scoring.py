from __future__ import annotations

import re

from prepeft.eval.normalize import normalize_choice_letter, normalize_text


def exact_match(pred: str, gold: str) -> bool:
    return normalize_text(pred) == normalize_text(gold)


def choice_match(pred: str, gold: str) -> bool:
    return normalize_choice_letter(pred) == normalize_choice_letter(gold)


def auto_match(pred: str, gold: str) -> bool:
    """
    兼容“部分题是选项字母，部分题是文本/数字”的 benchmark（例如 RealWorldQA）。
    """
    g = gold.strip()
    if len(g) == 1 and g.isalpha():
        return choice_match(pred, gold)
    if g in {"0", "1"}:
        # HallusionBench 常用 0/1
        return normalize_text(pred) in {"0", "1"} and normalize_text(pred) == g
    return exact_match(pred, gold)


_NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _parse_number(s: str) -> float | None:
    """
    从字符串中尽量解析出一个浮点数（用于 ChartQA 的 relaxed accuracy）。
    """
    t = str(s).strip()
    if not t:
        return None
    t = t.replace(",", "")
    # 简单处理百分号：仅移除符号，保持数值尺度不变（50% -> 50）
    t = t.replace("%", "")
    m = _NUM_RE.search(t)
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:  # noqa: BLE001
        return None


def chartqa_match(
    pred: str,
    gold: str,
    *,
    golds: list[str] | None = None,
    rel_tol: float = 0.05,
    abs_tol: float = 0.5,
) -> bool:
    """
    ChartQA 常用 relaxed accuracy：
    - 文本：normalize 后严格相等
    - 数值：允许相对误差 rel_tol（默认 5%）；当 gold≈0 时回退到 abs_tol
    - 多标注：任一 gold 匹配即算对
    """
    candidates = golds if golds else [gold]
    for g in candidates:
        if exact_match(pred, g):
            return True
        p_num = _parse_number(pred)
        g_num = _parse_number(g)
        if p_num is None or g_num is None:
            continue
        if abs(g_num) < 1e-8:
            if abs(p_num - g_num) <= abs_tol:
                return True
        else:
            if abs(p_num - g_num) / abs(g_num) <= rel_tol:
                return True
    return False
