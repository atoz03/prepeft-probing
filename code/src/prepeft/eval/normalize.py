from __future__ import annotations

import re

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]+", flags=re.UNICODE)


def normalize_text(s: str) -> str:
    s = s.strip().lower()
    s = _PUNCT.sub(" ", s)
    s = _WS.sub(" ", s).strip()
    return s


def normalize_choice_letter(s: str) -> str:
    """
    将模型输出归一到 A/B/C/D/...（尽量容错）。
    """
    s = s.strip().upper()
    # 常见形式："A", "A.", "(A)", "答案：A"
    m = re.search(r"\b([A-Z])\b", s)
    if m:
        return m.group(1)
    return s[:1] if s else ""
