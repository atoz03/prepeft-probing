from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def median(values: Iterable[float]) -> float:
    v = np.array(list(values), dtype=float)
    if v.size == 0:
        raise ValueError("median 需要非空序列")
    return float(np.median(v))


def iqr(values: Iterable[float]) -> float:
    """
    四分位距（IQR = P75 - P25）。
    用于报告重复实验的离散程度（比 std 对异常值更鲁棒）。
    """
    v = np.array(list(values), dtype=float)
    if v.size == 0:
        raise ValueError("iqr 需要非空序列")
    q75, q25 = np.percentile(v, [75, 25])
    return float(q75 - q25)
