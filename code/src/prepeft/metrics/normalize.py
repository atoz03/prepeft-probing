from __future__ import annotations

import math
from collections.abc import Iterable


def min_max(values: Iterable[float]) -> list[float]:
    v = list(values)
    if not v:
        return []
    finite = [x for x in v if math.isfinite(x)]
    if not finite:
        # 全 inf/nan：直接返回 0
        return [0.0 for _ in v]
    lo = min(finite)
    hi = max(finite)
    if hi == lo:
        return [0.0 for _ in v]
    out: list[float] = []
    for x in v:
        if not math.isfinite(x):
            out.append(1.0)  # inf 视为最大
        else:
            out.append((x - lo) / (hi - lo))
    return out
