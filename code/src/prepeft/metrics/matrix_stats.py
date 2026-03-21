from __future__ import annotations

import numpy as np


def variance(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.var(x))


def norm_l1(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.linalg.norm(x, ord=1))


def norm_l2(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.linalg.norm(x, ord=2))


def norm_fro(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.linalg.norm(x, ord="fro"))


def norm_inf(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.linalg.norm(x, ord=np.inf))


def condition_number(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    # `np.linalg.cond` 在数值上可能对严格奇异矩阵返回极大值而非 `inf`，
    # 为了实验口径稳定，这里用 SVD 显式检测奇异/近奇异。
    u, s, vh = np.linalg.svd(x, full_matrices=False)
    _ = (u, vh)
    if s.size == 0:
        return float("inf")
    s_max = float(s.max())
    s_min = float(s.min())
    # 经验阈值：把 rank-deficient 或强近似奇异视为 inf。
    eps = np.finfo(np.float64).eps
    if s_min <= eps * s_max:
        return float("inf")
    return float(s_max / s_min)


def compute_metrics(x: np.ndarray, metrics: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for m in metrics:
        if m == "variance":
            out[m] = variance(x)
        elif m == "l1":
            out[m] = norm_l1(x)
        elif m == "l2":
            out[m] = norm_l2(x)
        elif m == "fro":
            out[m] = norm_fro(x)
        elif m == "inf":
            out[m] = norm_inf(x)
        elif m == "cond":
            out[m] = condition_number(x)
        else:
            raise ValueError(f"未知矩阵指标：{m}")
    return out
