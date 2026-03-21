from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np


def _as_1d_float(x: np.ndarray | list[float]) -> np.ndarray:
    a = np.asarray(x, dtype=float).reshape(-1)
    if a.size == 0:
        raise ValueError("输入为空")
    return a


def _rankdata_average(x: np.ndarray) -> np.ndarray:
    """
    平均秩（1..n），与 scipy.stats.rankdata(method='average') 等价（不依赖 SciPy）。
    - ties：取平均秩
    """
    x = _as_1d_float(x)
    n = int(x.size)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=float)

    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        # i..j 是相同值的区间，对应秩是 (i+1 .. j+1)
        avg = (float(i + 1) + float(j + 1)) / 2.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def rankdata_average(x: np.ndarray) -> np.ndarray:
    """公开接口：平均秩（1..n）。"""
    return _rankdata_average(x)


def pearsonr(x: np.ndarray, y: np.ndarray) -> float:
    x = _as_1d_float(x)
    y = _as_1d_float(y)
    if x.size != y.size:
        raise ValueError("x/y 长度不一致")
    if x.size < 2:
        return float("nan")
    x0 = x - float(np.mean(x))
    y0 = y - float(np.mean(y))
    den = float(np.sqrt(np.sum(x0 * x0) * np.sum(y0 * y0)))
    if den == 0.0:
        return float("nan")
    return float(np.sum(x0 * y0) / den)


def spearmanr(x: np.ndarray, y: np.ndarray) -> float:
    """
    Spearman ρ：对 x/y 做平均秩，再做 Pearson。
    """
    rx = _rankdata_average(x)
    ry = _rankdata_average(y)
    return pearsonr(rx, ry)


def spearman_permutation_p_value(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_perm: int,
    seed: int,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
) -> float:
    """
    Spearman 的快速置换检验：
    - 仅对 y 的层标签置换
    - 用秩的 Pearson 相关在置换中快速计算（避免每次重算 rank）
    """
    x = _as_1d_float(x)
    y = _as_1d_float(y)
    if x.size != y.size:
        raise ValueError("x/y 长度不一致")
    if n_perm < 1:
        raise ValueError("n_perm 必须 >= 1")

    rx = _rankdata_average(x)
    ry = _rankdata_average(y)
    rx0 = rx - float(np.mean(rx))
    ry0 = ry - float(np.mean(ry))
    den = float(np.sqrt(np.sum(rx0 * rx0) * np.sum(ry0 * ry0)))
    if den == 0.0:
        return float("nan")
    obs = float(np.sum(rx0 * ry0) / den)

    rng = np.random.default_rng(int(seed))
    cnt = 0
    for _ in range(int(n_perm)):
        idx = rng.permutation(int(ry0.size))
        v = float(np.sum(rx0 * ry0[idx]) / den)
        if alternative == "greater":
            cnt += int(v >= obs)
        elif alternative == "less":
            cnt += int(v <= obs)
        else:
            cnt += int(abs(v) >= abs(obs))
    return float((cnt + 1) / (int(n_perm) + 1))


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    """
    Kendall τ-b（允许 ties），O(n^2)，n<=32 时足够快。
    """
    x = _as_1d_float(x)
    y = _as_1d_float(y)
    if x.size != y.size:
        raise ValueError("x/y 长度不一致")
    n = int(x.size)
    if n < 2:
        return float("nan")

    c = 0  # concordant
    d = 0  # discordant
    tx = 0  # ties only in x
    ty = 0  # ties only in y
    for i in range(n - 1):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
                continue
            if dy == 0:
                ty += 1
                continue
            if dx * dy > 0:
                c += 1
            else:
                d += 1

    num = float(c - d)
    den = float(np.sqrt((c + d + tx) * (c + d + ty)))
    if den == 0.0:
        return float("nan")
    return num / den


def bootstrap_ci(
    stat_fn: Callable[[np.ndarray, np.ndarray], float],
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """
    对“层”做 bootstrap（重采样 index），输出 (low, high) 分位数区间。
    """
    x = _as_1d_float(x)
    y = _as_1d_float(y)
    if x.size != y.size:
        raise ValueError("x/y 长度不一致")
    if n_boot < 1:
        raise ValueError("n_boot 必须 >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha 必须在 (0,1)")

    rng = np.random.default_rng(int(seed))
    n = int(x.size)
    vals = np.empty(int(n_boot), dtype=float)
    for b in range(int(n_boot)):
        idx = rng.integers(0, n, size=n, endpoint=False)
        vals[b] = float(stat_fn(x[idx], y[idx]))
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), float("nan")
    lo = float(np.quantile(vals, alpha / 2.0))
    hi = float(np.quantile(vals, 1.0 - alpha / 2.0))
    return lo, hi


def bootstrap_ci_idx(
    stat_fn: Callable[[np.ndarray], float],
    n: int,
    *,
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """
    对“层索引”做 bootstrap（重采样 index），输出 (low, high) 分位数区间。

    适用场景：统计量除了 (x,y) 之外还依赖其他同长度数组（例如 controls 矩阵），
    需要对所有输入同步重采样。
    """
    n = int(n)
    if n < 1:
        raise ValueError("n 必须 >= 1")
    if n_boot < 1:
        raise ValueError("n_boot 必须 >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha 必须在 (0,1)")

    rng = np.random.default_rng(int(seed))
    vals = np.empty(int(n_boot), dtype=float)
    for b in range(int(n_boot)):
        idx = rng.integers(0, n, size=n, endpoint=False)
        vals[b] = float(stat_fn(idx))
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), float("nan")
    lo = float(np.quantile(vals, alpha / 2.0))
    hi = float(np.quantile(vals, 1.0 - alpha / 2.0))
    return lo, hi


def permutation_p_value(
    stat_fn: Callable[[np.ndarray, np.ndarray], float],
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_perm: int,
    seed: int,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
) -> float:
    """
    置换检验：固定 x，随机打乱 y 的层标签。
    返回 Monte Carlo p 值： (1+count)/(n_perm+1)。
    """
    x = _as_1d_float(x)
    y = _as_1d_float(y)
    if x.size != y.size:
        raise ValueError("x/y 长度不一致")
    if n_perm < 1:
        raise ValueError("n_perm 必须 >= 1")

    rng = np.random.default_rng(int(seed))
    obs = float(stat_fn(x, y))

    cnt = 0
    for _ in range(int(n_perm)):
        yp = rng.permutation(y)
        v = float(stat_fn(x, yp))
        if alternative == "greater":
            cnt += int(v >= obs)
        elif alternative == "less":
            cnt += int(v <= obs)
        else:
            cnt += int(abs(v) >= abs(obs))
    return float((cnt + 1) / (int(n_perm) + 1))


def _with_intercept(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X 必须是 2D")
    n = int(X.shape[0])
    return np.concatenate([np.ones((n, 1), dtype=float), X], axis=1)


def ols_residuals(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    OLS 残差：y - (a + Xb)。
    """
    y = _as_1d_float(y)
    X = np.asarray(X, dtype=float)
    if X.shape[0] != y.size:
        raise ValueError("X 与 y 的行数不一致")
    A = _with_intercept(X)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ coef
    return y - yhat


def ols_r2(y: np.ndarray, X: np.ndarray) -> float:
    y = _as_1d_float(y)
    X = np.asarray(X, dtype=float)
    if X.shape[0] != y.size:
        raise ValueError("X 与 y 的行数不一致")
    A = _with_intercept(X)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ coef
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


@dataclass(frozen=True)
class ControlResult:
    delta_r2: float
    partial_spearman: float


def control_effect(
    delta: np.ndarray,
    r: np.ndarray,
    controls: np.ndarray,
) -> ControlResult:
    """
    控制共线：计算
    - ΔR²：在 controls 的基础上加入 R 的解释增量
    - partial Spearman：对 Δ 与 R 分别回归掉 controls 后的 Spearman
    """
    delta = _as_1d_float(delta)
    r = _as_1d_float(r)
    if delta.size != r.size:
        raise ValueError("delta/r 长度不一致")
    controls = np.asarray(controls, dtype=float)
    if controls.shape[0] != delta.size:
        raise ValueError("controls 行数不一致")

    r2_c = ols_r2(delta, controls)
    r2_full = ols_r2(delta, np.column_stack([controls, r]))
    delta_r2 = float(r2_full - r2_c)

    d_res = ols_residuals(delta, controls)
    r_res = ols_residuals(r, controls)
    p = float(spearmanr(d_res, r_res))
    return ControlResult(delta_r2=delta_r2, partial_spearman=p)
