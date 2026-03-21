from __future__ import annotations

import numpy as np

from prepeft.utils.corr import (
    bootstrap_ci,
    bootstrap_ci_idx,
    control_effect,
    kendall_tau_b,
    ols_r2,
    ols_residuals,
    permutation_p_value,
    spearmanr,
)


def test_spearman_basic() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert spearmanr(x, x) == 1.0
    assert spearmanr(x, x[::-1]) == -1.0


def test_kendall_tau_b_basic() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert kendall_tau_b(x, x) == 1.0
    assert kendall_tau_b(x, x[::-1]) == -1.0


def test_bootstrap_ci_contains_stat() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=32)
    y = x + 0.01 * rng.normal(size=32)
    obs = float(spearmanr(x, y))
    lo, hi = bootstrap_ci(spearmanr, x, y, n_boot=200, seed=0)
    assert lo <= obs <= hi


def test_permutation_p_value_small_for_strong_corr() -> None:
    x = np.arange(16, dtype=float)
    y = x.copy()
    p = permutation_p_value(spearmanr, x, y, n_perm=1000, seed=0)
    assert p < 0.01


def test_control_effect_delta_r2_positive() -> None:
    rng = np.random.default_rng(0)
    layer = np.arange(24, dtype=float)
    r = rng.normal(size=24)
    # delta 同时受 layer 与 r 影响；控制 layer 后，r 仍应提供增量解释
    delta = 0.3 * layer + 2.0 * r + 0.05 * rng.normal(size=24)
    controls = layer.reshape(-1, 1)
    out = control_effect(delta, r, controls)
    assert out.delta_r2 > 0.2


def test_bootstrap_ci_idx_controls_contains_stat() -> None:
    rng = np.random.default_rng(0)
    layer = np.arange(24, dtype=float)
    r = rng.normal(size=24)
    delta = 0.3 * layer + 2.0 * r + 0.05 * rng.normal(size=24)
    controls = layer.reshape(-1, 1)

    d_res = ols_residuals(delta, controls)
    r_res = ols_residuals(r, controls)
    obs = float(ols_r2(d_res, r_res.reshape(-1, 1)))

    def _stat_idx(idx: np.ndarray) -> float:
        dd = delta[idx]
        rr = r[idx]
        cc = controls[idx]
        dd_res = ols_residuals(dd, cc)
        rr_res = ols_residuals(rr, cc)
        return float(ols_r2(dd_res, rr_res.reshape(-1, 1)))

    lo, hi = bootstrap_ci_idx(_stat_idx, n=delta.size, n_boot=200, seed=0)
    assert lo <= obs <= hi
