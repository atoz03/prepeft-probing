import numpy as np

from prepeft.metrics.matrix_stats import (
    condition_number,
    norm_fro,
    norm_inf,
    norm_l1,
    norm_l2,
    variance,
)


def test_basic_metrics() -> None:
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert variance(x) >= 0.0
    assert norm_l1(x) > 0.0
    assert norm_l2(x) > 0.0
    assert norm_fro(x) > 0.0
    assert norm_inf(x) > 0.0
    assert condition_number(x) >= 1.0


def test_condition_number_singular_is_inf() -> None:
    x = np.array([[1.0, 2.0], [2.0, 4.0]])
    assert np.isinf(condition_number(x))
