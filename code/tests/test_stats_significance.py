import numpy as np

from prepeft.stats.significance import (
    _align_pairs,
    _bootstrap_delta_ci_paired_binary,
    _mcnemar_exact_p_value,
)


def test_mcnemar_exact_p_value_known_cases() -> None:
    # n01=10, n10=0 => X~Bin(10,0.5)，two-sided=2*P(X<=0)=2/1024
    p_two = _mcnemar_exact_p_value(10, 0, alternative="two-sided")
    assert abs(p_two - (2.0 / 1024.0)) < 1e-12

    # 单侧：greater= P(X>=10)=1/1024
    p_gt = _mcnemar_exact_p_value(10, 0, alternative="greater")
    assert abs(p_gt - (1.0 / 1024.0)) < 1e-12

    # 单侧：less= P(X<=10)=1
    p_lt = _mcnemar_exact_p_value(10, 0, alternative="less")
    assert abs(p_lt - 1.0) < 1e-12


def test_bootstrap_delta_ci_paired_binary_contains_delta() -> None:
    # 构造一组 paired 的二元结果
    x = np.array([0, 1, 1, 0], dtype=float)
    y = np.array([1, 1, 0, 0], dtype=float)
    delta = float(np.mean(y) - np.mean(x))
    assert delta == 0.0

    lo, hi = _bootstrap_delta_ci_paired_binary(x, y, n_boot=2000, seed=123, alpha=0.05)
    assert lo <= delta <= hi
    assert -1.0 <= lo <= 1.0
    assert -1.0 <= hi <= 1.0


def test_align_pairs_by_bench_and_overall() -> None:
    base = {
        ("a", "0"): True,
        ("a", "1"): False,
        ("b", "0"): True,
    }
    other = {
        ("a", "0"): False,
        ("a", "1"): False,
        ("b", "0"): True,
        ("b", "1"): True,  # only in other
    }

    x, y, db, do = _align_pairs(base, other, bench="a")
    assert x.tolist() == [1.0, 0.0]
    assert y.tolist() == [0.0, 0.0]
    assert db == 0
    assert do == 0

    x2, y2, db2, do2 = _align_pairs(base, other, bench=None)
    # overall 取交集：三个样本 ("a","0"),("a","1"),("b","0")
    assert int(x2.size) == 3
    assert int(y2.size) == 3
    assert db2 == 0
    assert do2 == 1  # ("b","1") 只在 other

    x3, y3, db3, do3 = _align_pairs(base, other, bench=None, benches_filter={"a"})
    assert x3.tolist() == [1.0, 0.0]
    assert y3.tolist() == [0.0, 0.0]
    assert db3 == 0
    assert do3 == 0
