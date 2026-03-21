from __future__ import annotations

import csv
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from prepeft.utils.io import (
    ensure_artifacts,
    load_yaml_with_inherits,
    write_config_snapshot,
    write_json,
)

logger = logging.getLogger(__name__)


Alternative = Literal["two-sided", "greater", "less"]


@dataclass(frozen=True)
class CompareRun:
    name: str
    run_dir: Path


@dataclass(frozen=True)
class SigRow:
    compare: str
    bench: str
    n: int
    base_acc: float
    acc: float
    delta: float
    delta_ci_low: float
    delta_ci_high: float
    p_value: float
    n01: int
    n10: int
    dropped_base_only: int
    dropped_compare_only: int


def _load_correct_map_from_run_dir(run_dir: Path, *, repeat: int) -> dict[tuple[str, str], bool]:
    """
    从 eval.parallel2 产物中读取“逐样本 correct”。

    约定（当前工程内的实际落盘结构）：
    - <run_dir>/workers/repeat{repeat}/**/metrics.jsonl
    - 每行包含：bench, id, correct（以及 question/prediction/answer 等字段）
    """
    root = run_dir / "workers" / f"repeat{int(repeat)}"
    if not root.exists():
        raise FileNotFoundError(f"找不到 workers/repeat{repeat}：{root}")

    metrics_paths = sorted(root.glob("**/metrics.jsonl"))
    if not metrics_paths:
        raise FileNotFoundError(f"找不到 metrics.jsonl：{root}")

    out: dict[tuple[str, str], bool] = {}
    dup = 0
    for mp in metrics_paths:
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except Exception:
                    # metrics.jsonl 可能被外部工具截断；宁可跳过，也不要整条链路失败
                    continue
                bench = rec.get("bench")
                rid = rec.get("id")
                correct = rec.get("correct")
                if not isinstance(bench, str) or bench == "":
                    continue
                if rid is None:
                    continue
                if not isinstance(correct, bool):
                    continue
                k = (bench, str(rid))
                if k in out:
                    dup += 1
                    continue
                out[k] = correct
    if dup:
        logger.warning("检测到重复样本键（已跳过）：%s（run_dir=%s）", dup, run_dir)
    if not out:
        raise ValueError(f"未读取到任何 (bench,id)->correct：{run_dir}")
    return out


def _align_pairs(
    base: dict[tuple[str, str], bool],
    other: dict[tuple[str, str], bool],
    *,
    bench: str | None,
    benches_filter: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    if bench is None:
        if benches_filter is None:
            base_keys = set(base.keys())
            other_keys = set(other.keys())
        else:
            base_keys = {k for k in base.keys() if k[0] in benches_filter}
            other_keys = {k for k in other.keys() if k[0] in benches_filter}
    else:
        base_keys = {k for k in base.keys() if k[0] == bench}
        other_keys = {k for k in other.keys() if k[0] == bench}

    common = sorted(base_keys & other_keys)
    dropped_base_only = len(base_keys - other_keys)
    dropped_other_only = len(other_keys - base_keys)
    if not common:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            dropped_base_only,
            dropped_other_only,
        )

    x = np.fromiter((1.0 if base[k] else 0.0 for k in common), dtype=float, count=len(common))
    y = np.fromiter((1.0 if other[k] else 0.0 for k in common), dtype=float, count=len(common))
    return x, y, dropped_base_only, dropped_other_only


def _mcnemar_exact_p_value(n01: int, n10: int, *, alternative: Alternative) -> float:
    """
    McNemar exact（binomial）检验。

    - n01: base 错、compare 对
    - n10: base 对、compare 错
    """
    n01 = int(n01)
    n10 = int(n10)
    if n01 < 0 or n10 < 0:
        raise ValueError("n01/n10 必须非负")
    n = n01 + n10
    if n == 0:
        return 1.0

    # exact binomial（p=0.5）。不用 scipy，因此用 log-space + 递推，避免组合数/2^n 的数值灾难。
    log2 = math.log(2.0)

    def logpmf(k: int) -> float:
        # log(C(n,k)) - n*log(2)
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * log2

    def logsumexp(log_vals: list[float]) -> float:
        if not log_vals:
            return float("-inf")
        m = max(log_vals)
        if not math.isfinite(m):
            return m
        s = sum(math.exp(v - m) for v in log_vals)
        return m + math.log(s)

    def log_tail_ge(k0: int) -> float:
        # log(sum_{k=k0..n} pmf(k))，用 logpmf(k0) 递推
        lp = logpmf(k0)
        logs = [lp]
        for k in range(k0, n):
            # logpmf(k+1) = logpmf(k) + log(n-k) - log(k+1)
            lp = lp + math.log(n - k) - math.log(k + 1)
            logs.append(lp)
        return logsumexp(logs)

    def log_cdf_le(k0: int) -> float:
        # log(sum_{k=0..k0} pmf(k))，从 k=0 递推到 k0
        lp = logpmf(0)
        logs = [lp]
        for k in range(0, k0):
            # logpmf(k+1) = logpmf(k) + log(n-k) - log(k+1)
            lp = lp + math.log(n - k) - math.log(k + 1)
            logs.append(lp)
        return logsumexp(logs)

    if alternative == "greater":
        # H1: compare 更好 => n01 更大
        lp = log_tail_ge(n01)
        return float(min(1.0, math.exp(lp)))
    if alternative == "less":
        lp = log_cdf_le(n01)
        return float(min(1.0, math.exp(lp)))

    # two-sided：2 * P(X <= min(n01,n10))
    k = min(n01, n10)
    lp = log_cdf_le(k) + math.log(2.0)
    return float(min(1.0, math.exp(lp)))


def _bootstrap_delta_ci_paired_binary(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    alpha: float,
) -> tuple[float, float]:
    """
    paired bootstrap：针对二元正确率的 Δ=mean(y)-mean(x)。

    注意这里用“(y-x) 的经验分布”做 bootstrap（multinomial），
    对于 Δ（均值统计量）是与逐样本重采样等价且更高效的实现。
    """
    if n_boot < 1:
        raise ValueError("n_boot 必须 >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha 必须在 (0,1)")
    if x.size != y.size:
        raise ValueError("x/y 长度不一致")
    if x.size == 0:
        return float("nan"), float("nan")

    xb = x.astype(np.int8)
    yb = y.astype(np.int8)
    d = yb - xb  # -1/0/1
    n = int(d.size)

    n_pos = int(np.sum(d == 1))
    n_neg = int(np.sum(d == -1))
    n_zero = int(n - n_pos - n_neg)
    p = np.array([n_neg, n_zero, n_pos], dtype=float) / float(n)

    rng = np.random.default_rng(int(seed))
    counts = rng.multinomial(n, p, size=int(n_boot))  # (n_boot, 3)
    deltas = (counts[:, 2] - counts[:, 0]) / float(n)
    lo = float(np.quantile(deltas, alpha / 2.0))
    hi = float(np.quantile(deltas, 1.0 - alpha / 2.0))
    return lo, hi


def _format_p_value(p: float) -> str:
    if not math.isfinite(p):
        return "nan"
    if p <= 0.0:
        return "<1e-300"
    if p < 1e-300:
        return "<1e-300"
    return f"{p:.4g}"


def run_stats_significance(config_path: str, *, run_dir: Path) -> None:
    """
    给出“paired bootstrap CI + McNemar p-value”的显著性统计（适用于同一数据集的两次评测对比）。
    """
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)
    artifacts = ensure_artifacts(run_dir)

    base_run_dir = Path(str(cfg.get("base_run_dir") or "")).expanduser().resolve()
    if not base_run_dir.exists():
        raise FileNotFoundError(f"base_run_dir 不存在：{base_run_dir}")

    repeat = int(cfg.get("repeat", 0))
    n_boot = int(cfg.get("n_boot", 5000))
    alpha = float(cfg.get("alpha", 0.05))
    seed = int(cfg.get("seed", 0))
    alternative: Alternative = str(cfg.get("alternative", "two-sided"))  # type: ignore[assignment]
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError("alternative 必须是 two-sided/greater/less")

    compares_raw = cfg.get("compare_run_dirs") or []
    if not isinstance(compares_raw, list) or not compares_raw:
        raise ValueError("compare_run_dirs 必须是非空列表")

    compares: list[CompareRun] = []
    for item in compares_raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        rd = str(item.get("run_dir") or "").strip()
        if not name or not rd:
            continue
        p = Path(rd).expanduser().resolve()
        compares.append(CompareRun(name=name, run_dir=p))
    if not compares:
        raise ValueError("compare_run_dirs 没有可用条目（需要 name/run_dir）")

    logger.info("读取 base：%s", base_run_dir)
    base_map = _load_correct_map_from_run_dir(base_run_dir, repeat=repeat)

    benches_from_base = sorted({b for (b, _) in base_map.keys()})
    benches_cfg = cfg.get("benches", None)
    if benches_cfg is None:
        benches = benches_from_base
    else:
        if not isinstance(benches_cfg, list) or not all(isinstance(x, str) for x in benches_cfg):
            raise ValueError("benches 必须是字符串列表（例如 ['chartqa','ocr_vqa',...]）")
        benches = [str(x) for x in benches_cfg]
        missing = sorted(set(benches) - set(benches_from_base))
        if missing:
            raise ValueError(f"benches 包含 base 中不存在的 bench：{missing}")

    benches_filter = set(benches)
    # 总是输出 overall（把所有 bench 的样本拼接）
    benches_with_overall = ["overall", *benches]

    rows: list[SigRow] = []
    for i, cr in enumerate(compares):
        logger.info("读取 compare[%s/%s]：%s (%s)", i + 1, len(compares), cr.name, cr.run_dir)
        other_map = _load_correct_map_from_run_dir(cr.run_dir, repeat=repeat)

        for bench in benches_with_overall:
            x, y, db, do = _align_pairs(
                base_map,
                other_map,
                bench=None if bench == "overall" else bench,
                benches_filter=benches_filter if bench == "overall" else None,
            )
            if x.size == 0:
                logger.warning("无共同样本：compare=%s bench=%s（已跳过）", cr.name, bench)
                continue

            base_acc = float(np.mean(x))
            acc = float(np.mean(y))
            delta = float(acc - base_acc)

            bench_seed = sum(ord(ch) for ch in bench) % 1000003
            ci_low, ci_high = _bootstrap_delta_ci_paired_binary(
                x,
                y,
                n_boot=n_boot,
                seed=seed + 997 * (i + 1) + 131 * int(bench_seed),
                alpha=alpha,
            )

            xb = x.astype(bool)
            yb = y.astype(bool)
            n01 = int(np.sum((~xb) & yb))
            n10 = int(np.sum(xb & (~yb)))
            p = _mcnemar_exact_p_value(n01, n10, alternative=alternative)

            rows.append(
                SigRow(
                    compare=cr.name,
                    bench=bench,
                    n=int(x.size),
                    base_acc=base_acc,
                    acc=acc,
                    delta=delta,
                    delta_ci_low=float(ci_low),
                    delta_ci_high=float(ci_high),
                    p_value=float(p),
                    n01=n01,
                    n10=n10,
                    dropped_base_only=int(db),
                    dropped_compare_only=int(do),
                )
            )

    out_csv = artifacts.tables_dir / "significance_paired.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "compare",
                "bench",
                "n",
                "base_acc",
                "acc",
                "delta",
                "delta_ci_low",
                "delta_ci_high",
                "p_value",
                "n01",
                "n10",
                "dropped_base_only",
                "dropped_compare_only",
            ],
        )
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "compare": r.compare,
                    "bench": r.bench,
                    "n": r.n,
                    "base_acc": f"{r.base_acc:.6f}",
                    "acc": f"{r.acc:.6f}",
                    "delta": f"{r.delta:.6f}",
                    "delta_ci_low": f"{r.delta_ci_low:.6f}",
                    "delta_ci_high": f"{r.delta_ci_high:.6f}",
                    "p_value": f"{r.p_value:.8f}",
                    "n01": r.n01,
                    "n10": r.n10,
                    "dropped_base_only": r.dropped_base_only,
                    "dropped_compare_only": r.dropped_compare_only,
                }
            )

    # Markdown 报告（以“overall + 各 bench”为主，方便直接引用）
    report_md = run_dir / "significance_report.md"
    lines: list[str] = []
    lines.append("# 显著性统计（paired bootstrap CI + McNemar）")
    lines.append("")
    lines.append(f"- base_run_dir：`{base_run_dir}`")
    lines.append(f"- repeat：{repeat}")
    lines.append(f"- n_boot：{n_boot}（percentile bootstrap）")
    lines.append(f"- alpha：{alpha}（CI={int((1.0 - alpha) * 100)}%）")
    lines.append(f"- alternative（McNemar）：{alternative}")
    lines.append(f"- benches：{', '.join(benches)}")
    lines.append("")
    lines.append("## 结果（Δ=compare-base）")
    lines.append("")
    lines.append("| compare | bench | n | base acc | acc | Δ | Δ CI | p-value | n01 | n10 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(rows, key=lambda rr: (rr.compare, 0 if rr.bench == "overall" else 1, rr.bench)):
        lines.append(
            "| "
            + " | ".join(
                [
                    r.compare,
                    r.bench,
                    str(r.n),
                    f"{r.base_acc * 100:.2f}%",
                    f"{r.acc * 100:.2f}%",
                    f"{r.delta * 100:.2f}%",
                    f"[{r.delta_ci_low * 100:.2f}%, {r.delta_ci_high * 100:.2f}%]",
                    _format_p_value(r.p_value),
                    str(r.n01),
                    str(r.n10),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("说明：")
    lines.append("- paired bootstrap：在样本维度做重采样，CI 统计的是“成对差值 Δ”的分位数区间。")
    lines.append("- McNemar：只利用 base/compare 的分歧样本（n01/n10）做 exact binomial 检验。")
    lines.append("- 如果 dropped_* 非 0，表示两次评测的样本集合不完全一致（已自动取交集）。")
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_json = artifacts.tables_dir / "significance_paired.json"
    write_json(
        out_json,
        {
            "base_run_dir": str(base_run_dir),
            "repeat": repeat,
            "n_boot": n_boot,
            "alpha": alpha,
            "alternative": alternative,
            "compares": [{"name": c.name, "run_dir": str(c.run_dir)} for c in compares],
            "rows": [r.__dict__ for r in rows],
        },
    )

    logger.info("写出：%s", out_csv)
    logger.info("写出：%s", report_md)
