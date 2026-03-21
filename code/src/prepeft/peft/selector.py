from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class LayerScores:
    """
    选层输入信号（可按需扩展）：
    - norm：来自权重统计（例如 Fro/L2/cond 的归一化综合）
    - cond：条件数（或 log-cond）的归一化指标
    - robustness：来自扰动实验的鲁棒性（例如 -delta 或 1-delta 归一化）
    """

    norm: float
    cond: float
    robustness: float


def _rank(values: dict[int, float], higher_is_better: bool) -> dict[int, int]:
    items = sorted(values.items(), key=lambda kv: kv[1], reverse=bool(higher_is_better))
    return {layer: rank for rank, (layer, _) in enumerate(items, start=1)}


def rank_fusion(
    scores: dict[int, LayerScores],
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    higher_is_better: dict[str, bool] | None = None,
) -> list[int]:
    """
    Rank 融合：score = α·rank(norm) + β·rank(cond) + γ·rank(robustness)
    - rank 数越小越好，因此最终按融合分数升序排序
    """
    if not scores:
        return []
    hib = higher_is_better or {"norm": True, "cond": True, "robustness": True}

    r_norm = _rank({k: v.norm for k, v in scores.items()}, higher_is_better=hib.get("norm", True))
    r_cond = _rank({k: v.cond for k, v in scores.items()}, higher_is_better=hib.get("cond", True))
    r_rob = _rank(
        {k: v.robustness for k, v in scores.items()}, higher_is_better=hib.get("robustness", True)
    )

    fused = {}
    for layer in scores:
        fused[layer] = alpha * r_norm[layer] + beta * r_cond[layer] + gamma * r_rob[layer]

    return [k for k, _ in sorted(fused.items(), key=lambda kv: kv[1])]


def two_stage(
    scores: dict[int, LayerScores],
    *,
    m: int,
    k: int,
    stage1: Literal["robustness"] = "robustness",
    stage2: Literal["norm", "cond", "rank_fusion"] = "rank_fusion",
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
) -> list[int]:
    """
    两阶段策略：
    1) 先按鲁棒性筛 top-m
    2) 再在候选内按 stage2 排序取 top-k
    """
    if k <= 0 or not scores:
        return []
    m = max(int(m), 1)
    k = max(int(k), 1)

    if stage1 != "robustness":
        raise ValueError("stage1 目前仅支持 robustness")

    cand = sorted(scores.items(), key=lambda kv: kv[1].robustness, reverse=True)[:m]
    cand_scores = {k: v for k, v in cand}

    if stage2 == "norm":
        ordered = sorted(cand_scores.items(), key=lambda kv: kv[1].norm, reverse=True)
        return [k for k, _ in ordered[:k]]
    if stage2 == "cond":
        ordered = sorted(cand_scores.items(), key=lambda kv: kv[1].cond, reverse=True)
        return [k for k, _ in ordered[:k]]
    if stage2 == "rank_fusion":
        ordered_layers = rank_fusion(cand_scores, alpha=alpha, beta=beta, gamma=gamma)
        return ordered_layers[:k]
    raise ValueError(f"未知 stage2：{stage2}")
