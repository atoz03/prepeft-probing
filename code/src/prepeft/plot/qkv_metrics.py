from __future__ import annotations

from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


_METRIC_LABEL_ZH: Final[dict[str, str]] = {
    "variance": "方差",
    "l1": "L1 范数",
    "l2": "谱范数(L2)",
    "fro": "Fro 范数",
    "inf": "∞ 范数",
    "cond": "条件数",
}

_METRIC_LABEL_EN: Final[dict[str, str]] = {
    "variance": "Variance",
    "l1": "L1 norm",
    "l2": "Spectral norm",
    "fro": "Frobenius norm",
    "inf": "Inf norm",
    "cond": "Condition number",
}

_CJK_FONT_CANDIDATES: Final[list[str]] = [
    # 常见 Linux/CI
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    # 常见 Windows
    "Microsoft YaHei",
    "SimHei",
    # 常见 macOS
    "PingFang SC",
    "Heiti SC",
]


def _try_enable_cjk_font() -> bool:
    for name in _CJK_FONT_CANDIDATES:
        try:
            font_manager.findfont(name, fallback_to_default=False)
        except Exception:
            continue
        plt.rcParams["font.sans-serif"] = [name]
        plt.rcParams["axes.unicode_minus"] = False
        return True
    return False


def _ensure_sorted_layers(df: pd.DataFrame) -> list[int]:
    layers = sorted({int(x) for x in df["layer"].tolist()})
    if not layers:
        raise ValueError("QKV 指标表为空：未找到任何 layer")
    return layers


def _compute_layer_scores(
    df_norm: pd.DataFrame, metrics: list[str], *, kinds: list[str]
) -> tuple[pd.DataFrame, pd.Series]:
    # 输出：
    # - per_kind: index=layer, columns=kind, values=每层每 kind 的平均分（跨 metrics 求均值）
    # - overall:  index=layer, values=每层总体平均分（跨 kind 求均值）
    grouped = df_norm.groupby(["layer", "kind"], as_index=True)[metrics].mean()
    per_kind = grouped.mean(axis=1).unstack("kind").reindex(columns=kinds)
    overall = per_kind.mean(axis=1)
    return per_kind, overall


def plot_qkv_metrics(
    df_norm: pd.DataFrame,
    metrics: list[str],
    out_path: Path,
    *,
    df_raw: pd.DataFrame | None = None,
    title: str | None = None,
    topk: int = 5,
    mark_layers: list[int] | None = None,
) -> None:
    # 期望 df_norm 中每行是一个 layer+kind 的一组指标，且指标已归一化到 [0,1]
    if not metrics:
        raise ValueError("metrics 不能为空")
    for col in ["layer", "kind"]:
        if col not in df_norm.columns:
            raise ValueError(f"df_norm 缺少必要列：{col}")
    for m in metrics:
        if m not in df_norm.columns:
            raise ValueError(f"df_norm 缺少指标列：{m}")

    kinds = [k for k in ["q", "k", "v"] if k in set(df_norm["kind"].tolist())]
    if not kinds:
        raise ValueError("df_norm 中未发现 kind∈{q,k,v}")

    layers = _ensure_sorted_layers(df_norm)
    per_kind_score, overall_score = _compute_layer_scores(df_norm, metrics, kinds=kinds)

    mark_layers = [int(x) for x in (mark_layers or [])]
    mark_layers = sorted({x for x in mark_layers if x in set(layers)})

    topk = int(topk)
    if topk <= 0:
        topk_layers: list[int] = []
    else:
        topk_layers = (
            overall_score.sort_values(ascending=False)
            .head(min(topk, len(layers)))
            .index.astype(int)
            .tolist()
        )

    use_zh = _try_enable_cjk_font()

    # 风格：尽量“论文友好”，不引入额外依赖。
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        pass

    colors: dict[str, str] = {"q": "#1f77b4", "k": "#ff7f0e", "v": "#2ca02c"}
    labels: dict[str, str] = {"q": "Q", "k": "K", "v": "V"}

    n_rows = 1 + len(metrics)
    fig_h = max(4.2, 1.75 * n_rows)
    fig, axes = plt.subplots(n_rows, 1, figsize=(10.5, fig_h), sharex=True)
    if n_rows == 1:
        axes = [axes]

    # (1) 顶部：综合分数（更直接、更可解释）
    ax0 = axes[0]
    for kind in kinds:
        y = per_kind_score[kind].reindex(layers).astype(float).tolist()
        ax0.plot(
            layers,
            y,
            linewidth=1.6,
            alpha=0.85,
            color=colors[kind],
            label=(f"{labels[kind]} 平均分" if use_zh else f"{labels[kind]} mean"),
        )
    ax0.plot(
        layers,
        overall_score.reindex(layers).astype(float).tolist(),
        linewidth=2.2,
        color="#111111",
        label=("总体平均分" if use_zh else "Overall mean"),
    )
    ax0.set_ylabel("综合分数" if use_zh else "Score")
    ax0.set_ylim(-0.05, 1.05)
    ax0.legend(loc="upper right", ncol=min(4, 1 + len(kinds)), fontsize=9)

    # 标注 Top-k 与指定层
    for x in topk_layers:
        ax0.axvline(x, color="#999999", linestyle="--", linewidth=1.0, alpha=0.25, zorder=0)
    for x in mark_layers:
        ax0.axvline(x, color="#d62728", linestyle="--", linewidth=1.4, alpha=0.55, zorder=0)
    if topk_layers:
        y0 = overall_score.reindex(topk_layers).astype(float)
        ax0.scatter(topk_layers, y0.tolist(), marker="*", s=90, color="#111111", zorder=5)

    # (2) 各指标：Q/K/V 折线
    for ax, m in zip(axes[1:], metrics, strict=True):
        for kind in kinds:
            sub = df_norm[df_norm["kind"] == kind].sort_values("layer")
            y = sub[m].astype(float).tolist()
            ax.plot(layers, y, linewidth=1.5, alpha=0.9, color=colors[kind], label=labels[kind])

        # 视觉参考：Top-k 竖线（浅）+ 指定层竖线（红）
        for x in topk_layers:
            ax.axvline(x, color="#999999", linestyle="--", linewidth=1.0, alpha=0.18, zorder=0)
        for x in mark_layers:
            ax.axvline(x, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.45, zorder=0)

        label_map = _METRIC_LABEL_ZH if use_zh else _METRIC_LABEL_EN
        ax.set_ylabel(label_map.get(m, m))
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.legend(loc="upper right", ncol=min(3, len(kinds)), fontsize=9)

        # 可信度补丁：在图内给出 raw 的量级摘要（只放一行，避免喧宾夺主）
        if df_raw is not None and m in df_raw.columns:
            parts: list[str] = []
            for kind in kinds:
                sub_raw = pd.to_numeric(df_raw[df_raw["kind"] == kind][m], errors="coerce").astype(
                    float
                )
                finite = sub_raw.replace([np.inf, -np.inf], np.nan).dropna()
                if finite.empty:
                    parts.append(f"{labels[kind]}: all non-finite")
                    continue
                parts.append(
                    f"{labels[kind]}: min={finite.min():.2g}, med={finite.median():.2g}, max={finite.max():.2g}"
                )
            ax.text(
                0.01,
                0.03,
                ("raw 量级（仅作参考）  " if use_zh else "raw scale (for reference)  ")
                + " | ".join(parts),
                transform=ax.transAxes,
                fontsize=8,
                alpha=0.75,
                ha="left",
                va="bottom",
            )

    axes[-1].set_xlabel("layer")
    # x 轴刻度（减少拥挤）
    if len(layers) > 1:
        step = 2 if len(layers) <= 32 else 4
        axes[-1].set_xticks(list(range(layers[0], layers[-1] + 1, step)))

    if use_zh:
        note = (
            "归一化：对每个 kind(Q/K/V) 在所有层上做 min-max → [0,1]；"
            "综合分数=mean_kind(mean_metrics(metric_norm))；"
            f"Top-{min(topk, len(layers))}={topk_layers}"
        )
    else:
        note = (
            "Normalization: min-max per kind(Q/K/V) across layers → [0,1]; "
            "Score=mean_kind(mean_metrics(metric_norm)); "
            f"Top-{min(topk, len(layers))}={topk_layers}"
        )
    if mark_layers:
        note += f"；指定层(红线)={mark_layers}" if use_zh else f"; marked layers(red)={mark_layers}"
    fig.text(0.01, 0.01, note, fontsize=8, alpha=0.85, ha="left", va="bottom")

    if title:
        fig.suptitle(title, fontsize=12, y=0.995)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.02, 1, 0.985))
    fig.savefig(out_path, dpi=250)
    plt.close(fig)
