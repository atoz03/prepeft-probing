from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from prepeft.utils.io import ensure_artifacts, load_yaml_with_inherits, write_config_snapshot
from prepeft.utils.stats import median

logger = logging.getLogger(__name__)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_layer_bench_medians(layer_runs: list[dict[str, Any]]) -> dict[str, float]:
    # layer_runs: [{repeat, eval:{benches:{bench:{acc}}}} ...]
    by_bench: dict[str, list[float]] = {}
    for r in layer_runs:
        benches = (r.get("eval") or {}).get("benches", {})
        for b, s in benches.items():
            by_bench.setdefault(b, []).append(float(s.get("acc", 0.0)))
    return {b: median(v) for b, v in by_bench.items()}


def plot_radar_from_peft_layerwise(
    summary: dict[str, Any], *, out_path: Path, layers: list[int] | None = None
) -> None:
    base = summary.get("base") or {}
    base_benches = base.get("benches") or {}
    bench_names = list(sorted(base_benches.keys()))
    if not bench_names:
        raise ValueError("summary.base.benches 为空：无法画雷达图")

    series: list[tuple[str, list[float]]] = []
    series.append(("base", [float(base_benches[b]["acc"]) for b in bench_names]))

    results = summary.get("results") or {}
    if layers is None:
        # 默认选 top-1：按 bench acc 均值最高
        scored = []
        for layer_str, runs in results.items():
            med = _extract_layer_bench_medians(list(runs))
            if not med:
                continue
            mean_acc = float(np.mean([med[b] for b in bench_names if b in med]))
            scored.append((int(layer_str), mean_acc))
        scored.sort(key=lambda x: x[1], reverse=True)
        if scored:
            layers = [scored[0][0]]
        else:
            layers = []

    for layer in layers:
        runs = results.get(str(layer))
        if not runs:
            continue
        med = _extract_layer_bench_medians(list(runs))
        values = [float(med.get(b, 0.0)) for b in bench_names]
        series.append((f"layer_{layer}", values))

    # 雷达图
    angles = np.linspace(0, 2 * np.pi, len(bench_names), endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(7, 7))
    ax = plt.subplot(111, polar=True)

    for name, vals in series:
        data = vals + vals[:1]
        ax.plot(angles, data, linewidth=2, label=name)
        ax.fill(angles, data, alpha=0.08)

    ax.set_thetagrids(np.degrees(angles[:-1]), bench_names)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Radar (accuracy)", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_plot_radar(config_path: str, run_dir: Path) -> None:
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)
    artifacts = ensure_artifacts(run_dir)

    p = cfg["plot"]
    input_run_dir = Path(str(p["input_run_dir"])).expanduser().resolve()
    summary_path = input_run_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"未找到 summary.json：{summary_path}")
    summary = _load_json(summary_path)

    layers = p.get("layers")
    layers_list = [int(x) for x in layers] if layers is not None else None
    out_name = str(p.get("out_name", "radar.pdf"))
    out_path = artifacts.plots_dir / out_name

    kind = str(p.get("kind", "peft_layerwise")).lower()
    if kind != "peft_layerwise":
        raise ValueError("plot.radar 目前仅支持 kind=peft_layerwise")
    plot_radar_from_peft_layerwise(summary, out_path=out_path, layers=layers_list)
    logger.info("雷达图生成完成：%s", out_path)
