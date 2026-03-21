from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from prepeft.metrics.matrix_stats import compute_metrics
from prepeft.metrics.normalize import min_max
from prepeft.model.locate_modules import iter_qkv_linears
from prepeft.model.toy import ToyTransformerClassifier
from prepeft.plot.qkv_metrics import plot_qkv_metrics
from prepeft.stats.qkv_internvl2_hf import iter_internvl2_qkv_weights
from prepeft.stats.qkv_qwen25vl_hf import iter_qwen25vl_qkv_weights
from prepeft.utils.io import (
    ensure_artifacts,
    load_yaml_with_inherits,
    write_config_snapshot,
    write_json,
)
from prepeft.utils.seed import set_seed

logger = logging.getLogger(__name__)


def _build_model(cfg: dict[str, Any]) -> torch.nn.Module:
    m = cfg["model"]
    if m["type"] != "toy":
        raise ValueError("stats.qkv 的 _build_model 仅用于 toy；InternVL2 走权重直读路径")
    return ToyTransformerClassifier(
        n_layers=int(m["n_layers"]),
        d_model=int(m["d_model"]),
        n_heads=int(m["n_heads"]),
        d_ff=int(m["d_ff"]),
        n_classes=int(m["n_classes"]),
    )


def run_qkv_stats(config_path: str, run_dir: Path) -> None:
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)
    artifacts = ensure_artifacts(run_dir)

    seed = int(cfg.get("seed", 1234))
    set_seed(seed)

    stat_cfg = cfg.get("stats", {})
    metrics: list[str] = list(stat_cfg.get("metrics", ["variance", "l2", "cond"]))
    do_norm = bool(stat_cfg.get("normalize", True))
    do_plot = bool(stat_cfg.get("plot", True))
    plot_topk = int(stat_cfg.get("plot_topk", 5))
    plot_mark_layers = list(stat_cfg.get("plot_mark_layers", []))
    plot_title = stat_cfg.get("plot_title", None)

    rows: list[dict[str, Any]] = []
    model_cfg = cfg.get("model", {})
    model_type = str(model_cfg.get("type", "toy"))

    if model_type == "toy":
        model = _build_model(cfg).to(cfg.get("device", "cpu"))
        model.eval()
        for loc in iter_qkv_linears(model):
            w = loc.module.weight.detach().float().cpu().numpy()
            m = compute_metrics(w, metrics=metrics)
            rows.append({"layer": loc.layer_idx, "kind": loc.kind, "name": loc.name, **m})
    elif model_type == "internvl2_hf":
        snapshot_dir = str(model_cfg["snapshot_dir"])
        for layer_idx, kind, name, w in iter_internvl2_qkv_weights(snapshot_dir):
            m = compute_metrics(w, metrics=metrics)
            rows.append({"layer": layer_idx, "kind": kind, "name": name, **m})
    elif model_type in {"qwen25_vl_hf", "qwen2_5_vl_hf"}:
        snapshot_dir = str(model_cfg["snapshot_dir"])
        for layer_idx, kind, name, w in iter_qwen25vl_qkv_weights(snapshot_dir):
            m = compute_metrics(w, metrics=metrics)
            rows.append({"layer": layer_idx, "kind": kind, "name": name, **m})
    else:
        raise ValueError(
            f"未知 model.type：{model_type}（支持：toy / internvl2_hf / qwen25_vl_hf）"
        )

    df = pd.DataFrame(rows).sort_values(["layer", "kind"]).reset_index(drop=True)
    raw_path = artifacts.tables_dir / "qkv_metrics_raw.csv"
    df.to_csv(raw_path, index=False)

    summary: dict[str, Any] = {"metrics": metrics, "normalize": do_norm, "raw_csv": str(raw_path)}

    if do_norm:
        df_norm = df.copy()
        for kind in ["q", "k", "v"]:
            mask = df_norm["kind"] == kind
            for m in metrics:
                df_norm.loc[mask, m] = min_max(df_norm.loc[mask, m].astype(float).tolist())
        norm_path = artifacts.tables_dir / "qkv_metrics_norm.csv"
        df_norm.to_csv(norm_path, index=False)
        summary["norm_csv"] = str(norm_path)

        if do_plot:
            plot_path = artifacts.plots_dir / "normalized_qkvweights_metrics_1.pdf"
            if plot_title is None:
                if model_type == "internvl2_hf":
                    plot_title = "InternVL2: visual fused QKV weight metrics (normalized)"
                elif model_type in {"qwen25_vl_hf", "qwen2_5_vl_hf"}:
                    plot_title = "Qwen2.5-VL: visual fused QKV weight metrics (normalized)"
                else:
                    plot_title = "QKV weight metrics (normalized)"
            plot_qkv_metrics(
                df_norm=df_norm,
                df_raw=df,
                metrics=metrics,
                out_path=plot_path,
                title=str(plot_title) if plot_title else None,
                topk=plot_topk,
                mark_layers=[int(x) for x in plot_mark_layers],
            )
            summary["plot_pdf"] = str(plot_path)
            summary["plot_topk"] = plot_topk
            summary["plot_mark_layers"] = plot_mark_layers
            summary["plot_title"] = plot_title

    write_json(run_dir / "summary.json", summary)
    logger.info("QKV 统计完成：%s", run_dir)
