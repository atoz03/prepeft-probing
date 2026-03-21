from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from prepeft.eval.chat_factory import build_chat_fn_from_model_cfg
from prepeft.eval.runner import run_eval_tasks
from prepeft.eval.tasks import build_eval_tasks
from prepeft.utils.io import (
    ensure_artifacts,
    load_yaml_with_inherits,
    write_config_snapshot,
    write_json,
)

logger = logging.getLogger(__name__)


def run_eval2(config_path: str, run_dir: Path, *, resume: bool = False) -> None:
    """
    eval.run2：在不破坏历史 InternVL2 入口的前提下，新增支持 Qwen2.5-VL 的评测入口。
    - model.type: internvl2_hf / qwen25_vl_hf
    """
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)
    artifacts = ensure_artifacts(run_dir)

    e = cfg["eval"]
    metrics_path = run_dir / "metrics.jsonl"
    resume_enabled = bool(resume) or bool(e.get("resume", False))

    tasks = build_eval_tasks(dict(e))

    chat_fn = build_chat_fn_from_model_cfg(dict(cfg["model"]))

    repeats = int(e.get("repeats", 1))
    base_seed = int(cfg.get("seed", 1234))

    runs: list[dict[str, Any]] = []
    for r in range(repeats):
        summary_r: dict[str, Any] = run_eval_tasks(
            chat_fn=chat_fn,
            tasks=tasks,
            metrics_path=metrics_path,
            save_predictions_csv=str(
                artifacts.tables_dir
                / ("eval_predictions.csv" if repeats == 1 else f"eval_predictions_r{r}.csv")
            )
            if (repeats == 1) or bool(e.get("save_predictions", False))
            else None,
            record_extra={"repeat": r, "seed": base_seed + 1000 * r},
            resume_from_metrics_path=metrics_path if resume_enabled else None,
            resume_repeat=r if resume_enabled else None,
        )
        runs.append(summary_r)

    if repeats == 1:
        out = runs[0]
        write_json(run_dir / "summary.json", out)
        logger.info("评测完成：overall_acc=%.4f run_dir=%s", float(out["overall"]["acc"]), run_dir)
        return

    from prepeft.utils.stats import iqr, median  # noqa: PLC0415

    benches = set()
    for r in runs:
        benches.update(r.get("benches", {}).keys())

    agg: dict[str, Any] = {"overall": {}, "benches": {}, "repeats": repeats, "runs": runs}
    overall_accs = [float(r["overall"]["acc"]) for r in runs]
    agg["overall"] = {
        "acc_median": median(overall_accs),
        "acc_iqr": iqr(overall_accs),
        "acc_runs": overall_accs,
        "n_runs": [int(r["overall"]["n"]) for r in runs],
    }
    for b in sorted(benches):
        accs = [float(r["benches"][b]["acc"]) for r in runs if b in r.get("benches", {})]
        agg["benches"][b] = {"acc_median": median(accs), "acc_iqr": iqr(accs), "acc_runs": accs}

    write_json(run_dir / "summary.json", agg)
    logger.info(
        "评测完成：overall_acc_median=%.4f run_dir=%s",
        float(agg["overall"]["acc_median"]),
        run_dir,
    )
