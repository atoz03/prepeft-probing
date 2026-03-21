from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from prepeft.eval.internvl2 import InternVL2Chat, InternVL2Config
from prepeft.eval.runner import EvalTask, run_eval_tasks
from prepeft.utils.io import (
    ensure_artifacts,
    load_yaml_with_inherits,
    write_config_snapshot,
    write_json,
)

logger = logging.getLogger(__name__)

_DEFAULT_ALL_TASKS = [
    EvalTask(bench="chartqa", hf_id="HuggingFaceM4/ChartQA", split="test", max_new_tokens=64),
    EvalTask(
        bench="ocr_vqa", hf_id="howard-hou/OCR-VQA", split="test", streaming=True, max_new_tokens=64
    ),
    EvalTask(
        bench="hallusionbench", hf_id="lmms-lab/HallusionBench", split="image", max_new_tokens=16
    ),
    EvalTask(
        bench="scienceqa",
        hf_id="lmms-lab/ScienceQA",
        subset="ScienceQA-IMG",
        split="test",
        max_new_tokens=16,
    ),
    EvalTask(bench="realworldqa", hf_id="lmms-lab/RealWorldQA", split="test", max_new_tokens=16),
    EvalTask(bench="mmbench", hf_id="HuggingFaceM4/MMBench", split="validation", max_new_tokens=16),
    EvalTask(bench="mmstar", hf_id="Lin-Chen/MMStar", split="val", max_new_tokens=16),
]


def run_eval(config_path: str, run_dir: Path, *, resume: bool = False) -> None:
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)
    artifacts = ensure_artifacts(run_dir)

    e = cfg["eval"]
    metrics_path = run_dir / "metrics.jsonl"
    resume_enabled = bool(resume) or bool(e.get("resume", False))

    tasks: list[EvalTask] = []
    if str(e.get("bench", "")).lower() == "all" and "benches" not in e:
        tasks = list(_DEFAULT_ALL_TASKS)
    elif "benches" in e:
        for item in list(e["benches"]):
            tasks.append(
                EvalTask(
                    bench=str(item["bench"]),
                    hf_id=str(item["hf_id"]) if item.get("hf_id") is not None else None,
                    local_dir=str(item["local_dir"]) if item.get("local_dir") is not None else None,
                    cache_dir=str(item["cache_dir"]) if item.get("cache_dir") is not None else None,
                    split=str(item.get("split", "test")),
                    subset=item.get("subset"),
                    streaming=bool(item.get("streaming", False)),
                    limit=int(item["limit"]) if item.get("limit") is not None else None,
                    limit_examples=int(item["limit_examples"])
                    if item.get("limit_examples") is not None
                    else None,
                    max_new_tokens=int(item.get("max_new_tokens", 64)),
                )
            )
    else:
        tasks = [
            EvalTask(
                bench=str(e["bench"]),
                hf_id=str(e["hf_id"]) if e.get("hf_id") is not None else None,
                local_dir=str(e["local_dir"]) if e.get("local_dir") is not None else None,
                cache_dir=str(e["cache_dir"]) if e.get("cache_dir") is not None else None,
                split=str(e.get("split", "test")),
                subset=e.get("subset"),
                streaming=bool(e.get("streaming", False)),
                limit=int(e["limit"]) if e.get("limit") is not None else None,
                max_new_tokens=int(e.get("max_new_tokens", 64)),
            )
        ]

    m = cfg["model"]
    if str(m.get("type")) != "internvl2_hf":
        raise ValueError("eval.run 目前仅支持 model.type=internvl2_hf")
    chat = InternVL2Chat(
        InternVL2Config(
            snapshot_dir=str(m["snapshot_dir"]),
            device=str(m.get("device", "cpu")),
            dtype=str(m.get("dtype", "bfloat16")),
            max_num_tiles=int(m.get("max_num_tiles", 12)),
            image_size=int(m.get("image_size", 448)),
        )
    )

    repeats = int(e.get("repeats", 1))
    base_seed = int(cfg.get("seed", 1234))

    runs = []
    for r in range(repeats):
        # 评测默认 deterministic，但不同硬件/并行下仍可能有微小差异；重复用于稳健统计
        summary_r: dict[str, Any] = run_eval_tasks(
            chat_fn=lambda image, question, max_tokens: chat.chat(
                image, question, max_new_tokens=int(max_tokens)
            ),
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

    agg = {"overall": {}, "benches": {}, "repeats": repeats, "runs": runs}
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
        "评测完成：overall_acc_median=%.4f run_dir=%s", float(agg["overall"]["acc_median"]), run_dir
    )
