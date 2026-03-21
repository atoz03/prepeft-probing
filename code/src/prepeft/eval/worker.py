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


def _pick_task_from_cfg(cfg: dict[str, Any], *, bench: str) -> EvalTask:
    e = cfg["eval"]
    bench_l = str(bench).lower()

    if "benches" in e:
        for item in list(e["benches"]):
            if str(item.get("bench", "")).lower() != bench_l:
                continue
            return EvalTask(
                bench=bench_l,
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
    raise ValueError(f"配置中未找到 bench={bench_l}（请检查 eval.benches）")


def run_eval_worker(
    *,
    config_path: str,
    run_dir: Path,
    bench: str,
    repeat: int,
    seed: int,
    num_shards: int = 1,
    shard_index: int = 0,
    total: int | None = None,
    resume: bool = False,
) -> None:
    """
    单个 worker：只跑一个 bench（可按行分片），用于多卡数据并行。
    """
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)
    ensure_artifacts(run_dir)

    task = _pick_task_from_cfg(cfg, bench=bench)
    task = EvalTask(
        **{**task.__dict__, "num_shards": int(num_shards), "shard_index": int(shard_index)}
    )

    m = cfg["model"]
    if str(m.get("type")) != "internvl2_hf":
        raise ValueError("eval.worker 目前仅支持 model.type=internvl2_hf")

    chat = InternVL2Chat(
        InternVL2Config(
            snapshot_dir=str(m["snapshot_dir"]),
            device=str(m.get("device", "cuda")),
            dtype=str(m.get("dtype", "bfloat16")),
            max_num_tiles=int(m.get("max_num_tiles", 12)),
            image_size=int(m.get("image_size", 448)),
        )
    )

    metrics_path = run_dir / "metrics.jsonl"
    progress_path = run_dir / "progress.json"

    # 进度刷新频率：
    # - 总样本很小（例如 limit_examples 分片后每 shard 只有几十条）时，
    #   若固定 200 会导致 progress.json 长时间不更新，主控显示“0/total”。
    # - 总样本很大时仍保持 200，避免频繁写盘。
    if total is None:
        progress_every = 200
    else:
        t = max(1, int(total))
        progress_every = max(1, min(200, t // 10))

    summary = run_eval_tasks(
        chat_fn=lambda image, question, max_tokens: chat.chat(
            image, question, max_new_tokens=int(max_tokens)
        ),
        tasks=[task],
        metrics_path=metrics_path,
        save_predictions_csv=None,
        record_extra={"repeat": int(repeat), "seed": int(seed), "shard": int(shard_index)},
        resume_from_metrics_path=metrics_path if resume else None,
        resume_repeat=int(repeat) if resume else None,
        progress_path=progress_path,
        progress_total=int(total) if total is not None else None,
        progress_every=int(progress_every),
    )

    write_json(run_dir / "summary.json", summary)
    # 便于快速 grep
    bsum = summary["benches"][str(bench).lower()]
    logger.info(
        "worker 完成：bench=%s shard=%d/%d n=%d acc=%.4f run_dir=%s",
        str(bench).lower(),
        int(shard_index),
        int(num_shards),
        int(bsum["n"]),
        float(bsum["acc"]),
        run_dir,
    )
