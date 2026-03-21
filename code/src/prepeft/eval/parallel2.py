from __future__ import annotations

from pathlib import Path

from prepeft.eval.parallel import run_eval_parallel


def run_eval_parallel2(
    *,
    config_path: str,
    run_dir: Path,
    gpus: str | None = None,
    ocr_shards: int | None = None,
    gpu_slots: int = 1,
    resume: bool = False,
    force: bool = False,
) -> None:
    """
    eval.parallel2：复用原有并行调度逻辑，仅把 worker 命令切换为 eval.worker2。
    """
    run_eval_parallel(
        config_path=config_path,
        run_dir=run_dir,
        gpus=gpus,
        ocr_shards=ocr_shards,
        gpu_slots=gpu_slots,
        resume=resume,
        force=force,
        worker_cmd="eval.worker2",
    )
