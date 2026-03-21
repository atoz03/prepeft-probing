from __future__ import annotations

from typing import Any

from prepeft.eval.runner import EvalTask

_DEFAULT_ALL_TASKS: list[EvalTask] = [
    EvalTask(bench="chartqa", split="test", max_new_tokens=64),
    EvalTask(bench="ocr_vqa", split="test", max_new_tokens=64),
    EvalTask(bench="hallusionbench", split="test", max_new_tokens=32),
    EvalTask(bench="scienceqa", split="test", max_new_tokens=32),
    EvalTask(bench="realworldqa", split="test", max_new_tokens=32),
    EvalTask(bench="mmbench", split="test", max_new_tokens=32),
    EvalTask(bench="mmstar", split="test", max_new_tokens=32),
]


def build_eval_tasks(e: dict[str, Any]) -> list[EvalTask]:
    """
    从 eval 配置构造 EvalTask 列表。

    兼容三种写法：
    1) bench: all（且未显式 benches）→ 使用默认 7bench 列表
    2) benches: [...] → 多个 bench
    3) bench: xxx → 单个 bench
    """
    if str(e.get("bench", "")).lower() == "all" and "benches" not in e:
        return list(_DEFAULT_ALL_TASKS)

    if "benches" in e:
        tasks: list[EvalTask] = []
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
        return tasks

    return [
        EvalTask(
            bench=str(e["bench"]),
            hf_id=str(e["hf_id"]) if e.get("hf_id") is not None else None,
            local_dir=str(e["local_dir"]) if e.get("local_dir") is not None else None,
            cache_dir=str(e["cache_dir"]) if e.get("cache_dir") is not None else None,
            split=str(e.get("split", "test")),
            subset=e.get("subset"),
            streaming=bool(e.get("streaming", False)),
            limit=int(e["limit"]) if e.get("limit") is not None else None,
            limit_examples=int(e["limit_examples"])
            if e.get("limit_examples") is not None
            else None,
            max_new_tokens=int(e.get("max_new_tokens", 64)),
        )
    ]
