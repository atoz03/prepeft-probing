from __future__ import annotations

import csv
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

from prepeft.eval.datasets import DatasetSpec, iter_examples
from prepeft.eval.scoring import auto_match, chartqa_match, exact_match

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalTask:
    bench: str
    hf_id: str | None = None
    split: str = "test"
    subset: str | None = None
    streaming: bool = False
    # 复用本地数据：
    # - local_dir：datasets.load_from_disk 的目录（OpenCompass 常见）
    # - cache_dir：datasets.load_dataset 的 cache_dir（复用已下载缓存）
    local_dir: str | None = None
    cache_dir: str | None = None
    limit: int | None = None
    # 限制展开后的 EvalExample 数（例如 OCR-VQA 每行可能展开成多条 QA）
    limit_examples: int | None = None
    max_new_tokens: int = 64
    # 数据并行（按“行”分片；OCR-VQA 会把一行展开成多条 QA）
    num_shards: int = 1
    shard_index: int = 0


class _AccCounter:
    def __init__(self) -> None:
        self.n = 0
        self.correct = 0

    def update(self, ok: bool) -> None:
        self.n += 1
        self.correct += 1 if ok else 0

    def acc(self) -> float:
        return float(self.correct / max(self.n, 1))


_BUCKET_KEYS = ["category", "l2_category", "subcategory", "subject", "grade"]


def _load_resume_state(
    metrics_path: Path, *, resume_repeat: int | None
) -> tuple[
    _AccCounter,
    dict[str, set[str]],
    dict[str, _AccCounter],
    dict[str, dict[str, dict[str, _AccCounter]]],
]:
    """
    从已存在的 metrics.jsonl 恢复断点信息：
    - overall / bench 级别累计（n / correct）
    - 常见维度的 bucket 累计
    - (bench, id) 的已完成集合，用于跳过重复推理
    """
    overall = _AccCounter()
    seen_by_bench: dict[str, set[str]] = {}
    bench_counters: dict[str, _AccCounter] = {}
    bucket_counters: dict[str, dict[str, dict[str, _AccCounter]]] = {}

    if not metrics_path.exists():
        return overall, seen_by_bench, bench_counters, bucket_counters

    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001
                continue

            if resume_repeat is not None:
                try:
                    if int(rec.get("repeat")) != int(resume_repeat):
                        continue
                except Exception:  # noqa: BLE001
                    continue

            bench = str(rec.get("bench", "")).lower()
            ex_id = rec.get("id")
            if not bench or ex_id is None:
                continue
            ex_id_s = str(ex_id)
            ok = bool(rec.get("correct"))

            overall.update(ok)
            bench_counters.setdefault(bench, _AccCounter()).update(ok)
            seen_by_bench.setdefault(bench, set()).add(ex_id_s)

            meta = rec.get("meta") or {}
            if not isinstance(meta, dict):
                continue
            bc = bucket_counters.setdefault(bench, {k: {} for k in _BUCKET_KEYS})
            for k in _BUCKET_KEYS:
                v = meta.get(k)
                if v is None:
                    continue
                bc[k].setdefault(str(v), _AccCounter()).update(ok)

    return overall, seen_by_bench, bench_counters, bucket_counters


def run_eval_tasks(
    *,
    chat_fn: Callable[[Any | None, str, int], str],
    tasks: list[EvalTask],
    metrics_path=None,
    save_predictions_csv: str | None = None,
    record_extra: dict[str, Any] | None = None,
    resume_from_metrics_path: str | Path | None = None,
    resume_repeat: int | None = None,
    progress_path: str | Path | None = None,
    progress_total: int | None = None,
    progress_every: int = 200,
) -> dict[str, Any]:
    """
    运行一组 benchmark 评测任务。
    - chat_fn(image, question, max_new_tokens) -> prediction
    - metrics_path：逐样本结果写入 jsonl（便于追踪与复算）
    """
    summary: dict[str, Any] = {"benches": {}}
    overall = _AccCounter()
    seen_by_bench: dict[str, set[str]] = {}
    bench_counters: dict[str, _AccCounter] = {}
    bucket_counters_by_bench: dict[str, dict[str, dict[str, _AccCounter]]] = {}

    if resume_from_metrics_path is not None:
        mp = Path(resume_from_metrics_path)
        overall, seen_by_bench, bench_counters, bucket_counters_by_bench = _load_resume_state(
            mp, resume_repeat=resume_repeat
        )
        logger.info(
            "断点续跑：repeat=%s 已完成样本=%d",
            str(resume_repeat) if resume_repeat is not None else "all",
            overall.n,
        )

    metrics_f = None
    if metrics_path is not None:
        metrics_f = Path(metrics_path).open("a", encoding="utf-8")

    csv_f = None
    csv_writer: csv.DictWriter | None = None
    if save_predictions_csv is not None:
        csv_f = Path(save_predictions_csv).open("w", encoding="utf-8", newline="")
        fields = ["bench", "id", "question", "prediction", "answer", "correct", "meta"]
        if record_extra:
            for k in record_extra.keys():
                if k not in fields:
                    fields.append(k)
        csv_writer = csv.DictWriter(csv_f, fieldnames=fields, extrasaction="ignore")
        csv_writer.writeheader()

    since_flush = 0
    progress_p: Path | None = Path(progress_path) if progress_path is not None else None

    def _write_progress(*, bench: str, n_done: int, n_correct: int) -> None:
        if progress_p is None:
            return
        progress_p.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "bench": bench,
            "n_done": int(n_done),
            "n_correct": int(n_correct),
            "acc": float(n_correct / max(n_done, 1)),
            "total": int(progress_total) if progress_total is not None else None,
        }
        progress_p.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")

    try:
        for task in tasks:
            bench = str(task.bench).lower()
            ds = DatasetSpec(
                bench=bench,
                split=str(task.split),
                hf_id=str(task.hf_id) if task.hf_id is not None else None,
                local_dir=str(task.local_dir) if task.local_dir is not None else None,
                subset=task.subset,
                streaming=bool(task.streaming),
                cache_dir=str(task.cache_dir) if task.cache_dir is not None else None,
            )

            seen_ids = seen_by_bench.get(bench, set())
            bench_counter = bench_counters.get(bench) or _AccCounter()
            bench_counters[bench] = bench_counter
            bucket_counters = bucket_counters_by_bench.get(bench) or {k: {} for k in _BUCKET_KEYS}
            bucket_counters_by_bench[bench] = bucket_counters

            rows_iter = iter_examples(
                ds,
                limit=int(task.limit) if task.limit is not None else None,
                limit_examples=int(task.limit_examples)
                if task.limit_examples is not None
                else None,
                num_shards=int(task.num_shards),
                shard_index=int(task.shard_index),
            )
            for ex in tqdm(rows_iter, desc=f"eval={bench}"):
                if ex.example_id in seen_ids:
                    continue
                pred = chat_fn(ex.image, ex.question, int(task.max_new_tokens))
                meta = ex.meta or {}

                if bench == "chartqa":
                    ok = chartqa_match(pred, ex.answer, golds=meta.get("gold_answers"))
                elif bench == "ocr_vqa":
                    ok = exact_match(pred, ex.answer)
                else:
                    ok = auto_match(pred, ex.answer)

                rec: dict[str, Any] = {
                    "bench": bench,
                    "id": ex.example_id,
                    "question": ex.question,
                    "prediction": pred,
                    "answer": ex.answer,
                    "correct": ok,
                    "meta": meta,
                }
                if record_extra:
                    rec.update(record_extra)

                bench_counter.update(ok)
                overall.update(ok)
                seen_ids.add(ex.example_id)

                for k, buckets in bucket_counters.items():
                    v = meta.get(k)
                    if v is None:
                        continue
                    buckets.setdefault(str(v), _AccCounter()).update(ok)

                if metrics_f is not None:
                    metrics_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

                if csv_writer is not None:
                    csv_row = dict(rec)
                    csv_row["meta"] = json.dumps(meta, ensure_ascii=False)
                    csv_writer.writerow(csv_row)

                since_flush += 1
                if since_flush >= max(1, int(progress_every)):
                    since_flush = 0
                    if metrics_f is not None:
                        metrics_f.flush()
                    if csv_f is not None:
                        csv_f.flush()
                    _write_progress(
                        bench=bench, n_done=bench_counter.n, n_correct=bench_counter.correct
                    )

            logger.info(
                "评测完成：bench=%s n=%d acc=%.4f", bench, bench_counter.n, bench_counter.acc()
            )
            _write_progress(bench=bench, n_done=bench_counter.n, n_correct=bench_counter.correct)

            bench_sum: dict[str, Any] = {
                "bench": bench,
                "n": bench_counter.n,
                "n_correct": bench_counter.correct,
                "acc": bench_counter.acc(),
            }
            for k, buckets in bucket_counters.items():
                if not buckets:
                    continue
                bench_sum[f"acc_by_{k}"] = {kk: vv.acc() for kk, vv in buckets.items()}
                bench_sum[f"counts_by_{k}"] = {
                    kk: {"n": vv.n, "n_correct": vv.correct} for kk, vv in buckets.items()
                }
            summary["benches"][bench] = bench_sum

        # 全局汇总：按样本总体 accuracy（不做基准加权）
        summary["overall"] = {"n": overall.n, "n_correct": overall.correct, "acc": overall.acc()}
        return summary
    finally:
        if metrics_f is not None:
            metrics_f.flush()
            metrics_f.close()
        if csv_f is not None:
            csv_f.flush()
            csv_f.close()
