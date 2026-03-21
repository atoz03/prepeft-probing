"""
E6（CPU）训练混合 vs 7bench 的去重/泄漏统计。

设计目标：离线、可复现、可追踪；默认以文本 sha256 严格命中为主，
图像 aHash 仅作为粗筛并提供抽样复核材料。
"""

from __future__ import annotations

import csv
import json
import logging
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prepeft.eval.datasets import DatasetSpec, iter_examples
from prepeft.eval.schema import EvalExample
from prepeft.utils.hash import image_ahash_hex, text_hash
from prepeft.utils.io import (
    ensure_artifacts,
    load_yaml_with_inherits,
    write_config_snapshot,
    write_json,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _TrainIndex:
    name: str
    n: int
    text_hashes: set[str]
    image_hashes: set[str]
    text_hash_to_any_id: dict[str, str]
    image_hash_to_any_id: dict[str, str]
    text_dup_counts: dict[str, int]
    image_dup_counts: dict[str, int]


@dataclass(frozen=True)
class _EvalRecord:
    bench: str
    example_id: str
    text_hash: str | None
    image_hash: str | None
    question: str
    answer: str


def _truncate_text(s: str, max_chars: int) -> str:
    s = str(s)
    if max_chars <= 0:
        return ""
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 1] + "…"


def _compute_text_hash(prompt: str, answer: str) -> str:
    # 与 build_mixture 的 compute_hashes 对齐：prompt + "\n" + answer
    return text_hash(f"{prompt}\n{answer}")


def _iter_train_jsonl(path: Path, *, max_examples: int | None = None) -> Iterable[dict[str, Any]]:
    n = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            yield obj
            n += 1
            if max_examples is not None and n >= int(max_examples):
                return


def _load_train_index(cfg: dict[str, Any], *, image_hash_size: int) -> _TrainIndex:
    name = str(cfg.get("name") or "train")
    by_text = bool(cfg.get("by_text", True))
    by_image = bool(cfg.get("by_image", False))
    max_examples = cfg.get("max_examples")

    manifest = cfg.get("manifest")
    jsonl = cfg.get("jsonl")

    if manifest is None and jsonl is None:
        raise ValueError(f"train_set={name} 必须提供 manifest 或 jsonl")

    text_hashes: set[str] = set()
    image_hashes: set[str] = set()
    text_hash_to_any_id: dict[str, str] = {}
    image_hash_to_any_id: dict[str, str] = {}
    text_counts: Counter[str] = Counter()
    image_counts: Counter[str] = Counter()

    n = 0

    if manifest is not None:
        mp = Path(str(manifest)).expanduser().resolve()
        mobj = json.loads(mp.read_text(encoding="utf-8"))
        records = list(mobj.get("records") or [])
        for r in records:
            rid = str(r.get("id") or r.get("example_id") or "")
            th = r.get("text_hash")
            ih = r.get("image_hash")
            if by_text and isinstance(th, str) and th:
                text_hashes.add(th)
                text_counts[th] += 1
                text_hash_to_any_id.setdefault(th, rid)
            if by_image and isinstance(ih, str) and ih:
                image_hashes.add(ih)
                image_counts[ih] += 1
                image_hash_to_any_id.setdefault(ih, rid)
            n += 1
            if max_examples is not None and n >= int(max_examples):
                break
    else:
        jp = Path(str(jsonl)).expanduser().resolve()
        for obj in _iter_train_jsonl(
            jp, max_examples=int(max_examples) if max_examples is not None else None
        ):
            rid = str(obj.get("id") or obj.get("example_id") or "")
            prompt = str(obj.get("prompt") or "")
            answer = str(obj.get("answer") or "")

            if by_text:
                th = _compute_text_hash(prompt, answer)
                text_hashes.add(th)
                text_counts[th] += 1
                text_hash_to_any_id.setdefault(th, rid)

            if by_image:
                img = obj.get("image")
                ih = None
                if isinstance(img, dict) and "b64" in img and img["b64"]:
                    ih = image_ahash_hex(str(img["b64"]), hash_size=int(image_hash_size))
                elif isinstance(img, dict) and "path" in img and img["path"]:
                    ih = image_ahash_hex(str(img["path"]), hash_size=int(image_hash_size))
                if isinstance(ih, str) and ih:
                    image_hashes.add(ih)
                    image_counts[ih] += 1
                    image_hash_to_any_id.setdefault(ih, rid)

            n += 1

    text_dups = {h: int(c) for h, c in text_counts.items() if c > 1}
    image_dups = {h: int(c) for h, c in image_counts.items() if c > 1}
    return _TrainIndex(
        name=name,
        n=int(n),
        text_hashes=text_hashes,
        image_hashes=image_hashes,
        text_hash_to_any_id=text_hash_to_any_id,
        image_hash_to_any_id=image_hash_to_any_id,
        text_dup_counts=text_dups,
        image_dup_counts=image_dups,
    )


def _iter_eval_examples_from_eval_config(
    eval_config_path: str, *, fail_on_missing: bool
) -> Iterable[EvalExample]:
    cfg = load_yaml_with_inherits(eval_config_path)
    eval_cfg = cfg.get("eval", {})
    benches = list(eval_cfg.get("benches") or [])
    if not benches:
        raise ValueError(f"eval_config 没有 benches：{eval_config_path}")

    for b in benches:
        bench = str(b["bench"])
        local_dir = b.get("local_dir")
        hf_id = b.get("hf_id")
        split = str(b.get("split", "test"))
        streaming = bool(b.get("streaming", False))
        cache_dir = b.get("cache_dir")
        subset = b.get("subset")
        limit = b.get("limit")
        limit_examples = b.get("limit_examples")

        if local_dir is not None:
            p = Path(str(local_dir))
            if fail_on_missing and not p.exists():
                raise FileNotFoundError(f"bench={bench} local_dir 不存在：{p}")

        spec = DatasetSpec(
            bench=bench,
            split=split,
            hf_id=str(hf_id) if hf_id is not None else None,
            local_dir=str(local_dir) if local_dir is not None else None,
            subset=str(subset) if subset is not None else None,
            streaming=streaming,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
        yield from iter_examples(
            spec,
            limit=int(limit) if limit is not None else None,
            limit_examples=int(limit_examples) if limit_examples is not None else None,
        )


def _write_counter_csv(path: Path, counter: dict[str, int], id_map: dict[str, str]) -> None:
    rows = sorted(((int(v), str(k)) for k, v in counter.items()), reverse=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["count", "hash", "example_id"])
        w.writeheader()
        for count, h in rows:
            w.writerow({"count": count, "hash": h, "example_id": id_map.get(h, "")})


def _build_eval_records(
    *,
    eval_config_path: str,
    fail_on_missing: bool,
    by_text: bool,
    by_image: bool,
    image_hash_size: int,
    redact_text_max_chars: int,
) -> list[_EvalRecord]:
    records: list[_EvalRecord] = []
    for ex in _iter_eval_examples_from_eval_config(
        eval_config_path, fail_on_missing=fail_on_missing
    ):
        th = _compute_text_hash(str(ex.question), str(ex.answer)) if by_text else None
        ih = None
        if by_image and ex.image is not None:
            try:
                ih = image_ahash_hex(ex.image, hash_size=int(image_hash_size))
            except Exception:  # noqa: BLE001
                ih = None
        records.append(
            _EvalRecord(
                bench=str(ex.bench),
                example_id=str(ex.example_id),
                text_hash=th,
                image_hash=ih if isinstance(ih, str) and ih else None,
                question=_truncate_text(str(ex.question), int(redact_text_max_chars)),
                answer=_truncate_text(str(ex.answer), int(redact_text_max_chars)),
            )
        )
    return records


def _compute_leak_for_train(
    *,
    train: _TrainIndex,
    eval_records: Iterable[_EvalRecord],
    by_text: bool,
    by_image: bool,
    sample_topk: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_bench: dict[str, Counter[str]] = {}
    samples: list[dict[str, Any]] = []

    for ex in eval_records:
        bench = str(ex.bench)
        c = per_bench.setdefault(bench, Counter())
        c["total"] += 1

        hit_text = False
        hit_image = False

        th = ex.text_hash
        if by_text:
            if isinstance(th, str) and th and th in train.text_hashes:
                hit_text = True
                c["hit_text"] += 1

        ih = ex.image_hash
        if by_image and train.image_hashes:
            if isinstance(ih, str) and ih and ih in train.image_hashes:
                hit_image = True
                c["hit_image"] += 1

        if hit_text or hit_image:
            c["hit_any"] += 1
            if len(samples) < int(sample_topk):
                samples.append(
                    {
                        "bench": bench,
                        "eval_example_id": str(ex.example_id),
                        "hit_text": bool(hit_text),
                        "hit_image": bool(hit_image),
                        "eval_text_hash": th,
                        "eval_image_hash": ih,
                        "train_example_id_text": train.text_hash_to_any_id.get(th or "", "")
                        if hit_text
                        else "",
                        "train_example_id_image": train.image_hash_to_any_id.get(ih or "", "")
                        if hit_image
                        else "",
                        "eval_question": str(ex.question),
                        "eval_answer": str(ex.answer),
                    }
                )

    rows: list[dict[str, Any]] = []
    for bench, c in sorted(per_bench.items()):
        total = int(c.get("total", 0))
        hit_text_n = int(c.get("hit_text", 0))
        hit_image_n = int(c.get("hit_image", 0))
        hit_any_n = int(c.get("hit_any", 0))
        rows.append(
            {
                "bench": bench,
                "total": total,
                "hit_text": hit_text_n,
                "hit_image": hit_image_n,
                "hit_any": hit_any_n,
                "ratio_any": float(hit_any_n / max(total, 1)),
                "ratio_text": float(hit_text_n / max(total, 1)),
                "ratio_image": float(hit_image_n / max(total, 1)),
            }
        )

    return rows, samples


def run_stats_leak(config_path: str, run_dir: Path) -> None:
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)
    artifacts = ensure_artifacts(run_dir)

    leak_cfg = cfg.get("stats", {}).get("leak", {})
    eval_config = str(leak_cfg.get("eval_config") or "")
    if not eval_config:
        raise ValueError(
            "stats.leak.eval_config 不能为空（建议复用 eval_all_*_local_ocr1000.yaml）"
        )

    fail_on_missing = bool(leak_cfg.get("fail_on_missing_eval_data", True))
    by_text = bool(leak_cfg.get("by_text", True))
    by_image = bool(leak_cfg.get("by_image", True))
    image_hash_size = int(leak_cfg.get("image_hash_size", 8))
    sample_topk = int(leak_cfg.get("sample_topk", 200))
    redact_text_max_chars = int(leak_cfg.get("redact_text_max_chars", 240))

    train_sets = list(leak_cfg.get("train_sets") or [])
    if not train_sets:
        raise ValueError("stats.leak.train_sets 不能为空")

    # 评测侧：先把 EvalExample 拉成列表（规模可控，避免对每个 train_set 重复读取数据集）
    logger.info(
        "读取 eval_config benches（可能较慢，取决于本地数据集与图片解码速度）：%s", eval_config
    )
    eval_records = _build_eval_records(
        eval_config_path=eval_config,
        fail_on_missing=fail_on_missing,
        by_text=by_text,
        by_image=by_image,
        image_hash_size=image_hash_size,
        redact_text_max_chars=redact_text_max_chars,
    )
    logger.info("eval 样本读取完成：n=%d", len(eval_records))

    summary: dict[str, Any] = {
        "eval_config": eval_config,
        "eval_n": len(eval_records),
        "by_text": by_text,
        "by_image": by_image,
        "image_hash_size": image_hash_size,
        "train_sets": [],
    }

    report_lines: list[str] = []
    report_lines.append("# E6（CPU）训练混合 vs 7bench 去重/泄漏统计报告")
    report_lines.append("")
    report_lines.append(f"- eval_config: `{eval_config}`")
    report_lines.append(f"- eval_n: {len(eval_records)}")
    report_lines.append('- 文本命中: sha256(prompt+"\\n"+answer)（严格）')
    report_lines.append(f"- 图像命中: aHash(hash_size={image_hash_size})（粗筛，可能误报）")
    report_lines.append("")

    for ts in train_sets:
        train = _load_train_index(ts, image_hash_size=image_hash_size)
        logger.info(
            "train_set=%s 加载完成：n=%d text_hashes=%d image_hashes=%d",
            train.name,
            train.n,
            len(train.text_hashes),
            len(train.image_hashes),
        )

        # 训练侧重复统计落表
        text_dup_csv = artifacts.tables_dir / f"train_dup_text_{train.name}.csv"
        _write_counter_csv(text_dup_csv, train.text_dup_counts, train.text_hash_to_any_id)

        image_dup_csv = artifacts.tables_dir / f"train_dup_image_{train.name}.csv"
        _write_counter_csv(image_dup_csv, train.image_dup_counts, train.image_hash_to_any_id)

        # 泄漏统计
        leak_rows, samples = _compute_leak_for_train(
            train=train,
            eval_records=eval_records,
            by_text=by_text,
            by_image=by_image,
            sample_topk=sample_topk,
        )

        leak_csv = artifacts.tables_dir / f"leak_by_bench_{train.name}.csv"
        with leak_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "bench",
                    "total",
                    "hit_text",
                    "hit_image",
                    "hit_any",
                    "ratio_any",
                    "ratio_text",
                    "ratio_image",
                ],
            )
            w.writeheader()
            for r in leak_rows:
                w.writerow(r)

        sample_path = artifacts.tables_dir / f"leak_matches_sample_{train.name}.jsonl"
        if sample_path.exists():
            sample_path.unlink()
        for s in samples:
            with sample_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

        total_any = sum(int(r["hit_any"]) for r in leak_rows)
        total_eval = sum(int(r["total"]) for r in leak_rows)
        summary["train_sets"].append(
            {
                "name": train.name,
                "n": train.n,
                "text_hashes": len(train.text_hashes),
                "image_hashes": len(train.image_hashes),
                "text_dup_clusters": len(train.text_dup_counts),
                "image_dup_clusters": len(train.image_dup_counts),
                "leak_csv": str(leak_csv),
                "sample_jsonl": str(sample_path),
                "total_eval": total_eval,
                "total_hit_any": int(total_any),
                "ratio_hit_any": float(total_any / max(total_eval, 1)),
            }
        )

        report_lines.append(f"## 训练集: {train.name}")
        report_lines.append("")
        report_lines.append(f"- n: {train.n}")
        report_lines.append(
            f"- text_hashes: {len(train.text_hashes)}（dup_clusters={len(train.text_dup_counts)}）"
        )
        report_lines.append(
            f"- image_hashes: {len(train.image_hashes)}"
            f"（dup_clusters={len(train.image_dup_counts)}）"
        )
        report_lines.append(f"- leak_csv: `{leak_csv}`")
        report_lines.append(f"- sample_jsonl: `{sample_path}`")
        report_lines.append(f"- total_hit_any / total_eval: {int(total_any)} / {int(total_eval)}")
        report_lines.append(f"- ratio_hit_any: {float(total_any / max(total_eval, 1)):.6f}")
        report_lines.append("")

    write_json(run_dir / "summary.json", summary)
    report_path = run_dir / "E6_leak_report.md"
    report_path.write_text("\n".join(report_lines).strip() + "\n", encoding="utf-8")
    logger.info("E6 泄漏统计完成：%s", run_dir)
