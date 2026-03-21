from __future__ import annotations

from prepeft.stats.leak import _compute_leak_for_train, _compute_text_hash, _EvalRecord, _TrainIndex


def test_text_hash_match_counts() -> None:
    # 构造一个最小 train index（仅文本命中）
    th1 = _compute_text_hash("Q1", "A1")
    th2 = _compute_text_hash("Q2", "A2")
    train = _TrainIndex(
        name="t",
        n=2,
        text_hashes={th1, th2},
        image_hashes=set(),
        text_hash_to_any_id={th1: "train1", th2: "train2"},
        image_hash_to_any_id={},
        text_dup_counts={},
        image_dup_counts={},
    )

    eval_records = [
        _EvalRecord(
            bench="mmstar",
            example_id="e1",
            text_hash=_compute_text_hash("Q1", "A1"),
            image_hash=None,
            question="Q1",
            answer="A1",
        ),
        _EvalRecord(
            bench="mmstar",
            example_id="e2",
            text_hash=_compute_text_hash("QX", "AX"),
            image_hash=None,
            question="QX",
            answer="AX",
        ),
        _EvalRecord(
            bench="chartqa",
            example_id="e3",
            text_hash=_compute_text_hash("Q2", "A2"),
            image_hash=None,
            question="Q2",
            answer="A2",
        ),
    ]

    rows, samples = _compute_leak_for_train(
        train=train,
        eval_records=eval_records,
        by_text=True,
        by_image=False,
        sample_topk=10,
    )

    rows_by_bench = {r["bench"]: r for r in rows}
    assert rows_by_bench["mmstar"]["total"] == 2
    assert rows_by_bench["mmstar"]["hit_text"] == 1
    assert rows_by_bench["mmstar"]["hit_any"] == 1

    assert rows_by_bench["chartqa"]["total"] == 1
    assert rows_by_bench["chartqa"]["hit_text"] == 1
    assert rows_by_bench["chartqa"]["hit_any"] == 1

    assert len(samples) == 2
    assert {s["eval_example_id"] for s in samples} == {"e1", "e3"}
