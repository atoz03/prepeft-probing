from __future__ import annotations

from prepeft.eval.datasets import DatasetSpec, _row_to_examples


def test_generic_parser_mcq_answer_index() -> None:
    spec = DatasetSpec(bench="generic", split="train", hf_id="dummy")
    row = {
        # 1x1 PNG（base64），避免依赖本机 PIL 对 bytes 解码的差异
        "image": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mP8z/CfHgAGgwJ/lwZpWQAAAABJRU5ErkJggg==",
        "question": "Q?",
        "choices": ["A", "B", "C"],
        "answer": 1,
    }
    ex = _row_to_examples(spec, row, 0)
    assert len(ex) == 1
    assert ex[0].question == "Q?"
    assert ex[0].answer == "B"


def test_generic_parser_caption_only() -> None:
    spec = DatasetSpec(bench="generic", split="train", hf_id="dummy")
    row = {
        "image": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mP8z/CfHgAGgwJ/lwZpWQAAAABJRU5ErkJggg==",
        "caption": "a cat",
    }
    ex = _row_to_examples(spec, row, 0)
    assert len(ex) == 1
    assert ex[0].question == "请描述这张图像。"
    assert ex[0].answer == "a cat"
