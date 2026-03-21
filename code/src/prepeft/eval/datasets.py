from __future__ import annotations

import base64
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from prepeft.eval.image_utils import to_pil_image
from prepeft.eval.schema import EvalExample


@dataclass(frozen=True)
class DatasetSpec:
    bench: str
    split: str
    # 两种数据来源二选一：
    # - hf_id（可选配 cache_dir 以复用本地缓存）
    # - local_dir（datasets.save_to_disk / opencompass 等本地目录）
    hf_id: str | None = None
    local_dir: str | None = None
    subset: str | None = None
    streaming: bool = False
    cache_dir: str | None = None
    # 图像读取/表示策略（当前主要用于训练混合构建的接口对齐）
    image_mode: str = "raw"


def _load_rows(spec: DatasetSpec):
    try:
        from datasets import DownloadMode, load_dataset, load_from_disk
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "未安装 datasets。请先执行："
            'cd "code" && "../.venv/bin/python" -m pip install -e ".[bench]"'
        ) from e

    if spec.local_dir:
        # 1) datasets.save_to_disk（OpenCompass 常见）
        if os.path.exists(os.path.join(spec.local_dir, "dataset_dict.json")):
            d = load_from_disk(spec.local_dir)
            # load_from_disk 可能返回 Dataset 或 DatasetDict
            if hasattr(d, "keys"):
                if spec.split in d:
                    ds = d[spec.split]
                else:
                    # split 不存在时，尽量选择第一个可用 split，避免硬崩
                    first = next(iter(d.keys()))
                    ds = d[first]
            else:
                ds = d
        # 2) HuggingFace datasets 的 parquet 落盘（常见：data/*.parquet）
        elif os.path.isdir(os.path.join(spec.local_dir, "data")):
            import glob

            data_dir = os.path.join(spec.local_dir, "data")
            files = sorted(glob.glob(os.path.join(data_dir, f"{spec.split}-*.parquet")))
            if not files:
                # 有些数据集用 validation/val 命名
                aliases = {"val": ["validation"], "validation": ["val"]}
                alts = aliases.get(spec.split, [])
                for alt in alts:
                    files = sorted(glob.glob(os.path.join(data_dir, f"{alt}-*.parquet")))
                    if files:
                        break
            if not files:
                raise FileNotFoundError(
                    f"在本地目录未找到 split={spec.split} 的 parquet：{spec.local_dir}/data"
                )
            ds = load_dataset(
                "parquet",
                data_files={spec.split: files},
                split=spec.split,
                streaming=spec.streaming,
                cache_dir=spec.cache_dir,
            )
        # 3) 某些数据集的 parquet 不在 data/ 下（例如 <name>/train-*.parquet）
        else:
            import glob

            files = sorted(
                glob.glob(
                    os.path.join(spec.local_dir, "**", f"{spec.split}-*.parquet"), recursive=True
                )
            )
            if not files:
                aliases = {"val": ["validation"], "validation": ["val"]}
                alts = aliases.get(spec.split, [])
                for alt in alts:
                    files = sorted(
                        glob.glob(
                            os.path.join(spec.local_dir, "**", f"{alt}-*.parquet"), recursive=True
                        )
                    )
                    if files:
                        spec = DatasetSpec(
                            bench=spec.bench,
                            split=alt,
                            hf_id=spec.hf_id,
                            local_dir=spec.local_dir,
                            subset=spec.subset,
                            streaming=spec.streaming,
                            cache_dir=spec.cache_dir,
                            image_mode=spec.image_mode,
                        )
                        break
            if not files:
                raise FileNotFoundError(
                    "无法识别本地数据格式（既无 dataset_dict.json，也无 data/*.parquet，也未递归发现 split parquet）："
                    f"{spec.local_dir}"
                )
            ds = load_dataset(
                "parquet",
                data_files={spec.split: files},
                split=spec.split,
                streaming=spec.streaming,
                cache_dir=spec.cache_dir,
            )
    else:
        if not spec.hf_id:
            raise ValueError("DatasetSpec 需要提供 hf_id 或 local_dir")
        # 指定 cache_dir 时尽量复用已有缓存，减少重复下载
        ds = load_dataset(
            spec.hf_id,
            spec.subset,
            split=spec.split,
            streaming=spec.streaming,
            cache_dir=spec.cache_dir,
            download_mode=DownloadMode.REUSE_DATASET_IF_EXISTS if spec.cache_dir else None,
        )
    return ds


def iter_examples(
    spec: DatasetSpec,
    limit: int | None = None,
    limit_examples: int | None = None,
    *,
    num_shards: int = 1,
    shard_index: int = 0,
) -> Iterator[EvalExample]:
    """
    以流式方式读取样本并产出 EvalExample（避免全量加载到内存）。

    limit 的语义与历史保持一致：限制“行数”（row 数），而不是展开后的 example 数。
    limit_examples：限制展开后的 EvalExample 数（例如 OCR-VQA 每行可能展开成多条 QA）。
    """
    if num_shards < 1:
        raise ValueError(f"num_shards 必须 >= 1，当前={num_shards}")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard_index 必须在 [0, num_shards) 内：{shard_index}/{num_shards}")

    # 若设置了 limit_examples 且使用了分片（num_shards>1），
    # 这里将“全局总上限”按 shard 均分成“每 shard 上限”，保证总量不超过 limit_examples。
    # 注意：该语义与“严格取全局展开后的前 N 条”不同；但用于加速评测/抽样时更实用、且可并行。
    local_limit_examples = limit_examples
    if limit_examples is not None and num_shards > 1:
        total = int(limit_examples)
        base = total // int(num_shards)
        rem = total % int(num_shards)
        local_limit_examples = base + (1 if int(shard_index) < rem else 0)

    ds = _load_rows(spec)
    yielded = 0
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        if num_shards > 1 and (i % num_shards) != shard_index:
            continue
        for ex in _row_to_examples(spec, row, i):
            yield ex
            yielded += 1
            if local_limit_examples is not None and yielded >= int(local_limit_examples):
                return


def load_examples(spec: DatasetSpec, limit: int | None = None) -> list[EvalExample]:
    """
    加载样本并转换为 EvalExample 列表（会占用更多内存）。

    - 远程/HF：使用 spec.hf_id（可选 cache_dir 复用本地缓存）
    - 本地：使用 spec.local_dir（datasets.load_from_disk）
    """
    return list(iter_examples(spec, limit=limit))


def _resolve_local_image_path(spec: DatasetSpec, image_path: str) -> str | None:
    """
    处理“数据里写死了旧机器绝对路径”的常见情况。
    优先使用原路径；不存在时，尝试用 local_dir 的 images/ 目录重建路径。
    """
    p = str(image_path).strip()
    if not p:
        return None
    if os.path.exists(p):
        return p

    # 若原始样本里保存了旧机器的绝对路径，这里不做机器相关的硬编码重写，
    # 统一交给后面的 local_dir/images/... 重建逻辑处理。

    if spec.local_dir:
        # 尝试保留 images/ 之后的相对路径（支持 images/ 子目录层级）
        if "/images/" in p:
            suffix = p.split("/images/", 1)[1]
            cand = os.path.join(spec.local_dir, "images", suffix)
            if os.path.exists(cand):
                return cand
        # 回退：仅用文件名
        base = os.path.basename(p)
        cand = os.path.join(spec.local_dir, "images", base)
        if os.path.exists(cand):
            return cand
        cand = os.path.join(spec.local_dir, base)
        if os.path.exists(cand):
            return cand

    return None


def _row_to_examples(spec: DatasetSpec, row: dict[str, Any], idx: int) -> list[EvalExample]:
    bench = spec.bench
    # 针对不同 benchmark 做轻量字段适配（优先覆盖本论文提到的 7 个）
    if bench == "generic":
        # 通用解析器：用于“论文 48 数据集训练混合”的快速落地版本
        # 设计目标：尽量从常见字段中抽取 (image, question/prompt, answer/label)
        # 注意：由于不同数据集字段差异很大，该解析器优先保证“不中断+可追踪”，而不是完全语义等价。

        def pick_first(keys: list[str]) -> Any | None:
            for k in keys:
                if k in row and row.get(k) is not None:
                    v = row.get(k)
                    if isinstance(v, str) and not v.strip():
                        continue
                    return v
            return None

        # 1) 解析 image
        img = pick_first(
            [
                "image",
                "img",
                "img_data",
                "image_data",
                "image_bytes",
                "image_path",
                "img_path",
                "path",
                "file",
                "file_name",
                "filename",
            ]
        )
        # HuggingFaceM4/the_cauldron：images 是 sequence[image]
        if img is None:
            imgs = row.get("images")
            if isinstance(imgs, list) and imgs:
                img = imgs[0]
        if img is None:
            # 常见：嵌套字段
            for k in ["images", "image_info", "media", "data"]:
                v = row.get(k)
                if isinstance(v, dict):
                    img = v.get("image") or v.get("img") or v.get("path") or v.get("bytes")
                    if img is not None:
                        break
        if isinstance(img, str):
            # 若是本地路径且数据里写死了旧机器绝对路径，尝试修复
            fixed = _resolve_local_image_path(spec, img)
            img = fixed if fixed is not None else img
        image = to_pil_image(img)
        if image is None:
            return []

        # 2) 解析 question/prompt 与 answer/label
        question = pick_first(["question", "query", "prompt", "instruction", "text", "input"])
        answer = pick_first(["answer", "label", "target", "output", "response", "caption"])

        # HuggingFaceM4/the_cauldron：texts 是 list[{'user','assistant','source'}]
        if (
            (question is None or answer is None)
            and isinstance(row.get("texts"), list)
            and row.get("texts")
        ):
            t0 = row["texts"][0]
            if isinstance(t0, dict):
                if question is None:
                    question = t0.get("user") or t0.get("prompt")
                if answer is None:
                    answer = t0.get("assistant") or t0.get("answer")
                src = t0.get("source")
                if src:
                    meta = {"source": src}
                else:
                    meta = {}
        else:
            meta = {}

        # 多答案：优先取第一个，同时保留 meta 以便追踪
        if isinstance(answer, list):
            meta["gold_answers"] = [str(x) for x in answer if str(x).strip()]
            answer = answer[0] if answer else ""

        # 多选题：choices + answer(index/letter)
        choices = row.get("choices") or row.get("options")
        if choices is not None and isinstance(choices, list):
            meta["choices"] = [str(x) for x in choices]
            # answer 可能是索引/字符串索引/字母
            if isinstance(answer, (int, float)) and int(answer) == answer:
                ai = int(answer)
                if 0 <= ai < len(choices):
                    answer = str(choices[ai])
            elif isinstance(answer, str) and answer.strip().isdigit():
                ai = int(answer.strip())
                if 0 <= ai < len(choices):
                    answer = str(choices[ai])
            elif isinstance(answer, str) and len(answer.strip()) == 1:
                # A/B/C/D -> 0/1/2/3
                c = answer.strip().upper()
                if "A" <= c <= "Z":
                    ai = ord(c) - ord("A")
                    if 0 <= ai < len(choices):
                        answer = str(choices[ai])

        # caption-only：没有 question 但有 caption/text
        if (
            (question is None or str(question).strip() == "")
            and isinstance(answer, str)
            and answer.strip()
        ):
            question = "请描述这张图像。"

        q = str(question or "").strip()
        a = str(answer or "").strip()
        if not q or not a:
            return []

        return [
            EvalExample(
                bench=bench,
                example_id=str(idx),
                image=image,
                question=q,
                answer=a,
                meta=meta or None,
            )
        ]

    if bench == "chartqa":
        # HuggingFaceM4/ChartQA：image + query + label
        img = row.get("image")
        # 兼容本地（OpenCompass 等）常用 image_path
        if img is None and row.get("image_path"):
            img = _resolve_local_image_path(spec, str(row["image_path"]))
        label = row.get("label", "")
        meta: dict[str, Any] = {"human_or_machine": row.get("human_or_machine")}
        # ChartQA 本地 parquet 常见：label 是 list（多标注），默认取第一个
        if isinstance(label, list):
            meta["gold_answers"] = [str(x) for x in label if str(x).strip()]
            if label:
                label = label[0]
        return [
            EvalExample(
                bench=bench,
                example_id=str(idx),
                image=to_pil_image(img),
                question=str(row.get("query", "")),
                answer=str(label),
                meta=meta,
            )
        ]

    if bench == "ocr_vqa":
        # howard-hou/OCR-VQA：一张图可能对应多组 QA（questions/answers 为 list）
        img = row.get("image")
        if img is None and row.get("image_path"):
            img = _resolve_local_image_path(spec, str(row["image_path"]))
        image = to_pil_image(img)
        questions = row.get("questions") or row.get("question") or []
        answers = row.get("answers") or row.get("answer") or []
        if isinstance(questions, str):
            questions = [questions]
        if isinstance(answers, str):
            answers = [answers]
        out: list[EvalExample] = []
        for j, (q, a) in enumerate(zip(questions, answers, strict=False)):
            # OCR-VQA 是开放式文本答案；加一个英文约束，尽量避免模型输出整句解释导致严格评测失真
            q_str = (
                str(q).strip() + "\nPlease answer with the text only. Do not add extra words."
            ).strip()
            out.append(
                EvalExample(
                    bench=bench,
                    example_id=f"{idx}:{j}",
                    image=image,
                    question=q_str,
                    answer=str(a),
                    meta=None,
                )
            )
        return out

    if bench == "hallusionbench":
        # lmms-lab/HallusionBench：
        # - HF 版本：image split 有 image 字段，gt_answer 通常为 0/1
        # - 本地 OpenCompass 常见：image_path + answer=Yes/No
        img = row.get("image")
        if img is None and row.get("image_path"):
            img = _resolve_local_image_path(spec, str(row["image_path"]))
        gold = row.get("gt_answer", row.get("answer"))
        gold_s = str(gold).strip()
        if gold_s.lower() in {"yes", "true"}:
            gold_s = "1"
        elif gold_s.lower() in {"no", "false"}:
            gold_s = "0"
        return [
            EvalExample(
                bench=bench,
                example_id=str(row.get("question_id", idx)),
                image=to_pil_image(img) if int(row.get("visual_input", 1)) == 1 else None,
                question=str(row["question"]) + "\n请只输出 0(否) 或 1(是)。",
                answer=gold_s,
                meta={"category": row.get("category"), "subcategory": row.get("subcategory")},
            )
        ]

    if bench == "scienceqa":
        # ScienceQA：
        # - HF：choices 列表 + answer 为索引
        # - 本地 OpenCompass 常见：question 已包含 Options，answer 为字母
        img = row.get("image")
        if img is None and row.get("image_path"):
            img = _resolve_local_image_path(spec, str(row["image_path"]))

        question = str(row["question"])
        ans = row.get("answer")
        ans_s = str(ans).strip()
        if len(ans_s) == 1 and ans_s.isalpha():
            letter = ans_s.upper()
            question = question + "\n请只输出正确选项字母。"
        else:
            # 尽量走 HF 逻辑
            choices = row.get("choices")
            ans_idx = int(ans)
            letter = "ABCD"[ans_idx] if 0 <= ans_idx < 4 else str(ans_idx)
            if choices:
                option_lines = [f"{c}" for c in choices]
                question = (
                    question
                    + "\nOptions:\n"
                    + "\n".join(
                        [
                            f"{'ABCD'[j]}: {option_lines[j]}"
                            for j in range(min(4, len(option_lines)))
                        ]
                    )
                )
                question += "\n请只输出正确选项字母。"
        return [
            EvalExample(
                bench=bench,
                example_id=str(idx),
                image=to_pil_image(img),
                question=question,
                answer=letter,
                meta={"subject": row.get("subject"), "grade": row.get("grade")},
            )
        ]

    if bench == "realworldqa":
        # lmms-lab/RealWorldQA：question 已包含回答格式要求（常是字母/数字/单词）
        img = row.get("image")
        if img is None and row.get("image_path"):
            img = _resolve_local_image_path(spec, str(row["image_path"]))
        return [
            EvalExample(
                bench=bench,
                example_id=str(idx),
                image=to_pil_image(img),
                question=str(row["question"]),
                answer=str(row["answer"]),
                meta=None,
            )
        ]

    if bench == "mmbench":
        # HuggingFaceM4/MMBench：多选题，答案字段通常是 A/B/C/D
        q = str(row["question"])
        hint = str(row.get("hint", "")).strip()
        if hint:
            q = hint + "\n\n" + q
        options = []
        for k in ["A", "B", "C", "D"]:
            if k in row and row[k] is not None:
                options.append(f"{k}: {row[k]}")
        if options:
            q = q + "\nOptions:\n" + "\n".join(options)
        # OpenCompass 版本常已把 Options 写进 question，但未强制输出格式
        if "请只输出" not in q:
            q = q + "\n请只输出正确选项字母。"
        img = row.get("image")
        if img is None and row.get("image_path"):
            img = _resolve_local_image_path(spec, str(row["image_path"]))
        if isinstance(img, str) and not img.startswith("http"):
            # MMBench: base64 JPEG（不带 data: 头）
            try:
                raw = base64.b64decode(img)
                img = raw
            except Exception:  # noqa: BLE001
                pass
        return [
            EvalExample(
                bench=bench,
                example_id=str(row.get("index", idx)),
                image=to_pil_image(img),
                question=q,
                answer=str(row["answer"]),
                meta={"category": row.get("category"), "l2_category": row.get("l2-category")},
            )
        ]

    if bench == "mmstar":
        # Lin-Chen/MMStar：问题里自带 Options，答案一般是 A/B/C/D（或选项文本）
        img = row.get("image")
        if img is None and row.get("image_path"):
            img = _resolve_local_image_path(spec, str(row["image_path"]))
        return [
            EvalExample(
                bench=bench,
                example_id=str(row.get("index", idx)),
                image=to_pil_image(img),
                question=str(row["question"]) + "\n请只输出正确选项字母。",
                answer=str(row["answer"]),
                meta={"category": row.get("category"), "l2_category": row.get("l2_category")},
            )
        ]

    raise ValueError(f"未知 bench：{bench}")
