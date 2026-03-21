from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

from prepeft.data.manifest import MixtureRecord, compute_hashes
from prepeft.data.schema import TrainExample
from prepeft.data.huggingface_utils import (
    ensure_huggingface_dataset_downloaded,
    parse_huggingface_download_spec,
)
from prepeft.data.modelscope_utils import (
    ensure_modelscope_dataset_downloaded,
    parse_modelscope_download_spec,
)
from prepeft.eval.datasets import DatasetSpec, load_examples
from prepeft.utils.hash import ImageRef
from prepeft.utils.io import (
    append_jsonl,
    load_yaml_with_inherits,
    write_config_snapshot,
    write_json,
)

logger = logging.getLogger(__name__)


def _sample_indices(n: int, k: int, seed: int) -> list[int]:
    if k <= 0:
        return []
    if n <= 0:
        return []
    if k >= n:
        return list(range(n))
    rng = random.Random(seed)
    return rng.sample(range(n), k)


def _dedup_records(
    examples: list[TrainExample],
    records: list[MixtureRecord],
    by_text: bool,
    by_image: bool,
) -> tuple[list[TrainExample], list[MixtureRecord]]:
    keep: list[int] = []
    seen_text: set[str] = set()
    seen_img: set[str] = set()
    for i, r in enumerate(records):
        if by_text and r.text_hash in seen_text:
            continue
        if by_image and (r.image_hash is not None) and (r.image_hash in seen_img):
            continue
        keep.append(i)
        seen_text.add(r.text_hash)
        if r.image_hash is not None:
            seen_img.add(r.image_hash)
    return [examples[i] for i in keep], [records[i] for i in keep]


def run_build_mixture(config_path: str, run_dir: Path) -> None:
    """
    生成训练混合数据（mixture.jsonl + mixture_manifest.json），并可选做去重/泄漏粗筛。

    配置约定（示例）：
    data:
      build_mixture:
        seed: 1234
        sources:
          - name: chartqa_train
            type: hf_eval_compat
            bench: chartqa
            hf_id: HuggingFaceM4/ChartQA
            split: train
            sample_n: 1000
    """
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)

    d = cfg.get("data", {}).get("build_mixture", {})
    seed = int(d.get("seed", cfg.get("seed", 1234)))
    image_mode = str(d.get("image_mode", "raw")).lower()

    sources = list(d.get("sources", []))
    if not sources:
        raise ValueError("data.build_mixture.sources 不能为空")

    mixture_path = run_dir / "mixture.jsonl"
    manifest_path = run_dir / "mixture_manifest.json"

    all_examples: list[TrainExample] = []
    all_records: list[MixtureRecord] = []

    for s in sources:
        stype = str(s.get("type", "hf_eval_compat"))
        if stype != "hf_eval_compat":
            raise ValueError(f"暂仅支持 type=hf_eval_compat，当前为：{stype}")

        # 可选：优先使用 HuggingFace 官方 snapshot_download（可配代理）
        hf_spec = parse_huggingface_download_spec(
            s,
            default_root=(run_dir / "downloads" / "huggingface"),
        )
        if hf_spec is not None:
            local_dir = ensure_huggingface_dataset_downloaded(hf_spec)
            s = dict(s)
            s["local_dir"] = local_dir
            # 使用本地 parquet 读取，不再走 hf_id 在线拉取
            s.pop("hf_id", None)
            s.setdefault("split", "train")

        # 可选：使用 ModelScope 镜像下载（解决 HuggingFace 访问受限的问题）
        ms_spec = parse_modelscope_download_spec(
            s,
            default_root=(run_dir / "downloads" / "modelscope"),
        )
        if ms_spec is not None:
            local_dir = ensure_modelscope_dataset_downloaded(ms_spec)
            s = dict(s)
            s["local_dir"] = local_dir
            s.setdefault("split", "train")

        # 解析器与数据集名解耦：
        # - parser: 用于数据行 -> EvalExample 的解析逻辑（默认同 bench）
        # - dataset: 用于 TrainExample.dataset（默认同 bench）
        parser = str(s.get("parser") or s["bench"]).lower()
        dataset_name = str(s.get("dataset") or s["bench"])
        bench = parser
        ds = DatasetSpec(
            bench=bench,
            split=str(s.get("split", "train")),
            hf_id=str(s["hf_id"]) if s.get("hf_id") is not None else None,
            local_dir=str(s["local_dir"]) if s.get("local_dir") is not None else None,
            subset=s.get("subset"),
            streaming=bool(s.get("streaming", False)),
            cache_dir=str(s["cache_dir"]) if s.get("cache_dir") is not None else None,
            image_mode=image_mode,
        )
        limit = s.get("limit")
        # 注意：streaming=True 时不支持随机抽样；这里用 limit + 顺序截断
        raw = load_examples(ds, limit=int(limit) if limit is not None else None)

        if not raw:
            # 这是最常见的踩坑：只下载了标注 parquet，但图片不在 repo 里（路径指向 COCO 等外部资源）。
            # 对训练混合而言，这会导致 sample_n 抽样时报错或最终样本为 0。
            raise RuntimeError(
                "数据源解析结果为空（0 条）。通常原因：该数据集 parquet 不包含可解码图片（仅标注/外部路径）。"
                f" source={s.get('name', dataset_name)} parser={parser} split={ds.split}"
                f" hf_id={ds.hf_id} local_dir={ds.local_dir}"
            )

        sample_n = s.get("sample_n")
        if sample_n is not None:
            idxs = _sample_indices(len(raw), int(sample_n), seed=seed)
            raw = [raw[i] for i in idxs]
        logger.info(
            "加载 source=%s parser=%s dataset=%s n=%d",
            s.get("name", dataset_name),
            parser,
            dataset_name,
            len(raw),
        )

        skipped_no_image = 0
        skipped_bad_image = 0
        for ex in raw:
            if ex.image is None:
                skipped_no_image += 1
                continue
            # 训练样本 prompt=question，answer=answer（保持最简单口径，后续可扩展）
            # 图像：优先保存为 base64，避免 run_dir 与数据集缓存耦合
            try:
                b64 = _to_base64_image_bytes(ex.image)
            except Exception:  # noqa: BLE001
                skipped_bad_image += 1
                continue
            img_ref = ImageRef(b64=b64)
            te = TrainExample(
                example_id=f"{dataset_name}:{ex.example_id}",
                dataset=dataset_name,
                split=str(ds.split),
                image=img_ref,
                prompt=ex.question,
                answer=ex.answer,
                meta=ex.meta or {},
            )
            th, ih = compute_hashes(te.prompt, te.answer, ex.image)
            all_examples.append(te)
            all_records.append(
                MixtureRecord(
                    example_id=te.example_id,
                    dataset=te.dataset,
                    split=te.split,
                    text_hash=th,
                    image_hash=ih,
                )
            )

        if skipped_no_image or skipped_bad_image:
            logger.info(
                "source=%s bench=%s 跳过样本：no_image=%d bad_image=%d",
                s.get("name", bench),
                bench,
                skipped_no_image,
                skipped_bad_image,
            )

    dedup = d.get("dedup", {})
    if bool(dedup.get("enabled", True)):
        by_text = bool(dedup.get("by_text", True))
        by_image = bool(dedup.get("by_image", True))
        before = len(all_examples)
        all_examples, all_records = _dedup_records(all_examples, all_records, by_text, by_image)
        logger.info(
            "去重完成：%d -> %d（by_text=%s by_image=%s）",
            before,
            len(all_examples),
            by_text,
            by_image,
        )

    # 落盘：mixture.jsonl
    if mixture_path.exists():
        mixture_path.unlink()
    for te in all_examples:
        append_jsonl(mixture_path, te.to_json())

    # 落盘：manifest
    manifest = {
        "seed": seed,
        "n": len(all_records),
        "records": [
            {
                "id": r.example_id,
                "dataset": r.dataset,
                "split": r.split,
                "text_hash": r.text_hash,
                "image_hash": r.image_hash,
            }
            for r in all_records
        ],
    }
    write_json(manifest_path, manifest)
    logger.info("训练混合生成完成：%s", run_dir)


def _to_base64_jpeg(image: Any) -> str:
    try:
        from PIL import Image
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "未安装 pillow。请先执行："
            'cd "code" && "../.venv/bin/python" -m pip install -e ".[bench]"'
        ) from e

    import base64
    import io

    if not isinstance(image, Image.Image):
        # 兼容 datasets 的 Image 特殊类型
        from prepeft.eval.image_utils import to_pil_image

        image = to_pil_image(image)

    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _to_base64_image_bytes(image: Any) -> str:
    """
    将图像编码为 base64：
    - 优先使用“原始 bytes”直接编码（最快，避免 PIL 解码与 JPEG 重编码）
    - 若只有路径：读取文件 bytes
    - 其它情况：回退到 PIL 并重编码 JPEG
    """
    import base64

    if image is None:
        raise ValueError("image 为空")

    # datasets Image 常见：{'bytes':..., 'path':...}
    if isinstance(image, dict):
        b = image.get("bytes")
        if isinstance(b, (bytes, bytearray)):
            return base64.b64encode(bytes(b)).decode("utf-8")
        p = image.get("path")
        if isinstance(p, str) and p.strip() and os.path.exists(p):
            return base64.b64encode(Path(p).read_bytes()).decode("utf-8")

    if isinstance(image, (bytes, bytearray)):
        return base64.b64encode(bytes(image)).decode("utf-8")

    if isinstance(image, str) and image.strip() and os.path.exists(image):
        return base64.b64encode(Path(image).read_bytes()).decode("utf-8")

    # 回退：PIL -> JPEG
    return _to_base64_jpeg(image)
