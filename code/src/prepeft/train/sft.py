from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from prepeft.eval.internvl2_preprocess import load_image_from_pil
from prepeft.eval.qwen25_vl import _require_transformers
from prepeft.model.internvl2_hf import (
    dtype_from_str,
    get_conv_template_getter,
    load_internvl2_model_and_tokenizer,
)
from prepeft.peft.internvl2 import InternVL2LayerPatch
from prepeft.train.dataset import JsonlMixtureDataset
from prepeft.train.internvl2_sft_utils import build_internvl2_prompt_pair, load_image_from_ref
from prepeft.utils.io import (
    append_jsonl,
    load_yaml_with_inherits,
    write_config_snapshot,
    write_json,
)
from prepeft.utils.seed import set_seed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SftTuningConfig:
    method: str  # full/lora/vera/ia3/layernorm/partial
    # 若 layer_idx 为 None：作用于整个模型（full 或未来扩展）
    layer_idx: int | None
    target_submodule: str
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    vera_r: int


def _save_trainable_state(model: torch.nn.Module, path: Path) -> None:
    state: dict[str, torch.Tensor] = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            state[n] = p.detach().cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def run_sft_train(config_path: str, run_dir: Path) -> None:
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)

    seed = int(cfg.get("seed", 1234))
    set_seed(seed)

    m = cfg["model"]
    model_type = str(m.get("type", "")).strip().lower()
    if model_type not in {"internvl2_hf", "qwen25_vl_hf", "qwen2_5_vl_hf"}:
        raise ValueError(
            f"train.sft 不支持的 model.type={model_type!r}（支持：internvl2_hf / qwen25_vl_hf）"
        )

    t = cfg["train"]
    mixture_jsonl = str(t["mixture_jsonl"])
    limit = t.get("limit")
    batch_size = int(t.get("batch_size", 1))
    grad_accum = int(t.get("grad_accum", 1))
    steps = int(t.get("steps", 100))
    lr = float(t.get("lr", 1e-4))
    weight_decay = float(t.get("weight_decay", 0.0))
    max_length = int(t.get("max_length", 2048))
    warmup_ratio = float(t.get("warmup_ratio", 0.03))
    log_every = int(t.get("log_every", 10))

    device = str(m.get("device", "cuda"))
    dtype = str(m.get("dtype", "bfloat16"))
    amp_dtype = dtype_from_str(dtype)

    def _move_batch_to_device(batch: dict[str, Any], dev: torch.device) -> dict[str, Any]:
        for k, v in list(batch.items()):
            if hasattr(v, "to"):
                batch[k] = v.to(dev)
        # 省显存：把浮点输入转到目标 dtype（labels/ids 等整数张量不动）
        for k, v in list(batch.items()):
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                batch[k] = v.to(dtype=amp_dtype)
        return batch

    # -------- 构建模型与 collate（按 model_type 分支） --------
    tokenizer = None
    processor = None
    image_size = int(m.get("image_size", 448))
    max_num_tiles = int(m.get("max_num_tiles", 12))
    answer_only = bool(m.get("answer_only", True))

    if model_type == "internvl2_hf":
        model, tokenizer = load_internvl2_model_and_tokenizer(
            snapshot_dir=str(m["snapshot_dir"]), device=device, dtype=dtype
        )
        model.train()
        model_device = next(model.parameters()).device

        # tuning（可选：逐层注入，用于 layerwise_runner 复用）
        p = cfg.get("tuning") or {}
        method = str(p.get("method", "lora")).lower()
        layer_idx = p.get("layer_idx")
        layer_idx_i = int(layer_idx) if layer_idx is not None else None
        target_submodule = str(p.get("target_submodule", "qkv"))
        lora_cfg = p.get("lora") or {}
        tuning = SftTuningConfig(
            method=method,
            layer_idx=layer_idx_i,
            target_submodule=target_submodule,
            lora_r=int(lora_cfg.get("r", 32)),
            lora_alpha=int(lora_cfg.get("alpha", 32)),
            lora_dropout=float(lora_cfg.get("dropout", 0.0)),
            vera_r=int(p.get("vera_r", 32)),
        )

        patch = None
        if tuning.method != "full":
            if tuning.layer_idx is None:
                raise ValueError("tuning.method!=full 时必须提供 tuning.layer_idx（逐层协议）")
            patch = InternVL2LayerPatch(
                layer_idx=tuning.layer_idx,
                method=tuning.method,
                target_submodule=tuning.target_submodule,
                lora_r=tuning.lora_r,
                lora_alpha=tuning.lora_alpha,
                lora_dropout=tuning.lora_dropout,
                vera_r=tuning.vera_r,
                seed=seed,
            )
            patch.apply(model)
        else:
            # 全量 SFT：默认解冻全部（非常耗资源，建议仅在服务器上运行）
            for p_ in model.parameters():
                p_.requires_grad_(True)

        trainable = [p_ for p_ in model.parameters() if p_.requires_grad]
        if not trainable:
            raise RuntimeError("没有可训练参数：请检查 tuning 配置是否正确")

        ds = JsonlMixtureDataset(mixture_jsonl, limit=int(limit) if limit is not None else None)
        get_conv_template = get_conv_template_getter(model)

        def collate(batch: list[Any]) -> dict[str, Any]:
            assert tokenizer is not None
            pixel_values_list = []
            fulls = []
            prefix_lens = []
            for ex in batch:
                img = load_image_from_ref(ex.image)
                pv = load_image_from_pil(img, input_size=image_size, max_num=max_num_tiles)
                # 关键：避免由于 max_length 截断导致 <IMG_CONTEXT> 数量 < vit_embeds 数量，
                # 否则 InternVL2 forward 会反复打印 shape mismatch warning（并截断 vit_embeds）。
                # 做法：在构造 prompt 时动态缩小 n_tiles，确保 full 的 token 长度 <= max_length。
                n_tiles = int(pv.shape[0])
                while True:
                    prefix, full = build_internvl2_prompt_pair(
                        model, get_conv_template, ex.prompt, ex.answer, n_tiles=n_tiles
                    )
                    # 注意：full 可能极长（例如包含大段 LaTeX/HTML），对其执行“不截断 tokenize”
                    # 会触发 tokenizer 的超长序列警告并带来显著开销。
                    # 这里用“截断到 max_length+1”的方式，仅判断是否超长即可。
                    full_len = len(
                        tokenizer(
                            full,
                            truncation=True,
                            max_length=max_length + 1,
                            add_special_tokens=False,
                        )["input_ids"]
                    )
                    if full_len <= max_length or n_tiles <= 1:
                        break
                    n_tiles -= 1
                    pv = pv[:n_tiles]

                pixel_values_list.append(pv)
                fulls.append(full)
                prefix_ids = tokenizer(prefix, truncation=True, max_length=max_length)["input_ids"]
                prefix_lens.append(len(prefix_ids))

            tok = tokenizer(
                fulls,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids = tok["input_ids"]
            attention_mask = tok["attention_mask"]
            labels = input_ids.clone()
            for i, plen in enumerate(prefix_lens):
                plen = min(int(plen), int(labels.shape[1]))
                labels[i, :plen] = -100
            labels = labels.masked_fill(attention_mask == 0, -100)

            pixel_values = torch.cat(pixel_values_list, dim=0)
            image_flags = torch.ones((pixel_values.shape[0], 1), dtype=torch.long)
            return {
                "pixel_values": pixel_values,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "image_flags": image_flags,
                "labels": labels,
            }

    else:
        # Qwen2.5-VL：全参 SFT（目前仅稳定支持 batch_size=1）
        # 依赖与版本 guard（避免低版本 transformers 无法加载）
        _require_transformers()
        import transformers  # noqa: PLC0415

        snapshot_dir = str(Path(str(m["snapshot_dir"])).expanduser().resolve())
        processor_cls = transformers.AutoProcessor
        model_cls = getattr(
            transformers,
            "Qwen2_5_VLForConditionalGeneration",
            transformers.AutoModelForVision2Seq,
        )

        processor = processor_cls.from_pretrained(snapshot_dir, trust_remote_code=False)
        model = model_cls.from_pretrained(
            snapshot_dir,
            torch_dtype=amp_dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        model.to(torch.device(device))
        model.train()
        model_device = next(model.parameters()).device

        # 训练时关闭 KV cache，省显存且避免某些模型默认开 cache 导致的 OOM
        try:
            if getattr(model, "config", None) is not None:
                model.config.use_cache = False  # type: ignore[attr-defined]
            if getattr(model, "generation_config", None) is not None:
                model.generation_config.use_cache = False  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass

        # 省显存：默认开启 checkpoint；并确保输入链路可回传梯度
        gradient_checkpointing = bool(t.get("gradient_checkpointing", True))
        if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable()
                if getattr(model, "config", None) is not None:
                    model.config.use_cache = False  # type: ignore[attr-defined]
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
            except Exception:  # noqa: BLE001
                pass

        # 全参 SFT：默认解冻全部
        for p_ in model.parameters():
            p_.requires_grad_(True)
        trainable = [p_ for p_ in model.parameters() if p_.requires_grad]
        if not trainable:
            raise RuntimeError("没有可训练参数：请检查模型是否加载正确")

        # Qwen2.5-VL：默认控制 max_pixels，避免序列撑爆触发 image token mismatch
        image_min_pixels = int(
            t.get(
                "image_min_pixels",
                getattr(getattr(processor, "image_processor", None), "min_pixels", 3136),
            )
            or 3136
        )
        image_max_pixels = int(
            t.get(
                "image_max_pixels",
                min(
                    int(
                        getattr(
                            getattr(processor, "image_processor", None),
                            "max_pixels",
                            1024 * 1024,
                        )
                    ),
                    1024 * 1024,
                ),
            )
            or (1024 * 1024)
        )
        image_max_pixels_floor = int(
            t.get("image_max_pixels_floor", image_min_pixels) or image_min_pixels
        )
        max_pixels_retries = int(t.get("image_max_pixels_retries", 6) or 6)

        tok = getattr(processor, "tokenizer", None)
        if tok is None:
            tok = transformers.AutoTokenizer.from_pretrained(snapshot_dir, trust_remote_code=False)
        tokenizer = tok

        ds = JsonlMixtureDataset(mixture_jsonl, limit=int(limit) if limit is not None else None)

        def _build_qwen_prompt_pair(img, prompt: str, answer: str) -> tuple[str, str]:
            q = str(prompt).strip()
            a = str(answer).strip()
            if answer_only:
                q = q.rstrip() + "\n请只输出最终答案，不要输出解释或多余内容。"
            user = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": q},
                    ],
                }
            ]
            prefix = processor.apply_chat_template(  # type: ignore[attr-defined]
                user, tokenize=False, add_generation_prompt=True
            )
            full = processor.apply_chat_template(  # type: ignore[attr-defined]
                user
                + [
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": a}],
                    }
                ],
                tokenize=False,
                add_generation_prompt=False,
            )
            return str(prefix), str(full)

        def _truncate_1d_tokens(inp: dict[str, Any], max_len: int) -> dict[str, Any]:
            # 避免使用 processor 内置 truncation（容易触发 image token mismatch），
            # 这里仅在“压缩图片仍超长”时，对 input_ids/attention_mask 做尾部截断兜底。
            if "input_ids" in inp and isinstance(inp["input_ids"], torch.Tensor):
                inp["input_ids"] = inp["input_ids"][:, :max_len]
            if "attention_mask" in inp and isinstance(inp["attention_mask"], torch.Tensor):
                inp["attention_mask"] = inp["attention_mask"][:, :max_len]
            return inp

        def collate(batch: list[Any]) -> dict[str, Any]:
            if int(batch_size) != 1 or len(batch) != 1:
                raise RuntimeError(
                    "Qwen2.5-VL 全参 SFT 当前仅支持 batch_size=1（用 grad_accum 放大有效 batch）"
                )
            ex = batch[0]
            img = load_image_from_ref(ex.image)
            prefix, full = _build_qwen_prompt_pair(img, ex.prompt, ex.answer)

            cur_max_pixels = int(image_max_pixels)
            full_inp: dict[str, Any] | None = None
            prefix_inp: dict[str, Any] | None = None
            for _ in range(max(1, int(max_pixels_retries))):
                try:
                    full_inp = processor(
                        text=[full],
                        images=[img],
                        return_tensors="pt",
                        padding=True,
                        truncation=False,
                        min_pixels=int(image_min_pixels),
                        max_pixels=int(cur_max_pixels),
                    )
                    prefix_inp = processor(
                        text=[prefix],
                        images=[img],
                        return_tensors="pt",
                        padding=True,
                        truncation=False,
                        min_pixels=int(image_min_pixels),
                        max_pixels=int(cur_max_pixels),
                    )
                    full_len = int(full_inp["input_ids"].shape[1])
                    prefix_len = int(prefix_inp["input_ids"].shape[1])
                    if full_len <= int(max_length) and prefix_len <= int(max_length):
                        break
                    if cur_max_pixels <= int(image_max_pixels_floor):
                        # 兜底：不再抛错中断训练，直接截断到 max_length（可能截掉部分答案，但更稳）
                        full_inp = _truncate_1d_tokens(full_inp, int(max_length))
                        prefix_inp = _truncate_1d_tokens(prefix_inp, int(max_length))
                        break
                    cur_max_pixels = max(int(cur_max_pixels * 0.75), int(image_max_pixels_floor))
                    continue
                except Exception:  # noqa: BLE001
                    if cur_max_pixels <= int(image_max_pixels_floor):
                        raise
                    cur_max_pixels = max(int(cur_max_pixels * 0.75), int(image_max_pixels_floor))
                    continue

            if full_inp is None or prefix_inp is None:
                raise RuntimeError("构造 Qwen 输入失败：full_inp/prefix_inp 为空")

            input_ids = full_inp["input_ids"]
            attention_mask = full_inp.get("attention_mask")
            labels = input_ids.clone()

            prefix_mask = prefix_inp.get("attention_mask")
            if prefix_mask is None:
                prefix_lens = [int(prefix_inp["input_ids"].shape[1])] * int(input_ids.shape[0])
            else:
                prefix_lens = [int(x) for x in prefix_mask.sum(dim=1).tolist()]

            for i, plen in enumerate(prefix_lens):
                plen = min(int(plen), int(labels.shape[1]))
                labels[i, :plen] = -100
            if attention_mask is not None:
                labels = labels.masked_fill(attention_mask == 0, -100)

            out = dict(full_inp)
            out["labels"] = labels
            return out

    num_workers = int(t.get("num_workers", 4))
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=bool(num_workers > 0),
        collate_fn=collate,
    )

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    warmup_steps = max(1, int(steps * warmup_ratio))

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        # 线性衰减到 0
        remain = max(steps - warmup_steps, 1)
        return lr * max(0.0, 1.0 - (step - warmup_steps) / remain)

    metrics_path = run_dir / "metrics.jsonl"
    global_step = 0
    opt.zero_grad(set_to_none=True)

    # 训练循环：按“步数”截断，避免 epoch 依赖
    pbar = tqdm(total=steps, desc="train.sft")
    it = iter(dl)

    amp = torch.cuda.amp.autocast if str(model_device).startswith("cuda") else None

    while global_step < steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)

        batch = _move_batch_to_device(batch, dev=model_device)

        step_lr = lr_at(global_step)
        for g in opt.param_groups:
            g["lr"] = step_lr

        if model_type in {"qwen25_vl_hf", "qwen2_5_vl_hf"}:
            import torch.nn.functional as F  # noqa: PLC0415

            labels = batch.pop("labels")
            # 省显存关键点（对齐 layerwise_runner 的稳定口径）：
            # - 不把 labels 传进 model.forward（否则 transformers 默认 loss 会 logits.float()，
            #   触发显存峰值）
            # - 用 logits_to_keep 只计算“需要算 loss 的 token”对应的 logits
            labels_shift = labels[:, 1:]
            mask = labels_shift != -100
            if not bool(mask.any().item()):
                global_step += 1
                pbar.update(1)
                continue

            if int(labels.shape[0]) == 1:
                idx = torch.nonzero(mask[0], as_tuple=False).flatten()
                if amp is not None:
                    with amp(dtype=amp_dtype):
                        out = model(
                            **batch,
                            labels=None,
                            use_cache=False,
                            logits_to_keep=idx,
                        )
                else:
                    out = model(
                        **batch,
                        labels=None,
                        use_cache=False,
                        logits_to_keep=idx,
                    )
                logits = out.logits[0]  # [K, vocab]
                tgt = labels_shift[0, idx]
                loss = F.cross_entropy(logits.float(), tgt, reduction="mean")
            else:
                # 兜底：batch>1 时退化为“保留 suffix”策略（保证包含所有未 mask token）
                first_true = []
                for row in mask:
                    if bool(row.any().item()):
                        first_true.append(int(row.float().argmax().item()))
                    else:
                        first_true.append(int(mask.shape[1]) - 1)
                k = max(int(mask.shape[1]) - int(x) for x in first_true)
                k = max(1, int(k))
                if amp is not None:
                    with amp(dtype=amp_dtype):
                        out = model(
                            **batch,
                            labels=None,
                            use_cache=False,
                            logits_to_keep=int(k + 1),
                        )
                else:
                    out = model(
                        **batch,
                        labels=None,
                        use_cache=False,
                        logits_to_keep=int(k + 1),
                    )
                logits = out.logits[:, :-1, :]  # [B, k, vocab]
                tgt = labels_shift[:, -k:]  # [B, k]
                sel = tgt != -100
                loss = F.cross_entropy(logits[sel].float(), tgt[sel], reduction="mean")
        else:
            if amp is not None:
                with amp(dtype=amp_dtype):
                    out = model(**batch)
                    loss = out.loss
            else:
                out = model(**batch)
                loss = out.loss

        loss = loss / grad_accum
        loss.backward()

        if (global_step + 1) % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        if global_step % log_every == 0:
            append_jsonl(
                metrics_path,
                {"step": global_step, "loss": float(loss.item() * grad_accum), "lr": step_lr},
            )

        global_step += 1
        pbar.update(1)

    pbar.close()

    # 保存：优先保存“可训练参数快照”；full 模式额外落盘 HF checkpoint
    if (
        model_type in {"internvl2_hf", "qwen25_vl_hf", "qwen2_5_vl_hf"}
        and str((cfg.get("tuning") or {}).get("method", "full")).lower() == "full"
    ):
        try:
            model.save_pretrained(run_dir / "hf_ckpt")  # type: ignore[attr-defined]
            if tokenizer is not None:
                tokenizer.save_pretrained(run_dir / "hf_ckpt")  # type: ignore[attr-defined]
            if processor is not None:
                try:
                    processor.save_pretrained(run_dir / "hf_ckpt")  # type: ignore[attr-defined]
                except Exception:  # noqa: BLE001
                    pass
        except Exception as e:  # noqa: BLE001
            logger.warning("保存 hf_ckpt 失败：%s", e)
    else:
        ckpt = run_dir / "trainable_state.pt"
        _save_trainable_state(model, ckpt)

    # 注意：这里不 restore。SFT 的产物就是“训练后的参数”，restore 会丢失 adapter 权重。
    write_json(
        run_dir / "summary.json",
        {
            "steps": steps,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "lr": lr,
            "method": str((cfg.get("tuning") or {}).get("method", "full")).lower(),
            "model_type": model_type,
        },
    )
    logger.info("SFT 训练完成：%s", run_dir)
