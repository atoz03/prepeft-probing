from __future__ import annotations

import json
import logging
import os
import re
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from tqdm import tqdm

from prepeft.eval.internvl2_preprocess import load_image_from_pil
from prepeft.eval.internvl2_runtime import internvl2_chat
from prepeft.eval.runner import EvalTask, run_eval_tasks
from prepeft.model.internvl2_hf import (
    dtype_from_str,
    get_conv_template_getter,
    load_internvl2_model_and_tokenizer,
)
from prepeft.model.toy import ToyTransformerClassifier
from prepeft.peft.ia3 import IA3Linear
from prepeft.peft.internvl2 import InternVL2LayerPatch, internvl2_num_vision_layers
from prepeft.peft.layernorm_tuning import set_layernorm_trainable
from prepeft.peft.lora import LoRALinear
from prepeft.peft.partial_tuning import set_partial_trainable
from prepeft.peft.qwen25vl import Qwen25VLLayerPatch, qwen25vl_num_vision_layers
from prepeft.peft.vera import SharedVeRABank, VeRALinear
from prepeft.train.dataset import JsonlMixtureDataset
from prepeft.train.internvl2_sft_utils import build_internvl2_prompt_pair, load_image_from_ref
from prepeft.utils.io import (
    append_jsonl,
    ensure_artifacts,
    load_yaml_with_inherits,
    write_config_snapshot,
    write_json,
)
from prepeft.utils.seed import set_seed
from prepeft.utils.stats import median

logger = logging.getLogger(__name__)


_EVAL_DONE_RE = re.compile(r"评测完成：bench=([^\s]+)\s+n=(\d+)\s+acc=([0-9.]+)")


@contextmanager
def _checkpoint_use_reentrant_false() -> Any:
    """
    InternVL2 的 ViT encoder 在 forward 内部直接调用 torch.utils.checkpoint.checkpoint，
    且未显式传 use_reentrant。PyTorch 默认 reentrant 模式要求至少一个输入 requires_grad=True，
    否则会导致“参数无梯度 / loss 无 grad_fn”，并在 backward 时崩溃。

    这里在“训练 step”期间临时把默认 use_reentrant 强制为 False，避免跑很久后才报错。
    """
    import torch.utils.checkpoint as ckpt

    orig = ckpt.checkpoint

    def patched(function, *args, **kwargs):  # type: ignore[no-untyped-def]
        if "use_reentrant" not in kwargs:
            kwargs["use_reentrant"] = False
        return orig(function, *args, **kwargs)

    ckpt.checkpoint = patched  # type: ignore[assignment]
    try:
        yield
    finally:
        ckpt.checkpoint = orig  # type: ignore[assignment]


def _parse_base_summary_from_log(path: Path) -> dict[str, Any] | None:
    """
    从历史日志中恢复 base eval 的 bench-level 汇总，避免重跑耗时评测。
    仅用于“没有 base_summary.json，但 run.log/nohup.log 已包含 bench 完成行”的场景。
    """
    if not path.exists():
        return None
    benches: dict[str, Any] = {}
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = _EVAL_DONE_RE.search(line)
            if not m:
                continue
            bench = str(m.group(1)).lower()
            if bench in benches:
                continue
            n = int(m.group(2))
            acc = float(m.group(3))
            n_correct = int(round(acc * n))
            benches[bench] = {"bench": bench, "n": n, "n_correct": n_correct, "acc": acc}
    except Exception:  # noqa: BLE001
        return None
    if not benches:
        return None
    overall_n = int(sum(v["n"] for v in benches.values()))
    overall_correct = int(sum(v["n_correct"] for v in benches.values()))
    return {
        "benches": benches,
        "overall": {
            "n": overall_n,
            "n_correct": overall_correct,
            "acc": float(overall_correct / max(overall_n, 1)),
        },
    }


def _load_layerwise_done(metrics_path: Path) -> set[tuple[int, int]]:
    """
    从 metrics.jsonl 恢复已完成的 (layer, repeat)，用于断点续跑。
    约定：只有真正成功写入了 eval 的记录才视作“完成”。
    （error 不计为完成，便于修复后重跑同一 run_dir。）
    """
    done: set[tuple[int, int]] = set()
    if not metrics_path.exists():
        return done
    try:
        with metrics_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if "layer" not in rec or "repeat" not in rec:
                    continue
                try:
                    layer = int(rec["layer"])
                    repeat = int(rec["repeat"])
                except Exception:  # noqa: BLE001
                    continue
                if rec.get("eval") is not None:
                    done.add((layer, repeat))
    except Exception:  # noqa: BLE001
        return done


def _load_multilayer_done(metrics_path: Path) -> set[int]:
    """
    从 metrics.jsonl 恢复已完成的 repeat，用于多层联合训练的断点续跑。
    """
    done: set[int] = set()
    if not metrics_path.exists():
        return done
    try:
        with metrics_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if "repeat" not in rec:
                    continue
                try:
                    repeat = int(rec["repeat"])
                except Exception:  # noqa: BLE001
                    continue
                if rec.get("eval") is not None:
                    done.add(repeat)
    except Exception:  # noqa: BLE001
        return done
    return done
    return done


def _save_trainable_state(model: nn.Module, out_path: Path) -> None:
    """
    仅落盘可训练参数（requires_grad=True），用于“训练与评测解耦”：
    - 先训练一次得到 trainable_state
    - 后续换评测口径（400→全量、换 bench 等）可直接加载 trainable_state 再 eval，避免重复训练
    """
    state: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            state[name] = p.detach().cpu()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, out_path)


@dataclass(frozen=True)
class PeftConfig:
    method: str
    target_submodule: str
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    vera_r: int
    repeats: int


def _build_model(cfg: dict[str, Any]) -> nn.Module:
    m = cfg["model"]
    if m["type"] != "toy":
        raise ValueError("当前 peft 仅支持 toy 模型")
    return ToyTransformerClassifier(
        n_layers=int(m["n_layers"]),
        d_model=int(m["d_model"]),
        n_heads=int(m["n_heads"]),
        d_ff=int(m["d_ff"]),
        n_classes=int(m["n_classes"]),
    )


def _parse_layers(spec: Any) -> list[int]:
    # 支持 "0-23"、"0,2,5"、"7" 或 YAML list
    if isinstance(spec, (list, tuple)):
        return [int(x) for x in spec]
    if isinstance(spec, int):
        return [int(spec)]
    spec = str(spec).strip()
    if "-" in spec and "," not in spec:
        a, b = spec.split("-", 1)
        return list(range(int(a), int(b) + 1))
    if "," in spec:
        return [int(x.strip()) for x in spec.split(",") if x.strip()]
    return [int(spec)]


def _make_data(
    cfg: dict[str, Any], seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    d = cfg["data"]
    m = cfg["model"]
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    x_train = torch.randn(int(d["n_train"]), int(d["seq_len"]), int(m["d_model"]), generator=g)
    x_eval = torch.randn(int(d["n_eval"]), int(d["seq_len"]), int(m["d_model"]), generator=g)
    teacher = torch.randn(int(m["d_model"]), int(m["n_classes"]), generator=g)
    y_train = (x_train.mean(dim=1) @ teacher).argmax(dim=-1)
    y_eval = (x_eval.mean(dim=1) @ teacher).argmax(dim=-1)
    return x_train, y_train, x_eval, y_eval


def _eval_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(0, x.size(0), batch_size):
            xb = x[i : i + batch_size]
            yb = y[i : i + batch_size]
            pred = model(xb).argmax(dim=-1)
            correct += int((pred == yb).sum().item())
            total += int(yb.numel())
    return float(correct / max(total, 1))


def _train_steps(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    batch_size: int,
    steps: int,
    lr: float,
    weight_decay: float,
) -> None:
    model.train()
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay
    )
    loss_fn = nn.CrossEntropyLoss()
    n = x_train.size(0)
    for step in range(steps):
        idx = torch.randint(0, n, (batch_size,))
        xb = x_train[idx]
        yb = y_train[idx]
        logits = model(xb)
        loss = loss_fn(logits, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == steps - 1:
            logger.info("训练结束 loss=%.4f", float(loss.item()))


def _replace_linear(parent: nn.Module, name: str, new_module: nn.Module) -> None:
    setattr(parent, name, new_module)


def _inject_method(
    model: nn.Module, method: str, layer_idx: int, cfg: PeftConfig, seed: int
) -> None:
    # 冻结全部参数，随后只让注入/解冻部分参与训练
    for p in model.parameters():
        p.requires_grad_(False)

    attn = model.blocks[layer_idx].attn
    if method == "lora":
        if cfg.target_submodule in ("q", "qkv"):
            _replace_linear(
                attn,
                "q_proj",
                LoRALinear(
                    attn.q_proj, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout
                ),
            )
        if cfg.target_submodule in ("k", "qkv"):
            _replace_linear(
                attn,
                "k_proj",
                LoRALinear(
                    attn.k_proj, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout
                ),
            )
        if cfg.target_submodule in ("v", "qkv"):
            _replace_linear(
                attn,
                "v_proj",
                LoRALinear(
                    attn.v_proj, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout
                ),
            )
        # LoRA 参数自动 requires_grad=True
        return

    if method == "vera":
        bank = SharedVeRABank(
            r=cfg.vera_r,
            in_features_max=attn.q_proj.in_features,
            out_features_max=attn.q_proj.out_features,
            seed=seed,
        )
        # 共享 bank 放到 model 上，便于保存与复现
        model._vera_bank = bank  # type: ignore[attr-defined]
        if cfg.target_submodule in ("q", "qkv"):
            _replace_linear(attn, "q_proj", VeRALinear(attn.q_proj, bank=bank, seed=seed))
        if cfg.target_submodule in ("k", "qkv"):
            _replace_linear(attn, "k_proj", VeRALinear(attn.k_proj, bank=bank, seed=seed))
        if cfg.target_submodule in ("v", "qkv"):
            _replace_linear(attn, "v_proj", VeRALinear(attn.v_proj, bank=bank, seed=seed))
        return

    if method == "ia3":
        if cfg.target_submodule in ("q", "qkv"):
            _replace_linear(attn, "q_proj", IA3Linear(attn.q_proj))
        if cfg.target_submodule in ("k", "qkv"):
            _replace_linear(attn, "k_proj", IA3Linear(attn.k_proj))
        if cfg.target_submodule in ("v", "qkv"):
            _replace_linear(attn, "v_proj", IA3Linear(attn.v_proj))
        return

    if method == "layernorm":
        set_layernorm_trainable(model, layer_indices=[layer_idx])
        return

    if method == "partial":
        set_partial_trainable(
            model, layer_indices=[layer_idx], target_submodule=cfg.target_submodule
        )
        return

    raise ValueError(f"未知 PEFT 方法：{method}")


def run_layerwise_peft(config_path: str, run_dir: Path) -> None:
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)
    artifacts = ensure_artifacts(run_dir)

    seed = int(cfg.get("seed", 1234))
    set_seed(seed)

    if str(cfg.get("model", {}).get("type")) == "internvl2_hf":
        if bool(cfg.get("peft", {}).get("multi_layer", False)):
            _run_multilayer_peft_internvl2(cfg, run_dir=run_dir)
        else:
            _run_layerwise_peft_internvl2(cfg, run_dir=run_dir)
        return

    if str(cfg.get("model", {}).get("type")) in {"qwen25_vl_hf", "qwen2_5_vl_hf"}:
        _run_layerwise_peft_qwen25vl(cfg, run_dir=run_dir)
        return

    device = str(cfg.get("device", "cpu"))
    model_base = _build_model(cfg).to(device)
    x_train, y_train, x_eval, y_eval = _make_data(cfg, seed=seed)
    x_train, y_train = x_train.to(device), y_train.to(device)
    x_eval, y_eval = x_eval.to(device), y_eval.to(device)

    d_cfg = cfg["data"]
    t_cfg = cfg["train"]

    p = cfg["peft"]
    repeats = int(p.get("repeats", 3))
    method = str(p.get("method", "lora"))
    target_submodule = str(p.get("target_submodule", "qkv"))
    layers = _parse_layers(str(p.get("layers", "0")))
    lora_cfg = p.get("lora", {})

    peft_cfg = PeftConfig(
        method=method,
        target_submodule=target_submodule,
        lora_r=int(lora_cfg.get("r", 32)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.0)),
        vera_r=int(p.get("vera_r", 32)),
        repeats=repeats,
    )

    base_acc = _eval_acc(model_base, x_eval, y_eval, batch_size=int(d_cfg["batch_size"]))
    metrics_path = run_dir / "metrics.jsonl"

    summary: dict[str, Any] = {
        "base_acc": base_acc,
        "method": method,
        "target_submodule": target_submodule,
        "layers": layers,
        "results": {},
    }

    for layer_idx in tqdm(layers, desc=f"peft={method}"):
        scores: list[float] = []
        for r in range(repeats):
            model = _build_model(cfg).to(device)
            _inject_method(
                model, method=method, layer_idx=layer_idx, cfg=peft_cfg, seed=seed + 10_000 * r
            )
            _train_steps(
                model,
                x_train=x_train,
                y_train=y_train,
                batch_size=int(d_cfg["batch_size"]),
                steps=int(t_cfg["steps"]),
                lr=float(t_cfg["lr"]),
                weight_decay=float(t_cfg.get("weight_decay", 0.0)),
            )
            acc = _eval_acc(model, x_eval, y_eval, batch_size=int(d_cfg["batch_size"]))
            scores.append(acc)
        med = median(scores)
        delta = med - base_acc
        rec = {
            "layer": layer_idx,
            "scores": scores,
            "median": med,
            "delta": delta,
            "base": base_acc,
        }
        append_jsonl(metrics_path, rec)
        summary["results"][str(layer_idx)] = rec

    import pandas as pd

    flat = []
    for k, v in summary["results"].items():
        flat.append({"layer": int(k), "median": v["median"], "delta": v["delta"]})
    pd.DataFrame(flat).sort_values("layer").to_csv(
        artifacts.tables_dir / "peft_layerwise_summary.csv", index=False
    )

    write_json(run_dir / "summary.json", summary)
    logger.info("逐层 PEFT 完成：%s", run_dir)


def _parse_eval_tasks(e: dict[str, Any]) -> list[EvalTask]:
    if "benches" in e:
        tasks: list[EvalTask] = []
        for item in list(e["benches"]):
            tasks.append(
                EvalTask(
                    bench=str(item["bench"]),
                    hf_id=str(item["hf_id"]) if item.get("hf_id") is not None else None,
                    split=str(item.get("split", "test")),
                    subset=item.get("subset"),
                    streaming=bool(item.get("streaming", False)),
                    local_dir=str(item["local_dir"]) if item.get("local_dir") is not None else None,
                    cache_dir=str(item["cache_dir"]) if item.get("cache_dir") is not None else None,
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
            split=str(e.get("split", "test")),
            subset=e.get("subset"),
            streaming=bool(e.get("streaming", False)),
            local_dir=str(e["local_dir"]) if e.get("local_dir") is not None else None,
            cache_dir=str(e["cache_dir"]) if e.get("cache_dir") is not None else None,
            limit=int(e["limit"]) if e.get("limit") is not None else None,
            limit_examples=int(e["limit_examples"])
            if e.get("limit_examples") is not None
            else None,
            max_new_tokens=int(e.get("max_new_tokens", 64)),
        )
    ]


def _run_layerwise_peft_internvl2(cfg: dict[str, Any], run_dir: Path) -> None:
    m = cfg["model"]
    device = str(m.get("device", "cuda"))
    dtype = str(m.get("dtype", "bfloat16"))
    image_size = int(m.get("image_size", 448))
    max_num_tiles = int(m.get("max_num_tiles", 12))

    model, tokenizer = load_internvl2_model_and_tokenizer(
        snapshot_dir=str(m["snapshot_dir"]), device=device, dtype=dtype
    )
    model_device = next(model.parameters()).device

    # 训练数据与超参
    t_cfg = cfg["train"]
    mixture_jsonl = str(t_cfg["mixture_jsonl"])
    train_limit = t_cfg.get("limit")
    batch_size = int(t_cfg.get("batch_size", 1))
    grad_accum = int(t_cfg.get("grad_accum", 1))
    steps = int(t_cfg.get("steps", 200))
    lr = float(t_cfg.get("lr", 1e-4))
    weight_decay = float(t_cfg.get("weight_decay", 0.0))
    max_length = int(t_cfg.get("max_length", 2048))
    warmup_ratio = float(t_cfg.get("warmup_ratio", 0.03))

    ds = JsonlMixtureDataset(
        mixture_jsonl, limit=int(train_limit) if train_limit is not None else None
    )
    get_conv_template = get_conv_template_getter(model)

    def collate(batch: list[Any]) -> dict[str, Any]:
        pixel_values_list = []
        fulls = []
        prefix_lens = []
        for ex in batch:
            img = load_image_from_ref(ex.image)
            pv = load_image_from_pil(img, input_size=image_size, max_num=max_num_tiles)
            # 关键：避免由于 max_length 截断导致 <IMG_CONTEXT> 数量 < vit_embeds 数量。
            #
            # 现象：训练/评测日志会反复出现
            #   input_embeds[selected].shape != vit_embeds.shape
            # 这通常意味着文本序列被截断，导致输入里的 <IMG_CONTEXT> token 数量不足，
            # 但视觉侧仍按原 tiles 数产生 vit_embeds，最终只能强行截断 vit_embeds，
            # 训练信号会非常不稳定。
            #
            # 修复：在构造 prompt 时动态缩小 n_tiles，直到 full 的 token 长度 <= max_length。
            n_tiles = int(pv.shape[0])
            while True:
                prefix, full = build_internvl2_prompt_pair(
                    model, get_conv_template, ex.prompt, ex.answer, n_tiles=n_tiles
                )
                # 注意：full 可能包含大段 LaTeX/HTML，直接“不截断 tokenize”开销很大。
                # 这里仅用“截断到 max_length+1”判断是否超长。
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

    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(t_cfg.get("num_workers", 4)),
        persistent_workers=bool(int(t_cfg.get("num_workers", 4)) > 0),
        collate_fn=collate,
    )

    warmup_steps = max(1, int(steps * warmup_ratio))

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        remain = max(steps - warmup_steps, 1)
        return lr * max(0.0, 1.0 - (step - warmup_steps) / remain)

    def train_steps(trainable_params: list[torch.nn.Parameter]) -> float:
        model.train()
        opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
        it = iter(dl)
        opt.zero_grad(set_to_none=True)
        last_loss = 0.0
        amp = torch.cuda.amp.autocast if str(model_device).startswith("cuda") else None
        amp_dtype = dtype_from_str(dtype)
        with _checkpoint_use_reentrant_false():
            for step in range(steps):
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(dl)
                    batch = next(it)
                for k in ["pixel_values", "input_ids", "attention_mask", "labels", "image_flags"]:
                    batch[k] = batch[k].to(device=model_device)
                batch["pixel_values"] = batch["pixel_values"].to(dtype=amp_dtype)
                step_lr = lr_at(step)
                for g in opt.param_groups:
                    g["lr"] = step_lr
                if amp is not None:
                    with amp(dtype=amp_dtype):
                        out = model(**batch)
                        loss = out.loss
                else:
                    out = model(**batch)
                    loss = out.loss
                last_loss = float(loss.item())
                (loss / grad_accum).backward()
                if (step + 1) % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
        return last_loss

    # 评测任务
    tasks = _parse_eval_tasks(cfg["eval"])

    p_cfg = cfg["peft"]
    repeats = int(p_cfg.get("repeats", 3))
    method = str(p_cfg.get("method", "lora"))
    target_submodule = str(p_cfg.get("target_submodule", "qkv"))
    layers = _parse_layers(str(p_cfg.get("layers", f"0-{internvl2_num_vision_layers(model) - 1}")))
    train_lm_head = bool(p_cfg.get("train_lm_head", False))
    train_mlp1 = bool(p_cfg.get("train_mlp1", False))
    train_llm_last_layer = bool(p_cfg.get("train_llm_last_layer", False))
    lora_cfg = p_cfg.get("lora", {})
    prompt_template = str(m.get("prompt_template", "") or "")

    metrics_path = run_dir / "metrics.jsonl"
    base_summary_path = run_dir / "base_summary.json"
    done = _load_layerwise_done(metrics_path)
    continue_on_error = bool(cfg.get("continue_on_error", False))

    # base eval 可能非常耗时：若已存在 base_summary 或可从历史日志恢复，则跳过重跑
    base_summary: dict[str, Any] | None = None
    if base_summary_path.exists():
        try:
            base_summary = json.loads(base_summary_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            base_summary = None
    if base_summary is None:
        shared = os.environ.get("PREPEFT_BASE_SUMMARY")
        if shared:
            p = Path(shared)
            if p.exists():
                try:
                    base_summary = json.loads(p.read_text(encoding="utf-8"))
                    write_json(base_summary_path, base_summary)
                    logger.info("已从 PREPEFT_BASE_SUMMARY 载入 base_summary：%s", str(p))
                except Exception:  # noqa: BLE001
                    base_summary = None
    if base_summary is None:
        for cand in [run_dir / "logs" / "run.log", run_dir / "nohup.log"]:
            parsed = _parse_base_summary_from_log(cand)
            if parsed is not None:
                base_summary = parsed
                write_json(base_summary_path, base_summary)
                logger.info("已从日志恢复 base_summary：%s", cand)
                break
    if base_summary is None:
        base_summary = run_eval_tasks(
            chat_fn=lambda image, question, max_tokens: internvl2_chat(
                model=model,
                tokenizer=tokenizer,
                image=image,
                question=question,
                max_new_tokens=int(max_tokens),
                image_size=image_size,
                max_num_tiles=max_num_tiles,
                dtype=dtype,
                device=device,
                prompt_template=prompt_template,
            ),
            tasks=tasks,
            metrics_path=None,
            save_predictions_csv=None,
        )
        write_json(base_summary_path, base_summary)
    summary: dict[str, Any] = {
        "model": {"snapshot_dir": str(m["snapshot_dir"]), "dtype": dtype, "device": device},
        "train": {"steps": steps, "batch_size": batch_size, "grad_accum": grad_accum, "lr": lr},
        "peft": {
            "method": method,
            "target_submodule": target_submodule,
            "layers": layers,
            "repeats": repeats,
            "train_lm_head": train_lm_head,
            "train_mlp1": train_mlp1,
            "train_llm_last_layer": train_llm_last_layer,
        },
        "base": base_summary,
        "results": {},
        "errors": [],
    }
    # 先落盘一个 summary.json，避免“跑了几小时但没产物”
    write_json(run_dir / "summary.json", summary)

    for layer_idx in tqdm(layers, desc=f"peft={method}"):
        per_layer: list[dict[str, Any]] = []
        for r in range(repeats):
            if (int(layer_idx), int(r)) in done:
                continue
            patch = InternVL2LayerPatch(
                layer_idx=int(layer_idx),
                method=str(method),
                target_submodule=str(target_submodule),
                lora_r=int(lora_cfg.get("r", 32)),
                lora_alpha=int(lora_cfg.get("alpha", 32)),
                lora_dropout=float(lora_cfg.get("dropout", 0.0)),
                vera_r=int(p_cfg.get("vera_r", 32)),
                seed=int(cfg.get("seed", 1234)) + 10_000 * r + 100 * int(layer_idx),
                train_lm_head=train_lm_head,
                train_mlp1=train_mlp1,
                train_llm_last_layer=train_llm_last_layer,
            )
            try:
                patch.apply(model)
                trainable = [p for p in model.parameters() if p.requires_grad]
                if not trainable:
                    raise RuntimeError(
                        "未找到可训练参数（requires_grad=True 为空），请检查注入是否生效"
                    )
                last_loss = train_steps(trainable)

                # 落盘：仅保存可训练参数（adapter/trainable_state），用于后续“只换评测口径不重训”
                if bool(p_cfg.get("save_trainable_state", True)):
                    _save_trainable_state(
                        model,
                        run_dir / "trainable_states" / f"layer{int(layer_idx)}_repeat{int(r)}.pt",
                    )

                model.eval()
                eval_summary = run_eval_tasks(
                    chat_fn=lambda image, question, max_tokens: internvl2_chat(
                        model=model,
                        tokenizer=tokenizer,
                        image=image,
                        question=question,
                        max_new_tokens=int(max_tokens),
                        image_size=image_size,
                        max_num_tiles=max_num_tiles,
                        dtype=dtype,
                        device=device,
                        prompt_template=prompt_template,
                    ),
                    tasks=tasks,
                    metrics_path=None,
                    save_predictions_csv=None,
                )
                model.train()

                rec = {
                    "layer": int(layer_idx),
                    "repeat": r,
                    "train_last_loss": last_loss,
                    "eval": eval_summary,
                }
                append_jsonl(metrics_path, rec)
                per_layer.append(rec)
                done.add((int(layer_idx), int(r)))
            except Exception as e:  # noqa: BLE001
                err = {
                    "layer": int(layer_idx),
                    "repeat": int(r),
                    "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc(limit=50),
                }
                append_jsonl(metrics_path, err)
                summary["errors"].append(err)
                write_json(run_dir / "summary.json", summary)
                if not continue_on_error:
                    raise
            finally:
                try:
                    patch.restore(model)
                except Exception:  # noqa: BLE001
                    pass

        summary["results"][str(layer_idx)] = per_layer
        write_json(run_dir / "summary.json", summary)

    write_json(run_dir / "summary.json", summary)
    logger.info("逐层 PEFT（InternVL2）完成：%s", run_dir)


def _run_multilayer_peft_internvl2(cfg: dict[str, Any], run_dir: Path) -> None:
    """
    InternVL2-1B 多层联合训练（同一轮内对多层同时注入/解冻）。
    """
    m = cfg["model"]
    device = str(m.get("device", "cuda"))
    dtype = str(m.get("dtype", "bfloat16"))
    image_size = int(m.get("image_size", 448))
    max_num_tiles = int(m.get("max_num_tiles", 12))

    model, tokenizer = load_internvl2_model_and_tokenizer(
        snapshot_dir=str(m["snapshot_dir"]), device=device, dtype=dtype
    )
    model_device = next(model.parameters()).device

    # 训练数据与超参
    t_cfg = cfg["train"]
    mixture_jsonl = str(t_cfg["mixture_jsonl"])
    train_limit = t_cfg.get("limit")
    batch_size = int(t_cfg.get("batch_size", 1))
    grad_accum = int(t_cfg.get("grad_accum", 1))
    steps = int(t_cfg.get("steps", 200))
    lr = float(t_cfg.get("lr", 1e-4))
    weight_decay = float(t_cfg.get("weight_decay", 0.0))
    max_length = int(t_cfg.get("max_length", 2048))
    warmup_ratio = float(t_cfg.get("warmup_ratio", 0.03))

    ds = JsonlMixtureDataset(
        mixture_jsonl, limit=int(train_limit) if train_limit is not None else None
    )
    get_conv_template = get_conv_template_getter(model)

    def collate(batch: list[Any]) -> dict[str, Any]:
        pixel_values_list = []
        fulls = []
        prefix_lens = []
        for ex in batch:
            img = load_image_from_ref(ex.image)
            pv = load_image_from_pil(img, input_size=image_size, max_num=max_num_tiles)
            n_tiles = int(pv.shape[0])
            while True:
                prefix, full = build_internvl2_prompt_pair(
                    model, get_conv_template, ex.prompt, ex.answer, n_tiles=n_tiles
                )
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

    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(t_cfg.get("num_workers", 4)),
        persistent_workers=bool(int(t_cfg.get("num_workers", 4)) > 0),
        collate_fn=collate,
    )

    warmup_steps = max(1, int(steps * warmup_ratio))

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        remain = max(steps - warmup_steps, 1)
        return lr * max(0.0, 1.0 - (step - warmup_steps) / remain)

    def train_steps(trainable_params: list[torch.nn.Parameter]) -> float:
        model.train()
        opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
        it = iter(dl)
        opt.zero_grad(set_to_none=True)
        last_loss = 0.0
        amp = torch.cuda.amp.autocast if str(model_device).startswith("cuda") else None
        amp_dtype = dtype_from_str(dtype)
        with _checkpoint_use_reentrant_false():
            for step in range(steps):
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(dl)
                    batch = next(it)
                for k in ["pixel_values", "input_ids", "attention_mask", "labels", "image_flags"]:
                    batch[k] = batch[k].to(device=model_device)
                batch["pixel_values"] = batch["pixel_values"].to(dtype=amp_dtype)
                step_lr = lr_at(step)
                for g in opt.param_groups:
                    g["lr"] = step_lr
                if amp is not None:
                    with amp(dtype=amp_dtype):
                        out = model(**batch)
                        loss = out.loss
                else:
                    out = model(**batch)
                    loss = out.loss
                last_loss = float(loss.item())
                (loss / grad_accum).backward()
                if (step + 1) % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
        return last_loss

    # 评测任务
    tasks = _parse_eval_tasks(cfg["eval"])

    p_cfg = cfg["peft"]
    repeats = int(p_cfg.get("repeats", 1))
    method = str(p_cfg.get("method", "lora"))
    target_submodule = str(p_cfg.get("target_submodule", "qkv"))
    layers = _parse_layers(p_cfg.get("layers", f"0-{internvl2_num_vision_layers(model) - 1}"))
    train_lm_head = bool(p_cfg.get("train_lm_head", False))
    train_mlp1 = bool(p_cfg.get("train_mlp1", False))
    train_llm_last_layer = bool(p_cfg.get("train_llm_last_layer", False))
    lora_cfg = p_cfg.get("lora", {})
    prompt_template = str(m.get("prompt_template", "") or "")

    metrics_path = run_dir / "metrics.jsonl"
    base_summary_path = run_dir / "base_summary.json"
    done = _load_multilayer_done(metrics_path)
    continue_on_error = bool(cfg.get("continue_on_error", False))

    # base eval
    base_summary: dict[str, Any] | None = None
    if base_summary_path.exists():
        try:
            base_summary = json.loads(base_summary_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            base_summary = None
    if base_summary is None:
        shared = os.environ.get("PREPEFT_BASE_SUMMARY")
        if shared:
            p = Path(shared)
            if p.exists():
                try:
                    base_summary = json.loads(p.read_text(encoding="utf-8"))
                    write_json(base_summary_path, base_summary)
                    logger.info("已从 PREPEFT_BASE_SUMMARY 载入 base_summary：%s", str(p))
                except Exception:  # noqa: BLE001
                    base_summary = None
    if base_summary is None:
        for cand in [run_dir / "logs" / "run.log", run_dir / "nohup.log"]:
            parsed = _parse_base_summary_from_log(cand)
            if parsed is not None:
                base_summary = parsed
                write_json(base_summary_path, base_summary)
                logger.info("已从日志恢复 base_summary：%s", cand)
                break
    if base_summary is None:
        base_summary = run_eval_tasks(
            chat_fn=lambda image, question, max_tokens: internvl2_chat(
                model=model,
                tokenizer=tokenizer,
                image=image,
                question=question,
                max_new_tokens=int(max_tokens),
                image_size=image_size,
                max_num_tiles=max_num_tiles,
                dtype=dtype,
                device=device,
                prompt_template=prompt_template,
            ),
            tasks=tasks,
            metrics_path=None,
            save_predictions_csv=None,
        )
        write_json(base_summary_path, base_summary)

    summary: dict[str, Any] = {
        "model": {"snapshot_dir": str(m["snapshot_dir"]), "dtype": dtype, "device": device},
        "train": {"steps": steps, "batch_size": batch_size, "grad_accum": grad_accum, "lr": lr},
        "peft": {
            "method": method,
            "target_submodule": target_submodule,
            "layers": layers,
            "repeats": repeats,
            "multi_layer": True,
            "train_lm_head": train_lm_head,
            "train_mlp1": train_mlp1,
            "train_llm_last_layer": train_llm_last_layer,
        },
        "base": base_summary,
        "results": [],
        "errors": [],
    }
    write_json(run_dir / "summary.json", summary)

    layers_tag = "_".join(str(x) for x in layers)

    for r in range(repeats):
        if int(r) in done:
            continue
        patches: list[InternVL2LayerPatch] = []
        try:
            # 先冻结，再对多层注入/解冻
            for i, layer_idx in enumerate(layers):
                patch = InternVL2LayerPatch(
                    layer_idx=int(layer_idx),
                    method=str(method),
                    target_submodule=str(target_submodule),
                    lora_r=int(lora_cfg.get("r", 32)),
                    lora_alpha=int(lora_cfg.get("alpha", 32)),
                    lora_dropout=float(lora_cfg.get("dropout", 0.0)),
                    vera_r=int(p_cfg.get("vera_r", 32)),
                    seed=int(cfg.get("seed", 1234)) + 10_000 * r + 100 * int(layer_idx),
                    train_lm_head=train_lm_head,
                    train_mlp1=train_mlp1,
                    train_llm_last_layer=train_llm_last_layer,
                )
                patch.apply(model, freeze=(i == 0))
                patches.append(patch)

            trainable = [p for p in model.parameters() if p.requires_grad]
            if not trainable:
                raise RuntimeError(
                    "未找到可训练参数（requires_grad=True 为空），请检查注入是否生效"
                )
            last_loss = train_steps(trainable)

            if bool(p_cfg.get("save_trainable_state", True)):
                _save_trainable_state(
                    model,
                    run_dir / "trainable_states" / f"layers_{layers_tag}_repeat{int(r)}.pt",
                )

            model.eval()
            eval_summary = run_eval_tasks(
                chat_fn=lambda image, question, max_tokens: internvl2_chat(
                    model=model,
                    tokenizer=tokenizer,
                    image=image,
                    question=question,
                    max_new_tokens=int(max_tokens),
                    image_size=image_size,
                    max_num_tiles=max_num_tiles,
                    dtype=dtype,
                    device=device,
                    prompt_template=prompt_template,
                ),
                tasks=tasks,
                metrics_path=None,
                save_predictions_csv=None,
            )
            model.train()

            rec = {
                "layers": [int(x) for x in layers],
                "repeat": r,
                "train_last_loss": last_loss,
                "eval": eval_summary,
            }
            append_jsonl(metrics_path, rec)
            summary["results"].append(rec)
            write_json(run_dir / "summary.json", summary)
        except Exception as e:  # noqa: BLE001
            err = {
                "layers": [int(x) for x in layers],
                "repeat": int(r),
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(limit=50),
            }
            append_jsonl(metrics_path, err)
            summary["errors"].append(err)
            write_json(run_dir / "summary.json", summary)
            if not continue_on_error:
                raise
        finally:
            for patch in patches:
                try:
                    patch.restore(model)
                except Exception:  # noqa: BLE001
                    pass

    write_json(run_dir / "summary.json", summary)
    logger.info("多层 PEFT（InternVL2）完成：%s", run_dir)


def _run_layerwise_peft_qwen25vl(cfg: dict[str, Any], run_dir: Path) -> None:
    """
    Qwen2.5-VL-3B：逐层 PEFT（仅针对 vision encoder 的 fused qkv + norm）。

    说明：
    - 训练样本来自 JsonlMixtureDataset（image + prompt + answer）。
    - 用 processor.apply_chat_template 构造 prefix/full，通过 prefix_len 做 label mask。
    - 评测复用 run_eval_tasks（mmstar/7bench 都支持），chat_fn 直接调用同一个模型的 generate。
    """
    m = cfg["model"]
    snapshot_dir = str(m["snapshot_dir"])
    device = str(m.get("device", "cuda"))
    dtype = str(m.get("dtype", "bfloat16"))
    answer_only = bool(m.get("answer_only", True))

    # transformers 加载（避免引入额外依赖模块；版本 guard 由 eval/qwen25_vl.py 提供，
    # 但这里保持最小）
    import transformers  # noqa: PLC0415

    model_cls = getattr(
        transformers,
        "Qwen2_5_VLForConditionalGeneration",
        transformers.AutoModelForVision2Seq,
    )
    processor_cls = transformers.AutoProcessor

    processor = processor_cls.from_pretrained(snapshot_dir, trust_remote_code=False)
    model = model_cls.from_pretrained(
        snapshot_dir,
        torch_dtype=dtype_from_str(dtype),
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    model.to(torch.device(device))
    model.train()
    # 训练时关闭 KV cache，省显存且避免某些模型默认开 cache 导致的 OOM
    try:
        if getattr(model, "config", None) is not None:
            model.config.use_cache = False  # type: ignore[attr-defined]
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.use_cache = False  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass

    tok = getattr(processor, "tokenizer", None)
    if tok is None:
        tok = transformers.AutoTokenizer.from_pretrained(snapshot_dir, trust_remote_code=False)

    # 训练数据与超参
    t_cfg = cfg["train"]
    mixture_jsonl = str(t_cfg["mixture_jsonl"])
    train_limit = t_cfg.get("limit")
    batch_size = int(t_cfg.get("batch_size", 1))
    grad_accum = int(t_cfg.get("grad_accum", 1))
    steps = int(t_cfg.get("steps", 200))
    lr = float(t_cfg.get("lr", 4e-5))
    weight_decay = float(t_cfg.get("weight_decay", 0.01))
    max_length = int(t_cfg.get("max_length", 2048))
    warmup_ratio = float(t_cfg.get("warmup_ratio", 0.03))
    # Qwen2.5-VL 的视觉 token 数会随输入分辨率变化；默认 max_pixels 很大，极易把序列撑爆，
    # 再配合 truncation 会触发 “image token count mismatch” 的硬错误。
    # 这里默认把 max_pixels 限制到 1024*1024（可在 config 里显式覆盖）。
    image_min_pixels = int(
        t_cfg.get(
            "image_min_pixels",
            getattr(getattr(processor, "image_processor", None), "min_pixels", 3136),
        )
        or 3136
    )
    image_max_pixels = int(
        t_cfg.get(
            "image_max_pixels",
            min(
                int(
                    getattr(getattr(processor, "image_processor", None), "max_pixels", 1024 * 1024)
                ),
                1024 * 1024,
            ),
        )
        or (1024 * 1024)
    )
    image_max_pixels_floor = int(
        t_cfg.get("image_max_pixels_floor", image_min_pixels) or image_min_pixels
    )
    max_pixels_retries = int(t_cfg.get("image_max_pixels_retries", 6) or 6)
    gradient_checkpointing = bool(t_cfg.get("gradient_checkpointing", True))

    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
            if getattr(model, "config", None) is not None:
                model.config.use_cache = False  # type: ignore[attr-defined]
            # LoRA/部分参数训练 + checkpoint（reentrant）时，
            # 若输入不 require_grad 会导致整条链路无梯度。
            # transformers 通用做法：enable_input_require_grads() 给输入 embedding 输出加 hook。
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            # 视觉侧同理：逐层 PEFT 只训练 vision blocks 的少量参数。
            # Qwen2.5-VL 的 visual.get_input_embeddings() 没实现
            # （enable_input_require_grads 会报 NotImplementedError），这里改用 hook：
            # 让 patch_embed 输出在训练时 requires_grad=True，从而保证 reentrant checkpoint
            # 不会切断梯度。
            vis = getattr(getattr(model, "model", None), "visual", None)
            if vis is not None and hasattr(vis, "patch_embed"):
                patch_embed = getattr(vis, "patch_embed", None)
                if isinstance(patch_embed, nn.Module):

                    def _peft_require_grad_hook(_m, _inp, out):  # type: ignore[no-untyped-def]
                        if not torch.is_grad_enabled():
                            return out
                        if isinstance(out, torch.Tensor):
                            out.requires_grad_(True)
                            return out
                        if isinstance(out, (tuple, list)):
                            new = []
                            changed = False
                            for x in out:
                                if isinstance(x, torch.Tensor):
                                    x.requires_grad_(True)
                                    changed = True
                                new.append(x)
                            return type(out)(new) if changed else out
                        return out

                    # 避免重复注册：只在第一次进入时挂一次
                    if not hasattr(patch_embed, "_prepeft_require_grad_hook"):
                        h = patch_embed.register_forward_hook(_peft_require_grad_hook)
                        patch_embed._prepeft_require_grad_hook = h
        except Exception:  # noqa: BLE001
            pass

    ds = JsonlMixtureDataset(
        mixture_jsonl, limit=int(train_limit) if train_limit is not None else None
    )

    def _build_qwen_prompt_pair(img, prompt: str, answer: str) -> tuple[str, str]:
        q = str(prompt).strip()
        a = str(answer).strip()
        if answer_only:
            q = q.rstrip() + "\n请只输出最终答案，不要输出解释或多余内容。"

        user = [
            {
                "role": "user",
                "content": [{"type": "image", "image": img}, {"type": "text", "text": q}],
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

    def collate(batch: list[Any]) -> dict[str, Any]:
        # 为了稳定且可控地省显存，Qwen 逐层 PEFT 口径强制 batch_size=1。
        # （否则 logits_to_keep 的“仅算答案 token loss”优化会变复杂且更易 OOM）
        if len(batch) != 1:
            raise RuntimeError(
                f"Qwen2.5-VL 逐层 PEFT 目前仅支持 batch_size=1，但实际拿到 batch={len(batch)}"
            )
        ex = batch[0]
        img = load_image_from_ref(ex.image)
        prefix, full = _build_qwen_prompt_pair(img, ex.prompt, ex.answer)

        # 关键修复：
        # - 禁用 processor 内部 truncation（否则会触发 image token mismatch）
        # - 通过 max_pixels 动态压缩图片 token 数，保证序列长度 <= max_length
        cur_max_pixels = int(image_max_pixels)
        last_err: Exception | None = None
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
                # 过长：优先继续压缩图片（而不是截断文本，避免训练目标被截没）
                if cur_max_pixels <= int(image_max_pixels_floor):
                    raise ValueError(
                        f"样本序列过长且已到 max_pixels 下限："
                        f"full_len={full_len} prefix_len={prefix_len} "
                        f"max_length={int(max_length)} max_pixels={cur_max_pixels} "
                        f"floor={int(image_max_pixels_floor)}"
                    )
                next_max = max(int(cur_max_pixels * 0.75), int(image_max_pixels_floor))
                if next_max >= cur_max_pixels:
                    next_max = max(int(cur_max_pixels - 1), int(image_max_pixels_floor))
                cur_max_pixels = int(next_max)
                last_err = None
                continue
            except Exception as e:  # noqa: BLE001
                last_err = e
                # 若是 processor/数据导致的异常，也尝试继续缩小 max_pixels（有时能躲开极端分辨率）
                if cur_max_pixels <= int(image_max_pixels_floor):
                    raise
                next_max = max(int(cur_max_pixels * 0.75), int(image_max_pixels_floor))
                if next_max >= cur_max_pixels:
                    next_max = max(int(cur_max_pixels - 1), int(image_max_pixels_floor))
                cur_max_pixels = int(next_max)
                continue
        else:
            raise RuntimeError(f"多次尝试仍无法构造输入（last_err={last_err})")

        input_ids = full_inp["input_ids"]
        attention_mask = full_inp.get("attention_mask")
        labels = input_ids.clone()

        # prefix_len：按 prefix attention_mask 的有效 token 数（每样本不同）
        prefix_mask = prefix_inp.get("attention_mask")
        if prefix_mask is None:
            # 兜底：没有 attention_mask 就按长度估计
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

    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(t_cfg.get("num_workers", 4)),
        persistent_workers=bool(int(t_cfg.get("num_workers", 4)) > 0),
        collate_fn=collate,
    )
    dl_iter = iter(dl)

    # 优化器与 warmup
    def _lr_schedule(step: int) -> float:
        warmup = max(1, int(round(float(steps) * float(warmup_ratio))))
        if step < warmup:
            return float(lr) * float(step + 1) / float(warmup)
        return float(lr)

    def train_steps(trainable: list[torch.Tensor]) -> float:
        import torch.nn.functional as F  # noqa: PLC0415

        opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=float(weight_decay))
        last_loss = float("nan")
        opt.zero_grad(set_to_none=True)
        checked_param_grads = False

        # 强制把 checkpoint 的默认 reentrant 关掉：
        # 避免“输入不 require_grad → 整条链路无梯度”的隐蔽失败
        with _checkpoint_use_reentrant_false():
            for step in tqdm(range(int(steps)), desc="train", leave=False):
                nonlocal dl_iter
                try:
                    batch = next(dl_iter)
                except StopIteration:
                    dl_iter = iter(dl)
                    batch = next(dl_iter)

                # move to device
                for k, v in list(batch.items()):
                    if hasattr(v, "to"):
                        batch[k] = v.to(torch.device(device))

                labels = batch.pop("labels")
                # 省显存关键点：
                # - 不把 labels 传进 model.forward（否则 transformers 的默认 loss 会 logits.float()
                #   并触发大显存峰值）
                # - 利用 Qwen2.5-VL 的 logits_to_keep，只计算“需要算 loss 的 token”对应的 logits
                #   （我们的 labels 已 mask 掉 prefix，只剩答案 token）
                labels_shift = labels[:, 1:]
                mask = labels_shift != -100
                if not bool(mask.any().item()):
                    # 极端样本：没有可训练 token，跳过
                    continue

                # batch_size=1：直接挑出需要算 loss 的位置，logits_to_keep 用 1D indices 精确切片
                if int(labels.shape[0]) == 1:
                    idx = torch.nonzero(mask[0], as_tuple=False).flatten()
                    # logits 对应位置 i 预测 labels_shift[i]（与 transformers shift 逻辑一致）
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
                    # 计算每个样本未 mask 的最早位置，取最长 suffix
                    first_true = []
                    for row in mask:
                        if bool(row.any().item()):
                            first_true.append(int(row.float().argmax().item()))
                        else:
                            first_true.append(int(mask.shape[1]) - 1)
                    k = max(int(mask.shape[1]) - int(x) for x in first_true)
                    k = max(1, int(k))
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

                loss = loss / float(grad_accum)
                loss.backward()

                # 防止“看起来在训练，但可训练参数完全没梯度”的隐蔽失败
                # （尤其是 checkpoint 配置不当时）
                if not checked_param_grads:
                    any_grad = False
                    for p in trainable:
                        if p.grad is not None:
                            any_grad = True
                            break
                    if not any_grad:
                        raise RuntimeError(
                            "可训练参数在 backward 后仍无梯度。"
                            "通常是 gradient checkpointing(reentrant) 导致的梯度被切断，"
                            "或注入的 PEFT 模块未参与 forward。"
                        )
                    checked_param_grads = True

                last_loss = float(loss.detach().cpu().item()) * float(grad_accum)

                if (step + 1) % int(grad_accum) == 0:
                    for pg in opt.param_groups:
                        pg["lr"] = float(_lr_schedule(step))
                    opt.step()
                    opt.zero_grad(set_to_none=True)
        return float(last_loss)

    # PEFT 配置
    p_cfg = cfg["peft"]
    method = str(p_cfg.get("method", "lora")).lower()
    target_submodule = str(p_cfg.get("target_submodule", "qkv")).lower()
    layers = _parse_layers(str(p_cfg.get("layers", f"0-{qwen25vl_num_vision_layers(model) - 1}")))
    repeats = int(p_cfg.get("repeats", 1))
    multi_layer = bool(p_cfg.get("multi_layer", False))
    train_lm_head = bool(p_cfg.get("train_lm_head", False))
    continue_on_error = bool(cfg.get("continue_on_error", True))
    lora_cfg = p_cfg.get("lora", {})

    tasks = _parse_eval_tasks(cfg["eval"])

    # base summary（优先复用外部提供）
    base_summary = None
    base_summary_path = run_dir / "base_summary.json"
    if os.environ.get("PREPEFT_BASE_SUMMARY"):
        try:
            base_summary = json.loads(
                Path(os.environ["PREPEFT_BASE_SUMMARY"]).read_text(encoding="utf-8")
            )
            logger.info(
                "已从 PREPEFT_BASE_SUMMARY 载入 base_summary：%s",
                os.environ["PREPEFT_BASE_SUMMARY"],
            )
            # 为了可追踪性：即使 base_summary 来自外部，也落盘到当前 run_dir。
            # 否则后续汇总脚本很难在不携带环境变量的情况下复现 Δ vs base。
            try:
                if not base_summary_path.exists():
                    write_json(base_summary_path, base_summary)
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            base_summary = None
    if base_summary is None and base_summary_path.exists():
        try:
            base_summary = json.loads(base_summary_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            base_summary = None
    if base_summary is None:
        # 直接用同一个模型做 base eval（只跑一次）
        model.eval()

        def _chat(image, question, max_tokens):  # type: ignore[no-untyped-def]
            q = str(question)
            if answer_only:
                q = q.rstrip() + "\n请只输出最终答案，不要输出解释或多余内容。"
            content = [{"type": "text", "text": q}]
            images = None
            if image is not None:
                content = [{"type": "image", "image": image}] + content
                images = [image]
            messages = [{"role": "user", "content": content}]
            prompt = processor.apply_chat_template(  # type: ignore[attr-defined]
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[prompt],
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=False,
                min_pixels=int(image_min_pixels),
                max_pixels=int(image_max_pixels),
            )
            for k, v in list(inputs.items()):
                if hasattr(v, "to"):
                    inputs[k] = v.to(torch.device(device))
            gen = model.generate(**inputs, max_new_tokens=int(max_tokens), do_sample=False)
            input_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
            new_ids = gen[:, input_len:] if input_len > 0 else gen
            text = tok.batch_decode(new_ids, skip_special_tokens=True)[0]
            return str(text).strip()

        base_summary = run_eval_tasks(
            chat_fn=_chat,
            tasks=tasks,
            metrics_path=None,
            save_predictions_csv=None,
        )
        write_json(base_summary_path, base_summary)
        model.train()

    metrics_path = run_dir / "metrics.jsonl"
    if multi_layer:
        done = _load_multilayer_done(metrics_path)

        summary: dict[str, Any] = {
            "model": {"snapshot_dir": snapshot_dir, "dtype": dtype, "device": device},
            "train": {
                "steps": steps,
                "batch_size": batch_size,
                "grad_accum": grad_accum,
                "lr": lr,
            },
            "peft": {
                "method": method,
                "target_submodule": target_submodule,
                "layers": layers,
                "repeats": repeats,
                "multi_layer": True,
                "train_lm_head": train_lm_head,
                "vision_layers": qwen25vl_num_vision_layers(model),
            },
            "base": base_summary,
            "results": [],
            "errors": [],
        }
        write_json(run_dir / "summary.json", summary)

        layers_tag = "_".join(str(x) for x in layers)

        for r in tqdm(range(repeats), desc=f"peft={method} multi_layer"):
            if int(r) in done:
                continue
            patches: list[Qwen25VLLayerPatch] = []
            try:
                for i, layer_idx in enumerate(layers):
                    patch = Qwen25VLLayerPatch(
                        layer_idx=int(layer_idx),
                        method=str(method),
                        target_submodule=str(target_submodule),
                        lora_r=int(lora_cfg.get("r", 32)),
                        lora_alpha=int(lora_cfg.get("alpha", 256)),
                        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
                        vera_r=int(p_cfg.get("vera_r", 32)),
                        seed=int(cfg.get("seed", 1234)) + 10_000 * r + 100 * int(layer_idx),
                        train_lm_head=train_lm_head,
                    )
                    patch.apply(model, freeze=(i == 0))
                    patches.append(patch)

                trainable = [p for p in model.parameters() if p.requires_grad]
                if not trainable:
                    raise RuntimeError(
                        "未找到可训练参数（requires_grad=True 为空），请检查注入是否生效"
                    )
                last_loss = train_steps(trainable)

                if bool(p_cfg.get("save_trainable_state", True)):
                    _save_trainable_state(
                        model,
                        run_dir / "trainable_states" / f"layers_{layers_tag}_repeat{int(r)}.pt",
                    )

                model.eval()

                def _chat(image, question, max_tokens):  # type: ignore[no-untyped-def]
                    q = str(question)
                    if answer_only:
                        q = q.rstrip() + "\n请只输出最终答案，不要输出解释或多余内容。"
                    content = [{"type": "text", "text": q}]
                    images = None
                    if image is not None:
                        content = [{"type": "image", "image": image}] + content
                        images = [image]
                    messages = [{"role": "user", "content": content}]
                    prompt = processor.apply_chat_template(  # type: ignore[attr-defined]
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    inputs = processor(
                        text=[prompt],
                        images=images,
                        return_tensors="pt",
                        padding=True,
                        truncation=False,
                        min_pixels=int(image_min_pixels),
                        max_pixels=int(image_max_pixels),
                    )
                    for k, v in list(inputs.items()):
                        if hasattr(v, "to"):
                            inputs[k] = v.to(torch.device(device))
                    gen = model.generate(**inputs, max_new_tokens=int(max_tokens), do_sample=False)
                    input_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
                    new_ids = gen[:, input_len:] if input_len > 0 else gen
                    text = tok.batch_decode(new_ids, skip_special_tokens=True)[0]
                    return str(text).strip()

                eval_summary = run_eval_tasks(
                    chat_fn=_chat,
                    tasks=tasks,
                    metrics_path=None,
                    save_predictions_csv=None,
                )
                model.train()

                rec = {
                    "layers": [int(x) for x in layers],
                    "repeat": int(r),
                    "train_last_loss": last_loss,
                    "eval": eval_summary,
                }
                append_jsonl(metrics_path, rec)
                summary["results"].append(rec)
                write_json(run_dir / "summary.json", summary)
                done.add(int(r))
            except Exception as e:  # noqa: BLE001
                err = {
                    "layers": [int(x) for x in layers],
                    "repeat": int(r),
                    "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc(limit=50),
                }
                append_jsonl(metrics_path, err)
                summary["errors"].append(err)
                write_json(run_dir / "summary.json", summary)
                if not continue_on_error:
                    raise
            finally:
                for patch in patches:
                    try:
                        patch.restore(model)
                    except Exception:  # noqa: BLE001
                        pass

        write_json(run_dir / "summary.json", summary)
        logger.info("多层 PEFT（Qwen2.5-VL）完成：%s", run_dir)
        return

    done = _load_layerwise_done(metrics_path)

    summary: dict[str, Any] = {
        "model": {"snapshot_dir": snapshot_dir, "dtype": dtype, "device": device},
        "train": {"steps": steps, "batch_size": batch_size, "grad_accum": grad_accum, "lr": lr},
        "peft": {
            "method": method,
            "target_submodule": target_submodule,
            "layers": layers,
            "repeats": repeats,
            "train_lm_head": train_lm_head,
            "vision_layers": qwen25vl_num_vision_layers(model),
        },
        "base": base_summary,
        "results": {},
        "errors": [],
    }
    write_json(run_dir / "summary.json", summary)

    for layer_idx in tqdm(layers, desc=f"peft={method}"):
        per_layer: list[dict[str, Any]] = []
        for r in range(repeats):
            if (int(layer_idx), int(r)) in done:
                continue
            patch = Qwen25VLLayerPatch(
                layer_idx=int(layer_idx),
                method=str(method),
                target_submodule=str(target_submodule),
                lora_r=int(lora_cfg.get("r", 32)),
                lora_alpha=int(lora_cfg.get("alpha", 256)),
                lora_dropout=float(lora_cfg.get("dropout", 0.05)),
                vera_r=int(p_cfg.get("vera_r", 32)),
                seed=int(cfg.get("seed", 1234)) + 10_000 * r + 100 * int(layer_idx),
                train_lm_head=train_lm_head,
            )
            try:
                patch.apply(model)
                trainable = [p for p in model.parameters() if p.requires_grad]
                if not trainable:
                    raise RuntimeError(
                        "未找到可训练参数（requires_grad=True 为空），请检查注入是否生效"
                    )
                last_loss = train_steps(trainable)

                # 落盘：仅保存可训练参数（adapter/trainable_state），用于后续“只换评测口径不重训”
                if bool(p_cfg.get("save_trainable_state", True)):
                    _save_trainable_state(
                        model,
                        run_dir / "trainable_states" / f"layer{int(layer_idx)}_repeat{int(r)}.pt",
                    )

                model.eval()

                def _chat(image, question, max_tokens):  # type: ignore[no-untyped-def]
                    q = str(question)
                    if answer_only:
                        q = q.rstrip() + "\n请只输出最终答案，不要输出解释或多余内容。"
                    content = [{"type": "text", "text": q}]
                    images = None
                    if image is not None:
                        content = [{"type": "image", "image": image}] + content
                        images = [image]
                    messages = [{"role": "user", "content": content}]
                    prompt = processor.apply_chat_template(  # type: ignore[attr-defined]
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    inputs = processor(
                        text=[prompt],
                        images=images,
                        return_tensors="pt",
                        padding=True,
                        truncation=False,
                        min_pixels=int(image_min_pixels),
                        max_pixels=int(image_max_pixels),
                    )
                    for k, v in list(inputs.items()):
                        if hasattr(v, "to"):
                            inputs[k] = v.to(torch.device(device))
                    gen = model.generate(**inputs, max_new_tokens=int(max_tokens), do_sample=False)
                    input_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
                    new_ids = gen[:, input_len:] if input_len > 0 else gen
                    text = tok.batch_decode(new_ids, skip_special_tokens=True)[0]
                    return str(text).strip()

                eval_summary = run_eval_tasks(
                    chat_fn=_chat,
                    tasks=tasks,
                    metrics_path=None,
                    save_predictions_csv=None,
                )
                model.train()

                rec = {
                    "layer": int(layer_idx),
                    "repeat": r,
                    "train_last_loss": last_loss,
                    "eval": eval_summary,
                }
                append_jsonl(metrics_path, rec)
                per_layer.append(rec)
                done.add((int(layer_idx), int(r)))
            except Exception as e:  # noqa: BLE001
                err = {
                    "layer": int(layer_idx),
                    "repeat": int(r),
                    "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc(limit=50),
                }
                append_jsonl(metrics_path, err)
                summary["errors"].append(err)
                write_json(run_dir / "summary.json", summary)
                if not continue_on_error:
                    raise
            finally:
                try:
                    patch.restore(model)
                except Exception:  # noqa: BLE001
                    pass
                # 避免逐层循环中显存碎片累计（尤其是并发较高时）
                try:
                    import gc  # noqa: PLC0415

                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass

        summary["results"][str(layer_idx)] = per_layer
        write_json(run_dir / "summary.json", summary)

    write_json(run_dir / "summary.json", summary)
    logger.info("逐层 PEFT（Qwen2.5-VL）完成：%s", run_dir)
