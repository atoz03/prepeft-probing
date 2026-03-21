from __future__ import annotations

import argparse
from pathlib import Path

from prepeft.data.build_mixture import run_build_mixture
from prepeft.eval.from_trainable_state import run_eval_from_trainable_state
from prepeft.eval.parallel import collect_eval_parallel, run_eval_parallel
from prepeft.eval.parallel2 import run_eval_parallel2
from prepeft.eval.run import run_eval
from prepeft.eval.run2 import run_eval2
from prepeft.eval.worker import run_eval_worker
from prepeft.eval.worker2 import run_eval_worker2
from prepeft.hf.download import run_hf_download
from prepeft.peft.layerwise_runner import run_layerwise_peft
from prepeft.perturb.run import run_perturb_experiment
from prepeft.plot.radar import run_plot_radar
from prepeft.plot.tables import run_export_tables
from prepeft.stats.corr import run_stats_corr
from prepeft.stats.leak import run_stats_leak
from prepeft.stats.qkv import run_qkv_stats
from prepeft.stats.significance import run_stats_significance
from prepeft.train.sft import run_sft_train
from prepeft.utils.io import ensure_run_dir
from prepeft.utils.logging import setup_logging


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prepeft", description="pre-PEFT 实验框架（toy 可跑通）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_data = sub.add_parser("data.build_mixture", help="构建训练混合数据（mixture.jsonl）")
    p_data.add_argument("--config", required=True, type=str, help="YAML 配置路径")

    p_stats = sub.add_parser("stats.qkv", help="统计 Q/K/V 权重分布并出图")
    p_stats.add_argument("--config", required=True, type=str, help="YAML 配置路径")

    p_corr = sub.add_parser(
        "stats.corr",
        help="统计逐层 Δ 与鲁棒性 R 的相关性（bootstrap CI/置换检验/控制共线）",
    )
    p_corr.add_argument("--config", required=True, type=str, help="YAML 配置路径")
    p_corr.add_argument(
        "--run_dir",
        default=None,
        type=str,
        help="复用/指定 run_dir（默认自动新建；用于固定产物目录）",
    )

    p_leak = sub.add_parser("stats.leak", help="训练混合 vs 评测集 去重/泄漏统计（CPU）")
    p_leak.add_argument("--config", required=True, type=str, help="YAML 配置路径")
    p_leak.add_argument(
        "--run_dir",
        default=None,
        type=str,
        help="复用/指定 run_dir（默认自动新建；用于固定 E6 产物目录）",
    )

    p_sig = sub.add_parser(
        "stats.significance",
        help="显著性统计：paired bootstrap CI + McNemar p-value（同一数据集两次评测对比）",
    )
    p_sig.add_argument("--config", required=True, type=str, help="YAML 配置路径")
    p_sig.add_argument(
        "--run_dir",
        default=None,
        type=str,
        help="复用/指定 run_dir（默认自动新建；用于固定产物目录）",
    )

    p_perturb = sub.add_parser("perturb.run", help="扰动实验（分段/逐层）")
    p_perturb.add_argument("--config", required=True, type=str, help="YAML 配置路径")
    p_perturb.add_argument(
        "--run_dir",
        default=None,
        type=str,
        help="复用/指定 run_dir（默认自动新建；用于长跑续跑与固定产物目录）",
    )
    p_perturb.add_argument(
        "--resume",
        action="store_true",
        help="从 run_dir/metrics.jsonl 断点续跑（跳过已完成的 type/target/repeat 组合）",
    )

    p_peft = sub.add_parser("peft.layerwise", help="逐层 PEFT 实验（toy 支持）")
    p_peft.add_argument("--config", required=True, type=str, help="YAML 配置路径")
    p_peft.add_argument(
        "--run_dir",
        default=None,
        type=str,
        help="复用/指定 run_dir（用于并行调度与产物聚合；默认自动新建）",
    )

    p_hf = sub.add_parser("hf.download", help="从 Hugging Face 下载模型权重（仅下载/记录）")
    p_hf.add_argument("--config", required=True, type=str, help="YAML 配置路径")

    p_train = sub.add_parser("train.sft", help="SFT 训练（支持 InternVL2 逐层/全量）")
    p_train.add_argument("--config", required=True, type=str, help="YAML 配置路径")
    p_train.add_argument(
        "--run_dir",
        default=None,
        type=str,
        help="复用/指定训练 run_dir（默认自动新建；用于对齐多 seed 实验与断点续跑）",
    )

    p_radar = sub.add_parser("plot.radar", help="生成雷达图（从已有 run_dir 的 summary.json）")
    p_radar.add_argument("--config", required=True, type=str, help="YAML 配置路径")

    p_tables = sub.add_parser(
        "plot.tables", help="导出表格（CSV/LaTeX，基于已有 run_dir 的 summary.json）"
    )
    p_tables.add_argument("--config", required=True, type=str, help="YAML 配置路径")
    p_tables.add_argument(
        "--run_dir",
        default=None,
        type=str,
        help="复用/指定输出 run_dir（默认自动新建；用于把导表产物放进同一个 run_base）",
    )

    p_eval = sub.add_parser("eval.run", help="运行 benchmark 评测（Hugging Face datasets）")
    p_eval.add_argument("--config", required=True, type=str, help="YAML 配置路径")
    p_eval.add_argument(
        "--run_dir",
        default=None,
        type=str,
        help="复用已有 run_dir（用于断点续跑/重算；默认自动新建）",
    )
    p_eval.add_argument("--resume", action="store_true", help="从已有 metrics.jsonl 断点续跑")

    p_eval2 = sub.add_parser("eval.run2", help="运行 benchmark 评测（支持 InternVL2/Qwen2.5-VL）")
    p_eval2.add_argument("--config", required=True, type=str, help="YAML 配置路径")
    p_eval2.add_argument(
        "--run_dir",
        default=None,
        type=str,
        help="复用已有 run_dir（用于断点续跑/重算；默认自动新建）",
    )
    p_eval2.add_argument("--resume", action="store_true", help="从已有 metrics.jsonl 断点续跑")

    p_eval_from_ts = sub.add_parser(
        "eval.from_trainable_state",
        help="从 trainable_state.pt 直接评测（用于换评测口径不重训；支持 InternVL2/Qwen2.5-VL）",
    )
    p_eval_from_ts.add_argument("--config", required=True, type=str, help="YAML 配置路径")
    p_eval_from_ts.add_argument(
        "--run_dir",
        default=None,
        type=str,
        help="复用已有 run_dir（用于断点续跑/重算；默认自动新建）",
    )
    p_eval_from_ts.add_argument(
        "--resume", action="store_true", help="从已有 metrics.jsonl 断点续跑"
    )

    p_eval_worker = sub.add_parser("eval.worker", help="评测 worker（用于多卡数据并行）")
    p_eval_worker.add_argument("--config", required=True, type=str, help="YAML 配置路径")
    p_eval_worker.add_argument(
        "--run_dir", required=True, type=str, help="worker 的 run_dir（必须显式指定）"
    )
    p_eval_worker.add_argument(
        "--bench", required=True, type=str, help="单个 bench 名称（如 ocr_vqa）"
    )
    p_eval_worker.add_argument("--repeat", required=True, type=int, help="repeat 索引（0/1/2）")
    p_eval_worker.add_argument(
        "--seed", required=True, type=int, help="该 repeat 的记录 seed（仅用于落盘）"
    )
    p_eval_worker.add_argument("--num_shards", default=1, type=int, help="分片总数（按行分片）")
    p_eval_worker.add_argument("--shard_index", default=0, type=int, help="当前 worker 的分片编号")
    p_eval_worker.add_argument(
        "--total", default=None, type=int, help="用于进度显示的总样本数（可选）"
    )
    p_eval_worker.add_argument(
        "--resume", action="store_true", help="从已有 metrics.jsonl 断点续跑"
    )

    p_eval_worker2 = sub.add_parser("eval.worker2", help="评测 worker（支持 InternVL2/Qwen2.5-VL）")
    p_eval_worker2.add_argument("--config", required=True, type=str, help="YAML 配置路径")
    p_eval_worker2.add_argument(
        "--run_dir", required=True, type=str, help="worker 的 run_dir（必须显式指定）"
    )
    p_eval_worker2.add_argument(
        "--bench", required=True, type=str, help="单个 bench 名称（如 ocr_vqa）"
    )
    p_eval_worker2.add_argument("--repeat", required=True, type=int, help="repeat 索引（0/1/2）")
    p_eval_worker2.add_argument(
        "--seed", required=True, type=int, help="该 repeat 的记录 seed（仅用于落盘）"
    )
    p_eval_worker2.add_argument("--num_shards", default=1, type=int, help="分片总数（按行分片）")
    p_eval_worker2.add_argument("--shard_index", default=0, type=int, help="当前 worker 的分片编号")
    p_eval_worker2.add_argument(
        "--total", default=None, type=int, help="用于进度显示的总样本数（可选）"
    )
    p_eval_worker2.add_argument(
        "--resume", action="store_true", help="从已有 metrics.jsonl 断点续跑"
    )

    p_eval_parallel = sub.add_parser("eval.parallel", help="多卡并行评测（默认 OCR-VQA 8 卡分片）")
    p_eval_parallel.add_argument("--config", required=True, type=str, help="YAML 配置路径")
    p_eval_parallel.add_argument(
        "--run_dir",
        default=None,
        type=str,
        help="复用/指定并行评测的父 run_dir（默认自动新建）",
    )
    p_eval_parallel.add_argument(
        "--gpus",
        default=None,
        type=str,
        help='GPU 列表，如 "0,1,2,3,4,5,6,7" 或 "0-7"（默认 0-7）',
    )
    p_eval_parallel.add_argument(
        "--ocr_shards",
        default=None,
        type=int,
        help="OCR-VQA 分片数（默认：8 卡时取 6，留卡给其他 bench 并行）",
    )
    p_eval_parallel.add_argument(
        "--gpu_slots",
        default=1,
        type=int,
        help="每张 GPU 允许同时跑的 worker 进程数（默认 1；提高可增加并发但可能 OOM）",
    )
    p_eval_parallel.add_argument("--resume", action="store_true", help="对每个 worker 启用断点续跑")
    p_eval_parallel.add_argument(
        "--force",
        action="store_true",
        help="强制占用指定 GPU（检测到其他进程占用时仍继续；不推荐在共享机器上使用）",
    )

    p_eval_parallel2 = sub.add_parser(
        "eval.parallel2", help="多卡并行评测（支持 InternVL2/Qwen2.5-VL；默认 OCR-VQA 分片）"
    )
    p_eval_parallel2.add_argument("--config", required=True, type=str, help="YAML 配置路径")
    p_eval_parallel2.add_argument(
        "--run_dir",
        default=None,
        type=str,
        help="复用/指定并行评测的父 run_dir（默认自动新建）",
    )
    p_eval_parallel2.add_argument(
        "--gpus",
        default=None,
        type=str,
        help='GPU 列表，如 "0,1,2,3,4,5,6,7" 或 "0-7"（默认 0-7）',
    )
    p_eval_parallel2.add_argument(
        "--ocr_shards",
        default=None,
        type=int,
        help="OCR-VQA 分片数（默认：8 卡时取 6，留卡给其他 bench 并行）",
    )
    p_eval_parallel2.add_argument(
        "--gpu_slots",
        default=1,
        type=int,
        help="每张 GPU 允许同时跑的 worker 进程数（默认 1；提高可增加并发但可能 OOM）",
    )
    p_eval_parallel2.add_argument(
        "--resume", action="store_true", help="对每个 worker 启用断点续跑"
    )
    p_eval_parallel2.add_argument(
        "--force",
        action="store_true",
        help="强制占用指定 GPU（检测到其他进程占用时仍继续；不推荐在共享机器上使用）",
    )

    p_eval_collect = sub.add_parser(
        "eval.collect", help="从已有并行评测产物生成顶层 summary（不启动 worker）"
    )
    p_eval_collect.add_argument(
        "--run_dir", required=True, type=str, help="已有并行评测的父 run_dir（必须显式指定）"
    )

    sub.add_parser("smoke", help="60 秒内跑通 stats/perturb/peft 的最小链路")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "smoke":
        # smoke：默认用内置 toy 配置跑一遍
        base = Path(__file__).resolve().parent / "config"
        for cfg in [
            base / "stats_qkv_toy.yaml",
            base / "perturb_toy_smoke.yaml",
            base / "peft_layerwise_toy_smoke.yaml",
        ]:
            run_dir = ensure_run_dir(exp_name=f"smoke/{cfg.stem}")
            setup_logging(run_dir)
            if "stats_qkv" in cfg.stem:
                run_qkv_stats(str(cfg), run_dir=run_dir)
            elif "perturb" in cfg.stem:
                run_perturb_experiment(str(cfg), run_dir=run_dir)
            else:
                run_layerwise_peft(str(cfg), run_dir=run_dir)
        return

    # 非 smoke：每条命令各自建 run_dir，保证产物隔离
    # 评测相关命令允许显式指定 run_dir（用于断点续跑/并行汇总）
    if args.cmd in {
        "perturb.run",
        "eval.run",
        "eval.worker",
        "eval.parallel",
        "eval.collect",
        "eval.run2",
        "eval.from_trainable_state",
        "eval.worker2",
        "eval.parallel2",
        "train.sft",
        "peft.layerwise",
        "stats.corr",
        "stats.leak",
        "stats.significance",
        "plot.tables",
    } and getattr(args, "run_dir", None):
        run_dir = Path(str(args.run_dir)).expanduser().resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = ensure_run_dir(exp_name=args.cmd)
    setup_logging(run_dir)

    if args.cmd == "data.build_mixture":
        run_build_mixture(args.config, run_dir=run_dir)
    elif args.cmd == "stats.qkv":
        run_qkv_stats(args.config, run_dir=run_dir)
    elif args.cmd == "stats.corr":
        run_stats_corr(args.config, run_dir=run_dir)
    elif args.cmd == "stats.leak":
        run_stats_leak(args.config, run_dir=run_dir)
    elif args.cmd == "stats.significance":
        run_stats_significance(args.config, run_dir=run_dir)
    elif args.cmd == "perturb.run":
        run_perturb_experiment(
            args.config, run_dir=run_dir, resume=bool(getattr(args, "resume", False))
        )
    elif args.cmd == "peft.layerwise":
        run_layerwise_peft(args.config, run_dir=run_dir)
    elif args.cmd == "hf.download":
        run_hf_download(args.config, run_dir=run_dir)
    elif args.cmd == "train.sft":
        run_sft_train(args.config, run_dir=run_dir)
    elif args.cmd == "plot.radar":
        run_plot_radar(args.config, run_dir=run_dir)
    elif args.cmd == "plot.tables":
        run_export_tables(args.config, run_dir=run_dir)
    elif args.cmd == "eval.run":
        run_eval(args.config, run_dir=run_dir, resume=bool(getattr(args, "resume", False)))
    elif args.cmd == "eval.run2":
        run_eval2(args.config, run_dir=run_dir, resume=bool(getattr(args, "resume", False)))
    elif args.cmd == "eval.from_trainable_state":
        run_eval_from_trainable_state(
            args.config, run_dir=run_dir, resume=bool(getattr(args, "resume", False))
        )
    elif args.cmd == "eval.worker":
        run_eval_worker(
            config_path=args.config,
            run_dir=run_dir,
            bench=str(args.bench),
            repeat=int(args.repeat),
            seed=int(args.seed),
            num_shards=int(args.num_shards),
            shard_index=int(args.shard_index),
            total=int(args.total) if args.total is not None else None,
            resume=bool(getattr(args, "resume", False)),
        )
    elif args.cmd == "eval.worker2":
        run_eval_worker2(
            config_path=args.config,
            run_dir=run_dir,
            bench=str(args.bench),
            repeat=int(args.repeat),
            seed=int(args.seed),
            num_shards=int(args.num_shards),
            shard_index=int(args.shard_index),
            total=int(args.total) if args.total is not None else None,
            resume=bool(getattr(args, "resume", False)),
        )
    elif args.cmd == "eval.parallel":
        run_eval_parallel(
            config_path=args.config,
            run_dir=run_dir,
            gpus=str(args.gpus) if args.gpus is not None else None,
            ocr_shards=int(args.ocr_shards) if args.ocr_shards is not None else None,
            gpu_slots=int(getattr(args, "gpu_slots", 1)),
            resume=bool(getattr(args, "resume", False)),
            force=bool(getattr(args, "force", False)),
        )
    elif args.cmd == "eval.parallel2":
        run_eval_parallel2(
            config_path=args.config,
            run_dir=run_dir,
            gpus=str(args.gpus) if args.gpus is not None else None,
            ocr_shards=int(args.ocr_shards) if args.ocr_shards is not None else None,
            gpu_slots=int(getattr(args, "gpu_slots", 1)),
            resume=bool(getattr(args, "resume", False)),
            force=bool(getattr(args, "force", False)),
        )
    elif args.cmd == "eval.collect":
        collect_eval_parallel(run_dir=run_dir)
    else:
        raise SystemExit(f"未知命令：{args.cmd}")


if __name__ == "__main__":
    main()
