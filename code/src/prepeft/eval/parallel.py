from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prepeft.utils.io import (
    ensure_artifacts,
    load_yaml_with_inherits,
    write_config_snapshot,
    write_json,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _WorkerSpec:
    bench: str
    repeat: int
    shard_index: int
    num_shards: int
    gpu: int
    run_dir: Path
    total: int | None = None


def _parse_gpus(s: str | None) -> list[int]:
    if not s:
        return list(range(8))
    out: list[int] = []
    for part in str(s).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(list(range(int(a), int(b) + 1)))
        else:
            out.append(int(part))
    # 去重但保持顺序
    seen = set()
    uniq = []
    for x in out:
        if x in seen:
            continue
        seen.add(x)
        uniq.append(x)
    return uniq


def _check_gpu_occupancy(gpu_list: list[int], *, force: bool) -> None:
    """
    共享机器保护：默认不抢占其他用户正在使用的 GPU。
    - 若检测到目标 GPU 上存在“非当前用户”的 compute 进程，则直接报错
    - 传入 force=True 时跳过该检查（不推荐）
    """
    if force:
        return

    try:
        me = (
            subprocess.check_output(["bash", "-lc", "whoami"], text=True, stderr=subprocess.DEVNULL)
            .strip()
            .lower()
        )
    except Exception:  # noqa: BLE001
        me = ""

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        uuid_to_idx: dict[str, int] = {}
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 2:
                continue
            uuid_to_idx[parts[1]] = int(parts[0])
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("无法执行 nvidia-smi 获取 GPU 列表，请确认环境支持 CUDA。") from e

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("无法执行 nvidia-smi 获取 GPU 进程信息。") from e

    conflicts: list[str] = []
    target = set(int(x) for x in gpu_list)
    if out:
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            gpu_uuid = parts[0]
            pid = parts[1]
            idx = uuid_to_idx.get(gpu_uuid)
            if idx is None or idx not in target:
                continue
            # 查询占用者用户名
            try:
                owner = (
                    subprocess.check_output(
                        ["bash", "-lc", f"ps -o user= -p {pid}"],
                        text=True,
                        stderr=subprocess.DEVNULL,
                    )
                    .strip()
                    .lower()
                )
            except Exception:  # noqa: BLE001
                owner = ""
            if me and owner and owner != me:
                proc = parts[2] if len(parts) >= 3 else ""
                mem = parts[3] if len(parts) >= 4 else ""
                conflicts.append(f"GPU{idx} pid={pid} user={owner} mem={mem}MiB proc={proc}")

    if conflicts:
        raise RuntimeError(
            "检测到目标 GPU 被其他用户占用，已停止启动以避免打扰他人。\n"
            + "\n".join(conflicts)
            + "\n如你确认要继续（可能影响他人任务），请在命令中加 --force。"
        )


def _count_ocr_vqa_totals_by_shard(local_dir: str, *, split: str, num_shards: int) -> list[int]:
    """
    统计 OCR-VQA 每个 shard 的 QA 总数（用于 ETA/进度）。
    仅依赖 parquet 的 questions 列，开销可控。
    """
    import glob

    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    data_dir = os.path.join(local_dir, "data")
    files = sorted(glob.glob(os.path.join(data_dir, f"{split}-*.parquet")))
    if not files:
        aliases = {"val": ["validation"], "validation": ["val"]}
        for alt in aliases.get(split, []):
            files = sorted(glob.glob(os.path.join(data_dir, f"{alt}-*.parquet")))
            if files:
                break
    if not files:
        raise FileNotFoundError(f"OCR-VQA 未找到 split={split} 的 parquet：{local_dir}/data")

    totals = [0 for _ in range(num_shards)]
    global_row = 0
    for fp in files:
        pf = pq.ParquetFile(fp)
        for rg in range(pf.num_row_groups):
            table = pf.read_row_group(rg, columns=["questions"])
            arr = table.column(0)
            lens = pc.list_value_length(arr).to_numpy(zero_copy_only=False)
            for j, ln in enumerate(lens.tolist()):
                shard = (global_row + j) % num_shards
                totals[shard] += int(ln or 0)
            global_row += len(lens)
    return totals


def _read_progress(p: Path) -> dict[str, Any] | None:
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _merge_counts(
    dst: dict[str, dict[str, dict[str, int]]], src: dict[str, dict[str, dict[str, int]]]
) -> None:
    for k, buckets in src.items():
        dkb = dst.setdefault(k, {})
        for b, cnt in buckets.items():
            cur = dkb.setdefault(b, {"n": 0, "n_correct": 0})
            cur["n"] += int(cnt.get("n", 0))
            cur["n_correct"] += int(cnt.get("n_correct", 0))


def _merge_worker_summaries(summaries: list[dict[str, Any]], *, bench: str) -> dict[str, Any]:
    n = 0
    n_correct = 0
    merged: dict[str, Any] = {"bench": bench, "n": 0, "n_correct": 0, "acc": 0.0}
    merged_counts: dict[str, dict[str, dict[str, int]]] = {}

    for s in summaries:
        bsum = (s.get("benches") or {}).get(bench)
        if not bsum:
            continue
        n += int(bsum.get("n", 0))
        n_correct += int(bsum.get("n_correct", 0))
        # counts_by_*（若存在就合并）
        for key, val in bsum.items():
            if not str(key).startswith("counts_by_"):
                continue
            _merge_counts(merged_counts.setdefault(str(key), {}), val)

    merged["n"] = n
    merged["n_correct"] = n_correct
    merged["acc"] = float(n_correct / max(n, 1))
    # 还原 acc_by_*（从 counts 计算）
    for key, buckets in merged_counts.items():
        merged[key] = buckets
        acc_key = "acc_by_" + str(key).removeprefix("counts_by_")
        merged[acc_key] = {b: float(v["n_correct"] / max(v["n"], 1)) for b, v in buckets.items()}
    return merged


def run_eval_parallel(
    *,
    config_path: str,
    run_dir: Path,
    gpus: str | None = None,
    ocr_shards: int | None = None,
    gpu_slots: int = 1,
    resume: bool = False,
    force: bool = False,
    worker_cmd: str = "eval.worker",
) -> None:
    """
    8 卡（多进程）数据并行评测：
    - 默认将 OCR-VQA 按“行”切 8 份并行跑（每份单独写 metrics/progress）
    - 其他 6 个 bench 默认串行跑（也可后续再扩展并行策略）
    - 每个 repeat 独立执行（repeat=0/1/2），每个 repeat 下 OCR-VQA 8 shard 并行
    """
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)
    ensure_artifacts(run_dir)

    e = cfg["eval"]
    repeats = int(e.get("repeats", 1))
    base_seed = int(cfg.get("seed", 1234))

    if int(gpu_slots) < 1:
        raise ValueError(f"gpu_slots 必须 >= 1，当前={gpu_slots}")

    gpu_list = _parse_gpus(gpus)
    _check_gpu_occupancy(gpu_list, force=bool(force))
    if len(gpu_list) < 1:
        raise ValueError("未指定可用 GPU")

    # 从配置里拿 benches（必须显式提供 benches）
    benches_cfg = e.get("benches")
    if not benches_cfg:
        raise ValueError("eval.parallel 需要在配置中提供 eval.benches（显式列出 7 个 bench）")

    # 任务队列（同一张卡允许启动多个 worker 进程，以提高并发与利用率）
    ocr_item = None
    other_benches: list[str] = []
    for item in list(benches_cfg):
        b = str(item.get("bench", "")).lower()
        if b == "ocr_vqa":
            ocr_item = item
        else:
            other_benches.append(b)
    if ocr_item is None:
        raise ValueError("eval.parallel 需要包含 bench=ocr_vqa")

    # OCR-VQA shard 数：
    # - 默认：8 卡时取 6，卡少时取卡数（与旧逻辑保持一致）
    # - 允许 ocr_shards > GPU 数；会在调度时将多个 shard 映射到同一张卡的不同 slot 上
    if ocr_shards is None:
        num_shards = min(6, len(gpu_list)) if len(gpu_list) >= 8 else len(gpu_list)
    else:
        num_shards = max(1, int(ocr_shards))
    ocr_split = str(ocr_item.get("split", "test"))
    ocr_local_dir = ocr_item.get("local_dir")
    ocr_limit_examples = ocr_item.get("limit_examples")
    if not ocr_local_dir:
        raise ValueError("eval.parallel 仅支持 OCR-VQA 使用 local_dir（离线跑）")

    logger.info(
        "并行策略：GPU=%s 每卡 slot=%d OCR-VQA 分片=%d 其他 benches=%s",
        gpu_list,
        int(gpu_slots),
        int(num_shards),
        ",".join(other_benches),
    )

    # 预统计每个 shard 的 QA 总数（用于 ETA/进度）
    # 若设置了 limit_examples（按展开后的 QA 数限制），将“全局总上限”按 shard 均分，
    # 保证总量不超过 limit_examples（但不保证严格等价于“全局展开后前 N 条”）。
    if ocr_limit_examples is not None:
        total = int(ocr_limit_examples)
        base = total // int(num_shards)
        rem = total % int(num_shards)
        ocr_totals = [base + (1 if s < rem else 0) for s in range(int(num_shards))]
        logger.info(
            "OCR-VQA 全局限制 %d 条 QA（limit_examples），已按 %d shard 分配：%s",
            total,
            int(num_shards),
            ocr_totals,
        )
    else:
        ocr_totals = _count_ocr_vqa_totals_by_shard(
            str(ocr_local_dir), split=ocr_split, num_shards=num_shards
        )
        logger.info("OCR-VQA 每 shard QA 总数：%s（总计=%d）", ocr_totals, sum(ocr_totals))

    all_runs: list[dict[str, Any]] = []
    for r in range(repeats):
        seed_r = base_seed + 1000 * r
        logger.info("开始 repeat=%d/%d seed=%d", r, repeats, seed_r)

        # 1) 构建任务队列：先放 OCR shard，再放其他 bench（调度器会根据空闲 slot 动态分配）
        jobs: list[_WorkerSpec] = []
        ocr_workers: list[_WorkerSpec] = []
        for shard in range(int(num_shards)):
            wdir = run_dir / "workers" / f"repeat{r}" / f"ocr_vqa_shard{shard}of{num_shards}"
            wdir.mkdir(parents=True, exist_ok=True)
            w = _WorkerSpec(
                bench="ocr_vqa",
                repeat=r,
                shard_index=shard,
                num_shards=int(num_shards),
                gpu=int(gpu_list[shard % len(gpu_list)]),
                run_dir=wdir,
                total=int(ocr_totals[shard]) if shard < len(ocr_totals) else None,
            )
            ocr_workers.append(w)
            jobs.append(w)

        for bench in other_benches:
            wdir = run_dir / "workers" / f"repeat{r}" / f"{bench}"
            wdir.mkdir(parents=True, exist_ok=True)
            jobs.append(
                _WorkerSpec(
                    bench=str(bench),
                    repeat=r,
                    shard_index=0,
                    num_shards=1,
                    gpu=int(gpu_list[0]),
                    run_dir=wdir,
                    total=None,
                )
            )

        def _spawn(
            w: _WorkerSpec,
            *,
            _seed_r: int = seed_r,
            _resume: bool = resume,
            _config_path: str = str(config_path),
            _worker_cmd: str = str(worker_cmd),
        ) -> tuple[subprocess.Popen, Any]:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(w.gpu)
            cmd = [
                sys.executable,
                "-m",
                "prepeft.cli",
                _worker_cmd,
                "--config",
                _config_path,
                "--run_dir",
                str(w.run_dir),
                "--bench",
                str(w.bench),
                "--repeat",
                str(w.repeat),
                "--seed",
                str(_seed_r),
                "--num_shards",
                str(w.num_shards),
                "--shard_index",
                str(w.shard_index),
            ]
            if w.total is not None:
                cmd += ["--total", str(int(w.total))]
            if _resume:
                cmd.append("--resume")
            out_f = w.run_dir / "logs" / "worker.out"
            out_f.parent.mkdir(parents=True, exist_ok=True)
            f = out_f.open("w", encoding="utf-8")
            logger.info("启动 worker：gpu=%d bench=%s cmd=%s", w.gpu, w.bench, " ".join(cmd))
            return subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT), f

        # 2) 调度器：每张 GPU 允许同时跑 gpu_slots 个 worker 进程
        procs: dict[Path, subprocess.Popen] = {}
        files: list[Any] = []
        running: dict[int, list[tuple[_WorkerSpec, subprocess.Popen, Any]]] = {
            int(g): [] for g in gpu_list
        }
        finished_summaries: list[dict[str, Any]] = []

        def _try_spawn_one() -> bool:
            if not jobs:
                return False
            # 找一个有空闲 slot 的 GPU
            for g in gpu_list:
                g = int(g)
                if len(running[g]) >= int(gpu_slots):
                    continue
                w = jobs.pop(0)
                w = _WorkerSpec(
                    bench=w.bench,
                    repeat=w.repeat,
                    shard_index=w.shard_index,
                    num_shards=w.num_shards,
                    gpu=g,
                    run_dir=w.run_dir,
                    total=w.total,
                )
                p, f = _spawn(w)
                procs[w.run_dir] = p
                files.append(f)
                running[g].append((w, p, f))
                return True
            return False

        # 初始填满
        while _try_spawn_one():
            pass

        # 3) 进度汇总显示（前台运行时可直接看到）
        start_t = time.time()
        last_print = 0.0
        while True:
            # 回收已完成的 worker
            for g in list(running.keys()):
                new_list: list[tuple[_WorkerSpec, subprocess.Popen, Any]] = []
                for w, p, f in running[int(g)]:
                    rc = p.poll()
                    if rc is None:
                        new_list.append((w, p, f))
                        continue
                    if rc != 0:
                        raise RuntimeError(
                            f"worker 失败：bench={w.bench} run_dir={w.run_dir} rc={rc}"
                        )
                    try:
                        f.close()
                    except Exception:  # noqa: BLE001
                        pass
                    s_path = w.run_dir / "summary.json"
                    if not s_path.exists():
                        raise FileNotFoundError(f"缺少 worker summary：{s_path}")
                    finished_summaries.append(json.loads(s_path.read_text(encoding="utf-8")))
                running[int(g)] = new_list

            # 尝试补充新任务
            while _try_spawn_one():
                pass

            alive = [p for p in procs.values() if p.poll() is None]
            now = time.time()
            if now - last_print >= 30 or not alive:
                last_print = now
                done = 0
                total = sum(ocr_totals)
                for w in ocr_workers:
                    pr = _read_progress(w.run_dir / "progress.json") or {}
                    done += int(pr.get("n_done", 0))
                rate = done / max(now - start_t, 1.0)
                eta = (total - done) / max(rate, 1e-6)
                logger.info(
                    "repeat=%d OCR-VQA 总进度：%d/%d (%.2f%%) 速度=%.2f/s ETA≈%.1fh",
                    r,
                    done,
                    total,
                    100.0 * done / max(total, 1),
                    rate,
                    eta / 3600.0,
                )
            if not alive:
                break
            time.sleep(2)

        # 4) 检查 worker 返回码
        for wdir, p in procs.items():
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"worker 失败：run_dir={wdir} rc={rc}")
        for f in files:
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass

        # 5) 汇总 repeat=r 的 OCR-VQA
        ocr_summaries = []
        for w in ocr_workers:
            s_path = w.run_dir / "summary.json"
            if not s_path.exists():
                raise FileNotFoundError(f"缺少 worker summary：{s_path}")
            ocr_summaries.append(json.loads(s_path.read_text(encoding="utf-8")))
        ocr_merged = _merge_worker_summaries(ocr_summaries, bench="ocr_vqa")

        # 6) 其他 bench：从 finished_summaries 里汇总（每个 summary 只包含一个 bench）
        other_run_summaries: list[dict[str, Any]] = []
        for s in finished_summaries:
            benches_map = s.get("benches") or {}
            if "ocr_vqa" in benches_map:
                continue
            other_run_summaries.append(s)

        # 7) repeat=r 的总汇总（按样本总体，不做 bench 加权）
        benches_merged: dict[str, Any] = {}
        benches_merged["ocr_vqa"] = ocr_merged
        for s in other_run_summaries:
            # 每个 s 只包含一个 bench
            for b, v in (s.get("benches") or {}).items():
                benches_merged[str(b)] = v

        overall_n = sum(int(v.get("n", 0)) for v in benches_merged.values())
        overall_correct = sum(int(v.get("n_correct", 0)) for v in benches_merged.values())
        run_summary = {
            "overall": {
                "n": overall_n,
                "n_correct": overall_correct,
                "acc": float(overall_correct / max(overall_n, 1)),
            },
            "benches": benches_merged,
        }
        all_runs.append(run_summary)

        write_json(run_dir / f"summary_repeat{r}.json", run_summary)
        logger.info("repeat=%d 完成：overall_acc=%.4f", r, float(run_summary["overall"]["acc"]))

    # repeats 聚合：输出与 eval.run 对齐的结构
    if repeats == 1:
        write_json(run_dir / "summary.json", all_runs[0])
        return

    from prepeft.utils.stats import iqr, median  # noqa: PLC0415

    benches_all = set()
    for rsum in all_runs:
        benches_all.update((rsum.get("benches") or {}).keys())

    overall_accs = [float(rsum["overall"]["acc"]) for rsum in all_runs]
    agg = {"overall": {}, "benches": {}, "repeats": repeats, "runs": all_runs}
    agg["overall"] = {
        "acc_median": median(overall_accs),
        "acc_iqr": iqr(overall_accs),
        "acc_runs": overall_accs,
        "n_runs": [int(rsum["overall"]["n"]) for rsum in all_runs],
    }
    for b in sorted(benches_all):
        accs = [
            float(rsum["benches"][b]["acc"]) for rsum in all_runs if b in rsum.get("benches", {})
        ]
        agg["benches"][b] = {"acc_median": median(accs), "acc_iqr": iqr(accs), "acc_runs": accs}

    write_json(run_dir / "summary.json", agg)
    logger.info(
        "全部 repeats 完成：overall_acc_median=%.4f run_dir=%s",
        float(agg["overall"]["acc_median"]),
        run_dir,
    )


def collect_eval_parallel(*, run_dir: Path) -> None:
    """
    仅基于已有 worker 产物做汇总（纯 CPU，不启动任何 GPU worker）。

    适用场景：
    - eval.parallel 因某个 worker 失败而退出，但其他 worker 已产生了 summary.json
    - 你不希望为了“补写顶层 summary.json”而重新拉起 OCR-VQA 等大集 worker（会占用多张 GPU）
    """
    workers_root = run_dir / "workers"
    if not workers_root.exists():
        raise FileNotFoundError(f"缺少 workers 目录：{workers_root}")

    repeat_dirs: list[tuple[int, Path]] = []
    for p in workers_root.iterdir():
        if not p.is_dir():
            continue
        if not p.name.startswith("repeat"):
            continue
        suffix = p.name.removeprefix("repeat")
        if not suffix.isdigit():
            continue
        repeat_dirs.append((int(suffix), p))
    repeat_dirs.sort(key=lambda x: x[0])
    if not repeat_dirs:
        raise FileNotFoundError(f"未找到 repeat 目录：{workers_root}/repeat*")

    all_runs: list[dict[str, Any]] = []
    for r, rdir in repeat_dirs:
        # 1) OCR-VQA：读取所有 shard 的 summary.json 并合并
        shard_dirs: list[tuple[int, Path]] = []
        for p in rdir.iterdir():
            if not p.is_dir():
                continue
            name = p.name
            if not name.startswith("ocr_vqa_shard"):
                continue
            # 形如 ocr_vqa_shard3of6
            rest = name.removeprefix("ocr_vqa_shard")
            if "of" not in rest:
                continue
            shard_s = rest.split("of", 1)[0]
            if not shard_s.isdigit():
                continue
            shard_dirs.append((int(shard_s), p))
        shard_dirs.sort(key=lambda x: x[0])
        if not shard_dirs:
            raise FileNotFoundError(f"缺少 OCR-VQA shard 目录：{rdir}/ocr_vqa_shard*")

        ocr_summaries: list[dict[str, Any]] = []
        for _, sdir in shard_dirs:
            s_path = sdir / "summary.json"
            if not s_path.exists():
                raise FileNotFoundError(f"缺少 worker summary：{s_path}")
            ocr_summaries.append(json.loads(s_path.read_text(encoding="utf-8")))
        ocr_merged = _merge_worker_summaries(ocr_summaries, bench="ocr_vqa")

        # 2) 其他 bench：逐目录读 summary.json（每个 summary 只包含一个 bench）
        benches_merged: dict[str, Any] = {"ocr_vqa": ocr_merged}
        for p in sorted(rdir.iterdir(), key=lambda x: x.name):
            if not p.is_dir():
                continue
            if p.name.startswith("ocr_vqa_shard"):
                continue
            s_path = p / "summary.json"
            if not s_path.exists():
                continue
            s = json.loads(s_path.read_text(encoding="utf-8"))
            for b, v in (s.get("benches") or {}).items():
                benches_merged[str(b)] = v

        overall_n = sum(int(v.get("n", 0)) for v in benches_merged.values())
        overall_correct = sum(int(v.get("n_correct", 0)) for v in benches_merged.values())
        run_summary = {
            "overall": {
                "n": overall_n,
                "n_correct": overall_correct,
                "acc": float(overall_correct / max(overall_n, 1)),
            },
            "benches": benches_merged,
        }
        all_runs.append(run_summary)
        write_json(run_dir / f"summary_repeat{r}.json", run_summary)
        logger.info(
            "collect: repeat=%d 完成：overall_acc=%.4f", r, float(run_summary["overall"]["acc"])
        )

    repeats = len(all_runs)
    if repeats == 1:
        write_json(run_dir / "summary.json", all_runs[0])
        logger.info("collect: 完成（repeats=1）run_dir=%s", run_dir)
        return

    from prepeft.utils.stats import iqr, median  # noqa: PLC0415

    benches_all = set()
    for rsum in all_runs:
        benches_all.update((rsum.get("benches") or {}).keys())

    overall_accs = [float(rsum["overall"]["acc"]) for rsum in all_runs]
    agg = {"overall": {}, "benches": {}, "repeats": repeats, "runs": all_runs}
    agg["overall"] = {
        "acc_median": median(overall_accs),
        "acc_iqr": iqr(overall_accs),
        "acc_runs": overall_accs,
        "n_runs": [int(rsum["overall"]["n"]) for rsum in all_runs],
    }
    for b in sorted(benches_all):
        accs = [
            float(rsum["benches"][b]["acc"]) for rsum in all_runs if b in rsum.get("benches", {})
        ]
        agg["benches"][b] = {"acc_median": median(accs), "acc_iqr": iqr(accs), "acc_runs": accs}

    write_json(run_dir / "summary.json", agg)
    logger.info(
        "collect: 全部 repeats 完成：overall_acc_median=%.4f run_dir=%s",
        float(agg["overall"]["acc_median"]),
        run_dir,
    )
