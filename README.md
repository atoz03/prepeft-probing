# prepeft-probing

[中文](./README.zh-CN.md)

An open-source codebase for multimodal model analysis and lightweight
adaptation experiments.

The public content of this repository is centered on the `prepeft`
framework under `code/`, with support for:

- Q/K/V weight statistics and visualization
- segmented and layer-wise perturbation experiments
- layer-wise PEFT methods such as LoRA, VeRA, IA3, LayerNorm, and Partial
- training, evaluation, result aggregation, and table export
- a unified `run_dir` artifact protocol

## What this repository is

This repository is a **publicly cleaned engineering release** rather than
a full private research archive.

It keeps the most reusable code and tests while removing private
coordination files, historical experiment artifacts, and environment-bound
materials.

It is especially useful if you want to understand or reuse:

- how to organize statistics, perturbation, layer-wise PEFT, and evaluation
  in one framework
- how to make experiments reproducible through structured run artifacts
- how to validate the whole pipeline with toy configs before switching to
  real models and datasets

## Public contents

The main public components are:

- `code/src/prepeft/`: core framework source code
- `code/tests/`: unit tests
- `code/src/prepeft/config/`: toy configs and public template configs
- `code/README.md`: more detailed framework-level documentation

## Main CLI commands

`prepeft` currently exposes the following command groups:

- `prepeft smoke`
- `prepeft data.build_mixture`
- `prepeft stats.qkv`
- `prepeft stats.corr`
- `prepeft stats.leak`
- `prepeft stats.significance`
- `prepeft perturb.run`
- `prepeft peft.layerwise`
- `prepeft train.sft`
- `prepeft eval.run`
- `prepeft eval.run2`
- `prepeft eval.parallel`
- `prepeft eval.parallel2`
- `prepeft eval.from_trainable_state`
- `prepeft plot.radar`
- `prepeft plot.tables`
- `prepeft hf.download`

## Quick start

### 1. Install

```bash
cd "code"
python -m pip install -e ".[dev]"
```

If you need dependencies for real-model evaluation or training:

```bash
cd "code"
python -m pip install -e ".[bench,internvl2,qwen25vl,hf]"
```

### 2. Run the minimal smoke test

```bash
cd "code"
prepeft smoke
```

This runs a minimal toy pipeline covering:

- `stats.qkv`
- `perturb.run`
- `peft.layerwise`

and writes outputs to:

```text
code/runs/YYYYMMDD/HHMMSS/smoke/*
```

### 3. Read more

- framework documentation: `code/README.md`
- public templates: `code/src/prepeft/config/*.yaml`
- Chinese version: [`README.zh-CN.md`](./README.zh-CN.md)

## Repository structure

```text
.
├── LICENSE
├── README.md
├── README.zh-CN.md
└── code/
    ├── README.md
    ├── pyproject.toml
    ├── src/prepeft/
    │   ├── cli.py
    │   ├── config/
    │   ├── data/
    │   ├── eval/
    │   ├── hf/
    │   ├── metrics/
    │   ├── model/
    │   ├── peft/
    │   ├── perturb/
    │   ├── plot/
    │   ├── stats/
    │   ├── train/
    │   └── utils/
    └── tests/
```

## Run artifact convention

All commands write outputs into a unified `run_dir` layout:

```text
code/runs/YYYYMMDD/HHMMSS/<exp_name>/
```

Typical artifacts include:

- `config_resolved.yaml`
- `metrics.jsonl`
- `summary.json`
- `artifacts/tables/*`
- `artifacts/plots/*`
- `logs/run.log`

## What is not included

This public branch does **not** include:

- model weight files
- dataset payloads
- historical experiment archives
- paper production materials

To run full experiments in your own environment, you need to:

1. prepare local model checkpoints
2. prepare datasets or local caches
3. replace `/ABS/PATH/TO/...` in template configs
4. execute the experiments on your own machine

## Intended use

This repository is best suited for:

- research code reuse
- experimentation framework reference
- implementation reference for perturbation, layer-wise PEFT, and QKV analysis
- adapting the framework to your own private environment

## License

This project is released under the **MIT License**.
See [`LICENSE`](./LICENSE) for details.

## Acknowledgement

The full research workflow behind this project depends on external models,
datasets, and the open-source ecosystem. Therefore, this public release
only includes the core engineering implementation.

Thanks to HIT-AIOT for compute support.
