# prepeft-probing

一个面向多模态模型分析与轻量适配实验的公开代码仓库。

本仓库当前公开的核心内容是 `code/` 下的 `prepeft` 框架，重点覆盖：

- Q/K/V 权重统计与可视化
- 分段 / 逐层扰动实验
- 逐层 PEFT（LoRA / VeRA / IA3 / LayerNorm / Partial）
- 训练、评测、结果汇总与导表
- 统一的 `run_dir` 产物协议

## 项目定位

**精简版工程实现**。
它保留了最核心、最可复用的代码与测试，

可以帮助你完成：

- 如何把统计 / 扰动 / 逐层 PEFT / 评测整合到统一框架中
- 如何让实验结果自动落盘、可复查、可重跑
- 如何先用 toy 配置验证链路，再替换成真实模型与数据

## 当前公开内容

核心代码位于：

- `code/src/prepeft/`：主框架源码
- `code/tests/`：单元测试
- `code/src/prepeft/config/`：toy 配置与公开模板配置
- `code/README.md`：更详细的框架使用说明

## 功能概览

`prepeft` 目前提供以下命令入口：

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

## 快速开始

### 1. 安装

```bash
cd "code"
python -m pip install -e ".[dev]"
```

如果你需要真实模型评测/训练依赖，可以按需安装：

```bash
cd "code"
python -m pip install -e ".[bench,internvl2,qwen25vl,hf]"
```

### 2. 运行最小自检

```bash
cd "code"
prepeft smoke
```

这个命令会基于 toy 模型依次跑通：

- `stats.qkv`
- `perturb.run`
- `peft.layerwise`

并把结果写到：

```text
code/runs/YYYYMMDD/HHMMSS/smoke/*
```

### 3. 查看更详细说明

- 框架说明：`code/README.md`
- 公开模板：`code/src/prepeft/config/*.yaml`

## 仓库结构

```text
.
├── LICENSE
├── README.md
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

## 运行产物约定

所有命令默认把结果写入统一的 `run_dir`：

```text
code/runs/YYYYMMDD/HHMMSS/<exp_name>/
```

典型产物包括：

- `config_resolved.yaml`：解析后的最终配置
- `metrics.jsonl`：逐样本或逐步骤记录
- `summary.json`：最终汇总指标
- `artifacts/tables/*`：表格导出
- `artifacts/plots/*`：图形导出
- `logs/run.log`：日志

## 开源范围说明

本公开分支**不包含**以下内容：

- 模型权重文件
- 数据集实体文件
- 实验历史与论文生产过程文件

你需要在自己的环境中：

1. 自行准备模型权重目录
2. 自行准备数据集或本地缓存
3. 用模板配置替换 `/ABS/PATH/TO/...`
4. 在自己的机器上运行完整实验

## 适合谁使用

这个仓库更适合以下用途：

- 研究代码复用
- 实验框架参考
- 扰动 / 逐层 PEFT / QKV 分析的工程实现参考
- 在私有环境中二次配置并复现实验

## License

本项目采用 **MIT License**，详见 [`LICENSE`](./LICENSE)。

## 致谢

本仓库的真实实验全部依赖于外部模型、数据集与开源生态，所以不包含第三方权重与数据。

感谢 HIT-AIOT 的算力支持。
