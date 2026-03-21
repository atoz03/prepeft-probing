# prepeft

`prepeft` 是一个面向多模态模型实验的可复现框架，目标是把：

- 数据构建
- 权重统计
- 扰动实验
- 逐层 PEFT
- 训练与评测
- 图表与表格导出

统一到一套稳定、可追踪、可落盘的工程协议中。

## 设计目标

这个框架主要解决三个问题：

1. **实验入口统一**：所有能力都从 `prepeft` CLI 进入
2. **产物协议统一**：结果统一落到 `code/runs/...`
3. **可先 toy、后真实模型**：先用轻量 toy 跑通链路，再替换真实模型与数据

## 主要模块

- `src/prepeft/cli.py`：CLI 入口与命令分发
- `src/prepeft/config/`：公开配置模板
- `src/prepeft/data/`：训练混合数据构建与数据源工具
- `src/prepeft/eval/`：评测、并行调度、断点续跑、评测汇总
- `src/prepeft/peft/`：逐层 PEFT 与多种方法实现
- `src/prepeft/perturb/`：扰动注入与执行框架
- `src/prepeft/stats/`：QKV 统计、相关性、泄漏、显著性分析
- `src/prepeft/plot/`：雷达图与表格导出
- `src/prepeft/train/`：SFT 训练入口
- `src/prepeft/utils/`：run_dir、日志、种子、JSONL、trainable state 等通用能力
- `tests/`：单元测试

## 安装

### 最小开发环境

```bash
cd "code"
python -m pip install -e ".[dev]"
```

### 扩展依赖

```bash
cd "code"
python -m pip install -e ".[bench,internvl2,qwen25vl,hf]"
```

说明：

- `dev`：开发与测试依赖
- `bench`：数据集评测依赖
- `internvl2`：InternVL2 相关依赖
- `qwen25vl`：Qwen2.5-VL 相关依赖
- `hf`：Hugging Face 下载相关依赖

## 快速开始

### 1. smoke test

```bash
cd "code"
prepeft smoke
```

`smoke` 会自动执行：

- `stats.qkv --config src/prepeft/config/stats_qkv_toy.yaml`
- `perturb.run --config src/prepeft/config/perturb_toy_smoke.yaml`
- `peft.layerwise --config src/prepeft/config/peft_layerwise_toy_smoke.yaml`

适合用于验证：

- 安装是否正常
- run_dir 结构是否正常
- 图表/表格导出是否正常

### 2. toy 示例命令

#### QKV 统计

```bash
cd "code"
prepeft stats.qkv --config "src/prepeft/config/stats_qkv_toy.yaml"
```

#### 扰动实验

```bash
cd "code"
prepeft perturb.run --config "src/prepeft/config/perturb_toy.yaml"
```

#### 逐层 PEFT

```bash
cd "code"
prepeft peft.layerwise --config "src/prepeft/config/peft_layerwise_toy.yaml"
```

#### 构建最小 mixture 示例

```bash
cd "code"
prepeft data.build_mixture --config "src/prepeft/config/data_build_mixture_bench_smoke.yaml"
```

## 真实模型与公开模板

公开版保留了最小但可复用的模板配置，包含：

- InternVL2：
  - `hf_internvl2_1b.yaml`
  - `stats_qkv_internvl2_1b.yaml`
  - `eval_all_internvl2_1b_template.yaml`
  - `peft_layerwise_internvl2_1b_template.yaml`
  - `train_sft_internvl2_1b_layerwise_template.yaml`
  - `perturb_internvl2_1b_template.yaml`
  - `eval_from_trainable_state_internvl2_1b_template.yaml`

- Qwen2.5-VL：
  - `stats_qkv_qwen25vl_3b.yaml`
  - `eval_all_qwen25vl_3b_smoke.yaml`
  - `eval_all_qwen25vl_3b_template.yaml`
  - `peft_layerwise_qwen25vl_3b_template.yaml`
  - `train_sft_qwen25vl_3b_template.yaml`
  - `perturb_qwen25vl_3b_template.yaml`
  - `eval_from_trainable_state_qwen25vl_3b_template.yaml`

- 结果导出：
  - `plot_radar_from_peft_layerwise_template.yaml`
  - `plot_tables_from_peft_layerwise_template.yaml`
  - `plot_tables_from_perturb_layerwise_template.yaml`

### 使用模板时你需要替换

公开模板中的以下路径都是占位符：

```text
/ABS/PATH/TO/...
```

你需要替换成自己的：

- 模型权重目录
- mixture 数据文件
- trainable state 文件
- 上游 run_dir

## CLI 命令速览

### 数据与下载

- `prepeft data.build_mixture`
- `prepeft hf.download`

### 统计与分析

- `prepeft stats.qkv`
- `prepeft stats.corr`
- `prepeft stats.leak`
- `prepeft stats.significance`

### 扰动与 PEFT

- `prepeft perturb.run`
- `prepeft peft.layerwise`
- `prepeft train.sft`

### 评测

- `prepeft eval.run`
- `prepeft eval.run2`
- `prepeft eval.parallel`
- `prepeft eval.parallel2`
- `prepeft eval.from_trainable_state`
- `prepeft eval.collect`

### 导表与绘图

- `prepeft plot.radar`
- `prepeft plot.tables`

## run_dir 协议

所有命令默认会创建独立的运行目录：

```text
code/runs/YYYYMMDD/HHMMSS/<exp_name>/
```

推荐至少关注这些文件：

- `config_resolved.yaml`
- `metrics.jsonl`
- `summary.json`
- `artifacts/tables/*.csv`
- `artifacts/plots/*`
- `logs/run.log`

这套协议的目的是：

- 保证不同实验互不覆盖
- 保证配置和结果可以一起回溯
- 支持断点续跑与后处理汇总

## 测试

```bash
cd "code"
PYTHONPATH="src" python -m pytest -q
```

如果当前环境还没安装测试依赖，请先执行：

```bash
cd "code"
python -m pip install -e ".[dev]"
```

## 公开版限制

请注意，这个分支是“工程公开版”，不是“完整复现归档版”。
因此这里刻意不包含：

- 私有实验记录
- 历史运行结果
- 数据集实体文件
- 第三方模型权重
- 机器相关脚本与路径

如果你打算完整复现实验，请把这个仓库当作：

- **核心代码底座**
- **配置模板集合**
- **run_dir 规范参考实现**

然后在自己的环境中补齐模型、数据和实际运行配置。

## License

本目录代码随仓库整体采用 **MIT License**。
