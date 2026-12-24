# Issue #89 后续实验：Qwen4-35B-A3B 原始 BF16 专家权重量化 QDQ

本目录是 Kernvane Issue #89 的后续离版权重 QDQ 实验工程。实验只使用原始
BF16 checkpoint 的主干 40 层 Routed Experts 的 Gate / Up / Down 投影权重，
不做推理、不启动 vLLM、不做激活量化、不做校准、不导出量化 checkpoint。

- Issue: https://github.com/ccf-ai-infra/kernvane/issues/89
- 模型目录: `/mnt/moark-models/Qwen4-35B-A3B`
- 实验目录: `/data/experiments/issue89_weight_quant`
- 报告: [report.md](report.md)
- Issue 更新草稿: [issue89_update.md](issue89_update.md)

## 目录结构

```
issue89_weight_quant/
    README.md
    report.md
    issue89_update.md
    run_all.sh
    configs/
        reference.json
        experiment.json
    src/
        quantizers.py
        weight_loader.py
        metrics.py
        run_experiment.py
        analyze.py
        plot_results.py
    tests/
        test_quantizers.py
    results/
        reproduction/
        extended/
        ablation/
    figures/
    logs/
```

## 环境与依赖说明

- Python 核心实验环境：`/data/kernvane-env`（Python 3.12.11、PyTorch 2.13.0+metax3.10.1.3、NumPy 2.3.5、safetensors 0.8.0）
- 绘图依赖 `matplotlib 3.11.2` 单独安装在隔离目录 `.pydeps/`，没有修改
  `/data/kernvane-env`、`torch`、`vllm`、MACA 或 `/data/kernvane`。
- 没有安装或使用 `llmcompressor`、`modelopt`、`autoawq`、`auto_gptq`、
  `datasets`、`accelerate` 等完整量化框架。
- 详细环境记录见 `logs/environment.txt`；benchmark 测时见
  `logs/benchmark.json`。

## 一键复现

```bash
cd /data/experiments/issue89_weight_quant
bash run_all.sh
```

也可以分阶段执行：

```bash
cd /data/experiments/issue89_weight_quant
source /data/kernvane-env/bin/activate
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data/experiments/issue89_weight_quant/src

# 1. 单元测试（15 项，含固定回归样本 L39/E137/Gate = 12.076131%）
python -m unittest discover -s tests -v

# 2. 模型索引与 BF16 结构检查
python src/run_experiment.py --stage model_health --threads 16

# 3. 小规模计时和完整 1B 运行估算
python src/run_experiment.py --stage benchmark --threads 16

# 4. 实验 1A：36 矩阵 x 11 方法
python src/run_experiment.py --stage reproduction --threads 16

# 5. 实验 1B：960 矩阵 x 5 核心方法（支持断点续跑）
python src/run_experiment.py --stage extended --threads 16

# 6. Group Size 消融
python src/run_experiment.py --stage ablation --threads 16

# 7. 汇总统计
python src/analyze.py --stage all

# 8. 图表（独立 matplotlib 目录）
MPLBACKEND=Agg PYTHONPATH=$PWD/.pydeps:$PWD/src \
  /opt/conda/bin/python3 src/plot_results.py
```

断点续跑说明：`run_experiment.py --stage extended` 会把逐行结果追加到
`results/extended/extended_results.jsonl` 和
`results/extended/weight_statistics.jsonl`，重启时自动跳过已完成条目。
`ablation` 同样使用 `results/ablation/group_size_ablation.jsonl`。

## 主要结果速览

- 模型索引 SHA-256 与 Issue #89 参考值完全一致：
  `0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947`。
- 未在仓库或服务器目录找到原始 `mxqfp4_probe.py` /
  `mxqfp4-probe-v3.json` / `MXQFP4-evidence-v3.zip`，本次为
  **independent reproduction**。
- 36 个矩阵 × 11 种方法全部与参考均值在 **0.00005 个百分点**以内吻合；
  固定回归样本 L39/E137/Gate 的 MXFP4 双指数误差为 **12.076131122%**
  （参考 12.076131%）。
- 额外核对全部通过：MXFP4 双指数大指数块数 **203,946**；
  G32 E4M3 五档下 INT4 在 **31/36** 个矩阵上优于 E2M1；
  两者最差矩阵均为 **Layer 39 Expert 137 Gate**。
- 扩展实验（960 矩阵 × 5 方法，4800 组）：
  - 01 Row INT8: mean 0.9514%, worst 2.4314%
  - 05 MXFP4 G32 dual: mean 11.3591%, worst 12.9522%
  - 07 E2M1 G32 E4M3 five: mean 9.5526%, worst 10.1017%
  - 09 Signed INT4 G32 E4M3 five: mean 9.1712%, worst 12.1987%
  - 11 E2M1 G16 E4M3 five: mean 8.8134%, worst 8.8521%
- INT4 vs E2M1（G32 E4M3 五档）：INT4 在 **889/960 (92.6%)** 个矩阵上
  平均更低，但 E2M1 尾部更稳；Oracle 混合格式平均 9.1450%，最大
  10.1017%，比全 INT4 最大误差降低 2.0971 pp。
- Group Size 消融：理论全模型 4-bit 专家权重总存储从 G128 的 15.2345 GiB
  到 G16 的 16.8751 GiB；G16 误差最低但元数据开销 11.11%。

## 主要输出文件

- `results/reproduction/reproduction.csv`：36 × 11 逐矩阵完整结果（含权重切片 SHA-256）
- `results/reproduction/comparison.csv`：与 Issue #89 对照表
- `results/reproduction/reproduction_checks.json`：复现核对项
- `results/reproduction/weight_slices_sha256.csv`：原始 BF16 切片 SHA-256
- `results/extended/extended_results.csv`：960 × 5 逐矩阵结果
- `results/extended/weight_statistics.csv`：960 个原始 BF16 矩阵分布统计
- `results/extended/layer_summary.csv`
- `results/extended/projection_summary.csv`
- `results/extended/expert_summary.csv`
- `results/extended/correlation.csv`
- `results/extended/mixed_format_oracle.csv`
- `results/extended/mixed_format_summary.csv`
- `results/extended/summary_stats.csv`
- `results/extended/worst10.csv`
- `results/extended/delta_error.csv`
- `results/ablation/group_size_ablation.csv`
- `results/ablation/ablation_summary.csv`
- `figures/fig01_...` ~ `fig10_...`（每张同时有 PNG 和 SVG）

## 边界与声明

本次是 CPU 上的数值 QDQ 模拟，不涉及真实 4-bit 打包、GPU kernel 或
在线性能。结论只直接回答权重 QDQ 重构误差与理论存储开销，不代表激活下
输出误差、整模型任务准确率或 GPU 推理性能。
