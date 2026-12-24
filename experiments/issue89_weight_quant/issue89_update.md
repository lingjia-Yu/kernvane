# Issue #89 后续实验更新草稿（未发布）

## 新增可复现实验：Qwen4-35B-A3B 原始 BF16 专家权重 QDQ

使用 `Qwen/Qwen4-35B-A3B` 原始 BF16 权重（本地 index SHA-256
`0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947`，与
Issue #89 参考一致），对主干 40 层 Routed Experts 的 Gate / Up / Down 投影
做离线权重量化 QDQ。未使用 INT8/FP8 反量化真值，未做激活量化、校准、推理或
GPU kernel 实验。原始 `mxqfp4_probe.py` / `MXQFP4-evidence-v3.zip` 未在仓库
和实验目录找到，本次为独立实现。

### 1A. Issue #89 复现结果

36 个矩阵（Layers `[0,7,14,23,32,39]` × Experts `[0,137]` × 3 投影）上运行
11 种方法，全部复现均值与 Issue #89 报告值的最大绝对差为 **0.000049 pp**
（约定排查阈值 0.01 pp），全部通过：

- 固定回归样本 L39/E137/Gate，MXFP4 G32 E8M0 dual：**12.076131122%**
  （参考 12.076131%）。
- MXFP4 dual 选择较大指数块数：**203,946**（参考一致）。
- G32 E4M3 five：Signed INT4 在 **31/36** 个矩阵上优于 E2M1，最差矩阵两者
  均为 **Layer 39 / Expert 137 / Gate**（INT4 10.5993% vs E2M1 9.8086%）。
- 逐矩阵结果与原始 BF16 切片 SHA-256 已保存。

### 1B. 扩展到 960 个矩阵（固定 8 专家 × 40 层 × 3 投影）

| Method | Mean (%) | Worst (%) |
| --- | ---: | ---: |
| 01 Row INT8 FP32 | 0.9514 | 2.4314 |
| 05 MXFP4 G32 E8M0 dual | 11.3591 | 12.9522 |
| 07 E2M1 G32 E4M3 five | 9.5526 | 10.1017 |
| 09 Signed INT4 G32 E4M3 five | 9.1712 | 12.1987 |
| 11 E2M1 G16 E4M3 five | 8.8134 | 8.8521 |

- **INT4 vs E2M1（G32 E4M3 five）**：INT4 在 **889/960 (92.6%)** 个矩阵上
  平均更低（mean delta = -0.3814 pp），E2M1 胜出 71 个（7.4%）：
  Gate 88.1% / Up 93.1% / Down 96.6% INT4 胜率。
- 但 E2M1 尾部更稳：INT4 最差 **L25/E0/Gate 12.1987%**，E2M1 最差
  L25/E0/Gate 10.1017%（delta +2.0971 pp，E2M1 优）。
- 离线 **Oracle Mixed Format**：960 矩阵平均 9.1450% vs 全 INT4 9.1712%
  （平均改善 0.0262 pp），最大误差从 12.1987% 降至 **10.1017%**
  （-2.0971 pp）；Oracle 选择 INT4 92.60%、E2M1 7.40%。这是利用已知
  逐矩阵误差的离线理想参考，不代表已实现自动格式选择策略。
- 权重分布与 delta 的相关性：块内动态范围特征相关性最强，
  `block_absmax/block_mean_abs` 均值 Spearman rho **0.992**、Pearson
  **0.987**；`block_absmax/block_rms` 均值 rho 0.991；`outlier_ratio_5std`
  rho 0.881；`excess_kurtosis` rho 0.875。按投影分组后相关性仍稳定
  （rho 约 0.986~0.994）。相关性不等于因果关系。

### Group Size 消融（36 个矩阵，E4M3 + Five Candidates）

| Format | G | Mean Rel L2 (%) | Worst (%) | Bits/Weight | Total GiB (all 30,720 matrices) |
| --- | ---: | ---: | ---: | ---: | ---: |
| E2M1 | 16 | 8.8056 | 8.8521 | 4.500031 | 16.875114 |
| E2M1 | 32 | 9.5575 | 9.8086 | 4.250031 | 15.937614 |
| E2M1 | 64 | 10.1466 | 10.8041 | 4.125031 | 15.468864 |
| E2M1 | 128 | 10.6310 | 11.7854 | 4.062531 | 15.234489 |
| Signed INT4 | 16 | 8.1015 | 8.8951 | 4.500031 | 16.875114 |
| Signed INT4 | 32 | 9.2664 | 10.5993 | 4.250031 | 15.937614 |
| Signed INT4 | 64 | 10.2873 | 12.3678 | 4.125031 | 15.468864 |
| Signed INT4 | 128 | 11.1285 | 14.0289 | 4.062531 | 15.234489 |

全部 30,720 个投影的理论存储：数据固定 15.0 GiB；块缩放 G16 1.875 GiB、
G32 0.9375 GiB、G64 0.46875 GiB、G128 0.234375 GiB；FP32 matrix scale
合计 120 KiB。理论值不等于 GPU 常驻显存，也不假设 G64/G128 已被 Kernvane
算子支持。

### 边界与后续

- 以上仅为**权重重构误差**与理论存储结果，不代表真实激活下输出误差、整模型
  任务准确率或 GPU/端到端推理性能。
- 1B 使用固定 8 个专家编号，不是无偏随机样本；Layer/Expert 结论需要更大
  覆盖验证。
- 完整报告、逐矩阵 CSV、单元测试（15 项全部通过）和 10 组 PNG/SVG 图表位于
  `/data/experiments/issue89_weight_quant/`（`report.md`、`results/`、
  `figures/`、`logs/`）。未发布本草稿，也未提交 PR。
