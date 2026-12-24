# Issue #89 后续实验报告：Qwen4-35B-A3B 原始 BF16 专家权重量化重构误差、敏感度与权重分布分析

- 实验日期：2026-12-24
- 实验目录：`/data/experiments/issue89_weight_quant`
- 关联 Issue：https://github.com/ccf-ai-infra/kernvane/issues/89
- 运行环境：MetaX C550 64 GiB 容器，CPU 参考计算（Python 3.12.11 / PyTorch 2.13.0+metax3.10.1.3 / MACA 3.9.0.31）
- 模型：`/mnt/moark-models/Qwen4-35B-A3B` 原始 BF16 checkpoint

## 1. Background

本次实验围绕 Qwen4-35B-A3B 主干 40 层 Routed Experts 中的 Gate / Up / Down
投影，研究原始 BF16 权重的低比特量化 QDQ（Quantize-Dequantize）重构误差、
不同模型位置的量化敏感度，以及权重分布特征与量化误差差异的关系。

Qwen4-35B-A3B 的主干路由专家共有：

- 40 层，每层 256 个专家；
- 每个专家包含 Gate、Up、Down 三个投影；
- 总计 `40 × 256 × 3 = 30,720` 个投影矩阵；
- 总计 `32,212,254,720` 个专家权重（每个矩阵 `512×2048` 或 `2048×512 = 1,048,576`）。

实际检查结果：

- `model.safetensors.index.json` 的 SHA-256 为
  `0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947`，
  与 Issue #89 给出的参考摘要一致；对应参考 ModelScope revision
  `e1afcbda52244ae4d03ce71f34e151c7fb412037`。
- 模型为 `Qwen4MoeForConditionalGeneration` / `qwen4_moe`，40 层、
  hidden size 2048、`moe_intermediate_size=512`、256 个路由专家。
- 路由专家权重在 safetensors 中为 **BF16**：
  - `gate_up_proj` 单个打包张量形状 `[256, 1024, 2048]`；
  - `down_proj` 单个打包张量形状 `[256, 2048, 512]`；
  - Gate 和 Up 融合在 `gate_up_proj` 中，前 512 行为 Gate，后 512 行为 Up
    （该拆分已由固定回归样本的 12.076131% 结果验证）。
- 权重矩阵按 `[N, K]` 存储：Gate/Up 为 `[512, 2048]`，Down 为 `[2048, 512]`；
  沿最后一维 K 在每个输出通道内连续分组，K 分别为 2048 和 512。

在服务器和仓库中未找到 Issue #89 提到的原始
`mxqfp4_probe.py`、`mxqfp4-probe-v3.json`、`MXQFP4-evidence-v3.zip`，
因此本实验根据 Issue #89 与任务书给出的公式独立实现，属于
**independent reproduction**。原始脚本若存在具体实现差异，未将参考值
直接当作实测值，也没有通过调参拟合参考结果。

本次只做离线权重量化 QDQ，不修改 Router、Shared Experts、Attention、PLE、
KV Cache、MTP、Embedding 或 LM Head；不导出整模型量化 checkpoint，不启动
vLLM，不做激活量化、校准数据采集、Local Hessian、GPU Kernel 开发或在线
benchmark。

## 2. Research Questions

- **RQ1**：不同 Layer 的权重量化误差是否存在明显差异？
- **RQ2**：Gate、Up、Down 三类矩阵中哪类重构误差更高？
- **RQ3**：不同 Expert 之间的权重量化误差差异有多大？
- **RQ4**：Signed INT4 与 E2M1 的优劣是否与权重分布有关？
- **RQ5**：极端值、块内动态范围和分布峰度是否能够解释部分误差差异？
- **附加分析**：
  - Group Size 消融（G16/G32/G64/G128）及理论存储成本；
  - INT4/E2M1 G32 E4M3 五档的离线 Oracle Mixed Format 上界。

## 3. Experimental Setup

### 3.1 采样

| 实验 | Layers | Experts | Projections | 矩阵数 | 矩阵-方法组数 |
| --- | --- | --- | --- | ---: | ---: |
| 1A 复现 | `[0,7,14,23,32,39]` | `[0,137]` | `[gate, up, down]` | 36 | 36 × 11 = 396 |
| 1B 扩展 | `0..39` | `[0,17,42,73,101,137,189,255]` | `[gate, up, down]` | 960 | 960 × 5 = 4,800 |
| Group Size 消融 | 同 1A 的 36 个矩阵 | 同 1A | `[gate, up, down]` | 36 | 36 × 8 = 288 |

1B 的 8 个专家编号是**固定抽样**，不是无偏随机样本；不同层使用相同专家编号
也不意味着语义功能相同。

读取方式使用 `safetensors.safe_open/get_slice` 只读取指定 layer/expert 的
BF16 切片，不加载完整 `[256,1024,2048]` 堆叠张量。1A 的每个原始矩阵切片的
SHA-256 保存在 `results/reproduction/reproduction.csv` 的 `weight_sha256`
列以及 `results/reproduction/weight_slices_sha256.csv` 中。

### 3.2 环境、随机种子与资源

- Python：`/data/kernvane-env`，Python 3.12.11
- PyTorch：`2.13.0+metax3.10.1.3`；NumPy 2.3.5；safetensors 0.8.0
- GPU：MetaX C550 64 GiB；MACA 3.9.0.31；实验全程 CPU 参考计算，GPU 空闲
- CPU 线程：16（`torch.set_num_threads(16)`）
- 随机种子：`PYTHONHASHSEED=1234`，测试中 `torch.manual_seed` 固定
- Kernvane 仓库：`/data/kernvane` 保持在 `da11b224`，`git status` 为空，
  未修改已有代码
- 绘图：`matplotlib 3.11.2` 隔离安装于
  `/data/experiments/issue89_weight_quant/.pydeps`，未修改推理环境依赖
- 未安装或使用 `llmcompressor`、`modelopt`、`autoawq`、`auto_gptq`、
  `datasets`、`accelerate`

运行耗时与资源：

| 阶段 | 配置/矩阵数 | 实测耗时 |
| --- | --- | ---: |
| 单元测试 | 15 项 | 约 0.3 s |
| 1A 复现 | 36 × 11 | 10.84 s |
| 1B 扩展 | 960 × 5 + 960 组权重统计 | 278.41 s |
| Group Size 消融 | 36 × 8 | 13.45 s |
| 分析 + 绘图 | 全部结果 | 约 5 s |

benchmark 阶段测得单专家切片加载约 0.011 s、五种方法平均每矩阵量化约
0.0546 s，并估算 1B 量化约 52.5 s、加载约 3.4 s（实际 1B 运行包含权重
统计、JSONL 断点写入、逐矩阵指标计算等，耗时 278.41 s）。benchmark 进程
RSS 约 676 MiB；实验中按专家逐个加载，不持有完整模型。

### 3.3 指标定义

对每个矩阵 `W`（原始 BF16 转 FP32）和重构矩阵 `W_hat`，在 float64 下计算：

- `relative_l2_percent = 100 * ||W_hat - W||_F / ||W||_F`
- `mse = mean((W_hat - W)^2)`
- `mae = mean(|W_hat - W|)`
- `max_abs_error = max(|W_hat - W|)`
- `cosine_similarity = <W_hat, W> / (||W_hat|| ||W||)`
- 每种方法的总体均值采用 **36 或 960 个矩阵各自 relative L2 的算术平均**，
  不使用全部权重拼接后的整体误差。

权重分布统计（float64，在原始 BF16 矩阵上计算）：

- `mean = E[x]`
- `std = sqrt(E[(x - mean)^2])`（总体标准差，ddof=0）
- `rms = sqrt(E[x^2])`
- `excess_kurtosis = E[((x - mean)/std)^4] - 3`
- 分位数使用线性插值（NumPy/`torch.quantile` 默认）
- `outlier_ratio_kstd = fraction(|x - mean| > k * std)`，k=3,5
- G32 块统计：`block_absmax/block_rms`、`block_absmax/block_mean_abs`
  的均值和 P95；分母为 0 的块被排除在比值统计之外，并单独记录
  `zero_blocks` / `zero_block_ratio`。

全零块、全零行、全零矩阵在量化函数中均重构为 0；所有方法都检查输出
finite，不产生 NaN/Inf。实际 960 个采样矩阵的 `zero_ratio` 与
`zero_block_ratio` 均为 0，但人工边界测试覆盖了全零块和极小值。

### 3.4 理论存储统计

- 全模型专家权重：`32,212,254,720` 个；
- 全模型专家投影矩阵：`30,720` 个；
- 4-bit 权重数据：`15.0 GiB`；
- 块缩放：`8 bits / G`，全模型 G16/G32/G64/G128 分别为
  `1.875 / 0.9375 / 0.46875 / 0.234375 GiB`；
- 每个投影一个 FP32 matrix scale：`30,720 × 4 B = 120 KiB`
  （`0.00011444 GiB`）。

理论存储仅表示逻辑编码大小，不等同于实际 GPU 常驻显存，也不假设 G64/G128
已受 Kernvane 算子支持。

## 4. Quantization Methods

### 4.1 方法列表

| 编号 | 方法名 | Element | G | Scale | Search / 范围 |
| --- | --- | --- | ---: | --- | --- |
| 01 | `sym_int8_row_fp32_max` | 对称 INT8 | 整行 K | FP32 per row | Max，`[-127,127]` |
| 02 | `sym_int4_g32_bf16_max` | 对称 INT4 | 32 | BF16 | Max，`[-7,7]` |
| 03 | `signed_int4_g32_e8m0_dual` | Signed INT4 | 32 | E8M0 | Dual exponent，`[-8,7]`，qmax=7 |
| 04 | `mxfp4_e2m1_g32_e8m0_single` | E2M1 | 32 | E8M0 | 单指数 Max |
| 05 | `mxfp4_e2m1_g32_e8m0_dual` | E2M1 | 32 | E8M0 | 双指数 SSE 选优 |
| 06 | `e2m1_g32_e4m3_max` | E2M1 | 32 | E4M3 + FP32 matrix scale | Max（r=1） |
| 07 | `e2m1_g32_e4m3_five` | E2M1 | 32 | E4M3 + FP32 matrix scale | 五档 SSE 选优 |
| 08 | `signed_int4_g32_e4m3_max` | Signed INT4 | 32 | E4M3 + FP32 matrix scale | Max，`[-8,7]`，qmax=7 |
| 09 | `signed_int4_g32_e4m3_five` | Signed INT4 | 32 | E4M3 + FP32 matrix scale | 五档 SSE 选优 |
| 10 | `nvfp4like_e2m1_g16_e4m3_max` | E2M1 | 16 | E4M3 + FP32 matrix scale | Max（称为 NVFP4-like） |
| 11 | `nvfp4like_e2m1_g16_e4m3_five` | E2M1 | 16 | E4M3 + FP32 matrix scale | 五档 SSE 选优 |

### 4.2 关键规则

- **E2M1**：绝对值码本 `[0, 0.5, 1, 1.5, 2, 3, 4, 6]`，保留符号；
  最近值舍入；恰好处于中点时取**偶数编码**（3-bit magnitude code 奇偶性）；
  超过 6 饱和到 6。没有使用普通整数 round 替代码本映射。
- **整数量化**：使用 round-to-nearest-even 与饱和。
  - 01：`[-127,127]`，逐行 FP32 scale；
  - 02：`[-7,7]`，G32 BF16 scale（实际 cast 到 bfloat16 再转回 FP32）；
  - Signed INT4（03/08/09）：`[-8,7]`，qmax=7。
- **E8M0**：非零块 `e0 = floor(log2(amax_block)) - 2`，指数限制
  `[-127,127]`。单指数 `s0=2^e0`；双指数候选为
  `s0=2^e0`、`s1=2^(e0+1)`；分别计算块内 QDQ 重构 SSE，取较小者，
  平局保留第一个候选。全零块重构为 0。所有 E8M0 方法的指数候选生成方式相同。
- **E4M3**：矩阵级 `g = amax_matrix / (448 * qmax)`，E2M1 的 qmax=6，
  Signed INT4 的 qmax=7；块尺度
  `s = g * E4M3(r * amax_block / (g * qmax))`，对实际 E4M3FN 可表示值
  做舍入（最大有限值 448）。Max 取 `r=1`；Five Candidates 取
  `r ∈ [1.0, 0.9375, 0.875, 0.8125, 0.75]`，逐块按 SSE 选优，平局保留
  最先出现的候选（r=1 优先）。E4M3 舍入为零时该块重构为零。
- 直接使用 `torch.float8_e4m3fn` 做实际 E4M3 舍入；同时实现了软件码本
  fallback 并在测试中与 PyTorch 结果交叉验证。G16 E2M1/E4M3 仅称为
  NVFP4-like，不宣称复现 NVIDIA 官方导出流程。
- 本次为数值 QDQ 模拟，不实现真实 4-bit 物理打包，也不将结果描述为
  GPU Kernel 结果。

### 4.3 正确性验证

`tests/test_quantizers.py` 共 15 个 unittest，全部通过（约 0.28 s），覆盖：

1. E2M1 码本、中点偶数编码、负数、饱和、零值；
2. 独立逐码本枚举交叉验证向量化 E2M1 实现；
3. E4M3 码本精确性、中点偶数舍入、饱和、tiny 值；software fallback
   与 `torch.float8_e4m3fn` 逐点一致；
4. 11 种方法在全零矩阵/全零行/全零块/极小值/离群值下无 NaN、shape 一致；
5. 行独立性（无矩阵级缩放方法）与固定矩阵 g 下的跨块隔离，验证沿 K 分组；
6. 双指数 SSE 不高于单指数 SSE；
7. 五档搜索 SSE 不高于 Max；
8. 真实 BF16 权重小规模回归：L39/E137/Gate MXFP4 双指数 = **12.076131122%**
   （参考 12.076131%，差 1.2e-7 pp）；
9. 权重分布统计公式与零块处理。

## 5. Reproduction Results

### 5.1 与 Issue #89 的对照

表中 Gate/Up/Down 为本次复现的各自 12 个矩阵算术平均；`Abs Diff` 为总体均值
与 Issue #89 报告值的绝对差（百分点）。

| Method | Original Mean (%) | Reproduced Mean (%) | Abs Diff (pp) | Gate (%) | Up (%) | Down (%) | Worst (%) | Worst Position |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 01 `sym_int8_row_fp32_max` | 0.9876 | 0.9876 | 0.000019 | 1.0936 | 1.0415 | 0.8277 | 1.5546 | L39/E137/gate |
| 02 `sym_int4_g32_bf16_max` | 10.1885 | 10.1885 | 0.000016 | 10.2900 | 10.1575 | 10.1181 | 11.5872 | L39/E137/gate |
| 03 `signed_int4_g32_e8m0_dual` | 13.6138 | 13.6138 | 0.000012 | 13.7480 | 13.6178 | 13.4755 | 15.1081 | L39/E137/gate |
| 04 `mxfp4_e2m1_g32_e8m0_single` | 11.8137 | 11.8137 | 0.000049 | 11.8647 | 11.8146 | 11.7620 | 12.4715 | L39/E137/gate |
| 05 `mxfp4_e2m1_g32_e8m0_dual` | 11.3950 | 11.3950 | 0.000036 | 11.4430 | 11.3820 | 11.3598 | 12.0761 | L39/E137/gate |
| 06 `e2m1_g32_e4m3_max` | 10.1631 | 10.1631 | 0.000030 | 10.1734 | 10.1598 | 10.1560 | 10.3529 | L39/E137/gate |
| 07 `e2m1_g32_e4m3_five` | 9.5575 | 9.5575 | 0.000003 | 9.5733 | 9.5520 | 9.5472 | 9.8086 | L39/E137/gate |
| 08 `signed_int4_g32_e4m3_max` | 10.2495 | 10.2495 | 0.000012 | 10.3529 | 10.2187 | 10.1770 | 11.6623 | L39/E137/gate |
| 09 `signed_int4_g32_e4m3_five` | 9.2664 | 9.2664 | 0.000048 | 9.3631 | 9.2349 | 9.2010 | 10.5993 | L39/E137/gate |
| 10 `nvfp4like_e2m1_g16_e4m3_max` | 9.4469 | 9.4469 | 0.000037 | 9.4399 | 9.4521 | 9.4486 | 9.5214 | L0/E137/down |
| 11 `nvfp4like_e2m1_g16_e4m3_five` | 8.8056 | 8.8056 | 0.000026 | 8.8021 | 8.8074 | 8.8072 | 8.8521 | L0/E137/down |

完整逐矩阵结果见 `results/reproduction/reproduction.csv`（396 行）与
`results/reproduction/comparison.csv`。

### 5.2 额外核对项

| 核对项 | 参考 | 复现 | 结果 |
| --- | ---: | ---: | --- |
| 固定样本 L39/E137/Gate MXFP4 dual | 12.076131% | 12.076131122% | 通过 |
| MXFP4 dual 选较大指数块数 | 203,946 | 203,946 | 通过 |
| G32 E4M3 five：INT4 胜出矩阵数 | 31 / 36 | 31 / 36 | 通过 |
| G32 E4M3 five 最差矩阵（07/09） | L39/E137/Gate | L39/E137/Gate | 通过 |
| 11 种方法均值最大绝对差 | 阈值 0.01 pp（本次约定） | 0.000049 pp | 全部通过 |

结论：独立实现的公式、拆分方向、转置方向、Group Size、Scale 舍入、INT4
编码范围、FP4 中点规则与误差统计口径均与参考结果一致；复现结果可信后继续
扩展实验。

## 6. Extended Experiment Results

扩展实验为 960 个矩阵（40 层 × 8 个固定专家 × 3 投影）分别测试 5 种核心
方法，共 4,800 组矩阵-方法结果。

### 6.1 总体统计（每方法 960 个矩阵误差，%）

| Method | Mean | Median | Std | P90 | P95 | P99 | Min | Max | Worst Position |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 01 Row INT8 FP32 | 0.9514 | 0.9199 | 0.1854 | 1.1483 | 1.2554 | 1.5580 | 0.7407 | 2.4314 | L25/E0/gate |
| 05 MXFP4 G32 E8M0 dual | 11.3591 | 11.3249 | 0.1416 | 11.4864 | 11.5611 | 12.0080 | 11.1829 | 12.9522 | L25/E0/gate |
| 07 E2M1 G32 E4M3 five | 9.5526 | 9.5445 | 0.0410 | 9.5748 | 9.6037 | 9.7361 | 9.5119 | 10.1017 | L25/E0/gate |
| 09 Signed INT4 G32 E4M3 five | 9.1712 | 9.0822 | 0.3218 | 9.5145 | 9.7146 | 10.5465 | 8.8025 | 12.1987 | L25/E0/gate |
| 11 E2M1 G16 E4M3 five | 8.8134 | 8.8153 | 0.0192 | 8.8354 | 8.8397 | 8.8475 | 8.7183 | 8.8521 | L0/E137/down |

方法 11 的平均误差最低且离散度最小。方法 09 的平均误差低于方法 07，但
标准差和最大值明显更高，说明 Signed INT4 在少量矩阵上存在尾部风险。

完整统计见 `results/extended/summary_stats.csv`、`layer_summary.csv`、
`projection_summary.csv`、`expert_summary.csv` 和 `worst10.csv`。

### 6.2 各方法最差矩阵 / worst 10 摘要

- 01：L25/E0/gate `2.4314%`，L25/E0/up `2.4115%`，L37/E73/gate `2.1705%`；
- 05：L25/E0/gate `12.9522%`，L25/E0/up `12.8308%`，L39/E101/gate `12.2727%`；
- 07：L25/E0/gate `10.1017%`，L25/E0/up `10.0782%`，L39/E101/gate `9.8753%`；
- 09：L25/E0/gate `12.1987%`，L25/E0/up `12.0053%`，L39/E42/down `11.0837%`；
- 11：L0/E137/down `8.8521%`，L27/E73/down `8.8521%`，L33/E255/up `8.8513%`。

可见 **L25/E0** 和 **L39** 是当前固定专家抽样下的高误差集中位置；这不能
直接推广到所有专家或实际路由频率。

### 6.3 RQ1：Layer 敏感度

| Method | 最小 Layer（均值） | 最大 Layer（均值） | 层间均值 Range (pp) | 层均值 Std |
| --- | --- | --- | ---: | ---: |
| 01 | L31 (0.8436) | L39 (1.1902) | 0.3466 | 0.0723 |
| 05 | L31 (11.2593) | L39 (11.6052) | 0.3459 | 0.0685 |
| 07 | L31 (9.5343) | L39 (9.6342) | 0.0999 | 0.0185 |
| 09 | L31 (8.9147) | L39 (9.7338) | 0.8192 | 0.1669 |
| 11 | L1 (8.7968) | L27 (8.8322) | 0.0354 | 0.0095 |

结论：Layer 之间存在可观察差异，但对不同方法敏感度不同。01/05/07/09 在
Layer 39 的层均值最高、Layer 31 最低；09 的层间波动最大（0.8192 pp），
11（G16 E4M3 five）最稳定（0.0354 pp）。固定 8 专家的抽样可能引入特定
专家组合的影响，不能把层差异直接归因于某一层结构。

### 6.4 RQ2：Gate / Up / Down 差异

| Method | Gate Mean (%) | Up Mean (%) | Down Mean (%) |
| --- | ---: | ---: | ---: |
| 01 | 1.0456 | 1.0095 | 0.7993 |
| 05 | 11.3992 | 11.3638 | 11.3142 |
| 07 | 9.5601 | 9.5524 | 9.5452 |
| 09 | 9.2658 | 9.1840 | 9.0638 |
| 11 | 8.8075 | 8.8124 | 8.8203 |

对 01/05/07/09，Down 的平均误差最低，Gate 最高；对 11（G16 E4M3 five），
三者非常接近，Down 略高。差异幅度远小于方法间差异（例如 09 的
Gate-Down = 0.2020 pp，而 09 与 07 的均值差为 0.3814 pp）。

### 6.5 RQ3：Expert 差异

| Method | 最小 Expert（均值） | 最大 Expert（均值） | 专家均值 Range (pp) |
| --- | --- | --- | ---: |
| 01 | E101 (0.9292) | E17 (0.9680) | 0.0388 |
| 05 | E189 (11.3444) | E0 (11.3836) | 0.0392 |
| 07 | E101 (9.5490) | E0 (9.5597) | 0.0107 |
| 09 | E189 (9.1309) | E0 (9.2173) | 0.0864 |
| 11 | E0 (8.8109) | E189 (8.8166) | 0.0057 |

在当前固定 8 专家抽样中，专家间平均误差差异很小（最大 range 0.0864 pp
出现在 09），明显小于 Layer 差异（09 为 0.8192 pp）。同样，固定专家不是
无偏随机样本，不能推断全体 256 个专家的分布。

### 6.6 RQ4：INT4 与 E2M1 的优劣

对 960 个矩阵定义：

```
delta_error = error_signed_int4_g32_e4m3_five - error_e2m1_g32_e4m3_five
```

`delta_error > 0` 表示 E2M1 更好，`delta_error < 0` 表示 INT4 更好。

| 范围 | n | INT4 胜出 | E2M1 胜出 | 持平 | INT4 胜率 | Mean delta (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全部 | 960 | 889 | 71 | 0 | 92.60% | -0.3814 |
| Gate | 320 | 282 | 38 | 0 | 88.13% | -0.2944 |
| Up | 320 | 298 | 22 | 0 | 93.13% | -0.3684 |
| Down | 320 | 309 | 11 | 0 | 96.56% | -0.4815 |

- delta 的中位数为 `-0.4605 pp`，P05 `-0.6595`，P95 `+0.1230`，
  最小 `-0.7311`，最大 `+2.0971`。
- E2M1 相对更优的最坏矩阵：**L25/E0/gate**，INT4 `12.1987%` vs E2M1
  `10.1017%`，delta `+2.0971 pp`。
- INT4 相对更优的最坏（最负 delta）矩阵：**L0/E137/down**，INT4 `8.8068%`
  vs E2M1 `9.5379%`，delta `-0.7311 pp`。
- Layer 39 的 24 个矩阵中，E2M1 胜出 12 个，是 E2M1 胜出比例最高的层
  （所有层的 E2M1 胜出数范围为 0~12；全部 71 个 E2M1 胜出矩阵中，
  Gate 占 38、Up 22、Down 11）。

结论：平均来看 Signed INT4 在大多数矩阵上优于 E2M1，且差异不是由单个投影
驱动；但 E2M1 的尾部更稳定。INT4 的劣势集中在少数块内动态范围极大的矩阵上。

### 6.7 RQ5：权重分布与误差差异

`delta_error` 与权重分布特征的 Pearson / Spearman 相关系数（960 矩阵总体）：

| 特征 | Pearson r | Spearman rho |
| --- | ---: | ---: |
| `block_absmax_over_block_mean_abs_mean` | 0.9872 | 0.9919 |
| `block_absmax_over_block_mean_abs_p95` | 0.9847 | 0.9916 |
| `block_absmax_over_block_rms_mean` | 0.9817 | 0.9907 |
| `block_absmax_over_block_rms_p95` | 0.9907 | 0.9906 |
| `outlier_ratio_5std` | 0.8865 | 0.8813 |
| `excess_kurtosis` | 0.6754 | 0.8749 |
| `outlier_ratio_3std` | 0.8848 | 0.8689 |
| `max_abs_over_rms` | 0.6512 | 0.6340 |
| `max_abs_over_abs_p99` | 0.6093 | 0.6085 |
| `zero_ratio` | undefined | undefined |
| `zero_block_ratio` | undefined | undefined |

- 按投影分组后，block 内动态范围类特征与 delta 的 Spearman rho 仍在
  Gate `0.989~0.992`、Up `0.992~0.994`、Down `0.986~0.988` 的范围内
  （详见 `results/extended/correlation.csv`），说明相关性并非由不同投影
  混合造成。
- `zero_ratio` 与 `zero_block_ratio` 在 960 个矩阵中恒为 0（没有精确零权重、
  没有全零块），方差为 0，因此其 Pearson/Spearman 相关系数未定义
  （CSV 中为 NaN），不能解读为无关。
- 解释：块内动态范围越大、块内最大绝对值相对块均值/均方根越突出、
  离群点和峰度越高，INT4 相对 E2M1 的误差越容易变差（delta 越大）。
  这与“ Signed INT4 对块内离群点更敏感、E2M1 码本在较大动态范围下能分配
  较多有效表示层级”的观察一致。但这是相关性分析，**不能直接推出因果**；
  并且 delta 的极端正值由少数矩阵驱动，尾部相关系数需要更全面的全量采样验证。

## 7. Weight Distribution Analysis

960 个原始 BF16 矩阵的分布统计摘要（完整逐矩阵表见
`results/extended/weight_statistics.csv`）：

| 特征 | Mean | Median | Min | P05 | P95 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mean` | -1.0e-5 | 0.0 | -2.1e-4 | -9.0e-5 | 5.0e-5 | 1.5e-4 |
| `std` | 0.02732 | 0.02715 | 0.02279 | 0.02578 | 0.02958 | 0.03476 |
| `rms` | 0.02732 | 0.02715 | 0.02279 | 0.02578 | 0.02958 | 0.03476 |
| `max_abs` | 0.37547 | 0.33398 | 0.11719 | 0.17285 | 0.74238 | 1.44531 |
| `abs_p99` | 0.07317 | 0.07227 | 0.06030 | 0.06836 | 0.08105 | 0.10840 |
| `abs_p999` | 0.10105 | 0.09814 | 0.07959 | 0.09082 | 0.11965 | 0.24121 |
| `excess_kurtosis` | 0.9874 | 0.4373 | 0.0262 | 0.0903 | 2.6954 | 40.3705 |
| `max_abs_over_rms` | 13.6765 | 12.1682 | 4.8583 | 6.5058 | 26.4783 | 54.0008 |
| `max_abs_over_abs_p99` | 5.0805 | 4.5504 | 1.8750 | 2.4647 | 9.7246 | 19.4737 |
| `outlier_ratio_3std` | 0.00461 | 0.00438 | 0.00275 | 0.00319 | 0.00690 | 0.01238 |
| `outlier_ratio_5std` | 0.00014 | 0.00008 | 0.00000 | 0.00001 | 0.00048 | 0.00262 |
| `block_absmax_over_block_rms_mean` | 2.4297 | 2.4160 | 2.3632 | 2.3768 | 2.5194 | 2.8298 |
| `block_absmax_over_block_rms_p95` | 3.1456 | 3.1085 | 2.9756 | 3.0204 | 3.3644 | 4.3289 |
| `block_absmax_over_block_mean_abs_mean` | 3.0716 | 3.0450 | 2.9569 | 2.9786 | 3.2393 | 3.9191 |
| `block_absmax_over_block_mean_abs_p95` | 4.2142 | 4.1408 | 3.9086 | 3.9825 | 4.6319 | 7.0064 |

按投影的分布差异：

| Projection | Std (mean) | Excess Kurtosis (mean) | max_abs/rms (mean) | block_absmax/block_rms (mean) | block_absmax/block_mean_abs P95 (mean) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate | 0.02731 | 1.3573 | 14.5805 | 2.4452 | 4.2902 |
| Up | 0.02754 | 0.8231 | 13.4517 | 2.4340 | 4.2339 |
| Down | 0.02710 | 0.7818 | 12.9973 | 2.4099 | 4.1186 |

Gate 的平均峰度和 `max_abs/rms` 高于 Up 和 Down，与 RQ2 中 Gate 的重构误差
略高一致；但三者标准差非常接近，误差差异不能仅由标准差解释。

全零块处理：`zero_blocks` 与 `zero_block_ratio` 在 960 个矩阵中均为 0，
真实采样数据未出现全零块；人工边界测试验证全零块会被正确重构为零且不产生
NaN/Inf。块比值统计排除了分母为零的块。

## 8. Group Size Ablation

固定 E4M3 scale + FP32 matrix scale + Five Candidates 搜索，在 36 个复现
矩阵上测试 G16/G32/G64/G128（完整逐矩阵结果见
`results/ablation/group_size_ablation.csv`，汇总见
`results/ablation/ablation_summary.csv`）：

| Format | G | Mean Rel L2 (%) | Worst Rel L2 (%) | Mean MSE | Mean MAE | Bits/Weight | Data GiB | Scale GiB | Matrix Scale GiB | Metadata Overhead GiB | Total GiB | Metadata % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E2M1 | 16 | 8.8056 | 8.8521 | 5.793e-6 | 0.001825 | 4.500031 | 15.000 | 1.875000 | 0.000114 | 1.875114 | 16.875114 | 11.112 |
| E2M1 | 32 | 9.5575 | 9.8086 | 6.826e-6 | 0.001986 | 4.250031 | 15.000 | 0.937500 | 0.000114 | 0.937614 | 15.937614 | 5.883 |
| E2M1 | 64 | 10.1466 | 10.8041 | 7.695e-6 | 0.002115 | 4.125031 | 15.000 | 0.468750 | 0.000114 | 0.468864 | 15.468864 | 3.031 |
| E2M1 | 128 | 10.6310 | 11.7854 | 8.451e-6 | 0.002224 | 4.062531 | 15.000 | 0.234375 | 0.000114 | 0.234489 | 15.234489 | 1.539 |
| Signed INT4 | 16 | 8.1015 | 8.8951 | 4.909e-6 | 0.001793 | 4.500031 | 15.000 | 1.875000 | 0.000114 | 1.875114 | 16.875114 | 11.112 |
| Signed INT4 | 32 | 9.2664 | 10.5993 | 6.428e-6 | 0.002067 | 4.250031 | 15.000 | 0.937500 | 0.000114 | 0.937614 | 15.937614 | 5.883 |
| Signed INT4 | 64 | 10.2873 | 12.3678 | 7.933e-6 | 0.002287 | 4.125031 | 15.000 | 0.468750 | 0.000114 | 0.468864 | 15.468864 | 3.031 |
| Signed INT4 | 128 | 11.1285 | 14.0289 | 9.302e-6 | 0.002446 | 4.062531 | 15.000 | 0.234375 | 0.000114 | 0.234489 | 15.234489 | 1.539 |

要点：

- G 越小误差越低，但块缩放元数据成本增加；G16 相比 G32 误差降低约
  0.75 pp（E2M1）或 1.16 pp（INT4），但总理论存储增加 0.9375 GiB。
- E2M1 对 Group Size 的敏感度小于 Signed INT4，尤其在最差矩阵上更平稳
  （G16→G128 最差值 8.85→11.79% vs INT4 8.90→14.03%）。
- 理论存储为全部 30,720 个投影矩阵的 4-bit 专家权重逻辑大小：数据固定
  15.0 GiB，缩放随 G 从 1.875 GiB（G16）降至 0.234375 GiB（G128）；
  FP32 matrix scale 合计仅 120 KiB。该值不等于实际 GPU 常驻显存，也不
  假设 Kernvane 已支持 G64/G128 算子。

## 9. Mixed Format Analysis

Oracle Mixed Format 在每个矩阵上利用已知重构误差，在 Signed INT4 G32
E4M3 five 与 E2M1 G32 E4M3 five 中选择误差较小者。它是离线理想参考，
不代表实现了无需真实误差信息的自动选择策略，也不代表硬件可以无成本混用
两种格式。

| Scope | Format | n | Mean Error (%) | Max Error (%) | Mean Improv. vs All INT4 (pp) | Max Error Reduction vs All INT4 (pp) | INT4 Selected | E2M1 Selected |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | All INT4 | 960 | 9.1712 | 12.1987 | 0 | 0 | — | — |
| All | All E2M1 | 960 | 9.5526 | 10.1017 | -0.3814 | 2.0971 | — | — |
| All | Oracle | 960 | 9.1450 | 10.1017 | 0.0262 | 2.0971 | 92.60% | 7.40% |
| Gate | All INT4 | 320 | 9.2658 | 12.1987 | 0 | 0 | — | — |
| Gate | All E2M1 | 320 | 9.5601 | 10.1017 | -0.2944 | 2.0971 | — | — |
| Gate | Oracle | 320 | 9.2218 | 10.1017 | 0.0440 | 2.0971 | 88.13% | 11.88% |
| Up | All INT4 | 320 | 9.1840 | 12.0053 | 0 | 0 | — | — |
| Up | All E2M1 | 320 | 9.5524 | 10.0782 | -0.3684 | 1.9271 | — | — |
| Up | Oracle | 320 | 9.1610 | 10.0782 | 0.0230 | 1.9271 | 93.13% | 6.88% |
| Down | All INT4 | 320 | 9.0638 | 11.0837 | 0 | 0 | — | — |
| Down | All E2M1 | 320 | 9.5452 | 9.8180 | -0.4815 | 1.2658 | — | — |
| Down | Oracle | 320 | 9.0521 | 9.8180 | 0.0117 | 1.2658 | 96.56% | 3.44% |

解读：

- Oracle 相对全 INT4 的平均改善很小（0.0262 pp），因为 92.6% 的矩阵
  本来就是 INT4 更好；但最坏误差从 12.1987% 降到 10.1017%，减少 2.0971 pp，
  说明少数 E2M1 更优的困难矩阵显著影响尾部。
- 需要真正的自动选择器时必须基于可用特征设计并留出验证；不能直接用
  Oracle 结果宣称实际部署收益。

### 图表索引

所有图表位于 `figures/`，每张同时输出 PNG 和 SVG：

1. `fig01_reproduction_comparison`：Issue #89 报告值与复现均值对比柱状图；
2. `fig02_core_layer_error`：五种核心方法 Layer-wise 误差曲线；
3. `fig03_projection_layer_error`：Gate/Up/Down 分别的 Layer-wise 曲线；
4. `fig04_projection_boxplot`：不同投影的误差箱线图；
5. `fig05_layer_expert_heatmap`：Layer × Expert 误差热力图（四种 4-bit 方法）；
6. `fig06_int4_vs_e2m1_scatter`：INT4 vs E2M1 逐矩阵散点图（含 y=x）；
7. `fig07_weight_feature_correlation` / `fig07b_correlation_bars`：权重特征与
   delta_error 的散点相关性图及各投影相关系数柱状图；
8. `fig08_group_size_ablation`：Group Size 与误差关系图；
9. `fig09_storage_pareto`：理论存储成本与误差 Pareto 对比图；
10. `fig10_oracle_mixed_format`：Oracle Mixed Format 与固定格式对比图。

样本量说明：层/专家/投影汇总中的尾部组合样本量见对应 CSV 的 `count` 列；
箱线图每个投影 n=320；扩展总体 n=960；复现 n=36。对 n=36 的 ablation
尾部分位不作过度解读。

## 10. Limitations

1. **仅权重重构误差**：本次只计算离线 QDQ 权重重构误差，不包含激活量化、
   真实激活下的输出误差、整模型任务准确率、GPU 算子执行性能或端到端推理
   性能；这些结论需要独立实验验证。
2. **抽样有限**：1A 只覆盖 36/30,720 个投影矩阵（0.1172%），1B 覆盖
   960/30,720（3.125%），且 8 个专家为固定编号，不是无偏随机样本；不能推断
   全体专家或实际路由频率下的行为。
3. **独立复现**：未找到原始 `mxqfp4_probe.py` / `mxqfp4-probe-v3.json` /
   `MXQFP4-evidence-v3.zip`。虽然 11 种方法均值与参考差距均小于 0.00005 pp、
   全部额外核对通过，仍可能存在未发现的脚本实现细节差异；没有通过调参拟合。
4. **数值 QDQ 模拟**：没有真实 4-bit 打包、半字节顺序、硬件舍入或 GPU
   Kernel 验证；E4M3 使用 PyTorch `float8_e4m3fn` 及已验证的软件 fallback；
   G16 E2M1/E4M3 只是 NVFP4-like，不是 NVIDIA 官方导出流程。
5. **理论存储**：理论 bits/bytes 未计入 padding、对齐、打包开销、动态缓存、
   运行时 workspace 或 PLE/KV 容量；不等同于实际显存常驻量，也不假设
   Kernvane 支持 G64/G128。
6. **统计口径**：标准差异为总体标准差（ddof=0），分位数为线性插值；
   `zero_ratio` 在 960 个真实矩阵中恒为 0，因此相关系数未定义；块比值排除了
   零分母块（实际数据无全零块）。相关性不代表因果关系，且尾部少数矩阵对
   相关系数影响较大。
7. **模型版本**：本地 index SHA-256 与参考摘要一致，但本次无法直接验证
   ModelScope revision 的全量文件历史；所有实测值均直接读取本地原始 BF16
   权重，未从 INT8/FP8 反量化。
8. **运行环境**：只记录单次 CPU 参考运行耗时，`elapsed_time` 用于相对参考，
   不作为性能 benchmark；绘图依赖隔离安装，不影响推理环境。

## 11. Conclusions

1. 独立实现的 11 种 QDQ 方法在 36 个矩阵上完整复现 Issue #89：所有均值差
   < 0.00005 pp，固定回归样本 `12.076131122%`，大指数块数 `203,946`，
   INT4 胜出 `31/36`，最差矩阵一致，说明公式、拆分和统计口径高度可信。
2. 扩展 960 矩阵结果中，INT8 Row FP32 显著最优（mean 0.9514%）；
   4-bit 方法中 G16 E2M1/E4M3 five 平均最优（8.8134%）且最稳定；
   G32 E4M3 five 下 Signed INT4 平均优于 E2M1（9.1712% vs 9.5526%），
   但尾部更差（worst 12.1987% vs 10.1017%）。
3. Layer 和投影差异存在但幅度小于方法间差异；当前抽样中 Layer 39 较高、
   Down 略低、专家间差异很小；这些是固定抽样观察，不是因果结论。
4. INT4 与 E2M1 的误差差 delta 与块内动态范围、离群点比例和峰度强相关
   （block absmax/mean_abs 特征的 Spearman rho 约 0.99），支持“块内离群点
   和动态范围是 INT4 相对劣势的重要相关因素”的假设，但需要受控实验验证
   因果和可迁移性。
5. Group Size 从 G128 缩小到 G16 可降低误差但增加缩放元数据；全模型
   4-bit 专家权重理论总存储为 15.2345~16.8751 GiB（数据固定 15.0 GiB，
   块缩放 0.2344~1.875 GiB，matrix scale 合计 120 KiB）。
6. Oracle Mixed Format 平均改善有限（0.0262 pp），但通过覆盖 7.4% 的
   矩阵可将最大误差降低 2.0971 pp；这是离线理想参考，不是自动选择策略。

## 12. Next Steps

1. **真实激活回放**：用校准/留出样本比较 QDQ 权重在真实激活下的输出误差，
   区分权重重构误差与输出误差，并覆盖低路由命中专家。
2. **Local Hessian / 输入加权尺度选择**：按 Issue #89 的建议固定候选尺度
   集合，用真实输入加权块误差，比较 MSE 与 Local Hessian 在 Gate/Up/Down
   上的收益与覆盖差异。
3. **全量/分层分层抽样**：扩展到全部 30,720 个矩阵或更大无偏抽样，验证
   Layer 39、L25/E0 等困难位置的普遍性。
4. **自动格式选择**：基于可用权重特征设计 INT4 vs E2M1 的选择规则，在
   留出集上验证是否能在不增加显著复杂度的情况下接近 Oracle 尾部分数。
5. **算子与打包验证**：在 C550 上验证真实 4-bit 打包顺序、E4M3/E8M0 解码、
   G16/G32/G64/G128 的支持情况和算子误差；区分 QDQ 模拟与硬件执行。
6. **端到端质量与性能**：在固定其他模块（KV/PLE/MTP）条件下，单独替换
   专家权重格式，评估任务质量、TTFT/TPOT、吞吐和显存容量，按 W4A16/
   W4A8 等路径分别报告。
7. **统计稳健性**：多随机种子/多次重复测量、置信区间和尾部敏感度分析；
   对相关性结论做分层匹配或受控权重扰动实验。
