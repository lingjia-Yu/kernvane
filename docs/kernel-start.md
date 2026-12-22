# 算子开发者 · 跟踪一个 Qwen4 算子

[返回角色导航](../README.md) · [贡献流程](../CONTRIBUTING.md) · [C550 安全指南](developing/metax_c550_kernel_safety.md)

**第一个任务** · 找出 QSA Prefill 在什么条件下走原生算子，什么条件下回退。阅读源码无需显卡，也无需下载模型。

## 从一次调用找到三处证据

在仓库根目录运行。先从 Python 调用点往下读，再回到测试检查边界。

```bash
git grep -n 'is_c550_qsa_prefill_ops_enabled' -- engine/vllm vllm_metax
git grep -n 'TORCH_CHECK' -- vllm_metax/ops/csrc/c550_qsa_prefill_ops.cu
git grep -n 'def test_' -- tests/test_c550_qwen4_ops.py
```

| 位置 | 阅读时要回答的问题 |
| --- | --- |
| [Python 分发](../vllm_metax/ops/c550_qwen4_ops.py) | 开关默认值是什么？缺少已编译符号时怎么办？ |
| [原生实现](../vllm_metax/ops/csrc/c550_qsa_prefill_ops.cu) | 哪些形状、数据类型或内存布局受到限制？ |
| [测试](../tests/test_c550_qwen4_ops.py) | 哪些用例检查输入限制，哪些真正比较了设备输出？ |

选一个限制，写下一个满足条件的输入和一个只改变该条件的输入。对照调用点判断后者会回退还是报错，给出代码位置。

## 运行第一项检查

在有匹配 MetaX Torch、项目依赖和 pytest 的环境执行以下源码检查。

```bash
python -m pytest -q tests/test_c550_qwen4_ops.py::test_csrc_layout_dead_code_pruned_and_no_private_paths
```

通过只说明源码布局等检查成功。修改原生实现后，按[构建指南](developing/kernvane_stack.md)使用 source provider，在已分配设备上运行整个测试文件，确认相关精度用例确实执行。记录跳过原因、参考结果和误差，再按[优化指南](developing/metax_c550_optimization_guide.md)测量耗时。

> 给 Agent 的只读任务  
> “为 QSA Prefill 找一条从 Python 到原生实现的调用链，逐项列出开关、输入限制、回退行为和对应测试。标明文件和函数，缺少证据的地方留空。”
