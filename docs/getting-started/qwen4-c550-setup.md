# 容器准备与登录（MetaX C550 / 模力方舟）

本页只负责把开发者带到一个可用的 C550 云端终端。**如果你已经有自己的 C550 容器和连接方式（Web 终端、SSH、VS Code Remote 等），可以跳过本页，直接从 [Tutorial 的 Phase 1](./tutorial-qwen4-c550.md#phase-1) 开始。**

返回：[文档总览](./start-here.md) · 动手部署：[Tutorial](./tutorial-qwen4-c550.md)

## 目录

- [1. 选择容器与镜像](#select)
- [2. 设置密码并连接](#connect)
- [3. 确认已经连对](#verify)
- [4. 常见问题](#issues)
- [5. 保存与清理注意事项](#storage)
- [6. 下一步](#next)

<a id="select"></a>
## 1. 选择容器与镜像

以模力方舟为例：在组织工作台打开「算力容器」，已有运行中的实例可以直接复用；新建实例时选择：

| 项目 | 本次选择 |
| --- | --- |
| GPU | 沐曦 MetaX C550，64 GiB × 1 |
| 镜像菜单 | vLLM → 0.30.0 → Python 3.12 → maca 3.9.0.1010 |
| 容器系统 | Ubuntu 24.04.1 LTS，x86_64 |
| 工作目录 | `/data` |

平台镜像菜单可能随版本更新。选择的要点是：**一张 C550 64 GiB、Python 3.12、带 MACA SDK**；镜像里预装的 vLLM 版本不是最终运行版本，后续会在独立 venv 中安装 Kernvane 要求的 PyTorch。

镜像菜单中的 `maca 3.9.0.1010` 是平台镜像标签，容器内 `mx-smi` 实测报告的 `MACA Version` 为 `3.9.0.31`。后续一切版本记录以容器内 `mx-smi` 和 `$MACA_PATH/Version.txt` 的输出为准。

<a id="connect"></a>
## 2. 设置密码并连接

1. 在实例列表找到自己的容器，点击「设置密码」，输入两次新密码并确认。
2. 点击同一行的 SSH 图标，复制平台给出的完整连接命令。每台实例的用户名、地址和端口不同，直接使用自己的完整命令，保留用户名中的 `root+vm-` 部分。
3. 在 **本地 PowerShell**（或任意 SSH 客户端）执行，替换尖括号内容：

```powershell
ssh -p <端口> <完整用户名>@<主机地址>
```

4. 首次连接会显示主机密钥指纹。与平台或管理员提供的指纹核对一致后输入 `yes`。
5. 输入刚设置的密码并按回车；输入密码时屏幕不会显示字符或星号。

看到类似下面的提示符，就进入了远端 Linux Bash：

```text
(base) root@容器名:/data#
```

之后的教程命令除特别说明外，都在这台远端容器的 Bash 中执行。

<a id="verify"></a>
## 3. 确认已经连对

进入容器后，先确认当前用户、目录和 GPU 能看到一张 C550：

```bash
pwd
mx-smi
df -h /data
```

预期至少看到：

```text
/data
Name / GPU-State: MetaX C550 / Available
Attached GPUs: 1
```

后续检查 Python、源码、构建计划等步骤见 [Tutorial Phase 1](./tutorial-qwen4-c550.md#phase-1)。

<a id="issues"></a>
## 4. 常见问题

| 现象 | 处理 |
| --- | --- |
| `Permission denied` | 核对实例、SSH 完整用户名（包含 `root+vm-`）和本次设置的密码 |
| 主机密钥变更或 `bad signature` 警告 | 即使出现欢迎界面，也先请平台确认主机身份和密钥配置，保留原始警告 |
| `mx-smi` 看不到 GPU | 确认登录的是分配到 C550 的实例；不要继续安装软件 |
| 不知道当前在本地还是远端 | PowerShell 提示符通常是 `PS C:\Users\...>`；远端提示符类似 `(base) root@容器名:/data#` |

<a id="storage"></a>
## 5. 保存与清理注意事项

- 只有 `/root` 和 `/data` 是持久化目录；本教程统一把源码、venv、wheel、日志和模型放在 `/data`。
- 实例到期、余额不足或销毁时，持久化目录也可能被清空；重要源码、日志和配置请及时备份。
- 更换镜像后需要重新检查 Python、MACA 和已安装包版本。

<a id="next"></a>
## 6. 下一步

环境和连接准备好后，从 [Tutorial Phase 1](./tutorial-qwen4-c550.md#phase-1) 开始检查设备、获取源码并读取构建计划。
