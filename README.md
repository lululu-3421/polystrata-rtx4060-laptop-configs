# PolyStrata Qwen4-35B-A3B Unbound — RTX 4060 Laptop 8GB 配置分享

## 1. 本机运行模式与硬件配置（先看这里）

**混合模式（Hybrid Graphics / Optimus）**：本机由核显 **AMD Radeon 780M** 驱动内屏（2560×1600），**NVIDIA RTX 4060 Laptop 独显不驱动显示**（`display_active = Disabled`）。

因此 PolyStrata 可以安全使用 `--vram-physical`，按物理空闲显存（而不是 Windows DXGI 预算）来分配专家缓存，绕过 Windows 在 8 GB 卡上预留的约 1 GB 显存，把更多显存留给 MoE 专家缓存。实测 VRAM 中的专家数从 **3830 → 4435**。

> 如果您的机器是独显直连、或独显正在驱动内屏，请不要直接照搬 `--vram-physical`，先确认 dGPU 不驱动显示，否则可能和桌面/其他程序抢显存。

### 电脑配置

| 项目 | 参数 |
|---|---|
| 机型 | COLORFIRE MEOW R16 24 |
| CPU | AMD Ryzen 7 8845HS（8 核 / 16 线程） |
| 核显 | AMD Radeon 780M Graphics（驱动内屏 2560×1600） |
| 独显 | NVIDIA GeForce RTX 4060 Laptop GPU（8 GB） |
| 内存 | 31.3 GB（32 GB） |
| 系统 | Windows 11 专业版 10.0.28000（Build 28000） |
| BIOS | INSYDE Corp. 1.07.04COLO1b |
| NVIDIA 驱动 | 610.88 |
| VBIOS | 95.07.41.00.bf |

### RTX 4060 Laptop 详细参数

- **显存**：8188 MiB（8 GB GDDR6），**原厂频率，未超频**（nvidia-smi 最大显存频率 8001 MHz）
- **核心**：**2550 MHz @ 925 mV（已降压 / undervolt）**
- **PCIe**：4.0 x8（最大）
- **显示输出**：`display_active = Disabled`（独显不驱动内屏，由 AMD 780M 核显输出）
- **Power Limit**：nvidia-smi 报告为 N/A
- **混合模式用途**：减少 dGPU 显示占用，尽量把 8 GB 显存留给专家缓存

## 2. 三个配置

| 配置 | 配置文件 | 启动脚本 | 关键参数 |
|---|---|---|---|
| 原版（基线） | `configs/strata-qwen4-unbound-iq3xxs-tuned.json` | `scripts/start-polystrata-unbound-iq3xxs-200k-tuned.bat` | 原 tuned 参数 |
| 均衡优化 | `configs/strata-qwen4-unbound-iq3xxs-4060.json` | `scripts/start-polystrata-unbound-iq3xxs-200k-4060.bat` | 原版 + `--vram-physical --tail-skip 2` |
| 激进优化 | `configs/strata-qwen4-unbound-iq3xxs-4060-aggressive.json` | `scripts/start-polystrata-unbound-iq3xxs-200k-4060-aggressive.bat` | 均衡 + `--tail-skip 1 --defer-rank 0 --prefill-cache-bias 2.0 --prefill-cache-bias-max 0 --prefill-prefetch --prefill-skip-weight 0.05 --lookup 1` |

### 实测速度（RTX 4060 Laptop 8GB，输出 256 tokens，多轮中位数）

| 配置 | 短对话 decode | 长 prompt decode | 短 prompt 读取 | 专家缓存命中率 | VRAM 专家数 |
|---|---:|---:|---:|---:|---:|
| 原版（基线） | 68.3 tok/s | 72.7 tok/s | ~115 tok/s | 71% | 3825 |
| 均衡优化 | 82.3 tok/s | 83.0 tok/s（8K prompt 约 87.7） | ~125–135 tok/s | 94% | 4437 |
| 激进优化 | 84.5 tok/s | 88.2 tok/s | ~160 tok/s | 95% | 4435 |

> 速度受温度、后台程序、自适应专家缓存影响会有波动，以上为同机对比参考。

## 3. PLE 设置（三个配置都保留）

所有配置都保留：

- `--ple-direct`
- `--ple-gguf D:\AI\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf`
- 环境变量 `STRATA_QWEN4_PLE_AHEAD=1`

PLE n-gram 表通过 **Direct row reader 从磁盘直接读取**，不映射进主机内存、也不加载进显存。不要改成 `--ple-mmap`、`STRATA_PLE_DIRECT=0` 或 `STRATA_PLE_COMPACT`。

## 4. 使用方法

1. 准备模型文件：Qwen4-35B-A3B Unbound RCO-IQ3_XXS 两分片、DFlash2 drafter、`draft_vocab.bin`、tokenizer、expert profile。
2. 把配置文件里的 `D:\AI\...` 绝对路径改成你自己的路径（模型、PLE GGUF、drafter、vocab、tokenizer、profile、exe、cwd、log）。
3. 启动对应 `.bat`，默认监听 `http://127.0.0.1:8080/`，停止用 `scripts/stop-polystrata.bat`。
4. 复测脚本：`tools/bench-4060-tune.py`（需要放在项目根目录，或按脚本内 `ROOT` 调整路径）。

### 质量提示

- **均衡优化**的 `--tail-skip 2` 会跳过部分冷专家，回答会变化，但幅度较小。
- **激进优化**的 `--tail-skip 1`、`--defer-rank 0`、`--prefill-skip-weight 0.05` 属于近似加速，会明显改变回答；`--defer-rank 0` 在低显存覆盖率下可能影响严格 JSON / 工具调用格式。
- 需要最高质量/严格格式时使用原版或均衡优化；追求速度用激进优化。

## 5. 仓库不包含的内容

- 不含模型权重、PLE GGUF、drafter 文件
- 不含日志、API key、GitHub token、浏览器/登录凭据
- 不含 expert profile、tokenizer、用户会话或任何隐私文件
- 仅包含三份配置、启动脚本、停止脚本、测试脚本和本 README
