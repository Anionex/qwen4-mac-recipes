# Qwen4 Hybrid Q4 实验记录

| 问题 | 测到的结果 | 方法与数据 |
| --- | --- | --- |
| 普通版在 WikiText-2 上的困惑度是多少？ | 32 块、32,768 个计分位置的 PPL 为 **6.8856**。BF16 对照待测。 | [分块、指标与复现命令](wikitext2/method.md) |
| DFlash2 为什么越往后越容易漏猜？ | 2,399 轮中，第一个位置的前 16 个候选覆盖实际输出的 88.7%，第七个位置降至 47.1%。 | [逐位置命中与词表分析](draft-diagnostics/analysis.md) |
| 原生 MTP 在长输出上比 DFlash2 快多少？ | 同一代码题的受控对照为 **86.26 对 77.35 tok/s**；采用自动验证行的日常 DFlash2 单次为 84.67 tok/s。 | [交叉顺序和每轮计时](mtp-dflash2/comparison.md) |
| 1M 满窗的内存峰值如何核对？ | 同一时刻的推理与 API 进程合计最高 **33.07 GiB**；末尾 256 个 token 的 decode 为 72.9 tok/s。 | [402 次内存采样](1m-memory/measurements.md) |

在仓库根目录运行 `python3 docs/verify.py` 可用随附数据重算上表。只需要 Python 标准库，不加载模型。

## 同机模型对照

[Qwen4 与 Qwen3.6 的 Pi 和短代码实测](qwen36-comparison.md)，含冷 prefill、decode 和 64 次请求的逐次记录。

## 权重工具

[恢复普通版 Hybrid Q4](restore-standard/usage.md) · 本地普通版完整时直接使用；只剩编辑版时，按 SHA-256 复用相同分片，只下载缺少的原版文件。
