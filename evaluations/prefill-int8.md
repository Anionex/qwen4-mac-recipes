# Qwen4 Hybrid 冷 prefill 实验

测试对象为 Anionex Hybrid Q4 MLX 的 1.3 MB 编辑版。每项实验都使用 INT8 KV。BF16 和 auto 指激活策略，权重均按文件保存的格式加载。实验期间未更换 Pi/DSH 的持久配置。

## 实测结果

最后一批先运行同配置 A/A，再正反序比较默认 BF16 激活与混合专家补丁（auto 激活）。下表为两次独立启动的几何平均吞吐；括号中列出两个配对的提升。

| 冷输入 | BF16 激活 | 混合专家 | prefill 吞吐提升 |
|---|---:|---:|---:|
| 4,096 token | 1,691 tok/s | 2,044 tok/s | +20.8%（+23.6%、+18.2%） |
| 12,288 token | 1,561 tok/s | 1,854 tok/s | +18.8%（+19.1%、+18.5%） |

同批 A/A 的吞吐差分别为 +4.1% 和 +1.6%。另一个批次固定双方都用 auto 激活，只切换混合专家实现，4K 的两个配对为 +22.2%、+15.7%，12K 为 +12.3%、+11.7%。单独打开原生 auto 没有观察到收益。补丁在 2,048 行 prefill 上实际创建了混合专家 INT8 计算图，服务报告的 prefill 共享内存预算增加 63 MiB。4,096 token 的 prefill 平均从约 2.42 秒降至 2.00 秒，12,288 token 从约 7.87 秒降至 6.63 秒。此处时间按表中吞吐换算。

精度方面，以同权重 BF16 激活为参照，混合专家的平均 KL 为 0.00945 nats，51 个位置的首选 token 有 49 个一致；原生 auto 为 0.01300 nats，49/51 一致。这三个连续窗口只用于数值抽查。未评测完整语料 PPL、128K 满窗速度或长输出 decode。另用 Splash 的专家数值测试覆盖 AF4/AF5 路由专家与 AF8 共享专家，分别在 263、33、16、1 行输入下通过参考值检查。

[统计与分窗口 KL](prefill-int8-results.json)。本地 `output/prefill-int8/` 保留逐请求 JSON、启动日志及 logits。

## 两条候选路径

- Splash 1.7.7 在 Qwen4 上默认使用 BF16 激活。显式设置 `--activations auto` 允许 M5 在符合形状和格式条件的投影上做 INT8 乘法。其[原生 MoE 选择逻辑](https://github.com/incoai/splash/blob/26e237fdc067d1f0622bba42a063835ef9656b2f/runtime/ops/KernelSelection.cpp#L440-L452)要求同一投影的路由和共享专家格式相同。Hybrid 的路由 gate/up 为 4 位、down 为 5 位，共享专家为 8 位，均为 G64。上游的[ANE FFN 路径](https://github.com/incoai/splash/blob/26e237fdc067d1f0622bba42a063835ef9656b2f/runtime/engine/AneFfnStartup.cpp#L45-L50)要求各层 FFN 都是 dense。
- [MoMetal 的 Qwen4 实现](https://github.com/tinjakr/mometal/blob/473ff6ea5cc23b1dc1d271046a727d91430ca9c5/src/models/qwen4/qwen4.mm#L4282-L4292)在三个 prompt 分块之间交错运行 GPU 与 ANE。注意力或 GDN 的输入投影、输出投影及共享专家可进入[各层的 CoreML 模型](https://github.com/tinjakr/mometal/blob/473ff6ea5cc23b1dc1d271046a727d91430ca9c5/src/ane/ane_builder.mm#L3335-L3385)。GPU 负责路由专家和依赖前序状态的计算，GPU/ANE 之间使用共享缓冲区和事件。这是另一条执行路径。本实验未移植或计时其 ANE 路径。

## 实验条件

48 GB M5 Pro，16 核 GPU，Splash 1.7.7 加项目 NVFP4 补丁，实际 KV 为 INT8，ANE 关闭。上下文 131,072，1 路，专家常驻，2 GiB Engram 缓存。选择同一个 32,768-token 夹具的前 4,096 和 12,288 个 ID。每次都使用新的前缀缓存盐，检查缓存命中为零。模型、文件页和 Engram 可以是热的。每次固定生成 16 个 token，贪心，固定种子，`--verify-rows all`。测速值为输入 token 数除以服务端的 `prompt_ms`；输出时间不计入。每次启动后，每种长度先预热一次，再测两次，取用时中位数。

第一批次顺序为 BF16/BF16、BF16/auto、auto/BF16。第二批次使用同一模型比较原生 auto 与混合专家补丁，两者均显式使用 auto。不同启动的点估计按相邻配对分析，两个长度分别报告。工作站有其他进程，未锁 GPU 频率。第一批次部分采样期间还在编译实验代码，所以不能用这一批次单独判定小幅差异。

## 复现

使用 `SPLASH_ACTIVATIONS=bf16` 或 `SPLASH_ACTIVATIONS=auto` 启动时可明确选择激活策略。不设置这个变量会保留模型原来的默认策略。复用 README 中的固定工作量命令，将 `--output-tokens` 设为 16、`--warmups` 设为 1、`--repeats` 设为 2。

混合专家实验使用 [Splash 1.7.7 补丁](../mixed-prefill/splash-1.7.7.patch)。可在独立的上游 1.7.7 checkout 中 `git apply`，再用上游 `make build/splash` 连同 Metal 库一起构建。保留现有引擎与模型的默认设置。仅复用未修改的上游 metallib 会缺少新增的六个专家内核。本机使用 Metal.framework 编译相同的 MSL，把六个内核载入隔离测试构建，其余内核来自官方 metallib。


在已安装 Metal Toolchain 的 Mac 上，可以用上游已有的服务入口复现候选构建。两组传入同一个已准备好的 Splash 模型目录，使用各自 checkout 的 Python 服务代码、二进制及 Metal 库。

```sh
# 在独立的 Splash 1.7.7 checkout 内执行。PYTHON 指向已装 Splash 依赖的解释器。
"$PYTHON" -m server.server "$BUNDLE" --binary "$PWD/build/splash" \
  --host 127.0.0.1 --port 18000 --model local/Qwen4-35B-A3B-Hybrid-MLX \
  --kv-format int8 --activations auto --max-context 131072 --expert-memory off \
  --ple-memory 2G --max-concurrent-requests 1 --verify-rows all --disable-ane \
  --idle-release off --max-cache-disk 0 --max-cache-disk-writes 0 --no-webui
```

速度实验与精度实验分开运行。精度检查用上游 `teacher-logits`，传入 WikiText-2 raw test 的相同 token ID，在三个前缀（1,024、4,096、12,288 token）之后分别读取 17 行全词表 logits。各次都指定 INT8 KV、FP32 循环状态、原权重和 2 GiB Engram。参考分布是同一量化 Hybrid 权重使用 BF16 **激活**时的结果。用仓库脚本比较已导出的窗口：

```sh
python evaluations/prefill_logits.py dumps/bf16 dumps/mixed \
  --ends 1040 4112 12304 --rows 17 --vocab 248320
```
