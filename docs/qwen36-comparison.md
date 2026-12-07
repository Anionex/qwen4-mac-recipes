# Qwen4 与 Qwen3.6 在 M5 Pro 上的同机对照

在 16 核 GPU、48 GB 的 M5 Pro 上，两套服务都使用 DFlash2、128K 上下文和常驻专家。Qwen4 使用日常的 Hybrid OpenUncensored 权重和 2 GiB Engram 缓存。Qwen3.6 使用官方 Splash 1.7.6、UD-Q4_K_M 主权重和 incoai DFlash2，按纯文本模式加载。

| 负载 | 每个模型的请求数 | Qwen4 冷 prefill | Qwen4 decode | Qwen3.6 冷 prefill | Qwen3.6 decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pi CLI，xhigh，日落解释、合并区间、抽球概率 | 6 | 1,329 | 64.3 | 1,911 | 127.7 |
| SPEED-Bench 六道代码，温度 1 | 12 | 1,569 | 91.8 | 1,491 | 101.9 |
| 相同六道代码，贪心 | 6 | 1,760 | 95.8 | 1,840 | 147.8 |

单位均为 tok/s。prefill 取各请求中位数，decode 用总解码 token 除以总解码时间。Pi 每题各测两次，统计新会话的首个请求，配对请求的消息、工具和采样参数一致。代码题开启思考，每次最多输出 1,024 个 token。所有请求的前缀缓存命中均为零。逐次数据还包含 512 至 32,768 token 的四档固定输入。[64 次请求的计时和验证轮数](../evaluations/m5-pro-qwen4-qwen36.csv)
