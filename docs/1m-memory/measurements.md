# 1M 满窗请求的内存采样

[原实验的机器配置、启动命令和测量口径](../../evaluations/1m-context.md)。本页附上同一次请求的采样数据，无需再加载模型即可核算报告数字。

- [请求计时与 token 数](timing.json)。前缀缓存零命中，输入 1,048,320 token，随后生成 256 token。Prefill 为 1,302.4 tok/s，decode 按首个 token 之后的 255 个间隔除以 3.498383 秒，为 72.9 tok/s。
- [进程内存与 KV 池](samples.csv)。约每两秒采样，共 402 行。`worker_bytes` 和 `frontend_bytes` 分别是推理进程和 API 进程的 physical footprint。先逐行相加，再取最大值并除以 2³⁰，得到 **33.07 GiB**。引擎和 KV 分配已包含在进程占用中，不能重复相加。
- [Prefill 进度](prefill-progress.csv)。40 行较低频采样记录已处理 token 数和当时的推理进程占用。最终输入长度和吞吐取自请求计时。

402 次采样中有 2 次内存压力为 warning。本次使用重复文本测量内存与吞吐，没有评估长上下文检索质量。
