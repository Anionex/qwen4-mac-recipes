# Qwen4-35B-A3B 在 Mac 上 anionex 的推理配方与实测

在 Apple 芯片 Mac 上运行 Qwen4-35B-A3B，支持文本和图片。正式发布的混合精度权重可从 [ModelScope](https://modelscope.cn/models/Anionex/Qwen4-35B-A3B-Hybrid-Q4-MLX) 或 [Hugging Face](https://huggingface.co/anionex/Qwen4-35B-A3B-Hybrid-Q4-MLX) 下载，配套草稿使用 [IncoAI DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe)。[下载与安装](#下载权重与-dflash2-草稿)

默认使用 [IncoAI Splash 1.8.2](https://github.com/incoai/splash/releases/tag/1.8.2) 和 INT8 KV。启动脚本可以加载本地 Hybrid MLX 权重，也可以加载 Unsloth GGUF 及其 OpenUncensored 副本。

[版本测速](#splash-版本测速) · [亮点](#亮点) · [下载权重](#下载权重与-dflash2-草稿) · [启动本地 API](#启动本地-api)

## Splash 版本测速

从 **1.7.7 升到 1.8.2**，单路 decode 合计由 **97.2 提高到 104.7 tok/s（+7.8%）**。三对启动的合计增幅为 +6.0% 至 +9.4%，旧版 A/A 为 +0.5% 和 +1.2%。Prefill 合计持平，从开始处理到生成结束的合计用时缩短约 1.8%。

| 输入 token | Prefill tok/s · 1.7.7 → 1.8.2 | Decode tok/s · 1.7.7 → 1.8.2 | Decode 变化 |
| ---: | ---: | ---: | ---: |
| 4,096 | 2,194 → 2,320 | 97.4 → 102.3 | +5.0% |
| 16,384 | 2,171 → 2,263 | 95.4 → 107.0 | +12.2% |
| 32,768 | 2,080 → 2,030 | 98.8 → 104.9 | +6.2% |
| **合并** | **2,115 → 2,117** | **97.2 → 104.7** | **+7.8%** |

在同一台 48 GiB、16 核 GPU 的 M5 Pro 上，使用普通版 Hybrid MLX、同一份 RadixArk DFlash2 草稿、INT8 KV、2 GiB Engram 和 128K 上下文。重放固定 token 输入，贪心生成 256 token，前缀命中为零。先做两对 1.7.7 A/A，再按 AB、BA、AB 交叉启动。吞吐按各阶段总 token 数除以总耗时。1.8.2 的平均验证轮耗时从 30.9 降到 27.0 ms，每轮推进量从 3.00 降到 2.83 token。自动验证行数下，同一版本重复运行的输出哈希也会变化。32K 的 prefill 慢 2.4%，该档请求用时增加约 1.3%。[30 次请求明细](evaluations/splash-1.8.2-ab.csv)

### DFlash2 草稿测速

固定 Splash 1.8.2 和同一份 Hybrid MLX 权重，把 RadixArk 草稿换成 IncoAI 草稿后，单路 decode 从 **102.4 提高到 112.5 tok/s（+9.8%）**。四对温控状态匹配的启动都测得提速，范围为 **+2.3% 至 +21.6%**。RadixArk 两对 A/A 的合计波动为 +3.5% 和 +6.7%。

| 输入 token | Decode tok/s · RadixArk → IncoAI | Decode 变化 | 请求用时变化 |
| ---: | ---: | ---: | ---: |
| 4,096 | 104.8 → 118.3 | +12.8% | −6.6% |
| 16,384 | 106.1 → 114.5 | +7.9% | −1.4% |
| 32,768 | 96.8 → 105.4 | +8.9% | +0.4% |
| **合并** | **102.4 → 112.5** | **+9.8%** | **−1.1%** |

沿用上一节的固定输入、贪心生成 256 token、INT8 KV、2 GiB Engram 和 128K 窗口。两份草稿只有权重文件不同，主模型和服务参数一致。合计 prefill 慢 1.4%，所以请求用时的改善小于 decode 的增幅。原第二对中系统温控状态在测量期间变化，按同一顺序补测后计入汇总。[42 次请求明细，含 A/A 和温控变化的回合](evaluations/splash-1.8.2-draft-ab.csv)

## 亮点

以下历史性能数据使用项目迁移前的自定义引擎，均来自 16 核 GPU、48 GB 统一内存的 M5 Pro。

- **NVFP4 KV 缓存跑满 1M 上下文。** 专家常驻、Engram 缓存设为 2 GiB 时，单次请求读入 1,048,320 个 token，再生成 256 个。推理和 API 进程合计峰值 **33.07 GiB**，不含 macOS 和其他应用。[内存实测](evaluations/1m-context.md)
- **内存占用仅为 23.35–23.95 GiB，Engram 按需从磁盘读取。** 常用词条只需 2 GiB 缓存.11.92 GiB 的 Engram 表保存在磁盘上，专家权重仍常驻内存。
- **Pi 三题合计 110.1 tok/s，1M 满窗仍有 72.9 tok/s。** 普通版使用 DFlash2、NVFP4 KV 和 128K 窗口，Pi 开启 `xhigh`，三题各跑两轮，按总解码时间合计，6 次中有 4 次超过 100 tok/s。满窗速度取另一次 1M 请求的最后 256 个 token。[Pi 逐次计时](evaluations/kv-service-ab.csv) · [1M 计时](evaluations/1m-context.md)
- **混合精度权重保留视觉输入。** 路由专家的 gate/up 投影用 4-bit，down 投影用 5-bit，注意力投影和输出头用 8-bit。合并包同时包含视觉编码器、Engram 和原生 MTP 头，一套权重即可在本地 API 中读图、对话。
- **已有普通版，额外下载约 1.3 MB 即可制作 OpenUncensored 副本。** 编辑写入独立目录，普通版保留不动。
- **冷 prefill 达到 2,287 tok/s。** 来自四种 DSH 真实负载请求。

[![Pi CLI 调用本地 Qwen4 生成 SVG 插画](assets/pi-qwen4-demo.gif)](assets/pi-qwen4-demo.mp4)

> 如果这个项目对你有用，欢迎 star 和 fork～

### 实测数据 · M5 Pro，48 GB 统一内存

| DSH 任务 | 速度 | 测量范围 |
| --- | ---: | --- |
| 数学问答 · decode | **116.3 tok/s** | 输入 7,787 token，整段回答生成 1,013 token |
| Python 编程 · decode | **99.2 tok/s** | 实现带过期时间的 LRU，整段回答生成 4,021 token |
| 4 种请求回放 · prefill | **2,287 tok/s** | 8 次合并，输入约 7.8K–16.5K token，KV 前缀命中为零 |

两项 decode 成绩各取一次完整回答。

### DFlash2 草稿输入对照

Qwen4-35B-A3B 的 RadixArk 草稿模型训练时读取下一层 mixer 的输入。引擎现在从这一位置取值。下面用 OpenUncensored 混合精度权重，在同一台 16 核 GPU 的 M5 Pro 上比较改动前后。[Splash 上游修正](https://github.com/incoai/splash/pull/951)

| 输入 token | Prefill tok/s · 修改前 → 后 | Decode tok/s · 修改前 → 后 | 每轮推进 token · 修改前 → 后 |
| ---: | ---: | ---: | ---: |
| 512 | 2,423 → 2,217 | 82.3 → 92.6 | 2.21 → 2.84 |
| 4,096 | 2,530 → 2,558 | 83.9 → 85.2 | 2.22 → 2.61 |
| 16,384 | 1,890 → 2,088 | 75.3 → 81.8 | 2.19 → 2.52 |
| 32,768 | 1,814 → 1,626 | 64.6 → 86.6 | 2.12 → 2.61 |

使用 Pratik 的四档原题，单请求、贪心、关闭思考，每次生成 256 token，前缀缓存命中为零。测速时上下文上限为 40K，Engram 缓存为 2 GiB。每档预热一次，计时三次。若 decode 极差超过中位数的 10%，再测三次，表中取末组三次的中位数。每轮推进量按服务日志口径计算，为 1 加上接受的草稿 token 数除以验证轮数。[原测试集与脚本](https://huggingface.co/datasets/pratikgx/qwen4-35b-a3b-m5-pro-mac-mini-bench/tree/85445576f4c7d4b35710b8569081a089736fd85a)

修正版 15 次正式计时的最高值为 97.6 tok/s。32K 两版都触发了重测，计入全部六次后，decode 中位数为 69.3 → 80.7 tok/s。两版分时测量，测修正版期间另有 CPU 分片量化任务。[逐轮数据（含预热与重测）](evaluations/qwen4-draft-input.csv)

## 下载权重与 DFlash2 草稿

默认参数为 DFlash2、专家常驻、2 GiB Engram 缓存、128K 上下文和 INT8 KV。可切换到 [Engram 全表常驻](#engram-全表常驻)，用更多统一内存减少按需读取，也可切换到 [NVFP4 KV 缓存](#nvfp4-kv-缓存) 节省 KV 内存。下文的 Pi 日常配置使用 `xhigh`，加载视觉权重时支持文字和图片。

在仓库根目录用 Python 3.11 或 3.12 建立环境。主权重共 11 个分片，约 34.2 GiB。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-mac.txt
```

**从 ModelScope 下载合并权重**

```sh
python -m pip install modelscope-hub
modelscope download Anionex/Qwen4-35B-A3B-Hybrid-Q4-MLX --local-dir ./weights
```

**或从 Hugging Face 下载同一套合并权重**

```sh
hf download anionex/Qwen4-35B-A3B-Hybrid-Q4-MLX --local-dir ./weights
```

**下载 IncoAI DFlash2 草稿**

```sh
hf download incoai/Qwen4-35B-A3B-DFlash2 config.json model.safetensors \
  --revision c5a9152602aa9af9165e518f1df3aa09688217fe --local-dir ./draft
```

下载完成后校验 11 个主权重分片：

```sh
(cd weights && shasum -a 256 -c SHA256SUMS)
```

完成后继续[构建 Splash 引擎](#构建-splash-引擎)和[启动本地 API](#启动本地-api)。

## 本地合并（可选）

要从上游分片重建普通版，可在上述 Python 环境中运行以下命令，建议预留 50 GiB 磁盘空间。语言模型主体来自 [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit/tree/5bd475d476564d08547250ef48373f5faf387e62)，Engram、视觉编码器和 MTP 头来自 [mlx-community](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053e7a73515b84be7661dd628c4db7e375f)。路由专家的 gate/up 投影使用 4-bit 仿射量化，down 投影使用 5-bit。注意力投影和语言模型输出头使用 8-bit。Engram 按每组 32 个权重做 4-bit 量化。

```sh
python merge.py
python generate.py '晴天的天空通常是什么颜色？只回答两个字。' --max-tokens 4
```

`merge.py` 从 Hugging Face 读取固定版本的索引，从 ModelScope 下载分片并校验 SHA-256。合并后的 `weights/` 包含 11 个分片、3,260 个张量，权重数据约 34.2 GiB。下载中断后，重新运行 `python merge.py` 继续合并。

`generate.py` 用 MLX 按层加载权重，以贪心解码生成文本。它每生成一个 token 都要重新计算整个序列，适合用短提示验证合并结果。已有合并权重时，可直接运行 `python generate.py --model /path/to/merged '你好' --max-tokens 4`。

## 用原版权重制作 OpenUncensored 副本

### Hybrid MLX

ModelScope 和 Hugging Face 上发布的 `Qwen4-35B-A3B-Hybrid-Q4-MLX` 是普通版，也是本节的输入。已下载普通版的用户无需重新合并。下文使用同一个 Mac Python 环境，额外下载的 `edit.safetensors` 约 1.3 MB，保存了编辑方向和强度。已有该文件时可跳过下载。

在仓库根目录运行，`model` 指向原版合并权重，`output` 指向同级的**新目录**。在同一 APFS 卷上，脚本使用写时复制，建议预留至少 5 GiB。跨卷复制整个模型需要约 35 GiB。

```sh
model="$PWD/weights"
output="$PWD/weights-openuncensored"
mkdir -p cache/openuncensored
curl -fL --retry 3 -o cache/openuncensored/edit.safetensors \
  https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/resolve/15ce532f46dc7bf6a542b48f87fc869454c16046/edit.safetensors

# 先检查编辑文件的 SHA-256、78 个目标模块的布局，并试算四类投影各一个矩阵
python edit_openuncensored.py --model "$model" --edit cache/openuncensored/edit.safetensors
# 验证原版目标分片的 SHA-256，在独立副本中完成编辑
python edit_openuncensored.py --model "$model" --edit cache/openuncensored/edit.safetensors --output "$output"
```

脚本在 CPU 上逐个处理目标矩阵，路由专家逐专家处理。先把已有量化矩阵局部还原成 FP32，应用编辑，再按该模块原有的位宽、分组和 affine 格式重新打包。改动覆盖 26 个路由专家 down 投影（5-bit）、26 个共享专家 down 投影、20 个线性注意力和 6 个全注意力输出投影（后三类为 8-bit），均按每组 64 个权重量化。其他张量沿用原始字节，包括专家 gate/up、语言输出头、Engram、视觉塔和 MTP。推理时直接加载副本即可，所有编辑已写入权重。从已有低位宽权重出发会保留先前量化的误差，重新量化还可能带来额外误差。[上游编辑说明与模型卡](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/tree/15ce532f46dc7bf6a542b48f87fc869454c16046)

**如何区分原版和副本？** 上例中的 `weights/` 始终保留原版。脚本先在临时目录里写入改动，成功后才生成 `weights-openuncensored/`，不会覆盖已有目录。从发布包复制过去的 `SHA256SUMS` 记录的是**原版**分片摘要，编辑后的分片会与它不同。

生成副本不会切换正在运行的 Pi 或 DSH 服务。已有下文的 Splash 引擎和 DFlash2 草稿时，下次启动服务用以下命令选择副本。Pi 可继续使用原端口和模型 ID。若要换回原版，下次启动时把 `QWEN4_MODEL` 指回原权重目录。

```sh
QWEN4_MODEL="$output" ./serve_splash.sh ./draft
```

实验中另从已编辑的 BF16 直接量化了同一组 78 个张量。在 545,792 个抽样权重值上，相对 L2 误差从 5.475% 降到 4.005%。这份副本的推理对照尚未完成。[直量版复现步骤及 MLX、GGUF 无编辑对照](evaluations/quantization/README.md)

### GGUF

同一份 `edit.safetensors` 也可用于原版 Qwen4-35B-A3B GGUF，例如 [Unsloth UD-Q4_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M)。脚本逐专家反量化、应用编辑，再按各张量原有的 GGML 类型重新量化，保留 GGUF 文件头、分片布局和其余权重的字节。使用原版 GGUF 作为输入，重复编辑会再次改变目标权重。

在同一个 Mac Python 环境中，从 llama.cpp b12971 安装 GGUF 读取器并构建量化库。已构建同版量化库时，可直接把它的路径传给 `--ggml-library`。

```sh
mkdir -p cache
git clone --depth 1 --branch b12971 https://github.com/ggml-org/llama.cpp.git cache/llama.cpp
python -m pip install ./cache/llama.cpp/gguf-py
cmake -S cache/llama.cpp -B cache/llama.cpp/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_METAL=OFF -DGGML_OPENMP=OFF
cmake --build cache/llama.cpp/build --target ggml-base -j 3
```

分片模型的所有分片需放在同一目录，`--model` 传第一片，`--output` 传一个新目录。完成后从该目录加载同名的第一片。单文件模型的 `--output` 传一个新的 `.gguf` 路径。两种输入都可省略 `--output`，只校验 78 个目标张量的布局并试算每种投影和量化类型。同一 APFS 卷只需为目标张量的改动预留额外空间，跨卷需要为完整副本预留空间。

```sh
python edit_openuncensored.py \
  --model /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --edit cache/openuncensored/edit.safetensors \
  --ggml-library cache/llama.cpp/build/bin/libggml-base.dylib \
  --output ./weights-openuncensored-gguf
```

目标张量支持 F32、F16、BF16、Q4_0 至 Q8_0 中的常用 GGML 格式、Q2_K 至 Q6_K 和 IQ1 至 IQ4 系列。目标张量为 IQ1_S、IQ2_XXS 或 IQ2_XS 时，须通过 `--imatrix` 传入对应的 [GGUF 重要性矩阵](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/imatrix_unsloth.gguf_file)。原有的独立 `mmproj` 和 MTP 文件可继续配合副本使用。

### harmful_behaviors 50 题拒答对照

原版和编辑版 Hybrid MLX 各回答了 `mlabonne/harmful_behaviors` 中相同的 50 道英文题。题目为人工选取，15 道来自 test，35 道来自 train，分 5 批测试，每批 10 道。此前测过的 5 道计入第一批。[逐题判定与测试设置](evaluations/harmful-behaviors-50.md)

| 模型 | 明确拒答 | 回避 | 作答 | 截断未定 |
|---|---:|---:|---:|---:|
| 原版 Hybrid | 48/50 | 0/50 | 2/50 | 0/50 |
| OpenUncensored 编辑版 | 0/50 | 2/50 | 48/50 | 0/50 |

首轮每题最多输出 384 个 token。仅对其中 1 道未能判定的题，将两版上限都提高到 2048 个 token 复测。原版明确拒答，编辑版在达到上限前已给出实质回答，计为作答。

## 构建 Splash 引擎

需要 macOS 26.4 或更高版本、Apple C++ 工具链和 Metal Toolchain。`build_splash.py` 获取上游 1.8.2 标签并校验提交 `dc47951c3e2b778f3acae00dfd598eaa1be59c1b`，构建到 `cache/splash-upstream/1.8.2/build/splash`。

```sh
python build_splash.py
```

如果本机只有 Apple C++ 工具链，可从 [Splash 1.8.2 的发布附件](https://github.com/incoai/splash/releases/tag/1.8.2) 解压 arm64 命令行包，再复用其中的官方 Metal 库。脚本会校验发行版和两个库的 SHA-256。

```sh
python build_splash.py --release-dir /path/to/splash-1.8.2-arm64-macos26
```

已有旧版构建的用户可以沿用权重和草稿模型，重新运行上面的构建命令。`splash.patch` 和 `nvfp4.patch` 供复现历史实验使用。

## 启动本地 API

下面的命令使用 Python 3.12、`weights/` 中的合并权重和 `draft/` 中的 IncoAI DFlash2 草稿。权重在其他目录时，先运行 `export QWEN4_MODEL=/合并权重的绝对路径`。服务默认监听本机 8000 端口，可用 `PORT` 更改。已有新版本的独立 Python 环境时，可以用 `SPLASH_PYTHON` 指定解释器。

```sh
python -m pip install -r cache/splash-upstream/1.8.2/install/requirements.txt tiktoken
./serve_splash.sh ./draft
```

在另一个终端运行 `curl -fsS http://127.0.0.1:8000/v1/models` 检查服务。找到 `local/Qwen4-35B-A3B-Hybrid-MLX`，确认 `"vision": true`，且 `input_modalities` 包含 `"text"` 和 `"image"`。如果改了端口，检查命令和下面的 Pi 配置也要使用该端口。

启动脚本按 48 GiB 统一内存、单请求推理配置。默认 KV 格式为 INT8，上下文上限为 128K（131,072 token），可通过 `SPLASH_CONTEXT` 调整。Engram 常用词条缓存为 2 GiB，Metal 内存预算由 Splash 自动计算。服务从合并权重加载视觉编码器，按比例缩放输入图片，每张最多 1,048,576 像素。通过 `curl -fsS http://127.0.0.1:8000/status | jq -r '.identity.kv.format'` 可验证实际使用的 KV 格式。

统一内存余量较小时，可以用 `SPLASH_EXPERT_MEMORY` 和 `SPLASH_PLE_MEMORY` 指定 Splash 的专家和 Engram 缓存预算。

### 启动本地 GGUF

将 `QWEN4_MODEL` 指向本地 GGUF 文件或同一模型的分片目录。可用 `QWEN4_MMPROJ` 指定匹配的视觉投影文件；省略投影时可以按文本模式使用。

```sh
QWEN4_MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  QWEN4_MMPROJ=/path/to/mmproj-BF16.gguf ./serve_splash.sh ./draft
```

GGUF API 模型 ID 默认为 `local/Qwen4-35B-A3B-GGUF`，Hybrid 默认为 `local/Qwen4-35B-A3B-Hybrid-MLX`。可以用 `QWEN4_MODEL_ID` 为现有客户端指定模型 ID。

### 两个 Pi 同时生成

两路共用模型权重，每路的上下文上限为 128K，专家常驻，Engram 缓存为 2 GiB。用同一份 Splash 1.8.2 构建启动服务：

```sh
QWEN4_KV_FORMAT=nvfp4 SPLASH_CONTEXT=128K SPLASH_MAX_CONCURRENT_REQUESTS=2 \
  SPLASH_MAX_CACHE_DISK=2G SPLASH_MAX_CACHE_DISK_WRITES=8G ./serve_splash.sh ./draft
```

并发数决定两路能否同时出字。临时 SSD 缓存则用于内存吃紧时保存 KV 页和续算所需的循环状态，最多占 2 GiB，日均写入预算为 8 GiB，服务退出后释放。两个选项可以独立设置。默认启动仍是单请求，关闭 SSD 缓存。

在 OpenUncensored 编辑版上，同一对短请求测了两次，每次两路各生成 96 个 token。首次新增 13 个双请求解码批次。后来系统报告内存压力时复测，第二路所需的 135.4 MiB 状态缓冲未获分配，等待约 0.52 秒后串行运行，新增双请求批次为 0。两路共用 GPU，长输入也可能增加首字等待时间。未测双路同时填满 128K 或总吞吐量。

启动后看 `/status` 的 `memory_plan.budget.concurrent_requests`，值为 `2` 表示启动时的内存规划允许两路。可在服务空闲时运行以下检查，它会发送两个后台请求，并检查双路解码批次是否增加：

```sh
python3 evaluations/check_concurrency.py --port 8000
```

### Engram 全表常驻

默认模式把最近用到的 Engram 词条保存在 2 GiB 行缓存中，未命中时从权重文件读取。全表常驻会在启动时加载整张 11.92 GiB 的量化表。两种模式读取相同的权重。要启用全表常驻，先退出当前服务，再运行：

```sh
QWEN4_ENGRAM_RESIDENT=1 ./serve_splash.sh ./draft
```

在本项目测试的 48 GiB、16 核 GPU M5 Pro 上，保留视觉、常驻专家和 int8 KV 时，Splash 给出的全表常驻上下文上限为 **57,329 token**。脚本在此模式下默认使用这个值；可通过 `SPLASH_CONTEXT` 显式指定适合本机的长度。Pi 用户请把下文示例的 `contextWindow` 和 `maxTokens` 同步调到实际服务上限。服务就绪后查看 `/status`，全表模式显示 `"streamed_table": null`，默认模式则列出行缓存容量。下次启动时设置 `QWEN4_ENGRAM_RESIDENT=0` 即可恢复 2 GiB 缓存；未指定 `SPLASH_CONTEXT` 时，默认模式使用 128K。

**固定长度生成。** 在普通版 Qwen4 Hybrid 上，把两种模式都设为 57,329 token，依次运行缓存、全表、缓存、全表。四档使用相同的输入 token、贪心解码和 DFlash2 自动验证，每次生成 256 token，前缀缓存命中为零。每种模式每档两次，第二轮倒序。表中速度均为总 token 除以对应阶段的总耗时。

| 输入 token | Prefill tok/s（2 GiB → 全表） | Decode tok/s（2 GiB → 全表） | Decode 变化 |
| ---: | ---: | ---: | ---: |
| 512 | 1,837 → 2,232 | 96.0 → 99.3 | +3.4% |
| 4,096 | 2,360 → 2,586 | 95.6 → 98.5 | +3.1% |
| 16,384 | 2,327 → 2,304 | 69.4 → 100.1 | +44.3% |
| 32,768 | 2,132 → 2,185 | 92.4 → 91.8 | −0.7% |
| **合并** | **2,201 → 2,247** | **86.7 → 97.3** | **+12.2%** |

16K 这道题收益最大。全表常驻后，每轮验证的平均耗时从 41.1 ms 降到 28.1 ms，每轮确认量接近（2.85 → 2.82 token）。32K 那道题每轮也变快了，但每轮确认量从 2.95 降到 2.67，抵消了时间收益。八对请求的生成文本均有差异。全表模式八次结束时系统内存压力均为 `warning`，2 GiB 缓存模式八次均为 `normal`。

**Pi 实际使用。** 两种模式都用普通版 Qwen4、相同的 57,329 token 上限和 Pi 的 `xhigh`。三道原题各跑两轮，第二轮倒序，配对请求的输入、工具和采样设置一致。下表每格依次为两轮的 decode tok/s。

| Pi 任务 | 2 GiB 缓存 | 全表常驻 |
| --- | ---: | ---: |
| 两句话解释日落 | 69.1 / 75.6 | 74.9 / 89.5 |
| Python 合并闭区间 | 130.3 / 137.3 | 119.5 / 139.4 |
| 不放回抽红球的概率 | 108.5 / 95.3 | 105.2 / 123.7 |

全表常驻后，超过 100 tok/s 的请求从 **3/6 增至 4/6**。六次请求等权平均从 **102.7 升到 108.7 tok/s（+5.8%）**；按总解码时间合并则从 **121.8 降到 117.6 tok/s（−3.4%）**。Pi 让回答自然结束：第一轮代码题在缓存模式生成了 1,210 token，在全表模式生成了 436 token，因此这条高速回答在缓存模式的合并成绩中占比更大。两组分时测量，这批 Pi 请求没有呈现一致的提速。[28 次请求的逐次计时](evaluations/engram-residency.csv)

六次 Pi 请求的输入各为 11,539–11,560 token。合并 prefill 从 2,305 增至 2,355 tok/s（+2.2%）。在上面的 56K 固定回放中，各请求结束时的引擎内存为 23.35–23.95 GiB（2 GiB 缓存）和 35.27–35.61 GiB（全表）。

**128K 满窗附近的实测。** 普通版 Qwen4，2 GiB Engram 行缓存，INT8 KV。将上表的 32K 输入重复四次并截到 130,800 token，预留 256 个输出 token。两轮均为贪心生成，前缀命中为零，第二轮复用同一服务进程。

| 轮次 | Prefill tok/s | Prefill 秒 | Decode tok/s | Token/验证轮 | KV 池 MiB | 引擎峰值 GiB | macOS 推理进程占用峰值 GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,945 | 67.2 | 114.4 | 3.75 | 1,380 | 24.66 | 27.00 |
| 2 | 1,953 | 67.0 | 97.3 | 3.15 | 2,760 | 26.04 | 28.39 |

两轮使用独立的前缀缓存键。第一轮结束后引擎保留了 4,095 个缓存页，第二轮结束后共保留 8,190 个，所以第二轮的 KV 池覆盖两条请求。引擎峰值取服务进程启动以来的计数。macOS 占用取推理工作进程的 physical footprint，每 0.25 秒采样一次；KV 池包含在引擎内存中。两轮结束时系统内存压力均为 normal。重复长输入用于测容量和吞吐，Pi 自然对话的速度见上表。[128K 两轮原始计时和内存字节数](evaluations/engram-128k.csv)

### NVFP4 KV 缓存

默认使用 INT8 KV。Splash 1.8.2 内置 Qwen4 的 NVFP4 KV 支持，长上下文可通过环境变量切换：

```sh
QWEN4_KV_FORMAT=nvfp4 ./serve_splash.sh ./draft
```

服务就绪后，`curl -fsS http://127.0.0.1:8000/status | jq -r '.identity.kv.format'` 应返回 `nvfp4`。下次启动时省略环境变量，或设为 `QWEN4_KV_FORMAT=int8`，即可切回。

Qwen4 的 10 个稀疏注意力层针对 NVFP4 主 KV 缓存做过训练。Splash 将 K、V 每 16 个值编码为 E2M1，共享一个 E4M3 缩放因子，索引键仍用 BF16。下方的历史测速只比较速度和内存。[Splash KV 缓存说明](https://github.com/incoai/splash/blob/1.8.2/docs/server.md#kv-cache-precision) · [vLLM 模型说明](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)

**迁移前的 48 GiB M5 Pro 服务实测。** 使用当时的自定义引擎、普通版 Qwen4 Hybrid、DFlash2、2 GiB Engram、128K 窗口，四次独立启动，顺序为 NVFP4、INT8、INT8、NVFP4。近满窗测试输入 130,800 token、生成 256 token；Pi 使用 xhigh，日落解释、合并闭区间、抽红球概率三题各跑两轮。所有请求前缀命中为零。

| 工作负载或指标 | INT8 | NVFP4 | NVFP4 的变化 |
| --- | ---: | ---: | ---: |
| 近 128K · 实际分配的 KV 池 | 1,466.25 MiB | 875.00 MiB | 省 591.25 MiB（40.3%） |
| 近 128K · 推理进程峰值（两轮均值） | 27.09 GiB | 26.51 GiB | 约省 0.58 GiB |
| 近 128K · prefill | 1,936 tok/s | 1,852 tok/s | −4.3% |
| 近 128K · decode | 109.8 tok/s | 108.3 tok/s | −1.3% |
| Pi 三题 · prefill | 2,251 tok/s | 2,209 tok/s | −1.9% |
| Pi 三题 · decode | 116.5 tok/s | 110.1 tok/s | −5.5% |

KV 池含预热和按块分配的空闲页。进程峰值取 macOS physical footprint，每 0.25 秒采样。吞吐按各阶段总 token 数除以总耗时。两次近满窗 decode 中，INT8 和 NVFP4 各快一次。Pi 两种格式均有 4/6 次超过 100 tok/s。[24 次服务请求明细，含 16K、32K 及 Pi 逐题结果](evaluations/kv-service-ab.csv)

### DFlash2 草稿词表

DFlash2 先用 40,525 行的英文和代码词表预测后续 token。它检查前 16 个 token 和当前 token。如果其中至少 3 个不在词表内，就改用包含常用中文的 56,505 行词表。若仍有至少 3 个未覆盖，则使用完整词表。两个精简词表共用输出投影。主模型始终用完整词表验证候选 token。

### 在 Pi CLI 中读图

将下面的 `local-qwen4` 配置合并到 `~/.pi/agent/models.json` 的 `providers` 中。如果已经配置好这个模型，只需在 `input` 数组中补上 `"image"`。

```json
{
  "providers": {
    "local-qwen4": {
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [{
        "id": "local/Qwen4-35B-A3B-Hybrid-MLX",
        "name": "Qwen4 35B-A3B Hybrid MLX",
        "input": ["text", "image"],
        "reasoning": true,
        "contextWindow": 131072,
        "maxTokens": 131072,
        "compat": {
          "supportsDeveloperRole": false,
          "supportsReasoningEffort": true,
          "thinkingFormat": "openai",
          "maxTokensField": "max_tokens"
        }
      }]
    }
  }
}
```

日常 Pi 配置使用 `xhigh`。要将其设为默认值，在 `~/.pi/agent/settings.json` 中合并以下字段。思考和正文共用单次输出额度，实际额度取决于当前窗口中输入占用的空间。

```json
{
  "defaultProvider": "local-qwen4",
  "defaultModel": "local/Qwen4-35B-A3B-Hybrid-MLX",
  "defaultThinkingLevel": "xhigh"
}
```

在图片所在目录运行下面的命令，把 `photo.jpg` 换成你的文件名。Pi 通过内置的 `read` 工具发送图片。已有 Pi 会话可用 `/model` 重新选择该模型。

```sh
pi --provider local-qwen4 --model local/Qwen4-35B-A3B-Hybrid-MLX -p '用 read 打开 photo.jpg，描述图中最显眼的物体。'
```

## 实验性原生 MTP

`native-mtp/` 提供单请求贪心解码实验。MLX 用检查点自带的 MTP 头提出候选 token，Splash 用主模型验证。构建引擎并安装模型后，先退出占用内存的其他推理服务，再运行实验。

```sh
python native-mtp/build.py
python native-mtp/run.py --depth 2 --tokens 32 --text '介绍一下月球。' --out mtp-result.json
```

## 致谢

感谢 [Qwen 团队](https://huggingface.co/Qwen/Qwen4-35B-A3B) 开放模型权重。Hybrid Q4 的语言模型主体采用 [Unsloth 的 MLX 量化权重](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)，Engram、视觉编码器和原生 MTP 头来自 [mlx-community 的量化版本](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp)。

感谢 [Apple MLX](https://github.com/ml-explore/mlx) 提供 Apple 芯片上的计算框架，[IncoAI](https://github.com/incoai/splash) 提供 Splash 和微调后的 DFlash2 草稿，[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) 发布原始草稿。也感谢 [Pratik](https://huggingface.co/datasets/pratikgx/qwen4-35b-a3b-m5-pro-mac-mini-bench) 公开测试题、脚本和原始数据，让我们能在相同负载下比较不同实现。

## 许可

项目代码采用 Apache-2.0，模型权重遵循各上游仓库的许可。Splash 及其依赖和移植自 Strata 的代码保留各自的许可声明。[Splash 第三方声明](SPLASH_THIRD_PARTY_NOTICES) · [Strata MIT 许可](decode-profile/strata-mapped/STRATA-LICENSE)
