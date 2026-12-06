# WikiText-2 · Hybrid Q4 与官方 BF16

普通版 Hybrid Q4 在 32,768 个计分位置的 PPL 为 **6.8856**。这是 WikiText-2 raw test 前 32 个分块的成绩。BF16 对照尚未运行，平均 KL、P99 KL 和 Top-1 一致率留空。见[逐块结果](hybrid-blocks.csv)、[汇总](summary.json)和[输入校验值](inputs.json)。

Mac 只运行已发布的普通版 Hybrid Q4。BF16 在独立的 Linux CUDA 机器上运行。两边用同一份 `blocks.npy`，每块独立做一次 teacher forcing，无对话模板、BOS、采样或投机解码。评测的是文本基础模型与当前 MLX 实现的组合，包含与 Transformers 后端的数值差异。

## 1. 固定输入

在配方仓库根目录执行。准备输入用 Python 3.12、NumPy 2.5.5、PyArrow 26.0.1、tokenizers 0.23.3 和 tiktoken。以下命令假设模型已在 `./weights`。

```sh
mkdir -p run
curl -fL --retry 2 -o run/test.parquet https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet
python docs/wikitext2/prepare.py ./weights run/test.parquet run
```

保留原始行与空行，用两个换行符连接，一次分词，不添加特殊 token。用官方 tiktoken 词表和正则验证全量 297,193 个 token 的 ID 相同，再取最前面 32 个不重叠的 2,048-token 块。每块的目标位置是 1024–2047（从零开始），对应 logits 位置 1023–2046。共 32,768 个计分位置。

## 2. 在 Mac 上导出 Hybrid Q4

使用配方仓库的 Mac Python 环境（MLX 0.32.5，mlx-vlm 0.8.2）。每个分块保存原始精度的完整词表 logits、SHA-256 和 NLL，可断点继续。

```sh
python docs/wikitext2/eval.py hybrid --model ./weights --run run
```

## 3. 在远端 CUDA GPU 上导出 BF16

将 `eval.py` 与 `run/blocks.npy` 复制到远端。需要能原生加载 `Qwen4MoeForConditionalGeneration` 的 Transformers、支持 BF16 的 PyTorch、accelerate 和足够的显存与磁盘。参考实现版本见 [Transformers 源码](https://github.com/huggingface/transformers/tree/fbdb715c41eba47b8e507e3688f55a375be27b0e)。官方模型版本固定为 [849378c](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920)。脚本不会在 macOS 上启动 BF16，也不会自动开通付费机器。

```sh
python eval.py teacher --run run
```

每边输出约 15.2 GiB（BF16 logits）或 30.3 GiB（FP32 logits）。代码不再对输出做有损转码。将远端 `run/teacher/` 取回本地 `run/`，或将 `run/hybrid/` 送到远端，在两份结果所在的机器汇总。

## 4. 汇总

```sh
python docs/wikitext2/eval.py compare --run run
```

比较过程检查输入标识和每个分块的文件摘要，按每个位置的 **248,320 个词表分量**用 float64 计算 log-softmax。KL 的方向是 BF16 到 Hybrid Q4，单位为 nat。P99 是 32,768 个逐位置 KL 的线性插值 99 分位数。Top-1 一致率比较两边的 argmax。两组 PPL 分别为 `exp(全部目标 token 的平均 NLL)`。逐 token 明细在 `per-token.csv`，汇总在 `summary.json`。单边 PPL 可在该端跑完后从对应子目录的 `ppl.json` 读取。

对照的 KL、Top-1 和 BF16 PPL 只在两边都完成时报告。可离线运行 `python docs/wikitext2/test_metrics.py`，用已知分布检查方向、Top-1、目标 NLL 和 BF16 原始位解码。
