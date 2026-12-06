# 恢复普通版 Hybrid Q4 MLX

在配方仓库根目录执行以下命令，需要 Python 3.11 或更新版本，无需加载模型。

```sh
python3 docs/restore-standard/restore.py
```

脚本先检查本地目录，核对正式发布版的 11 个权重分片、分词器、索引和模型配置。找到完整普通版时，直接输出其绝对路径，不复制文件，也不联网。需要扫描全部分片，因此即使零下载，校验也需要时间。

只剩编辑版时，脚本逐文件比对发布清单里的 SHA-256。同名且大小相同的文件也要校验。与普通版相同的分片从本地复用，只有找不到正确本地副本的文件才从固定版本的 ModelScope 下载；该镜像失败时尝试 Hugging Face。两个来源的文件都按同一清单校验。默认输出为仓库根目录的 `weights-restored/`。

在本项目的 OpenUncensored 编辑副本上实测，11 个分片中有 8 个与普通版相同，只有 3 个需要替换，合计 **14.93 GiB**。这是对该副本的本地校验结果。其他副本以各自的预检清单为准，下载单位是整个分片。

## 指定已有权重

默认查找仓库根目录的 `weights/`、`weights-openuncensored/`、`weights-restored/`，本机已安装服务的权重目录，以及环境变量 `QWEN4_MODEL` 指向的目录。自定义路径可用 `--original` 或 `--source`。已有多份不完整的模型时可重复传入 `--source`。

```sh
# 预检。只显示需要下载的文件、字节数，不写入或下载。
python3 docs/restore-standard/restore.py --source /path/to/edited --plan

# 从自定义目录恢复。只要能在本地凑齐所有文件，下载量就是零。
python3 docs/restore-standard/restore.py --source /path/to/edited

# 只允许本地文件。缺少正确分片时退出，不联网。
python3 docs/restore-standard/restore.py --original /path/to/standard --offline
```

在同一 APFS 卷上，本地复用的文件使用写时复制；跨卷或不支持克隆时复制本地文件，需要额外磁盘空间。编辑版不会被覆盖。网络中断时，重新运行相同命令即可复用暂存目录内已完整校验的文件。未下载完整的分片需要重新下载。找不到任何本地分片时，脚本会提示指定目录，不会自动发起整模下载。

## 用普通版启动服务

默认只恢复并输出路径，不会重启或切换正在运行的服务。已有引擎和草稿、且准备启动服务时，可以一次完成校验、恢复和启动：

```sh
python3 docs/restore-standard/restore.py --serve ./draft
```

这会把验证过的路径传给仓库的 `serve_splash.sh`。已有实例占用端口时，请使用原来的服务管理方式切换，或指定空闲的 `PORT`。不需要重新下载草稿模型。

[正式版文件清单](files.json) · [恢复脚本](restore.py) · [离线与选择性下载测试](test_restore.py)
