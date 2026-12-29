# Qwen4-35B-A3B-FP8 文本推理

本包加载官方 FP8 checkpoint 的文本部分，支持单设备 TP1。默认使用普通解码。含有完整 MTP 张量的权重还可通过 `NEXTN` 或 `EAGLE` 启用链式投机解码。多卡和图像输入尚未验证。

## 安装和验证

在 [RSInfer](https://github.com/open-agent-infra/RSInfer) 裸核心目录执行。假设当前包仓库和核心仓库在同一父目录中。安装来自本地源码，不依赖公共源已发布 Qwen4。

```bash
./deploy/bin/rsinfer pkg install qwen4 --registry ../rsinfer-packages/packages \
  --offline --device cpu --no-recommends --mode copy -w ./ws-qwen4-cpu
./deploy/bin/rsinfer pkg verify -w ./ws-qwen4-cpu --pyright --pytest
```

CPU 工作区用来检验配置、FP8 权重切片、批处理元数据、状态和参考算子。AMD 真机安装、运行和数值测试见[后端说明](../../kernels/qwen4-rocm/DESIGN.md)。在不同设备之间切换时，请使用新工作区，或检查旧锁文件的硬件信息并通过 `--reprobe` 重新探测。

## 推理与答案的分隔

服务默认使用官方权重中的 `tokenizer-compat/`。原分词器把 `<think>` 和 `</think>` 标为特殊 token，前端解码时会把它们和 EOS 一起过滤。Qwen4 的启动配方在 `--run` 目录内生成一份兼容配置，仅保留这两个标记参与解码，词表、模板、token ID 和 EOS 均不变。原权重目录允许只读挂载。显式指定的外部自定义分词器保持原样。

开启思考时，输入模板已经写入 `<think>`，回复可能只包含结束标记。流式和非流式客户端均可用 `</think>` 区分推理内容与最终回答。此功能保留文本边界，不会额外生成 `reasoning_content` 字段。

## 组件与依赖

| 包和单元 | 职责 |
| --- | --- |
| `qwen4` 的 `recipe.py`、`models.qwen4` | 识别 HF 配置，装配权重、状态池和目标层，可选挂载 MTP 草稿层 |
| `layers.qwen4`、`state.qwen4_aux` | 批量准备 QSA 页表、压缩索引、GDN 检查点与 PLE 历史，管理图录制用的固定缓冲区 |
| `kernels-qwen4` | 在 `kernels.catalog@1` 注册专有算子定义及 PyTorch 参考实现 |
| `kernels-qwen4-rocm` | 在满足条件的 gfx1151 设备上注册 HIP 和 Triton 实现 |
| `layers-common`、`layers-std`、`state-kv-paged`、`state-gdn-slots` | 复用嵌入、采样、归一化、旋转位置编码、GDN 与分页存储 |

## 张量和状态约定

- 40 层，每组 3 个 GDN 层和 1 个 QSA 层。QSA 每 4 个 token 压缩为一组，2048 个 token 的索引预算对应最多 512 组。GDN 卷积有 8192 个通道，时序状态形状为 `[32, 128, 128]`，使用 FP32。
- PLE 配置中的层编号从 1 开始。`[2]` 对应从 0 开始的第 1 层。哈希在 EOS 处截断，保留 `ngram_size - 1` 个历史 token。短卷积的膨胀率为 `ngram_size`，保留 9 个位置。
- QSA 压缩索引随 KV 页分配、复制与恢复。未压缩的 key 和 PLE 历史由 `state.qwen4_aux` 持有，与 GDN 一同生成请求级检查点。分块 prefill 和解码共用前缀账本。
- MoE 专家权重与 PLE 表保留 E4M3 字节。MoE 单独读取分块缩放系数，PLE 合并 128 个分片后按哈希取行。
- 解码图按行数分桶，重放前原地更新页表、写入位置和槽位。多余行写入保留区，GDN 通过 `-1` 槽位屏蔽这些行。实际状态声明见 `units/models/qwen4_states.py`。
