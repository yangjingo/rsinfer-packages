# 在 AMD gfx1151 上运行 Qwen4 FP8

## 范围和依赖

本包为单卡 Qwen4-35B-A3B-FP8 提供 HIP 与 Triton 实现。它通过 `kernels.catalog@1` 注册 MoE、GDN、稀疏注意力、PLE、投影和超连接算子。定义与 PyTorch 参考实现来自 `kernels-qwen4` 和 `kernels-reference`。模型结构和状态说明见[模型包](../../models/qwen4/DESIGN.md)。

- 2026-12-28 验证环境为 Ryzen AI Max+ PRO 495，GPU 架构 `gfx1151`，PyTorch `2.14.0+rocm10.1.0`，HIP `7.16.26385`，libstrix 0.3.4 和镜像自带 Triton。PyTorch 在 ROCm 上仍使用 `cuda` 设备名。
- 包管理器会检查设备、架构以及 Python 模块 `strix` 和 `triton` 是否存在。libstrix 还须提供代码使用的 HIP 算子和 ABI。Python 包可见性无法保证 ABI 兼容。算子实现直接调用 libstrix，不需要导入 vLLM 或 SGLang 的服务端。
- 部分 GDN 算子来自 SGLang `e838360` 和 Flash Linear Attention。来源标注和 `LICENSE.sglang`、`LICENSE.fla` 随代码保留在 `units/kernels/qwen4_rocm/` 中。

## 从本地包目录启动

在同一目录下准备裸核心 `RSInfer/` 和含有这三个包的 `rsinfer-packages/`。从 [RSInfer 的探测修复](https://github.com/open-agent-infra/RSInfer/pull/27) 起，可以自动识别 HIP 的 gfx 架构。下面使用全新工作区，不需要手写架构或伪造已安装的运行库。将 `WEIGHTS` 指向官方 FP8 权重目录，包含配置、完整权重分片以及与该模型匹配的 tokenizer。本次实测使用权重目录下的 `tokenizer-compat/`。

```bash
export WEIGHTS=/path/to/Qwen4-35B-A3B-FP8
export IMAGE=ghcr.io/asf0/strix-vllm:0.3.4@sha256:a41ab508ebe960f6c542b29c2cfab0f685711a6c3b6e3fff64b2901b61cec3cb
docker run --rm -it --device /dev/kfd --device /dev/dri --shm-size 4g \
  -v "$PWD/RSInfer:/core:ro" -v "$PWD/rsinfer-packages/packages:/packages:ro" \
  -v "$WEIGHTS:/model:ro" -w /core -e STRIX_DISABLE=npu -e OMP_NUM_THREADS=2 \
  --entrypoint bash "$IMAGE"
```

以下命令在容器内执行。只给出 `qwen4` 时，加速包是按环境匹配的推荐依赖。检查安装输出含 `cuda/gfx1151`、`kernels-qwen4-rocm` 和 `[strix,triton]`。若必须使用加速后端，可在 `pkg install` 时同时显式指定 `qwen4 kernels-qwen4-rocm`，缺少依赖会立即报错。

```bash
python deploy/rsinfer.py pkg install qwen4 --offline --registry /packages \
  --mode copy -w /work/ws
test -f /work/ws/.rsinfer/packages/kernels-qwen4-rocm/package.toml
python deploy/rsinfer.py pkg verify -w /work/ws --pytest
RSINFER_VERIFY_ENGINE=/work/ws/engine PYTHONPATH=/work/ws/engine:/core \
  python -m pytest -q --import-mode=importlib -o pythonpath=/work/ws/engine \
  /work/ws/.rsinfer/packages/kernels-qwen4-rocm/tests/test_gfx1151.py
```

通用 CI 用 CPU 验证包清单、服务、实际装配的算子目录与非目标设备的回退。上面的独立硬件测试覆盖 GDN 状态、QSA 边界与并列分数、专家路由及图重放、超连接和共享专家舍入。在含 Pyright 的开发环境中再运行 `pkg verify -w /work/ws --pyright --pytest`。

下面的冒烟配置使用 4096 上下文和普通解码。开启前缀缓存时，该配置每个并发请求需要 5 个 GDN 槽，预留 24 个槽可满足 4 个并发请求。FP8 为原始 checkpoint 格式，`--kv-dtype fp8` 设置 KV 精度，`model.qwen4_dense_w8_bytes` 单独限制运行时生成的 INT8 投影副本。将后者设为 0 可禁用这些副本。

```bash
python deploy/rsinfer.py serve /model --workspace /work/ws --run /work/run \
  --device cuda --host 127.0.0.1 --port 18156 --max-context 4096 --max-rows 4 \
  --max-slots 24 --token-budget 1024 --kv-dtype fp8 --mem-fraction 0.65 \
  --set state.kv.pages=320 --overlap --set model.qwen4_ple_host=true \
  --set model.qwen4_prefill_kmajor=true --set model.qwen4_dense_w8_bytes=2147483648 \
  --set 'frontend.chat_template_kwargs={"enable_thinking":false}' \
  --cuda-graph required --graph-buckets 1 2 4 --graph-memory-bytes 2147483648 --detach

python - <<'PY'
import json
from pathlib import Path

log = next(Path("/work/run/host-a/snapshots/.run").glob("worker-*/log"))
plan = [line for line in log.read_text().splitlines() if line.startswith("core.plan: ")][-1]
graph = json.loads(plan.removeprefix("core.plan: "))["cuda_graph"]
print(graph)
assert graph["mode"] == "required" and not graph["reason"] and graph["buckets"] == [1, 2, 4]
assert "rocm.qwen4." in plan
PY

python deploy/rsinfer.py chat "中国的首都是哪里？只回复城市名。" --run /work/run --temperature 0 --max-tokens 20
python deploy/rsinfer.py stop --run /work/run
```

## 既有性能证据

2026-12-28 在同一台 AMD 495 上以官方 FP8 权重、FP8 KV、131072 上下文上限和普通解码回放 AgentX DEV 的 16 个会话。每个并发点有 120 条请求，输出共 85,434 个 token。采用 [RSInfer 原版](https://github.com/yangjingo/RSInfer/commit/fb961da26ef6762ac9b8db31f1d524fdf266d60c)、[优化版](https://github.com/yangjingo/RSInfer/commit/634c182106a43261513d492b288840ba3c8d70cd) 和 [依赖快照](https://github.com/open-agent-infra/rsinfer-packages/commit/71a35abd8eebbad4bac7c87556046989c4d6a3f6)。这些数字来自拆包前的历史版本。本次拆包后的验证单独检查安装、数值与服务功能。

| 会话并发 | 原版 tok/s | 优化版 tok/s | vLLM + libstrix tok/s | 优化版相对 vLLM |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 未测 | 25.94 | 未测 | 未测 |
| 4 | 17.10 | 36.81 | 39.89 | −7.71% |
| 16 | 未测 | 37.69 | 42.85 | −12.04% |

每个点仅测一次，包含计时期间的新形状首次编译开销。并发 4 的整体提升为 115.28%，无法拆分出单项算子的独立贡献。并发 16 下，优化版 120 条请求中有 19 条出现超过 60 秒的流式输出间隔，对照为 0 条。该现象尚待调度与长 prefill 的独立复现，现有数据不足以归因于 core。固定长度压测与方法另见[技术报告](https://github.com/yangjingo/RSInfer/blob/634c182106a43261513d492b288840ba3c8d70cd/doc/evaluations/2026-12-26-qwen4-fp8-gfx1151-optimization.md)。
