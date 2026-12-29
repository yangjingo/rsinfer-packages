"""RSInfer serving and checkpoint recipe for the Qwen4 text model."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from deploy.models.hf import TOKENIZER_FILES, cut, read_config, text_config


NAME = "qwen4"
SERVED_NAME = "Qwen4-35B-A3B-FP8"
PAGE_SIZE = 64
WORKER_ONLY = frozenset({"models.qwen4", "layers.qwen4", "state.qwen4_aux", "kernels.qwen4", "kernels.qwen4_rocm"})


def matches(cfg: dict[str, Any]) -> bool:
    return cfg.get("model_type") in {"qwen4_moe", "qwen4_moe_text"}


def add_arguments(group: argparse._ArgumentGroup) -> None:
    """Qwen4 uses the shared options for the text model and its state."""


def tokenizer_source(model: Path, override: Path | None) -> Path:
    """Official checkpoints nest the fast tokenizer. Exported checkpoints flatten it."""
    if override is not None and override.resolve() != model:
        return override.resolve()
    compat = model / "tokenizer-compat"
    return compat if (compat / "tokenizer.json").is_file() else model


def frontend_tokenizer(model: Path, run: Path, override: Path | None) -> Path:
    """Keep Qwen4 reasoning boundaries visible through fast skip-special decoding."""
    source = tokenizer_source(model, override)
    if source != model and source.resolve() != (model / "tokenizer-compat").resolve():
        return source
    if not all((source / name).is_file() for name in ("tokenizer.json", "tokenizer_config.json")):
        return source
    backend = json.loads((source / "tokenizer.json").read_bytes())
    config = json.loads((source / "tokenizer_config.json").read_bytes())
    markers = {"<think>", "</think>"}
    added = [t for t in backend.get("added_tokens", []) if t["content"] in markers]
    if {t["content"] for t in added} != markers or not any(t["special"] for t in added):
        return source

    # Keep both strings as added tokens with their original IDs. Transformers also
    # reconstructs special tokens from the companion configuration when loading.
    for token in [*added, *config.get("added_tokens_decoder", {}).values()]:
        if token["content"] in markers:
            token["special"] = False
    if "additional_special_tokens" in config:
        config["additional_special_tokens"] = [s for s in config["additional_special_tokens"] if s not in markers]

    files = {name: json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
             for name, data in (("tokenizer.json", backend), ("tokenizer_config.json", config))}
    template = source / "chat_template.jinja"
    if template.is_file():
        files[template.name] = template.read_bytes()
    # Publish a complete, run-local view and reuse it on restarts. Never write to the checkpoint.
    key = hashlib.sha256(b"".join(files.values())).hexdigest()[:16]
    target = run / f"qwen4-tokenizer-{key}"
    if not target.is_dir():
        run.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=run) as staging:
            for name, data in files.items():
                (Path(staging) / name).write_bytes(data)
            Path(staging).rename(target)
    return target


def config(args: argparse.Namespace, cfg: dict[str, Any], model: Path) -> dict[str, Any]:
    import msgspec

    from models.qwen4_config import Qwen4Config
    from models.qwen4_states import declarations

    algorithm = args.speculative_algorithm.strip().lower()
    if args.ranks != 1 or algorithm not in {"", "eagle", "nextn"}:
        raise SystemExit("Qwen4 supports TP1 and optional chain MTP via EAGLE or NEXTN")
    if args.dummy:
        raise SystemExit("Generate a Qwen4 checkpoint with rsinfer checkpoint to initialize its FP8 and PLE buffers")
    kv_dtype = args.kv_dtype if args.kv_dtype not in {None, "auto"} else args.dtype
    if kv_dtype not in {"bf16", "f16", "f32", "fp8"}:
        raise SystemExit("Qwen4 requires bf16, f16, f32 or fp8 KV storage")
    speculative = bool(algorithm)
    geometry = Qwen4Config.from_hf(cfg)
    if speculative:
        geometry = geometry.with_mtp_layer(text_config(cfg))
    decls = declarations(geometry, args.page_size, args.dtype, kv_dtype, speculative)
    values = {"alloc.states": msgspec.json.decode(msgspec.json.encode(decls)), "model.dtype": args.dtype,
              "model.hf_config": cfg, "state.gdn.conv_dtype": args.dtype, "state.gdn.ssm_dtype": "f32"}
    values["frontend.tokenizer_path"] = str(frontend_tokenizer(model, args.run.resolve(), args.tokenizer))
    return values


def checkpoint(args: argparse.Namespace) -> int:
    """Write random decoder weights in the same format as the official checkpoint."""
    import torch
    from safetensors.torch import save_file

    from models.qwen4_config import Qwen4Config
    from models.qwen4_weights import CheckpointLoader, declarations, vocabulary_layout

    source = args.config.resolve()
    cfg = read_config(source)
    if args.layers:
        cfg = cut(cfg, args.layers)
    geometry = Qwen4Config.from_hf(cfg)
    text = text_config(cfg)
    speculative = text.get("mtp_num_hidden_layers") == 1
    if speculative:
        geometry = geometry.with_mtp_layer(text)
    layouts = vocabulary_layout(geometry, text)
    specs = declarations(geometry, layouts, args.dtype, speculative)
    mappings = CheckpointLoader(geometry, specs, layouts, speculative=speculative).sources
    by_name = {d.name: d for d in specs}
    dtypes = {"bf16": torch.bfloat16, "f32": torch.float32, "u8": torch.float8_e4m3fn, "i64": torch.int64}
    rng = torch.Generator().manual_seed(args.seed)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    weights: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}
    shard_limit = 512 * 1024**2

    def flush() -> None:
        if weights:
            count = len(set(weight_map.values())) + 1
            name = f"model-{count:05d}.safetensors"
            save_file(weights, str(output / name), metadata={"format": "pt"})
            weight_map.update(dict.fromkeys(weights, name))
            weights.clear()

    allocated = 0
    for source_name, destination in mappings.items():
        decl = by_name[destination.name]
        shape = destination.shape(decl.shape)
        name = destination.name
        if name.endswith(("ngram_heads_vocab_sizes", "ngram_heads_offsets")):
            sizes = layouts[int(name.split(".")[1])].sizes
            values = sizes if name.endswith("vocab_sizes") else (0, *tuple(accumulate(sizes[:-1])))
            tensor = torch.tensor(values, dtype=torch.int64)
        elif name.endswith("layer_multipliers"):
            tensor = 2 * torch.randint(1, 1 << 40, shape, generator=rng) + 1
        elif name.endswith(("weight_scale", "weight_scale_inv")):
            tensor = torch.full(shape, 1.0 / 64, dtype=dtypes[decl.format])
        else:
            scale = 1.0 if decl.format == "u8" else 0.02
            tensor = torch.randn(shape, generator=rng).mul_(scale).to(dtypes[decl.format])
        size = tensor.numel() * tensor.element_size()
        if allocated + size > shard_limit:
            flush()
            allocated = 0
        weights[source_name] = tensor
        allocated += size
    flush()
    (output / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}, indent=2))
    (output / "config.json").write_text(json.dumps(cfg, indent=2))
    token_path = tokenizer_source(source, args.tokenizer)
    for name in TOKENIZER_FILES:
        candidate = token_path / name
        if not candidate.is_file() and token_path == source / "tokenizer-compat":
            candidate = source / name
        if candidate.is_file() and candidate.parent != output and not (output / name).exists():
            shutil.copyfile(candidate, output / name)
    return 0
