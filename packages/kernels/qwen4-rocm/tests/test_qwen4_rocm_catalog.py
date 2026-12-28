"""Check the installed ROCm unit and fallback behavior without requiring Triton on CPU."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from core.common.ids import Identity, UnitId
from core.common.manifest import load_manifest
from core.kernels.unit import KernelCatalog
from kernels.qwen4_rocm.unit import Unit
from platforms.torch_eager import TorchEagerPlatform
from tests.framework.support import PROC
from tests.units.support.engine_tree import assembled_engine
from unit.runtime import ProcessPlan, UnitRuntime, UnitSpec


@pytest.mark.covers(edges=("decl", "call"), kinds=("logic",))
def test_qwen4_catalog_on_current_device() -> None:
    engine = assembled_engine()
    names = ("core.kernels", "kernels.reference", "kernels.qwen4", "kernels.qwen4_rocm")
    specs = [
        UnitSpec(load_manifest(engine / Path(*name.split(".")) / "unit.toml").unwrap())
        for name in names
    ]
    runtime = UnitRuntime(PROC, platform=TorchEagerPlatform())
    runtime.load_process_plan(ProcessPlan(PROC, Identity("qwen4"), specs)).unwrap()
    try:
        catalog: KernelCatalog = getattr(runtime.instance(UnitId("core.kernels")), "catalog")
        assert runtime.instance(UnitId("kernels.qwen4_rocm")) is not None
        assert "kernels.qwen4" in catalog.sources()
        arch = ""
        if torch.version.hip and torch.cuda.is_available():
            arch = torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0]
        accelerated = arch == "gfx1151"
        assert ("kernels.qwen4_rocm" in catalog.sources()) == accelerated
        for name in ("qwen4.qsa_select@1", "qwen4.moe_fp8@1", "qwen4.hc_inject_mix@1"):
            expected = [f"reference.{name}"]
            if accelerated:
                expected.append(f"rocm.{name}")
                solution = catalog.describe(f"rocm.{name}")
                assert solution.capturable and "cuda" in solution.requires
            assert catalog.solutions(name) == expected
    finally:
        runtime.unload_all().unwrap()


@pytest.mark.covers(edges=("decl",), kinds=("logic",))
@pytest.mark.parametrize("hip,available,arch", [(None, True, "gfx1151"), ("7", False, ""), ("7", True, "gfx942")])
def test_non_target_never_loads_strix(
    monkeypatch: pytest.MonkeyPatch, hip: str | None, available: bool, arch: str,
) -> None:
    def unexpected_import(name: str) -> Any:
        pytest.fail(f"Unexpected accelerator import on non-target device: {name}")

    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(gcnArchName=arch))
    monkeypatch.setattr("kernels.qwen4_rocm.unit.import_module", unexpected_import)
    Unit(object(), {})
