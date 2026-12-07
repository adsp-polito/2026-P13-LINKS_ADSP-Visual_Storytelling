"""Tests for the load plan (pure logic, no torch, no model download)."""

import logging
import sys
from types import SimpleNamespace

import pytest

from p13.common.config import parse_config_dict
from p13.infer.model_loading import _has_native_bf16, load_model, plan_load, resolve_load_plan


def _cfg(**model):
    return parse_config_dict({"model": model, "data": {"max_image_side": 448}})


def test_colab_gpu_bf16_unquantized():
    plan = plan_load(_cfg(name="Qwen/Qwen3-VL-4B-Instruct"), cuda=True)
    assert plan.device == "cuda"
    assert plan.dtype == "bfloat16"
    assert plan.load_in_4bit is False
    assert plan.model_name == "Qwen/Qwen3-VL-4B-Instruct"


def test_4bit_kept_on_cuda():
    assert plan_load(_cfg(load_in_4bit=True), cuda=True).load_in_4bit is True


def test_4bit_turned_off_without_cuda(caplog):
    with caplog.at_level(logging.WARNING):
        plan = plan_load(_cfg(load_in_4bit=True), cuda=False)
    assert plan.load_in_4bit is False
    assert plan.device == "cpu"
    assert "needs CUDA" in caplog.text


def test_gpu_without_bf16_falls_back_to_float16():
    plan = plan_load(_cfg(dtype="bfloat16"), cuda=True, bf16_supported=False)
    assert plan.dtype == "float16"


def test_cpu_uses_float32_and_mps_uses_float16():
    assert plan_load(_cfg(), cuda=False).dtype == "float32"
    mps = plan_load(_cfg(), cuda=False, mps=True)
    assert (mps.device, mps.dtype) == ("mps", "float16")


def test_max_pixels_matches_image_side():
    assert plan_load(_cfg(), cuda=True).max_pixels == 448 * 448


def test_adapter_argument_overrides_config():
    cfg = _cfg(adapter="outputs/E1/adapter")
    assert plan_load(cfg, cuda=True).adapter == "outputs/E1/adapter"
    assert plan_load(cfg, "hub/other", cuda=True).adapter == "hub/other"
    assert plan_load(_cfg(), cuda=True).adapter is None


def test_has_native_bf16_excludes_software_emulation_on_t4():
    seen: list[bool] = []

    def fake_t4(*, including_emulation: bool = True) -> bool:
        seen.append(including_emulation)
        return including_emulation  # T4: True emulated, False native

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_bf16_supported=fake_t4))
    assert _has_native_bf16(fake_torch) is False
    assert seen == [False]


def test_has_native_bf16_true_on_l4_and_falls_back_on_old_torch():
    l4_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_bf16_supported=lambda *, including_emulation=True: True)
    )
    assert _has_native_bf16(l4_torch) is True

    old_torch = SimpleNamespace(cuda=SimpleNamespace(is_bf16_supported=lambda: True))
    assert _has_native_bf16(old_torch) is True


def test_resolve_load_plan_detects_t4_l4_and_missing_torch(monkeypatch):
    def _fake_torch(*, native_bf16: bool):
        return SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                is_bf16_supported=lambda *, including_emulation=True: (
                    True if including_emulation else native_bf16
                ),
            ),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        )

    monkeypatch.setitem(sys.modules, "torch", _fake_torch(native_bf16=False))
    t4_plan = resolve_load_plan(_cfg(dtype="bfloat16", load_in_4bit=False))
    assert (t4_plan.device, t4_plan.dtype, t4_plan.load_in_4bit) == ("cuda", "float16", False)

    monkeypatch.setitem(sys.modules, "torch", _fake_torch(native_bf16=True))
    l4_plan = resolve_load_plan(_cfg(dtype="bfloat16", load_in_4bit=False))
    assert (l4_plan.device, l4_plan.dtype, l4_plan.load_in_4bit) == ("cuda", "bfloat16", False)

    monkeypatch.setitem(sys.modules, "torch", None)
    cpu_plan = resolve_load_plan(_cfg(load_in_4bit=True))
    assert (cpu_plan.device, cpu_plan.dtype, cpu_plan.load_in_4bit) == ("cpu", "float32", False)


def test_load_model_rejects_both_adapter_and_plan():
    cfg = _cfg()
    plan = plan_load(cfg, cuda=True)
    with pytest.raises(ValueError, match="either adapter or plan"):
        load_model(cfg, adapter="outputs/E1/adapter", plan=plan)
