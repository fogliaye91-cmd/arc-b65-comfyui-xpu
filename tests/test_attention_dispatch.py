"""Unit and regression tests for attention_omni dispatch caching and routing."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

ATTENTION_PY = (
    Path(__file__).resolve().parent.parent
    / "overlays"
    / "ComfyUI-OmniXPU"
    / "adapters"
    / "attention.py"
)


class FakeDevice:
    __slots__ = ("type", "index")

    def __init__(self, device_type: str = "xpu", index: int = 0):
        self.type = device_type
        self.index = index

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, FakeDevice)
            and self.type == other.type
            and self.index == other.index
        )

    def __str__(self) -> str:
        return f"{self.type}:{self.index}" if self.type == "xpu" else self.type


class FakeTensor:
    def __init__(
        self,
        shape,
        stride=None,
        dtype="torch.bfloat16",
        device=None,
        *,
        requires_grad=False,
        offset=0,
        contiguous=True,
        has_nan=False,
        tag="tensor",
    ):
        self.shape = tuple(shape)
        if stride is None:
            s = []
            acc = 1
            for dim in reversed(self.shape):
                s.append(acc)
                acc *= dim
            stride = tuple(reversed(s))
        self._stride = tuple(stride)
        self.dtype = dtype
        self.device = device if device is not None else FakeDevice("xpu", 0)
        self.ndim = len(self.shape)
        self.requires_grad = requires_grad
        self._offset = offset
        self._contiguous = contiguous
        self.has_nan = has_nan
        self.tag = tag

    def stride(self):
        return self._stride

    def storage_offset(self):
        return self._offset

    def is_contiguous(self):
        return self._contiguous

    def transpose(self, d0, d1):
        shape = list(self.shape)
        stride = list(self._stride)
        shape[d0], shape[d1] = shape[d1], shape[d0]
        stride[d0], stride[d1] = stride[d1], stride[d0]
        return FakeTensor(
            tuple(shape),
            tuple(stride),
            self.dtype,
            self.device,
            requires_grad=self.requires_grad,
            offset=self._offset,
            has_nan=self.has_nan,
            tag=self.tag,
        )

    def permute(self, *dims):
        shape = tuple(self.shape[d] for d in dims)
        stride = tuple(self._stride[d] for d in dims)
        return FakeTensor(
            shape,
            stride,
            self.dtype,
            self.device,
            requires_grad=self.requires_grad,
            offset=self._offset,
            has_nan=self.has_nan,
            tag=self.tag,
        )

    def contiguous(self):
        return FakeTensor(
            self.shape,
            None,
            self.dtype,
            self.device,
            requires_grad=self.requires_grad,
            offset=0,
            has_nan=self.has_nan,
            tag=self.tag,
        )

    def _resolve_shape(self, shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        total = 1
        for d in self.shape:
            total *= d
        known = 1
        neg_idx = None
        out = list(shape)
        for i, d in enumerate(out):
            if d == -1:
                neg_idx = i
            else:
                known *= d
        if neg_idx is not None:
            out[neg_idx] = total // known
        return tuple(out)

    def reshape(self, *shape):
        return FakeTensor(
            self._resolve_shape(shape),
            None,
            self.dtype,
            self.device,
            requires_grad=self.requires_grad,
            has_nan=self.has_nan,
            tag=self.tag,
        )

    def view(self, *shape):
        return self.reshape(*shape)

    def as_strided(self, size, stride, offset=0):
        return FakeTensor(
            size,
            stride,
            self.dtype,
            self.device,
            requires_grad=self.requires_grad,
            offset=offset,
            has_nan=self.has_nan,
            tag=self.tag,
        )

    def __getitem__(self, item):
        if isinstance(item, slice):
            start, stop, _ = item.indices(self.shape[0])
            new_shape = (stop - start, *self.shape[1:])
            return FakeTensor(
                new_shape,
                self._stride,
                self.dtype,
                self.device,
                requires_grad=self.requires_grad,
                has_nan=self.has_nan,
                tag=self.tag,
            )
        return self

    def __ne__(self, other):
        return types.SimpleNamespace(any=lambda: self.has_nan)


class FatalAcceleratorError(RuntimeError):
    pass


def make_harness(
    monkeypatch,
    *,
    target="bmg",
    torch_version="2.15.0+xpu",
    backend="auto",
    caps=None,
    env=None,
    kernel_behaviors=None,
    compiling=False,
):
    """Load attention.py in an isolated fake environment and call apply()."""
    caps = caps or {}
    env = env or {}
    kernel_behaviors = kernel_behaviors or {}

    managed_env_keys = [
        "OMNI_ATTN_BACKEND",
        "OMNIXPU_VALIDATE_ATTENTION_OUTPUT",
        "OMNIXPU_ANIMATE2_CROSS",
        "OMNIXPU_ANIMATE2_SHAPES",
        "OMNIXPU_EXPERIMENTAL_MASKED_D128_PARTITIONS",
        "OMNIXPU_EXPERIMENTAL_MASKED_D128_DSO",
        "OMNIXPU_EXPERIMENTAL_MASKED_D128_SHA256",
        "OMNI_ATTN_TRACE_CONTRACTS",
        "OMNIXPU_DEBUG",
    ]
    for key in managed_env_keys:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OMNI_ATTN_BACKEND", backend)
    for k, v in env.items():
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)

    torch_mod = types.ModuleType("torch")
    torch_mod.__version__ = torch_version
    torch_mod.float16 = "torch.float16"
    torch_mod.bfloat16 = "torch.bfloat16"
    torch_mod.float32 = "torch.float32"
    torch_mod.bool = "torch.bool"
    compiling_state = {"value": compiling}
    torch_mod.compiler = types.SimpleNamespace(
        is_compiling=lambda: compiling_state["value"]
    )

    calls = []

    def _make_masked_op(op_name):
        def _op(q, k, v, mask):
            calls.append(op_name)
            behavior = kernel_behaviors.get(op_name)
            if callable(behavior):
                return behavior(q, k, v, mask)
            return FakeTensor(q.shape, q.stride(), q.dtype, q.device, tag=op_name)

        return _op

    torch_mod.ops = types.SimpleNamespace(
        load_library=lambda p: calls.append(f"load_library:{p}"),
        qwen21_masked_d128=types.SimpleNamespace(
            sdp=_make_masked_op("masked_split1"),
            sdp_split4=_make_masked_op("masked_split4"),
        ),
        qwen21_masked_direct_d128=types.SimpleNamespace(
            sdp_direct=_make_masked_op("masked_direct"),
        ),
    )

    def _cat(pieces, dim=0):
        b = sum(p.shape[dim] for p in pieces)
        shape = list(pieces[0].shape)
        shape[dim] = b
        return FakeTensor(
            tuple(shape),
            None,
            pieces[0].dtype,
            pieces[0].device,
            tag=pieces[0].tag,
        )

    torch_mod.cat = _cat

    probe_counts = {
        "supports_d120_bhld": 0,
        "supports_d128_bhld": 0,
        "supports_wan22_cross": 0,
        "supports_minimax_h3_vae_d64": 0,
    }

    def _kernel_result(name, q, k, v):
        calls.append(name)
        behavior = kernel_behaviors.get(name)
        if callable(behavior):
            return behavior(q, k, v)
        return FakeTensor(q.shape, q.stride(), q.dtype, q.device, tag=name)

    class FakeCute:
        @staticmethod
        def is_available():
            return caps.get("cute_available", True)

        @staticmethod
        def supports_d120_bhld():
            probe_counts["supports_d120_bhld"] += 1
            return caps.get("supports_d120_bhld", True)

        @staticmethod
        def supports_d128_bhld():
            probe_counts["supports_d128_bhld"] += 1
            return caps.get("supports_d128_bhld", True)

        @staticmethod
        def supports_wan22_cross():
            probe_counts["supports_wan22_cross"] += 1
            return caps.get("supports_wan22_cross", True)

        @staticmethod
        def supports_minimax_h3_vae_d64():
            probe_counts["supports_minimax_h3_vae_d64"] += 1
            return caps.get("supports_minimax_h3_vae_d64", True)

        @staticmethod
        def sdp(q, k, v):
            return _kernel_result("cute.sdp", q, k, v)

        @staticmethod
        def sdp_bhld_d120(q, k, v):
            return _kernel_result("cute.sdp_bhld_d120", q, k, v)

        @staticmethod
        def sdp_bhld_d128(q, k, v):
            return _kernel_result("cute.sdp_bhld_d128", q, k, v)

        @staticmethod
        def sdp_wan22_cross(q, k, v):
            return _kernel_result("cute.sdp_wan22_cross", q, k, v)

        @staticmethod
        def sdp_minimax_h3_vae_d64(q, k, v):
            return _kernel_result("cute.sdp_minimax_h3_vae_d64", q, k, v)

    class FakeEsimd:
        @staticmethod
        def sdp(q, k, v):
            return _kernel_result("esimd.sdp", q, k, v)

    omni_pkg = types.ModuleType("omni_xpu_kernel")
    omni_pkg.__xpu_target__ = target
    omni_pkg.cute = FakeCute

    comfy_mod = types.ModuleType("comfy")
    ldm_mod = types.ModuleType("comfy.ldm")
    modules_mod = types.ModuleType("comfy.ldm.modules")
    attn_mod = types.ModuleType("comfy.ldm.modules.attention")

    def attention_pytorch(
        q,
        k,
        v,
        heads,
        mask=None,
        attn_precision=None,
        skip_reshape=False,
        skip_output_reshape=False,
        **kwargs,
    ):
        calls.append("pytorch_fallback")
        if skip_reshape and not skip_output_reshape:
            b, h, s, d = q.shape
            return FakeTensor((b, s, h * d), None, q.dtype, q.device, tag="pytorch_fallback")
        return FakeTensor(q.shape, None, q.dtype, q.device, tag="pytorch_fallback")

    attn_mod.attention_basic = attention_pytorch
    attn_mod.attention_pytorch = attention_pytorch
    attn_mod.optimized_attention = attention_pytorch
    attn_mod.optimized_attention_masked = attention_pytorch
    attn_mod.wrap_attn = lambda fn: fn

    pkg_name = "ComfyUI-OmniXPU"
    pkg_mod = types.ModuleType(pkg_name)
    pkg_mod.__path__ = []
    probe_mod = types.ModuleType(f"{pkg_name}.probe")
    probe_mod.sdp = FakeEsimd
    patches_mod = types.ModuleType(f"{pkg_name}.patches")
    patches_mod.__path__ = []
    debug_events = []

    def _record_debug_event(*args, **kwargs):
        debug_events.append((args, kwargs))

    debug_mod = types.ModuleType(f"{pkg_name}.patches.debug")
    debug_mod.log_debug_event = _record_debug_event
    adapters_mod = types.ModuleType(f"{pkg_name}.adapters")
    adapters_mod.__path__ = []
    errors_mod = types.ModuleType(f"{pkg_name}.adapters.errors")
    errors_mod.is_fatal_accelerator_error = lambda e: isinstance(e, FatalAcceleratorError)
    vision_mod = types.ModuleType(f"{pkg_name}.adapters.vision_attention")
    vision_mod.install = lambda sdp: None
    vision_mod.status = lambda: {"enabled": False}
    adapters_mod.vision_attention = vision_mod

    injected = {
        "torch": torch_mod,
        "omni_xpu_kernel": omni_pkg,
        "comfy": comfy_mod,
        "comfy.ldm": ldm_mod,
        "comfy.ldm.modules": modules_mod,
        "comfy.ldm.modules.attention": attn_mod,
        pkg_name: pkg_mod,
        f"{pkg_name}.probe": probe_mod,
        f"{pkg_name}.patches": patches_mod,
        f"{pkg_name}.patches.debug": debug_mod,
        f"{pkg_name}.adapters": adapters_mod,
        f"{pkg_name}.adapters.errors": errors_mod,
        f"{pkg_name}.adapters.vision_attention": vision_mod,
    }
    for name, module in injected.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.adapters.attention", str(ATTENTION_PY)
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.adapters.attention", mod)
    spec.loader.exec_module(mod)

    ok, err = mod.apply()
    return types.SimpleNamespace(
        mod=mod,
        ok=ok,
        err=err,
        fn=attn_mod.optimized_attention,
        torch=torch_mod,
        xpu=FakeDevice("xpu", 0),
        cpu=FakeDevice("cpu", 0),
        calls=calls,
        probe_counts=probe_counts,
        compiling_state=compiling_state,
        debug_events=debug_events,
    )


def _h3_d128_tensors(h, seq=4096):
    stride = (seq * 3 * 56 * 128, 128, 3 * 56 * 128, 1)
    q = FakeTensor((1, 56, seq, 128), stride, h.torch.bfloat16, h.xpu)
    k = FakeTensor((1, 56, seq, 128), stride, h.torch.bfloat16, h.xpu)
    v = FakeTensor((1, 56, seq, 128), stride, h.torch.bfloat16, h.xpu)
    return q, k, v


def _qwen21_generic_d128_tensors(h, seq=4096, dtype=None):
    dtype = dtype or h.torch.bfloat16
    stride = (24 * seq * 128, seq * 128, 128, 1)
    q = FakeTensor((1, 24, seq, 128), stride, dtype, h.xpu)
    k = FakeTensor((1, 24, seq, 128), stride, dtype, h.xpu)
    v = FakeTensor((1, 24, seq, 128), stride, dtype, h.xpu)
    return q, k, v


def _vae_d64_tensors(h, batch=1, seq=2048):
    sep = (seq * 32 * 64, 64, 32 * 64, 1)
    pak = (seq * 32 * 3 * 64, 3 * 64, 32 * 3 * 64, 1)
    q = FakeTensor((batch, 32, seq, 64), sep, h.torch.float16, h.xpu)
    k = FakeTensor((batch, 32, seq, 64), sep, h.torch.float16, h.xpu)
    v = FakeTensor((batch, 32, seq, 64), pak, h.torch.float16, h.xpu)
    return q, k, v


def _wan22_cross_tensors(h, dtype=None):
    dtype = dtype or h.torch.float16
    q = FakeTensor((1, 75600, 40 * 128), None, dtype, h.xpu)
    k = FakeTensor((1, 512, 40 * 128), None, dtype, h.xpu)
    v = FakeTensor((1, 512, 40 * 128), None, dtype, h.xpu)
    return q, k, v


def _boogu_d120_tensors(h, seq=4096):
    stride = (28 * seq * 120, seq * 120, 120, 1)
    q = FakeTensor((1, 28, seq, 120), stride, h.torch.float16, h.xpu)
    k = FakeTensor((1, 28, seq, 120), stride, h.torch.float16, h.xpu)
    v = FakeTensor((1, 28, seq, 120), stride, h.torch.float16, h.xpu)
    return q, k, v


def test_five_primary_routes_and_stats(monkeypatch):
    h = make_harness(monkeypatch)
    assert h.ok

    # 1. MiniMax H3 D128
    q, k, v = _h3_d128_tensors(h)
    out = h.fn(q, k, v, 56, skip_reshape=True)
    assert out.tag == "cute.sdp_bhld_d128"
    assert out.shape == (1, 4096, 56 * 128)

    # 2. Qwen-Image 2.1 generic D128
    q, k, v = _qwen21_generic_d128_tensors(h)
    out = h.fn(q, k, v, 24, skip_reshape=True)
    assert out.tag == "cute.sdp"
    assert out.shape == (1, 4096, 24 * 128)

    # 3. MiniMax H3 VideoVAE D64 (batch=1 and batch=2)
    q, k, v = _vae_d64_tensors(h, batch=1, seq=2048)
    out = h.fn(q, k, v, 32, skip_reshape=True)
    assert out.tag == "cute.sdp_minimax_h3_vae_d64"
    assert out.shape == (1, 2048, 32 * 64)

    q, k, v = _vae_d64_tensors(h, batch=2, seq=1024)
    out = h.fn(q, k, v, 32, skip_reshape=True)
    assert out.tag == "cute.sdp_minimax_h3_vae_d64"
    assert out.shape == (2, 1024, 32 * 64)

    # 4. Wan 2.2 cross
    q, k, v = _wan22_cross_tensors(h)
    out = h.fn(q, k, v, 40, skip_reshape=False)
    assert out.tag == "cute.sdp_wan22_cross"
    assert out.shape == (1, 75600, 40 * 128)

    # 5. Boogu D120
    q, k, v = _boogu_d120_tensors(h, seq=4096)
    out = h.fn(q, k, v, 28, skip_reshape=True)
    assert out.tag == "cute.sdp_bhld_d120"
    assert out.shape == (1, 4096, 28 * 120)

    stats = h.mod.get_stats()
    assert stats["policy"] == "auto"
    assert stats["backend"] == "cute"
    assert stats["cute"] == 6
    assert stats["fallback"] == 0
    assert stats["routes"] == {
        "minimax_h3_h56_bf16_d128_qkv_bhld": 1,
        "minimax_h3_video_vae_fp16_d64": 2,
        "wan22_t2v_turbo_720p_cross": 1,
        "boogu_cute_d120_bhld": 1,
    }


def test_music3_d64_fallback_and_esimd_d64(monkeypatch):
    h = make_harness(monkeypatch, backend="auto")
    q = FakeTensor((1, 16, 1024, 64), None, h.torch.bfloat16, h.xpu)
    k = FakeTensor((1, 16, 1024, 64), None, h.torch.bfloat16, h.xpu)
    v = FakeTensor((1, 16, 1024, 64), None, h.torch.bfloat16, h.xpu)
    out = h.fn(q, k, v, 16, skip_reshape=True)
    assert out.tag == "pytorch_fallback"
    stats = h.mod.get_stats()
    assert stats["fallback"] == 1
    assert stats["reasons"] == {"cute_unsupported=dim64,q1024,kv1024": 1}

    # Under ESIMD, D64 is handled by esimd.sdp
    h_esimd = make_harness(monkeypatch, backend="esimd")
    assert h_esimd.ok
    q = FakeTensor((1, 16, 1024, 64), None, h_esimd.torch.bfloat16, h_esimd.xpu)
    k = FakeTensor((1, 16, 1024, 64), None, h_esimd.torch.bfloat16, h_esimd.xpu)
    v = FakeTensor((1, 16, 1024, 64), None, h_esimd.torch.bfloat16, h_esimd.xpu)
    out = h_esimd.fn(q, k, v, 16, skip_reshape=True)
    assert out.tag == "esimd.sdp"
    assert h_esimd.mod.get_stats()["esimd"] == 1


def test_masked_d128_opt_in_quarantine_and_fallback(monkeypatch, tmp_path):
    # Default (no env flags): masked call falls back immediately with mask reason
    h_def = make_harness(monkeypatch)
    q = FakeTensor((1, 32, 1024, 128), None, h_def.torch.bfloat16, h_def.xpu)
    k = FakeTensor((1, 32, 1024, 128), None, h_def.torch.bfloat16, h_def.xpu)
    v = FakeTensor((1, 32, 1024, 128), None, h_def.torch.bfloat16, h_def.xpu)
    mask = FakeTensor((1024, 1024), None, h_def.torch.bool, h_def.xpu)
    out = h_def.fn(q, k, v, 32, mask=mask, skip_reshape=True)
    assert out.tag == "pytorch_fallback"
    assert h_def.mod.get_stats()["reasons"] == {"mask=(1024, 1024)": 1}

    # Opt-in masked D128 sidecar
    sidecar = tmp_path / "masked.so"
    sidecar.write_bytes(b"fake-sidecar-bytes")
    sha = hashlib.sha256(sidecar.read_bytes()).hexdigest()

    for variant, expected_op, expected_route in [
        ("1", "masked_split1", "bmg_b1_bf16_d128_masked_split1"),
        ("4", "masked_split4", "bmg_b1_bf16_d128_masked_split4"),
        ("direct", "masked_direct", "bmg_b1_bf16_d128_masked_direct"),
    ]:
        h = make_harness(
            monkeypatch,
            env={
                "OMNIXPU_EXPERIMENTAL_MASKED_D128_PARTITIONS": variant,
                "OMNIXPU_EXPERIMENTAL_MASKED_D128_DSO": str(sidecar),
                "OMNIXPU_EXPERIMENTAL_MASKED_D128_SHA256": sha,
            },
        )
        q = FakeTensor((1, 32, 512, 128), None, h.torch.bfloat16, h.xpu)
        k = FakeTensor((1, 32, 512, 128), None, h.torch.bfloat16, h.xpu)
        v = FakeTensor((1, 32, 512, 128), None, h.torch.bfloat16, h.xpu)
        mask = FakeTensor((512, 512), None, h.torch.bool, h.xpu)
        out = h.fn(q, k, v, 32, mask=mask, skip_reshape=True)
        assert out.tag == expected_op
        assert h.mod.get_stats()["routes"] == {expected_route: 1}
        assert h.mod.get_stats()["cute"] == 1

    # Non-fatal failure quarantines the masked contract
    fail_count = {"n": 0}

    def fail_masked(q, k, v, mask):
        fail_count["n"] += 1
        raise RuntimeError("kernel boom")

    h_err = make_harness(
        monkeypatch,
        env={
            "OMNIXPU_EXPERIMENTAL_MASKED_D128_PARTITIONS": "direct",
            "OMNIXPU_EXPERIMENTAL_MASKED_D128_DSO": str(sidecar),
            "OMNIXPU_EXPERIMENTAL_MASKED_D128_SHA256": sha,
        },
        kernel_behaviors={"masked_direct": fail_masked},
    )
    q = FakeTensor((1, 32, 512, 128), None, h_err.torch.bfloat16, h_err.xpu)
    k = FakeTensor((1, 32, 512, 128), None, h_err.torch.bfloat16, h_err.xpu)
    v = FakeTensor((1, 32, 512, 128), None, h_err.torch.bfloat16, h_err.xpu)
    mask = FakeTensor((512, 512), None, h_err.torch.bool, h_err.xpu)

    out1 = h_err.fn(q, k, v, 32, mask=mask, skip_reshape=True)
    assert out1.tag == "pytorch_fallback"
    assert h_err.mod.get_stats()["quarantined_contracts"] == 1
    assert fail_count["n"] == 1

    # Second call skips the quarantined masked kernel
    out2 = h_err.fn(q, k, v, 32, mask=mask, skip_reshape=True)
    assert out2.tag == "pytorch_fallback"
    assert fail_count["n"] == 1


def test_animate2_filtering_and_wan22_exclusion(monkeypatch):
    # Default: Animate 2 enabled for all shapes
    h = make_harness(monkeypatch)
    q = FakeTensor((1, 44550, 40 * 128), None, h.torch.float16, h.xpu)
    k = FakeTensor((1, 512, 40 * 128), None, h.torch.float16, h.xpu)
    v = FakeTensor((1, 512, 40 * 128), None, h.torch.float16, h.xpu)
    out = h.fn(q, k, v, 40, skip_reshape=False)
    assert out.tag == "cute.sdp_bhld_d128"
    assert h.mod.get_stats()["routes"] == {
        "animate2_b1_fp16_d128_q44550_kv512_cross": 1
    }

    # Wan 2.2 FP16 q75600/kv512 is excluded from Animate 2 and goes to Wan 2.2
    q_w, k_w, v_w = _wan22_cross_tensors(h, dtype=h.torch.float16)
    out_w = h.fn(q_w, k_w, v_w, 40, skip_reshape=False)
    assert out_w.tag == "cute.sdp_wan22_cross"

    # BF16 q75600/kv512 is NOT excluded from Animate 2
    q_bf, k_bf, v_bf = _wan22_cross_tensors(h, dtype=h.torch.bfloat16)
    out_bf = h.fn(q_bf, k_bf, v_bf, 40, skip_reshape=False)
    assert out_bf.tag == "cute.sdp_bhld_d128"
    assert (
        h.mod.get_stats()["routes"]["animate2_b1_bf16_d128_q75600_kv512_cross"]
        == 1
    )

    # OMNIXPU_ANIMATE2_CROSS=0 disables Animate 2
    h_off = make_harness(monkeypatch, env={"OMNIXPU_ANIMATE2_CROSS": "0"})
    q = FakeTensor((1, 44550, 40 * 128), None, h_off.torch.float16, h_off.xpu)
    k = FakeTensor((1, 512, 40 * 128), None, h_off.torch.float16, h_off.xpu)
    v = FakeTensor((1, 512, 40 * 128), None, h_off.torch.float16, h_off.xpu)
    out = h_off.fn(q, k, v, 40, skip_reshape=False)
    assert out.tag == "pytorch_fallback"
    assert h_off.mod.get_stats()["reasons"] == {
        "cute_unsupported=dim128,q44550,kv512": 1
    }

    # OMNIXPU_ANIMATE2_SHAPES filters allowed shapes
    h_flt = make_harness(
        monkeypatch, env={"OMNIXPU_ANIMATE2_SHAPES": "44550:512, *:257"}
    )
    q1 = FakeTensor((1, 44550, 40 * 128), None, h_flt.torch.float16, h_flt.xpu)
    k1 = FakeTensor((1, 512, 40 * 128), None, h_flt.torch.float16, h_flt.xpu)
    v1 = FakeTensor((1, 512, 40 * 128), None, h_flt.torch.float16, h_flt.xpu)
    assert h_flt.fn(q1, k1, v1, 40, skip_reshape=False).tag == "cute.sdp_bhld_d128"

    q2 = FakeTensor((1, 42525, 40 * 128), None, h_flt.torch.float16, h_flt.xpu)
    k2 = FakeTensor((1, 257, 40 * 128), None, h_flt.torch.float16, h_flt.xpu)
    v2 = FakeTensor((1, 257, 40 * 128), None, h_flt.torch.float16, h_flt.xpu)
    assert h_flt.fn(q2, k2, v2, 40, skip_reshape=False).tag == "cute.sdp_bhld_d128"

    q3 = FakeTensor((1, 42525, 40 * 128), None, h_flt.torch.float16, h_flt.xpu)
    k3 = FakeTensor((1, 512, 40 * 128), None, h_flt.torch.float16, h_flt.xpu)
    v3 = FakeTensor((1, 512, 40 * 128), None, h_flt.torch.float16, h_flt.xpu)
    assert h_flt.fn(q3, k3, v3, 40, skip_reshape=False).tag == "pytorch_fallback"


def test_runtime_quarantine_bmg_d128_and_vae_d64(monkeypatch):
    # BMG D128 quarantine (including batch=2 preserving exact reason string)
    d128_calls = {"n": 0}

    def fail_d128(q, k, v):
        d128_calls["n"] += 1
        raise RuntimeError("transient d128 error")

    h = make_harness(monkeypatch, kernel_behaviors={"cute.sdp_bhld_d128": fail_d128})
    q = FakeTensor((2, 1024, 32 * 128), None, h.torch.bfloat16, h.xpu)
    k = FakeTensor((2, 1024, 32 * 128), None, h.torch.bfloat16, h.xpu)
    v = FakeTensor((2, 1024, 32 * 128), None, h.torch.bfloat16, h.xpu)

    out1 = h.fn(q, k, v, 32, skip_reshape=False)
    assert out1.tag == "pytorch_fallback"
    assert d128_calls["n"] == 1
    assert h.mod.get_stats()["quarantined_contracts"] == 1
    assert h.mod.get_stats()["reasons"] == {"cute_runtime_error": 1}

    out2 = h.fn(q, k, v, 32, skip_reshape=False)
    assert out2.tag == "pytorch_fallback"
    assert d128_calls["n"] == 1
    # Exact baseline reason string: "cute_runtime_quarantined" (not "batch=2,cute_runtime_quarantined")
    assert h.mod.get_stats()["reasons"] == {
        "cute_runtime_error": 1,
        "cute_runtime_quarantined": 1,
    }

    # Fatal accelerator error must re-raise without quarantining
    def fatal_d128(q, k, v):
        raise FatalAcceleratorError("device lost")

    h_fatal = make_harness(
        monkeypatch, kernel_behaviors={"cute.sdp_bhld_d128": fatal_d128}
    )
    qh, kh, vh = _h3_d128_tensors(h_fatal)
    with pytest.raises(FatalAcceleratorError):
        h_fatal.fn(qh, kh, vh, 56, skip_reshape=True)
    assert h_fatal.mod.get_stats()["quarantined_contracts"] == 0

    # MiniMax H3 VideoVAE D64 quarantine (batch=1 and batch=2)
    vae_calls = {"n": 0}

    def fail_vae(q, k, v):
        vae_calls["n"] += 1
        raise RuntimeError("transient vae error")

    h_vae = make_harness(
        monkeypatch, kernel_behaviors={"cute.sdp_minimax_h3_vae_d64": fail_vae}
    )
    qv1, kv1, vv1 = _vae_d64_tensors(h_vae, batch=1, seq=512)
    assert h_vae.fn(qv1, kv1, vv1, 32, skip_reshape=True).tag == "pytorch_fallback"
    assert vae_calls["n"] == 1
    assert h_vae.fn(qv1, kv1, vv1, 32, skip_reshape=True).tag == "pytorch_fallback"
    assert vae_calls["n"] == 1
    assert h_vae.mod.get_stats()["reasons"] == {
        "cute_h3_vae_d64_runtime_error": 1,
        "cute_unsupported=dim64,q512,kv512": 1,
    }

    qv2, kv2, vv2 = _vae_d64_tensors(h_vae, batch=2, seq=512)
    assert h_vae.fn(qv2, kv2, vv2, 32, skip_reshape=True).tag == "pytorch_fallback"
    assert h_vae.fn(qv2, kv2, vv2, 32, skip_reshape=True).tag == "pytorch_fallback"
    assert h_vae.mod.get_stats()["reasons"]["batch=2"] == 1


def test_validate_output_fp16_overflow_and_policies(monkeypatch):
    def nan_kernel(q, k, v):
        return FakeTensor(q.shape, None, q.dtype, q.device, has_nan=True, tag="nan_out")

    # With OMNIXPU_VALIDATE_ATTENTION_OUTPUT=1, FP16 NaN falls back to PyTorch
    h_val = make_harness(
        monkeypatch,
        env={"OMNIXPU_VALIDATE_ATTENTION_OUTPUT": "1"},
        kernel_behaviors={"cute.sdp": nan_kernel, "cute.sdp_wan22_cross": nan_kernel},
    )
    q, k, v = _qwen21_generic_d128_tensors(h_val, dtype=h_val.torch.float16)
    assert h_val.fn(q, k, v, 24, skip_reshape=True).tag == "pytorch_fallback"
    qw, kw, vw = _wan22_cross_tensors(h_val)
    assert h_val.fn(qw, kw, vw, 40, skip_reshape=False).tag == "pytorch_fallback"
    assert h_val.mod.get_stats()["reasons"] == {"output_non_finite": 2}

    # Policy torch does not patch
    h_torch = make_harness(monkeypatch, backend="torch")
    assert not h_torch.ok

    # PTL-H Torch SDPA route
    h_ptl = make_harness(
        monkeypatch, target="ptl-h", torch_version="2.12.0+xpu", backend="auto"
    )
    qp = FakeTensor((1, 30, 1024, 128), None, h_ptl.torch.bfloat16, h_ptl.xpu)
    kp = FakeTensor((1, 30, 1024, 128), None, h_ptl.torch.bfloat16, h_ptl.xpu)
    vp = FakeTensor((1, 30, 1024, 128), None, h_ptl.torch.bfloat16, h_ptl.xpu)
    assert h_ptl.fn(qp, kp, vp, 30, skip_reshape=True).tag == "pytorch_fallback"
    stats = h_ptl.mod.get_stats()
    assert stats["torch_sdpa"] == 1
    assert stats["fallback"] == 0


def test_common_constraint_fallback_reasons_and_compiling_guard(monkeypatch):
    h = make_harness(monkeypatch)

    # CPU + FP32 + unsupported dim_head + batch=2 + enable_gqa + custom_scale
    q = FakeTensor((2, 8, 256, 80), None, h.torch.float32, h.cpu)
    k = FakeTensor((2, 8, 256, 80), None, h.torch.float32, h.cpu)
    v = FakeTensor((2, 8, 256, 80), None, h.torch.float32, h.cpu)
    out = h.fn(q, k, v, 8, skip_reshape=True, enable_gqa=True, scale=0.125)
    assert out.tag == "pytorch_fallback"
    assert h.mod.get_stats()["reasons"] == {
        "batch=2,dim_head=80,device=cpu,dtype=torch.float32,enable_gqa,custom_scale": 1
    }

    # torch.compiler.is_compiling() prevents mutating counters
    h.compiling_state["value"] = True
    qh, kh, vh = _h3_d128_tensors(h)
    out = h.fn(qh, kh, vh, 56, skip_reshape=True)
    assert out.tag == "cute.sdp_bhld_d128"
    assert h.mod.get_stats()["cute"] == 0
    assert h.mod.get_stats()["routes"] == {}


def test_hot_path_zero_capability_probes_and_zero_env_reads(monkeypatch):
    """Regression test: fail if capability probes, version checks, or os.environ.get return to hot path."""
    h = make_harness(monkeypatch)
    assert h.ok

    # Reset probe counts after apply()
    for key in h.probe_counts:
        h.probe_counts[key] = 0

    def forbid_env_get(*args, **kwargs):
        raise AssertionError(f"os.environ.get called on hot path: {args!r}")

    def forbid_version_check():
        raise AssertionError("_torch_supports_versioned_routes called on hot path")

    monkeypatch.setattr(os.environ, "get", forbid_env_get)
    monkeypatch.setattr(h.mod, "_torch_supports_versioned_routes", forbid_version_check)

    # 1. MiniMax H3 D128
    q, k, v = _h3_d128_tensors(h)
    assert h.fn(q, k, v, 56, skip_reshape=True).tag == "cute.sdp_bhld_d128"

    # 2. Qwen-Image 2.1 generic D128
    q, k, v = _qwen21_generic_d128_tensors(h)
    assert h.fn(q, k, v, 24, skip_reshape=True).tag == "cute.sdp"

    # 3. MiniMax H3 VideoVAE D64
    q, k, v = _vae_d64_tensors(h, batch=1, seq=2048)
    assert h.fn(q, k, v, 32, skip_reshape=True).tag == "cute.sdp_minimax_h3_vae_d64"

    # 4. Wan 2.2 cross
    q, k, v = _wan22_cross_tensors(h)
    assert h.fn(q, k, v, 40, skip_reshape=False).tag == "cute.sdp_wan22_cross"

    # 5. Boogu D120
    q, k, v = _boogu_d120_tensors(h)
    assert h.fn(q, k, v, 28, skip_reshape=True).tag == "cute.sdp_bhld_d120"

    # 6. Music 3 D64 fallback
    qm = FakeTensor((1, 16, 1024, 64), None, h.torch.bfloat16, h.xpu)
    assert h.fn(qm, qm, qm, 16, skip_reshape=True).tag == "pytorch_fallback"

    # 7. Masked fallback
    qmk = FakeTensor((1, 32, 1024, 128), None, h.torch.bfloat16, h.xpu)
    msk = FakeTensor((1024, 1024), None, h.torch.bool, h.xpu)
    assert h.fn(qmk, qmk, qmk, 32, mask=msk, skip_reshape=True).tag == "pytorch_fallback"

    # 8. Animate 2 cross
    qa = FakeTensor((1, 44550, 40 * 128), None, h.torch.float16, h.xpu)
    ka = FakeTensor((1, 512, 40 * 128), None, h.torch.float16, h.xpu)
    va = FakeTensor((1, 512, 40 * 128), None, h.torch.float16, h.xpu)
    assert h.fn(qa, ka, va, 40, skip_reshape=False).tag == "cute.sdp_bhld_d128"

    assert all(count == 0 for count in h.probe_counts.values()), (
        f"Capability probes executed on hot path: {h.probe_counts}"
    )


def test_debug_guard_disabled_skips_log_debug_event(monkeypatch, tmp_path):
    """With OMNIXPU_DEBUG=0 (or unset), log_debug_event is never called on any route."""
    sidecar = tmp_path / "masked.so"
    sidecar.write_bytes(b"fake-sidecar-bytes")
    sha = hashlib.sha256(sidecar.read_bytes()).hexdigest()

    for env_val in (None, "0", "false", "no"):
        env = {"OMNIXPU_DEBUG": env_val}
        h = make_harness(monkeypatch, env=env)
        assert h.ok
        assert h.mod._DEBUG_ENABLED is False

        # 1. MiniMax H3 D128
        q, k, v = _h3_d128_tensors(h)
        assert h.fn(q, k, v, 56, skip_reshape=True).tag == "cute.sdp_bhld_d128"

        # 2. Qwen-Image 2.1 generic D128
        q, k, v = _qwen21_generic_d128_tensors(h)
        assert h.fn(q, k, v, 24, skip_reshape=True).tag == "cute.sdp"

        # 3. MiniMax H3 VideoVAE D64
        q, k, v = _vae_d64_tensors(h, batch=1, seq=2048)
        assert h.fn(q, k, v, 32, skip_reshape=True).tag == "cute.sdp_minimax_h3_vae_d64"

        # 4. Wan 2.2 cross
        q, k, v = _wan22_cross_tensors(h)
        assert h.fn(q, k, v, 40, skip_reshape=False).tag == "cute.sdp_wan22_cross"

        # 5. Boogu D120
        q, k, v = _boogu_d120_tensors(h)
        assert h.fn(q, k, v, 28, skip_reshape=True).tag == "cute.sdp_bhld_d120"

        # 6. Fallback
        qm = FakeTensor((1, 16, 1024, 64), None, h.torch.bfloat16, h.xpu)
        assert h.fn(qm, qm, qm, 16, skip_reshape=True).tag == "pytorch_fallback"

        assert h.debug_events == []

    # Masked D128 route with OMNIXPU_DEBUG=0
    h_mask = make_harness(
        monkeypatch,
        env={
            "OMNIXPU_DEBUG": "0",
            "OMNIXPU_EXPERIMENTAL_MASKED_D128_PARTITIONS": "direct",
            "OMNIXPU_EXPERIMENTAL_MASKED_D128_DSO": str(sidecar),
            "OMNIXPU_EXPERIMENTAL_MASKED_D128_SHA256": sha,
        },
    )
    q = FakeTensor((1, 32, 512, 128), None, h_mask.torch.bfloat16, h_mask.xpu)
    k = FakeTensor((1, 32, 512, 128), None, h_mask.torch.bfloat16, h_mask.xpu)
    v = FakeTensor((1, 32, 512, 128), None, h_mask.torch.bfloat16, h_mask.xpu)
    mask = FakeTensor((512, 512), None, h_mask.torch.bool, h_mask.xpu)
    assert h_mask.fn(q, k, v, 32, mask=mask, skip_reshape=True).tag == "masked_direct"
    assert h_mask.debug_events == []

    # PTL-H Torch SDPA route with OMNIXPU_DEBUG=0
    h_ptl = make_harness(
        monkeypatch,
        target="ptl-h",
        torch_version="2.12.0+xpu",
        backend="auto",
        env={"OMNIXPU_DEBUG": "0"},
    )
    qp = FakeTensor((1, 30, 1024, 128), None, h_ptl.torch.bfloat16, h_ptl.xpu)
    assert h_ptl.fn(qp, qp, qp, 30, skip_reshape=True).tag == "pytorch_fallback"
    assert h_ptl.debug_events == []


def test_debug_guard_enabled_preserves_exact_payloads_and_refresh(monkeypatch, tmp_path):
    """With OMNIXPU_DEBUG=1, all 8 attention log_debug_event sites emit unchanged payloads."""
    h = make_harness(monkeypatch, env={"OMNIXPU_DEBUG": "1"})
    assert h.ok
    assert h.mod._DEBUG_ENABLED is True

    # 1. MiniMax H3 D128 (fixed BMG D128 route)
    h.debug_events.clear()
    q, k, v = _h3_d128_tensors(h)
    assert h.fn(q, k, v, 56, skip_reshape=True).tag == "cute.sdp_bhld_d128"
    assert len(h.debug_events) == 2
    assert h.debug_events[0] == (
        ("dispatch", "attention", {"q": q, "k": k, "v": v, "mask": None}),
        {"details": {"policy": "auto"}, "verbose_only": True},
    )
    k_args, k_kw = h.debug_events[1]
    assert k_args[:2] == ("kernel", "attention")
    assert set(k_args[2].keys()) == {"q", "k", "v"}
    assert k_kw == {
        "details": {
            "backend": "cute",
            "route": "minimax_h3_h56_bf16_d128_qkv_bhld",
        }
    }

    # 2. Animate 2 cross (dynamic BMG D128 route)
    h.debug_events.clear()
    qa = FakeTensor((1, 44550, 40 * 128), None, h.torch.float16, h.xpu)
    ka = FakeTensor((1, 512, 40 * 128), None, h.torch.float16, h.xpu)
    va = FakeTensor((1, 512, 40 * 128), None, h.torch.float16, h.xpu)
    assert h.fn(qa, ka, va, 40, skip_reshape=False).tag == "cute.sdp_bhld_d128"
    assert len(h.debug_events) == 2
    assert h.debug_events[1][1] == {
        "details": {
            "backend": "cute",
            "route": "animate2_b1_fp16_d128_q44550_kv512_cross",
        }
    }

    # 3. Wan 2.2 cross
    h.debug_events.clear()
    qw, kw, vw = _wan22_cross_tensors(h)
    assert h.fn(qw, kw, vw, 40, skip_reshape=False).tag == "cute.sdp_wan22_cross"
    assert len(h.debug_events) == 2
    assert h.debug_events[1][0][:2] == ("kernel", "attention")
    assert set(h.debug_events[1][0][2].keys()) == {"q", "k", "v"}
    assert h.debug_events[1][1] == {
        "details": {"backend": "cute", "route": "wan22_t2v_turbo_720p_cross"}
    }

    # 4. MiniMax H3 VideoVAE D64
    h.debug_events.clear()
    qv, kv, vv = _vae_d64_tensors(h, batch=1, seq=2048)
    assert h.fn(qv, kv, vv, 32, skip_reshape=True).tag == "cute.sdp_minimax_h3_vae_d64"
    assert len(h.debug_events) == 2
    assert h.debug_events[1] == (
        ("kernel", "attention", {"q": qv, "k": kv, "v": vv}),
        {"details": {"backend": "cute", "route": "minimax_h3_video_vae_fp16_d64"}},
    )

    # 5. Boogu D120
    h.debug_events.clear()
    qb, kb, vb = _boogu_d120_tensors(h)
    assert h.fn(qb, kb, vb, 28, skip_reshape=True).tag == "cute.sdp_bhld_d120"
    assert len(h.debug_events) == 2
    assert h.debug_events[1] == (
        ("kernel", "attention", {"q": qb, "k": kb, "v": vb}),
        {"details": {"backend": "cute", "route": "boogu_cute_d120_bhld"}},
    )

    # 6. Generic CUTE D128
    h.debug_events.clear()
    qg, kg, vg = _qwen21_generic_d128_tensors(h)
    assert h.fn(qg, kg, vg, 24, skip_reshape=True).tag == "cute.sdp"
    assert len(h.debug_events) == 2
    assert h.debug_events[1][0][:2] == ("kernel", "attention")
    assert set(h.debug_events[1][0][2].keys()) == {"q", "k", "v"}
    assert h.debug_events[1][1] == {"details": {"backend": "cute"}}

    # 7. Masked D128
    sidecar = tmp_path / "masked.so"
    sidecar.write_bytes(b"fake-sidecar-bytes")
    sha = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    for variant, expected_route in [
        ("direct", "bmg_b1_bf16_d128_masked_direct"),
        ("1", "bmg_b1_bf16_d128_masked_split1"),
        ("4", "bmg_b1_bf16_d128_masked_split4"),
    ]:
        h_mask = make_harness(
            monkeypatch,
            env={
                "OMNIXPU_DEBUG": "1",
                "OMNIXPU_EXPERIMENTAL_MASKED_D128_PARTITIONS": variant,
                "OMNIXPU_EXPERIMENTAL_MASKED_D128_DSO": str(sidecar),
                "OMNIXPU_EXPERIMENTAL_MASKED_D128_SHA256": sha,
            },
        )
        qm = FakeTensor((1, 32, 512, 128), None, h_mask.torch.bfloat16, h_mask.xpu)
        km = FakeTensor((1, 32, 512, 128), None, h_mask.torch.bfloat16, h_mask.xpu)
        vm = FakeTensor((1, 32, 512, 128), None, h_mask.torch.bfloat16, h_mask.xpu)
        msk = FakeTensor((512, 512), None, h_mask.torch.bool, h_mask.xpu)
        h_mask.fn(qm, km, vm, 32, mask=msk, skip_reshape=True)
        assert len(h_mask.debug_events) == 2
        assert h_mask.debug_events[0] == (
            ("dispatch", "attention", {"q": qm, "k": km, "v": vm, "mask": msk}),
            {"details": {"policy": "auto"}, "verbose_only": True},
        )
        assert h_mask.debug_events[1][0][:2] == ("kernel", "attention")
        assert set(h_mask.debug_events[1][0][2].keys()) == {"q", "k", "v", "mask"}
        assert h_mask.debug_events[1][1] == {
            "details": {"backend": "cute", "route": expected_route}
        }

    # 8. PTL-H Torch SDPA
    h_ptl = make_harness(
        monkeypatch,
        target="ptl-h",
        torch_version="2.12.0+xpu",
        backend="auto",
        env={"OMNIXPU_DEBUG": "1"},
    )
    qp = FakeTensor((1, 30, 1024, 128), None, h_ptl.torch.bfloat16, h_ptl.xpu)
    kp = FakeTensor((1, 30, 1024, 128), None, h_ptl.torch.bfloat16, h_ptl.xpu)
    vp = FakeTensor((1, 30, 1024, 128), None, h_ptl.torch.bfloat16, h_ptl.xpu)
    assert h_ptl.fn(qp, kp, vp, 30, skip_reshape=True).tag == "pytorch_fallback"
    assert len(h_ptl.debug_events) == 2
    assert h_ptl.debug_events[1] == (
        ("kernel", "attention", {"q": qp, "k": kp, "v": vp}),
        {"details": {"backend": "torch", "route": "ptl_torch_workflow"}},
    )

    # Refreshing OMNIXPU_DEBUG via apply() toggles debug logging cleanly
    monkeypatch.setenv("OMNIXPU_DEBUG", "0")
    ok, err = h_ptl.mod.apply()
    assert ok and err is None
    assert h_ptl.mod._DEBUG_ENABLED is False
    h_ptl.debug_events.clear()
    attn_mod = sys.modules["comfy.ldm.modules.attention"]
    attn_mod.optimized_attention(qp, kp, vp, 30, skip_reshape=True)
    assert h_ptl.debug_events == []
