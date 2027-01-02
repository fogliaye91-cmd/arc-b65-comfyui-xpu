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
    debug_mod = types.ModuleType(f"{pkg_name}.patches.debug")
    debug_mod.log_debug_event = lambda *a, **kw: None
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


def test_fallback_reason_formatting_all_paths_and_merging(monkeypatch):
    class FakeTorchSize(tuple):
        def __str__(self):
            return f"torch.Size([{', '.join(str(d) for d in self)}])"

    h = make_harness(monkeypatch)
    assert h.ok

    # 1. Masked fallback: two different internal tuple keys that format to the
    # same string must merge their counts in get_stats()["reasons"].
    qm1 = FakeTensor((1, 32, 1024, 128), None, h.torch.bfloat16, h.xpu)
    qm2 = FakeTensor((1, 16, 1024, 64), None, h.torch.float16, h.xpu)
    mask_plain = FakeTensor((1024, 1024), None, h.torch.bool, h.xpu)
    assert h.fn(qm1, qm1, qm1, 32, mask=mask_plain, skip_reshape=True).tag == "pytorch_fallback"
    assert h.fn(qm2, qm2, qm2, 16, mask=mask_plain, skip_reshape=True).tag == "pytorch_fallback"

    # Masked fallback with torch.Size-like shape and all optional reason parts
    qm_all = FakeTensor((2, 8, 64, 80), None, h.torch.float32, h.cpu)
    mask_sized = FakeTensor((64, 64), None, h.torch.bool, h.cpu)
    mask_sized.shape = FakeTorchSize((64, 64))
    assert (
        h.fn(
            qm_all,
            qm_all,
            qm_all,
            8,
            mask=mask_sized,
            skip_reshape=True,
            enable_gqa=True,
            scale=0.125,
        ).tag
        == "pytorch_fallback"
    )

    # 2. Common-constraint unmasked fallback
    qc1 = FakeTensor((1, 16, 256, 128), None, h.torch.float32, h.xpu)
    assert h.fn(qc1, qc1, qc1, 16, skip_reshape=True).tag == "pytorch_fallback"
    qc2 = FakeTensor((2, 8, 256, 80), None, h.torch.float32, h.cpu)
    assert (
        h.fn(
            qc2,
            qc2,
            qc2,
            8,
            skip_reshape=True,
            enable_gqa=True,
            scale=0.5,
        ).tag
        == "pytorch_fallback"
    )

    # 3. D128 batch != 1 and cute_unsupported
    qd128_b2 = FakeTensor((2, 16, 512, 128), None, h.torch.bfloat16, h.xpu)
    assert h.fn(qd128_b2, qd128_b2, qd128_b2, 16, skip_reshape=True).tag == "pytorch_fallback"
    qd128_q = FakeTensor((1, 16, 512, 128), None, h.torch.bfloat16, h.xpu)
    qd128_kv = FakeTensor((1, 16, 256, 128), None, h.torch.bfloat16, h.xpu)
    assert h.fn(qd128_q, qd128_kv, qd128_kv, 16, skip_reshape=True).tag == "pytorch_fallback"

    # 4. D64 batch != 1 and cute_unsupported
    qd64_b3 = FakeTensor((3, 16, 512, 64), None, h.torch.bfloat16, h.xpu)
    assert h.fn(qd64_b3, qd64_b3, qd64_b3, 16, skip_reshape=True).tag == "pytorch_fallback"
    qd64_b1 = FakeTensor((1, 16, 512, 64), None, h.torch.bfloat16, h.xpu)
    assert h.fn(qd64_b1, qd64_b1, qd64_b1, 16, skip_reshape=True).tag == "pytorch_fallback"

    # 5. D120 fallback (b == 1 and b != 1)
    qd120_b1 = FakeTensor((1, 16, 256, 120), None, h.torch.bfloat16, h.xpu)
    assert h.fn(qd120_b1, qd120_b1, qd120_b1, 16, skip_reshape=True).tag == "pytorch_fallback"
    qd120_b2 = FakeTensor((2, 16, 256, 120), None, h.torch.bfloat16, h.xpu)
    assert h.fn(qd120_b2, qd120_b2, qd120_b2, 16, skip_reshape=True).tag == "pytorch_fallback"

    # 6. Other dim_head fallback (b == 1 and b != 1)
    qd96_b1 = FakeTensor((1, 16, 256, 96), None, h.torch.bfloat16, h.xpu)
    assert h.fn(qd96_b1, qd96_b1, qd96_b1, 16, skip_reshape=True).tag == "pytorch_fallback"
    qd96_b2 = FakeTensor((2, 16, 256, 96), None, h.torch.bfloat16, h.xpu)
    assert h.fn(qd96_b2, qd96_b2, qd96_b2, 16, skip_reshape=True).tag == "pytorch_fallback"

    # Plain string keys pass through unchanged
    assert h.mod._format_fallback_reason_key("cute_runtime_error") == "cute_runtime_error"
    assert h.mod._format_fallback_reason_key("output_non_finite") == "output_non_finite"
    assert (
        h.mod._format_fallback_reason_key("cute_runtime_quarantined")
        == "cute_runtime_quarantined"
    )

    stats = h.mod.get_stats()
    assert stats["fallback"] == 13
    assert stats["reasons"] == {
        "mask=(1024, 1024)": 2,
        "batch=2,mask=torch.Size([64, 64]),dim_head=80,device=cpu,dtype=torch.float32,enable_gqa,custom_scale": 1,
        "dtype=torch.float32": 1,
        "batch=2,dim_head=80,device=cpu,dtype=torch.float32,enable_gqa,custom_scale": 1,
        "batch=2": 1,
        "cute_unsupported=dim128,q512,kv256": 1,
        "batch=3": 1,
        "cute_unsupported=dim64,q512,kv512": 1,
        "dim_head=120": 1,
        "batch=2,dim_head=120": 1,
        "dim_head=96": 1,
        "batch=2,dim_head=96": 1,
    }


def test_fallback_lazy_formatting_and_log_limit(monkeypatch):
    h = make_harness(monkeypatch)
    assert h.ok

    orig_format = h.mod._format_fallback_reason_key
    format_calls = []

    def spy_format(reason_key):
        format_calls.append(reason_key)
        return orig_format(reason_key)

    logged = []

    def spy_log_info(msg, *args):
        logged.append(msg % args if args else msg)

    monkeypatch.setattr(h.mod, "_format_fallback_reason_key", spy_format)
    monkeypatch.setattr(h.mod.log, "info", spy_log_info)

    q_mask = FakeTensor((1, 32, 1024, 128), None, h.torch.bfloat16, h.xpu)
    mask = FakeTensor((1024, 1024), None, h.torch.bool, h.xpu)
    q_common = FakeTensor((1, 16, 256, 128), None, h.torch.float32, h.xpu)
    q_batch = FakeTensor((2, 16, 512, 64), None, h.torch.bfloat16, h.xpu)
    q_unsup = FakeTensor((1, 16, 512, 64), None, h.torch.bfloat16, h.xpu)
    q_d120 = FakeTensor((1, 16, 128, 120), None, h.torch.bfloat16, h.xpu)

    # First 5 fallback calls format and log
    h.fn(q_mask, q_mask, q_mask, 32, mask=mask, skip_reshape=True)
    h.fn(q_common, q_common, q_common, 16, skip_reshape=True)
    h.fn(q_batch, q_batch, q_batch, 16, skip_reshape=True)
    h.fn(q_unsup, q_unsup, q_unsup, 16, skip_reshape=True)
    h.fn(q_d120, q_d120, q_d120, 16, skip_reshape=True)

    assert len(format_calls) == 5
    assert logged == [
        "[OmniXPU] attention fallback: mask=(1024, 1024) (seq=1024)",
        "[OmniXPU] attention fallback: dtype=torch.float32 (seq=256)",
        "[OmniXPU] attention fallback: batch=2 (seq=512)",
        "[OmniXPU] attention fallback: cute_unsupported=dim64,q512,kv512 (seq=512)",
        "[OmniXPU] attention fallback: dim_head=120 (seq=128)",
    ]

    # Calls after call 5 must not invoke _format_fallback_reason_key or log.info
    for _ in range(5):
        h.fn(q_mask, q_mask, q_mask, 32, mask=mask, skip_reshape=True)
        h.fn(q_unsup, q_unsup, q_unsup, 16, skip_reshape=True)

    assert len(format_calls) == 5
    assert len(logged) == 5

    # torch.compiler.is_compiling() guard prevents counter mutation and formatting
    h.compiling_state["value"] = True
    h.fn(q_mask, q_mask, q_mask, 32, mask=mask, skip_reshape=True)
    h.compiling_state["value"] = False
    assert len(format_calls) == 5

    # get_stats() formats stored keys lazily
    stats = h.mod.get_stats()
    assert len(format_calls) == 5 + 5
    assert stats["fallback"] == 15
    assert stats["reasons"] == {
        "mask=(1024, 1024)": 6,
        "dtype=torch.float32": 1,
        "batch=2": 1,
        "cute_unsupported=dim64,q512,kv512": 6,
        "dim_head=120": 1,
    }
