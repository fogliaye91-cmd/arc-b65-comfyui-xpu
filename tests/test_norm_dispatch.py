"""Unit and regression tests for RMSNorm dispatch and deferred materialization."""

from __future__ import annotations

import importlib.util
import sys
import types
import weakref
from pathlib import Path

import pytest

NORM_PY = (
    Path(__file__).resolve().parent.parent
    / "overlays"
    / "ComfyUI-OmniXPU"
    / "adapters"
    / "norm.py"
)

_DTYPE_SIZES = {
    "torch.float16": 2,
    "torch.bfloat16": 2,
    "torch.float32": 4,
}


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

    def __hash__(self) -> int:
        return hash((self.type, self.index))

    def __str__(self) -> str:
        return f"{self.type}:{self.index}" if self.type == "xpu" else self.type


class CopyTracker:
    """Tracks `.contiguous()` calls, copied bytes, and live copies during fallback."""

    def __init__(self):
        self.contiguous_calls = 0
        self.copied_bytes = 0
        self.peak_live_fallback_bytes = 0
        self._live_copies: list[tuple[weakref.ref, int]] = []

    def record_copy(self, tensor: FakeTensor) -> None:
        nbytes = tensor.numel() * tensor.element_size()
        self.contiguous_calls += 1
        self.copied_bytes += nbytes
        self._live_copies.append((weakref.ref(tensor), nbytes))

    def sample_live_fallback_bytes(self) -> int:
        alive = [(ref, nbytes) for ref, nbytes in self._live_copies if ref() is not None]
        self._live_copies = alive
        live_bytes = sum(nbytes for _, nbytes in alive)
        if live_bytes > self.peak_live_fallback_bytes:
            self.peak_live_fallback_bytes = live_bytes
        return live_bytes

    def reset(self) -> None:
        self.contiguous_calls = 0
        self.copied_bytes = 0
        self.peak_live_fallback_bytes = 0
        self._live_copies.clear()


class FakeTensor:
    def __init__(
        self,
        shape,
        stride=None,
        dtype="torch.float16",
        device=None,
        *,
        requires_grad=False,
        contiguous=None,
        tracker: CopyTracker | None = None,
        tag="tensor",
        _parent=None,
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
        self.is_xpu = self.device.type == "xpu"
        self.ndim = len(self.shape)
        self.requires_grad = requires_grad
        if contiguous is None:
            expected = []
            acc = 1
            for dim in reversed(self.shape):
                expected.append(acc)
                acc *= dim
            self._contiguous = self._stride == tuple(reversed(expected))
        else:
            self._contiguous = contiguous
        self._tracker = tracker
        self.tag = tag
        # Keep a reference to the backing materialized tensor when reshaped so
        # weakref liveness reflects whether a `.contiguous()` copy is still live.
        self._parent = _parent

    def stride(self, dim=None):
        if dim is None:
            return self._stride
        return self._stride[dim]

    def is_contiguous(self):
        return self._contiguous

    def numel(self):
        total = 1
        for d in self.shape:
            total *= d
        return total

    def element_size(self):
        return _DTYPE_SIZES.get(self.dtype, 2)

    def contiguous(self):
        if self._contiguous:
            return self
        copy = FakeTensor(
            self.shape,
            None,
            self.dtype,
            self.device,
            requires_grad=self.requires_grad,
            contiguous=True,
            tracker=self._tracker,
            tag=f"{self.tag}.contiguous",
        )
        if self._tracker is not None:
            self._tracker.record_copy(copy)
        return copy

    def _resolve_shape(self, shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        total = self.numel()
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
            contiguous=True,
            tracker=self._tracker,
            tag=self.tag,
            _parent=self,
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
                contiguous=self._contiguous,
                tracker=self._tracker,
                tag=self.tag,
                _parent=self,
            )
        return self

    def __setitem__(self, item, value):
        return None


def make_noncontiguous_xpu_tensor(
    shape,
    *,
    dtype="torch.float16",
    device=None,
    tracker: CopyTracker | None = None,
    trailing_stride: int = 1,
    tag: str = "noncontig",
) -> FakeTensor:
    """Create a non-contiguous XPU tensor (packed QKV-style gap on inner dim)."""
    shape = tuple(shape)
    if len(shape) == 0:
        stride = ()
    elif len(shape) == 1:
        stride = (trailing_stride,)
    else:
        # Insert a 3x stride gap after the last dimension (packed QKV slice).
        strides = [trailing_stride]
        acc = shape[-1] * trailing_stride * 3
        for dim in reversed(shape[1:-1]):
            strides.append(acc)
            acc *= dim
        strides.append(acc)
        stride = tuple(reversed(strides))
    return FakeTensor(
        shape,
        stride=stride,
        dtype=dtype,
        device=device if device is not None else FakeDevice("xpu", 0),
        contiguous=False,
        tracker=tracker,
        tag=tag,
    )


def make_harness(monkeypatch, *, target="bmg", env=None):
    """Load adapters/norm.py in an isolated fake environment and call apply()."""
    env = env or {}
    managed_env_keys = [
        "OMNIXPU_NONCONTIG_RMSNORM",
        "OMNIXPU_NORM_STRICT_VIEWS",
        "OMNIXPU_H120_RMSNORM",
        "OMNIXPU_BMG_GROUPNORM",
        "OMNIXPU_SEEDVR_GROUPNORM",
        "OMNIXPU_KREA2_RMSNORM",
    ]
    for key in managed_env_keys:
        monkeypatch.delenv(key, raising=False)
    for k, v in env.items():
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)

    tracker = CopyTracker()
    calls: list[str] = []
    uncast_calls: list[tuple] = []

    torch_mod = types.ModuleType("torch")
    torch_mod.float16 = "torch.float16"
    torch_mod.bfloat16 = "torch.bfloat16"
    torch_mod.float32 = "torch.float32"

    def _empty_like(x):
        return FakeTensor(
            x.shape,
            None,
            x.dtype,
            x.device,
            contiguous=True,
            tracker=tracker,
            tag="empty_like",
        )

    def _f_rms_norm(x, normalized_shape, weight=None, eps=None):
        tracker.sample_live_fallback_bytes()
        calls.append("torch.nn.functional.rms_norm")
        return FakeTensor(
            x.shape,
            None,
            x.dtype,
            x.device,
            contiguous=True,
            tracker=tracker,
            tag="torch_rms_norm",
        )

    def _f_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
        calls.append("torch.nn.functional.layer_norm")
        return FakeTensor(
            x.shape, None, x.dtype, x.device, contiguous=True, tag="torch_layer_norm"
        )

    def _f_group_norm(x, num_groups, weight=None, bias=None, eps=1e-5):
        calls.append("torch.nn.functional.group_norm")
        return FakeTensor(
            x.shape, None, x.dtype, x.device, contiguous=True, tag="torch_group_norm"
        )

    torch_mod.empty_like = _empty_like
    torch_mod.ones = lambda n, dtype="torch.float16", device=None: FakeTensor(
        (n,), None, dtype, device, contiguous=True, tag="ones"
    )
    torch_mod.nn = types.SimpleNamespace(
        functional=types.SimpleNamespace(
            rms_norm=_f_rms_norm,
            layer_norm=_f_layer_norm,
            group_norm=_f_group_norm,
        )
    )

    class FakeOmniNorm:
        @staticmethod
        def supports_h120_fp16():
            return True

        @staticmethod
        def supports_group_norm_bmg():
            return False

        @staticmethod
        def supports_group_norm_seedvr_bmg():
            return False

        @staticmethod
        def layer_norm(x, weight, bias, eps):
            calls.append("omni.layer_norm")
            return FakeTensor(x.shape, None, x.dtype, x.device, tag="omni_layer_norm")

        @staticmethod
        def rms_norm(weight, x, eps):
            calls.append("omni.rms_norm")
            return FakeTensor(x.shape, None, x.dtype, x.device, tag="omni_rms_norm")

    omni_pkg = types.ModuleType("omni_xpu_kernel")
    omni_pkg.__xpu_target__ = target

    comfy_mod = types.ModuleType("comfy")
    mm_mod = types.ModuleType("comfy.model_management")
    mm_mod.in_training = False
    mm_mod.cast_to = lambda t, dtype=None, device=None: t
    comfy_mod.model_management = mm_mod

    ops_mod = types.ModuleType("comfy.ops")
    comfy_mod.ops = ops_mod

    def cast_bias_weight(self_mod, input_tensor, offloadable=False):
        calls.append("cast_bias_weight")
        return self_mod.weight, getattr(self_mod, "bias", None), "stream0"

    def uncast_bias_weight(self_mod, weight, bias, offload_stream):
        calls.append("uncast_bias_weight")
        uncast_calls.append((self_mod, weight, bias, offload_stream))

    ops_mod.cast_bias_weight = cast_bias_weight
    ops_mod.uncast_bias_weight = uncast_bias_weight

    class FakeLayerNorm:
        def __init__(self, normalized_shape, weight=None, bias=None, eps=1e-5):
            self.normalized_shape = normalized_shape
            self.weight = weight
            self.bias = bias
            self.eps = eps
            self.comfy_cast_weights = False
            self.weight_function = []
            self.bias_function = []

        def forward_comfy_cast_weights(self, input):
            calls.append("orig_ln_cast")
            return FakeTensor(input.shape, None, input.dtype, input.device, tag="orig_ln_cast")

        def forward(self, *args, **kwargs):
            calls.append("orig_ln_fwd")
            inp = args[0] if args else kwargs.get("input")
            return FakeTensor(inp.shape, None, inp.dtype, inp.device, tag="orig_ln_fwd")

    class FakeRMSNorm:
        def __init__(
            self,
            normalized_shape,
            weight=None,
            eps=1e-6,
            *,
            comfy_cast_weights=False,
            weight_function=None,
            bias_function=None,
        ):
            self.normalized_shape = normalized_shape
            self.weight = weight
            self.eps = eps
            self.comfy_cast_weights = comfy_cast_weights
            self.weight_function = list(weight_function or [])
            self.bias_function = list(bias_function or [])

        def forward_comfy_cast_weights(self, input):
            tracker.sample_live_fallback_bytes()
            calls.append("orig_rn_cast")
            return FakeTensor(input.shape, None, input.dtype, input.device, tag="orig_rn_cast")

        def forward(self, *args, **kwargs):
            tracker.sample_live_fallback_bytes()
            calls.append("orig_rn_fwd")
            inp = args[0] if args else kwargs.get("input")
            if inp is None:
                return None
            return FakeTensor(inp.shape, None, inp.dtype, inp.device, tag="orig_rn_fwd")

    ops_mod.disable_weight_init = types.SimpleNamespace(
        LayerNorm=FakeLayerNorm,
        RMSNorm=FakeRMSNorm,
    )

    pkg_name = "ComfyUI-OmniXPU"
    pkg_mod = types.ModuleType(pkg_name)
    pkg_mod.__path__ = []
    probe_mod = types.ModuleType(f"{pkg_name}.probe")
    probe_mod.norm = FakeOmniNorm
    patches_mod = types.ModuleType(f"{pkg_name}.patches")
    patches_mod.__path__ = []
    debug_mod = types.ModuleType(f"{pkg_name}.patches.debug")
    debug_mod.log_debug_event = lambda *a, **kw: None
    debug_mod.trace_patch = lambda *a, **kw: (lambda fn: fn)
    adapters_mod = types.ModuleType(f"{pkg_name}.adapters")
    adapters_mod.__path__ = []

    injected = {
        "torch": torch_mod,
        "omni_xpu_kernel": omni_pkg,
        "comfy": comfy_mod,
        "comfy.model_management": mm_mod,
        "comfy.ops": ops_mod,
        pkg_name: pkg_mod,
        f"{pkg_name}.probe": probe_mod,
        f"{pkg_name}.patches": patches_mod,
        f"{pkg_name}.patches.debug": debug_mod,
        f"{pkg_name}.adapters": adapters_mod,
    }
    for name, module in injected.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.adapters.norm", str(NORM_PY)
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.adapters.norm", mod)
    spec.loader.exec_module(mod)

    ok, err = mod.apply()
    return types.SimpleNamespace(
        mod=mod,
        ok=ok,
        err=err,
        RMSNorm=FakeRMSNorm,
        torch=torch_mod,
        xpu=FakeDevice("xpu", 0),
        cpu=FakeDevice("cpu", 0),
        tracker=tracker,
        calls=calls,
        uncast_calls=uncast_calls,
    )


def test_weightless_and_mismatched_fallbacks_do_zero_contiguous_copies(monkeypatch):
    """Fallback paths in _rn_cast and _rn_fwd must not materialize non-contiguous views."""
    h = make_harness(monkeypatch, target="bmg")
    assert h.ok
    assert h.mod._allow_noncontiguous_rms is True

    cases = [
        ("weightless_1792_fp16", (1, 1792, 32, 64), h.torch.float16, None),
        ("weightless_32768_bf16", (1, 32768, 32, 64), h.torch.bfloat16, None),
        (
            "mismatched_weight_fp16",
            (1, 128, 64),
            h.torch.float16,
            FakeTensor((32,), None, h.torch.float16, h.xpu, tag="w32"),
        ),
    ]

    for label, shape, dtype, weight in cases:
        # _rn_cast path
        h.tracker.reset()
        h.calls.clear()
        h.uncast_calls.clear()
        rn_cast = h.RMSNorm((shape[-1],), weight=weight, eps=1e-6)
        x = make_noncontiguous_xpu_tensor(
            shape, dtype=dtype, device=h.xpu, tracker=h.tracker, tag=label
        )
        out = rn_cast.forward_comfy_cast_weights(x)
        assert out.tag == "torch_rms_norm", label
        assert out.shape == shape, label
        assert h.tracker.contiguous_calls == 0, label
        assert h.tracker.copied_bytes == 0, label
        assert h.tracker.peak_live_fallback_bytes == 0, label
        assert "omni.rms_norm" not in h.calls, label
        assert len(h.uncast_calls) == 1, label

        # _rn_fwd path
        h.tracker.reset()
        h.calls.clear()
        rn_fwd = h.RMSNorm((shape[-1],), weight=weight, eps=1e-6)
        x = make_noncontiguous_xpu_tensor(
            shape, dtype=dtype, device=h.xpu, tracker=h.tracker, tag=label
        )
        out = rn_fwd.forward(x)
        assert out.tag == "orig_rn_fwd", label
        assert out.shape == shape, label
        assert h.tracker.contiguous_calls == 0, label
        assert h.tracker.copied_bytes == 0, label
        assert h.tracker.peak_live_fallback_bytes == 0, label
        assert "omni.rms_norm" not in h.calls, label


def test_chunked_weightless_routes_without_calling_rms_input_2d(monkeypatch):
    """Chunked weightless >4 GiB contiguous inputs skip _rms_input_2d in both wrappers."""
    h = make_harness(monkeypatch, target="bmg")
    assert h.ok

    rms_input_2d_calls = {"count": 0}
    orig_rms_input_2d = h.mod._rms_input_2d

    def spy_rms_input_2d(x):
        rms_input_2d_calls["count"] += 1
        return orig_rms_input_2d(x)

    monkeypatch.setattr(h.mod, "_rms_input_2d", spy_rms_input_2d)

    # (1, 65537, 32, 1024) fp16 = 4,295,032,832 bytes (> 4 GiB)
    huge_shape = (1, 65537, 32, 1024)
    x = FakeTensor(
        huge_shape,
        None,
        h.torch.float16,
        h.xpu,
        contiguous=True,
        tracker=h.tracker,
        tag="huge_weightless",
    )
    assert x.numel() * x.element_size() > h.mod._RMS_CHUNK_THRESHOLD_BYTES

    # _rn_cast
    h.calls.clear()
    h.uncast_calls.clear()
    rn_cast = h.RMSNorm((1024,), weight=None, eps=1e-6)
    out_cast = rn_cast.forward_comfy_cast_weights(x)
    assert out_cast.shape == huge_shape
    assert rms_input_2d_calls["count"] == 0
    assert "torch.nn.functional.rms_norm" in h.calls
    assert "omni.rms_norm" not in h.calls
    assert len(h.uncast_calls) == 1

    # _rn_fwd
    h.calls.clear()
    rn_fwd = h.RMSNorm((1024,), weight=None, eps=1e-6)
    out_fwd = rn_fwd.forward(x)
    assert out_fwd.shape == huge_shape
    assert rms_input_2d_calls["count"] == 0
    assert "torch.nn.functional.rms_norm" in h.calls
    assert "omni.rms_norm" not in h.calls
    assert "orig_rn_fwd" not in h.calls


def test_eligible_weighted_noncontiguous_uses_esimd_with_single_copy(monkeypatch):
    """Eligible weighted non-contiguous inputs still materialize once and run ESIMD."""
    h = make_harness(monkeypatch, target="bmg")
    assert h.ok

    rms_input_2d_calls = {"count": 0}
    orig_rms_input_2d = h.mod._rms_input_2d

    def spy_rms_input_2d(x):
        rms_input_2d_calls["count"] += 1
        return orig_rms_input_2d(x)

    monkeypatch.setattr(h.mod, "_rms_input_2d", spy_rms_input_2d)

    shape = (1, 1792, 32, 64)
    weight = FakeTensor((64,), None, h.torch.float16, h.xpu, tag="w64")

    # _rn_cast
    h.tracker.reset()
    h.calls.clear()
    h.uncast_calls.clear()
    rms_input_2d_calls["count"] = 0
    x = make_noncontiguous_xpu_tensor(
        shape, dtype=h.torch.float16, device=h.xpu, tracker=h.tracker, tag="q_proj"
    )
    rn_cast = h.RMSNorm((64,), weight=weight, eps=1e-6)
    out = rn_cast.forward_comfy_cast_weights(x)
    assert out.tag == "omni_rms_norm"
    assert out.shape == shape
    assert rms_input_2d_calls["count"] == 1
    assert h.tracker.contiguous_calls == 1
    assert "omni.rms_norm" in h.calls
    assert len(h.uncast_calls) == 1

    # _rn_fwd
    h.tracker.reset()
    h.calls.clear()
    rms_input_2d_calls["count"] = 0
    x = make_noncontiguous_xpu_tensor(
        shape, dtype=h.torch.float16, device=h.xpu, tracker=h.tracker, tag="k_proj"
    )
    rn_fwd = h.RMSNorm((64,), weight=weight, eps=1e-6)
    out = rn_fwd.forward(x)
    assert out.tag == "omni_rms_norm"
    assert out.shape == shape
    assert rms_input_2d_calls["count"] == 1
    assert h.tracker.contiguous_calls == 1
    assert "omni.rms_norm" in h.calls


def test_edge_cases_low_ndim_none_and_ineligible_rms_input_2d(monkeypatch):
    """Guard 0-D/1-D/None inputs and preserve fallback when _rms_input_2d returns None."""
    h = make_harness(monkeypatch, target="bmg")
    assert h.ok

    weight64 = FakeTensor((64,), None, h.torch.float16, h.xpu, tag="w64")

    # 0-D and 1-D inputs must not raise IndexError and must not copy
    for shape in [(), (64,)]:
        h.tracker.reset()
        h.uncast_calls.clear()
        x = FakeTensor(shape, None, h.torch.float16, h.xpu, contiguous=False, tracker=h.tracker)
        rn_cast = h.RMSNorm((64,), weight=weight64, eps=1e-6)
        assert rn_cast.forward_comfy_cast_weights(x).tag == "torch_rms_norm"
        assert len(h.uncast_calls) == 1
        assert h.tracker.contiguous_calls == 0

        rn_fwd = h.RMSNorm((64,), weight=weight64, eps=1e-6)
        assert rn_fwd.forward(x).tag == "orig_rn_fwd"
        assert h.tracker.contiguous_calls == 0

    # input=None in _rn_fwd falls back cleanly
    rn_none = h.RMSNorm((64,), weight=weight64, eps=1e-6)
    assert rn_none.forward(input=None) is None

    # Eligible weight on CPU tensor -> _rms_input_2d returns None -> fallback
    x_cpu = make_noncontiguous_xpu_tensor(
        (1, 16, 64), dtype=h.torch.float16, device=h.cpu, tracker=h.tracker
    )
    h.tracker.reset()
    h.uncast_calls.clear()
    assert h.RMSNorm((64,), weight=weight64).forward_comfy_cast_weights(x_cpu).tag == "torch_rms_norm"
    assert len(h.uncast_calls) == 1
    assert h.RMSNorm((64,), weight=weight64).forward(x_cpu).tag == "orig_rn_fwd"
    assert h.tracker.contiguous_calls == 0

    # Eligible weight with unsupported hidden size (h=48, not % 32 == 0) -> fallback
    weight48 = FakeTensor((48,), None, h.torch.float16, h.xpu, tag="w48")
    x_h48 = make_noncontiguous_xpu_tensor(
        (1, 16, 48), dtype=h.torch.float16, device=h.xpu, tracker=h.tracker
    )
    h.tracker.reset()
    assert h.RMSNorm((48,), weight=weight48).forward_comfy_cast_weights(x_h48).tag == "torch_rms_norm"
    assert h.RMSNorm((48,), weight=weight48).forward(x_h48).tag == "orig_rn_fwd"
    assert h.tracker.contiguous_calls == 0

    # Eligible weight with non-unit trailing stride -> fallback without copying
    x_strided = make_noncontiguous_xpu_tensor(
        (1, 16, 64),
        dtype=h.torch.float16,
        device=h.xpu,
        tracker=h.tracker,
        trailing_stride=2,
    )
    h.tracker.reset()
    assert h.RMSNorm((64,), weight=weight64).forward_comfy_cast_weights(x_strided).tag == "torch_rms_norm"
    assert h.RMSNorm((64,), weight=weight64).forward(x_strided).tag == "orig_rn_fwd"
    assert h.tracker.contiguous_calls == 0

    # OMNIXPU_NORM_STRICT_VIEWS=1 rejects non-Lumina non-contiguous views -> fallback
    h_strict = make_harness(
        monkeypatch, target="bmg", env={"OMNIXPU_NORM_STRICT_VIEWS": "1"}
    )
    assert h_strict.ok
    w_strict = FakeTensor((64,), None, h_strict.torch.float16, h_strict.xpu, tag="w64")
    x_non_lumina = make_noncontiguous_xpu_tensor(
        (1, 1792, 32, 64),
        dtype=h_strict.torch.float16,
        device=h_strict.xpu,
        tracker=h_strict.tracker,
    )
    assert (
        h_strict.RMSNorm((64,), weight=w_strict)
        .forward_comfy_cast_weights(x_non_lumina)
        .tag
        == "torch_rms_norm"
    )
    assert h_strict.RMSNorm((64,), weight=w_strict).forward(x_non_lumina).tag == "orig_rn_fwd"
    assert h_strict.tracker.contiguous_calls == 0


def test_rn_fwd_delegates_to_rn_cast_when_cast_weights_enabled(monkeypatch):
    """_rn_fwd keeps cast-weights delegation to _rn_cast with uncast lifecycle."""
    h = make_harness(monkeypatch, target="bmg")
    assert h.ok

    shape = (1, 1792, 32, 64)
    x = make_noncontiguous_xpu_tensor(
        shape, dtype=h.torch.float16, device=h.xpu, tracker=h.tracker
    )
    rn = h.RMSNorm((64,), weight=None, eps=1e-6, comfy_cast_weights=True)
    out = rn.forward(x)
    assert out.tag == "torch_rms_norm"
    assert h.tracker.contiguous_calls == 0
    assert len(h.uncast_calls) == 1
