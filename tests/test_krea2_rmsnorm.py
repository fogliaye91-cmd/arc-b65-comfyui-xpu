"""Unit and regression tests for Krea2 RMSNorm fp32 weight caching and fused cast."""

from __future__ import annotations

import gc
import importlib.util
import sys
import types
from pathlib import Path

import pytest

NORM_PY = (
    Path(__file__).resolve().parent.parent
    / "overlays"
    / "ComfyUI-OmniXPU"
    / "adapters"
    / "norm.py"
)

CACHE_ATTR = "_omnixpu_krea2_fp32_weight_cache"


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

    def __repr__(self) -> str:
        return f"FakeDevice({self.type!r}, {self.index!r})"


class FakeTensor:
    _next_ptr = 0x10000

    def __init__(
        self,
        shape,
        *,
        dtype="torch.bfloat16",
        device=None,
        requires_grad=False,
        contiguous=True,
        stride=None,
        data_ptr=None,
        version=0,
        value=1.0,
        op_log=None,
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
        self._contiguous = contiguous
        if data_ptr is None:
            FakeTensor._next_ptr += 0x1000
            data_ptr = FakeTensor._next_ptr
        self._data_ptr = data_ptr
        self._version = version
        self.value = value
        self.op_log = op_log if op_log is not None else []
        self.tag = tag

    @property
    def is_xpu(self) -> bool:
        return self.device.type == "xpu"

    def data_ptr(self) -> int:
        return self._data_ptr

    def stride(self, dim=None):
        if dim is None:
            return self._stride
        return self._stride[dim]

    def is_contiguous(self) -> bool:
        return self._contiguous

    def numel(self) -> int:
        total = 1
        for d in self.shape:
            total *= d
        return total

    def element_size(self) -> int:
        return 4 if self.dtype == "torch.float32" else 2

    def mutate_inplace(self, new_value: float) -> None:
        self.value = new_value
        self._version += 1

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

    def float(self):
        self.op_log.append(("float", self.tag, self._contiguous))
        # PyTorch's .float() preserves non-contiguous layout on non-contiguous views.
        return FakeTensor(
            self.shape,
            dtype="torch.float32",
            device=self.device,
            requires_grad=self.requires_grad,
            contiguous=self._contiguous,
            stride=self._stride,
            value=self.value,
            op_log=self.op_log,
            tag=f"{self.tag}.float",
        )

    def contiguous(self):
        self.op_log.append(("contiguous", self.tag, self._contiguous))
        if self._contiguous:
            return self
        return FakeTensor(
            self.shape,
            dtype=self.dtype,
            device=self.device,
            requires_grad=self.requires_grad,
            contiguous=True,
            value=self.value,
            op_log=self.op_log,
            tag=f"{self.tag}.contiguous",
        )

    def to(self, dtype=None, device=None, memory_format=None):
        target_dtype = dtype if dtype is not None else self.dtype
        target_device = device if device is not None else self.device
        force_contig = memory_format == "torch.contiguous_format"
        self.op_log.append(
            ("to", self.tag, target_dtype, target_device, memory_format)
        )
        if (
            target_dtype == self.dtype
            and target_device == self.device
            and (not force_contig or self._contiguous)
        ):
            return self
        new_contig = True if force_contig else self._contiguous
        new_stride = None if new_contig else self._stride
        return FakeTensor(
            self.shape,
            dtype=target_dtype,
            device=target_device,
            requires_grad=self.requires_grad,
            contiguous=new_contig,
            stride=new_stride,
            value=self.value,
            op_log=self.op_log,
            tag=f"{self.tag}.to",
        )

    def reshape(self, *shape):
        new_shape = self._resolve_shape(shape)
        self.op_log.append(("reshape", self.tag, new_shape, self._contiguous))
        return FakeTensor(
            new_shape,
            dtype=self.dtype,
            device=self.device,
            requires_grad=self.requires_grad,
            contiguous=self._contiguous,
            value=self.value,
            op_log=self.op_log,
            tag=f"{self.tag}.reshape",
        )

    def __add__(self, other):
        self.op_log.append(("add", self.tag, other))
        return FakeTensor(
            self.shape,
            dtype=self.dtype,
            device=self.device,
            requires_grad=self.requires_grad,
            contiguous=self._contiguous,
            value=self.value + other,
            op_log=self.op_log,
            tag=f"{self.tag}+1",
        )


def make_harness(monkeypatch, *, env=None, in_training=False):
    """Load norm.py in an isolated fake environment and call apply()."""
    env = env or {}
    monkeypatch.delenv("OMNIXPU_KREA2_RMSNORM", raising=False)
    for k, v in env.items():
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)

    events = {
        "cast_to": [],
        "omni_rms_norm": [],
        "torch_rms_norm": [],
    }

    torch_mod = types.ModuleType("torch")
    torch_mod.float16 = "torch.float16"
    torch_mod.bfloat16 = "torch.bfloat16"
    torch_mod.float32 = "torch.float32"
    torch_mod.contiguous_format = "torch.contiguous_format"

    def _torch_rms_norm(x, normalized_shape, weight=None, eps=1e-6):
        events["torch_rms_norm"].append(
            {
                "x": x,
                "normalized_shape": normalized_shape,
                "weight": weight,
                "eps": eps,
            }
        )
        return FakeTensor(
            x.shape,
            dtype=x.dtype,
            device=x.device,
            contiguous=True,
            value=weight.value if weight is not None else x.value,
            op_log=x.op_log,
            tag="torch_rms_out",
        )

    torch_nn = types.ModuleType("torch.nn")
    torch_nn_functional = types.ModuleType("torch.nn.functional")
    torch_nn_functional.rms_norm = _torch_rms_norm
    torch_nn_functional.layer_norm = lambda x, *a, **kw: x
    torch_nn_functional.group_norm = lambda x, *a, **kw: x
    torch_nn.functional = torch_nn_functional
    torch_mod.nn = torch_nn

    class FakeOmniNorm:
        @staticmethod
        def rms_norm(weight, x, eps):
            events["omni_rms_norm"].append(
                {
                    "weight": weight,
                    "x": x,
                    "eps": eps,
                }
            )
            return FakeTensor(
                x.shape,
                dtype=x.dtype,
                device=x.device,
                contiguous=True,
                value=weight.value,
                op_log=x.op_log,
                tag="omni_rms_out",
            )

        @staticmethod
        def layer_norm(x, weight, bias, eps):
            return x

    omni_pkg = types.ModuleType("omni_xpu_kernel")
    omni_pkg.__xpu_target__ = "bmg"

    comfy_mod = types.ModuleType("comfy")
    mm_mod = types.ModuleType("comfy.model_management")
    mm_mod.in_training = in_training

    def _cast_to(tensor, dtype=None, device=None):
        events["cast_to"].append(
            {"tensor": tensor, "dtype": dtype, "device": device}
        )
        return FakeTensor(
            tensor.shape,
            dtype=dtype if dtype is not None else tensor.dtype,
            device=device if device is not None else tensor.device,
            requires_grad=tensor.requires_grad,
            contiguous=True,
            value=tensor.value,
            op_log=tensor.op_log,
            tag=f"cast({tensor.tag})",
        )

    mm_mod.cast_to = _cast_to
    comfy_mod.model_management = mm_mod

    class _DummyLayerNorm:
        def forward_comfy_cast_weights(self, input):
            return input

        def forward(self, input):
            return input

    class _DummyRMSNorm:
        def forward_comfy_cast_weights(self, input):
            return input

        def forward(self, input):
            return input

    ops_mod = types.ModuleType("comfy.ops")
    ops_mod.cast_bias_weight = lambda self, x, offloadable=True: (None, None, None)
    ops_mod.uncast_bias_weight = lambda self, w, b, s: None
    ops_mod.disable_weight_init = types.SimpleNamespace(
        LayerNorm=_DummyLayerNorm,
        RMSNorm=_DummyRMSNorm,
    )
    comfy_mod.ops = ops_mod

    rmsnorm_mod = types.ModuleType("comfy.rmsnorm")
    rmsnorm_mod.rms_norm = lambda x, weight=None, eps=1e-6: x

    class FakeKrea2RMSNorm:
        def __init__(self, scale, eps=1e-6):
            self.scale = scale
            self.eps = eps
            self._buffers = {}

        def register_buffer(self, name, tensor):
            self._buffers[name] = tensor

        def named_buffers(self):
            return list(self._buffers.items())

        def state_dict(self):
            out = {"scale": self.scale}
            out.update(self._buffers)
            return out

        def forward(self, x):
            return ("orig_forward", x)

    ldm_mod = types.ModuleType("comfy.ldm")
    krea2_mod = types.ModuleType("comfy.ldm.krea2")
    krea2_model_mod = types.ModuleType("comfy.ldm.krea2.model")
    krea2_model_mod.RMSNorm = FakeKrea2RMSNorm
    krea2_mod.model = krea2_model_mod
    ldm_mod.krea2 = krea2_mod
    comfy_mod.ldm = ldm_mod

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
        "torch.nn": torch_nn,
        "torch.nn.functional": torch_nn_functional,
        "omni_xpu_kernel": omni_pkg,
        "comfy": comfy_mod,
        "comfy.model_management": mm_mod,
        "comfy.ops": ops_mod,
        "comfy.rmsnorm": rmsnorm_mod,
        "comfy.ldm": ldm_mod,
        "comfy.ldm.krea2": krea2_mod,
        "comfy.ldm.krea2.model": krea2_model_mod,
        pkg_name: pkg_mod,
        f"{pkg_name}.probe": probe_mod,
        f"{pkg_name}.patches": patches_mod,
        f"{pkg_name}.patches.debug": debug_mod,
        f"{pkg_name}.adapters": adapters_mod,
    }
    for name, mod in injected.items():
        monkeypatch.setitem(sys.modules, name, mod)

    spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.adapters.norm", NORM_PY
    )
    norm_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.adapters.norm", norm_mod)
    spec.loader.exec_module(norm_mod)

    ok, err = norm_mod.apply()
    assert ok is True and err is None

    return types.SimpleNamespace(
        norm_mod=norm_mod,
        Krea2RMSNorm=FakeKrea2RMSNorm,
        mm=mm_mod,
        events=events,
    )


def test_weight_cache_reuses_fp32_weight_and_keeps_state_dict_clean(monkeypatch):
    h = make_harness(monkeypatch)
    scale_ops = []
    scale = FakeTensor(
        (128,),
        dtype="torch.bfloat16",
        device=FakeDevice("xpu", 0),
        value=0.25,
        op_log=scale_ops,
        tag="scale",
    )
    mod = h.Krea2RMSNorm(scale, eps=1e-6)

    x1 = FakeTensor((1, 16, 128), dtype="torch.bfloat16", device=FakeDevice("xpu", 0))
    x2 = FakeTensor((1, 16, 128), dtype="torch.bfloat16", device=FakeDevice("xpu", 0))

    out1 = mod.forward(x1)
    out2 = mod.forward(x2)

    assert len(h.events["cast_to"]) == 1
    assert scale_ops == [("add", "cast(scale)", 1.0)]
    assert len(h.events["omni_rms_norm"]) == 2
    w1 = h.events["omni_rms_norm"][0]["weight"]
    w2 = h.events["omni_rms_norm"][1]["weight"]
    assert w1 is w2
    assert w1.dtype == "torch.float32"
    assert w1.value == pytest.approx(1.25)
    assert out1.shape == (1, 16, 128)
    assert out1.dtype == "torch.bfloat16"
    assert out2.shape == (1, 16, 128)
    assert out2.dtype == "torch.bfloat16"

    # Private cache attribute must not pollute state_dict() or named_buffers().
    assert hasattr(mod, CACHE_ATTR)
    assert mod.named_buffers() == []
    assert list(mod.state_dict().keys()) == ["scale"]


def test_noncontiguous_attention_view_fuses_fp32_cast_and_contiguous_copy(monkeypatch):
    h = make_harness(monkeypatch)
    scale = FakeTensor((128,), dtype="torch.bfloat16", device=FakeDevice("xpu", 0))
    mod = h.Krea2RMSNorm(scale, eps=1e-6)

    x_ops = []
    # Krea-2 1024x1024 attention Q/K view: non-contiguous (1, 4192, 48, 128) bf16.
    x = FakeTensor(
        (1, 4192, 48, 128),
        dtype="torch.bfloat16",
        device=FakeDevice("xpu", 0),
        contiguous=False,
        stride=(4192 * 3 * 48 * 128, 3 * 48 * 128, 128, 1),
        op_log=x_ops,
        tag="q_view",
    )

    out = mod.forward(x)

    assert len(h.events["omni_rms_norm"]) == 1
    dispatched_x = h.events["omni_rms_norm"][0]["x"]
    assert dispatched_x.shape == (4192 * 48, 128)
    assert dispatched_x.dtype == "torch.float32"
    assert dispatched_x.is_contiguous() is True

    # Must use a single fused to(dtype=float32, memory_format=contiguous_format)
    # without calling .float() or .contiguous().
    op_names = [entry[0] for entry in x_ops]
    assert "float" not in op_names
    assert "contiguous" not in op_names
    assert x_ops[0] == (
        "to",
        "q_view",
        "torch.float32",
        FakeDevice("xpu", 0),
        "torch.contiguous_format",
    )
    assert out.shape == (1, 4192, 48, 128)
    assert out.dtype == "torch.bfloat16"


def test_cache_invalidates_on_parameter_replacement_including_recycled_data_ptr(
    monkeypatch,
):
    h = make_harness(monkeypatch)
    x = FakeTensor((1, 8, 128), dtype="torch.bfloat16", device=FakeDevice("xpu", 0))

    shared_ptr = 0xDEAD0000
    scale1 = FakeTensor(
        (128,),
        dtype="torch.bfloat16",
        device=FakeDevice("xpu", 0),
        data_ptr=shared_ptr,
        version=0,
        value=0.1,
        tag="scale1",
    )
    mod = h.Krea2RMSNorm(scale1)
    mod.forward(x)
    w1 = h.events["omni_rms_norm"][0]["weight"]

    # Drop all strong references to scale1 and allocate a replacement at the same
    # data_ptr/shape/dtype/device/version to exercise the weakref identity check.
    mod.scale = None
    del scale1
    gc.collect()

    mod.scale = FakeTensor(
        (128,),
        dtype="torch.bfloat16",
        device=FakeDevice("xpu", 0),
        data_ptr=shared_ptr,
        version=0,
        value=0.5,
        tag="scale2",
    )
    mod.forward(x)
    w2 = h.events["omni_rms_norm"][1]["weight"]

    assert len(h.events["cast_to"]) == 2
    assert w2 is not w1
    assert w1.value == pytest.approx(1.1)
    assert w2.value == pytest.approx(1.5)


def test_cache_invalidates_on_inplace_version_mutation(monkeypatch):
    h = make_harness(monkeypatch)
    x = FakeTensor((1, 8, 128), dtype="torch.bfloat16", device=FakeDevice("xpu", 0))
    scale = FakeTensor(
        (128,),
        dtype="torch.bfloat16",
        device=FakeDevice("xpu", 0),
        value=0.2,
        tag="scale",
    )
    mod = h.Krea2RMSNorm(scale)

    mod.forward(x)
    w1 = h.events["omni_rms_norm"][0]["weight"]

    scale.mutate_inplace(0.7)
    mod.forward(x)
    w2 = h.events["omni_rms_norm"][1]["weight"]

    assert len(h.events["cast_to"]) == 2
    assert w2 is not w1
    assert w1.value == pytest.approx(1.2)
    assert w2.value == pytest.approx(1.7)

    # Subsequent call without further mutation hits the updated cache.
    mod.forward(x)
    assert len(h.events["cast_to"]) == 2
    assert h.events["omni_rms_norm"][2]["weight"] is w2


def test_cache_bypasses_and_clears_on_device_offload(monkeypatch):
    h = make_harness(monkeypatch)
    x = FakeTensor((1, 8, 128), dtype="torch.bfloat16", device=FakeDevice("xpu", 0))
    mod = h.Krea2RMSNorm(
        FakeTensor(
            (128,),
            dtype="torch.bfloat16",
            device=FakeDevice("xpu", 0),
            value=0.3,
        )
    )

    # Prime the cache on XPU.
    mod.forward(x)
    assert hasattr(mod, CACHE_ATTR)
    assert len(h.events["cast_to"]) == 1

    # Simulate ModelPatcher.unpatch_model offloading scale to pinned CPU memory.
    mod.scale = FakeTensor(
        (128,),
        dtype="torch.bfloat16",
        device=FakeDevice("cpu", 0),
        value=0.3,
    )
    mod.forward(x)
    assert not hasattr(mod, CACHE_ATTR)
    assert len(h.events["cast_to"]) == 2

    # Repeated calls while offloaded must stay uncached.
    mod.forward(x)
    assert not hasattr(mod, CACHE_ATTR)
    assert len(h.events["cast_to"]) == 3


def test_cache_bypasses_and_clears_in_training_or_requires_grad(monkeypatch):
    h = make_harness(monkeypatch)
    x = FakeTensor((1, 8, 128), dtype="torch.bfloat16", device=FakeDevice("xpu", 0))
    scale = FakeTensor(
        (128,),
        dtype="torch.bfloat16",
        device=FakeDevice("xpu", 0),
        requires_grad=False,
        value=0.4,
    )
    mod = h.Krea2RMSNorm(scale)

    # Prime cache in inference mode.
    mod.forward(x)
    assert hasattr(mod, CACHE_ATTR)
    assert len(h.events["cast_to"]) == 1

    # Case 1: scale.requires_grad becomes True.
    scale.requires_grad = True
    mod.forward(x)
    assert not hasattr(mod, CACHE_ATTR)
    assert len(h.events["cast_to"]) == 2

    # Re-prime in inference mode.
    scale.requires_grad = False
    mod.forward(x)
    assert hasattr(mod, CACHE_ATTR)
    assert len(h.events["cast_to"]) == 3

    # Case 2: comfy.model_management.in_training becomes True.
    h.mm.in_training = True
    mod.forward(x)
    assert not hasattr(mod, CACHE_ATTR)
    assert len(h.events["cast_to"]) == 4


def test_fallback_path_and_opt_out_env_var(monkeypatch):
    # Non-XPU / ineligible hidden dim falls back to torch.nn.functional.rms_norm.
    h = make_harness(monkeypatch)
    cpu_scale = FakeTensor((40,), dtype="torch.bfloat16", device=FakeDevice("cpu", 0))
    mod = h.Krea2RMSNorm(cpu_scale, eps=1e-5)
    x_cpu = FakeTensor((2, 40), dtype="torch.bfloat16", device=FakeDevice("cpu", 0))

    out = mod.forward(x_cpu)
    assert len(h.events["omni_rms_norm"]) == 0
    assert len(h.events["torch_rms_norm"]) == 1
    assert h.events["torch_rms_norm"][0]["normalized_shape"] == (40,)
    assert h.events["torch_rms_norm"][0]["eps"] == 1e-5
    assert out.dtype == "torch.bfloat16"

    # OMNIXPU_KREA2_RMSNORM=0 leaves Krea2RMSNorm.forward untouched.
    h_disabled = make_harness(monkeypatch, env={"OMNIXPU_KREA2_RMSNORM": "0"})
    mod_disabled = h_disabled.Krea2RMSNorm(cpu_scale)
    assert mod_disabled.forward(x_cpu) == ("orig_forward", x_cpu)
