"""Unit and stream-drain regression tests for fixes/xpu_pinned_memory.py."""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest

PINNED_PY = (
    Path(__file__).resolve().parent.parent
    / "overlays"
    / "ComfyUI-OmniXPU"
    / "fixes"
    / "xpu_pinned_memory.py"
)


class FakeDevice:
    __slots__ = ("type", "index")

    def __init__(self, device: str | FakeDevice = "cpu", index: int | None = None):
        if isinstance(device, FakeDevice):
            self.type = device.type
            self.index = device.index
        elif ":" in str(device):
            t, idx = str(device).split(":", 1)
            self.type = t
            self.index = int(idx)
        else:
            self.type = str(device)
            self.index = index

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            other = FakeDevice(other)
        return (
            isinstance(other, FakeDevice)
            and self.type == other.type
            and self.index == other.index
        )

    def __repr__(self) -> str:
        if self.index is None:
            return f"FakeDevice({self.type!r})"
        return f"FakeDevice({self.type!r}, {self.index})"


class StreamTracker:
    """Tracks async vs blocking D2H transfers and stream drains on an in-order XPU stream."""

    def __init__(self):
        self.async_d2h_copies = 0
        self.blocking_d2h_copies = 0
        self.explicit_syncs = 0
        self.stream_drains = 0
        self.pending_async_ops = 0

    def record_d2h_copy(self, *, non_blocking: bool, pinned: bool):
        if non_blocking and pinned:
            self.async_d2h_copies += 1
            self.pending_async_ops += 1
        else:
            self.blocking_d2h_copies += 1
            # A blocking D2H copy on an in-order XPU stream drains preceding async ops.
            if self.pending_async_ops > 0:
                self.stream_drains += 1
                self.pending_async_ops = 0

    def synchronize(self):
        self.explicit_syncs += 1
        if self.pending_async_ops > 0:
            self.stream_drains += 1
            self.pending_async_ops = 0


class FakeTensor:
    """Minimal torch.Tensor stand-in that tracks pinned D2H copies and blocking .to()."""

    def __init__(
        self,
        data: Any,
        *,
        shape: tuple[int, ...] | None = None,
        dtype: str = "torch.float32",
        device: str | FakeDevice = "cpu",
        pinned: bool = False,
        tracker: StreamTracker | None = None,
    ):
        self.data = data
        if shape is None:
            if isinstance(data, list):
                self.shape = (len(data),)
            else:
                self.shape = ()
        else:
            self.shape = tuple(shape)
        self.dtype = dtype
        self.device = FakeDevice(device)
        self._pinned = pinned
        self._tracker = tracker

    def is_pinned(self) -> bool:
        return self._pinned

    def is_contiguous(self) -> bool:
        return True

    def copy_(self, src: FakeTensor, non_blocking: bool = False) -> FakeTensor:
        if src.device.type == "xpu" and self.device.type == "cpu":
            tracker = self._tracker or src._tracker
            if tracker is not None:
                tracker.record_d2h_copy(
                    non_blocking=bool(non_blocking),
                    pinned=self._pinned,
                )
        self.data = list(src.data) if isinstance(src.data, list) else src.data
        return self

    def to(self, device: str | FakeDevice, non_blocking: bool = False) -> FakeTensor:
        target = FakeDevice(device)
        if self.device == target:
            return self
        out = FakeTensor(
            None,
            shape=self.shape,
            dtype=self.dtype,
            device=target,
            pinned=False,
            tracker=self._tracker,
        )
        out.copy_(self, non_blocking=non_blocking)
        return out


@dataclasses.dataclass
class FakeBaseLayoutParams:
    """Mirrors comfy_kitchen.tensor.base.BaseLayoutParams."""

    scale: FakeTensor
    orig_dtype: str = "torch.bfloat16"
    orig_shape: tuple[int, ...] = (16, 16)

    def _tensor_fields(self) -> list[str]:
        return ["scale"]

    def to_device(self, device: str | FakeDevice):
        updates = {}
        for name in self._tensor_fields():
            val = getattr(self, name)
            if isinstance(val, FakeTensor):
                updates[name] = val.to(device)
        return dataclasses.replace(self, **updates)


@dataclasses.dataclass
class FakeSVDQuantParams(FakeBaseLayoutParams):
    """Mirrors TensorCoreSVDQuantW4A4Layout.Params (4 tensor fields + metadata)."""

    proj_down: FakeTensor = None  # type: ignore[assignment]
    proj_up: FakeTensor = None  # type: ignore[assignment]
    smooth_factor: FakeTensor = None  # type: ignore[assignment]
    act_unsigned: bool = False
    transposed: bool = False
    xpu_preconverted: bool = False
    xpu_scale_orig_dtype: str | None = None

    def _tensor_fields(self) -> list[str]:
        return ["scale", "proj_down", "proj_up", "smooth_factor"]


@dataclasses.dataclass
class FakeAsymW4A8Params(FakeBaseLayoutParams):
    """Mirrors AsymW4A8Int8Layout.Params (optional None codebook + empty scale)."""

    s_channel: FakeTensor = None  # type: ignore[assignment]
    codebook: FakeTensor | None = None
    mma_packed: bool = False

    def _tensor_fields(self) -> list[str]:
        return ["scale", "s_channel", "codebook"]


class FakeQuantizedTensor(FakeTensor):
    """Minimal QuantizedTensor stand-in with _qdata, _params, and _copy_with."""

    def __init__(self, qdata: FakeTensor, params: Any):
        super().__init__(
            qdata.data,
            shape=qdata.shape,
            dtype=qdata.dtype,
            device=qdata.device,
            pinned=qdata.is_pinned(),
            tracker=qdata._tracker,
        )
        self._qdata = qdata
        self._params = params

    def _copy_with(self, *, qdata=None, params=None, clone_params=True):
        new_qdata = self._qdata if qdata is None else qdata
        new_params = self._params if params is None else params
        return FakeQuantizedTensor(new_qdata, new_params)


class FakeModel:
    """Minimal nn.Module stand-in for _offload_to_pinned."""

    def __init__(
        self,
        params: dict[str, FakeTensor] | None = None,
        buffers: dict[str, FakeTensor] | None = None,
    ):
        self._parameters = dict(params or {})
        self._buffers = dict(buffers or {})

    def named_parameters(self):
        return list(self._parameters.items())

    def named_buffers(self):
        return list(self._buffers.items())


def make_harness(monkeypatch, *, install_comfy_kitchen_base: bool = False):
    """Load xpu_pinned_memory.py in an isolated fake torch + comfy environment."""
    monkeypatch.setenv("OMNIXPU_PIN_MEMORY", "1")
    tracker = StreamTracker()

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = FakeTensor
    torch_mod.device = FakeDevice
    torch_mod.float32 = "torch.float32"
    torch_mod.float16 = "torch.float16"
    torch_mod.bfloat16 = "torch.bfloat16"
    torch_mod.int8 = "torch.int8"
    torch_mod.float8_e4m3fn = "torch.float8_e4m3fn"

    def _empty(*shape, dtype="torch.float32", device="cpu", pin_memory=False):
        return FakeTensor(
            [],
            shape=tuple(shape),
            dtype=dtype,
            device=device,
            pinned=bool(pin_memory),
            tracker=tracker,
        )

    def _empty_like(t, *, device=None, pin_memory=False):
        return FakeTensor(
            None,
            shape=t.shape,
            dtype=t.dtype,
            device=t.device if device is None else device,
            pinned=bool(pin_memory),
            tracker=tracker,
        )

    torch_mod.empty = _empty
    torch_mod.empty_like = _empty_like
    torch_mod.xpu = types.SimpleNamespace(synchronize=tracker.synchronize)

    comfy_mod = types.ModuleType("comfy")
    mm_mod = types.ModuleType("comfy.model_management")
    mm_mod.MAX_PINNED_MEMORY = -1
    mm_mod.PINNED_MEMORY = {}
    mm_mod.TOTAL_PINNED_MEMORY = 0
    mm_mod.PINNING_ALLOWED_TYPES = {"FakeTensor", "FakeQuantizedTensor"}
    mm_mod.get_total_memory = lambda dev: 64 * 1024**3
    mm_mod.get_disk_swap_total = lambda: 0
    mm_mod.is_device_cpu = lambda dev: FakeDevice(dev).type == "cpu"

    sysmem_mod = types.ModuleType("comfy.system_memory")
    sysmem_mod.cgroup_memory_limit = lambda: None
    comfy_mod.system_memory = sysmem_mod

    mem_mod = types.ModuleType("comfy.memory_management")
    mem_mod.RAM_CACHE_HEADROOM = 0
    mem_mod.extra_ram_release = lambda headroom: None
    comfy_mod.memory_management = mem_mod

    orig_unpatch_calls = []

    class FakeModelPatcher:
        def __init__(self, model):
            self.model = model

        def unpatch_model(self, device_to=None, unpatch_weights=True):
            orig_unpatch_calls.append((device_to, unpatch_weights))
            return "unpatched"

    mp_mod = types.ModuleType("comfy.model_patcher")
    mp_mod.ModelPatcher = FakeModelPatcher

    utils_mod = types.ModuleType("comfy.utils")

    def _set_attr_param(model, name, value):
        model._parameters[name] = value

    def _set_attr(model, name, value):
        model._buffers[name] = value

    utils_mod.set_attr_param = _set_attr_param
    utils_mod.set_attr = _set_attr
    comfy_mod.utils = utils_mod

    cli_mod = types.ModuleType("comfy.cli_args")
    cli_mod.args = types.SimpleNamespace(disable_pinned_memory=False)

    injected = {
        "torch": torch_mod,
        "comfy": comfy_mod,
        "comfy.model_management": mm_mod,
        "comfy.system_memory": sysmem_mod,
        "comfy.memory_management": mem_mod,
        "comfy.model_patcher": mp_mod,
        "comfy.utils": utils_mod,
        "comfy.cli_args": cli_mod,
    }
    if install_comfy_kitchen_base:
        ck_mod = types.ModuleType("comfy_kitchen")
        ck_tensor_mod = types.ModuleType("comfy_kitchen.tensor")
        ck_base_mod = types.ModuleType("comfy_kitchen.tensor.base")
        ck_base_mod.BaseLayoutParams = FakeBaseLayoutParams
        injected["comfy_kitchen"] = ck_mod
        injected["comfy_kitchen.tensor"] = ck_tensor_mod
        injected["comfy_kitchen.tensor.base"] = ck_base_mod
    else:
        monkeypatch.delitem(sys.modules, "comfy_kitchen.tensor.base", raising=False)

    for name, module in injected.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location(
        "ComfyUI-OmniXPU.fixes.xpu_pinned_memory", str(PINNED_PY)
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "ComfyUI-OmniXPU.fixes.xpu_pinned_memory", mod)
    spec.loader.exec_module(mod)

    ok, err = mod.apply()
    assert ok and err is None

    return types.SimpleNamespace(
        mod=mod,
        torch=torch_mod,
        tracker=tracker,
        ModelPatcher=mp_mod.ModelPatcher,
        orig_unpatch_calls=orig_unpatch_calls,
    )


def _xpu_tensor(tracker, data, shape=None, dtype="torch.float32"):
    return FakeTensor(
        data, shape=shape, dtype=dtype, device="xpu:0", pinned=False, tracker=tracker
    )


def _cpu_tensor(tracker, data, shape=None, dtype="torch.float32", pinned=False):
    return FakeTensor(
        data, shape=shape, dtype=dtype, device="cpu", pinned=pinned, tracker=tracker
    )


def test_single_field_layout_copies_params_async_pinned(monkeypatch):
    h = make_harness(monkeypatch)
    qdata = _xpu_tensor(h.tracker, [1, 2, 3, 4], shape=(2, 2), dtype="torch.int8")
    scale = _xpu_tensor(h.tracker, [0.5, 0.25], shape=(2,), dtype="torch.float32")
    params = FakeBaseLayoutParams(
        scale=scale, orig_dtype="torch.bfloat16", orig_shape=(2, 2)
    )
    qt = FakeQuantizedTensor(qdata, params)

    moved = h.mod._to_pinned_cpu(qt)

    assert h.tracker.blocking_d2h_copies == 0
    assert h.tracker.async_d2h_copies == 2
    assert h.tracker.stream_drains == 0
    assert moved._qdata.device == FakeDevice("cpu")
    assert moved._qdata.is_pinned()
    assert moved._qdata.data == [1, 2, 3, 4]
    assert moved._params is not params
    assert moved._params.scale.device == FakeDevice("cpu")
    assert moved._params.scale.is_pinned()
    assert moved._params.scale.data == [0.5, 0.25]
    assert moved._params.orig_dtype == "torch.bfloat16"
    assert moved._params.orig_shape == (2, 2)
    # Source params remain untouched on XPU
    assert params.scale.device == FakeDevice("xpu:0")


def test_multi_field_svdquant_layout_preserves_metadata_and_copies_all_fields(
    monkeypatch,
):
    h = make_harness(monkeypatch)
    qdata = _xpu_tensor(h.tracker, [10, 20], shape=(2,), dtype="torch.int8")
    params = FakeSVDQuantParams(
        scale=_xpu_tensor(h.tracker, [1.0, 2.0], shape=(2,), dtype="torch.float16"),
        orig_dtype="torch.bfloat16",
        orig_shape=(64, 64),
        proj_down=_xpu_tensor(h.tracker, [3.0, 4.0], shape=(2,), dtype="torch.bfloat16"),
        proj_up=_xpu_tensor(h.tracker, [5.0, 6.0], shape=(2,), dtype="torch.bfloat16"),
        smooth_factor=_xpu_tensor(h.tracker, [7.0, 8.0], shape=(2,), dtype="torch.bfloat16"),
        act_unsigned=True,
        transposed=True,
        xpu_preconverted=True,
        xpu_scale_orig_dtype="torch.bfloat16",
    )
    qt = FakeQuantizedTensor(qdata, params)

    moved = h.mod._to_pinned_cpu(qt)

    assert h.tracker.blocking_d2h_copies == 0
    assert h.tracker.async_d2h_copies == 5  # qdata + 4 param tensors
    for field_name, expected in [
        ("scale", [1.0, 2.0]),
        ("proj_down", [3.0, 4.0]),
        ("proj_up", [5.0, 6.0]),
        ("smooth_factor", [7.0, 8.0]),
    ]:
        t = getattr(moved._params, field_name)
        assert t.device == FakeDevice("cpu")
        assert t.is_pinned()
        assert t.data == expected
        # Source object was not mutated
        assert getattr(params, field_name).device == FakeDevice("xpu:0")

    assert moved._params.orig_dtype == "torch.bfloat16"
    assert moved._params.orig_shape == (64, 64)
    assert moved._params.act_unsigned is True
    assert moved._params.transposed is True
    assert moved._params.xpu_preconverted is True
    assert moved._params.xpu_scale_orig_dtype == "torch.bfloat16"


def test_optional_none_empty_scalar_and_cpu_tensor_fields(monkeypatch):
    h = make_harness(monkeypatch)
    qdata = _xpu_tensor(h.tracker, [1, 2, 3], shape=(3,), dtype="torch.int8")
    empty_scale = _xpu_tensor(h.tracker, [], shape=(0,), dtype="torch.float8_e4m3fn")
    cpu_channel = _cpu_tensor(h.tracker, [1.0, 1.0], shape=(2,), dtype="torch.float32")
    params = FakeAsymW4A8Params(
        scale=empty_scale,
        orig_dtype="torch.bfloat16",
        orig_shape=(16, 256),
        s_channel=cpu_channel,
        codebook=None,
        mma_packed=True,
    )
    qt = FakeQuantizedTensor(qdata, params)

    moved = h.mod._to_pinned_cpu(qt)

    assert h.tracker.blocking_d2h_copies == 0
    # qdata + empty_scale copied; cpu_channel and None codebook skipped
    assert h.tracker.async_d2h_copies == 2
    assert moved._params.scale.device == FakeDevice("cpu")
    assert moved._params.scale.is_pinned()
    assert moved._params.scale.shape == (0,)
    assert moved._params.s_channel is cpu_channel
    assert moved._params.codebook is None
    assert moved._params.mma_packed is True

    # Scalar (0-d) XPU scale tensor
    scalar_scale = _xpu_tensor(h.tracker, 0.125, shape=(), dtype="torch.float32")
    scalar_params = FakeBaseLayoutParams(scale=scalar_scale)
    moved_scalar = h.mod._params_to_pinned_cpu(scalar_params)
    assert h.tracker.blocking_d2h_copies == 0
    assert h.tracker.async_d2h_copies == 3
    assert moved_scalar.scale.device == FakeDevice("cpu")
    assert moved_scalar.scale.is_pinned()
    assert moved_scalar.scale.shape == ()
    assert moved_scalar.scale.data == 0.125


def test_fallbacks_to_params_to_device_cpu(monkeypatch):
    h = make_harness(monkeypatch, install_comfy_kitchen_base=False)
    fallback_calls = []

    # 1. Non-dataclass params object
    class NonDataclassParams:
        def __init__(self, scale):
            self.scale = scale

        def _tensor_fields(self):
            return ["scale"]

        def to_device(self, device):
            fallback_calls.append(("non_dataclass", device))
            return NonDataclassParams(self.scale.to(device))

    p1 = NonDataclassParams(_xpu_tensor(h.tracker, [1.0]))
    r1 = h.mod._params_to_pinned_cpu(p1)
    assert r1.scale.device == FakeDevice("cpu")

    # 2. Dataclass lacking _tensor_fields()
    @dataclasses.dataclass
    class NoTensorFieldsParams:
        scale: FakeTensor

        def to_device(self, device):
            fallback_calls.append(("no_tensor_fields", device))
            return dataclasses.replace(self, scale=self.scale.to(device))

    p2 = NoTensorFieldsParams(_xpu_tensor(h.tracker, [2.0]))
    r2 = h.mod._params_to_pinned_cpu(p2)
    assert r2.scale.device == FakeDevice("cpu")

    # 3. Subclass defining a custom to_device override
    @dataclasses.dataclass
    class CustomToDeviceParams(FakeBaseLayoutParams):
        extra_flag: bool = False

        def to_device(self, device):
            fallback_calls.append(("custom_override", device))
            return dataclasses.replace(self, scale=self.scale.to(device), extra_flag=True)

    p3 = CustomToDeviceParams(scale=_xpu_tensor(h.tracker, [3.0]))
    r3 = h.mod._params_to_pinned_cpu(p3)
    assert r3.scale.device == FakeDevice("cpu")
    assert r3.extra_flag is True

    # 4. Instance-level to_device override
    p4 = FakeBaseLayoutParams(scale=_xpu_tensor(h.tracker, [4.0]))

    def _inst_to_device(device):
        fallback_calls.append(("instance_override", device))
        return dataclasses.replace(p4, scale=p4.scale.to(device))

    p4.to_device = _inst_to_device
    r4 = h.mod._params_to_pinned_cpu(p4)
    assert r4.scale.device == FakeDevice("cpu")

    # 5. Tensor field on unexpected non-XPU/non-CPU device (e.g. cuda)
    p5 = FakeBaseLayoutParams(
        scale=FakeTensor([5.0], device="cuda:0", tracker=h.tracker)
    )
    r5 = h.mod._params_to_pinned_cpu(p5)
    assert r5.scale.device == FakeDevice("cpu")

    assert fallback_calls == [
        ("non_dataclass", "cpu"),
        ("no_tensor_fields", "cpu"),
        ("custom_override", "cpu"),
        ("instance_override", "cpu"),
    ]


def test_comfy_kitchen_base_class_detection(monkeypatch):
    h = make_harness(monkeypatch, install_comfy_kitchen_base=True)

    # Genuine BaseLayoutParams subclass without override uses async pinned path
    p_std = FakeSVDQuantParams(
        scale=_xpu_tensor(h.tracker, [1.0]),
        proj_down=_xpu_tensor(h.tracker, [2.0]),
        proj_up=_xpu_tensor(h.tracker, [3.0]),
        smooth_factor=_xpu_tensor(h.tracker, [4.0]),
    )
    moved_std = h.mod._params_to_pinned_cpu(p_std)
    assert h.tracker.blocking_d2h_copies == 0
    assert h.tracker.async_d2h_copies == 4
    assert moved_std.scale.is_pinned()

    # Unrelated dataclass that does NOT inherit BaseLayoutParams falls back
    unrelated_calls = []

    @dataclasses.dataclass
    class UnrelatedParams:
        scale: FakeTensor

        def _tensor_fields(self):
            return ["scale"]

        def to_device(self, device):
            unrelated_calls.append(device)
            return dataclasses.replace(self, scale=self.scale.to(device))

    p_unrel = UnrelatedParams(scale=_xpu_tensor(h.tracker, [9.0]))
    moved_unrel = h.mod._params_to_pinned_cpu(p_unrel)
    assert unrelated_calls == ["cpu"]
    assert moved_unrel.scale.device == FakeDevice("cpu")
    assert not moved_unrel.scale.is_pinned()


def test_dense_tensor_to_pinned_cpu_unchanged(monkeypatch):
    h = make_harness(monkeypatch)
    dense = _xpu_tensor(h.tracker, [1.0, 2.0, 3.0], shape=(3,), dtype="torch.bfloat16")
    moved = h.mod._to_pinned_cpu(dense)
    assert h.tracker.blocking_d2h_copies == 0
    assert h.tracker.async_d2h_copies == 1
    assert moved.device == FakeDevice("cpu")
    assert moved.is_pinned()
    assert moved.data == [1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    "layout_kind,num_layers,expected_param_fields",
    [
        ("int8_convrot", 448, 1),
        ("svdquant_w4a4", 448, 4),
    ],
)
def test_offload_to_pinned_zero_blocking_copies_and_single_stream_barrier(
    monkeypatch, layout_kind, num_layers, expected_param_fields
):
    """Regression test: 448-layer quantized offload must issue 0 blocking D2H copies and 1 stream drain."""
    h = make_harness(monkeypatch, install_comfy_kitchen_base=True)

    model_params = {}
    for i in range(num_layers):
        qdata = _xpu_tensor(h.tracker, [i, i + 1], shape=(2,), dtype="torch.int8")
        if layout_kind == "int8_convrot":
            params = FakeBaseLayoutParams(
                scale=_xpu_tensor(h.tracker, [float(i)], shape=(1,), dtype="torch.float32"),
                orig_dtype="torch.bfloat16",
                orig_shape=(2,),
            )
        else:
            params = FakeSVDQuantParams(
                scale=_xpu_tensor(h.tracker, [float(i)], shape=(1,), dtype="torch.float16"),
                orig_dtype="torch.bfloat16",
                orig_shape=(2,),
                proj_down=_xpu_tensor(h.tracker, [float(i + 1)], shape=(1,), dtype="torch.bfloat16"),
                proj_up=_xpu_tensor(h.tracker, [float(i + 2)], shape=(1,), dtype="torch.bfloat16"),
                smooth_factor=_xpu_tensor(h.tracker, [float(i + 3)], shape=(1,), dtype="torch.bfloat16"),
            )
        model_params[f"layers.{i}.weight"] = FakeQuantizedTensor(qdata, params)

    # Also include a dense XPU buffer to confirm mixed parameter/buffer offload stays pipelined
    model_buffers = {
        "rope.freqs": _xpu_tensor(h.tracker, [0.1, 0.2], shape=(2,), dtype="torch.float32")
    }

    model = FakeModel(params=model_params, buffers=model_buffers)
    patcher = h.ModelPatcher(model)

    res = patcher.unpatch_model(device_to=FakeDevice("cpu"), unpatch_weights=True)
    assert res == "unpatched"

    # Zero blocking D2H copies; exactly 1 final torch.xpu.synchronize() stream drain
    assert h.tracker.blocking_d2h_copies == 0
    assert h.tracker.explicit_syncs == 1
    assert h.tracker.stream_drains == 1
    assert h.tracker.pending_async_ops == 0
    assert h.tracker.async_d2h_copies == num_layers * (1 + expected_param_fields) + 1

    # All offloaded weights, params, and buffers landed on pinned CPU with identical values
    for i in range(num_layers):
        w = model._parameters[f"layers.{i}.weight"]
        assert w._qdata.device == FakeDevice("cpu")
        assert w._qdata.is_pinned()
        assert w._qdata.data == [i, i + 1]
        for fname in w._params._tensor_fields():
            pt = getattr(w._params, fname)
            assert pt.device == FakeDevice("cpu")
            assert pt.is_pinned()
    assert model._buffers["rope.freqs"].device == FakeDevice("cpu")
    assert model._buffers["rope.freqs"].is_pinned()
    assert model._buffers["rope.freqs"].data == [0.1, 0.2]
