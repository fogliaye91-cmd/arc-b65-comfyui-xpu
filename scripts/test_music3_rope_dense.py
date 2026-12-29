#!/usr/bin/env python3
"""Unit and allocation-trace regression tests for overlays/ComfyUI-OmniXPU/fixes/music3_rope_dense.py.

Verifies:
1. Bitwise equality against stock Attention.forward (including degenerate 1x1x1 shapes).
2. Non-aliasing and contiguity between q_rot, k_rot, q_out, k_out, qkv, and rotation_matrix,
   enforcing comfy_kitchen._rope_utils.check_rope_inplace semantics.
3. Exact production-shape (batch=58, length=690, heads=32, dim=64, bf16) allocation and HBM
   traffic reductions: 4 buffers / 491.77 MB allocated (down from 6 / 655.69 MB) and
   1,311.38 MB HBM traffic (down from 1,639.22 MB).
4. Fallbacks and guards: missing apply_rope_split_half_, autograd inputs (requires_grad=True),
   in_training=True, non-XPU device, rotary_dims * 2 != dim, OMNIXPU_MUSIC3_ROPE=0, v handling,
   and get_stats() counters.
"""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
import struct
import sys
import types
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
MUSIC3_ROPE_PATH = REPO_ROOT / "overlays" / "ComfyUI-OmniXPU" / "fixes" / "music3_rope_dense.py"

_CONTIGUOUS_FORMAT = object()


def _load_music3_rope_dense(mod_name: str = "music3_rope_dense_under_test"):
    spec = importlib.util.spec_from_file_location(mod_name, MUSIC3_ROPE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec from {MUSIC3_ROPE_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _to_bf16(val: float) -> float:
    """Round a Python float to IEEE-754 bfloat16 (round-to-nearest-even)."""
    bits = struct.unpack(">I", struct.pack(">f", float(val)))[0]
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    bf16_bits = (bits + rounding_bias) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", bf16_bits))[0]


def _f32_bits(val: float) -> int:
    return struct.unpack(">I", struct.pack(">f", float(val)))[0]


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    acc = 1
    for idx in range(len(shape) - 1, -1, -1):
        strides[idx] = acc
        acc *= shape[idx]
    return tuple(strides)


def _is_contiguous(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    expected = 1
    for dim, stride in zip(reversed(shape), reversed(strides)):
        if dim == 0:
            return True
        if dim > 1:
            if stride != expected:
                return False
            expected *= dim
    return True


def _iter_indices(shape: tuple[int, ...]):
    if not shape:
        yield ()
        return
    total = math.prod(shape)
    for flat in range(total):
        coords = []
        rem = flat
        for dim in reversed(shape):
            coords.append(rem % dim)
            rem //= dim
        coords.reverse()
        yield tuple(coords)


class _Device:
    def __init__(self, device_type: str = "xpu") -> None:
        self.type = device_type

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Device) and self.type == other.type

    def __repr__(self) -> str:
        return f"device(type={self.type!r})"


class _DType:
    def __init__(self, name: str, itemsize: int) -> None:
        self.name = name
        self.itemsize = itemsize

    def __repr__(self) -> str:
        return f"torch.{self.name}"


_BF16 = _DType("bfloat16", 2)


class _Storage:
    _next_id = 1

    def __init__(self, size: int, fill: float | None = None, meta: bool = False) -> None:
        self.id = _Storage._next_id
        _Storage._next_id += 1
        self.size = size
        self.meta = meta
        self.data = None if meta else [0.0 if fill is None else fill] * size


class _AllocationTracer:
    """Records buffer allocations and HBM read/write bytes for tensor operations."""

    def __init__(self) -> None:
        self.allocations: list[tuple[str, tuple[int, ...], int, int]] = []
        self.hbm_bytes: int = 0
        self.events: list[tuple[str, int]] = []

    def record_alloc(self, op: str, shape: tuple[int, ...], nbytes: int, storage_id: int) -> None:
        self.allocations.append((op, shape, nbytes, storage_id))

    def record_hbm(self, op: str, nbytes: int) -> None:
        self.hbm_bytes += nbytes
        self.events.append((op, nbytes))

    @property
    def num_allocations(self) -> int:
        return len(self.allocations)

    @property
    def total_allocated_bytes(self) -> int:
        return sum(item[2] for item in self.allocations)


class _StubTensor:
    """Storage-backed strided tensor supporting both numerical and meta (shape-only) modes."""

    def __init__(
        self,
        storage: _Storage,
        shape: tuple[int, ...],
        strides: tuple[int, ...] | None = None,
        offset: int = 0,
        dtype: _DType = _BF16,
        device: _Device | None = None,
        requires_grad: bool = False,
        tracer: _AllocationTracer | None = None,
    ) -> None:
        self.storage = storage
        self.shape = tuple(shape)
        self.strides = _contiguous_strides(self.shape) if strides is None else tuple(strides)
        self.offset = offset
        self.dtype = dtype
        self.device = device if device is not None else _Device("xpu")
        self.requires_grad = requires_grad
        self.tracer = tracer

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.numel * self.dtype.itemsize

    def is_contiguous(self) -> bool:
        return _is_contiguous(self.shape, self.strides)

    def _flat_offset(self, coords: tuple[int, ...]) -> int:
        pos = self.offset
        for c, s in zip(coords, self.strides):
            pos += c * s
        return pos

    def get_value(self, coords: tuple[int, ...]) -> float:
        assert self.storage.data is not None
        return self.storage.data[self._flat_offset(coords)]

    def set_value(self, coords: tuple[int, ...], val: float) -> None:
        assert self.storage.data is not None
        self.storage.data[self._flat_offset(coords)] = val

    def to_flat_bits(self) -> list[int]:
        return [_f32_bits(self.get_value(c)) for c in _iter_indices(self.shape)]

    def _view_with(
        self,
        shape: tuple[int, ...],
        strides: tuple[int, ...],
        offset: int | None = None,
    ) -> _StubTensor:
        return _StubTensor(
            self.storage,
            shape,
            strides,
            self.offset if offset is None else offset,
            dtype=self.dtype,
            device=self.device,
            requires_grad=self.requires_grad,
            tracer=self.tracer,
        )

    def chunk(self, chunks: int, dim: int = -1) -> tuple[_StubTensor, ...]:
        if dim < 0:
            dim += len(self.shape)
        if self.shape[dim] % chunks != 0:
            raise ValueError(f"Dimension {dim} ({self.shape[dim]}) not divisible by {chunks}")
        step = self.shape[dim] // chunks
        out = []
        for idx in range(chunks):
            new_shape = list(self.shape)
            new_shape[dim] = step
            new_offset = self.offset + idx * step * self.strides[dim]
            out.append(self._view_with(tuple(new_shape), self.strides, new_offset))
        return tuple(out)

    def _compute_view_strides(self, new_shape: tuple[int, ...]) -> tuple[int, ...] | None:
        """Compute zero-copy view strides matching PyTorch's computeStride semantics."""
        if math.prod(new_shape) != self.numel:
            raise ValueError(f"Cannot reshape {self.shape} to {new_shape}")
        if self.is_contiguous():
            return _contiguous_strides(new_shape)
        # Merge contiguous chunks of old dims and split them into new dims.
        old_chunks: list[tuple[int, int]] = []  # (chunk_numel, base_stride)
        chunk_numel = 1
        base_stride = 1
        for dim, stride in zip(reversed(self.shape), reversed(self.strides)):
            if dim == 1:
                continue
            if chunk_numel == 1:
                chunk_numel = dim
                base_stride = stride
            elif stride == chunk_numel * base_stride:
                chunk_numel *= dim
            else:
                old_chunks.append((chunk_numel, base_stride))
                chunk_numel = dim
                base_stride = stride
        if chunk_numel > 1:
            old_chunks.append((chunk_numel, base_stride))

        new_strides = [0] * len(new_shape)
        chunk_idx = 0
        rem_numel = old_chunks[0][0] if old_chunks else 1
        cur_stride = old_chunks[0][1] if old_chunks else 1
        for idx in range(len(new_shape) - 1, -1, -1):
            dim = new_shape[idx]
            if dim == 1:
                new_strides[idx] = cur_stride
                continue
            if rem_numel % dim != 0:
                return None
            new_strides[idx] = cur_stride
            cur_stride *= dim
            rem_numel //= dim
            if rem_numel == 1:
                chunk_idx += 1
                if chunk_idx < len(old_chunks):
                    rem_numel, cur_stride = old_chunks[chunk_idx]
        return tuple(new_strides)

    def view(self, *new_shape: int) -> _StubTensor:
        strides = self._compute_view_strides(tuple(new_shape))
        if strides is None:
            raise RuntimeError(f"view size {new_shape} is not compatible with {self.shape}/{self.strides}")
        return self._view_with(tuple(new_shape), strides)

    def reshape(self, *new_shape: int) -> _StubTensor:
        strides = self._compute_view_strides(tuple(new_shape))
        if strides is not None:
            return self._view_with(tuple(new_shape), strides)
        return self.contiguous().view(*new_shape)

    def transpose(self, dim0: int, dim1: int) -> _StubTensor:
        if dim0 < 0:
            dim0 += len(self.shape)
        if dim1 < 0:
            dim1 += len(self.shape)
        new_shape = list(self.shape)
        new_strides = list(self.strides)
        new_shape[dim0], new_shape[dim1] = new_shape[dim1], new_shape[dim0]
        new_strides[dim0], new_strides[dim1] = new_strides[dim1], new_strides[dim0]
        return self._view_with(tuple(new_shape), tuple(new_strides))

    def clone(self, memory_format=None) -> _StubTensor:
        if memory_format is not None and memory_format is not _CONTIGUOUS_FORMAT:
            raise ValueError(f"Unsupported memory_format: {memory_format!r}")
        storage = _Storage(self.numel, meta=self.storage.meta)
        out = _StubTensor(
            storage,
            self.shape,
            _contiguous_strides(self.shape),
            offset=0,
            dtype=self.dtype,
            device=self.device,
            requires_grad=self.requires_grad,
            tracer=self.tracer,
        )
        if self.tracer is not None:
            self.tracer.record_alloc("clone", self.shape, out.nbytes, storage.id)
            self.tracer.record_hbm("clone", 2 * out.nbytes)
        if not self.storage.meta:
            assert storage.data is not None
            for i, coords in enumerate(_iter_indices(self.shape)):
                storage.data[i] = self.get_value(coords)
        return out

    def contiguous(self) -> _StubTensor:
        if self.is_contiguous():
            return self
        return self.clone(memory_format=_CONTIGUOUS_FORMAT)

    def _resolve_index(self, key) -> tuple[tuple[int, ...], tuple[int, ...], int]:
        if not isinstance(key, tuple):
            key = (key,)
        if Ellipsis in key:
            ell_idx = key.index(Ellipsis)
            missing = len(self.shape) - (len(key) - 1)
            key = key[:ell_idx] + (slice(None),) * missing + key[ell_idx + 1 :]
        if len(key) < len(self.shape):
            key = key + (slice(None),) * (len(self.shape) - len(key))

        new_shape = []
        new_strides = []
        new_offset = self.offset
        for dim_size, stride, idx in zip(self.shape, self.strides, key):
            if isinstance(idx, int):
                if idx < 0:
                    idx += dim_size
                if not (0 <= idx < dim_size):
                    raise IndexError(f"Index {idx} out of bounds for dim size {dim_size}")
                new_offset += idx * stride
            elif isinstance(idx, slice):
                start, stop, step = idx.indices(dim_size)
                length = len(range(start, stop, step))
                new_offset += start * stride
                new_shape.append(length)
                new_strides.append(stride * step)
            else:
                raise TypeError(f"Unsupported index element: {idx!r}")
        return tuple(new_shape), tuple(new_strides), new_offset

    def __getitem__(self, key) -> _StubTensor:
        new_shape, new_strides, new_offset = self._resolve_index(key)
        return self._view_with(new_shape, new_strides, new_offset)

    def __setitem__(self, key, value: _StubTensor) -> None:
        dst = self[key]
        if dst.shape != value.shape:
            raise ValueError(f"Cannot assign shape {value.shape} into {dst.shape}")
        if self.tracer is not None:
            self.tracer.record_hbm("copy_", 2 * dst.nbytes)
        if not dst.storage.meta and not value.storage.meta:
            for coords in _iter_indices(dst.shape):
                dst.set_value(coords, value.get_value(coords))


def _make_stub_torch(tracer: _AllocationTracer | None = None):
    def empty(shape, *, dtype=_BF16, device=None):
        shape_t = tuple(shape)
        meta = tracer is not None
        storage = _Storage(math.prod(shape_t), fill=float("nan"), meta=meta)
        out = _StubTensor(
            storage,
            shape_t,
            _contiguous_strides(shape_t),
            offset=0,
            dtype=dtype,
            device=device if device is not None else _Device("xpu"),
            requires_grad=False,
            tracer=tracer,
        )
        if tracer is not None:
            tracer.record_alloc("empty", shape_t, out.nbytes, storage.id)
        return out

    def cat(tensors: list[_StubTensor], dim: int = -1) -> _StubTensor:
        if dim < 0:
            dim += len(tensors[0].shape)
        new_shape = list(tensors[0].shape)
        new_shape[dim] = sum(t.shape[dim] for t in tensors)
        out = empty(tuple(new_shape), dtype=tensors[0].dtype, device=tensors[0].device)
        offset_dim = 0
        for t in tensors:
            slices = [slice(None)] * len(new_shape)
            slices[dim] = slice(offset_dim, offset_dim + t.shape[dim])
            out[tuple(slices)] = t
            offset_dim += t.shape[dim]
        return out

    return types.SimpleNamespace(
        empty=empty,
        cat=cat,
        contiguous_format=_CONTIGUOUS_FORMAT,
        bfloat16=_BF16,
    )


def _apply_split_half_values(x: _StubTensor, freqs: _StubTensor, dst: _StubTensor) -> None:
    """Deterministic split-half rotary embedding in bf16 precision."""
    if x.storage.meta:
        return
    batch, heads, length, rotary_dims = x.shape
    half = rotary_dims // 2
    for b in range(batch):
        for h in range(heads):
            for t in range(length):
                for i in range(half):
                    # freqs shape: (1, 1, length, half, 2, 2)
                    c00 = freqs.get_value((0, 0, t, i, 0, 0))
                    c01 = freqs.get_value((0, 0, t, i, 0, 1))
                    c10 = freqs.get_value((0, 0, t, i, 1, 0))
                    c11 = freqs.get_value((0, 0, t, i, 1, 1))
                    x0 = x.get_value((b, h, t, i))
                    x1 = x.get_value((b, h, t, i + half))
                    y0 = _to_bf16(x0 * c00 + x1 * c01)
                    y1 = _to_bf16(x0 * c10 + x1 * c11)
                    dst.set_value((b, h, t, i), y0)
                    dst.set_value((b, h, t, i + half), y1)


def _make_numeric_tensor(
    shape: tuple[int, ...],
    seed_offset: float = 0.0,
    device_type: str = "xpu",
    requires_grad: bool = False,
) -> _StubTensor:
    total = math.prod(shape)
    storage = _Storage(total, meta=False)
    assert storage.data is not None
    for i in range(total):
        storage.data[i] = _to_bf16(math.sin((i + 1) * 0.137 + seed_offset) * 1.5)
    return _StubTensor(
        storage,
        shape,
        _contiguous_strides(shape),
        offset=0,
        dtype=_BF16,
        device=_Device(device_type),
        requires_grad=requires_grad,
    )


def _make_freqs(length: int, half: int, requires_grad: bool = False, meta: bool = False) -> _StubTensor:
    shape = (1, 1, length, half, 2, 2)
    storage = _Storage(math.prod(shape), meta=meta)
    t = _StubTensor(
        storage,
        shape,
        _contiguous_strides(shape),
        offset=0,
        dtype=_BF16,
        device=_Device("xpu"),
        requires_grad=requires_grad,
    )
    if not meta:
        for pos in range(length):
            for i in range(half):
                theta = (pos + 1) * (0.23 / (i + 1))
                c = _to_bf16(math.cos(theta))
                s = _to_bf16(math.sin(theta))
                t.set_value((0, 0, pos, i, 0, 0), c)
                t.set_value((0, 0, pos, i, 0, 1), _to_bf16(-s))
                t.set_value((0, 0, pos, i, 1, 0), s)
                t.set_value((0, 0, pos, i, 1, 1), c)
    return t


class _MockComfyEnv:
    """Context manager installing stub torch + comfy modules for music3_rope_dense.apply()."""

    def __init__(
        self,
        *,
        provide_inplace: bool = True,
        in_training: bool = False,
        tracer: _AllocationTracer | None = None,
    ) -> None:
        self.provide_inplace = provide_inplace
        self.in_training = in_training
        self.tracer = tracer
        self.torch_mod = _make_stub_torch(tracer=tracer)
        self.inplace_calls: list[dict] = []
        self.outofplace_calls: list[dict] = []
        self.orig_forward_calls: int = 0
        self.last_attn_inputs: tuple[_StubTensor, _StubTensor, _StubTensor] | None = None
        self.last_qkv_storage_id: int | None = None
        self._saved_modules: dict[str, object | None] = {}

    def _build_ck(self):
        env = self

        def check_rope_inplace(*tensors: _StubTensor, readonly: tuple[_StubTensor, ...] = ()):
            seen_ids: set[int] = set()
            for t in tensors:
                if t.requires_grad:
                    raise RuntimeError("check_rope_inplace: tensor requires grad")
                if not t.is_contiguous():
                    raise RuntimeError("check_rope_inplace: tensor is not contiguous")
                if t.storage.id in seen_ids:
                    raise RuntimeError("check_rope_inplace: aliased mutable inputs")
                seen_ids.add(t.storage.id)
            for ro in readonly:
                if ro.requires_grad:
                    raise RuntimeError("check_rope_inplace: readonly tensor requires grad")
                if ro.storage.id in seen_ids:
                    raise RuntimeError("check_rope_inplace: mutable input aliases readonly tensor")

        def apply_rope_split_half(xq: _StubTensor, xk: _StubTensor, freqs_cis: _StubTensor):
            out_q = env.torch_mod.empty(xq.shape, dtype=xq.dtype, device=xq.device)
            out_k = env.torch_mod.empty(xk.shape, dtype=xk.dtype, device=xk.device)
            if env.tracer is not None:
                env.tracer.record_hbm("apply_rope_split_half", 2 * (xq.nbytes + xk.nbytes))
            _apply_split_half_values(xq, freqs_cis, out_q)
            _apply_split_half_values(xk, freqs_cis, out_k)
            env.outofplace_calls.append(
                {
                    "xq_storage_id": xq.storage.id,
                    "xk_storage_id": xk.storage.id,
                    "freqs_storage_id": freqs_cis.storage.id,
                    "xq_contiguous": xq.is_contiguous(),
                    "xk_contiguous": xk.is_contiguous(),
                }
            )
            return out_q, out_k

        def apply_rope_split_half_(xq: _StubTensor, xk: _StubTensor, freqs_cis: _StubTensor):
            check_rope_inplace(xq, xk, readonly=(freqs_cis,))
            if env.tracer is not None:
                env.tracer.record_hbm("apply_rope_split_half_", 2 * (xq.nbytes + xk.nbytes))
            _apply_split_half_values(xq, freqs_cis, xq)
            _apply_split_half_values(xk, freqs_cis, xk)
            env.inplace_calls.append(
                {
                    "xq_storage_id": xq.storage.id,
                    "xk_storage_id": xk.storage.id,
                    "freqs_storage_id": freqs_cis.storage.id,
                    "xq_contiguous": xq.is_contiguous(),
                    "xk_contiguous": xk.is_contiguous(),
                }
            )
            return xq, xk

        ck = types.SimpleNamespace(apply_rope_split_half=apply_rope_split_half)
        if self.provide_inplace:
            ck.apply_rope_split_half_ = apply_rope_split_half_
        return ck

    def __enter__(self):
        env = self
        ck = self._build_ck()

        class AttentionTensorContainer:
            def __init__(self, tensor: _StubTensor) -> None:
                self.tensor = tensor

        def optimized_attention_for_device(device):
            def attention(q_c, k_c, v_c, heads, skip_reshape=True, preferred_attention=None):
                env.last_attn_inputs = (q_c.tensor, k_c.tensor, v_c.tensor)
                return (q_c.tensor, k_c.tensor, v_c.tensor)

            return attention

        class Attention:
            def __init__(self, num_heads: int, dim_heads: int, qkv_tensor: _StubTensor) -> None:
                self.num_heads = num_heads
                self.dim_heads = dim_heads
                self.comfy_attention = None
                self._qkv_tensor = qkv_tensor

            def to_qkv(self, x: _StubTensor) -> _StubTensor:
                env.last_qkv_storage_id = self._qkv_tensor.storage.id
                return self._qkv_tensor

            def to_out(self, out):
                return out

            def forward(self, x: _StubTensor, rotation_matrix: _StubTensor):
                env.orig_forward_calls += 1
                batch, length, _ = x.shape
                heads, dim = self.num_heads, self.dim_heads
                rotary_dims = rotation_matrix.shape[-3] * 2
                q, k, v = self.to_qkv(x).chunk(3, dim=-1)
                q = q.reshape(batch, length, heads, dim).transpose(1, 2)
                k = k.reshape(batch, length, heads, dim).transpose(1, 2)
                v = v.reshape(batch, length, heads, dim).transpose(1, 2)
                q_rot, k_rot = ck.apply_rope_split_half(
                    q[..., :rotary_dims], k[..., :rotary_dims], rotation_matrix
                )
                q = env.torch_mod.cat([q_rot, q[..., rotary_dims:]], dim=-1)
                k = env.torch_mod.cat([k_rot, k[..., rotary_dims:]], dim=-1)
                attention = optimized_attention_for_device(q.device)
                out = attention(
                    AttentionTensorContainer(q),
                    AttentionTensorContainer(k),
                    AttentionTensorContainer(v),
                    heads,
                    skip_reshape=True,
                    preferred_attention=self.comfy_attention,
                )
                return self.to_out(out)

        self.Attention = Attention
        self.stock_forward = Attention.forward
        self.model_management = types.SimpleNamespace(in_training=self.in_training)
        self.quant_ops = types.SimpleNamespace(ck=ck)
        self.dit = types.SimpleNamespace(
            Attention=Attention,
            AttentionTensorContainer=AttentionTensorContainer,
            optimized_attention_for_device=optimized_attention_for_device,
        )

        comfy_pkg = types.ModuleType("comfy")
        ldm_pkg = types.ModuleType("comfy.ldm")
        mm_pkg = types.ModuleType("comfy.ldm.minimax_music")
        comfy_pkg.ldm = ldm_pkg
        comfy_pkg.model_management = self.model_management
        comfy_pkg.quant_ops = self.quant_ops
        ldm_pkg.minimax_music = mm_pkg
        mm_pkg.dit = self.dit

        inject = {
            "torch": self.torch_mod,
            "comfy": comfy_pkg,
            "comfy.ldm": ldm_pkg,
            "comfy.ldm.minimax_music": mm_pkg,
            "comfy.ldm.minimax_music.dit": self.dit,
            "comfy.model_management": self.model_management,
            "comfy.quant_ops": self.quant_ops,
        }
        for name, mod in inject.items():
            self._saved_modules[name] = sys.modules.get(name)
            sys.modules[name] = mod
        return self

    def __exit__(self, exc_type, exc, tb):
        for name, prev in self._saved_modules.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


class Music3RopeDenseTests(unittest.TestCase):
    def test_bitwise_equality_and_non_aliasing(self) -> None:
        """Patched forward is bitwise equal to stock Attention.forward and never aliases buffers."""
        shapes = [
            (2, 5, 4, 8),   # standard multi-batch / multi-head / multi-token
            (1, 1, 1, 8),   # degenerate shape where q_view[..., 0, :] would be contiguous
        ]
        for batch, length, heads, dim in shapes:
            rotary_dims = dim // 2
            x = _make_numeric_tensor((batch, length, heads * dim), seed_offset=0.1)
            qkv = _make_numeric_tensor((batch, length, 3 * heads * dim), seed_offset=0.7)
            freqs = _make_freqs(length, rotary_dims // 2)

            with _MockComfyEnv(provide_inplace=True) as env:
                attn = env.Attention(heads, dim, qkv)
                q_stock, k_stock, v_stock = env.stock_forward(attn, x, freqs)

                mod = _load_music3_rope_dense("music3_rope_dense_bitwise")
                ok, reason = mod.apply()
                self.assertTrue(ok, f"apply() failed: {reason}")
                q_patched, k_patched, v_patched = attn.forward(x, freqs)

                # Exact bitwise equality against stock Attention.forward.
                self.assertEqual(q_patched.shape, q_stock.shape)
                self.assertEqual(k_patched.shape, k_stock.shape)
                self.assertEqual(v_patched.shape, v_stock.shape)
                self.assertEqual(q_patched.to_flat_bits(), q_stock.to_flat_bits())
                self.assertEqual(k_patched.to_flat_bits(), k_stock.to_flat_bits())
                self.assertEqual(v_patched.to_flat_bits(), v_stock.to_flat_bits())

                # v remains a direct zero-copy view of qkv.
                self.assertEqual(v_patched.storage.id, qkv.storage.id)

                # In-place RoPE ran once on fresh dense non-aliasing buffers.
                self.assertEqual(len(env.inplace_calls), 1)
                self.assertEqual(len(env.outofplace_calls), 1)  # only from stock_forward
                call = env.inplace_calls[0]
                self.assertTrue(call["xq_contiguous"])
                self.assertTrue(call["xk_contiguous"])

                # All 6 storage IDs (q_rot, k_rot, q_out, k_out, qkv, rotation_matrix) are distinct.
                storage_ids = [
                    call["xq_storage_id"],
                    call["xk_storage_id"],
                    q_patched.storage.id,
                    k_patched.storage.id,
                    qkv.storage.id,
                    freqs.storage.id,
                ]
                self.assertEqual(len(set(storage_ids)), len(storage_ids))
                self.assertEqual(mod.get_stats(), {"applied": True, "counts": {"dense": 1, "fallback": 0}, "reasons": {}})

    def test_production_shape_allocations_and_hbm_traffic(self) -> None:
        """At batch 58, length 690, 32 heads, dim 64, bf16: 4 buffers (491.77 MB) and 1,311.38 MB HBM."""
        batch, length, heads, dim = 58, 690, 32, 64
        rotary_dims = dim // 2
        full_q_bytes = batch * heads * length * dim * 2  # 163,921,920 bytes = 163.92 MB
        self.assertEqual(full_q_bytes, 163_921_920)

        # Measure new half-copy + in-place RoPE path directly on music3_rope_dense.py.
        tracer = _AllocationTracer()
        x = _StubTensor(_Storage(batch * length * heads * dim, meta=True), (batch, length, heads * dim), tracer=tracer)
        qkv = _StubTensor(_Storage(batch * length * 3 * heads * dim, meta=True), (batch, length, 3 * heads * dim), tracer=tracer)
        freqs = _make_freqs(length, rotary_dims // 2, meta=True)

        with _MockComfyEnv(provide_inplace=True, tracer=tracer) as env:
            mod = _load_music3_rope_dense("music3_rope_dense_trace")
            ok, reason = mod.apply()
            self.assertTrue(ok, f"apply() failed: {reason}")
            attn = env.Attention(heads, dim, qkv)
            q_out, k_out, v_out = attn.forward(x, freqs)

            self.assertEqual(q_out.shape, (batch, heads, length, dim))
            self.assertEqual(k_out.shape, (batch, heads, length, dim))
            self.assertEqual(v_out.shape, (batch, heads, length, dim))
            self.assertEqual(len(env.inplace_calls), 1)
            self.assertEqual(len(env.outofplace_calls), 0)

        # 4 buffers: q_out (163.92 MB), k_out (163.92 MB), q_rot (81.96 MB), k_rot (81.96 MB)
        expected_alloc_bytes = 3 * full_q_bytes  # 491,765,760 bytes = 491.77 MB
        expected_hbm_bytes = 8 * full_q_bytes    # 1,311,375,360 bytes = 1,311.38 MB
        self.assertEqual(tracer.num_allocations, 4)
        self.assertEqual(tracer.total_allocated_bytes, expected_alloc_bytes)
        self.assertAlmostEqual(tracer.total_allocated_bytes / 1e6, 491.77, places=2)
        self.assertEqual(tracer.hbm_bytes, expected_hbm_bytes)
        self.assertAlmostEqual(tracer.hbm_bytes / 1e6, 1311.38, places=2)

        # Confirm the baseline full-copy + out-of-place RoPE path traces to 6 buffers (655.69 MB)
        # and 1,639.22 MB of HBM traffic under the exact same accounting model.
        legacy_tracer = _AllocationTracer()
        qkv_legacy = _StubTensor(
            _Storage(batch * length * 3 * heads * dim, meta=True),
            (batch, length, 3 * heads * dim),
            tracer=legacy_tracer,
        )
        with _MockComfyEnv(provide_inplace=True, tracer=legacy_tracer) as env:
            q, k, _ = qkv_legacy.chunk(3, dim=-1)
            q = q.reshape(batch, length, heads, dim).transpose(1, 2).contiguous().view(batch, heads, length, 2, rotary_dims)
            k = k.reshape(batch, length, heads, dim).transpose(1, 2).contiguous().view(batch, heads, length, 2, rotary_dims)
            rotated_q, rotated_k = env.quant_ops.ck.apply_rope_split_half(
                q[..., 0, :].contiguous(), k[..., 0, :].contiguous(), freqs
            )
            q[..., 0, :] = rotated_q
            k[..., 0, :] = rotated_k

        self.assertEqual(legacy_tracer.num_allocations, 6)
        self.assertEqual(legacy_tracer.total_allocated_bytes, 4 * full_q_bytes)
        self.assertAlmostEqual(legacy_tracer.total_allocated_bytes / 1e6, 655.69, places=2)
        self.assertEqual(legacy_tracer.hbm_bytes, 10 * full_q_bytes)
        self.assertAlmostEqual(legacy_tracer.hbm_bytes / 1e6, 1639.22, places=2)

    def test_out_of_place_fallback_when_inplace_missing_or_grad_enabled(self) -> None:
        """Falls back to out-of-place apply_rope_split_half when apply_rope_split_half_ is absent or grad is enabled."""
        batch, length, heads, dim = 2, 4, 2, 8
        rotary_dims = dim // 2
        x = _make_numeric_tensor((batch, length, heads * dim), seed_offset=1.1)
        qkv = _make_numeric_tensor((batch, length, 3 * heads * dim), seed_offset=1.7)
        freqs = _make_freqs(length, rotary_dims // 2)

        # 1) Older comfy_kitchen without apply_rope_split_half_.
        with _MockComfyEnv(provide_inplace=False) as env:
            attn = env.Attention(heads, dim, qkv)
            q_stock, k_stock, v_stock = env.stock_forward(attn, x, freqs)
            mod = _load_music3_rope_dense("music3_rope_dense_no_inplace")
            ok, reason = mod.apply()
            self.assertTrue(ok, f"apply() failed: {reason}")
            q_out, k_out, v_out = attn.forward(x, freqs)

            self.assertEqual(len(env.inplace_calls), 0)
            self.assertEqual(len(env.outofplace_calls), 2)  # stock + patched fallback
            self.assertEqual(q_out.to_flat_bits(), q_stock.to_flat_bits())
            self.assertEqual(k_out.to_flat_bits(), k_stock.to_flat_bits())
            self.assertEqual(v_out.to_flat_bits(), v_stock.to_flat_bits())
            self.assertEqual(mod.get_stats()["counts"], {"dense": 1, "fallback": 0})

        # 2) Autograd input (requires_grad=True while in_training=False): must not raise check_rope_inplace.
        qkv_grad = _make_numeric_tensor((batch, length, 3 * heads * dim), seed_offset=2.3, requires_grad=True)
        with _MockComfyEnv(provide_inplace=True) as env:
            attn = env.Attention(heads, dim, qkv_grad)
            q_stock, k_stock, _ = env.stock_forward(attn, x, freqs)
            mod = _load_music3_rope_dense("music3_rope_dense_grad")
            ok, reason = mod.apply()
            self.assertTrue(ok, f"apply() failed: {reason}")
            q_out, k_out, _ = attn.forward(x, freqs)

            self.assertEqual(len(env.inplace_calls), 0)
            self.assertEqual(len(env.outofplace_calls), 2)
            self.assertEqual(q_out.to_flat_bits(), q_stock.to_flat_bits())
            self.assertEqual(k_out.to_flat_bits(), k_stock.to_flat_bits())

    def test_existing_fallbacks_and_env_disable_unchanged(self) -> None:
        """Training mode, non-XPU device, non-half rotary_dims, and OMNIXPU_MUSIC3_ROPE=0 stay unchanged."""
        batch, length, heads, dim = 1, 3, 2, 8
        qkv = _make_numeric_tensor((batch, length, 3 * heads * dim), seed_offset=3.1)

        with _MockComfyEnv(provide_inplace=True) as env:
            mod = _load_music3_rope_dense("music3_rope_dense_fallbacks")
            ok, reason = mod.apply()
            self.assertTrue(ok, f"apply() failed: {reason}")
            attn = env.Attention(heads, dim, qkv)

            # in_training=True
            env.model_management.in_training = True
            attn.forward(_make_numeric_tensor((batch, length, heads * dim)), _make_freqs(length, dim // 4))
            env.model_management.in_training = False

            # non-XPU device
            attn.forward(
                _make_numeric_tensor((batch, length, heads * dim), device_type="cpu"),
                _make_freqs(length, dim // 4),
            )

            # rotary_dims * 2 != dim (rotary_dims = 2 while dim = 8)
            attn.forward(_make_numeric_tensor((batch, length, heads * dim)), _make_freqs(length, 1))

            self.assertEqual(env.orig_forward_calls, 3)
            self.assertEqual(len(env.inplace_calls), 0)
            self.assertEqual(
                mod.get_stats(),
                {
                    "applied": True,
                    "counts": {"dense": 0, "fallback": 3},
                    "reasons": {"training": 1, "not_xpu": 1, "rotary_dims": 1},
                },
            )

        # OMNIXPU_MUSIC3_ROPE=0 disables patching.
        prev_env = os.environ.get("OMNIXPU_MUSIC3_ROPE")
        try:
            os.environ["OMNIXPU_MUSIC3_ROPE"] = "0"
            with _MockComfyEnv(provide_inplace=True) as env:
                mod = _load_music3_rope_dense("music3_rope_dense_disabled")
                ok, reason = mod.apply()
                self.assertFalse(ok)
                self.assertEqual(reason, "disabled by OMNIXPU_MUSIC3_ROPE=0")
                self.assertIs(env.Attention.forward, env.stock_forward)
        finally:
            if prev_env is None:
                os.environ.pop("OMNIXPU_MUSIC3_ROPE", None)
            else:
                os.environ["OMNIXPU_MUSIC3_ROPE"] = prev_env


if __name__ == "__main__":
    unittest.main()
