#!/usr/bin/env python3
"""Unit and benchmark regression tests for overlays/ComfyUI-OmniXPU/fixes/seedvr_ada.py.

Verifies that _BOUNDED_IN and _BOUNDED_OUT memoize hid_len.tolist() through the
per-step cache callable, reducing synchronous host readbacks from 128 to 1 per
branch per step (2,048 to 16 over 16 steps across 32 blocks x 2 layers x 2 modes),
while preserving numerical equivalence, multi-branch isolation, cache=None
fallback, single-element/no-hid_len paths, and _rewrite_forward source guards.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import types
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
SEEDVR_ADA_PATH = REPO_ROOT / "overlays" / "ComfyUI-OmniXPU" / "fixes" / "seedvr_ada.py"


def _load_seedvr_ada():
    spec = importlib.util.spec_from_file_location("seedvr_ada_under_test", SEEDVR_ADA_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec from {SEEDVR_ADA_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _CountingHidLen:
    """Stub for an XPU hid_len tensor that counts synchronous .tolist() readbacks."""

    def __init__(self, lengths: list[int]) -> None:
        self._lengths = list(lengths)
        self.tolist_calls = 0

    def tolist(self) -> list[int]:
        self.tolist_calls += 1
        return list(self._lengths)


class _StubTensor:
    """Minimal pure-Python tensor supporting 1D/2D/4D ops used by AdaSingle.forward."""

    def __init__(self, data, shape: tuple[int, ...] | None = None) -> None:
        self._data = data
        self.shape = shape if shape is not None else self._infer_shape(data)

    @staticmethod
    def _infer_shape(data) -> tuple[int, ...]:
        dims = []
        cur = data
        while isinstance(cur, list):
            dims.append(len(cur))
            if not cur:
                break
            cur = cur[0]
        return tuple(dims)

    @staticmethod
    def _flatten(data) -> list[float]:
        if not isinstance(data, list):
            return [float(data)]
        out: list[float] = []
        for item in data:
            out.extend(_StubTensor._flatten(item))
        return out

    @staticmethod
    def _unflatten(flat: list[float], shape: tuple[int, ...]):
        if len(shape) == 1:
            return flat[: shape[0]]
        stride = math.prod(shape[1:])
        return [
            _StubTensor._unflatten(flat[i * stride : (i + 1) * stride], shape[1:])
            for i in range(shape[0])
        ]

    def clone(self) -> _StubTensor:
        return _StubTensor(self._unflatten(self._flatten(self._data), self.shape), self.shape)

    def to_nested(self):
        return self._unflatten(self._flatten(self._data), self.shape)

    def reshape(self, *new_shape: int) -> _StubTensor:
        total = math.prod(self.shape)
        resolved = list(new_shape)
        if -1 in resolved:
            neg_idx = resolved.index(-1)
            known = math.prod(d for i, d in enumerate(resolved) if i != neg_idx)
            resolved[neg_idx] = total // known
        shape_tuple = tuple(resolved)
        if math.prod(shape_tuple) != total:
            raise ValueError(f"Cannot reshape {self.shape} to {shape_tuple}")
        return _StubTensor(self._unflatten(self._flatten(self._data), shape_tuple), shape_tuple)

    def __iter__(self):
        if len(self.shape) <= 1:
            return iter(self._data)
        return (_StubTensor(row, self.shape[1:]) for row in self._data)

    def __getitem__(self, key):
        if isinstance(key, slice):
            # Return a view sharing row list references so in-place mul_/add_ mutate parent.
            sliced = self._data[key]
            return _StubTensor(sliced, (len(sliced),) + self.shape[1:])
        if isinstance(key, tuple):
            # Supports 4D/3D slicing used by AdaSingle: [:, :, idx, :] and [:, :, c].
            if len(key) == 4 and len(self.shape) == 4:
                _, _, idx, _ = key
                out = [[self._data[b][d][idx][:] for d in range(self.shape[1])] for b in range(self.shape[0])]
                return _StubTensor(out, (self.shape[0], self.shape[1], self.shape[3]))
            if len(key) == 3 and len(self.shape) == 3:
                _, _, c = key
                out = [[self._data[b][d][c] for d in range(self.shape[1])] for b in range(self.shape[0])]
                return _StubTensor(out, (self.shape[0], self.shape[1]))
        raise TypeError(f"Unsupported index {key!r} for shape {self.shape}")

    def __add__(self, other: _StubTensor) -> _StubTensor:
        if self.shape == other.shape:
            flat_a = self._flatten(self._data)
            flat_b = self._flatten(other._data)
            return _StubTensor(
                self._unflatten([a + b for a, b in zip(flat_a, flat_b)], self.shape),
                self.shape,
            )
        if len(self.shape) == 2 and len(other.shape) == 1 and self.shape[1] == other.shape[0]:
            out = [[row[j] + other._data[j] for j in range(self.shape[1])] for row in self._data]
            return _StubTensor(out, self.shape)
        if len(self.shape) == 1 and len(other.shape) == 2 and self.shape[0] == other.shape[1]:
            out = [[self._data[j] + row[j] for j in range(other.shape[1])] for row in other._data]
            return _StubTensor(out, other.shape)
        raise ValueError(f"Cannot add shapes {self.shape} and {other.shape}")

    def _apply_inplace(self, other: _StubTensor, op) -> _StubTensor:
        if len(self.shape) != 2:
            raise ValueError(f"In-place op expects 2D tensor, got {self.shape}")
        rows, cols = self.shape
        if other.shape == (cols,):
            for row in self._data:
                for j in range(cols):
                    row[j] = op(row[j], other._data[j])
        elif other.shape == (1, cols):
            vec = other._data[0]
            for row in self._data:
                for j in range(cols):
                    row[j] = op(row[j], vec[j])
        elif other.shape == (rows, cols):
            for i in range(rows):
                row = self._data[i]
                orow = other._data[i]
                for j in range(cols):
                    row[j] = op(row[j], orow[j])
        else:
            raise ValueError(f"Cannot broadcast {other.shape} onto {self.shape}")
        return self

    def mul_(self, other: _StubTensor) -> _StubTensor:
        return self._apply_inplace(other, lambda a, b: a * b)

    def add_(self, other: _StubTensor) -> _StubTensor:
        return self._apply_inplace(other, lambda a, b: a + b)


class _StepCache:
    """Per-step callable cache matching ComfyUI SeedVR2 Cache(key, fn) semantics."""

    def __init__(self, disable: bool = False) -> None:
        self.disable = disable
        self.store: dict[str, object] = {}
        self.calls = 0

    def __call__(self, key: str, fn):
        self.calls += 1
        if self.disable:
            return fn()
        if key not in self.store:
            self.store[key] = fn()
        return self.store[key]


def _repeat_interleave(emb: _StubTensor, hid_len: _CountingHidLen, dim: int = 0) -> _StubTensor:
    if dim != 0:
        raise ValueError("Stub repeat_interleave only supports dim=0")
    repeated = []
    for row, count in zip(emb._data, hid_len.tolist()):
        for _ in range(count):
            repeated.append([item[:] if isinstance(item, list) else item for item in row])
    return _StubTensor(repeated, (len(repeated),) + emb.shape[1:])


# Globals expected by the stubbed upstream AdaSingle.forward when compiled via _rewrite_forward.
comfy = types.SimpleNamespace(ops=types.SimpleNamespace(cast_to_input=lambda x, ref: x))
torch = types.SimpleNamespace(repeat_interleave=_repeat_interleave)


class _StubAdaSingle:
    """Upstream-compatible AdaSingle stub matching seedvr_ada.py source guards."""

    def __init__(self, dim: int, layers: tuple[str, ...] = ("attn", "mlp"), use_gate_b: bool = True) -> None:
        self.dim = dim
        self.layers = layers
        self.shiftB = _StubTensor([0.1 * (i + 1) for i in range(dim)])
        self.scaleB = _StubTensor([1.0 + 0.05 * (i + 1) for i in range(dim)])
        self.gateB = _StubTensor([0.2 * (i + 1) for i in range(dim)]) if use_gate_b else None

    def forward(
        self,
        hid,
        emb,
        layer: str,
        mode: str,
        hid_len=None,
        cache=None,
        branch_tag: str = "",
    ):
        idx = self.layers.index(layer)
        emb = emb.reshape(emb.shape[0], -1, len(self.layers), 3)
        emb = emb[:, :, idx, :]
        if hid_len is not None:
            emb = cache(
                f"emb_repeat_{idx}_{branch_tag}",
                lambda: torch.repeat_interleave(emb, hid_len, dim=0),
            )

        shiftA = emb[:, :, 0]
        scaleA = emb[:, :, 1]
        gateA = emb[:, :, 2]
        shiftB = self.shiftB
        scaleB = self.scaleB
        gateB = self.gateB
        if mode == "in":
            shiftB = comfy.ops.cast_to_input(shiftB, hid)
            scaleB = comfy.ops.cast_to_input(scaleB, hid)
            return hid.mul_(scaleA + scaleB).add_(shiftA + shiftB)
        if mode == "out":
            if gateB is not None:
                gateB = comfy.ops.cast_to_input(gateB, hid)
                return hid.mul_(gateA + gateB)
            else:
                return hid.mul_(gateA)
        raise ValueError(f"Unsupported mode: {mode}")


def _make_emb(batch: int, dim: int, num_layers: int, seed_offset: float = 0.0) -> _StubTensor:
    total = dim * num_layers * 3
    data = [
        [0.01 * ((b + 1) * 17 + (i + 1) * 3) + seed_offset for i in range(total)]
        for b in range(batch)
    ]
    return _StubTensor(data, (batch, total))


def _make_hid(rows: int, dim: int, seed_offset: float = 0.0) -> _StubTensor:
    data = [
        [0.05 * ((r + 1) * 7 + (d + 1)) + seed_offset for d in range(dim)]
        for r in range(rows)
    ]
    return _StubTensor(data, (rows, dim))


class SeedVRAdaCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_seedvr_ada()
        patched_forward, reason = cls.mod._rewrite_forward(_StubAdaSingle.forward)
        if patched_forward is None:
            raise AssertionError(f"_rewrite_forward unexpectedly failed: {reason}")
        cls.patched_forward = staticmethod(patched_forward)

    def _assert_tensors_close(self, a: _StubTensor, b: _StubTensor, tol: float = 1e-12) -> None:
        self.assertEqual(a.shape, b.shape)
        flat_a = _StubTensor._flatten(a._data)
        flat_b = _StubTensor._flatten(b._data)
        for idx, (va, vb) in enumerate(zip(flat_a, flat_b)):
            self.assertAlmostEqual(
                va,
                vb,
                delta=tol,
                msg=f"Mismatch at flat index {idx}: {va} != {vb}",
            )

    def test_benchmark_32_blocks_16_steps_sync_reduction(self) -> None:
        """32 blocks x 2 layers x 2 modes x 16 steps: 128 -> 1 tolist()/step (2,048 -> 16 total)."""
        num_blocks = 32
        num_steps = 16
        layers = ("attn", "mlp")
        modes = ("in", "out")
        dim = 4
        lengths = [3, 5, 2]
        total_rows = sum(lengths)

        blocks = [_StubAdaSingle(dim=dim, layers=layers, use_gate_b=(i % 2 == 0)) for i in range(num_blocks)]
        emb = _make_emb(batch=len(lengths), dim=dim, num_layers=len(layers))

        uncached_total_syncs = 0
        cached_total_syncs = 0

        for step in range(num_steps):
            hid_len_uncached = _CountingHidLen(lengths)
            hid_len_cached = _CountingHidLen(lengths)
            step_cache = _StepCache()

            for block_idx, block in enumerate(blocks):
                for layer in layers:
                    for mode in modes:
                        base_hid = _make_hid(total_rows, dim, seed_offset=0.001 * (step + block_idx))
                        hid_uncached = base_hid.clone()
                        hid_cached = base_hid.clone()

                        out_uncached = self.patched_forward(
                            block,
                            hid_uncached,
                            emb,
                            layer,
                            mode,
                            hid_len=hid_len_uncached,
                            cache=None,
                            branch_tag="vid",
                        )
                        out_cached = self.patched_forward(
                            block,
                            hid_cached,
                            emb,
                            layer,
                            mode,
                            hid_len=hid_len_cached,
                            cache=step_cache,
                            branch_tag="vid",
                        )
                        self._assert_tensors_close(out_cached, out_uncached)

            self.assertEqual(
                hid_len_uncached.tolist_calls,
                128,
                "Expected 128 uncached hid_len.tolist() calls per step",
            )
            self.assertEqual(
                hid_len_cached.tolist_calls,
                1,
                "Regression: hid_len.tolist() ran more than once per branch per step",
            )
            self.assertEqual(step_cache.calls, 128)
            self.assertIn("omnixpu_hid_len_list_vid", step_cache.store)
            self.assertIsInstance(step_cache.store["omnixpu_hid_len_list_vid"], tuple)
            self.assertEqual(step_cache.store["omnixpu_hid_len_list_vid"], tuple(lengths))

            uncached_total_syncs += hid_len_uncached.tolist_calls
            cached_total_syncs += hid_len_cached.tolist_calls

        self.assertEqual(uncached_total_syncs, 2048)
        self.assertEqual(cached_total_syncs, 16)

    def test_numerical_equivalence_against_legacy_forward(self) -> None:
        """Cached bounded forward matches both uncached bounded loop and legacy repeat_interleave."""
        dim = 4
        layers = ("attn", "mlp")
        lengths = [2, 4, 3]
        emb = _make_emb(batch=len(lengths), dim=dim, num_layers=len(layers))

        for use_gate_b in (True, False):
            block = _StubAdaSingle(dim=dim, layers=layers, use_gate_b=use_gate_b)
            legacy_cache = _StepCache()
            bounded_cache = _StepCache()
            hid_len_legacy = _CountingHidLen(lengths)
            hid_len_bounded = _CountingHidLen(lengths)

            for layer in layers:
                for mode in ("in", "out"):
                    base_hid = _make_hid(sum(lengths), dim)
                    out_legacy = block.forward(
                        base_hid.clone(),
                        emb,
                        layer,
                        mode,
                        hid_len=hid_len_legacy,
                        cache=legacy_cache,
                        branch_tag="vid",
                    )
                    out_bounded = self.patched_forward(
                        block,
                        base_hid.clone(),
                        emb,
                        layer,
                        mode,
                        hid_len=hid_len_bounded,
                        cache=bounded_cache,
                        branch_tag="vid",
                    )
                    self._assert_tensors_close(out_bounded, out_legacy)

            self.assertEqual(hid_len_bounded.tolist_calls, 1)

    def test_multi_branch_isolation_vid_and_txt(self) -> None:
        """Separate branch_tag values ('vid' and 'txt') never share cached hid_len tuples."""
        dim = 4
        layers = ("attn", "mlp")
        block = _StubAdaSingle(dim=dim, layers=layers, use_gate_b=True)
        step_cache = _StepCache()

        vid_lengths = [4, 2, 3]
        txt_lengths = [2, 5]
        vid_hid_len = _CountingHidLen(vid_lengths)
        txt_hid_len = _CountingHidLen(txt_lengths)

        vid_emb = _make_emb(batch=len(vid_lengths), dim=dim, num_layers=len(layers), seed_offset=0.1)
        txt_emb = _make_emb(batch=len(txt_lengths), dim=dim, num_layers=len(layers), seed_offset=0.2)

        for layer in layers:
            for mode in ("in", "out"):
                vid_base = _make_hid(sum(vid_lengths), dim, seed_offset=0.3)
                txt_base = _make_hid(sum(txt_lengths), dim, seed_offset=0.4)

                vid_cached = self.patched_forward(
                    block,
                    vid_base.clone(),
                    vid_emb,
                    layer,
                    mode,
                    hid_len=vid_hid_len,
                    cache=step_cache,
                    branch_tag="vid",
                )
                txt_cached = self.patched_forward(
                    block,
                    txt_base.clone(),
                    txt_emb,
                    layer,
                    mode,
                    hid_len=txt_hid_len,
                    cache=step_cache,
                    branch_tag="txt",
                )

                vid_ref = self.patched_forward(
                    block,
                    vid_base.clone(),
                    vid_emb,
                    layer,
                    mode,
                    hid_len=_CountingHidLen(vid_lengths),
                    cache=None,
                    branch_tag="vid",
                )
                txt_ref = self.patched_forward(
                    block,
                    txt_base.clone(),
                    txt_emb,
                    layer,
                    mode,
                    hid_len=_CountingHidLen(txt_lengths),
                    cache=None,
                    branch_tag="txt",
                )
                self._assert_tensors_close(vid_cached, vid_ref)
                self._assert_tensors_close(txt_cached, txt_ref)

        self.assertEqual(vid_hid_len.tolist_calls, 1)
        self.assertEqual(txt_hid_len.tolist_calls, 1)
        self.assertEqual(step_cache.store["omnixpu_hid_len_list_vid"], tuple(vid_lengths))
        self.assertEqual(step_cache.store["omnixpu_hid_len_list_txt"], tuple(txt_lengths))

    def test_single_element_and_none_hid_len_paths_unchanged(self) -> None:
        """emb.shape[0] <= 1 and hid_len=None bypass bounded slicing and never touch cache/tolist."""
        dim = 4
        layers = ("attn", "mlp")
        block = _StubAdaSingle(dim=dim, layers=layers, use_gate_b=True)
        step_cache = _StepCache()

        # Single-element batch with hid_len provided.
        emb_single = _make_emb(batch=1, dim=dim, num_layers=len(layers))
        hid_len_single = _CountingHidLen([6])
        for mode in ("in", "out"):
            base_hid = _make_hid(6, dim)
            out = self.patched_forward(
                block,
                base_hid.clone(),
                emb_single,
                "attn",
                mode,
                hid_len=hid_len_single,
                cache=step_cache,
                branch_tag="vid",
            )
            ref = self.patched_forward(
                block,
                base_hid.clone(),
                emb_single,
                "attn",
                mode,
                hid_len=None,
                cache=None,
                branch_tag="vid",
            )
            self._assert_tensors_close(out, ref)
        self.assertEqual(hid_len_single.tolist_calls, 0)
        self.assertEqual(step_cache.calls, 0)

        # Multi-element batch with hid_len=None.
        emb_multi = _make_emb(batch=3, dim=dim, num_layers=len(layers))
        for mode in ("in", "out"):
            base_hid = _make_hid(3, dim)
            out = self.patched_forward(
                block,
                base_hid.clone(),
                emb_multi,
                "mlp",
                mode,
                hid_len=None,
                cache=step_cache,
                branch_tag="vid",
            )
            ref = block.forward(
                base_hid.clone(),
                emb_multi,
                "mlp",
                mode,
                hid_len=None,
                cache=None,
                branch_tag="vid",
            )
            self._assert_tensors_close(out, ref)
        self.assertEqual(step_cache.calls, 0)

    def test_source_guards_preserved(self) -> None:
        """_rewrite_forward still declines unknown upstream implementations."""

        def unknown_reshape(self, hid, emb):
            return hid

        patched, reason = self.mod._rewrite_forward(unknown_reshape)
        self.assertIsNone(patched)
        self.assertIn("reshape", reason)

        def unknown_modulation(self, hid, emb, idx, branch_tag, hid_len, cache):
            emb = emb.reshape(emb.shape[0], -1, len(self.layers), 3)
            if hid_len is not None:
                emb = cache(
                    f"emb_repeat_{idx}_{branch_tag}",
                    lambda: torch.repeat_interleave(emb, hid_len, dim=0),
                )

            return hid

        patched, reason = self.mod._rewrite_forward(unknown_modulation)
        self.assertIsNone(patched)
        self.assertIn("modulation", reason)

        def already_bounded(self, hid, emb):
            emb = emb.reshape(emb.shape[0], self.dim, -1, 3)
            return hid

        patched, reason = self.mod._rewrite_forward(already_bounded)
        self.assertIsNone(patched)
        self.assertIn("already bounded", reason)


if __name__ == "__main__":
    unittest.main()
