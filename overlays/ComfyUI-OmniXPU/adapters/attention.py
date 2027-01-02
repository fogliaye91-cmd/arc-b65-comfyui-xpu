import glob
import hashlib
import logging
import os
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

import torch

from ..patches.debug import log_debug_event
from .errors import is_fatal_accelerator_error

log = logging.getLogger("ComfyUI-OmniXPU")

_cute_call_count = 0
_esimd_call_count = 0
_attention_fallback_count = 0
_attention_fallback_reasons = {}
_attention_route_counts = {}
_attention_failed_contracts = set()
_attention_experimental_warning_emitted = False
_attention_traced_contracts = set()
_vision_status = None

_MINIMAX_H3_H56_CUTE_MIN_SEQUENCE = 31
_MINIMAX_H3_VAE_D64_CUTE_MIN_SEQUENCE = 6
_CUTE_D128_MAX_DENSE_ELEMENTS = (1 << 31) - 1
# Short rectangular queries can lose their CUTE advantage to tail work.
_BMG_D128_PREFIX_MIN_QUERY = 2048
_VALIDATE_OUTPUT_ENV = "OMNIXPU_VALIDATE_ATTENTION_OUTPUT"
_MASKED_D128_DSO_ENV = "OMNIXPU_EXPERIMENTAL_MASKED_D128_DSO"
_MASKED_D128_SHA_ENV = "OMNIXPU_EXPERIMENTAL_MASKED_D128_SHA256"
_MASKED_D128_PARTITIONS_ENV = "OMNIXPU_EXPERIMENTAL_MASKED_D128_PARTITIONS"
_masked_d128_loaded = None

# ── Attention backend selection ──────────────────────────────────────────────
# OMNI_ATTN_BACKEND selects which attention routing policy the patched ComfyUI
# path uses:
#   auto   (default outside Windows) — use platform/workflow-tuned routes where
#                      validated, then
#                      cute for d128 self-attention and exact safe cross routes,
#                      and PyTorch for every remaining attention contract.
#                      Auto never selects the ESIMD attention backend.
#   cute             — CUTLASS-SYCL FMHA (omni_xpu_kernel.cute). fp32 accumulation,
#                      so it does NOT overflow on large activations (Qwen-Image etc.)
#                      where the ESIMD fp16-accumulator kernel can. Unsupported
#                      shapes fall back to PyTorch rather than switching backend.
#   esimd            — omni_xpu_kernel.sdp (hand-written ESIMD flash attention;
#                      ~6% faster on large self-attn but fp16 accumulator).
#   torch            — no cute/esimd; always fall back to PyTorch SDPA.
# The cute backend prefers the packaged omni_xpu_kernel.cute module and falls
# back to a raw native extension (OMNI_CUTE_FMHA_SO overrides the path).
#
# Windows defaults to the upstream PyTorch SDPA path. ESIMD remains available
# only through an explicit OMNI_ATTN_BACKEND=esimd opt-in.
_default_backend = "torch" if sys.platform == "win32" else "auto"
_backend = os.environ.get("OMNI_ATTN_BACKEND", _default_backend).lower()
_backend_name = _backend  # for logging
_backend_sdp = None  # callable(q_blhd, k_blhd, v_blhd) -> out_blhd
_torch_sdpa_count = 0


def _record_attention_route(route):
    if torch.compiler.is_compiling():
        return 0
    count = _attention_route_counts.get(route, 0) + 1
    _attention_route_counts[route] = count
    return count


def _validate_attention_output():
    value = os.environ.get(_VALIDATE_OUTPUT_ENV, "0").strip().lower()
    return value not in ("", "0", "false", "no", "off")


def _attention_tensor_contract(tensor):
    return (
        tuple(tensor.shape),
        tuple(tensor.stride()),
        str(tensor.dtype),
        str(tensor.device),
    )


def _attention_layout(tensor):
    shape = tuple(tensor.shape)
    stride = tuple(tensor.stride())
    if len(shape) != 4 or len(stride) != 4 or stride[3] != 1:
        return "other"
    _, heads, seq, dim_head = shape
    if stride[1] == seq * dim_head and stride[2] == dim_head:
        return "packed_bhld"
    if stride[1] == dim_head and stride[2] == heads * dim_head:
        return "blhd_backed"
    return "strided_bhld"


def _attention_caller():
    import inspect

    frame = inspect.currentframe()
    try:
        frame = frame.f_back if frame is not None else None
        while frame is not None:
            module = frame.f_globals.get("__name__", "")
            if (
                module != __name__
                and module != "comfy.ldm.modules.attention"
                and (
                    module.startswith("comfy.")
                    or module.startswith("custom_nodes.")
                )
            ):
                return f"{module}:{frame.f_code.co_name}:{frame.f_lineno}"
            frame = frame.f_back
    finally:
        del frame
    return "unknown"


_TRACE_CONTRACTS = os.environ.get("OMNI_ATTN_TRACE_CONTRACTS", "0") in {"1", "true", "yes"}


def _is_debug_enabled():
    return os.environ.get("OMNIXPU_DEBUG", "0").strip().lower() in {"1", "true", "yes"}


_DEBUG_ENABLED = _is_debug_enabled()


def _trace_attention_contract(
    q,
    k,
    v,
    heads,
    mask,
    skip_reshape,
    skip_output_reshape,
):
    if torch.compiler.is_compiling():
        return
    if not _TRACE_CONTRACTS:
        return
    contract = (
        _attention_tensor_contract(q),
        _attention_tensor_contract(k),
        _attention_tensor_contract(v),
        int(heads),
        mask is not None,
        bool(skip_reshape),
        bool(skip_output_reshape),
    )
    if contract in _attention_traced_contracts:
        return
    _attention_traced_contracts.add(contract)
    log.info(
        "[OmniXPU] attention contract: caller=%s heads=%d "
        "q=%s/%s/%s k=%s/%s/%s v=%s/%s/%s "
        "dtype=%s device=%s mask=%s skip_reshape=%s "
        "skip_output_reshape=%s",
        _attention_caller(),
        heads,
        tuple(q.shape),
        tuple(q.stride()),
        _attention_layout(q) if skip_reshape else "bld",
        tuple(k.shape),
        tuple(k.stride()),
        _attention_layout(k) if skip_reshape else "bld",
        tuple(v.shape),
        tuple(v.stride()),
        _attention_layout(v) if skip_reshape else "bld",
        q.dtype,
        q.device,
        mask is not None,
        skip_reshape,
        skip_output_reshape,
    )


_torch_major_minor_cache = None


def _torch_major_minor():
    # Phase-1: memoized; was re-parsing torch.__version__ 4-5x per attention call.
    global _torch_major_minor_cache
    if _torch_major_minor_cache is None:
        _torch_major_minor_cache = _torch_major_minor_uncached()
    return _torch_major_minor_cache


def _torch_major_minor_uncached():
    try:
        components = torch.__version__.split("+", 1)[0].split(".")
        return int(components[0]), int(components[1])
    except (AttributeError, IndexError, ValueError):
        return None


# Keep this closed: a kernel capability bit does not validate a future Torch
# minor or a different device target for these workflow-specific routes.
_VALIDATED_ROUTED_TORCH_BY_TARGET = {
    "ptl-h": frozenset({(2, 11), (2, 12)}),
    "bmg": frozenset({(2, 11), (2, 12), (2, 13), (2, 14), (2, 15), (2, 16)}),
}


def _torch_supports_versioned_routes():
    version = _torch_major_minor()
    target = _omni_xpu_target()
    return version in _VALIDATED_ROUTED_TORCH_BY_TARGET.get(target, ())


_omni_xpu_target_cache = (False, None)


def _omni_xpu_target():
    # Phase-1: memoized; was importing omni_xpu_kernel + getattr up to 5x per call.
    global _omni_xpu_target_cache
    if not _omni_xpu_target_cache[0]:
        _omni_xpu_target_cache = (True, _omni_xpu_target_uncached())
    return _omni_xpu_target_cache[1]


def _omni_xpu_target_uncached():
    try:
        import omni_xpu_kernel as pkg

        return getattr(pkg, "__xpu_target__", None)
    except ImportError:
        return None


def _use_ptl_torch_sdpa(
    q,
    heads,
    dim_head,
    q_len,
    kv_len,
    skip_reshape,
    skip_output_reshape,
    *,
    prechecked=False,
):
    """Select the guarded PTL-H workflow shapes on validated Torch minors."""
    is_zimage = heads == 30 and q_len in (64, 1024, 1088)
    is_krea2 = heads == 48 and q_len == 4192
    if not (
        (is_zimage or is_krea2)
        and q_len == kv_len
        and skip_reshape
        and not skip_output_reshape
        and q.dtype == torch.bfloat16
    ):
        return False
    if prechecked:
        return True
    return (
        _backend == "auto"
        and _backend_name == "cute"
        and _omni_xpu_target() == "ptl-h"
        and _torch_supports_versioned_routes()
        and dim_head == 128
    )


def _is_dense_bhld(tensor, batch, heads, seq, dim_head):
    try:
        shape = tensor.shape
        strides = tensor.stride()
    except (AttributeError, TypeError):
        return False
    if shape != (batch, heads, seq, dim_head):
        return False
    if len(strides) != 4 or strides[3] != 1:
        return False
    if strides[0] != heads * seq * dim_head:
        return False
    packed_bhld = strides[1] == seq * dim_head and strides[2] == dim_head
    blhd_backed = strides[1] == dim_head and strides[2] == heads * dim_head
    return packed_bhld or blhd_backed


def _is_minimax_h3_h56_bhld(tensor, seq):
    try:
        shape = tensor.shape
        strides = tensor.stride()
    except (AttributeError, TypeError):
        return False
    return (
        shape == (1, 56, seq, 128)
        and len(strides) == 4
        and strides[0] > 0
        and strides[1] == 128
        and (strides[2] == 7168 or strides[2] == 21504)
        and strides[3] == 1
    )


def _is_minimax_h3_vae_d64_bhld(tensor, seq, batch, *, value):
    try:
        shape = tensor.shape
        strides = tensor.stride()
    except (AttributeError, TypeError):
        return False
    if shape != (batch, 32, seq, 64):
        return False
    s0 = seq * 2048
    if value:
        return strides == (s0 * 3, 192, 6144, 1)
    return strides == (s0, 64, 2048, 1) or strides == (s0 * 3, 192, 6144, 1)


def _minimax_h3_vae_d64_qk_for_native(tensor):
    if tensor.stride()[1] == 64:
        return tensor
    # ComfyUI 0.37 keeps Q/K as slices of packed [Q,K,V] after in-place
    # RMS/RoPE. The native B1 kernel needs dense BLHD-backed Q/K; V keeps its
    # validated interleaved view. Materialize only the two required carriers.
    return tensor.transpose(1, 2).contiguous().transpose(1, 2)


def _run_minimax_h3_vae_d64(q, k, v, batch, seq, heads, width, sdp_fn=None):
    if sdp_fn is None:
        sdp_fn = _backend_sdp.sdp_minimax_h3_vae_d64
    if batch == 1:
        out = sdp_fn(
            _minimax_h3_vae_d64_qk_for_native(q),
            _minimax_h3_vae_d64_qk_for_native(k), v,
        )
        return out.transpose(1, 2).reshape(batch, seq, heads * width)
    pieces = []
    for index in range(batch):
        q_part = _minimax_h3_vae_d64_qk_for_native(q[index:index + 1])
        k_part = _minimax_h3_vae_d64_qk_for_native(k[index:index + 1])
        out = sdp_fn(
            q_part, k_part, v[index:index + 1],
        )
        pieces.append(out.transpose(1, 2).reshape(1, seq, heads * width))
    return torch.cat(pieces, dim=0)


def _minimax_h3_vae_d64_contract(dtype, b, heads, q_len, q, k, v):
    return (
        "minimax_h3_vae_d64",
        str(dtype),
        b,
        heads,
        q_len,
        tuple(q.stride()),
        tuple(k.stride()),
        tuple(v.stride()),
    )


def _use_bmg_minimax_h3_vae_d64(
    q,
    k,
    v,
    b,
    heads,
    dim_head,
    q_len,
    kv_len,
    skip_reshape,
    skip_output_reshape,
    *,
    prechecked=False,
):
    if not prechecked:
        capability = getattr(
            _backend_sdp, "supports_minimax_h3_vae_d64", None
        )
        if not (
            _backend_name == "cute"
            and _omni_xpu_target() == "bmg"
            and _torch_supports_versioned_routes()
            and callable(capability)
            and capability()
            and dim_head == 64
            and q.device.type == "xpu"
        ):
            return False
    return (
        1 <= b <= 4
        and heads == 32
        and q_len == kv_len
        and q_len >= _MINIMAX_H3_VAE_D64_CUTE_MIN_SEQUENCE
        and skip_reshape
        and not skip_output_reshape
        and q.dtype == torch.float16
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and k.device == q.device
        and v.device == q.device
        and _is_minimax_h3_vae_d64_bhld(q, q_len, b, value=False)
        and _is_minimax_h3_vae_d64_bhld(k, q_len, b, value=False)
        and _is_minimax_h3_vae_d64_bhld(v, q_len, b, value=True)
    )


def _use_workflow_cute_d120(
    q,
    k,
    v,
    heads,
    dim_head,
    q_len,
    kv_len,
    skip_reshape,
    skip_output_reshape,
    *,
    prechecked=False,
):
    if not prechecked:
        capability = getattr(_backend_sdp, "supports_d120_bhld", None)
        if not (
            _backend == "auto"
            and _backend_name == "cute"
            and _omni_xpu_target() in ("ptl-h", "bmg")
            and _torch_supports_versioned_routes()
            and callable(capability)
            and capability()
            and dim_head == 120
            and q.device.type == "xpu"
        ):
            return False
    return (
        heads == 28
        and q_len == kv_len
        and q_len in (4096, 4205)
        and skip_reshape
        and not skip_output_reshape
        and q.dtype == torch.float16
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and k.device.type == "xpu"
        and v.device.type == "xpu"
        and _is_dense_bhld(q, 1, heads, q_len, dim_head)
        and _is_dense_bhld(k, 1, heads, kv_len, dim_head)
        and _is_dense_bhld(v, 1, heads, kv_len, dim_head)
    )


def _is_dense_bld(tensor, batch, seq, width):
    try:
        shape = tuple(tensor.shape)
        strides = tensor.stride()
    except (AttributeError, TypeError):
        return False
    return (
        shape == (batch, seq, width)
        and len(strides) == 3
        and strides == (seq * width, width, 1)
    )


def _b1_dense_segment_bhld(tensor, seq, heads, dim_head, skip_reshape):
    """Normalize only the unused B1 stride of a dense sequence slice."""
    width = heads * dim_head
    if skip_reshape:
        shape = (1, heads, seq, dim_head)
        if tuple(tensor.shape) != shape:
            return None
        stride = tuple(tensor.stride())
        if len(stride) != 4 or stride[3] != 1:
            return None
        packed = stride[1:3] == (seq * dim_head, dim_head)
        blhd_backed = stride[1:3] == (dim_head, width)
        if not (packed or blhd_backed):
            return None
        return tensor.as_strided(
            shape, (seq * width, stride[1], stride[2], 1),
            tensor.storage_offset(),
        )
    shape = (1, seq, width)
    if tuple(tensor.shape) != shape or tuple(tensor.stride())[1:] != (width, 1):
        return None
    normalized = tensor.as_strided(
        shape, (seq * width, width, 1), tensor.storage_offset()
    )
    return normalized.view(1, seq, heads, dim_head).transpose(1, 2)


def _prepare_experimental_masked_d128(
    q, k, v, mask, b, heads, dim_head, q_len, kv_len,
    skip_reshape, attn_precision, kwargs,
    *,
    variant=None,
    prechecked=False,
):
    """Opt-in actual-bool-mask sidecar; default and unsupported calls are unchanged."""
    if not prechecked:
        variant = os.environ.get(_MASKED_D128_PARTITIONS_ENV)
        if not (
            variant in ("1", "4", "direct")
            and os.environ.get(_MASKED_D128_DSO_ENV)
            and os.environ.get(_MASKED_D128_SHA_ENV)
            and _backend_name == "cute"
            and _omni_xpu_target() == "bmg"
            and _torch_supports_versioned_routes()
            and dim_head == 128
            and mask is not None
        ):
            return None
    if not (
        not torch.compiler.is_compiling()
        and b == 1 and heads == 32
        and q_len > 0 and kv_len > 0
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.device.type == "xpu" and k.device == q.device == v.device
        and mask.device == q.device
        and mask.dtype == torch.bool and mask.ndim == 2
        and tuple(mask.shape) == (q_len, kv_len)
        and mask.is_contiguous()
        and attn_precision is None
        and not kwargs.get("is_causal", False)
        and not kwargs.get("dropout_p", 0.0)
        and not kwargs.get("enable_gqa", False)
        and "scale" not in kwargs
        and kwargs.get("_inside_attn_wrapper", True) is True
        and not (set(kwargs) - {"transformer_options", "is_causal", "dropout_p",
                                "enable_gqa", "_inside_attn_wrapper"})
        and not any(getattr(t, "requires_grad", False) for t in (q, k, v))
        and q_len * 4096 <= _CUTE_D128_MAX_DENSE_ELEMENTS
        and kv_len * 4096 <= _CUTE_D128_MAX_DENSE_ELEMENTS
        and q_len * kv_len <= _CUTE_D128_MAX_DENSE_ELEMENTS
        and (variant == "direct" or
             int(variant) * 32 * q_len * 144 <= _CUTE_D128_MAX_DENSE_ELEMENTS)
    ):
        return None
    tensors = tuple(
        _b1_dense_segment_bhld(t, length, heads, dim_head, skip_reshape)
        for t, length in ((q, q_len), (k, kv_len), (v, kv_len))
    )
    if any(t is None for t in tensors):
        return None
    return (variant, *tensors)


def _run_experimental_masked_d128(
    prepared, mask, *, configured_path=None, expected=None
):
    global _masked_d128_loaded
    if configured_path is None:
        configured_path = os.environ[_MASKED_D128_DSO_ENV]
    if expected is None:
        expected = os.environ[_MASKED_D128_SHA_ENV]
    identity = (configured_path, expected)
    if _masked_d128_loaded != identity:
        if _masked_d128_loaded is not None:
            raise RuntimeError("masked D128 sidecar identity cannot change in process")
        path = Path(configured_path).resolve()
        if len(expected) != 64 or not path.is_file():
            raise RuntimeError("masked D128 sidecar path/SHA is incomplete")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError("masked D128 sidecar SHA mismatch")
        torch.ops.load_library(str(path))
        _masked_d128_loaded = identity
    if prepared[0] == "direct":
        op = torch.ops.qwen21_masked_direct_d128.sdp_direct
    else:
        namespace = torch.ops.qwen21_masked_d128
        op = namespace.sdp if prepared[0] == "1" else namespace.sdp_split4
    return op(*prepared[1:], mask)


_ANIMATE2_CROSS_ENV = "OMNIXPU_ANIMATE2_CROSS"
_ANIMATE2_SHAPES_ENV = "OMNIXPU_ANIMATE2_SHAPES"
_ANIMATE2_HEADS = 40
_UNSET = object()


def _animate2_cross_enabled():
    value = os.environ.get(_ANIMATE2_CROSS_ENV, "1").strip().lower()
    return value not in ("", "0", "false", "no", "off")


def _parse_animate2_shapes(spec=None):
    if spec is None:
        spec = os.environ.get(_ANIMATE2_SHAPES_ENV, "all")
    spec = spec.strip().lower()
    if spec in ("", "all", "*"):
        return None
    rules = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        q_spec, sep, kv_spec = item.partition(":")
        if not sep:
            continue
        q_tok = q_spec.strip()
        kv_tok = kv_spec.strip()
        if q_tok == "*":
            q_val = None
        else:
            try:
                q_int = int(q_tok)
            except ValueError:
                continue
            if str(q_int) != q_tok:
                continue
            q_val = q_int
        if kv_tok == "*":
            kv_val = None
        else:
            try:
                kv_int = int(kv_tok)
            except ValueError:
                continue
            if str(kv_int) != kv_tok:
                continue
            kv_val = kv_int
        rules.append((q_val, kv_val))
    return tuple(rules)


def _animate2_shape_matches(q_len, kv_len, rules):
    if rules is None:
        return True
    for q_val, kv_val in rules:
        if (q_val is None or q_val == q_len) and (
            kv_val is None or kv_val == kv_len
        ):
            return True
    return False


def _animate2_shape_allowed(q_len, kv_len):
    return _animate2_shape_matches(q_len, kv_len, _parse_animate2_shapes())


def _is_animate2_cute_shape(
    b, heads, dim_head, q_len, kv_len, dtype, *, enabled=None, shapes=_UNSET
):
    """Admission for Wan Animate 2 (14B, heads=40) cross-attention.

    The BMG D128 BHLD CUTE kernel was measured on an idle GPU to accept every
    Animate 2 cross shape (q44550/kv512, q44550/kv257, q42525/kv512,
    q42525/kv257, q2025/kv46575, q2025/kv44550) at heads=40 in both FP16 and
    BF16, with the same fp32-relative error as Torch SDPA and 1.35-1.54x the
    throughput. A sweep over realistic geometries (512x512 through 1920x1088,
    21-121 frames) and over shape edges (prime, odd, q>>kv, kv>>q, up to
    q=262144 / kv=269280) found no shape sensitivity. The bf16-only /
    heads==32 / kv_len==1024 restrictions above are therefore an admission-list
    limitation, not a kernel capability limit. The route is enabled by default;
    set OMNIXPU_ANIMATE2_CROSS=0 to restore the previous routing for diagnosis.

    Wan 2.2 14B T2V is also heads=40 / d128 / fp16, and its q75600/kv512 cross
    contract has a dedicated validated route (_use_bmg_wan22_cute_cross) that
    is checked *after* this one in the dispatcher. That exact shape is excluded
    here so the default route never diverts another model off its validated
    kernel. Animate 2 can reach the same shape (hw=3600 at 1280x720 with 77
    frames), in which case it simply takes the Wan 2.2 kernel instead -- same
    attention math, still a CUTE route, just marginally slower. The exclusion
    is FP16-only because sdp_wan22_cross rejects BF16 outright ("Wan 2.2 cross
    attention requires FP16 Q/K/V"), so excluding BF16 there would hand the
    shape to Torch rather than to a faster kernel.
    """
    if dtype == torch.float16 and q_len == 75600 and kv_len == 512:
        return False
    if enabled is None:
        enabled = _animate2_cross_enabled()
    if not (
        enabled
        and b == 1
        and heads == _ANIMATE2_HEADS
        and dim_head == 128
        and dtype in (torch.float16, torch.bfloat16)
        and q_len != kv_len
        and q_len >= 256
        and kv_len >= 128
    ):
        return False
    if shapes is _UNSET:
        return _animate2_shape_allowed(q_len, kv_len)
    return _animate2_shape_matches(q_len, kv_len, shapes)


def _bmg_d128_contract(
    dtype, b, heads, q_len, kv_len, q_bhld, k_bhld, v_bhld, skip_output_reshape
):
    return (
        str(dtype),
        b,
        heads,
        q_len,
        kv_len,
        tuple(q_bhld.stride()),
        tuple(k_bhld.stride()),
        tuple(v_bhld.stride()),
        skip_output_reshape,
    )


def _prepare_bmg_d128_bhld_cute(
    q,
    k,
    v,
    b,
    heads,
    dim_head,
    q_len,
    kv_len,
    skip_reshape,
    skip_output_reshape,
    mask,
    attn_precision,
    kwargs,
    *,
    prechecked=False,
    animate2_enabled=None,
    animate2_shapes=_UNSET,
):
    if heads not in (32, 40, 56):
        return None
    if not prechecked:
        capability = getattr(_backend_sdp, "supports_d128_bhld", None)
        if not (
            _backend_name == "cute"
            and _omni_xpu_target() == "bmg"
            and _torch_supports_versioned_routes()
            and callable(capability)
            and capability()
            and dim_head == 128
            and q.device.type == "xpu"
        ):
            return None

    q_dtype = q.dtype
    prefix_rectangular = False
    minimax_h3_attention = False

    if heads == 56:
        if not (
            b == 1
            and q_dtype == torch.bfloat16
            and q_len == kv_len
            and q_len >= _MINIMAX_H3_H56_CUTE_MIN_SEQUENCE
            and skip_reshape
            and not skip_output_reshape
        ):
            return None
        minimax_h3_attention = True
    elif heads == _ANIMATE2_HEADS:
        if not _is_animate2_cute_shape(
            b,
            heads,
            dim_head,
            q_len,
            kv_len,
            q_dtype,
            enabled=animate2_enabled,
            shapes=animate2_shapes,
        ):
            return None
    else:  # heads == 32
        if q_dtype != torch.bfloat16:
            return None
        self_attention = q_len == kv_len and q_len >= 768
        cross_attention = kv_len == 1024 and q_len >= 1024
        if b == 2:
            if not (self_attention or cross_attention):
                return None
        elif b == 1:
            if not cross_attention:
                prefix_rectangular = (
                    q_len >= _BMG_D128_PREFIX_MIN_QUERY
                    and kv_len > q_len
                    and mask is None
                    and attn_precision is None
                    and not kwargs.get("is_causal", False)
                    and not kwargs.get("dropout_p", 0.0)
                    and not any(
                        getattr(t, "requires_grad", False) for t in (q, k, v)
                    )
                    and q_len * heads * dim_head <= _CUTE_D128_MAX_DENSE_ELEMENTS
                    and kv_len * heads * dim_head <= _CUTE_D128_MAX_DENSE_ELEMENTS
                )
                if not prefix_rectangular:
                    return None
        else:
            return None

    if not (
        k.dtype == q_dtype
        and v.dtype == q_dtype
        and k.device == q.device
        and v.device == q.device
    ):
        return None

    if prefix_rectangular:
        q_bhld = _b1_dense_segment_bhld(q, q_len, heads, dim_head, skip_reshape)
        k_bhld = _b1_dense_segment_bhld(k, kv_len, heads, dim_head, skip_reshape)
        v_bhld = _b1_dense_segment_bhld(v, kv_len, heads, dim_head, skip_reshape)
        if q_bhld is None or k_bhld is None or v_bhld is None:
            return None
    elif skip_reshape:
        q_bhld, k_bhld, v_bhld = q, k, v
    else:
        width = heads * dim_head
        if not (
            _is_dense_bld(q, b, q_len, width)
            and _is_dense_bld(k, b, kv_len, width)
            and _is_dense_bld(v, b, kv_len, width)
        ):
            return None
        q_bhld = q.view(b, q_len, heads, dim_head).transpose(1, 2)
        k_bhld = k.view(b, kv_len, heads, dim_head).transpose(1, 2)
        v_bhld = v.view(b, kv_len, heads, dim_head).transpose(1, 2)

    if minimax_h3_attention:
        valid_layouts = (
            _is_minimax_h3_h56_bhld(q_bhld, q_len)
            and _is_minimax_h3_h56_bhld(k_bhld, q_len)
            and _is_minimax_h3_h56_bhld(v_bhld, q_len)
        ) or (
            _is_dense_bhld(q_bhld, b, heads, q_len, dim_head)
            and _is_dense_bhld(k_bhld, b, heads, kv_len, dim_head)
            and _is_dense_bhld(v_bhld, b, heads, kv_len, dim_head)
        )
    else:
        valid_layouts = (
            _is_dense_bhld(q_bhld, b, heads, q_len, dim_head)
            and _is_dense_bhld(k_bhld, b, heads, kv_len, dim_head)
            and _is_dense_bhld(v_bhld, b, heads, kv_len, dim_head)
        )
    if not valid_layouts:
        return None

    return q_bhld, k_bhld, v_bhld


def _use_bmg_wan22_cute_cross(
    q,
    k,
    v,
    heads,
    dim_head,
    q_len,
    kv_len,
    skip_reshape,
    skip_output_reshape,
    *,
    prechecked=False,
):
    if not prechecked:
        capability = getattr(_backend_sdp, "supports_wan22_cross", None)
        if not (
            _backend_name == "cute"
            and _omni_xpu_target() == "bmg"
            and _torch_supports_versioned_routes()
            and callable(capability)
            and capability()
            and dim_head == 128
            and q.device.type == "xpu"
        ):
            return False
    return (
        heads == 40
        and q_len == 75600
        and kv_len == 512
        and not skip_reshape
        and not skip_output_reshape
        and q.dtype == torch.float16
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and k.device.type == "xpu"
        and v.device.type == "xpu"
    )


def _default_cute_extension():
    # Ship next to the omni_xpu_kernel package by default.
    try:
        import omni_xpu_kernel as pkg

        d = os.path.dirname(os.path.abspath(pkg.__file__))
        root = os.path.join(d, "cute", "cute_fmha_torch")
        for suffix in (*EXTENSION_SUFFIXES, ".pyd", ".so"):
            exact = root + suffix
            if os.path.isfile(exact):
                return exact
            matches = sorted(glob.glob(root + "*" + suffix))
            if matches:
                return matches[0]
        return root + (".pyd" if sys.platform == "win32" else ".so")
    except Exception:
        return ""


def _load_cute_backend():
    # Preferred: the packaged submodule handles native extension discovery.
    try:
        from omni_xpu_kernel import cute as _cute

        if _cute is not None and _cute.is_available():
            return _cute, None
    except Exception:
        pass
    # Fallback: load a raw extension directly (development/path override).
    extension = (
        os.environ.get("OMNI_CUTE_FMHA_SO", "")
        or _default_cute_extension()
    )
    if not extension or not os.path.exists(extension):
        return None, (
            "cute backend unavailable "
            f"(native extension not found: {extension})"
        )
    try:
        torch.ops.load_library(extension)
        fn = torch.ops.cute_fmha.sdp

        class _Wrap:
            @staticmethod
            def supports_fp32_d72_bhld():
                return hasattr(torch.ops.cute_fmha, "sdp_bhld_fp32_d72")

            @staticmethod
            def sdp_bhld_fp32_d72(q, k, v):
                return torch.ops.cute_fmha.sdp_bhld_fp32_d72(q, k, v)

            @staticmethod
            def sdp(q, k, v):
                return fn(q, k, v)

            @staticmethod
            def supports_wan22_cross():
                return hasattr(
                    torch.ops.cute_fmha,
                    "sdp_wan22_cross",
                )

            @staticmethod
            def sdp_wan22_cross(q, k, v):
                return torch.ops.cute_fmha.sdp_wan22_cross(q, k, v)

            @staticmethod
            def supports_d128_bhld():
                return hasattr(
                    torch.ops.cute_fmha,
                    "sdp_bhld_d128",
                )

            @staticmethod
            def sdp_bhld_d128(q, k, v):
                return torch.ops.cute_fmha.sdp_bhld_d128(q, k, v)

            @staticmethod
            def supports_minimax_h3_vae_d64():
                return hasattr(
                    torch.ops.cute_fmha,
                    "sdp_minimax_h3_vae_d64",
                )

            @staticmethod
            def sdp_minimax_h3_vae_d64(q, k, v):
                return torch.ops.cute_fmha.sdp_minimax_h3_vae_d64(q, k, v)

        return _Wrap, None
    except Exception as e:
        return None, f"cute load failed: {e}"


def get_stats():
    return {
        "policy": _backend,
        "backend": _backend_name,
        "cute": _cute_call_count,
        "esimd": _esimd_call_count,
        "torch_sdpa": _torch_sdpa_count,
        "fallback": _attention_fallback_count,
        "reasons": dict(_attention_fallback_reasons),
        "routes": dict(_attention_route_counts),
        "quarantined_contracts": len(_attention_failed_contracts),
        "vision": _vision_status() if _vision_status is not None else None,
    }


def apply():
    global _backend_sdp, _backend_name, _vision_status, _DEBUG_ENABLED
    import sys

    _DEBUG_ENABLED = _is_debug_enabled()
    debug_enabled = _DEBUG_ENABLED

    probe = sys.modules.get("ComfyUI-OmniXPU.probe")
    target = _omni_xpu_target()

    # Resolve the requested backend.
    if _backend not in {"auto", "cute", "esimd", "torch"}:
        return False, f"invalid OMNI_ATTN_BACKEND={_backend!r}"
    if _backend == "torch":
        # Force PyTorch SDPA everywhere: do not patch at all.
        return False, "OMNI_ATTN_BACKEND=torch (using PyTorch SDPA, no patch)"
    elif _backend in {"auto", "cute"}:
        wrap, err = _load_cute_backend()
        if wrap is not None:
            _backend_sdp = wrap
            _backend_name = "cute"
        elif _backend == "auto":
            return (
                False,
                "cute backend unavailable "
                f"({err}); auto keeps PyTorch SDPA",
            )
        else:
            return False, err
    else:  # esimd
        if probe is None or probe.sdp is None:
            return False, "omni_xpu_kernel sdp not available"
        _backend_sdp = probe.sdp
        _backend_name = "esimd"

    import comfy.ldm.modules.attention as attn_mod

    if not hasattr(attn_mod, "attention_pytorch"):
        return False, "attention_pytorch not found"

    _pytorch_fallback = attn_mod.attention_pytorch
    wrap_attn = attn_mod.wrap_attn

    # Resolve startup-invariant dispatch state, backend capabilities, bound
    # kernel callables, and startup environment flags once in apply() so the
    # per-call hot path performs zero capability probes and zero env lookups.
    policy = _backend
    selected_sdp = _backend_sdp
    selected_backend = _backend_name
    is_cute = selected_backend == "cute"
    is_esimd = selected_backend == "esimd"
    is_bmg = target == "bmg"
    is_ptl_h = target == "ptl-h"
    versioned_routes = _torch_supports_versioned_routes()
    fp16 = torch.float16
    bf16 = torch.bfloat16

    can_ptl_torch_sdpa = (
        policy == "auto" and is_cute and is_ptl_h and versioned_routes
    )

    _cap_d120 = getattr(selected_sdp, "supports_d120_bhld", None)
    supports_d120_bhld = bool(
        policy == "auto"
        and is_cute
        and target in ("ptl-h", "bmg")
        and versioned_routes
        and callable(_cap_d120)
        and _cap_d120()
    )
    sdp_bhld_d120 = (
        getattr(selected_sdp, "sdp_bhld_d120", None)
        if supports_d120_bhld
        else None
    )

    _cap_d128 = getattr(selected_sdp, "supports_d128_bhld", None)
    supports_d128_bhld = bool(
        is_cute
        and is_bmg
        and versioned_routes
        and callable(_cap_d128)
        and _cap_d128()
    )
    sdp_bhld_d128 = (
        getattr(selected_sdp, "sdp_bhld_d128", None)
        if supports_d128_bhld
        else None
    )

    _cap_wan22 = getattr(selected_sdp, "supports_wan22_cross", None)
    supports_wan22_cross = bool(
        is_cute
        and is_bmg
        and versioned_routes
        and callable(_cap_wan22)
        and _cap_wan22()
    )
    sdp_wan22_cross = (
        getattr(selected_sdp, "sdp_wan22_cross", None)
        if supports_wan22_cross
        else None
    )

    _cap_h3_vae = getattr(selected_sdp, "supports_minimax_h3_vae_d64", None)
    supports_minimax_h3_vae_d64 = bool(
        is_cute
        and is_bmg
        and versioned_routes
        and callable(_cap_h3_vae)
        and _cap_h3_vae()
    )
    sdp_minimax_h3_vae_d64 = (
        getattr(selected_sdp, "sdp_minimax_h3_vae_d64", None)
        if supports_minimax_h3_vae_d64
        else None
    )

    sdp_fn = getattr(selected_sdp, "sdp", None)

    validate_output_env = _validate_attention_output()
    validate_generic_output = is_esimd or validate_output_env
    animate2_cross_enabled = _animate2_cross_enabled()
    animate2_shapes_rules = _parse_animate2_shapes()

    masked_d128_variant = os.environ.get(_MASKED_D128_PARTITIONS_ENV)
    masked_d128_dso = os.environ.get(_MASKED_D128_DSO_ENV)
    masked_d128_sha = os.environ.get(_MASKED_D128_SHA_ENV)
    masked_d128_enabled = bool(
        is_cute
        and is_bmg
        and versioned_routes
        and masked_d128_variant in ("1", "4", "direct")
        and masked_d128_dso
        and masked_d128_sha
    )

    policy_details = {"policy": policy}
    ptl_torch_details = {"backend": "torch", "route": "ptl_torch_workflow"}
    d120_details = {"backend": "cute", "route": "boogu_cute_d120_bhld"}
    wan22_details = {"backend": "cute", "route": "wan22_t2v_turbo_720p_cross"}
    h3_vae_details = {
        "backend": "cute",
        "route": "minimax_h3_video_vae_fp16_d64",
    }
    generic_details = {"backend": selected_backend}
    masked_details_by_route = {
        "bmg_b1_bf16_d128_masked_direct": {
            "backend": "cute",
            "route": "bmg_b1_bf16_d128_masked_direct",
        },
        "bmg_b1_bf16_d128_masked_split1": {
            "backend": "cute",
            "route": "bmg_b1_bf16_d128_masked_split1",
        },
        "bmg_b1_bf16_d128_masked_split4": {
            "backend": "cute",
            "route": "bmg_b1_bf16_d128_masked_split4",
        },
    }
    bmg_d128_details_by_route = {
        "minimax_h3_h56_bf16_d128_qkv_bhld": {
            "backend": "cute",
            "route": "minimax_h3_h56_bf16_d128_qkv_bhld",
        },
        "bmg_b2_bf16_d128_self": {
            "backend": "cute",
            "route": "bmg_b2_bf16_d128_self",
        },
        "bmg_b1_bf16_d128_prefix_rectangular": {
            "backend": "cute",
            "route": "bmg_b1_bf16_d128_prefix_rectangular",
        },
    }

    def _fallback_with_reasons(
        reasons,
        q,
        k,
        v,
        heads,
        mask,
        attn_precision,
        skip_reshape,
        skip_output_reshape,
        q_len,
        kwargs,
    ):
        global _attention_fallback_count
        if not torch.compiler.is_compiling():
            _attention_fallback_count += 1
            key = ",".join(reasons)
            _attention_fallback_reasons[key] = (
                _attention_fallback_reasons.get(key, 0) + 1
            )
            if _attention_fallback_count <= 5:
                log.info("[OmniXPU] attention fallback: %s (seq=%d)", key, q_len)
        return _pytorch_fallback(
            q,
            k,
            v,
            heads,
            mask=mask,
            attn_precision=attn_precision,
            skip_reshape=skip_reshape,
            skip_output_reshape=skip_output_reshape,
            **kwargs,
        )

    @wrap_attn
    def attention_omni(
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
        global _cute_call_count, _esimd_call_count
        global _attention_fallback_count, _torch_sdpa_count
        global _attention_experimental_warning_emitted

        if debug_enabled:
            log_debug_event(
                "dispatch",
                "attention",
                {"q": q, "k": k, "v": v, "mask": mask},
                details=policy_details,
                verbose_only=True,
            )
        if _TRACE_CONTRACTS:
            _trace_attention_contract(
                q,
                k,
                v,
                heads,
                mask,
                skip_reshape,
                skip_output_reshape,
            )

        if skip_reshape:
            b, _, q_len, dim_head = q.shape
            kv_len = k.shape[2]
        else:
            b, q_len, dim_head = q.shape
            dim_head //= heads
            kv_len = k.shape[1]

        # Short-circuit masked calls immediately. Only probe the opt-in
        # experimental masked D128 route when its startup flags are active on
        # BMG and dim_head == 128.
        if mask is not None:
            if masked_d128_enabled and dim_head == 128:
                masked_prepared = _prepare_experimental_masked_d128(
                    q, k, v, mask, b, heads, dim_head, q_len, kv_len,
                    skip_reshape, attn_precision, kwargs,
                    variant=masked_d128_variant,
                    prechecked=True,
                )
                if masked_prepared is not None:
                    masked_contract = None
                    masked_quarantined = False
                    if _attention_failed_contracts:
                        masked_contract = (
                            "masked_d128",
                            masked_prepared[0],
                            q_len,
                            kv_len,
                            tuple(q.stride()),
                            tuple(k.stride()),
                            tuple(v.stride()),
                        )
                        masked_quarantined = (
                            masked_contract in _attention_failed_contracts
                        )
                    if not masked_quarantined:
                        try:
                            out = _run_experimental_masked_d128(
                                masked_prepared,
                                mask,
                                configured_path=masked_d128_dso,
                                expected=masked_d128_sha,
                            )
                            if not torch.compiler.is_compiling():
                                _cute_call_count += 1
                            route = (
                                "bmg_b1_bf16_d128_masked_direct"
                                if masked_prepared[0] == "direct"
                                else "bmg_b1_bf16_d128_masked_split"
                                + masked_prepared[0]
                            )
                            _record_attention_route(route)
                            if debug_enabled:
                                log_debug_event(
                                    "kernel", "attention",
                                    {"q": masked_prepared[1],
                                     "k": masked_prepared[2],
                                     "v": masked_prepared[3],
                                     "mask": mask},
                                    details=masked_details_by_route.get(route)
                                    or {"backend": "cute", "route": route},
                                )
                            if skip_output_reshape:
                                return out
                            return out.transpose(1, 2).reshape(
                                b, q_len, heads * dim_head
                            )
                        except Exception as error:
                            if is_fatal_accelerator_error(error):
                                raise
                            if masked_contract is None:
                                masked_contract = (
                                    "masked_d128",
                                    masked_prepared[0],
                                    q_len,
                                    kv_len,
                                    tuple(q.stride()),
                                    tuple(k.stride()),
                                    tuple(v.stride()),
                                )
                            _attention_failed_contracts.add(masked_contract)
                            log.warning(
                                "[OmniXPU] experimental masked D128 route failed "
                                "for Q=%d KV=%d; using Torch: %s",
                                q_len,
                                kv_len,
                                error,
                            )

            reasons = []
            if b != 1:
                reasons.append(f"batch={b}")
            reasons.append(f"mask={mask.shape}")
            if dim_head not in (64, 128):
                reasons.append(f"dim_head={dim_head}")
            if q.device.type != "xpu":
                reasons.append(f"device={q.device.type}")
            if q.dtype not in (fp16, bf16):
                reasons.append(f"dtype={q.dtype}")
            if kwargs:
                if kwargs.get("enable_gqa", False):
                    reasons.append("enable_gqa")
                if "scale" in kwargs:
                    reasons.append("custom_scale")
            return _fallback_with_reasons(
                reasons, q, k, v, heads, mask, attn_precision,
                skip_reshape, skip_output_reshape, q_len, kwargs,
            )

        # Common constraints for all unmasked routes.
        q_dtype = q.dtype
        q_device_type = q.device.type
        if (
            q_device_type != "xpu"
            or (q_dtype != bf16 and q_dtype != fp16)
            or (
                kwargs
                and (kwargs.get("enable_gqa", False) or "scale" in kwargs)
            )
        ):
            reasons = []
            if b != 1:
                reasons.append(f"batch={b}")
            if dim_head not in (64, 128):
                reasons.append(f"dim_head={dim_head}")
            if q_device_type != "xpu":
                reasons.append(f"device={q_device_type}")
            if q_dtype != fp16 and q_dtype != bf16:
                reasons.append(f"dtype={q_dtype}")
            if kwargs:
                if kwargs.get("enable_gqa", False):
                    reasons.append("enable_gqa")
                if "scale" in kwargs:
                    reasons.append("custom_scale")
            return _fallback_with_reasons(
                reasons, q, k, v, heads, mask, attn_precision,
                skip_reshape, skip_output_reshape, q_len, kwargs,
            )

        if dim_head == 128:
            # Torch SDPA is faster end-to-end for the measured PTL-H D128
            # workflow shapes. Keep this route narrower than the generic d128
            # CUTE domain.
            if (
                can_ptl_torch_sdpa
                and b == 1
                and _use_ptl_torch_sdpa(
                    q,
                    heads,
                    dim_head,
                    q_len,
                    kv_len,
                    skip_reshape,
                    skip_output_reshape,
                    prechecked=True,
                )
            ):
                if not torch.compiler.is_compiling():
                    _torch_sdpa_count += 1
                    if _torch_sdpa_count <= 3:
                        log.info(
                            "[OmniXPU] attention TORCH #%d: heads=%d seq=%d dtype=%s",
                            _torch_sdpa_count,
                            heads,
                            q_len,
                            q_dtype,
                        )
                if debug_enabled:
                    log_debug_event(
                        "kernel",
                        "attention",
                        {"q": q, "k": k, "v": v},
                        details=ptl_torch_details,
                    )
                return _pytorch_fallback(
                    q,
                    k,
                    v,
                    heads,
                    mask=mask,
                    attn_precision=attn_precision,
                    skip_reshape=skip_reshape,
                    skip_output_reshape=skip_output_reshape,
                    **kwargs,
                )

            # LTX reaches optimized_attention with dense BLD tensors. MiniMax
            # H3 reaches it with B1/H56 BHLD views backed by one QKV buffer.
            if supports_d128_bhld:
                bmg_d128_prepared = _prepare_bmg_d128_bhld_cute(
                    q,
                    k,
                    v,
                    b,
                    heads,
                    dim_head,
                    q_len,
                    kv_len,
                    skip_reshape,
                    skip_output_reshape,
                    mask,
                    attn_precision,
                    kwargs,
                    prechecked=True,
                    animate2_enabled=animate2_cross_enabled,
                    animate2_shapes=animate2_shapes_rules,
                )
                if bmg_d128_prepared is not None:
                    q_bhld, k_bhld, v_bhld = bmg_d128_prepared
                    bmg_d128_contract = None
                    if _attention_failed_contracts:
                        bmg_d128_contract = _bmg_d128_contract(
                            q_dtype,
                            b,
                            heads,
                            q_len,
                            kv_len,
                            q_bhld,
                            k_bhld,
                            v_bhld,
                            skip_output_reshape,
                        )
                        if bmg_d128_contract in _attention_failed_contracts:
                            return _fallback_with_reasons(
                                ["cute_runtime_quarantined"],
                                q, k, v, heads, mask, attn_precision,
                                skip_reshape, skip_output_reshape, q_len,
                                kwargs,
                            )
                    if heads == 56:
                        route = "minimax_h3_h56_bf16_d128_qkv_bhld"
                    elif q_len == kv_len:
                        route = "bmg_b2_bf16_d128_self"
                    elif heads == _ANIMATE2_HEADS:
                        tag = "fp16" if q_dtype == fp16 else "bf16"
                        route = (
                            f"animate2_b{b}_{tag}_d128_q{q_len}_kv{kv_len}_cross"
                        )
                    elif b == 1 and q_len < kv_len:
                        route = "bmg_b1_bf16_d128_prefix_rectangular"
                    else:
                        route = f"bmg_b{b}_bf16_d128_kv1024_cross"
                    if not torch.compiler.is_compiling():
                        _cute_call_count += 1
                        route_call_count = _attention_route_counts.get(route, 0) + 1
                        _attention_route_counts[route] = route_call_count
                        if not _attention_experimental_warning_emitted:
                            log.warning(
                                "[OmniXPU] experimental capability-driven BMG D128 "
                                "CUTE route enabled; set OMNI_ATTN_BACKEND=torch "
                                "to disable it if this workflow shows an issue"
                            )
                            _attention_experimental_warning_emitted = True
                        if route_call_count <= 3:
                            log.info(
                                "[OmniXPU] attention CUTE_BHLD_D128 #%d: "
                                "heads=%d q=%d kv=%d dtype=%s",
                                route_call_count,
                                heads,
                                q_len,
                                kv_len,
                                q_dtype,
                            )
                    if debug_enabled:
                        log_debug_event(
                            "kernel",
                            "attention",
                            {"q": q_bhld, "k": k_bhld, "v": v_bhld},
                            details=bmg_d128_details_by_route.get(route)
                            or {"backend": "cute", "route": route},
                        )
                    try:
                        out = sdp_bhld_d128(q_bhld, k_bhld, v_bhld)
                        if skip_output_reshape:
                            return out
                        return out.transpose(1, 2).reshape(
                            b, -1, heads * dim_head
                        )
                    except Exception as error:
                        if is_fatal_accelerator_error(error):
                            raise
                        if bmg_d128_contract is None:
                            bmg_d128_contract = _bmg_d128_contract(
                                q_dtype,
                                b,
                                heads,
                                q_len,
                                kv_len,
                                q_bhld,
                                k_bhld,
                                v_bhld,
                                skip_output_reshape,
                            )
                        _attention_failed_contracts.add(bmg_d128_contract)
                        _attention_fallback_count += 1
                        key = "cute_runtime_error"
                        _attention_fallback_reasons[key] = (
                            _attention_fallback_reasons.get(key, 0) + 1
                        )
                        log.warning(
                            "[OmniXPU] BMG D128 CUTE failed for "
                            "B=%d H=%d Q=%d KV=%d; this contract is disabled "
                            "for the process and the call is falling back to "
                            "PyTorch. Set OMNI_ATTN_BACKEND=torch to disable "
                            "the experimental route globally. Error: %s",
                            b,
                            heads,
                            q_len,
                            kv_len,
                            error,
                        )
                        return _pytorch_fallback(
                            q,
                            k,
                            v,
                            heads,
                            mask=mask,
                            attn_precision=attn_precision,
                            skip_reshape=skip_reshape,
                            skip_output_reshape=skip_output_reshape,
                            **kwargs,
                        )

            # The official Wan 2.2 14B T2V Turbo 720p workflow has an exact
            # FP16 rectangular contract.
            if (
                supports_wan22_cross
                and b == 1
                and heads == 40
                and q_len == 75600
                and kv_len == 512
                and not skip_reshape
                and not skip_output_reshape
                and _use_bmg_wan22_cute_cross(
                    q,
                    k,
                    v,
                    heads,
                    dim_head,
                    q_len,
                    kv_len,
                    skip_reshape,
                    skip_output_reshape,
                    prechecked=True,
                )
            ):
                if not torch.compiler.is_compiling():
                    _cute_call_count += 1
                    route_call_count = (
                        _attention_route_counts.get(
                            "wan22_t2v_turbo_720p_cross", 0
                        )
                        + 1
                    )
                    _attention_route_counts["wan22_t2v_turbo_720p_cross"] = (
                        route_call_count
                    )
                    if route_call_count <= 3:
                        log.info(
                            "[OmniXPU] attention CUTE_WAN22 #%d: "
                            "heads=%d q=%d kv=%d dtype=%s",
                            route_call_count,
                            heads,
                            q_len,
                            kv_len,
                            q_dtype,
                        )
                q_blhd = q.view(b, q_len, heads, dim_head).contiguous()
                k_blhd = k.view(b, kv_len, heads, dim_head).contiguous()
                v_blhd = v.view(b, kv_len, heads, dim_head).contiguous()
                if debug_enabled:
                    log_debug_event(
                        "kernel",
                        "attention",
                        {"q": q_blhd, "k": k_blhd, "v": v_blhd},
                        details=wan22_details,
                    )
                out = sdp_wan22_cross(q_blhd, k_blhd, v_blhd)
                if validate_output_env and (out != out).any():
                    _attention_fallback_count += 1
                    _attention_fallback_reasons["output_non_finite"] = (
                        _attention_fallback_reasons.get(
                            "output_non_finite", 0
                        )
                        + 1
                    )
                    del out, q_blhd, k_blhd, v_blhd
                    return _pytorch_fallback(
                        q,
                        k,
                        v,
                        heads,
                        mask=mask,
                        attn_precision=attn_precision,
                        skip_reshape=skip_reshape,
                        skip_output_reshape=skip_output_reshape,
                        **kwargs,
                    )
                return out.reshape(b, q_len, heads * dim_head)

            if b != 1:
                return _fallback_with_reasons(
                    [f"batch={b}"],
                    q, k, v, heads, mask, attn_precision,
                    skip_reshape, skip_output_reshape, q_len, kwargs,
                )
            if is_cute and q_len != kv_len:
                return _fallback_with_reasons(
                    [f"cute_unsupported=dim{dim_head},q{q_len},kv{kv_len}"],
                    q, k, v, heads, mask, attn_precision,
                    skip_reshape, skip_output_reshape, q_len, kwargs,
                )

        elif dim_head == 64:
            # MiniMax H3's tiled VideoVAE preserves one structural FP16 D64
            # contract while the tile token count changes with temporal/spatial
            # extent.
            if (
                supports_minimax_h3_vae_d64
                and heads == 32
                and q_dtype == fp16
                and skip_reshape
                and not skip_output_reshape
                and _use_bmg_minimax_h3_vae_d64(
                    q,
                    k,
                    v,
                    b,
                    heads,
                    dim_head,
                    q_len,
                    kv_len,
                    skip_reshape,
                    skip_output_reshape,
                    prechecked=True,
                )
            ):
                bmg_minimax_h3_vae_d64_contract = None
                vae_quarantined = False
                if _attention_failed_contracts:
                    bmg_minimax_h3_vae_d64_contract = (
                        _minimax_h3_vae_d64_contract(
                            q_dtype, b, heads, q_len, q, k, v
                        )
                    )
                    vae_quarantined = (
                        bmg_minimax_h3_vae_d64_contract
                        in _attention_failed_contracts
                    )
                if not vae_quarantined:
                    if not torch.compiler.is_compiling():
                        _cute_call_count += 1
                        route_call_count = (
                            _attention_route_counts.get(
                                "minimax_h3_video_vae_fp16_d64", 0
                            )
                            + 1
                        )
                        _attention_route_counts[
                            "minimax_h3_video_vae_fp16_d64"
                        ] = route_call_count
                        if route_call_count <= 3:
                            log.info(
                                "[OmniXPU] attention CUTE_H3_VAE_D64 #%d: "
                                "heads=%d seq=%d dtype=%s",
                                route_call_count,
                                heads,
                                q_len,
                                q_dtype,
                            )
                    if debug_enabled:
                        log_debug_event(
                            "kernel",
                            "attention",
                            {"q": q, "k": k, "v": v},
                            details=h3_vae_details,
                        )
                    try:
                        return _run_minimax_h3_vae_d64(
                            q, k, v, b, q_len, heads, dim_head,
                            sdp_minimax_h3_vae_d64,
                        )
                    except Exception as error:
                        if is_fatal_accelerator_error(error):
                            raise
                        if bmg_minimax_h3_vae_d64_contract is None:
                            bmg_minimax_h3_vae_d64_contract = (
                                _minimax_h3_vae_d64_contract(
                                    q_dtype, b, heads, q_len, q, k, v
                                )
                            )
                        _attention_failed_contracts.add(
                            bmg_minimax_h3_vae_d64_contract
                        )
                        _attention_fallback_count += 1
                        key = "cute_h3_vae_d64_runtime_error"
                        _attention_fallback_reasons[key] = (
                            _attention_fallback_reasons.get(key, 0) + 1
                        )
                        log.warning(
                            "[OmniXPU] MiniMax H3 VideoVAE D64 CUTE failed for "
                            "S=%d; this structural contract is disabled for the "
                            "process and the call is falling back to PyTorch. "
                            "Error: %s",
                            q_len,
                            error,
                        )
                        return _pytorch_fallback(
                            q,
                            k,
                            v,
                            heads,
                            mask=mask,
                            attn_precision=attn_precision,
                            skip_reshape=skip_reshape,
                            skip_output_reshape=skip_output_reshape,
                            **kwargs,
                        )

            if b != 1:
                return _fallback_with_reasons(
                    [f"batch={b}"],
                    q, k, v, heads, mask, attn_precision,
                    skip_reshape, skip_output_reshape, q_len, kwargs,
                )
            if is_cute:
                return _fallback_with_reasons(
                    [f"cute_unsupported=dim{dim_head},q{q_len},kv{kv_len}"],
                    q, k, v, heads, mask, attn_precision,
                    skip_reshape, skip_output_reshape, q_len, kwargs,
                )

        elif dim_head == 120:
            # Boogu's PTL-H/BMG D120 route consumes the exact BHLD input
            # strides and returns a BLHD-backed BHLD view.
            if (
                supports_d120_bhld
                and b == 1
                and heads == 28
                and q_dtype == fp16
                and skip_reshape
                and not skip_output_reshape
                and _use_workflow_cute_d120(
                    q,
                    k,
                    v,
                    heads,
                    dim_head,
                    q_len,
                    kv_len,
                    skip_reshape,
                    skip_output_reshape,
                    prechecked=True,
                )
            ):
                if not torch.compiler.is_compiling():
                    _cute_call_count += 1
                    route_call_count = (
                        _attention_route_counts.get("boogu_cute_d120_bhld", 0)
                        + 1
                    )
                    _attention_route_counts["boogu_cute_d120_bhld"] = (
                        route_call_count
                    )
                    if route_call_count <= 3:
                        log.info(
                            "[OmniXPU] attention CUTE_D120 #%d: heads=%d seq=%d dtype=%s",
                            route_call_count,
                            heads,
                            q_len,
                            q_dtype,
                        )
                if debug_enabled:
                    log_debug_event(
                        "kernel",
                        "attention",
                        {"q": q, "k": k, "v": v},
                        details=d120_details,
                    )
                out = sdp_bhld_d120(q, k, v)
                return out.transpose(1, 2).reshape(b, -1, heads * dim_head)

            reasons = [f"batch={b}", "dim_head=120"] if b != 1 else ["dim_head=120"]
            return _fallback_with_reasons(
                reasons, q, k, v, heads, mask, attn_precision,
                skip_reshape, skip_output_reshape, q_len, kwargs,
            )

        else:
            reasons = (
                [f"batch={b}", f"dim_head={dim_head}"]
                if b != 1
                else [f"dim_head={dim_head}"]
            )
            return _fallback_with_reasons(
                reasons, q, k, v, heads, mask, attn_precision,
                skip_reshape, skip_output_reshape, q_len, kwargs,
            )

        if is_cute:
            if not torch.compiler.is_compiling():
                _cute_call_count += 1
                selected_call_count = _cute_call_count
            else:
                selected_call_count = 0
        else:
            if not torch.compiler.is_compiling():
                _esimd_call_count += 1
                selected_call_count = _esimd_call_count
            else:
                selected_call_count = 0
        if 0 < selected_call_count <= 3:
            log.info(
                "[OmniXPU] attention %s #%d: heads=%d seq=%d dtype=%s",
                selected_backend.upper(),
                selected_call_count,
                heads,
                q_len,
                q_dtype,
            )

        if skip_reshape:
            q_blhd = q.permute(0, 2, 1, 3).contiguous()
            k_blhd = k.permute(0, 2, 1, 3).contiguous()
            v_blhd = v.permute(0, 2, 1, 3).contiguous()
        else:
            q_blhd = q.view(b, -1, heads, dim_head).contiguous()
            k_blhd = k.view(b, -1, heads, dim_head).contiguous()
            v_blhd = v.view(b, -1, heads, dim_head).contiguous()

        if debug_enabled:
            log_debug_event(
                "kernel",
                "attention",
                {"q": q_blhd, "k": k_blhd, "v": v_blhd},
                details=generic_details,
            )
        out = sdp_fn(q_blhd, k_blhd, v_blhd)

        # ESIMD accumulates in FP16, so keep its overflow safety check. CUTE
        # accumulates in FP32 and its validated routes avoid this per-call full
        # output scan by default; enable the diagnostic switch to restore it.
        if (
            q_dtype == fp16
            and validate_generic_output
            and (out != out).any()
        ):
            _attention_fallback_count += 1
            _attention_fallback_reasons["output_non_finite"] = (
                _attention_fallback_reasons.get("output_non_finite", 0) + 1
            )
            if _attention_fallback_reasons["output_non_finite"] <= 3:
                log.warning(
                    "[OmniXPU] FP16 overflow in %s, falling back to SDPA",
                    selected_backend.upper(),
                )
            del out, q_blhd, k_blhd, v_blhd
            return _pytorch_fallback(
                q,
                k,
                v,
                heads,
                mask=mask,
                attn_precision=attn_precision,
                skip_reshape=skip_reshape,
                skip_output_reshape=skip_output_reshape,
                **kwargs,
            )

        if skip_output_reshape:
            return out.permute(0, 2, 1, 3)
        return out.reshape(b, -1, heads * dim_head)

    # Capture the originals BEFORE rebinding so we can detect by-value imports
    # in already-loaded modules.
    _originals = {
        attn_mod.attention_basic,
        attn_mod.attention_pytorch,
        attn_mod.optimized_attention,
        attn_mod.optimized_attention_masked,
    }

    # Patch module-level variables
    attn_mod.optimized_attention = attention_omni
    attn_mod.optimized_attention_masked = attention_omni

    # ── Rebind by-value imports in already-loaded modules ────────────────────
    # Many comfy.ldm.* and custom_nodes do `from comfy.ldm.modules.attention
    # import optimized_attention[_masked]` at module top-level. Those bindings
    # are frozen to attention_basic/attention_pytorch by the time this patch
    # runs (after `import nodes` has already pulled in model_base → all
    # ldm.*.model files). We must walk sys.modules and rebind each one.
    NAMES = ("optimized_attention", "optimized_attention_masked")
    rebound = 0
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod is attn_mod:
            continue
        for name in NAMES:
            try:
                cur = getattr(mod, name, None)
            except Exception:
                continue
            if cur is not None and cur in _originals:
                try:
                    setattr(mod, name, attention_omni)
                    rebound += 1
                except Exception:
                    pass
    log.info(
        "[OmniXPU] attention[%s]: rebound %d by-value imports across sys.modules",
        _backend_name,
        rebound,
    )

    # Also register via the official API
    if hasattr(attn_mod, "register_attention_function"):
        attn_mod.register_attention_function("omnixpu", attention_omni)

    if _backend_name == "cute":
        from . import vision_attention
        vision_attention.install(_backend_sdp)
        _vision_status = vision_attention.status

    return True, None
