"""MiniMax Music 3: partial RoPE without strided kernels or concatenations (2026-10-09).

Stock Attention.forward rotates only the first `rotary_dims` of each 64-wide head, feeding the
kernel last-dim slices of transposed views of the qkv buffer, then rebuilds q and k with two
torch.cat. On XPU every one of those is a strided pass: at batch 58 x 690 tokens the step costs
8.0 ms of a 46 ms layer (rope on strided slices 4.1 ms, the two cats 3.8 ms) where the rotation
itself is 0.95 ms on dense input.
Here q and k are viewed as (batch, heads, length, 2, rotary_dims) slices of qkv, uninitialized
q_out/k_out buffers receive only the non-rotary halves at index 1, and fresh dense rotary halves
are rotated in-place with apply_rope_split_half_ (falling back to out-of-place
apply_rope_split_half when unavailable or on grad-enabled inputs) before being written into
index 0. Same kernel, same values: bitwise equal to the stock result.
Compared to the earlier full-copy + out-of-place RoPE path (8.0 -> 4.9 ms for the step, 6 buffers
/ 655.69 MB allocated, 1,639.22 MB HBM traffic at 58 x 690 x 32 x 64 bf16), this drops to 4
buffers / 491.77 MB allocated and 1,311.38 MB HBM traffic per layer call.

Applies when not training, on XPU, and rotary_dims is exactly half the head width (the only
configuration the model ships with); anything else takes the stock forward.
OMNIXPU_MUSIC3_ROPE=0 disables. Deployed as ComfyUI-OmniXPU/fixes/music3_rope_dense.py.
"""
import logging
import os

log = logging.getLogger("ComfyUI-OmniXPU")
_applied = False
# Hit / fallback counters for OmniXPUStatus (2026-12-18). A fallback is recorded with the first failed
# condition, so an expected one (an fp16 model on an INT8-only fusion) can be told from a lost one.
_COUNTS = {}
_REASONS = {}


def _note(reason):
    _REASONS[reason] = _REASONS.get(reason, 0) + 1


def get_stats():
    return {"applied": _applied, "counts": dict(_COUNTS), "reasons": dict(_REASONS)}


def apply():
    global _applied
    if _applied:
        return True, "already applied"
    if os.environ.get("OMNIXPU_MUSIC3_ROPE", "1") == "0":
        return False, "disabled by OMNIXPU_MUSIC3_ROPE=0"
    try:
        import torch
        import comfy.ldm.minimax_music.dit as m3
        import comfy.model_management
        import comfy.quant_ops
    except ImportError as e:
        return False, f"import failed: {e}"
    for name in ("AttentionTensorContainer", "optimized_attention_for_device"):
        if not hasattr(m3, name):
            return False, f"minimax_music.dit has no {name}"

    _orig_forward = m3.Attention.forward
    _apply_rope_inplace = getattr(comfy.quant_ops.ck, "apply_rope_split_half_", None)
    stats = _COUNTS
    stats.update(dense=0, fallback=0)

    def forward(self, x, rotation_matrix):
        batch, length, _ = x.shape
        heads, dim = self.num_heads, self.dim_heads
        rotary_dims = rotation_matrix.shape[-3] * 2
        if comfy.model_management.in_training or x.device.type != "xpu" or rotary_dims * 2 != dim:
            stats["fallback"] += 1
            _note("training" if comfy.model_management.in_training else "not_xpu" if x.device.type != "xpu" else "rotary_dims")
            return _orig_forward(self, x, rotation_matrix)
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q_view = q.reshape(batch, length, heads, 2, rotary_dims).transpose(1, 2)
        k_view = k.reshape(batch, length, heads, 2, rotary_dims).transpose(1, 2)
        v = v.reshape(batch, length, heads, dim).transpose(1, 2)
        q_out = torch.empty((batch, heads, length, 2, rotary_dims), dtype=q.dtype, device=q.device)
        k_out = torch.empty((batch, heads, length, 2, rotary_dims), dtype=k.dtype, device=k.device)
        q_out[..., 1, :] = q_view[..., 1, :]
        k_out[..., 1, :] = k_view[..., 1, :]
        q_rot = q_view[..., 0, :].clone(memory_format=torch.contiguous_format)
        k_rot = k_view[..., 0, :].clone(memory_format=torch.contiguous_format)
        if _apply_rope_inplace is not None and not (
            q_rot.requires_grad or k_rot.requires_grad or rotation_matrix.requires_grad
        ):
            q_rot, k_rot = _apply_rope_inplace(q_rot, k_rot, rotation_matrix)
        else:
            q_rot, k_rot = comfy.quant_ops.ck.apply_rope_split_half(q_rot, k_rot, rotation_matrix)
        q_out[..., 0, :] = q_rot
        k_out[..., 0, :] = k_rot
        del q_rot, k_rot
        q, k = q_out.view(batch, heads, length, dim), k_out.view(batch, heads, length, dim)
        attention = m3.optimized_attention_for_device(q.device)
        q, k, v = m3.AttentionTensorContainer(q), m3.AttentionTensorContainer(k), m3.AttentionTensorContainer(v)
        out = attention(q, k, v, heads, skip_reshape=True, preferred_attention=self.comfy_attention)
        stats["dense"] += 1
        return self.to_out(out)

    m3.Attention.forward = forward
    forward.stats = stats
    _applied = True
    log.info("[OmniXPU] Music 3 partial RoPE on dense q/k enabled")
    return True, None
