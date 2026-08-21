# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.utils.cumsum import chunk_global_cumsum
from fla.utils import get_device_capability


@triton.jit
def _normalize_fwd_kernel(
    o,
    q,
    k_cum,
    o_out,
    denom,
    scale,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    i_row = tl.program_id(0).to(tl.int64)
    o_k = tl.arange(0, BK)
    m_k = o_k < K
    p_q = q + i_row * K + o_k
    p_k_cum = k_cum + i_row * K + o_k

    b_q = tl.load(p_q, mask=m_k, other=0.0)
    b_k_cum = tl.load(p_k_cum, mask=m_k, other=0.0)
    b_scale = scale.to(q.dtype.element_ty)
    b_q_scaled = (b_q * b_scale).to(q.dtype.element_ty)
    b_product = (b_q_scaled * b_k_cum).to(q.dtype.element_ty)
    b_denom = tl.sum(b_product, axis=0).to(q.dtype.element_ty)
    b_denom = (b_denom + 1e-10).to(q.dtype.element_ty)
    tl.store(denom + i_row, b_denom)

    o_v = tl.arange(0, BV)
    m_v = o_v < V
    p_o = o + i_row * V + o_v
    p_o_out = o_out + i_row * V + o_v
    b_o = tl.load(p_o, mask=m_v, other=0.0)
    b_o_out = (b_o / b_denom).to(o.dtype.element_ty)
    tl.store(p_o_out, b_o_out, mask=m_v)


@triton.jit
def _normalize_bwd_kernel(
    do,
    o,
    q,
    k_cum,
    denom,
    d_o,
    dq,
    dk_cum,
    scale,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    i_row = tl.program_id(0).to(tl.int64)
    b_denom = tl.load(denom + i_row)

    o_v = tl.arange(0, BV)
    m_v = o_v < V
    p_do = do + i_row * V + o_v
    p_o = o + i_row * V + o_v
    p_d_o = d_o + i_row * V + o_v
    b_do = tl.load(p_do, mask=m_v, other=0.0)
    b_o = tl.load(p_o, mask=m_v, other=0.0)
    b_d_o = (b_do / b_denom).to(do.dtype.element_ty)
    tl.store(p_d_o, b_d_o, mask=m_v)

    b_do_o = (b_do * b_o).to(o.dtype.element_ty)
    b_dot = tl.sum(b_do_o, axis=0).to(o.dtype.element_ty)
    b_denom_sq = (b_denom * b_denom).to(denom.dtype.element_ty)
    b_ddenom = (-b_dot / b_denom_sq).to(denom.dtype.element_ty)
    b_scale = scale.to(q.dtype.element_ty)
    b_ddenom_scaled = (b_ddenom * b_scale).to(q.dtype.element_ty)

    o_k = tl.arange(0, BK)
    m_k = o_k < K
    p_q = q + i_row * K + o_k
    p_k_cum = k_cum + i_row * K + o_k
    p_dq = dq + i_row * K + o_k
    p_dk_cum = dk_cum + i_row * K + o_k
    b_q = tl.load(p_q, mask=m_k, other=0.0)
    b_k_cum = tl.load(p_k_cum, mask=m_k, other=0.0)
    b_dq = (b_ddenom_scaled * b_k_cum).to(q.dtype.element_ty)
    b_dk_cum = (b_ddenom_scaled * b_q).to(q.dtype.element_ty)
    tl.store(p_dq, b_dq, mask=m_k)
    tl.store(p_dk_cum, b_dk_cum, mask=m_k)


def _use_sm103_normalize_kernels(
    o: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    k_cum: torch.Tensor,
    z_init: torch.Tensor | None,
    reverse: bool,
) -> bool:
    if (
        z_init is not None
        or reverse
        or not q.is_cuda
        or q.ndim != 4
        or q.dtype not in (torch.bfloat16, torch.float16)
        or o.dtype != q.dtype
        or k.dtype != q.dtype
        or k_cum.dtype != q.dtype
        or not all(x.is_contiguous() for x in (o, q, k, k_cum))
        or not 0 < q.shape[-1] <= 256
        or not 0 < o.shape[-1] <= 256
    ):
        return False
    device_index = q.device.index if q.device.index is not None else 0
    return get_device_capability(device_index) == (10, 3)


def _sm103_normalize_fwd_num_warps(BK: int, BV: int) -> int:
    return 4 if max(BK, BV) > 128 else 2


def _sm103_normalize_bwd_num_warps(BK: int, BV: int) -> int:
    return 4 if max(BK, BV) > 128 else 2


def _normalize_fwd(
    o: torch.Tensor,
    q: torch.Tensor,
    k_cum: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    K, V = q.shape[-1], o.shape[-1]
    BK, BV = triton.next_power_of_2(K), triton.next_power_of_2(V)
    num_warps = _sm103_normalize_fwd_num_warps(BK, BV)
    n_rows = q.numel() // K
    o_out = torch.empty_like(o)
    denom = torch.empty((*q.shape[:-1], 1), dtype=q.dtype, device=q.device)
    _normalize_fwd_kernel[(n_rows,)](
        o,
        q,
        k_cum,
        o_out,
        denom,
        scale,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        num_warps=num_warps,
    )
    return o_out, denom


def _normalize_bwd(
    do: torch.Tensor,
    o: torch.Tensor,
    q: torch.Tensor,
    k_cum: torch.Tensor,
    denom: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    K, V = q.shape[-1], o.shape[-1]
    BK, BV = triton.next_power_of_2(K), triton.next_power_of_2(V)
    num_warps = _sm103_normalize_bwd_num_warps(BK, BV)
    n_rows = q.numel() // K
    d_o = torch.empty_like(o)
    dq = torch.empty_like(q)
    dk_cum = torch.empty_like(q)
    _normalize_bwd_kernel[(n_rows,)](
        do,
        o,
        q,
        k_cum,
        denom,
        d_o,
        dq,
        dk_cum,
        scale,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        num_warps=num_warps,
    )
    return d_o, dq, dk_cum


class StatefulNormalizeFunction(torch.autograd.Function):
    """Normalized linear-attention divide step with a hand-written backward.

    Forward computes the running key-cumsum z_t and divides ``o`` by ``<q_t, z_t>``.
    Backward mirrors the pattern used by simple_gla / gla / gated_delta_rule
    """

    @staticmethod
    def forward(ctx, o, q, k, scale, z_init, reverse, cu_seqlens):
        k_cum = chunk_global_cumsum(k, reverse=reverse, cu_seqlens=cu_seqlens, output_dtype=k.dtype)
        if z_init is not None:
            if cu_seqlens is not None:
                seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.long)
                z_init_b = z_init.squeeze(1).repeat_interleave(seq_lens, dim=0).unsqueeze(0)
            else:
                z_init_b = z_init
            k_cum = k_cum + z_init_b
        use_fused = _use_sm103_normalize_kernels(o, q, k, k_cum, z_init, reverse)
        if use_fused:
            o_out, denom = _normalize_fwd(o, q, k_cum, scale)
        else:
            denom = (q * scale * k_cum).sum(-1, keepdim=True) + 1e-10
            o_out = o / denom
        if cu_seqlens is not None:
            idx = (cu_seqlens[:-1] if reverse else cu_seqlens[1:] - 1).to(torch.long)
            z_state_out = k_cum[0, idx].unsqueeze(1).contiguous()
        else:
            z_state_out = (k_cum[:, :1] if reverse else k_cum[:, -1:]).contiguous()

        ctx.save_for_backward(o, q, k_cum, denom)
        ctx.scale = scale
        ctx.reverse = reverse
        ctx.cu_seqlens = cu_seqlens
        ctx.has_z_init = z_init is not None
        ctx.k_dtype = k.dtype
        ctx.use_fused = use_fused
        return o_out, z_state_out

    @staticmethod
    def backward(ctx, do, dz_state):
        o, q, k_cum, denom = ctx.saved_tensors
        scale = ctx.scale
        reverse = ctx.reverse
        cu_seqlens = ctx.cu_seqlens

        if ctx.use_fused and do.is_contiguous():
            d_o_in, dq, dk_cum = _normalize_bwd(do, o, q, k_cum, denom, scale)
        else:
            d_o_in = do / denom
            ddenom = -(do * o).sum(-1, keepdim=True) / (denom * denom)

            dq = ddenom * scale * k_cum
            dk_cum = ddenom * scale * q

        if dz_state is not None:
            if cu_seqlens is not None:
                idx = (cu_seqlens[:-1] if reverse else cu_seqlens[1:] - 1).to(torch.long)
                dk_cum[0].index_add_(0, idx, dz_state.squeeze(1).to(dk_cum.dtype))
            elif reverse:
                dk_cum[:, :1].add_(dz_state.to(dk_cum.dtype))
            else:
                dk_cum[:, -1:].add_(dz_state.to(dk_cum.dtype))

        dz_init = None
        if ctx.has_z_init:
            if cu_seqlens is not None:
                seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.long)
                seg_id = torch.repeat_interleave(
                    torch.arange(seq_lens.numel(), device=dk_cum.device), seq_lens,
                )
                flat = dk_cum[0]
                dz_init = torch.zeros(
                    seq_lens.numel(), flat.shape[1], flat.shape[2],
                    device=flat.device, dtype=flat.dtype,
                )
                dz_init.index_add_(0, seg_id, flat)
                dz_init = dz_init.unsqueeze(1)
            else:
                dz_init = dk_cum.sum(dim=1, keepdim=True)

        dk = chunk_global_cumsum(
            dk_cum, reverse=not reverse, cu_seqlens=cu_seqlens, output_dtype=ctx.k_dtype,
        )
        return d_o_in, dq, dk, None, dz_init, None, None


def normalize_with_z_state(
    o: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    scale: float,
    z_init: torch.Tensor | None,
    reverse: bool,
    cu_seqlens: torch.LongTensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply running normalization Z_t = sum_{s<=t} k_s (or sum_{s>=t} for reverse).

    z_init carries the cumulative key from prior chunks; the returned z_state is the
    boundary needed to chain into the next chunk. Varlen path broadcasts z_init and
    extracts the boundary per-sequence.
    """
    return StatefulNormalizeFunction.apply(o, q, k, scale, z_init, reverse, cu_seqlens)
