"""Exact frozen ("linearised") forwards for hybrid linear-attention models (Qwen3.5) and Qwen3.

Freezing means: every factor that depends non-linearly on the input -- softmax patterns, the gated-delta-rule
q / k / beta / decay, every SiLU / sigmoid gate factor and every 1/rms -- is computed from an operating point
(by default the input itself) and detached.  What remains is an *exactly linear* map of ``hidden_states`` whose
value at the operating point equals the original module's output.  Gradients through the frozen map are the
direct linear effects used by attribution graphs.

Gated DeltaNet, per head:  S_t = e^{g_t} S_{t-1} (I - b_t k_t k_t^T) + b_t v_t k_t^T,   o_t = S_t q_t.
Unrolled, o = A v with the lower-triangular "effective attention" matrix

    A = [(Q K^T) * G] (I + tril_{-1}(diag(b) (K K^T) * G))^{-1} diag(b),     G[t, s] = exp(sum_{r=s+1..t} g_r)

(the single-chunk form of the UT transform used by the chunked kernels).  It is evaluated in float64.

Note: with ``fla`` installed, transformers dispatches Qwen3.5's ``torch_chunk_gated_delta_rule`` to FLA's Triton
``chunk_gated_delta_rule`` (also in fp32 and it cannot run on CPU); the pure-torch reference is reachable as
``modeling_qwen3_5.torch_chunk_gated_delta_rule.__wrapped__``.  The functions here never call either.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "gdn_effective_attention",
    "gdn_effective_attention_reference",
    "gdn_kernel_inputs",
    "frozen_gdn_forward",
    "attention_pattern",
    "frozen_attention_forward",
    "frozen_rmsnorm",
    "frozen_gated_rmsnorm",
    "frozen_model_forward",
    "FrozenForwardOutput",
    "effective_attention_maps",
    "decoder_parts",
]


# ----------------------------------------------------------------------------------------------- helpers
def _l2norm(x: Tensor, dim: int = -1, eps: float = 1e-6) -> Tensor:
    """transformers' qwen3_5 ``l2norm`` (aligned with FLA): x * rsqrt(sum(x^2) + eps)."""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _f32(x: Tensor) -> Tensor:
    """HF upcasts to float32 at several points; keep float64 inputs in float64 (identical for fp32/bf16)."""
    return x if x.dtype == torch.float64 else x.float()


def _batch_is_constant(*xs: Tensor | None) -> bool:
    """True iff every given tensor is identical along dim 0 (e.g. a prompt repeated for batched backward passes)."""
    for x in xs:
        if x is None or not isinstance(x, Tensor) or x.dim() == 0 or x.shape[0] <= 1:
            continue
        if not torch.equal(x[1:], x[:1].expand_as(x[1:])):
            return False
    return True


def _apply_pattern(P: Tensor, v: Tensor) -> Tensor:
    """P [B|1, H, T, S] @ v [B, H, S, D] -> [B, H, T, D] without materialising a batch-expanded P."""
    if P.shape[0] == 1 or P.stride(0) == 0:
        B, H, S, D = v.shape
        vv = v.permute(1, 2, 0, 3).reshape(H, S, B * D)
        out = torch.matmul(P[0], vv)  # [H, T, B*D]
        return out.reshape(H, -1, B, D).permute(2, 0, 1, 3)
    return torch.matmul(P, v)


# ------------------------------------------------------------------------------- GDN effective attention
@torch.no_grad()
def gdn_effective_attention(
    q: Tensor,
    k: Tensor,
    beta: Tensor,
    g: Tensor,
    *,
    l2norm_qk: bool = False,
    scale: float = 1.0,
    compute_dtype: torch.dtype = torch.float64,
    out_dtype: torch.dtype | None = None,
    dedupe_batch: bool = True,
    max_chunk_elems: int = 1 << 23,
) -> Tensor:
    """Effective attention matrix of the gated delta rule.

    Args:
        q, k: ``[B, T, H, Dk]`` exactly as the recurrence uses them, i.e. *after* head repetition, the l2-norm and
            the 1/sqrt(Dk) query scaling (Qwen3.5's kernel does the latter two internally; pass ``l2norm_qk=True,
            scale=Dk**-0.5`` to feed the raw kernel inputs instead -- or use :func:`gdn_kernel_inputs`).
        beta: ``[B, T, H]`` write strength; g: ``[B, T, H]`` log-decay (<= 0).
    Returns:
        ``A`` ``[B, H, T, T]`` lower-triangular with ``o[b, :, h] = A[b, h] @ v[b, :, h]`` equal to the kernel output.
        If all batch rows are identical (and ``dedupe_batch``) it is computed once and returned as an expanded view.
    """
    if q.dim() != 4 or k.shape != q.shape:
        raise ValueError(f"q, k must be [B, T, H, Dk] with equal shapes, got {tuple(q.shape)}, {tuple(k.shape)}")
    B, T, H, _ = q.shape
    if tuple(beta.shape) != (B, T, H) or tuple(g.shape) != (B, T, H):
        raise ValueError(f"beta, g must be [B, T, H]={B, T, H}, got {tuple(beta.shape)}, {tuple(g.shape)}")
    q, k, beta, g = _f32(q.detach()), _f32(k.detach()), beta.detach(), g.detach()
    if out_dtype is None:
        out_dtype = q.dtype  # float32 (float64 for float64 inputs)
    if l2norm_qk:
        q, k = _l2norm(q), _l2norm(k)
    if scale != 1.0:
        q = q * scale
    if dedupe_batch and B > 1 and _batch_is_constant(q, k, beta, g):
        A1 = gdn_effective_attention(q[:1], k[:1], beta[:1], g[:1], compute_dtype=compute_dtype,
                                     out_dtype=out_dtype, dedupe_batch=False, max_chunk_elems=max_chunk_elems)
        return A1.expand(B, -1, -1, -1)

    dev = q.device
    qh, kh = (x.transpose(1, 2).to(compute_dtype) for x in (q, k))  # [B, H, T, Dk]
    bh, gh = (x.transpose(1, 2).to(compute_dtype) for x in (beta, g))  # [B, H, T]
    A = torch.empty(B, H, T, T, dtype=out_dtype, device=dev)
    not_causal = ~torch.ones(T, T, dtype=torch.bool, device=dev).tril_()
    step = max(1, min(H, max_chunk_elems // max(1, B * T * T)))
    for h0 in range(0, H, step):
        sl = slice(h0, min(H, h0 + step))
        qc, kc, bc = qh[:, sl], kh[:, sl], bh[:, sl]
        cum = gh[:, sl].cumsum(-1)  # fp64: no cancellation problem in cum_t - cum_s
        decay = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill_(not_causal, float("-inf")).exp_()
        kt = kc.transpose(-1, -2)
        M = torch.matmul(kc, kt).mul_(decay).mul_(bc.unsqueeze(-1)).tril_(-1)  # strict lower part, unit diag implied
        W = torch.matmul(qc, kt).mul_(decay)
        del decay
        X = torch.linalg.solve_triangular(M, W, upper=False, left=False, unitriangular=True)  # X (I + L) = W
        A[:, sl] = X.mul_(bc.unsqueeze(-2)).tril_().to(out_dtype)
    return A


@torch.no_grad()
def gdn_effective_attention_reference(
    q: Tensor, k: Tensor, beta: Tensor, g: Tensor, *, l2norm_qk: bool = False, scale: float = 1.0,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Slow literal token-by-token recurrence with a one-hot value basis (d_v = T), for testing.

    S_t = e^{g_t} S_{t-1} (I - b_t k_t k_t^T) + b_t e_t k_t^T,  A[:, :, t, :] = S_t q_t.  Same arguments as
    :func:`gdn_effective_attention`.
    """
    B, T, H, Dk = q.shape
    q, k = _f32(q.detach()), _f32(k.detach())
    if l2norm_qk:
        q, k = _l2norm(q), _l2norm(k)
    if scale != 1.0:
        q = q * scale
    q, k = (x.transpose(1, 2).to(dtype) for x in (q, k))
    beta, g = (x.detach().transpose(1, 2).to(dtype) for x in (beta, g))
    S = q.new_zeros(B, H, T, Dk)  # row s holds the coefficient vector of v_s
    A = q.new_zeros(B, H, T, T)
    for t in range(T):
        S = S * g[:, :, t].exp()[..., None, None]
        kt, bt = k[:, :, t], beta[:, :, t]
        S = S - torch.matmul(S, kt.unsqueeze(-1)) * (bt[..., None, None] * kt.unsqueeze(-2))
        S[:, :, t] += bt.unsqueeze(-1) * kt
        A[:, :, t] = torch.matmul(S, q[:, :, t].unsqueeze(-1)).squeeze(-1)
    return A


# ---------------------------------------------------------------------------------------------- GDN layer
def _gdn_module(layer: nn.Module) -> nn.Module:
    return getattr(layer, "linear_attn", layer)


def _apply_padding_mask(x: Tensor, attention_mask: Tensor | None) -> Tensor:
    """transformers' ``apply_mask_to_padding_states`` (2D [B, T] mask only)."""
    if attention_mask is not None and attention_mask.dim() == 2:
        return (x * attention_mask[:, :, None]).to(x.dtype)
    return x


def _causal_depthwise_conv(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    """transformers' ``causal_conv1d_fn`` without the activation. x [B, C, T], weight [C, 1, K]."""
    T = x.shape[-1]
    return F.conv1d(x.to(weight.dtype), weight, bias, padding=weight.shape[-1] - 1, groups=x.shape[1])[..., :T]


@torch.no_grad()
def gdn_kernel_inputs(layer: nn.Module, hidden_states: Tensor, attention_mask: Tensor | None = None) -> dict:
    """Recompute (no grad) what ``Qwen3_5GatedDeltaNet.forward`` feeds the gated-delta-rule kernel.

    Returns a dict with ``q`` (l2-normed, scaled by Dk**-0.5, fp32), ``k`` (l2-normed, fp32), ``v``, ``beta``,
    ``g`` -- all ``[B, T, H(_v), D]`` / ``[B, T, H_v]`` after head repetition -- plus ``z`` (output-gate input),
    ``v_preact`` (conv output of the value channels before SiLU) and ``q_raw`` / ``k_raw`` (pre-l2norm).
    """
    m = _gdn_module(layer)
    if m.activation not in ("silu", "swish"):
        raise NotImplementedError(f"GDN conv activation {m.activation!r} not supported (SiLU expected)")
    x = _apply_padding_mask(hidden_states.detach(), attention_mask)
    B, T, _ = x.shape
    mixed = m.in_proj_qkv(x).transpose(1, 2)
    z = m.in_proj_z(x).reshape(B, T, -1, m.head_v_dim)
    b = m.in_proj_b(x)
    a = m.in_proj_a(x)
    pre = _causal_depthwise_conv(mixed, m.conv1d.weight, m.conv1d.bias)  # [B, C, T]
    act = F.silu(pre).to(x.dtype).transpose(1, 2)
    q, k, v = torch.split(act, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
    q = q.reshape(B, T, -1, m.head_k_dim)
    k = k.reshape(B, T, -1, m.head_k_dim)
    v = v.reshape(B, T, -1, m.head_v_dim)
    beta = b.sigmoid()
    g = -_f32(m.A_log).exp() * F.softplus(_f32(a) + m.dt_bias)
    rep = m.num_v_heads // m.num_k_heads
    if rep > 1:
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)
    qn, kn = _l2norm(_f32(q)), _l2norm(_f32(k))  # in-kernel (use_qk_l2norm_in_kernel=True), fp32
    qn = qn * (qn.shape[-1] ** -0.5)  # the kernel always scales queries by 1/sqrt(Dk)
    v_pre = pre[:, 2 * m.key_dim:].transpose(1, 2).reshape(B, T, -1, m.head_v_dim)
    return {"q": qn, "k": kn, "v": v, "beta": beta, "g": g, "z": z, "v_preact": v_pre, "q_raw": q, "k_raw": k}


def frozen_gated_rmsnorm(norm: nn.Module, x: Tensor, gate: Tensor, *, linearize_at: Tensor | None = None) -> Tensor:
    """``Qwen3_5RMSNormGated`` with 1/rms (from ``linearize_at`` or ``x``) and act(gate) detached."""
    from transformers.activations import ACT2FN

    input_dtype = x.dtype
    x0 = (x if linearize_at is None else linearize_at).detach()
    with torch.no_grad():
        inv = torch.rsqrt(_f32(x0).pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
        gate_f = ACT2FN[getattr(norm, "activation", "silu")](_f32(gate.detach()))
    hs = _f32(x) * inv
    hs = norm.weight * hs.to(input_dtype)
    hs = hs * gate_f
    return hs.to(input_dtype)


def frozen_gdn_forward(
    layer: nn.Module,
    hidden_states: Tensor,
    attention_mask: Tensor | None = None,
    *,
    return_pattern: bool = False,
    linearize_at: Tensor | None = None,
):
    """Frozen ``layer.linear_attn(hidden_states)`` (no cache, full sequence).

    ``layer`` is a decoder layer or the ``Qwen3_5GatedDeltaNet`` itself.  q, k, beta, g, the SiLU gate of the
    value channels (SiLU(c) = c * sigmoid(c).detach()), the output gate SiLU(z) and the gated norm's 1/rms are
    computed from ``linearize_at`` (default: ``hidden_states``) and detached; the output is
    ``out_proj(norm(A @ v))`` with ``v`` differentiable, so the map is exactly linear in ``hidden_states``.
    Returns ``out`` or ``(out, A)`` with ``A`` ``[B, H_v, T, T]``.
    """
    m = _gdn_module(layer)
    x = _apply_padding_mask(hidden_states, attention_mask)
    x0 = x.detach() if linearize_at is None else _apply_padding_mask(linearize_at, attention_mask).detach()
    if x0.shape != x.shape:
        raise ValueError(f"linearize_at shape {tuple(x0.shape)} != hidden_states shape {tuple(x.shape)}")
    B, T, _ = x.shape
    shared = B > 1 and _batch_is_constant(x0)
    ki = gdn_kernel_inputs(m, x0[:1] if shared else x0)
    A = gdn_effective_attention(ki["q"], ki["k"], ki["beta"], ki["g"])  # [B|1, H, T, T] fp32

    # linear value path: projection rows -> depthwise causal conv -> SiLU with frozen gate
    o = 2 * m.key_dim
    w_bias = m.in_proj_qkv.bias[o:] if m.in_proj_qkv.bias is not None else None
    c_bias = m.conv1d.bias[o:] if m.conv1d.bias is not None else None
    v_lin = F.linear(x, m.in_proj_qkv.weight[o:], w_bias).transpose(1, 2)
    c = _causal_depthwise_conv(v_lin, m.conv1d.weight[o:], c_bias)
    c = c.transpose(1, 2).reshape(B, T, -1, m.head_v_dim)
    with torch.no_grad():
        gate_v = torch.sigmoid(_f32(ki["v_preact"]))
    v = (_f32(c) * gate_v).to(c.dtype).to(x.dtype)  # == silu(c) at the operating point

    out_dtype = ki["q_raw"].dtype  # the kernel returns the query dtype
    core = _apply_pattern(A, _f32(v.transpose(1, 2))).transpose(1, 2).to(out_dtype)  # [B, T, H, Dv]
    core0 = None
    if linearize_at is not None:
        with torch.no_grad():
            core0 = _apply_pattern(A, _f32(ki["v"].transpose(1, 2))).transpose(1, 2).to(out_dtype)
    y = frozen_gated_rmsnorm(m.norm, core, ki["z"], linearize_at=core0)
    out = m.out_proj(y.reshape(B, T, -1))
    if return_pattern:
        return out, A.expand(B, -1, -1, -1)
    return out


# ---------------------------------------------------------------------------------------- full attention
def _attn_module(layer: nn.Module) -> nn.Module:
    return getattr(layer, "self_attn", layer)


def _rotate_half(x: Tensor) -> Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor, unsqueeze_dim: int = 1):
    """Qwen3.5's (partial-rotary aware) ``apply_rotary_pos_emb``; equals the standard one when fully rotary."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rd = cos.shape[-1]
    q_rot, q_pass = q[..., :rd], q[..., rd:]
    k_rot, k_pass = k[..., :rd], k[..., rd:]
    q_embed = (q_rot * cos) + (_rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (_rotate_half(k_rot) * sin)
    return torch.cat([q_embed, q_pass], dim=-1), torch.cat([k_embed, k_pass], dim=-1)


def _repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    b, h, s, d = x.shape
    if n_rep == 1:
        return x
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def _additive_mask(attention_mask, scores: Tensor, sliding_window: int | None) -> Tensor:
    """Additive mask for scores [B, H, Tq, Tk]: causal if ``attention_mask`` is None; accepts 4D bool
    (True = attend) / 4D float (additive) / 2D [B, Tk] padding masks (combined with causal)."""
    Tq, Tk = scores.shape[-2:]
    neg = torch.finfo(scores.dtype).min
    dev = scores.device
    if attention_mask is not None and not isinstance(attention_mask, Tensor):
        raise NotImplementedError(f"unsupported attention_mask type {type(attention_mask).__name__}")
    if attention_mask is not None and attention_mask.dim() == 4:
        if attention_mask.dtype == torch.bool:
            return torch.zeros((), dtype=scores.dtype, device=dev).masked_fill(~attention_mask, neg)
        return attention_mask[..., :Tk].to(scores.dtype)
    i = torch.arange(Tq, device=dev)[:, None] + (Tk - Tq)
    j = torch.arange(Tk, device=dev)[None, :]
    keep = j <= i
    if sliding_window:
        keep = keep & (i - j < sliding_window)
    keep = keep[None, None]
    if attention_mask is not None:  # 2D padding mask
        keep = keep & attention_mask[:, None, None, :].bool()
    return torch.zeros((), dtype=scores.dtype, device=dev).masked_fill(~keep, neg)


@torch.no_grad()
def attention_pattern(layer: nn.Module, hidden_states: Tensor, position_embeddings, attention_mask=None):
    """Softmax pattern ``[B, H, T, T]`` of ``layer.self_attn`` (eager math) and the sigmoid output-gate factor
    ``[B, T, H*hd]`` (``None`` for ungated attention, e.g. Qwen3)."""
    attn = _attn_module(layer)
    x0 = hidden_states.detach()
    input_shape = x0.shape[:-1]
    hd = attn.head_dim
    hidden_shape = (*input_shape, -1, hd)
    n_heads = attn.o_proj.in_features // hd
    qp = attn.q_proj(x0)
    if qp.shape[-1] == 2 * n_heads * hd:  # Qwen3.5: per-head [query | gate]
        q, gate = torch.chunk(qp.view(*input_shape, -1, hd * 2), 2, dim=-1)
        gate_f = torch.sigmoid(gate.reshape(*input_shape, -1))
    else:
        q, gate_f = qp, None
    q = q.view(hidden_shape)
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    q = q.transpose(1, 2)
    k = attn.k_proj(x0).view(hidden_shape)
    if getattr(attn, "k_norm", None) is not None:
        k = attn.k_norm(k)
    k = k.transpose(1, 2)
    cos, sin = position_embeddings
    q, k = _apply_rotary_pos_emb(q, k, cos, sin)
    k = _repeat_kv(k, attn.num_key_value_groups)
    scores = torch.matmul(q, k.transpose(2, 3)) * attn.scaling
    scores = scores + _additive_mask(attention_mask, scores, getattr(attn, "sliding_window", None))
    P = F.softmax(scores, dim=-1, dtype=_f32(scores).dtype).to(q.dtype)
    return P, gate_f


def frozen_attention_forward(
    layer: nn.Module,
    hidden_states: Tensor,
    position_embeddings,
    attention_mask=None,
    *,
    return_pattern: bool = False,
    linearize_at: Tensor | None = None,
):
    """Frozen ``layer.self_attn(hidden_states, position_embeddings, attention_mask)[0]``.

    Softmax pattern (q/k norms, partial RoPE, GQA, causal mask) and the sigmoid output gate are computed from
    ``linearize_at`` (default ``hidden_states``) and detached; the value path v_proj -> P @ v -> gate -> o_proj
    is linear.  ``attention_mask=None`` means causal.  Returns ``out`` or ``(out, P)`` with ``P`` [B, H, T, T].
    """
    attn = _attn_module(layer)
    x = hidden_states
    x0 = (x if linearize_at is None else linearize_at).detach()
    B = x.shape[0]
    cos, sin = position_embeddings
    shared = B > 1 and _batch_is_constant(x0, cos, sin, attention_mask)
    if shared:
        pe = (cos[:1], sin[:1])
        mask = attention_mask[:1] if isinstance(attention_mask, Tensor) and attention_mask.shape[0] > 1 else attention_mask
        P, gate_f = attention_pattern(attn, x0[:1], pe, mask)
    else:
        P, gate_f = attention_pattern(attn, x0, position_embeddings, attention_mask)
    input_shape = x.shape[:-1]
    v = attn.v_proj(x).view(*input_shape, -1, attn.head_dim).transpose(1, 2)
    v = _repeat_kv(v, attn.num_key_value_groups)
    o = _apply_pattern(P, v.to(P.dtype)).transpose(1, 2).contiguous()
    o = o.reshape(*input_shape, -1).contiguous()
    if gate_f is not None:
        o = o * gate_f
    out = attn.o_proj(o)
    if return_pattern:
        return out, P.expand(B, -1, -1, -1)
    return out


# ------------------------------------------------------------------------------------------------ RMSNorm
_ZERO_CENTERED_NORMS = {"Qwen3_5RMSNorm", "Qwen3_5MoeRMSNorm", "Qwen3NextRMSNorm", "GemmaRMSNorm", "Gemma2RMSNorm"}
_STANDARD_NORMS = {"Qwen3RMSNorm", "Qwen2RMSNorm", "LlamaRMSNorm", "Qwen3MoeRMSNorm", "MistralRMSNorm"}
_norm_kind_cache: dict[type, bool] = {}


def _norm_eps(norm: nn.Module) -> float:
    for name in ("eps", "variance_epsilon"):
        if hasattr(norm, name):
            return float(getattr(norm, name))
    raise AttributeError(f"{type(norm).__name__} has no eps / variance_epsilon")


def _is_zero_centered(norm: nn.Module) -> bool:
    """True for (1 + weight) RMSNorms (Qwen3.5), False for weight * x (Llama / Qwen3). Unknown classes are probed."""
    cls = type(norm)
    if cls not in _norm_kind_cache:
        if cls.__name__ in _ZERO_CENTERED_NORMS:
            _norm_kind_cache[cls] = True
        elif cls.__name__ in _STANDARD_NORMS:
            _norm_kind_cache[cls] = False
        else:
            with torch.no_grad():
                w = norm.weight
                x = torch.randn(4, w.shape[-1], device=w.device, dtype=torch.float32)
                y = norm(x.to(w.dtype)).float()
                xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + _norm_eps(norm))
                e1 = (y - xn * (1.0 + w.float())).abs().max()
                e0 = (y - xn * w.float()).abs().max()
            _norm_kind_cache[cls] = bool(e1 < e0)
    return _norm_kind_cache[cls]


def frozen_rmsnorm(
    norm: nn.Module, x: Tensor, *, linearize_at: Tensor | None = None, zero_centered: bool | None = None
) -> Tensor:
    """RMSNorm with the 1/rms factor (from ``linearize_at`` or ``x``) detached; mirrors the HF dtype handling of
    ``Qwen3_5RMSNorm`` ((1 + w), cast after the multiply) or ``Qwen3RMSNorm`` (w * x.to(dtype))."""
    x0 = (x if linearize_at is None else linearize_at).detach()
    with torch.no_grad():
        inv = torch.rsqrt(_f32(x0).pow(2).mean(-1, keepdim=True) + _norm_eps(norm))
    if zero_centered is None:
        zero_centered = _is_zero_centered(norm)
    if zero_centered:
        out = (_f32(x) * inv) * (1.0 + _f32(norm.weight))
        return out.type_as(x)
    hs = _f32(x) * inv
    return norm.weight * hs.to(x.dtype)


# ----------------------------------------------------------------------------------------- whole model
def decoder_parts(model: nn.Module):
    """``(text_model, lm_head)`` for Qwen3.5 / Qwen3 HF models (ForCausalLM, ForConditionalGeneration or bare
    text model; ``lm_head`` is None for the latter)."""
    lm_head = getattr(model, "lm_head", None)
    base = getattr(model, "model", model)
    text = getattr(base, "language_model", base)
    if not hasattr(text, "layers") or not hasattr(text, "embed_tokens"):
        raise TypeError(f"cannot find decoder layers in {type(model).__name__}")
    return text, lm_head


@dataclass
class FrozenForwardOutput:
    logits: Tensor | None
    hidden_states: Tensor  # after the final norm
    patterns: dict = field(default_factory=dict)  # layer_idx -> A (GDN) or softmax pattern (attention)


def frozen_model_forward(
    model: nn.Module,
    input_ids: Tensor | None = None,
    *,
    inputs_embeds: Tensor | None = None,
    attention_mask: Tensor | None = None,
    return_patterns: bool = False,
) -> FrozenForwardOutput:
    """Whole-model forward with every mixer and every RMSNorm replaced by its frozen version; MLPs untouched.

    Equals the HF forward in value (no cache, positions 0..T-1, optional 2D padding mask) and is linear in the
    residual stream except through the MLPs.
    """
    text, lm_head = decoder_parts(model)
    h = text.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
    B, T, _ = h.shape
    position_ids = torch.arange(T, device=h.device).unsqueeze(0).expand(B, -1)
    pe = text.rotary_emb(h, position_ids)  # Qwen3.5's M-RoPE expands [B, T] to 3 identical text rows
    patterns = {}
    n_layers = getattr(getattr(text, "config", None), "num_hidden_layers", len(text.layers))
    for i, layer in enumerate(text.layers[:n_layers]):
        residual = h
        hn = frozen_rmsnorm(layer.input_layernorm, h)
        if hasattr(layer, "linear_attn"):
            mix = frozen_gdn_forward(layer, hn, attention_mask, return_pattern=return_patterns)
        else:
            mix = frozen_attention_forward(layer, hn, pe, attention_mask, return_pattern=return_patterns)
        if return_patterns:
            mix, patterns[i] = mix
        h = residual + mix
        h = h + layer.mlp(frozen_rmsnorm(layer.post_attention_layernorm, h))
    h = frozen_rmsnorm(text.norm, h)
    logits = lm_head(h) if lm_head is not None else None
    return FrozenForwardOutput(logits=logits, hidden_states=h, patterns=patterns)


@torch.no_grad()
def effective_attention_maps(model: nn.Module, input_ids: Tensor, attention_mask: Tensor | None = None) -> dict:
    """``{layer_idx: [B, H, T, T]}``: GDN effective attention A for linear-attention layers, softmax pattern for
    full-attention layers (computed with the frozen forward, which equals the HF forward)."""
    return frozen_model_forward(model, input_ids, attention_mask=attention_mask, return_patterns=True).patterns
