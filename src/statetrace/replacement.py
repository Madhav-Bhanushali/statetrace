"""Frozen (locally linear) replacement model for Qwen3 (pure attention) and Qwen3.5 (Gated DeltaNet hybrid).

Construction (circuit-tracer's local replacement model, without TransformerLens / nnsight):

1. Run the real HF model once and cache, per layer, the residual stream, mixer input, MLP input and MLP output.
2. Encode the MLP inputs with the per-layer transcoders: active features (position 0 zeroed, as circuit-tracer),
   activation-scaled decoder vectors, encoder vectors and error vectors ``err = mlp_out - reconstruction``.
3. Linearised forward: ``h <- h + mixer(norm1(h)); m_in = norm2(h); h <- h + mlp_out`` where norms and mixers are
   the *frozen* maps (1/rms factors, softmax patterns, GDN q/k/beta/decay, SiLU/sigmoid gate factors all fixed at
   their values on the prompt), so the map from the token embeddings and the MLP outputs to every MLP input and to
   the final normed residual is exactly linear.  MLP outputs are constants injected at the MLP-output write points
   (plus the transcoder skip connection, if any, through which gradients flow), i.e. gradients stop at MLPs.

Frozen maps come from ``statetrace.frozen`` (contributor A) when available; until then the provisional
implementations below (``frozen_*_ref``) are used.  Both are checked against the real layers in the tests.

``ReplacementModel.intervene`` evaluates the *frozen replacement model* itself (frozen mixers / norms, constant error
terms, transcoder features responding through their activation function) under feature interventions.
"""

from __future__ import annotations

import contextlib
import logging
import sys
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Sequence

import torch
import torch.nn.functional as F

from statetrace.graph import UnifiedConfig

logger = logging.getLogger(__name__)

__all__ = ["ReplacementModel", "AttributionContext", "LinearGraph", "InterventionResult", "frozen_backend"]


# =================================================================================================
# Provisional frozen maps.  ``ref`` ([1, T, d]) is the clean input at which the nonlinear factors are frozen;
# ``x`` ([B, T, d]) is what flows linearly.  With ``ref=None`` the factors are computed from ``x[:1]``.
# Every map is homogeneous-linear in ``x`` (no biases: Qwen3/3.5 attention, GDN, norms have none).
# =================================================================================================
def _rms_eps(norm) -> float:
    return float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))


def _zero_centered(norm) -> bool:
    # Qwen3.5 RMSNorm scales by (1 + w); Qwen3 (Llama-style) by w.
    return type(norm).__name__ == "Qwen3_5RMSNorm"


def frozen_rmsnorm_ref(norm, x: torch.Tensor, ref: torch.Tensor | None = None) -> torch.Tensor:
    ref = (x[:1] if ref is None else ref).detach()
    r = torch.rsqrt(ref.float().pow(2).mean(-1, keepdim=True) + _rms_eps(norm))
    if _zero_centered(norm):
        return ((x.float() * r) * (1.0 + norm.weight.float())).to(x.dtype)
    return norm.weight * (x.float() * r).to(x.dtype)


def _causal_mask(T: int, device) -> torch.Tensor:
    return torch.full((T, T), float("-inf"), device=device).triu(1)


def frozen_attention_ref(layer, x: torch.Tensor, position_embeddings, ref: torch.Tensor | None = None,
                         return_pattern: bool = False):
    """Qwen3 / Qwen3.5 full attention with the softmax pattern (and Qwen3.5's sigmoid output gate) frozen."""
    attn = layer.self_attn
    mod = sys.modules[type(attn).__module__]
    B, T, _ = x.shape
    D = attn.head_dim
    ref = (x[:1] if ref is None else ref).detach()
    with torch.no_grad():
        qp = attn.q_proj(ref)
        n_heads = attn.config.num_attention_heads
        gated = qp.shape[-1] == 2 * n_heads * D
        if gated:
            q, gate = torch.chunk(qp.view(1, T, -1, 2 * D), 2, dim=-1)
            gate_f = torch.sigmoid(gate.reshape(1, T, -1))
        else:
            q = qp
        q = attn.q_norm(q.reshape(1, T, -1, D)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(ref).view(1, T, -1, D)).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = mod.apply_rotary_pos_emb(q, k, cos, sin)
        k = mod.repeat_kv(k, attn.num_key_value_groups)
        scores = torch.matmul(q, k.transpose(2, 3)) * attn.scaling + _causal_mask(T, x.device).to(q.dtype)
        pattern = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)  # [1, H, T, T]
    v = attn.v_proj(x).view(B, T, -1, D).transpose(1, 2)
    v = mod.repeat_kv(v, attn.num_key_value_groups)
    o = torch.matmul(pattern, v).transpose(1, 2).reshape(B, T, -1)
    if gated:
        o = o * gate_f
    out = attn.o_proj(o)
    return (out, pattern) if return_pattern else out


def gdn_effective_attention_ref(q, k, beta, g) -> torch.Tensor:
    """Effective attention of the gated delta rule (after l2-norm / 1/sqrt(dk) scaling, as the kernel applies them).

    q, k: [B, T, H, Dk] (raw conv+SiLU outputs, heads already repeated); beta, g: [B, T, H].
    Returns A [B, H, T, T] (fp32, lower triangular) with ``o_t = sum_s A[t, s] v_s``.
    Recurrence: S_t = a_t (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T, o_t = S_t^T q_t, i.e. with
    S_t = sum_s w_{t,s} v_s^T:  w_{t,s} = a_t (I - b_t k_t k_t^T) w_{t-1,s},  w_{t,t} = b_t k_t,  A[t,s] = q_t . w_{t,s}.
    """
    q = q.float().transpose(1, 2)
    k = k.float().transpose(1, 2)
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q = q / (q.shape[-1] ** 0.5)
    beta = beta.float().transpose(1, 2)  # [B, H, T]
    alpha = g.float().transpose(1, 2).exp()
    B, H, T, Dk = k.shape
    W = torch.zeros(B, H, T, Dk, device=q.device, dtype=torch.float32)
    A = torch.zeros(B, H, T, T, device=q.device, dtype=torch.float32)
    for t in range(T):
        kt = k[:, :, t]  # [B, H, Dk]
        W = W * alpha[:, :, t, None, None]
        proj = (W * kt[:, :, None, :]).sum(-1)  # [B, H, T]
        W = W - beta[:, :, t, None, None] * proj[..., None] * kt[:, :, None, :]
        W[:, :, t] = beta[:, :, t, None] * kt
        A[:, :, t] = (W * q[:, :, t][:, :, None, :]).sum(-1)
    return A


def frozen_gdn_ref(layer, x: torch.Tensor, ref: torch.Tensor | None = None, return_pattern: bool = False):
    """Qwen3.5 Gated DeltaNet with q, k, beta, decay, the conv-SiLU gate on v, the gated-norm 1/rms and the SiLU(z)
    output gate frozen: linear in x through in_proj_qkv[v] -> causal depthwise conv -> *sigmoid(u) -> A @ v ->
    *w/rms*silu(z) -> out_proj."""
    m = layer.linear_attn
    B, T, _ = x.shape
    ref = (x[:1] if ref is None else ref).detach()
    kd, vd = m.key_dim, m.value_dim
    K = m.conv_kernel_size
    Hk, Hv, Dk, Dv = m.num_k_heads, m.num_v_heads, m.head_k_dim, m.head_v_dim
    conv_w = m.conv1d.weight  # [C, 1, K]
    with torch.no_grad():
        mixed = m.in_proj_qkv(ref).transpose(1, 2)  # [1, C, T]
        u = F.conv1d(mixed.to(conv_w.dtype), conv_w, None, padding=K - 1, groups=m.conv_dim)[..., :T]
        s = F.silu(u).transpose(1, 2)  # conv + SiLU output, [1, T, C]
        sig_v = torch.sigmoid(u[:, 2 * kd:])  # SiLU(u) = u * sigmoid(u): freeze sigmoid(u) on the v channels
        q, k, v_true = torch.split(s, [kd, kd, vd], dim=-1)
        q, k = q.reshape(1, T, Hk, Dk), k.reshape(1, T, Hk, Dk)
        v_true = v_true.reshape(1, T, Hv, Dv)
        beta = m.in_proj_b(ref).sigmoid()
        g = -m.A_log.float().exp() * F.softplus(m.in_proj_a(ref).float() + m.dt_bias)
        if Hv // Hk > 1:
            q = q.repeat_interleave(Hv // Hk, dim=2)
            k = k.repeat_interleave(Hv // Hk, dim=2)
        A = gdn_effective_attention_ref(q, k, beta, g)  # [1, H, T, T]
        o_true = torch.matmul(A, v_true.float().transpose(1, 2))  # [1, H, T, Dv]
        r = torch.rsqrt(o_true.pow(2).mean(-1, keepdim=True) + m.norm.variance_epsilon)  # gated-norm 1/rms
        zg = F.silu(m.in_proj_z(ref).float()).reshape(1, T, Hv, Dv).transpose(1, 2)  # [1, H, T, Dv]
    wv = m.in_proj_qkv.weight[2 * kd:]
    uv = F.conv1d(F.linear(x, wv).transpose(1, 2).to(conv_w.dtype), conv_w[2 * kd:], None, padding=K - 1,
                  groups=vd)[..., :T]
    v = (uv * sig_v).transpose(1, 2).reshape(B, T, Hv, Dv).transpose(1, 2)  # [B, H, T, Dv]
    o = torch.matmul(A, v.float())
    o = (m.norm.weight * (o * r).to(x.dtype)).float() * zg  # HF: w * normed.to(dtype), then * silu(z) in fp32
    o = o.to(x.dtype).transpose(1, 2).reshape(B, T, -1)
    out = m.out_proj(o)
    return (out, A) if return_pattern else out


# =================================================================================================
# Backends: provisional (above) or contributor A's statetrace.frozen
# =================================================================================================
class _ProvisionalBackend:
    name = "provisional"

    def norm(self, norm, x, ref, at_ref):
        return frozen_rmsnorm_ref(norm, x, ref)

    def attention(self, layer, x, ref, position_embeddings, at_ref):
        return frozen_attention_ref(layer, x, position_embeddings, ref)

    def gdn(self, layer, x, ref, at_ref):
        return frozen_gdn_ref(layer, x, ref)


class _StatetraceFrozenBackend:
    """statetrace.frozen (A).  Its functions freeze every nonlinear factor at ``linearize_at`` (default: the input);
    off the clean point (interventions propagate differences) the clean input is passed as ``linearize_at``, which
    applies the frozen map J(ref) to x (the maps are homogeneous-linear)."""

    name = "statetrace.frozen"

    def __init__(self, mod):
        self.m = mod

    @staticmethod
    def _lin(x, ref, at_ref):
        return {} if (at_ref or ref is None) else {"linearize_at": ref.expand_as(x)}

    def norm(self, norm, x, ref, at_ref):
        return self.m.frozen_rmsnorm(norm, x, **self._lin(x, ref, at_ref))

    def attention(self, layer, x, ref, position_embeddings, at_ref):
        return self.m.frozen_attention_forward(layer, x, position_embeddings, **self._lin(x, ref, at_ref))

    def gdn(self, layer, x, ref, at_ref):
        return self.m.frozen_gdn_forward(layer, x, **self._lin(x, ref, at_ref))


def frozen_backend(kind: str = "auto"):
    if kind in ("auto", "statetrace"):
        try:
            from statetrace import frozen as _fz  # type: ignore

            if all(hasattr(_fz, n) for n in ("frozen_rmsnorm", "frozen_attention_forward", "frozen_gdn_forward")):
                return _StatetraceFrozenBackend(_fz)
            if kind == "statetrace":
                raise ImportError("statetrace.frozen lacks the PLAN.md functions")
        except ImportError:
            if kind == "statetrace":
                raise
    return _ProvisionalBackend()


@contextlib.contextmanager
def hf_torch_reference(model):
    """Make HF Qwen3.5 layers use the pure-torch gated delta rule instead of FLA's Triton kernel (~1e-3 accurate in
    fp32), so the clean run is exact.  No-op for models without linear-attention layers."""
    mods = {sys.modules[type(m).__module__] for m in model.modules() if type(m).__name__.endswith("GatedDeltaNet")}
    saved = []
    for M in mods:
        for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
            orig = getattr(M, name, None)
            if orig is not None and hasattr(orig, "__wrapped__"):
                saved.append((M, name, orig))
                setattr(M, name, orig.__wrapped__)
    try:
        yield
    finally:
        for M, name, orig in saved:
            setattr(M, name, orig)


# =================================================================================================
# Containers
# =================================================================================================
@dataclass
class AttributionContext:
    """Everything cached from the clean run that attribution / interventions need (all on the model device)."""

    tokens: torch.Tensor  # [T]
    logits: torch.Tensor  # [1, T, V] real-model logits
    cache: dict[str, torch.Tensor]  # resid_pre/mixer_in/resid_mid/mlp_in/mlp_out [L, T, d]; final_in/final [T, d]
    activation_matrix: torch.Tensor  # sparse [L, T, d_transcoder], coalesced (layer, pos, feature) order
    error_vectors: torch.Tensor  # [L, T, d]
    token_vectors: torch.Tensor  # [T, d]
    decoder_vecs: torch.Tensor  # [n_active, d] activation-scaled
    encoder_vecs: torch.Tensor  # [n_active, d]
    b_enc: torch.Tensor  # [n_active]
    pre_activations: torch.Tensor  # [n_active] encoder pre-activations (target values for completeness)
    mlp_const: torch.Tensor  # [L, T, d] constant part of the MLP write in the linear forward (mlp_out - skip)
    bias_vectors: torch.Tensor  # [L, T, d] part of the MLP write that is no node: b_dec, and all of pos 0
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def n_layers(self) -> int:
        return self.activation_matrix.shape[0]

    @property
    def n_pos(self) -> int:
        return self.activation_matrix.shape[1]

    @property
    def feat_layers(self) -> torch.Tensor:
        return self.activation_matrix.indices()[0]

    @property
    def feat_pos(self) -> torch.Tensor:
        return self.activation_matrix.indices()[1]

    @property
    def feat_ids(self) -> torch.Tensor:
        return self.activation_matrix.indices()[2]

    @property
    def activations(self) -> torch.Tensor:
        return self.activation_matrix.values()


@dataclass
class LinearGraph:
    """The linearised forward, batched over ``batch_size`` identical copies (circuit-tracer style)."""

    embed: torch.Tensor  # [B, T, d] token-embedding write point (requires grad)
    writes: list[torch.Tensor]  # L x [B, T, d] MLP-output write points (requires grad)
    reads: list[torch.Tensor]  # (L + 1) x [B, T, d]: MLP inputs (feature read points) + final normed residual
    batch_size: int


class InterventionResult(NamedTuple):
    logits: torch.Tensor  # [n_sets, V] frozen-replacement-model logits at the last position
    delta_logits: torch.Tensor  # [n_sets, V] exact change vs. the clean run (no cancellation error)
    delta_activations: list[torch.Tensor] | None  # per layer [n_sets, T, d_transcoder] (sparse) if requested


# =================================================================================================
# The replacement model
# =================================================================================================
class ReplacementModel:
    def __init__(self, model, tokenizer, transcoders, model_name: str | None = None, frozen: str = "auto"):
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tokenizer = tokenizer
        self.transcoders = transcoders
        self.lm = model.model
        cfg = model.config
        self.n_layers = int(cfg.num_hidden_layers)
        self.layer_types = list(getattr(cfg, "layer_types", None) or ["full_attention"] * self.n_layers)
        self.backend = frozen_backend(frozen)
        name = model_name or getattr(cfg, "_name_or_path", "model")
        self.model_name = name
        self.cfg = UnifiedConfig(
            n_layers=self.n_layers,
            d_model=int(cfg.hidden_size),
            d_head=int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)),
            n_heads=int(cfg.num_attention_heads),
            d_mlp=int(cfg.intermediate_size),
            d_vocab=int(cfg.vocab_size),
            tokenizer_name=name,
            model_name=name,
            original_architecture=(getattr(cfg, "architectures", None) or [type(model).__name__])[0],
            n_key_value_heads=int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)),
            dtype=str(self.dtype).replace("torch.", ""),
            layer_types=self.layer_types,
        )
        self.scan_name = getattr(transcoders, "scan_name", None)
        in_hook = getattr(transcoders, "feature_input_hook", "mlp.hook_in")
        out_hook = getattr(transcoders, "feature_output_hook", "mlp.hook_out")
        if (in_hook, out_hook) != ("mlp.hook_in", "mlp.hook_out"):
            raise NotImplementedError(f"only MLP-input -> MLP-output transcoders are supported, got {in_hook}->{out_hook}")
        self.feature_input_hook, self.feature_output_hook = in_hook, out_hook
        self.skip_transcoder = bool(getattr(transcoders, "skip_connection", False))
        if len(transcoders) != self.n_layers:
            raise ValueError(f"{len(transcoders)} transcoders for a {self.n_layers}-layer model")
        self.zero_positions = slice(0, 1)
        # prepend a special token like circuit-tracer; set False to trace the raw prompt (position 0 is then the
        # first content token, whose MLP write is folded into the bias like any position-0 write)
        self.prepend_special = True
        # clean run with HF's pure-torch GDN (FLA's Triton kernel is only ~1e-3 accurate): the cached activations
        # are then reproduced exactly by the frozen forward
        self.exact_clean_run = True

    # -- construction --------------------------------------------------------------------------------
    @classmethod
    def from_pretrained(cls, model_name: str, transcoders, dtype: torch.dtype = torch.float32, device=None,
                        frozen: str = "auto", lazy_encoder: bool = True, lazy_decoder: bool = True,
                        local_files_only: bool = True, **hf_kwargs) -> "ReplacementModel":
        """``transcoders``: a TranscoderSet, or a path / HF repo for ``statetrace.transcoders.load_transcoder_set``
        (lazy encoder + decoder by default, so only one layer's encoder is in memory at a time)."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if not hasattr(transcoders, "transcoders"):
            from statetrace.transcoders import load_transcoder_set

            transcoders = load_transcoder_set(transcoders, device=device, dtype=dtype, lazy_encoder=lazy_encoder,
                                              lazy_decoder=lazy_decoder, local_files_only=local_files_only)
        hf_kwargs.setdefault("attn_implementation", "eager")
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **hf_kwargs).to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        return cls(model, tokenizer, transcoders, model_name=model_name, frozen=frozen)

    @property
    def device(self) -> torch.device:
        return self.lm.embed_tokens.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.lm.embed_tokens.weight.dtype

    @property
    def embed_weight(self) -> torch.Tensor:
        return self.lm.embed_tokens.weight

    @property
    def unembed_weight(self) -> torch.Tensor:  # [V, d]
        return self.model.lm_head.weight

    # -- tokenisation (circuit-tracer semantics: prepend a special token whose position is ignored) -----------
    def ensure_tokenized(self, prompt: str | torch.Tensor | list[int]) -> torch.Tensor:
        if isinstance(prompt, str):
            tokens = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.squeeze(0)
        elif isinstance(prompt, torch.Tensor):
            tokens = prompt.squeeze()
        elif isinstance(prompt, list):
            tokens = torch.tensor(prompt, dtype=torch.long).squeeze()
        else:
            raise TypeError(f"Unsupported prompt type: {type(prompt)}")
        if tokens.ndim != 1:
            raise ValueError(f"Tensor must be 1-D, got shape {tokens.shape}")
        tokens = tokens.to(self.device)
        if int(tokens[0]) in self.tokenizer.all_special_ids or not getattr(self, "prepend_special", True):
            return tokens
        # circuit-tracer + TransformerLens use <|im_end|> for Qwen (TL sets bos/pad to the eos token); HF's own
        # Qwen tokenizers have bos=None and pad=<|endoftext|>, so try eos before pad to get the same token.
        tok = self.tokenizer
        candidates = [tok.bos_token_id, tok.eos_token_id, tok.pad_token_id] + list(tok.all_special_ids)
        dummy = next(filter(None, candidates), None)
        if dummy is None:
            return tokens
        return torch.cat([torch.tensor([dummy], device=tokens.device), tokens])

    # -- position embeddings ---------------------------------------------------------------------------
    def position_embeddings(self, T: int):
        ids = torch.arange(T, device=self.device)[None]
        x = torch.zeros(1, T, self.cfg.d_model, device=self.device, dtype=self.dtype)
        return self.lm.rotary_emb(x, ids)

    # -- 1. clean run ---------------------------------------------------------------------------------
    @torch.no_grad()
    def run_cache(self, tokens: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        L = self.n_layers
        names = ["resid_pre", "mixer_in", "resid_mid", "mlp_in", "mlp_out"]
        store: dict[str, list] = {n: [None] * L for n in names}
        store["final_in"], store["final"] = [None], [None]
        hooks = []

        def pre(name, l):
            def f(mod, args, kwargs):
                store[name][l] = (args[0] if args else kwargs["hidden_states"]).detach()
            return f

        def post(name, l):
            def f(mod, args, kwargs, out):
                store[name][l] = (out[0] if isinstance(out, tuple) else out).detach()
            return f

        for l, layer in enumerate(self.lm.layers):
            hooks.append(layer.register_forward_pre_hook(pre("resid_pre", l), with_kwargs=True))
            hooks.append(layer.input_layernorm.register_forward_hook(post("mixer_in", l), with_kwargs=True))
            hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(pre("resid_mid", l), with_kwargs=True))
            hooks.append(layer.post_attention_layernorm.register_forward_hook(post("mlp_in", l), with_kwargs=True))
            hooks.append(layer.mlp.register_forward_hook(post("mlp_out", l), with_kwargs=True))
        hooks.append(self.lm.norm.register_forward_pre_hook(pre("final_in", 0), with_kwargs=True))
        hooks.append(self.lm.norm.register_forward_hook(post("final", 0), with_kwargs=True))
        try:
            with (hf_torch_reference(self.model) if self.exact_clean_run else contextlib.nullcontext()):
                logits = self.model(tokens[None].to(self.device), use_cache=False).logits
        finally:
            for h in hooks:
                h.remove()
        cache = {n: torch.cat(store[n], 0) for n in names}  # [L, T, d]
        cache["final_in"], cache["final"] = store["final_in"][0][0], store["final"][0][0]
        return logits, cache

    # -- 2. transcoders -------------------------------------------------------------------------------
    def _skip(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        return self.transcoders.compute_skip(layer, x).to(x.dtype)

    @torch.no_grad()
    def setup_attribution(self, inputs: str | torch.Tensor) -> AttributionContext:
        tokens = self.ensure_tokenized(inputs) if isinstance(inputs, str) else inputs.squeeze().to(self.device)
        logits, cache = self.run_cache(tokens)
        mlp_in, mlp_out = cache["mlp_in"], cache["mlp_out"]
        comps = self.transcoders.compute_attribution_components(mlp_in, self.zero_positions)
        am = comps["activation_matrix"]
        fl, fp, fi = am.indices()
        dec = comps["decoder_vecs"].to(mlp_out.dtype)
        enc = comps["encoder_vecs"].to(mlp_out.dtype)
        b_enc = torch.cat([self.transcoders[l].b_enc[fi[fl == l]] for l in range(self.n_layers)]).to(enc.dtype)
        pre = (enc * mlp_in[fl, fp]).sum(-1) + b_enc
        skip = torch.stack([self._skip(l, mlp_in[l]) for l in range(self.n_layers)]) if self.skip_transcoder \
            else torch.zeros_like(mlp_out)
        # Sum of decoder vectors per (layer, pos), deterministically (CUDA index_add_ / accumulate use atomics, which
        # made error vectors -- and hence graphs -- differ in the last bits between runs).
        T = mlp_out.shape[1]
        nodes = torch.zeros(self.n_layers * T, mlp_out.shape[-1], dtype=dec.dtype).index_add_(
            0, (fl * T + fp).cpu(), dec.cpu()).view_as(mlp_out).to(mlp_out.device)
        b_dec = torch.stack([self.transcoders[l].b_dec for l in range(self.n_layers)]).to(mlp_out.dtype)
        recon = nodes + b_dec[:, None] + skip  # == comps["reconstruction"] up to summation order
        err = mlp_out - recon
        err[:, self.zero_positions] = 0
        mlp_const = mlp_out - skip
        bias = mlp_const - nodes - err  # = b_dec at positions >= 1, the whole MLP write (minus skip) at position 0
        return AttributionContext(
            tokens=tokens, logits=logits, cache=cache, activation_matrix=am, error_vectors=err,
            token_vectors=self.embed_weight[tokens].detach(), decoder_vecs=dec, encoder_vecs=enc, b_enc=b_enc,
            pre_activations=pre, mlp_const=mlp_const, bias_vectors=bias,
        )

    # -- 3. linearised forward ----------------------------------------------------------------------------
    def _mixer(self, l: int, x, ref, pos_emb, at_ref: bool):
        layer = self.lm.layers[l]
        if self.layer_types[l] == "linear_attention":
            return self.backend.gdn(layer, x, ref, at_ref)
        return self.backend.attention(layer, x, ref, pos_emb, at_ref)

    def _linear_block(self, l: int, h, cache, pos_emb, at_ref: bool):
        """Frozen residual block up to the MLP input: returns (h_mid, mlp_in), both linear in h."""
        layer = self.lm.layers[l]
        x = self.backend.norm(layer.input_layernorm, h, cache["resid_pre"][l:l + 1], at_ref)
        a = self._mixer(l, x, cache["mixer_in"][l:l + 1], pos_emb, at_ref)
        h_mid = h + a
        m_in = self.backend.norm(layer.post_attention_layernorm, h_mid, cache["resid_mid"][l:l + 1], at_ref)
        return h_mid, m_in

    def build_linear_graph(self, ctx: AttributionContext, batch_size: int) -> LinearGraph:
        """Run the linearised forward on ``batch_size`` copies; keep the autograd graph for backward passes."""
        T = ctx.n_pos
        pos_emb = self.position_embeddings(T)
        with torch.enable_grad():
            e_leaf = ctx.token_vectors[None].detach().clone().requires_grad_(True)
            embed = e_leaf.expand(batch_size, -1, -1)
            h = embed
            writes, reads = [], []
            for l in range(self.n_layers):
                h_mid, m_in = self._linear_block(l, h, ctx.cache, pos_emb, at_ref=True)
                reads.append(m_in)
                if self.skip_transcoder:
                    w = self._skip(l, m_in) + ctx.mlp_const[l][None]
                else:
                    w = ctx.mlp_const[l][None].detach().clone().requires_grad_(True).expand(batch_size, -1, -1)
                writes.append(w)
                h = h_mid + w
            final = self.backend.norm(self.lm.norm, h, ctx.cache["final_in"][None], True)
            reads.append(final)
        return LinearGraph(embed=embed, writes=writes, reads=reads, batch_size=batch_size)

    # -- 4. interventions in the frozen replacement model ---------------------------------------------------
    def _act_delta(self, layer: int, pre0: torch.Tensor, dpre: torch.Tensor) -> torch.Tensor:
        """act(pre0 + dpre) - act(pre0), computed without cancellation where the feature stays active."""
        tc = self.transcoders[layer]
        fn = tc.activation_function
        thr = getattr(fn, "threshold", None)
        name = getattr(tc, "activation", None) or ""
        if thr is not None or name == "relu" or fn is F.relu or isinstance(fn, torch.nn.ReLU):
            thr = 0.0 if thr is None else thr.to(pre0.dtype)
            new = pre0 + dpre
            old_on, new_on = pre0 > thr, new > thr
            return torch.where(old_on & new_on, dpre, torch.where(new_on, new, 0) - torch.where(old_on, pre0, 0))
        new_act, old_act = fn(pre0 + dpre), fn(pre0).expand_as(dpre)
        return torch.where((new_act != 0) & (old_act != 0), dpre, new_act - old_act)

    @torch.no_grad()
    def intervene(self, inputs, interventions, *, response: str = "all", ctx: AttributionContext | None = None,
                  return_activations: bool = False) -> InterventionResult:
        """Evaluate the frozen replacement model with features clamped to new values.

        interventions: a list of ``(layer, pos, feature, value)`` applied jointly, or a list of such lists (one
            batched evaluation per set).  The clamped features keep the given value.
        response: how the other transcoder features react:
            "all"    every feature responds through its activation function (the frozen replacement model proper;
                     reads each layer's full encoder/decoder),
            "active" only features active on the clean prompt respond,
            "none"   nothing responds (direct effects only).
        Mixers and norms are frozen at the clean prompt, error terms and position 0 are constants, and the
        computation propagates the exact difference to the clean run, so tiny interventions are measured without
        floating-point cancellation.
        """
        if ctx is None:
            ctx = self.setup_attribution(inputs)
        if len(interventions) and isinstance(interventions[0][0], (int, torch.Tensor)) and not isinstance(
                interventions[0][0], (list, tuple)):
            sets = [list(interventions)]
        else:
            sets = [list(s) for s in interventions]
        n, T, L, d = len(sets), ctx.n_pos, self.n_layers, self.cfg.d_model
        dev, dt = self.device, self.dtype
        acts_dense_lookup = {(int(l), int(p), int(f)): float(a) for (l, p, f), a in
                             zip(ctx.activation_matrix.indices().T.tolist(), ctx.activations.tolist())}
        clamps: dict[int, list] = {}
        for b, s in enumerate(sets):
            for (l, p, f, v) in s:
                l, p, f = int(l), int(p), int(f)
                if p in range(T)[self.zero_positions]:
                    raise ValueError("cannot intervene at the ignored position 0")
                clamps.setdefault(l, []).append((b, p, f, float(v) - acts_dense_lookup.get((l, p, f), 0.0)))
        pos_emb = self.position_embeddings(T)
        fl = ctx.feat_layers
        dh = torch.zeros(n, T, d, device=dev, dtype=dt)
        delta_acts = [] if return_activations else None
        for l in range(L):
            dh_mid, dm_in = self._linear_block(l, dh, ctx.cache, pos_emb, at_ref=False)
            dmlp = self._skip(l, dm_in) if self.skip_transcoder else torch.zeros_like(dm_in)
            tc = self.transcoders[l]
            cl = clamps.get(l, [])
            if response == "all":
                W_enc = tc.W_enc
                pre0 = F.linear(ctx.cache["mlp_in"][l].to(W_enc.dtype), W_enc, tc.b_enc)  # [T, F]
                dpre = F.linear(dm_in.to(W_enc.dtype), W_enc)  # [n, T, F]
                del W_enc
                dact = self._act_delta(l, pre0[None], dpre)
                dact[:, self.zero_positions] = 0
                for b, p, f, dv in cl:
                    dact[b, p, f] = dv
                cols = dact.ne(0).any(0).any(0).nonzero().flatten()
                if cols.numel():
                    W = tc._get_decoder_vectors(cols.cpu()).to(dev, dt)
                    dmlp = dmlp + dact[..., cols].to(dt) @ W
                if return_activations:
                    delta_acts.append(dact.to_sparse())
            else:
                sl = (fl == l).nonzero().flatten()
                pos_l, ids_l = ctx.feat_pos[sl], ctx.feat_ids[sl]
                dec_unit = ctx.decoder_vecs[sl] / ctx.activations[sl, None].to(dt)
                if response == "active" and sl.numel():
                    dpre = (dm_in[:, pos_l] * ctx.encoder_vecs[sl]).sum(-1)  # [n, n_l]
                    dact = self._act_delta(l, ctx.pre_activations[sl][None], dpre)
                    dact = torch.where(ctx.feat_pos[sl][None] == 0, 0, dact)
                elif response in ("active", "none"):
                    dact = torch.zeros(n, sl.numel(), device=dev, dtype=dt)
                else:
                    raise ValueError(f"unknown response {response!r}")
                extra = []
                key = {(int(p), int(f)): j for j, (p, f) in enumerate(zip(pos_l.tolist(), ids_l.tolist()))}
                for b, p, f, dv in cl:
                    if (p, f) in key:
                        dact[b, key[(p, f)]] = dv
                    else:
                        extra.append((b, p, f, dv))
                if sl.numel():
                    dmlp = dmlp.index_put((torch.arange(n, device=dev)[:, None].expand(n, sl.numel()),
                                           pos_l[None].expand(n, -1)), dact[..., None].to(dt) * dec_unit[None],
                                          accumulate=True)
                for b, p, f, dv in extra:  # clamping a feature that was inactive on the clean prompt
                    dmlp[b, p] += dv * tc._get_decoder_vectors(torch.tensor([f])).to(dev, dt)[0]
                if return_activations:
                    delta_acts.append(torch.sparse_coo_tensor(
                        torch.stack([torch.arange(n, device=dev).repeat_interleave(sl.numel()),
                                     pos_l.repeat(n), ids_l.repeat(n)]), dact.flatten(), (n, T, tc.d_transcoder)))
            dh = dh_mid + dmlp
        dfinal = self.backend.norm(self.lm.norm, dh, ctx.cache["final_in"][None], False)
        dlogits = (dfinal[:, -1].float() @ self.unembed_weight.float().T)
        logits = ctx.logits[0, -1].float()[None] + dlogits
        return InterventionResult(logits, dlogits, delta_acts)

    # -- misc -----------------------------------------------------------------------------------------
    @torch.no_grad()
    def check_frozen_forward(self, ctx: AttributionContext) -> dict[str, float]:
        """Relative error of the linearised forward's values vs. the real model (MLP inputs, final residual)."""
        lg = self.build_linear_graph(ctx, 1)
        errs = {}
        mi = torch.stack([r[0] for r in lg.reads[:-1]])
        errs["mlp_in"] = ((mi - ctx.cache["mlp_in"]).norm() / ctx.cache["mlp_in"].norm()).item()
        errs["final"] = ((lg.reads[-1][0] - ctx.cache["final"]).norm() / ctx.cache["final"].norm()).item()
        return errs
