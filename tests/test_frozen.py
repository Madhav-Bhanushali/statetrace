"""Tests for statetrace.frozen on real Qwen/Qwen3.5-0.8B weights (fp32, GPU; <= ~4 GB).

HF's Qwen3.5 GDN dispatches to FLA's Triton chunk kernel when ``fla`` is installed.  In fp32 that kernel is only
~1e-3 accurate (TF32-level), so exactness is asserted against HF's pure-torch reference path
(``torch_chunk_gated_delta_rule.__wrapped__``) and against float64 ground truth; agreement with the FLA path is
asserted at a looser tolerance.
Run: python -m pytest tests/test_frozen.py -q  (add -s to see the measured errors).
"""

import contextlib
import copy

import pytest
import torch

from statetrace.frozen import (
    decoder_parts,
    effective_attention_maps,
    frozen_attention_forward,
    frozen_gated_rmsnorm,
    frozen_gdn_forward,
    frozen_model_forward,
    frozen_rmsnorm,
    gdn_effective_attention,
    gdn_effective_attention_reference,
    gdn_kernel_inputs,
)

M = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
MODEL = "Qwen/Qwen3.5-0.8B"
DEV = "cuda"
GDN_LAYERS = [0, 1, 10, 22]
ATTN_LAYERS = [3, 11, 23]
TS = [1, 7, 64, 300]
EXACT = 1e-5  # fp32 frozen vs fp32 HF-torch / fp64 truth (observed ~1e-6)
FLA_TOL = 5e-3  # fp32 frozen vs HF's default FLA path (observed ~1e-3)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the server GPU")


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


@contextlib.contextmanager
def hf_torch_reference():
    """Make HF's Qwen3.5 use its pure-torch gated-delta-rule instead of FLA's Triton kernel."""
    orig = M.torch_chunk_gated_delta_rule
    M.torch_chunk_gated_delta_rule = getattr(orig, "__wrapped__", orig)
    try:
        yield
    finally:
        M.torch_chunk_gated_delta_rule = orig


@pytest.fixture(scope="module")
def model():
    from transformers import AutoModelForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEV).eval().requires_grad_(False)
    yield m
    del m
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def text(model):
    return decoder_parts(model)[0]


@pytest.fixture(scope="module")
def mixer_inputs(text):
    """Real inputs (and HF kwargs) of every mixer for a 300-token random-token prompt, via HF forward."""
    torch.manual_seed(0)
    ids = torch.randint(0, 200000, (1, max(TS)), device=DEV)
    caps, hooks = {}, []
    for i, layer in enumerate(text.layers):
        mod = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
        hooks.append(mod.register_forward_pre_hook(
            (lambda i: lambda _m, a, kw: caps.__setitem__(i, (kw["hidden_states"].clone(), kw)))(i), with_kwargs=True))
    with torch.no_grad(), hf_torch_reference():
        text(ids)
    for h in hooks:
        h.remove()
    return caps


def _inputs(mixer_inputs, i, T, kind):
    x = mixer_inputs[i][0][:, :T]
    if kind == "random":
        g = torch.Generator(device=DEV).manual_seed(1000 * i + T)
        x = torch.randn(x.shape, device=DEV, generator=g) * x.std()
    return x.contiguous()


def _pe(text, x):
    pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
    return text.rotary_emb(x, pos)


# --------------------------------------------------------------------------------------------- (a) GDN == HF
@pytest.mark.parametrize("kind", ["real", "random"])
@pytest.mark.parametrize("T", TS)
@pytest.mark.parametrize("i", GDN_LAYERS)
def test_gdn_matches_hf(text, mixer_inputs, i, T, kind):
    layer = text.layers[i]
    x = _inputs(mixer_inputs, i, T, kind)
    with torch.no_grad():
        y_fla = layer.linear_attn(x)
        with hf_torch_reference():
            y_hf = layer.linear_attn(x)
        y = frozen_gdn_forward(layer, x)
        y64 = frozen_gdn_forward(copy.deepcopy(layer.linear_attn).double(), x.double())
    e_hf, e_64, e_fla, e_hf64 = rel(y, y_hf), rel(y, y64), rel(y, y_fla), rel(y_hf, y64)
    print(f"GDN L{i} T={T} {kind}: vs HF-torch {e_hf:.1e}  vs fp64 {e_64:.1e}  (HF-torch vs fp64 {e_hf64:.1e})  "
          f"vs HF-FLA {e_fla:.1e}")
    assert y.shape == y_hf.shape and y.dtype == y_hf.dtype
    assert e_hf < EXACT and e_64 < EXACT
    assert e_fla < FLA_TOL


def test_gdn_head_repetition_and_bf16(text):
    """num_v_heads = 2 * num_k_heads (larger Qwen3.5 sizes) on a randomly initialised GDN, plus a bf16 check."""
    cfg = copy.deepcopy(text.config)
    cfg.linear_num_key_heads, cfg.linear_num_value_heads = 4, 8
    cfg.linear_key_head_dim, cfg.linear_value_head_dim = 64, 96
    torch.manual_seed(0)
    gdn = M.Qwen3_5GatedDeltaNet(cfg, 0).to(DEV).float().eval().requires_grad_(False)
    x = torch.randn(2, 77, cfg.hidden_size, device=DEV)
    with torch.no_grad(), hf_torch_reference():
        y_hf = gdn(x)
    y, A = frozen_gdn_forward(gdn, x, return_pattern=True)
    y64 = frozen_gdn_forward(copy.deepcopy(gdn).double(), x.double())
    assert A.shape == (2, 8, 77, 77)
    print(f"GDN rep=2: vs HF-torch {rel(y, y_hf):.1e} vs fp64 {rel(y, y64):.1e}")
    assert rel(y, y_hf) < EXACT and rel(y, y64) < EXACT
    # bf16 model: dtype casts mirrored, so agreement is at bf16 rounding level
    gb = copy.deepcopy(gdn).to(torch.bfloat16)
    xb = x.to(torch.bfloat16)
    with torch.no_grad(), hf_torch_reference():
        yb_hf = gb(xb)
    yb = frozen_gdn_forward(gb, xb)
    print(f"GDN bf16: vs HF-torch {rel(yb, yb_hf):.1e}")
    assert yb.dtype == torch.bfloat16 and rel(yb, yb_hf) < 2e-2


# ------------------------------------------------------------------------------------- (b) exact linearity
def _check_linear(f, x0, d, tol, label):
    """f is the frozen map with constants frozen at x0.  Checks f(x0 + eps d) - f(x0) == eps J d (forward-mode),
    and u . FD == (J^T u) . d (reverse-mode VJP), for a small and a large eps."""
    y0, jd = torch.func.jvp(f, (x0,), (d,))
    xg = x0.clone().requires_grad_(True)
    u = torch.randn_like(y0)
    (vjp,) = torch.autograd.grad((f(xg) * u).sum(), xg)
    for eps in (1e-3, 1.0, 10.0):
        fd = f(x0 + eps * d) - y0
        e_fd = rel(fd, eps * jd)
        e_vjp = abs((u * fd).sum().item() - eps * (vjp * d).sum().item()) / abs(eps * (vjp * d).sum().item())
        print(f"{label} eps={eps:g}: |FD - eps*Jd|/|eps*Jd| {e_fd:.1e}  VJP {e_vjp:.1e}")
        assert e_fd < tol and e_vjp < tol
    return jd


@pytest.mark.parametrize("i", [0, 10])
def test_gdn_linearity(text, mixer_inputs, i):
    layer64 = copy.deepcopy(text.layers[i].linear_attn).double()
    x0 = _inputs(mixer_inputs, i, 64, "real").double()
    d = torch.randn_like(x0)
    f = lambda x: frozen_gdn_forward(layer64, x, linearize_at=x0)  # noqa: E731
    assert rel(f(x0), frozen_gdn_forward(layer64, x0)) < 1e-14
    jd = _check_linear(f, x0, d, 1e-9, f"GDN L{i} fp64")
    # constants are detached, so differentiating the default call (frozen at x) gives the same Jacobian
    _, jd_true = torch.func.jvp(lambda x: frozen_gdn_forward(layer64, x), (x0,), (d,))
    assert rel(jd, jd_true) < 1e-12  # frozen-at-x Jacobian == frozen-at-x0 Jacobian at x = x0
    # fp32: same check at fp32 tolerance
    layer = text.layers[i]
    x32 = x0.float()
    _check_linear(lambda x: frozen_gdn_forward(layer, x, linearize_at=x32), x32, d.float(), 2e-3, f"GDN L{i} fp32")


# ---------------------------------------------------------------------------- (c) A vs slow fp64 recurrence
@pytest.mark.parametrize("T", TS)
@pytest.mark.parametrize("i", [0, 10, 22])
def test_A_vs_recurrence(text, mixer_inputs, i, T):
    layer = text.layers[i]
    ki = gdn_kernel_inputs(layer, _inputs(mixer_inputs, i, T, "real"))
    A = gdn_effective_attention(ki["q"], ki["k"], ki["beta"], ki["g"])
    A_ref = gdn_effective_attention_reference(ki["q"], ki["k"], ki["beta"], ki["g"])
    e = ((A.double() - A_ref).abs().max() / A_ref.abs().max()).item()
    assert A.shape == (1, 16, T, T) and A.dtype == torch.float32
    assert torch.equal(A, A.tril())
    # o = A @ v against HF's own kernels (fp32): torch chunk, torch recurrent, FLA chunk
    v = ki["v"]
    o = torch.einsum("bhts,bshd->bthd", A, v.float())
    args, kw = (ki["q_raw"], ki["k_raw"], v), dict(g=ki["g"], beta=ki["beta"], use_qk_l2norm_in_kernel=True)
    o_chunk = M.torch_chunk_gated_delta_rule.__wrapped__(*args, **kw)[0]
    o_rec = M.torch_recurrent_gated_delta_rule.__wrapped__(*args, **kw)[0]
    o_fla = M.torch_chunk_gated_delta_rule(*args, **kw)[0]
    o64 = torch.einsum("bhts,bshd->bthd", A_ref, v.double())
    print(f"A L{i} T={T}: max|A-A_ref|/max|A_ref| {e:.1e}; o vs fp64 {rel(o, o64):.1e}, HF chunk vs fp64 "
          f"{rel(o_chunk, o64):.1e}, HF recurrent vs fp64 {rel(o_rec, o64):.1e}, FLA vs fp64 {rel(o_fla, o64):.1e}")
    assert e < 1e-6
    assert rel(o, o64) < 1e-6 and rel(o, o_chunk) < EXACT and rel(o, o_rec) < EXACT and rel(o, o_fla) < FLA_TOL


def test_A_random_extreme():
    """Random q/k/beta/g incl. very strong and very weak decay, B=2, normalisation flags, kernel-input form."""
    g_ = torch.Generator(device=DEV).manual_seed(0)
    B, T, H, D = 2, 150, 3, 32
    q = torch.randn(B, T, H, D, device=DEV, generator=g_)
    k = torch.randn(B, T, H, D, device=DEV, generator=g_)
    beta = torch.rand(B, T, H, device=DEV, generator=g_)
    g = -torch.exp(torch.randn(B, T, H, device=DEV, generator=g_) * 3)  # decays from ~1e-4 to ~1e4 per token
    A = gdn_effective_attention(q, k, beta, g, l2norm_qk=True, scale=D ** -0.5)
    A_ref = gdn_effective_attention_reference(q, k, beta, g, l2norm_qk=True, scale=D ** -0.5)
    assert ((A.double() - A_ref).abs().max() / A_ref.abs().max()).item() < 1e-6
    v = torch.randn(B, T, H, 40, device=DEV, generator=g_)
    o_hf = M.torch_recurrent_gated_delta_rule.__wrapped__(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)[0]
    assert rel(torch.einsum("bhts,bshd->bthd", A, v), o_hf) < EXACT
    # batch dedupe: identical rows -> computed once, same values
    A_rep = gdn_effective_attention(q[:1].expand(3, -1, -1, -1), k[:1].expand(3, -1, -1, -1),
                                    beta[:1].expand(3, -1, -1), g[:1].expand(3, -1, -1), l2norm_qk=True, scale=D ** -0.5)
    assert A_rep.shape == (3, H, T, T) and torch.equal(A_rep[2], A[0])


# --------------------------------------------------------------------------- (d) attention and RMSNorm
@pytest.mark.parametrize("T", TS)
@pytest.mark.parametrize("i", ATTN_LAYERS)
def test_attention_matches_hf(text, mixer_inputs, i, T):
    layer = text.layers[i]
    x = _inputs(mixer_inputs, i, T, "real")
    pe = _pe(text, x)
    kw = mixer_inputs[i][1]
    with torch.no_grad():
        y_hf = layer.self_attn(hidden_states=x, position_embeddings=pe, attention_mask=None)[0]  # sdpa, causal
        y, P = frozen_attention_forward(layer, x, pe, return_pattern=True)
        a64 = copy.deepcopy(layer.self_attn).double()
        y64 = frozen_attention_forward(a64, x.double(), tuple(t.double() for t in pe))
        # eager path with HF's own mask object from the model forward
        layer.self_attn.config._attn_implementation = "eager"
        try:
            mask = kw.get("attention_mask")
            mask = mask[..., :T, :T] if isinstance(mask, torch.Tensor) else None
            y_eager, P_eager = layer.self_attn(hidden_states=x, position_embeddings=pe, attention_mask=mask)
            if mask is None:  # eager with no mask is not causal; give it the explicit causal mask
                cm = torch.full((T, T), torch.finfo(x.dtype).min, device=DEV).triu(1)[None, None]
                y_eager, P_eager = layer.self_attn(hidden_states=x, position_embeddings=pe, attention_mask=cm)
        finally:
            layer.self_attn.config._attn_implementation = "sdpa"
    print(f"ATTN L{i} T={T}: vs HF-sdpa {rel(y, y_hf):.1e}  vs HF-eager {rel(y, y_eager):.1e}  vs fp64 {rel(y, y64):.1e}"
          f"  pattern vs eager {rel(P, P_eager):.1e}")
    assert rel(y, y_hf) < EXACT and rel(y, y64) < EXACT and rel(y, y_eager) < EXACT and rel(P, P_eager) < EXACT
    assert P.shape == (1, 8, T, T) and torch.equal(P, P.tril())
    assert torch.allclose(P.sum(-1), torch.ones(1, 8, T, device=DEV), atol=1e-5)


@pytest.mark.parametrize("i", [3, 23])
def test_attention_linearity(text, mixer_inputs, i):
    a64 = copy.deepcopy(text.layers[i].self_attn).double()
    x0 = _inputs(mixer_inputs, i, 64, "real").double()
    pe = tuple(t.double() for t in _pe(text, x0))
    d = torch.randn_like(x0)
    _check_linear(lambda x: frozen_attention_forward(a64, x, pe, linearize_at=x0), x0, d, 1e-9, f"ATTN L{i} fp64")


def test_rmsnorms(text, mixer_inputs):
    layer = text.layers[3]
    x = mixer_inputs[4][0] * 3.0 + 0.1  # any [1, T, 1024] tensor
    for name, norm, inp in [("input_layernorm", text.layers[0].input_layernorm, x),
                            ("post_attention_layernorm", text.layers[5].post_attention_layernorm, x),
                            ("final norm", text.norm, x),
                            ("q_norm", layer.self_attn.q_norm, x.view(1, x.shape[1], 4, 256))]:
        with torch.no_grad():
            e = rel(frozen_rmsnorm(norm, inp), norm(inp))
        print(f"RMSNorm {name}: vs HF {e:.1e}")
        assert e < 1e-6
        n64 = copy.deepcopy(norm).double()
        x0 = inp.double()
        _check_linear(lambda z: frozen_rmsnorm(n64, z, linearize_at=x0), x0, torch.randn_like(x0), 1e-10, name)
    # gated norm of the GDN output
    gn = text.layers[0].linear_attn.norm
    core, z = torch.randn(1, 30, 16, 128, device=DEV), torch.randn(1, 30, 16, 128, device=DEV)
    with torch.no_grad():
        e = rel(frozen_gated_rmsnorm(gn, core, z), gn(core.reshape(-1, 128), z.reshape(-1, 128)).view_as(core))
    assert e < 1e-6
    gn64, c0, z0 = copy.deepcopy(gn).double(), core.double(), z.double()
    _check_linear(lambda c: frozen_gated_rmsnorm(gn64, c, z0, linearize_at=c0), c0, torch.randn_like(c0), 1e-10, "gated")


# ------------------------------------------------------------------------------------------ (e) end to end
@pytest.mark.parametrize("T", [7, 64])
def test_end_to_end_logits(model, T):
    torch.manual_seed(T)
    ids = torch.randint(0, 200000, (1, T), device=DEV)
    with torch.no_grad():
        out = frozen_model_forward(model, ids)
        with hf_torch_reference():
            ref = model(ids).logits
        ref_fla = model(ids).logits
    e, e_fla = rel(out.logits, ref), rel(out.logits, ref_fla)
    print(f"E2E T={T}: frozen vs HF-torch {e:.1e}  vs HF-FLA {e_fla:.1e}  (argmax agree "
          f"{(out.logits.argmax(-1) == ref.argmax(-1)).float().mean().item():.3f})")
    assert e < 1e-4
    assert e_fla < 2e-2


def test_end_to_end_prompt_and_maps(model):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = tok("Fact: the capital of the state containing Dallas is", return_tensors="pt").input_ids.to(DEV)
    with torch.no_grad():
        out = frozen_model_forward(model, ids)
        with hf_torch_reference():
            ref = model(ids).logits
    assert rel(out.logits, ref) < 1e-4
    assert out.logits[0, -1].topk(5).indices.tolist() == ref[0, -1].topk(5).indices.tolist()
    maps = effective_attention_maps(model, ids)
    T = ids.shape[1]
    assert sorted(maps) == list(range(24))
    for i, P in maps.items():
        assert P.shape == ((1, 8, T, T) if i % 4 == 3 else (1, 16, T, T))
        assert torch.equal(P, P.tril())
    # batched copies (attribution use) give identical outputs and share A
    with torch.no_grad():
        out3 = frozen_model_forward(model, ids.expand(3, -1), return_patterns=True)
    assert rel(out3.logits[2:], out.logits) < 1e-6
    assert out3.patterns[0].stride(0) == 0
    # backward through the frozen model works and only reaches the embeddings linearly through values
    emb = decoder_parts(model)[0].embed_tokens(ids).detach().requires_grad_(True)
    logit = frozen_model_forward(model, inputs_embeds=emb).logits[0, -1].max()
    (g,) = torch.autograd.grad(logit, emb)
    assert torch.isfinite(g).all() and g.abs().sum() > 0
