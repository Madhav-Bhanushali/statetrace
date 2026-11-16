"""Tests for statetrace.transcoders (contributor B).

Fast tests use tiny synthetic transcoders.  The integration tests at the bottom use mwhanna's Qwen3-0.6B PLTs and
Qwen/Qwen3-0.6B from the local HF cache only (never download) and are skipped when those files are absent.
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F
import yaml
from safetensors import safe_open
from safetensors.torch import save_file

from statetrace.transcoders import (
    JumpReLU,
    PerLayerTranscoder,
    SingleLayerTranscoder,
    TopK,
    TranscoderSet,
    fold_normalization,
    load_transcoder,
    load_transcoder_set,
    save_transcoder_set,
)

D, NF = 16, 64
CPU = torch.device("cpu")


def _random_transcoder(layer: int, activation: str = "jumprelu", skip: bool = False, dtype=torch.float32):
    g = torch.Generator().manual_seed(1000 + layer)
    t = PerLayerTranscoder(D, NF, activation, layer, skip_connection=skip, device=CPU, dtype=dtype,
                           k=8 if activation == "topk" else None)
    with torch.no_grad():
        t.W_enc.copy_(torch.randn(NF, D, generator=g) / D**0.5)
        t.W_dec.copy_(torch.randn(NF, D, generator=g) / D**0.5)
        t.b_enc.copy_(torch.randn(NF, generator=g) * 0.1)
        t.b_dec.copy_(torch.randn(D, generator=g) * 0.1)
        if skip:
            t.W_skip.copy_(torch.randn(D, D, generator=g) * 0.05)
        if activation == "jumprelu":
            t.activation_function.threshold.copy_(torch.rand(NF, generator=g) * 0.5)
    return t


def _x(n=12, seed=0, dtype=torch.float32):
    return torch.randn(n, D, generator=torch.Generator().manual_seed(seed)).to(dtype)


# ---------------------------------------------------------------------------------------------- unit tests
def test_names_shapes_match_circuit_tracer():
    t = _random_transcoder(0)
    sd = t.state_dict()
    assert set(sd) == {"W_enc", "W_dec", "b_enc", "b_dec", "activation_function.threshold"}
    assert sd["W_enc"].shape == (NF, D) and sd["W_dec"].shape == (NF, D)
    assert sd["b_enc"].shape == (NF,) and sd["b_dec"].shape == (D,)
    assert sd["activation_function.threshold"].shape == (NF,)
    assert t.W_skip is None and t.activation == "jumprelu"
    assert set(_random_transcoder(0, "relu").state_dict()) == {"W_enc", "W_dec", "b_enc", "b_dec"}
    assert "W_skip" in _random_transcoder(0, skip=True).state_dict()
    assert SingleLayerTranscoder is PerLayerTranscoder
    # circuit-tracer positional order: d_model, d_transcoder, activation_function, layer_idx, skip_connection, ...
    t2 = PerLayerTranscoder(D, NF, F.relu, 3, True, None, False, False, CPU, torch.float32)
    assert t2.layer_idx == 3 and t2.W_skip is not None and t2.activation == "relu"


@pytest.mark.parametrize("activation", ["jumprelu", "relu", "topk"])
@pytest.mark.parametrize("skip", [False, True])
def test_forward_math(activation, skip):
    t = _random_transcoder(1, activation, skip)
    x = _x()
    pre = x @ t.W_enc.T + t.b_enc
    if activation == "jumprelu":
        acts = pre * (pre > t.activation_function.threshold)
    elif activation == "relu":
        acts = pre.clamp(min=0)
    else:
        idx = pre.topk(8, dim=-1).indices
        acts = torch.zeros_like(pre).scatter(-1, idx, pre.gather(-1, idx))
    y = acts @ t.W_dec + t.b_dec + (x @ t.W_skip.T if skip else 0)
    torch.testing.assert_close(t.encode(x), acts)
    torch.testing.assert_close(t.encode(x, apply_activation_function=False), pre)
    torch.testing.assert_close(t(x), y)
    torch.testing.assert_close(t.decode(t.encode(x), x), y)


def test_jumprelu_threshold_gradient():
    act = JumpReLU(torch.full((4,), 0.5), bandwidth=0.2)
    x = torch.tensor([[0.45, 0.55, 2.0, -1.0]], requires_grad=True)
    act(x).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[0.0, 1.0, 1.0, 0.0]]))
    # STE: d/dthr = -(thr/bw) * rect((x-thr)/bw)  -> nonzero only within +-bw/2 of the threshold
    torch.testing.assert_close(act.threshold.grad, torch.tensor([-2.5, -2.5, 0.0, 0.0]))


def test_sparse_paths_match_dense():
    t = _random_transcoder(2, skip=True)
    x = _x(10)
    sparse, enc = t.encode_sparse(x, zero_positions=slice(0, 1))
    dense = t.encode(x)
    dense[0] = 0
    torch.testing.assert_close(sparse.to_dense(), dense)
    _, feat = sparse.indices()
    torch.testing.assert_close(enc, t.W_enc[feat])
    recon, scaled = t.decode_sparse(sparse, x)
    torch.testing.assert_close(recon, t.decode(dense, x))
    torch.testing.assert_close(scaled, t.W_dec[feat] * sparse.values()[:, None])


def test_save_load_roundtrip(tmp_path):
    ts = TranscoderSet({i: _random_transcoder(i) for i in range(3)}, scan_name="unit")
    out = save_transcoder_set(ts, tmp_path / "set", model_name="Qwen/Qwen3.5-0.8B", extra_config={"note": "x"})
    files = sorted(os.listdir(out))
    assert files == ["config.yaml", "layer_0.safetensors", "layer_1.safetensors", "layer_2.safetensors"]
    cfg = yaml.safe_load(open(os.path.join(out, "config.yaml")))
    assert cfg["model_name"] == "Qwen/Qwen3.5-0.8B" and cfg["model_kind"] == "transcoder_set"
    assert cfg["feature_input_hook"] == "mlp.hook_in" and cfg["feature_output_hook"] == "mlp.hook_out"
    assert "activation" not in cfg and cfg["note"] == "x"  # JumpReLU is inferred from the threshold key
    with safe_open(os.path.join(out, "layer_1.safetensors"), "pt") as f:
        assert set(f.keys()) == {"W_enc", "W_dec", "b_enc", "b_dec", "activation_function.threshold"}
        assert f.get_tensor("W_enc").shape == (NF, D) and f.get_tensor("W_enc").dtype == torch.float32

    x = _x(7)
    for lazy_enc, lazy_dec in [(False, False), (False, True), (True, True)]:
        loaded = load_transcoder_set(out, device=CPU, dtype=torch.float32, lazy_encoder=lazy_enc, lazy_decoder=lazy_dec)
        assert len(loaded) == 3 and loaded.n_layers == 3 and loaded.d_transcoder == NF
        assert loaded.feature_input_hook == "mlp.hook_in" and loaded.config["model_name"] == "Qwen/Qwen3.5-0.8B"
        for i in range(3):
            assert isinstance(loaded[i].activation_function, JumpReLU)
            assert ("W_enc" in dict(loaded[i].named_parameters())) == (not lazy_enc)
            torch.testing.assert_close(loaded[i](x), ts[i](x))
            torch.testing.assert_close(loaded[i]._get_decoder_vectors(torch.tensor([5, 1, 5])), ts[i].W_dec[[5, 1, 5]])
    # bf16 save + dtype conversion at load
    out16 = save_transcoder_set(ts, tmp_path / "set16", dtype=torch.bfloat16)
    l16 = load_transcoder_set(out16, device=CPU, dtype=torch.float32, lazy_decoder=False)
    assert l16[0].W_dec.dtype == torch.float32
    torch.testing.assert_close(l16[0].W_dec, ts[0].W_dec.bfloat16().float())


def test_dict_input_and_dictlike_api(tmp_path):
    ts = TranscoderSet({i: _random_transcoder(i, "relu") for i in range(2)})
    ts.to_safetensors(tmp_path)
    loaded = load_transcoder_set({i: str(tmp_path / f"layer_{i}.safetensors") for i in range(2)}, device=CPU)
    assert list(loaded.keys()) == [0, 1] and [i for i, _ in loaded.items()] == [0, 1]
    assert 1 in loaded and 2 not in loaded and loaded.get(5) is None
    assert [t.layer_idx for t in loaded] == [0, 1]
    assert loaded[1].activation == "relu" and loaded.feature_output_hook == "mlp.hook_out"
    with pytest.raises(AssertionError):
        TranscoderSet({0: _random_transcoder(0), 2: _random_transcoder(2)})


def test_topk_config_roundtrip(tmp_path):
    ts = TranscoderSet({i: _random_transcoder(i, "topk") for i in range(2)})
    out = save_transcoder_set(ts, tmp_path / "tk")
    cfg = yaml.safe_load(open(os.path.join(out, "config.yaml")))
    assert cfg["activation"] == "topk" and cfg["k"] == 8
    with safe_open(os.path.join(out, "layer_0.safetensors"), "pt") as f:
        assert "k" not in f.keys()
    loaded = load_transcoder_set(out, device=CPU)
    assert isinstance(loaded[0].activation_function, TopK) and loaded[0].activation_function.k == 8
    torch.testing.assert_close(loaded[1](_x()), ts[1](_x()))


def test_mwhanna_style_files(tmp_path):
    """bf16 files with exactly the keys of mwhanna/qwen3-0.6b-transcoders-lowl0 (no threshold -> ReLU)."""
    ref = {}
    for i in range(2):
        g = torch.Generator().manual_seed(i)
        tensors = {
            "W_dec": torch.randn(NF, D, generator=g).bfloat16(),
            "W_enc": torch.randn(NF, D, generator=g).bfloat16(),
            "b_dec": torch.randn(D, generator=g).bfloat16(),
            "b_enc": torch.randn(NF, generator=g).bfloat16(),
        }
        save_file(tensors, str(tmp_path / f"layer_{i}.safetensors"))
        ref[i] = {k: v.float() for k, v in tensors.items()}
    (tmp_path / "config.yaml").write_text(
        'model_name: "Qwen/Qwen3-0.6B"\nmodel_kind: "transcoder_set"\n'
        'feature_input_hook: "mlp.hook_in"\nfeature_output_hook: "mlp.hook_out"\n'
    )
    ts = load_transcoder_set(str(tmp_path), device=CPU, dtype=torch.float32)
    assert ts.feature_input_hook == "mlp.hook_in" and ts.feature_output_hook == "mlp.hook_out"
    x = _x(5)
    for i in range(2):
        assert ts[i].activation == "relu" and ts[i].lazy_decoder and not ts[i].lazy_encoder
        r = ref[i]
        y = torch.relu(x @ r["W_enc"].T + r["b_enc"]) @ r["W_dec"] + r["b_dec"]
        torch.testing.assert_close(ts[i](x), y, rtol=1e-5, atol=1e-5)
    single = load_transcoder(str(tmp_path / "layer_1.safetensors"), 1, device=CPU, lazy_encoder=False, lazy_decoder=False)
    assert single.W_dec.dtype == torch.float32 and single.layer_idx == 1


def test_compute_attribution_components():
    ts = TranscoderSet({i: _random_transcoder(i) for i in range(3)})
    mlp_in = torch.randn(3, 9, D)
    comp = ts.compute_attribution_components(mlp_in)
    am = comp["activation_matrix"]
    assert am.shape == (3, 9, NF) and am.is_sparse
    for layer in range(3):
        acts = ts[layer].encode(mlp_in[layer])
        acts[0] = 0
        torch.testing.assert_close(am.to_dense()[layer], acts)
        torch.testing.assert_close(comp["reconstruction"][layer], ts[layer].decode(acts))
    nnz = am._nnz()
    assert comp["encoder_vecs"].shape == (nnz, D) and comp["decoder_vecs"].shape == (nnz, D)
    assert comp["decoder_locations"].shape == (2, nnz)
    pos, layer_idx, feat, scaled, _ = ts.select_decoder_vectors(am)
    torch.testing.assert_close(scaled, comp["decoder_vecs"])


@pytest.mark.parametrize("scale_activations", [True, False])
def test_fold_normalization(scale_activations):
    g = torch.Generator().manual_seed(7)
    W_enc, W_dec = torch.randn(NF, D, generator=g), torch.randn(NF, D, generator=g)
    W_dec = W_dec / W_dec.norm(dim=1, keepdim=True)
    b_enc, b_dec = torch.randn(NF, generator=g), torch.randn(D, generator=g)
    mu, s_in, s_out, thr = torch.randn(D, generator=g) * 3, 2.7, 0.35, 0.8
    t = fold_normalization(W_enc, b_enc, W_dec, b_dec, in_mean=mu, in_scale=s_in, out_scale=s_out,
                           threshold=thr, scale_activations=scale_activations)
    x = torch.randn(20, D, generator=g) * 3 + 1
    pre_n = ((x - mu) / s_in) @ W_enc.T + b_enc
    acts_n = pre_n * (pre_n > thr)
    y = s_out * (acts_n @ W_dec + b_dec)
    torch.testing.assert_close(t(x), y, rtol=1e-5, atol=1e-5)
    c = s_out if scale_activations else 1.0
    torch.testing.assert_close(t.encode(x), c * acts_n, rtol=1e-5, atol=1e-5)
    if scale_activations:
        torch.testing.assert_close(t.W_dec.norm(dim=1), torch.ones(NF))


# ---------------------------------------------------------------------------------------- integration tests
MWHANNA = "mwhanna/qwen3-0.6b-transcoders-lowl0"


def _cached_mwhanna():
    try:
        from huggingface_hub import snapshot_download

        root = snapshot_download(MWHANNA, allow_patterns=["*.safetensors", "config.yaml"], local_files_only=True)
    except Exception:
        return None
    ok = all(os.path.exists(os.path.join(root, f"layer_{i}.safetensors")) for i in range(28))
    return root if ok else None


@pytest.mark.skipif(_cached_mwhanna() is None, reason="mwhanna Qwen3-0.6B transcoders not in the local HF cache")
def test_load_mwhanna_from_cache():
    ts = load_transcoder_set(MWHANNA, device=CPU, dtype=torch.bfloat16, lazy_encoder=True, lazy_decoder=True,
                             local_files_only=True)
    assert ts.n_layers == 28 and ts.d_transcoder == 163840 and ts.d_model == 1024
    assert ts.feature_input_hook == "mlp.hook_in" and ts.feature_output_hook == "mlp.hook_out"
    assert ts.config["model_name"] == "Qwen/Qwen3-0.6B" and ts.scan_name == MWHANNA
    assert all(t.activation == "relu" for t in ts)
    t = ts[5]
    assert "W_enc" not in dict(t.named_parameters()) and t.W_enc.shape == (163840, 1024)
    with safe_open(t.transcoder_path, "pt") as f:
        w = f.get_slice("W_dec")[torch.tensor([3, 100000])]
    torch.testing.assert_close(t._get_decoder_vectors(torch.tensor([3, 100000])), w)


@pytest.mark.skipif(_cached_mwhanna() is None, reason="mwhanna Qwen3-0.6B transcoders not in the local HF cache")
def test_mwhanna_reconstructs_qwen3_mlp():
    """Checks the hook convention on the real model: mlp.hook_in = post_attention_layernorm output, mlp.hook_out =
    mlp output.  With the right hooks the PLT reconstructs the MLP output well and fires sparsely."""
    transformers = pytest.importorskip("transformers")
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32,
                                                                  local_files_only=True)
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"Qwen3-0.6B not cached: {e}")
    layers = [0, 13, 27]
    ts = load_transcoder_set(MWHANNA, device=CPU, dtype=torch.float32, lazy_encoder=True, lazy_decoder=True,
                             local_files_only=True)
    cap = {}
    hooks = []
    for li in layers:
        layer = model.model.layers[li]
        hooks.append(layer.post_attention_layernorm.register_forward_hook(
            lambda m, i, o, li=li: cap.update({("in", li): o.detach(), ("resid", li): i[0].detach()})))
        hooks.append(layer.mlp.register_forward_hook(lambda m, i, o, li=li: cap.__setitem__(("out", li), o.detach())))
    text = ("The Eiffel Tower is located in Paris, the capital of France. It was completed in 1889 and "
            "remains one of the most visited monuments in the world, attracting millions of tourists every year.")
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        model(ids)
        for h in hooks:
            h.remove()
        for li in layers:
            x, y = cap[("in", li)][0, 1:], cap[("out", li)][0, 1:]  # drop position 0 (attention sink)
            acts = ts[li].encode(x)
            y_hat = ts[li].decode(acts)
            fvu = ((y - y_hat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()
            l0 = (acts > 0).float().sum(-1).mean()
            print(f"layer {li}: FVU {fvu:.3f}  L0 {l0:.1f}")
            # mwhanna's "lowl0" PLTs are lossy (FVU ~0.2-0.7 at L0 ~5-20); a wrong hook gives FVU >> 1
            assert fvu < 0.9, (li, float(fvu))
            assert 1 <= l0 < 200, (li, float(l0))
            r = cap[("resid", li)][0, 1:]  # resid_mid = input of post_attention_layernorm: must be far worse
            yr = ts[li](r)
            assert ((y - yr) ** 2).sum() / ((y - y.mean(0)) ** 2).sum() > 5 * fvu
