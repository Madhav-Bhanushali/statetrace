"""Tests for the attribution engine (package C): replacement model, attribution, graph export.

Models: Qwen/Qwen3-0.6B + mwhanna/qwen3-0.6b-transcoders-lowl0 (from the HF cache), and Qwen/Qwen3.5-0.8B with
random toy JumpReLU transcoders with skip connections (tests/_toy_transcoders.py).  GPU only; one model in memory
at a time.  Numbers are appended to runs/statetrace_c/test_report.json.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import time
import urllib.request

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

Q3, Q35 = "Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-0.8B"
MODELS = [Q3, Q35]
PROMPT = {Q3: "Fact: the capital of France is", Q35: "The author of Romeo and Juliet is William"}
TINY = {Q3: "The opposite of hot is", Q35: "Water is made of hydrogen and"}
REF_DIR = "runs/reference/qwen3-0.6b"
REPORT = "runs/statetrace_c/test_report.json"
LONG_TEXT = ("In the early morning light the old fisherman pushed his small wooden boat into the calm grey water, "
             "checked his nets twice, and rowed slowly toward the distant rocks where the gulls were already circling")

_cache: dict = {}


def report(key, value):
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    d = json.load(open(REPORT)) if os.path.exists(REPORT) else {}
    d[key] = value
    json.dump(d, open(REPORT, "w"), indent=1, default=float)
    print(key, value)


def get_model(name):
    """Load ``name`` (evicting the other model) -> ReplacementModel."""
    if name in _cache:
        return _cache[name]
    _cache.clear()
    torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from statetrace.replacement import ReplacementModel

    if name == Q3:
        rm = ReplacementModel.from_pretrained(Q3, "mwhanna/qwen3-0.6b-transcoders-lowl0", dtype=torch.float32)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from _toy_transcoders import make_toy_transcoders

        m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation="eager").cuda()
        tok = AutoTokenizer.from_pretrained(name)
        rm = ReplacementModel(m, tok, make_toy_transcoders(m, tok), model_name=name)
    _cache[name] = rm
    return rm


def short(name):
    return name.split("/")[-1]


# --------------------------------------------------------------------------------------------- frozen forward
@pytest.mark.parametrize("name", MODELS)
def test_frozen_forward_reproduces_model(name):
    rm = get_model(name)
    ctx = rm.setup_attribution(rm.ensure_tokenized(PROMPT[name]))
    errs = rm.check_frozen_forward(ctx)
    report(f"{short(name)}/frozen_forward_rel_err", errs)
    assert errs["mlp_in"] < 1e-4 and errs["final"] < 1e-4


@pytest.mark.parametrize("name", [Q35])
def test_provisional_backend_matches_statetrace_frozen(name):
    """Our provisional frozen maps and contributor A's statetrace.frozen give the same graph."""
    from statetrace.attribution import attribute
    from statetrace.replacement import ReplacementModel

    rm = get_model(name)
    g1 = attribute(TINY[name], rm)
    rm2 = ReplacementModel(rm.model, rm.tokenizer, rm.transcoders, model_name=name, frozen="provisional")
    g2 = attribute(TINY[name], rm2)
    rel = ((g1.adjacency_matrix - g2.adjacency_matrix).norm() / g1.adjacency_matrix.norm()).item()
    report(f"{short(name)}/backend_agreement_rel_err", rel)
    assert rm.backend.name == "statetrace.frozen" and rel < 1e-4


# --------------------------------------------------------------------------------------------- completeness
@pytest.mark.parametrize("name", MODELS)
def test_completeness(name):
    """Every node's incoming edges + bias terms reproduce its pre-activation / demeaned logit."""
    from statetrace.attribution import attribute

    rm = get_model(name)
    g, ex = attribute(PROMPT[name], rm, return_extras=True)
    A = g.adjacency_matrix.double()
    nf, nl = g.n_features, g.n_logits
    d_f = A[:nf].sum(1) + ex["feature_bias"] - ex["feature_target"]
    scale_f = A[:nf].abs().sum(1) + ex["feature_bias"].abs()
    d_l = A[-nl:].sum(1) + ex["logit_bias"] - ex["logit_target"]
    big = ex["feature_target"].abs() > 0.1 * ex["feature_target"].abs().median()
    res = {
        "n_features": nf,
        "feature_max_rel_err(|t|>0.1*median)": (d_f.abs() / ex["feature_target"].abs())[big].max().item(),
        "feature_median_rel_err": (d_f.abs() / ex["feature_target"].abs()).median().item(),
        "feature_max_err_over_abs_terms": (d_f.abs() / scale_f).max().item(),
        "logit_max_rel_err": (d_l.abs() / ex["logit_target"].abs()).max().item(),
    }
    report(f"{short(name)}/completeness", res)
    assert res["feature_max_rel_err(|t|>0.1*median)"] < 1e-3
    assert res["feature_max_err_over_abs_terms"] < 1e-4
    assert res["logit_max_rel_err"] < 1e-3


# --------------------------------------------------------------------------------------------- naive per-edge
@pytest.mark.parametrize("name", MODELS)
def test_matches_naive_per_edge_autograd(name):
    """Batched rows == one scalar backward per target, contracted one source at a time."""
    from statetrace.attribution import attribute

    rm = get_model(name)
    g, ex = attribute(TINY[name], rm, return_extras=True)
    ctx = ex["ctx"]
    lg = rm.build_linear_graph(ctx, 1)
    nf, L, T = g.n_features, rm.n_layers, ctx.n_pos
    fl, fp = ctx.feat_layers.tolist(), ctx.feat_pos.tolist()
    torch.manual_seed(0)
    rows = torch.randperm(nf)[:24].tolist() + [g.adjacency_matrix.shape[0] - g.n_logits]  # 24 features + top logit
    worst = 0.0
    for r in rows:
        if r < nf:
            node = int(g.selected_features[r])
            l, p, vec = fl[node], fp[node], ctx.encoder_vecs[node]
        else:
            l, p = L, T - 1
            u = rm.unembed_weight
            vec = u[g.logit_targets[0].vocab_idx] - u.mean(0)
        target = (lg.reads[l][0, p] * vec).sum()
        grads = torch.autograd.grad(target, [lg.embed] + lg.writes, retain_graph=True, allow_unused=True)
        naive = torch.zeros(g.adjacency_matrix.shape[1], dtype=torch.float64)
        for j, s in enumerate(g.selected_features.tolist()):  # one edge at a time
            gw = grads[1 + fl[s]]
            if gw is not None:
                naive[j] = (gw[0, fp[s]].double() * ctx.decoder_vecs[s].double()).sum()
        for ll in range(L):
            gw = grads[1 + ll]
            for pp in range(T):
                if gw is not None:
                    naive[nf + ll * T + pp] = (gw[0, pp].double() * ctx.error_vectors[ll, pp].double()).sum()
        for pp in range(T):
            naive[nf + L * T + pp] = (grads[0][0, pp].double() * ctx.token_vectors[pp].double()).sum()
        ours = g.adjacency_matrix[r].double()
        worst = max(worst, ((ours - naive).abs().max() / naive.abs().max()).item())
    report(f"{short(name)}/naive_per_edge_max_rel_err", worst)
    assert worst < 1e-5


# --------------------------------------------------------------------------------------------- determinism
@pytest.mark.parametrize("name", MODELS)
def test_determinism(name):
    from statetrace.attribution import attribute

    rm = get_model(name)
    kw = dict(batch_size=64, max_feature_nodes=1024)
    g1, g2 = attribute(PROMPT[name], rm, **kw), attribute(PROMPT[name], rm, **kw)
    same = torch.equal(g1.adjacency_matrix, g2.adjacency_matrix) and torch.equal(g1.selected_features,
                                                                                    g2.selected_features)
    report(f"{short(name)}/deterministic_bitwise", same)
    assert same


# --------------------------------------------------------------------------------------------- memory / time
def _prompt_of_len(rm, n_tokens):
    ids = rm.tokenizer(LONG_TEXT, add_special_tokens=False).input_ids[: n_tokens - 1]
    return rm.ensure_tokenized(ids)


@pytest.mark.parametrize("name", MODELS)
def test_memory_and_time(name):
    from statetrace.attribution import attribute

    rm = get_model(name)
    out = {}
    for n in (20, 32):
        toks = _prompt_of_len(rm, n)
        assert len(toks) == n
        attribute(toks, rm, max_feature_nodes=256)  # warm-up (kernels, file cache)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        g, ex = attribute(toks, rm, batch_size=64, max_feature_nodes=4096, return_extras=True)
        torch.cuda.synchronize()
        out[n] = {"seconds": round(time.time() - t, 2), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                  "n_active": len(g.active_features), "n_selected": g.n_features,
                  "phases": {k: round(v, 2) for k, v in ex["timing"].items()}}
    report(f"{short(name)}/memory_time", out)
    assert out[32]["peak_gb"] <= 8.0


# --------------------------------------------------------------------------------------------- interventions
@pytest.mark.parametrize("name", MODELS)
def test_total_effect_matches_frozen_intervention(name):
    """Scale a feature by (1-eps) in the frozen replacement model (all features respond via their activation
    function): change of the demeaned top logit == eps * total effect a (I + N + N^2 + ...), N = A / act_target."""
    from statetrace.attribution import attribute
    from statetrace.graph import total_effects

    rm = get_model(name)
    eps = 1e-3
    g, ex = attribute(PROMPT[name], rm, return_extras=True)  # all features -> exact total effects
    ctx = ex["ctx"]
    nf = g.n_features
    tot = total_effects(g)[:nf]
    lpf = g.active_features[g.selected_features]
    # ~20 features spread over layers: the strongest-total-effect feature of each layer, then fill by |total|
    chosen = []
    for l in range(rm.n_layers):
        idx = (lpf[:, 0] == l).nonzero().flatten()
        if len(idx):
            chosen.append(int(idx[tot[idx].abs().argmax()]))
    chosen = sorted(chosen, key=lambda i: -abs(float(tot[i])))[:20]
    sets = [[(*lpf[i].tolist(), (1 - eps) * float(g.selected_activations[i]))] for i in chosen]
    res = rm.intervene(None, sets, ctx=ctx, response="all", return_activations=True)
    tgt = g.logit_targets[0].vocab_idx
    measured = -(res.delta_logits[:, tgt] - res.delta_logits.mean(1)).double().cpu()
    predicted = eps * tot[chosen]
    # JumpReLU threshold crossings make the replacement model discontinuous: first-order theory does not apply
    am = ctx.activation_matrix.to_dense()
    crossed = torch.zeros(len(sets), dtype=torch.bool)
    for l, da in enumerate(res.delta_activations):
        da = da.to_dense()
        on0, on1 = am[l][None] != 0, (am[l][None] + da) != 0
        thr = getattr(rm.transcoders[l].activation_function, "threshold", None)
        if thr is not None and float(thr.detach().abs().max()) > 0:
            crossed |= (on0 != on1).flatten(1).any(1).cpu()
    keep = ~crossed
    rel = ((measured - predicted).abs() / predicted.abs())
    out = {"n": len(sets), "n_threshold_crossing_excluded": int(crossed.sum()),
           "layers": sorted({int(lpf[i, 0]) for i in chosen}),
           "max_rel_err": rel[keep].max().item(), "median_rel_err": rel[keep].median().item(),
           "abs_total_effect_range": [predicted[keep].abs().min().item() / eps, predicted[keep].abs().max().item() / eps]}
    report(f"{short(name)}/intervention_vs_total_effect", out)
    assert keep.sum() >= 15
    assert out["max_rel_err"] < 1e-2


@pytest.mark.parametrize("name", [Q3])
def test_intervention_direct_effect_none_response(name):
    """response='none' (nothing responds): delta of the demeaned logit == -eps * direct edge A[logit, s]."""
    from statetrace.attribution import attribute

    rm = get_model(name)
    g, ex = attribute(TINY[name], rm, return_extras=True)
    nf, eps = g.n_features, 1e-3
    row = g.adjacency_matrix[-g.n_logits].double()[:nf]
    chosen = row.abs().argsort(descending=True)[:10].tolist()
    lpf = g.active_features[g.selected_features]
    sets = [[(*lpf[i].tolist(), (1 - eps) * float(g.selected_activations[i]))] for i in chosen]
    res = rm.intervene(None, sets, ctx=ex["ctx"], response="none")
    tgt = g.logit_targets[0].vocab_idx
    measured = -(res.delta_logits[:, tgt] - res.delta_logits.mean(1)).double().cpu()
    rel = ((measured - eps * row[chosen]).abs() / (eps * row[chosen]).abs()).max().item()
    report(f"{short(name)}/intervention_direct_max_rel_err", rel)
    assert rel < 1e-3


# --------------------------------------------------------------------------------------------- reference
@pytest.mark.skipif(not os.path.exists(f"{REF_DIR}/summary.json"), reason="no circuit-tracer reference graphs")
def test_agreement_with_circuit_tracer():
    """Same settings as experiments/run_reference.py; adjacency on shared nodes must correlate r > 0.99."""
    from statetrace.attribution import attribute
    from statetrace.graph import Graph, compare_graphs

    rm = get_model(Q3)
    summary = json.load(open(f"{REF_DIR}/summary.json"))
    out = {}
    for p in summary["graphs"]:
        ref = Graph.from_pt(f"{REF_DIR}/{p['slug']}.pt")
        t = time.time()
        g = attribute(p["prompt"], rm, max_n_logits=10, desired_logit_prob=0.95, batch_size=64, max_feature_nodes=4096)
        c = compare_graphs(g, ref)
        c["seconds"] = round(time.time() - t, 2)
        out[p["slug"]] = c
        print(p["slug"], {k: c[k] for k in ("pearson_r", "rel_l2_err", "selected_jaccard", "n_edges_compared")})
    report("Qwen3-0.6B/circuit_tracer_agreement", out)
    assert all(c["pearson_r"] > 0.99 and c["logits_equal"] for c in out.values())


@pytest.mark.skipif(not os.path.exists(f"{REF_DIR}/factual.json"), reason="no circuit-tracer reference graphs")
def test_export_matches_circuit_tracer_json(tmp_path):
    """Our create_graph_files on circuit-tracer's own graph reproduces its pruned JSON (same nodes and links)."""
    from statetrace.graph import Graph, create_graph_files

    ref = Graph.from_pt(f"{REF_DIR}/factual.pt")
    create_graph_files(ref, "factual", str(tmp_path), node_threshold=0.8, edge_threshold=0.98,
                       tokenizer=get_model(Q3).tokenizer)
    ours, theirs = json.load(open(tmp_path / "factual.json")), json.load(open(f"{REF_DIR}/factual.json"))
    assert ours["metadata"] == theirs["metadata"]
    assert [n["node_id"] for n in ours["nodes"]] == [n["node_id"] for n in theirs["nodes"]]
    assert set(ours["nodes"][0]) == set(theirs["nodes"][0])
    lo = {(e["source"], e["target"]): e["weight"] for e in ours["links"]}
    lt = {(e["source"], e["target"]): e["weight"] for e in theirs["links"]}
    assert lo.keys() == lt.keys() and max(abs(lo[k] - lt[k]) for k in lo) < 1e-6
    report("export_matches_circuit_tracer_json", {"nodes": len(ours["nodes"]), "links": len(ours["links"])})


# --------------------------------------------------------------------------------------------- scores / export / serve
@pytest.mark.parametrize("name", MODELS)
def test_scores_export_and_serve(name, tmp_path):
    from statetrace.attribution import attribute
    from statetrace.graph import Graph, compute_graph_scores, create_graph_files, prune_graph, serve

    rm = get_model(name)
    g = attribute(PROMPT[name], rm, max_feature_nodes=2048)
    rep, comp = compute_graph_scores(g)
    assert 0 <= rep <= 1 and 0 <= comp <= 1
    g.to_pt(str(tmp_path / "g.pt"))
    g2 = Graph.from_pt(str(tmp_path / "g.pt"))
    assert torch.equal(g2.adjacency_matrix, g.adjacency_matrix)
    nm, em, _ = prune_graph(g)
    info = create_graph_files(g, "t", str(tmp_path / "graphs"), tokenizer=rm.tokenizer)
    report(f"{short(name)}/graph_scores", {"replacement": rep, "completeness": comp, **info,
                                           "pruned_nodes": int(nm.sum()), "pruned_edges": int(em.sum())})
    srv = serve(str(tmp_path / "graphs"), port=0)
    try:
        base = f"http://127.0.0.1:{srv.port}"
        meta = json.loads(urllib.request.urlopen(f"{base}/data/graph-metadata.json").read())
        assert meta["graphs"][0]["slug"] == "t"
        resp = urllib.request.urlopen(f"{base}/graph_data/t.json")
        body = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip":  # the server gzips responses > 1 MB
            body = gzip.decompress(body)
        assert json.loads(body)["nodes"]
        assert urllib.request.urlopen(f"{base}/index.html").status == 200
    finally:
        srv.stop()
