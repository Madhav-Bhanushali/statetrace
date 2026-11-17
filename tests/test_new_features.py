"""Tests for the 2026-11-16 additions:

  1. ReplacementModel.prepend_special (statetrace.replacement.ReplacementModel.ensure_tokenized)
  2. experiments/qwen35_paths.py: variant_adjacency_selected + PathMaskBackend
  3. experiments/sink_paths.py: sink_path_split (synthetic graph, CPU)
  4. scripts/job_queue.py: done / killed / failed job states (subprocess, CPU)

Tests 1-2 use Qwen/Qwen3.5-0.8B (fp32, GPU) with the trained transcoders in runs/transcoders/qwen35_plt16k_k48/
ckpt_000399M (read only) when they exist and fit in the GPU budget, otherwise with the random toy transcoders of
tests/_toy_transcoders.py.  Set STATETRACE_TEST_TOY=1 to force the toy transcoders.
Run: python -m pytest tests/test_new_features.py -q  (add -s to see the measured errors).
"""
from __future__ import annotations

import gc
import json
import os
import shlex
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
if str(ROOT / "experiments") not in sys.path:
    sys.path.append(str(ROOT / "experiments"))  # analysis_common, qwen35_paths, sink_paths

Q35 = "Qwen/Qwen3.5-0.8B"
CKPT = ROOT / "runs" / "transcoders" / "qwen35_plt16k_k48" / "ckpt_000399M"
PROMPT = "Water is made of hydrogen and"

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def rm35():
    """Qwen3.5-0.8B ReplacementModel; ``rm.test_transcoders`` says which transcoders were loaded."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    _free_gpu()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from statetrace.replacement import ReplacementModel

    rm, kind = None, "toy-random"
    if any(CKPT.glob("layer_*.safetensors")) and os.environ.get("STATETRACE_TEST_TOY") != "1":
        try:
            rm = ReplacementModel.from_pretrained(Q35, CKPT, dtype=torch.float32)
            kind = "qwen35_plt16k_k48/ckpt_000399M"
        except torch.OutOfMemoryError:
            rm = None
            _free_gpu()
    if rm is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from _toy_transcoders import make_toy_transcoders

        m = AutoModelForCausalLM.from_pretrained(Q35, dtype=torch.float32, attn_implementation="eager").cuda()
        tok = AutoTokenizer.from_pretrained(Q35)
        rm = ReplacementModel(m, tok, make_toy_transcoders(m, tok), model_name=Q35)
    rm.test_transcoders = kind
    print(f"\n[rm35] transcoders: {kind}")
    yield rm
    del rm
    _graphs.clear()
    _free_gpu()


# ============================================================================================ 1. prepend_special
@needs_gpu
def test_prepend_special(rm35):
    rm, tok = rm35, rm35.tokenizer
    special = set(tok.all_special_ids)
    raw = tok(PROMPT, add_special_tokens=False).input_ids
    assert raw[0] not in special
    old = rm.prepend_special
    try:
        # True: exactly one special token in front, whatever the input type
        rm.prepend_special = True
        for inp in (PROMPT, list(raw), torch.tensor(raw), torch.tensor([raw])):
            t = rm.ensure_tokenized(inp).tolist()
            assert len(t) == len(raw) + 1 and t[0] in special and t[1:] == raw, type(inp)
        once = rm.ensure_tokenized(PROMPT)
        dummy = int(once[0])
        assert torch.equal(rm.ensure_tokenized(once), once)  # idempotent
        assert rm.setup_attribution(PROMPT).n_pos == len(raw) + 1

        # False: the raw tokens, unchanged
        rm.prepend_special = False
        for inp in (PROMPT, list(raw), torch.tensor(raw), torch.tensor([raw])):
            assert rm.ensure_tokenized(inp).tolist() == raw, type(inp)
        assert rm.setup_attribution(PROMPT).n_pos == len(raw)

        # a prompt that already starts with a special token is never prefixed again, with either setting
        for flag in (True, False):
            rm.prepend_special = flag
            for first in (dummy, *sorted(special)[:3]):
                ids = [first] + raw
                assert rm.ensure_tokenized(ids).tolist() == ids
                assert rm.ensure_tokenized(torch.tensor(ids)).tolist() == ids
            text = tok.decode([dummy]) + PROMPT  # special token written as text: parsed as one special token
            t = rm.ensure_tokenized(text).tolist()
            assert t == [dummy] + raw and t[1] not in special
    finally:
        rm.prepend_special = old


# ============================================================================================ 2. path variants
_graphs: dict = {}


def _graph(rm, K):
    if K not in _graphs:
        from statetrace.attribution import attribute

        _graphs.clear()
        _free_gpu()
        g, ex = attribute(PROMPT, rm, max_feature_nodes=K, batch_size=64, return_extras=True)
        _graphs[K] = (g, ex["ctx"])
    return _graphs[K]


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


@needs_gpu
@pytest.mark.parametrize("K", [256, None], ids=["K256", "Kall"])
def test_variant_adjacency_selected(rm35, K):
    """Unmasked PathMaskBackend reproduces attribute()'s adjacency in the selected-feature layout; the GDN-only and
    attention-only variants agree with it on every same-position edge and differ on cross-position edges."""
    import qwen35_paths as QP
    from analysis_common import node_meta

    rm = rm35
    g, ctx = _graph(rm, K)
    n_active = ctx.activation_matrix._nnz()
    if K is None:
        assert g.n_features == n_active and torch.equal(g.selected_features, torch.arange(n_active))
    else:
        assert g.n_features == K < n_active  # the column subset is actually exercised
    tg = QP.logit_targets_like(rm, ctx)
    assert [t.vocab_idx for t in tg.logit_targets] == [t.vocab_idx for t in g.logit_targets]
    lv, sel = tg.logit_vectors, g.selected_features
    A = g.adjacency_matrix
    backend_before = rm.backend

    A0 = QP.variant_adjacency_selected(rm, ctx, QP.PathMaskBackend(False, False), lv, sel)
    assert rm.backend is backend_before  # backend restored
    assert A0.shape == A.shape
    rel0 = _rel(A0, A)
    max0 = ((A0 - A).abs().max() / A.abs().max()).item()

    pos = node_meta(g)["pos"]
    same = pos[:, None] == pos[None, :]
    out = {"transcoders": rm.test_transcoders, "n_active": n_active, "n_features": g.n_features, "N": A.shape[0],
           "unmasked_rel_fro": rel0, "unmasked_max_abs_over_max": max0}
    ref_same = A[same].abs().max()
    for name, be in (("gdn_only", QP.PathMaskBackend(diag_gdn=False, diag_attn=True)),
                     ("attn_only", QP.PathMaskBackend(diag_gdn=True, diag_attn=False))):
        V = QP.variant_adjacency_selected(rm, ctx, be, lv, sel)
        assert rm.backend is backend_before
        d = V - A
        out[f"{name}_same_max_abs_over_max"] = (d[same].abs().max() / ref_same).item()
        out[f"{name}_same_rel_fro"] = (d[same].norm() / A[same].norm()).item()
        out[f"{name}_cross_rel_fro"] = (d[~same].norm() / A[~same].norm()).item()
        del V, d
    print(f"\n[variant_adjacency_selected K={K}] {json.dumps(out, default=float)}")
    assert rel0 < 1e-4
    for name in ("gdn_only", "attn_only"):
        assert out[f"{name}_same_max_abs_over_max"] < 1e-4
        assert out[f"{name}_same_rel_fro"] < 1e-4
        assert out[f"{name}_cross_rel_fro"] > 1e-3  # the mask really removes cross-position paths


# ============================================================================================ 3. sink_path_split
def _synthetic_graph(L=2, T=6, n_feat=12, nl=2, seed=0):
    """Graph-like object with a causal DAG adjacency (source layer < target layer, source pos <= target pos) and
    GDN-only / attention-only components that equal A on same-position edges."""
    from analysis_common import node_meta

    g = torch.Generator().manual_seed(seed)
    layers = torch.randint(0, L, (n_feat,), generator=g).sort().values
    pos = torch.randint(0, T, (n_feat,), generator=g)
    graph = SimpleNamespace(
        n_features=n_feat, cfg=SimpleNamespace(n_layers=L), input_tokens=torch.arange(T),
        logit_targets=[SimpleNamespace(token_str=f"t{i}", vocab_idx=i) for i in range(nl)],
        logit_probabilities=torch.tensor([0.7, 0.2][:nl]),
        active_features=torch.stack([layers, pos, torch.arange(n_feat)], 1), selected_features=torch.arange(n_feat))
    m = node_meta(graph)
    kind, lay, p = m["kind"], m["layer"], m["pos"]
    N = len(kind)
    tgt_ok = (kind == 0) | (kind == 3)
    edge = tgt_ok[:, None] & (kind[None, :] != 3) & (lay[None, :] < lay[:, None]) & (p[None, :] <= p[:, None])
    A = torch.randn(N, N, generator=g) * edge
    cross = edge & (p[:, None] != p[None, :])
    A_g = torch.where(cross, torch.randn(N, N, generator=g), A) * edge
    A_a = torch.where(cross, torch.randn(N, N, generator=g), A) * edge
    graph.adjacency_matrix = A
    return graph, A_g, A_a, m


def _expected_masses(graph, m, sink_pos):
    """Total and sink-sourced edge influence, with node influence from a dense solve (independent of _influence)."""
    A = graph.adjacency_matrix.double()
    N = A.shape[0]
    B = A.abs() / A.abs().sum(1, keepdim=True).clamp(min=1e-10)
    w = torch.zeros(N, dtype=torch.float64)
    w[-len(graph.logit_targets):] = graph.logit_probabilities.double()
    infl = w @ B @ torch.linalg.inv(torch.eye(N, dtype=torch.float64) - B)
    E = B * (infl + w)[:, None]
    sink = torch.isin(m["pos"], torch.tensor(sink_pos, dtype=torch.long)) & (m["kind"] != 3)
    return float(E.sum()), float(E[:, sink].sum())


SPLIT_KEYS = ("same_position", "cross_position", "far_cross")


@pytest.mark.parametrize("pure_attention", [False, True], ids=["hybrid", "pure_attn"])
@pytest.mark.parametrize("small_chunk", [False, True], ids=["one_chunk", "many_chunks"])
def test_sink_path_split(pure_attention, small_chunk):
    import sink_paths as SP

    graph, A_g, A_a, m = _synthetic_graph()
    if pure_attention:
        A_g = A_a = None
    N = graph.adjacency_matrix.shape[0]
    kw = {"chunk": 3 * N} if small_chunk else {}
    res = SP.sink_path_split(graph, A_g, A_a, **kw)
    a, ns, sk, rm = res["all"], res["no_sink"], res["sink_sourced"], res["removed"]
    assert res["sink_positions"] == [0, 1]

    # masses against an independent computation; "all" = no_sink + sink_sourced
    tot, sink_tot = _expected_masses(graph, m, (0, 1))
    assert a["total_mass"] == pytest.approx(tot, rel=1e-5)
    assert sk["total_mass"] == pytest.approx(sink_tot, rel=1e-5)
    assert 0 < sk["total_mass"] < a["total_mass"]
    assert a["total_mass"] == pytest.approx(ns["total_mass"] + sk["total_mass"], rel=1e-9)

    def un(v, *path):  # un-normalised mass of a fraction
        x = v
        for k in path:
            x = x[k]
        return x * v["total_mass"]

    for key in SPLIT_KEYS:
        assert un(a, key) == pytest.approx(un(ns, key) + un(sk, key), rel=1e-6, abs=1e-12), key
    for grp in ("cross_split", "far_split"):
        for c in SP.COMP:
            assert un(a, grp, c) == pytest.approx(un(ns, grp, c) + un(sk, grp, c), rel=1e-6, abs=1e-12), (grp, c)
    for v in (a, ns, sk):
        assert v["same_position"] + v["cross_position"] == pytest.approx(1.0, rel=1e-9)
        assert sum(v["cross_split"].values()) == pytest.approx(v["cross_position"], rel=1e-9)
        assert sum(v["far_split"].values()) == pytest.approx(v["far_cross"], rel=1e-9)
        by_d = sum(sum(d.values()) for d in v["cross_split_by_distance"].values())
        assert by_d == pytest.approx(v["cross_position"], rel=1e-9)
        assert sum(v["top_logit_row_split"].values()) == pytest.approx(1.0, rel=1e-9)
    assert a["far_cross"] > 0  # the synthetic graph has edges at distance >= 4

    # removed fractions are fractions
    assert rm["fraction_of_total"] == pytest.approx(sk["total_mass"] / a["total_mass"], rel=1e-9)
    vals = [rm["fraction_of_total"], rm["cross_fraction_of_total"], rm["share_of_cross_removed"],
            *rm["cross_split"].values(), *rm["far_split"].values(), *rm["share_of_far_removed"].values()]
    assert all(-1e-12 <= x <= 1 + 1e-12 for x in vals), rm
    assert rm["cross_fraction_of_total"] <= rm["fraction_of_total"] + 1e-12

    if pure_attention:
        for v in (a, ns, sk):
            assert v["cross_split"]["gdn_only"] == 0 and v["cross_split"]["mixed"] == 0
            assert v["cross_split"]["attn_only"] == pytest.approx(v["cross_position"], rel=1e-9)

    # no sink positions -> nothing removed, no_sink == all
    res0 = SP.sink_path_split(graph, A_g, A_a, sink_pos=(), **kw)
    assert res0["removed"]["fraction_of_total"] == 0 and res0["sink_sourced"]["total_mass"] == 0
    assert res0["no_sink"]["total_mass"] == pytest.approx(res0["all"]["total_mass"], rel=1e-12)
    for key in SPLIT_KEYS:
        assert res0["no_sink"][key] == pytest.approx(res0["all"][key], rel=1e-9, abs=1e-12)


# ============================================================================================ 4. job queue
@pytest.fixture
def queue_name():
    pytest.importorskip("psutil")
    name = f"pytest_queue_{uuid.uuid4().hex[:10]}"
    qdir = ROOT / "runs" / name
    assert not qdir.exists()
    yield name
    shutil.rmtree(qdir, ignore_errors=True)
    assert not qdir.exists()


def test_queue_states(queue_name, tmp_path):
    py = shlex.quote(sys.executable)
    hog = "import time; x = b'\\x01' * (512 << 20); time.sleep(120)"  # ~0.5 GB resident, would run 2 min
    jobs = [
        {"name": "ok", "cmd": f"{py} -c \"print('hello')\"", "gpu_gb": 0, "max_rss_gb": 4, "timeout_min": 2},
        {"name": "hog", "cmd": f"{py} -c \"{hog}\"", "gpu_gb": 0, "max_rss_gb": 0.2, "timeout_min": 2},
        {"name": "fail", "cmd": f"{py} -c \"import sys; sys.exit(3)\"", "gpu_gb": 0, "max_rss_gb": 4,
         "timeout_min": 2},
    ]
    jp = tmp_path / "jobs.json"
    jp.write_text(json.dumps(jobs))
    env = dict(os.environ, QUEUE_NAME=queue_name)
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "job_queue.py"), str(jp)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=240)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    qdir = ROOT / "runs" / queue_name
    st = json.load(open(qdir / "status.json"))
    assert {k: v["state"] for k, v in st.items()} == {"ok": "done", "hog": "killed", "fail": "failed"}, st
    assert st["ok"]["rc"] == 0 and st["ok"]["reason"] is None
    assert "RSS" in st["hog"]["reason"] and st["hog"]["rc"] != 0 and st["hog"]["minutes"] < 1.5
    assert st["fail"]["rc"] == 3 and st["fail"]["reason"] is None
    assert (qdir / "ok.log").read_text().strip() == "hello"
    assert (qdir / "QUEUE_DONE").exists()
    assert "KILL hog" in proc.stdout and "FAILED fail" in proc.stdout
