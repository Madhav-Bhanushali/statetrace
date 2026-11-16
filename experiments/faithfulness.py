"""Faithfulness harness for attribution graphs (backend-agnostic).

Given a graph in circuit-tracer format, a real HF causal LM and a way to fetch transcoder
decoder vectors, ablate the top-K features (by |total influence| on the top logit) *in the real
model* by replacing the MLP output at (layer, pos) with ``mlp_out - act * W_dec[feat]`` and compare
the measured change of the top logit / log-prob with what the graph predicts.

Graph duck-type (circuit_tracer.graph.Graph or statetrace.graph.Graph): attributes
``input_tokens`` [T], ``active_features`` [n_active,3] (layer,pos,feat), ``selected_features``
(indices into active_features), ``activation_values`` [n_sel], ``adjacency_matrix``
[N,N] (rows=targets, cols=sources, order [selected features, errors (L*T), embeds (T), logits (k)]),
``logit_token_ids`` or ``logit_targets``.

Predictions per feature f (all for logit node 0 = top logit; graph logits are demeaned over vocab):
  direct = A[logit0, f]                      (direct effect of f on the logit)
  total  = sum_{n>=1} (A^n)[logit0, f]       (signed influence through all paths)
Measured, by ablation: d_logit = logit_abl - logit_clean  (negated: effect of *having* the feature
= clean - ablated), d_demeaned (top logit minus mean logit over vocab), d_logprob.
"""
from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from typing import Callable, Sequence

import torch

DecoderFn = Callable[[int, torch.Tensor], torch.Tensor]  # (layer, feat_ids[n]) -> [n, d_model]


# ----------------------------------------------------------------------------- graph helpers
def _logit_ids(graph) -> list[int]:
    if hasattr(graph, "logit_token_ids"):
        return [int(i) for i in graph.logit_token_ids]
    return [int(t.vocab_idx) if hasattr(t, "vocab_idx") else int(t) for t in graph.logit_targets]


def total_effect_row(A: torch.Tensor, row: int, acts: torch.Tensor | None = None, max_iter: int = 1000) -> torch.Tensor:
    """Signed total effect of every node on node `row` (units: change of the row's value when the
    source node's *own* contribution is removed, i.e. ablated).

    A[t, s] is the contribution of source s to target t's pre-activation (it already contains act_s).
    Sensitivity of t to feature i's activation = A[t, i] / act_i, and ablating j changes act_i by A[i, j]
    (linear regime), so total = a (I + N + N^2 + ...) with a = A[row], N[i, j] = A[i, j] / act_i for the
    feature rows i (first len(acts) rows); all other rows of N are zero. acts=None treats every node as
    a feature with act=1 (raw path products).
    """
    A = A.float()
    N = A.clone()
    if acts is not None:
        scale = torch.zeros(A.shape[0])
        acts = acts.float().cpu()
        scale[: len(acts)] = torch.where(acts.abs() > 1e-12, 1.0 / acts, torch.zeros_like(acts))
        N = A * scale[:, None]
        N[len(acts):] = 0
    a = A[row]
    cur, tot = a.clone(), a.clone()
    for _ in range(max_iter):
        cur = cur @ N
        if not cur.any():
            break
        tot += cur
    else:
        raise RuntimeError("total effect did not converge (graph not a DAG?)")
    return tot


def feature_acts(graph) -> torch.Tensor:
    """Activations of the adjacency's feature nodes (in selected_features order)."""
    av = graph.activation_values.detach().float().cpu()
    n_act, n_sel = len(graph.active_features), len(graph.selected_features)
    if len(av) == n_act:
        return av[graph.selected_features.cpu()]
    if len(av) == n_sel:
        return av
    raise ValueError(f"activation_values has length {len(av)}; expected {n_act} (all active) or {n_sel} (selected)")


def feature_table(graph, logit_index: int = 0) -> dict:
    """Per selected feature: (layer,pos,feat), activation, direct and total predicted effect."""
    A = graph.adjacency_matrix.detach().float().cpu()
    n_sel = len(graph.selected_features)
    row = A.shape[0] - len(_logit_ids(graph)) + logit_index
    act = feature_acts(graph)
    direct = A[row, :n_sel]
    total = total_effect_row(A, row, act)[:n_sel]
    lpf = graph.active_features[graph.selected_features].cpu()
    return dict(lpf=lpf, act=act, direct=direct, total=total)


# ----------------------------------------------------------------------------- real-model side
@contextmanager
def mlp_ablation(model, edits: Sequence[tuple[int, int, torch.Tensor]], layers_attr="model.layers"):
    """Context: subtract `vec` from the MLP output at (layer, pos) for each (layer,pos,vec)."""
    layers = model
    for p in layers_attr.split("."):
        layers = getattr(layers, p)
    by_layer: dict[int, list] = {}
    for l, pos, v in edits:
        by_layer.setdefault(l, []).append((pos, v))
    hs = []
    for l, items in by_layer.items():
        def hook(_m, _i, out, items=items):
            out = out.clone()
            for pos, v in items:
                out[:, pos] = out[:, pos] - v.to(out.dtype)
            return out
        hs.append(layers[l].mlp.register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@torch.no_grad()
def _stats(model, ids: torch.Tensor, tok: int):
    lg = model(ids[None]).logits[0, -1].float()
    return dict(logit=lg[tok].item(), demeaned=(lg[tok] - lg.mean()).item(),
                logprob=torch.log_softmax(lg, -1)[tok].item())


def spearman(x, y) -> float:
    x, y = torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    rx, ry = x.argsort().argsort().double(), y.argsort().argsort().double()
    return float(torch.corrcoef(torch.stack([rx, ry]))[0, 1])


def run_faithfulness(graph, model, decoder_fn: DecoderFn, top_k: int = 50, logit_index: int = 0,
                     layers_attr: str = "model.layers", device=None) -> dict:
    """Ablate the top_k features ranked by |total predicted effect| and compare."""
    device = device or next(model.parameters()).device
    ids = graph.input_tokens.to(device).long()
    tok = _logit_ids(graph)[logit_index]
    tab = feature_table(graph, logit_index)
    order = tab["total"].abs().argsort(descending=True)[:top_k]
    base = _stats(model, ids, tok)
    rows = []
    for i in order.tolist():
        l, pos, f = (int(v) for v in tab["lpf"][i])
        vec = tab["act"][i].item() * decoder_fn(l, torch.tensor([f]))[0].float().to(device)
        with mlp_ablation(model, [(l, pos, vec)], layers_attr):
            ab = _stats(model, ids, tok)
        rows.append(dict(layer=l, pos=pos, feat=f, act=tab["act"][i].item(),
                         pred_direct=tab["direct"][i].item(), pred_total=tab["total"][i].item(),
                         d_logit=base["logit"] - ab["logit"], d_demeaned=base["demeaned"] - ab["demeaned"],
                         d_logprob=base["logprob"] - ab["logprob"]))
    out = summarize(rows)
    out.update(input=graph.input_string, top_token=tok, base=base, n_ablated=len(rows),
               n_last_pos=sum(r["pos"] == len(ids) - 1 for r in rows), n_tokens=len(ids), rows=rows)
    return out


def _sign_agree(p, m):
    pairs = [(a, b) for a, b in zip(p, m) if abs(a) > 1e-9 and abs(b) > 1e-6]
    return sum((a > 0) == (b > 0) for a, b in pairs) / max(len(pairs), 1)


def _pearson(x, y):
    if len(x) < 3:
        return float("nan")
    t = torch.tensor([x, y], dtype=torch.float64)
    return float(torch.corrcoef(t)[0, 1]) if t.std(1).min() > 0 else float("nan")


def summarize(rows) -> dict:
    """Spearman / Pearson / sign agreement of predicted (direct, total) vs measured demeaned-logit change."""
    m = [r["d_demeaned"] for r in rows]
    out = {}
    for name in ("direct", "total"):
        p = [r["pred_" + name] for r in rows]
        out[name] = dict(spearman=spearman(p, m), pearson=_pearson(p, m), sign=_sign_agree(p, m))
    out["spearman_total_vs_demeaned"] = out["total"]["spearman"]
    out["spearman_direct_vs_demeaned"] = out["direct"]["spearman"]
    out["sign_total_vs_demeaned"] = out["total"]["sign"]
    out["spearman_total_vs_logprob"] = spearman([r["pred_total"] for r in rows], [r["d_logprob"] for r in rows])
    return out


# ----------------------------------------------------------------------------- circuit-tracer backend
def load_circuit_tracer_backend(model_name: str, transcoder_set: str, dtype=torch.float32, device="cuda"):
    """Returns (hf_model, decoder_fn) for Qwen3-0.6B + mwhanna PLTs (needs the .venv-ct env)."""
    from transformers import AutoModelForCausalLM
    from circuit_tracer.utils.hf_utils import load_transcoder_from_hub
    tcs, _ = load_transcoder_from_hub(transcoder_set, dtype=dtype, lazy_encoder=True, lazy_decoder=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
    return model, lambda l, f: tcs[l]._get_decoder_vectors(f.cpu())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("graphs", nargs="+", help=".pt graph files (circuit-tracer format)")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--transcoders", default="mwhanna/qwen3-0.6b-transcoders-lowl0")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from circuit_tracer.graph import Graph
    model, dec = load_circuit_tracer_backend(a.model, a.transcoders)
    res = []
    for p in a.graphs:
        t = time.time()
        g = Graph.from_pt(p)
        r = run_faithfulness(g, model, dec, top_k=a.top_k); r["graph"] = p; r["seconds"] = time.time() - t
        print(f"{p}: rho_total={r['spearman_total_vs_demeaned']:.3f} rho_direct={r['spearman_direct_vs_demeaned']:.3f} "
              f"sign_total={r['sign_total_vs_demeaned']:.2f}", flush=True)
        res.append(r)
    allrows = [x for r in res for x in r["rows"]]
    pooled = summarize(allrows); pooled["n"] = len(allrows)
    pooled["frac_last_pos"] = sum(r["n_last_pos"] for r in res) / max(len(allrows), 1)
    print("POOLED", json.dumps({k: pooled[k] for k in ("direct", "total", "n", "frac_last_pos")}))
    json.dump(dict(per_prompt=res, pooled=pooled, top_k=a.top_k), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
