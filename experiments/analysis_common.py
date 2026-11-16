"""Shared graph analyses, used identically for Qwen3-0.6B (pure attention) and Qwen3.5-0.8B (GDN + attention).

All quantities are computed on the *unpruned* graph with circuit-tracer's influence definitions, so they don't depend
on pruning thresholds:

  node influence  infl = w (B + B^2 + ...),  B = |A| row-normalised, w = logit probabilities on the logit rows
  edge influence  E[t, s] = B[t, s] * (infl[t] + w[t])     (sum over all edges = total influence mass)

Node bookkeeping (graph order [features, errors (L*T, layer-major), tokens (T), logits]):
  feature / error at layer l: reads the MLP input of layer l (after mixer l), writes the MLP output of layer l
  token embedding:            "layer" -1 (written before mixer 0)
  logit:                      "layer" L (read after the last layer)

Path types of an edge source (layer ls, pos s) -> target (layer lt, pos t):
  same-position  s == t: residual stream (plus the mixers' diagonal / self term; causality makes s->u->s impossible)
  cross-position s <  t: must go through at least one mixer m with ls < m <= min(lt, L-1)

Cross-position edges are allocated to the mixers they could pass through, in proportion to how strongly each mixer
moves information from s to t on the clean prompt (``mix_weights[m][t, s] >= 0``).  ``mixer_write_norms`` gives a
weight that is comparable across mixer types (residual-stream units): the norm of mixer m's output at t produced by
its (normed) input at s alone, with q/k/beta/decay, gates, conv SiLU and norms frozen at the clean prompt.  The
allocation is a heuristic for edges that compose several mixers (s -> u -> t); it is exact for edges spanning a single
mixer.

Public API:
  node_meta(graph) -> dict(kind, layer, pos)         kind: 0 feature, 1 error, 2 token, 3 logit
  influences(graph, device) -> (node_infl [N], logit_weights [N])
  layer_mass(graph, device) -> dict
  path_mass(graph, layer_types=None, mix_weights=None, device) -> dict
  mixer_write_norms(model, input_ids) -> {layer: Tensor[T, T]}     (works for Qwen3 and Qwen3.5 HF models)
  head_abs_weights(maps) -> {layer: Tensor[T, T]}                    (sum_h |A_h| from effective_attention_maps)
  aggregate(results, keys) -> per-key mean of numeric leaves / lists
"""
from __future__ import annotations

import math
from collections import defaultdict

import torch

DIST_BINS = (1, 2, 4, 8, 16, 32, 64, 1 << 30)  # cross-position distance buckets: [1,2), [2,4), ..., [64, inf)
KINDS = ("feature", "error", "token", "logit")


def _bin_labels():
    lo = DIST_BINS[:-1]
    hi = DIST_BINS[1:]
    return [f"{a}-{b - 1}" if b < 1 << 29 else f"{a}+" for a, b in zip(lo, hi)]


def node_meta(graph) -> dict:
    nf, L, T, nl = graph.n_features, graph.cfg.n_layers, len(graph.input_tokens), len(graph.logit_targets)
    af = graph.active_features[graph.selected_features].cpu().long()
    kind = torch.cat([torch.zeros(nf), torch.ones(L * T), torch.full((T,), 2), torch.full((nl,), 3)]).long()
    layer = torch.cat([af[:, 0], torch.arange(L).repeat_interleave(T), torch.full((T,), -1), torch.full((nl,), L)])
    pos = torch.cat([af[:, 1], torch.arange(T).repeat(L), torch.arange(T), torch.full((nl,), T - 1)])
    return dict(kind=kind, layer=layer.long(), pos=pos.long(), n_layers=L, n_pos=T, n_logits=nl)


def _normalized(graph, device):
    B = graph.adjacency_matrix.to(device=device, dtype=torch.float32).abs()
    B /= B.sum(1, keepdim=True).clamp(min=1e-10)
    return B


def _influence(B, w, max_iter=1000):
    cur = w @ B
    infl = cur.clone()
    for _ in range(max_iter):
        cur = cur @ B
        if not cur.any():
            return infl
        infl += cur
    raise RuntimeError("influence did not converge")


def influences(graph, device="cpu"):
    B = _normalized(graph, device)
    w = torch.zeros(B.shape[0], device=device)
    w[-len(graph.logit_targets):] = graph.logit_probabilities.to(device).float()
    return _influence(B, w), w


@torch.no_grad()
def layer_mass(graph, device="cpu") -> dict:
    """Fraction of (non-logit) node influence per layer, split into features and errors; token share separately."""
    infl, _ = influences(graph, device)
    infl = infl.cpu().double()
    m = node_meta(graph)
    L = m["n_layers"]
    tot = infl[m["kind"] != 3].sum().clamp(min=1e-30)
    feat = torch.zeros(L, dtype=torch.float64).index_add_(0, m["layer"][m["kind"] == 0], infl[m["kind"] == 0]) / tot
    err = torch.zeros(L, dtype=torch.float64).index_add_(0, m["layer"][m["kind"] == 1], infl[m["kind"] == 1]) / tot
    return dict(feature=feat.tolist(), error=err.tolist(), token=float(infl[m["kind"] == 2].sum() / tot),
                feature_total=float(feat.sum()), error_total=float(err.sum()))


@torch.no_grad()
def path_mass(graph, layer_types: dict[int, str] | None = None, mix_weights: dict | None = None,
              device="cpu", chunk: int = 1 << 21) -> dict:
    """Edge-influence mass by path type, cross-position distance, target layer and (optionally) carrying mixer.

    layer_types: {mixer layer: "attn" | "gdn"} (default: all "attn").
    mix_weights: {mixer layer: Tensor[T, T] >= 0} indexed [t, s]; if None, cross-position mass is not allocated to
        mixers (only the type-free numbers are returned).
    All masses are fractions of the total edge influence.
    """
    B = _normalized(graph, device)
    w = torch.zeros(B.shape[0], device=device)
    w[-len(graph.logit_targets):] = graph.logit_probabilities.to(device).float()
    infl = _influence(B, w)
    m = node_meta(graph)
    L, T = m["n_layers"], m["n_pos"]
    layer_types = layer_types or {i: "attn" for i in range(L)}
    kind, lay, pos = (m[k].to(device) for k in ("kind", "layer", "pos"))
    tgt_w = infl + w
    nb = len(DIST_BINS) - 1
    bins_t = torch.tensor(DIST_BINS, device=device)
    acc = defaultdict(float)
    by_dist = torch.zeros(nb, dtype=torch.float64, device=device)
    cross_by_tlayer = torch.zeros(L + 1, dtype=torch.float64, device=device)  # index lt (logits -> L)
    same_by_tlayer = torch.zeros(L + 1, dtype=torch.float64, device=device)
    by_src_kind = torch.zeros(4, 2, dtype=torch.float64, device=device)  # [source kind, same/cross]
    mix = torch.zeros(L, dtype=torch.float64, device=device)
    mix_dist = torch.zeros(L, nb, dtype=torch.float64, device=device)
    W = None
    if mix_weights is not None:
        W = torch.stack([mix_weights[i].to(device=device, dtype=torch.float32) for i in range(L)])  # [L, T, T]
    unalloc = 0.0
    total = 0.0
    N = B.shape[0]
    rows_per = max(1, chunk // N)
    for r0 in range(0, N, rows_per):
        nz = B[r0:r0 + rows_per].nonzero()  # (target row, source col) within the block
        if nz.numel() == 0:
            continue
        ti, si = nz[:, 0] + r0, nz[:, 1]
        e = (B[ti, si] * tgt_w[ti]).double()
        keep = e > 0
        ti, si, e = ti[keep], si[keep], e[keep]
        total += float(e.sum())
        pt, ps = pos[ti], pos[si]
        lt = lay[ti].clamp(max=L)
        ls = lay[si]
        cross = pt != ps
        acc["same"] += float(e[~cross].sum())
        acc["cross"] += float(e[cross].sum())
        same_by_tlayer.index_add_(0, lt[~cross], e[~cross])
        cross_by_tlayer.index_add_(0, lt[cross], e[cross])
        by_src_kind.index_put_((kind[si], cross.long()), e, accumulate=True)
        if cross.any():
            ec, tc, sc, ltc, lsc = e[cross], pt[cross], ps[cross], lt[cross].clamp(max=L - 1), ls[cross]
            dbin = (torch.bucketize(tc - sc, bins_t, right=True) - 1).clamp(0, nb - 1)
            by_dist.index_add_(0, dbin, ec)
            if W is not None:
                ms = torch.arange(L, device=device)[:, None]
                span = (ms > lsc[None]) & (ms <= ltc[None])  # [L, n]
                ww = W[:, tc, sc].double() * span  # [L, n]
                z = ww.sum(0)
                ok = z > 0
                unalloc += float(ec[~ok].sum())
                share = ww[:, ok] / z[ok]
                contrib = share * ec[ok][None]
                mix += contrib.sum(1)
                for b in range(nb):
                    sel = dbin[ok] == b
                    if sel.any():
                        mix_dist[:, b] += contrib[:, sel].sum(1)
    tot = max(total, 1e-30)
    out = dict(
        total_edge_influence=total,
        same_position=acc["same"] / tot,
        cross_position=acc["cross"] / tot,
        cross_by_distance=dict(zip(_bin_labels(), (by_dist / tot).tolist())),
        same_by_target_layer=(same_by_tlayer / tot).tolist(),
        cross_by_target_layer=(cross_by_tlayer / tot).tolist(),
        by_source_kind={k: dict(same=float(by_src_kind[i, 0] / tot), cross=float(by_src_kind[i, 1] / tot))
                        for i, k in enumerate(KINDS[:3])},
    )
    if W is not None:
        types = sorted(set(layer_types.values()))
        out["cross_by_mixer_layer"] = (mix / tot).tolist()
        out["cross_unallocated"] = unalloc / tot
        out["cross_by_mixer_type"] = {ty: float(sum(mix[i] for i in range(L) if layer_types[i] == ty) / tot)
                                      for ty in types}
        out["cross_by_mixer_type_and_distance"] = {
            ty: dict(zip(_bin_labels(), [float(sum(mix_dist[i, b] for i in range(L) if layer_types[i] == ty) / tot)
                                         for b in range(nb)])) for ty in types}
        n_ty = {ty: sum(1 for i in range(L) if layer_types[i] == ty) for ty in types}
        out["n_mixers_by_type"] = n_ty
        out["cross_by_mixer_type_per_layer"] = {ty: out["cross_by_mixer_type"][ty] / n_ty[ty] for ty in types}
    return out


# ------------------------------------------------------------------------------------------------ mixer weights
@torch.no_grad()
def mixer_write_norms(model, input_ids: torch.Tensor) -> dict[int, torch.Tensor]:
    """{layer m: Tensor[T, T]} with [t, s] = || mixer_m(only position s of its normed input)[t] || on the clean prompt.

    Mixers are the frozen GDN / attention forwards of statetrace.frozen, linearised at the clean input, so the map
    hn -> out is exactly linear and the T single-position inputs add up to the full output.  Same units for GDN and
    attention layers (residual stream), so it is the weight to compare the two mixer types with.
    """
    from statetrace.frozen import decoder_parts, frozen_attention_forward, frozen_gdn_forward, frozen_rmsnorm

    text, _ = decoder_parts(model)
    ids = input_ids.reshape(1, -1).to(text.embed_tokens.weight.device)
    h = text.embed_tokens(ids)
    T = h.shape[1]
    pe = text.rotary_emb(h, torch.arange(T, device=h.device)[None])
    eye = torch.eye(T, device=h.device, dtype=h.dtype)
    out = {}
    n_layers = getattr(getattr(text, "config", None), "num_hidden_layers", len(text.layers))
    for i, layer in enumerate(text.layers[:n_layers]):
        hn = frozen_rmsnorm(layer.input_layernorm, h)
        xs = eye[:, :, None] * hn  # [T(s), T, d]: batch element s keeps only position s
        x0 = hn.expand(T, -1, -1)
        if hasattr(layer, "linear_attn"):
            parts = frozen_gdn_forward(layer, xs, None, linearize_at=x0)
            full = frozen_gdn_forward(layer, hn, None)
        else:
            pe_b = tuple(p.expand(T, *p.shape[1:]) for p in pe)
            parts = frozen_attention_forward(layer, xs, pe_b, None, linearize_at=x0)
            full = frozen_attention_forward(layer, hn, pe, None)
        err = float((parts.sum(0) - full[0]).norm() / full.norm().clamp(min=1e-30))
        if err > 1e-3:
            raise RuntimeError(f"layer {i}: single-position decomposition off by {err:.2e} (mixer not linear?)")
        out[i] = parts.float().norm(dim=-1).T.contiguous().cpu()  # [t, s]
        h = h + full
        h = h + layer.mlp(frozen_rmsnorm(layer.post_attention_layernorm, h))
    return out


def head_abs_weights(maps: dict) -> dict[int, torch.Tensor]:
    """{layer: [T, T]} = sum over heads of |pattern| from statetrace.frozen.effective_attention_maps (batch 0)."""
    return {i: P[0].abs().sum(0).float().cpu() for i, P in maps.items()}


def layer_types_of(model) -> dict[int, str]:
    from statetrace.frozen import decoder_parts

    text, _ = decoder_parts(model)
    return {i: ("gdn" if hasattr(l, "linear_attn") else "attn") for i, l in enumerate(text.layers)}


# ------------------------------------------------------------------------------------------------ aggregation
def _mean_tree(xs):
    x0 = xs[0]
    if isinstance(x0, dict):
        return {k: _mean_tree([x[k] for x in xs if k in x]) for k in x0}
    if isinstance(x0, (list, tuple)):
        return [_mean_tree([x[i] for x in xs]) for i in range(len(x0))]
    if isinstance(x0, (int, float)) and not isinstance(x0, bool):
        v = [float(x) for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
        return sum(v) / len(v) if v else float("nan")
    return None


def aggregate(results: list[dict], keys: list[str]) -> dict:
    """Mean of every numeric leaf of results[i] (dicts with identical structure), grouped by keys[i]; plus 'all'."""
    groups = defaultdict(list)
    for r, k in zip(results, keys):
        groups[k].append(r)
    out = {k: dict(n=len(v), mean=_mean_tree(v)) for k, v in sorted(groups.items())}
    out["all"] = dict(n=len(results), mean=_mean_tree(results))
    return out
