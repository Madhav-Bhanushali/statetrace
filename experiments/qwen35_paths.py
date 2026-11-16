"""Exact path-type decomposition of attribution edges for hybrid (GDN + attention) models.

Every edge A[t, s] of an attribution graph is a sum over paths through the frozen (linear) network. A path from
source position s to target position t != s must move across positions in at least one mixer (GDN or attention).
We recompute the graph's rows twice in modified frozen networks:

  A_gdn  : attention mixers restricted to their same-position (diagonal) part -> only GDN moves information
  A_attn : GDN mixers restricted to their same-position part (diagonal of the effective attention AND the current
           tap of the causal value conv)                                     -> only attention moves information

Because the frozen network is linear and every path either uses only GDN hops, only attention hops, or both, for a
cross-position edge  A = A_gdn + A_attn + A_mixed  exactly (A_mixed = A - A_gdn - A_attn). Same-position edges use
only diagonal terms, so A_gdn == A_attn == A there (checked). All frozen factors (norm scales, gates, q/k/beta/decay,
softmax patterns) stay at the clean prompt, so this is a decomposition of the graph, not an ablation of the model.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from statetrace import frozen as fz
from statetrace.attribution import AttributionEngine, AttributionTargets

from analysis_common import DIST_BINS, _bin_labels, node_meta


class PathMaskBackend:
    """statetrace.frozen backend that always linearises at the clean point (``ref``) and can drop the cross-position
    part of GDN and/or attention mixers. With both flags False it equals the standard backend (checked)."""

    name = "path-mask"

    def __init__(self, diag_gdn: bool = False, diag_attn: bool = False):
        self.diag_gdn, self.diag_attn = diag_gdn, diag_attn

    @staticmethod
    def _at(x, ref):
        return ref.expand_as(x)

    def norm(self, norm, x, ref, at_ref):
        return fz.frozen_rmsnorm(norm, x, linearize_at=self._at(x, ref))

    def attention(self, layer, x, ref, position_embeddings, at_ref):
        if not self.diag_attn:
            return fz.frozen_attention_forward(layer, x, position_embeddings, linearize_at=self._at(x, ref))
        attn = fz._attn_module(layer)
        B, T, _ = x.shape
        cos, sin = position_embeddings
        P, gate_f = fz.attention_pattern(attn, ref[:1], (cos[:1], sin[:1]), None)
        P = P * torch.eye(T, device=P.device, dtype=P.dtype)
        v = attn.v_proj(x).view(B, T, -1, attn.head_dim).transpose(1, 2)
        v = fz._repeat_kv(v, attn.num_key_value_groups)
        o = fz._apply_pattern(P, v.to(P.dtype)).transpose(1, 2).contiguous().reshape(B, T, -1)
        if gate_f is not None:
            o = o * gate_f
        return attn.o_proj(o)

    def gdn(self, layer, x, ref, at_ref):
        if not self.diag_gdn:
            return fz.frozen_gdn_forward(layer, x, linearize_at=self._at(x, ref))
        m = fz._gdn_module(layer)
        B, T, _ = x.shape
        ki = fz.gdn_kernel_inputs(m, ref[:1])
        A = fz.gdn_effective_attention(ki["q"], ki["k"], ki["beta"], ki["g"])  # [1, H, T, T]
        Ad = A * torch.eye(T, device=A.device, dtype=A.dtype)
        o = 2 * m.key_dim
        w_bias = m.in_proj_qkv.bias[o:] if m.in_proj_qkv.bias is not None else None
        c_bias = m.conv1d.bias[o:] if m.conv1d.bias is not None else None
        v_lin = F.linear(x, m.in_proj_qkv.weight[o:], w_bias).transpose(1, 2)  # [B, C, T]
        c = v_lin * m.conv1d.weight[o:, 0, -1][None, :, None]  # current-position tap of the causal conv
        if c_bias is not None:
            c = c + c_bias[None, :, None]
        c = c.transpose(1, 2).reshape(B, T, -1, m.head_v_dim)
        with torch.no_grad():
            gate_v = torch.sigmoid(fz._f32(ki["v_preact"]))
        v = (fz._f32(c) * gate_v).to(x.dtype)
        out_dtype = ki["q_raw"].dtype
        core = fz._apply_pattern(Ad, fz._f32(v.transpose(1, 2))).transpose(1, 2).to(out_dtype)
        with torch.no_grad():  # norm scale frozen at the *clean* core (full A, clean v)
            core0 = fz._apply_pattern(A, fz._f32(ki["v"].transpose(1, 2))).transpose(1, 2).to(out_dtype)
        y = fz.frozen_gated_rmsnorm(m.norm, core, ki["z"], linearize_at=core0)
        return m.out_proj(y.reshape(B, T, -1))


def logit_targets_like(rm, ctx, max_n_logits=10, desired_logit_prob=0.95, attribution_targets=None):
    return AttributionTargets(attribution_targets, ctx.logits[0, -1], rm.unembed_weight, rm.tokenizer,
                              max_n_logits=max_n_logits, desired_logit_prob=desired_logit_prob)


@torch.no_grad()
def variant_adjacency(rm, ctx, backend, n_logits_vecs: torch.Tensor, batch_size: int = 64,
                      feature_rows: torch.Tensor | None = None) -> torch.Tensor:
    """Full [N, N] adjacency (graph layout, all active features selected) computed with ``backend``.
    ``feature_rows``: restrict to these feature rows (others stay 0) -- used for quick checks."""
    old = rm.backend
    rm.backend = backend
    try:
        eng = AttributionEngine(rm, ctx, batch_size)
        nf, L, T = eng.n_active, ctx.n_layers, ctx.n_pos
        nl = n_logits_vecs.shape[0]
        N = eng.row_size + nl
        out = torch.zeros(N, N)
        for i in range(0, nl, batch_size):
            v = n_logits_vecs[i:i + batch_size]
            r = eng.compute_batch(torch.full((len(v),), L), torch.full((len(v),), T - 1), v)
            out[N - nl + i:N - nl + i + len(v), :eng.row_size] = r.cpu()
        idx_all = torch.arange(nf) if feature_rows is None else feature_rows
        fl, fp = ctx.feat_layers.cpu(), ctx.feat_pos.cpu()
        for i in range(0, len(idx_all), batch_size):
            idx = idx_all[i:i + batch_size]
            r = eng.compute_batch(fl[idx], fp[idx], ctx.encoder_vecs[idx.to(ctx.encoder_vecs.device)])
            out[idx, :eng.row_size] = r.cpu()
        del eng
    finally:
        rm.backend = old
    return out


@torch.no_grad()
def variant_adjacency_selected(rm, ctx, backend, n_logits_vecs: torch.Tensor, selected: torch.Tensor,
                               batch_size: int = 64) -> torch.Tensor:
    """Like ``variant_adjacency`` but in the layout of a graph that keeps only ``selected`` active features:
    [selected features, errors (L*T), tokens (T), logits]. Memory is O(N_graph^2) instead of O(n_active^2), so it
    works for long prompts and for graphs built with max_feature_nodes."""
    old = rm.backend
    rm.backend = backend
    try:
        eng = AttributionEngine(rm, ctx, batch_size)
        nf = eng.n_active
        sel = selected.cpu().long()
        cols = torch.cat([sel, torch.arange(nf, eng.row_size)])
        ns, nl = len(sel), n_logits_vecs.shape[0]
        N = len(cols) + nl
        out = torch.zeros(N, N)
        L, T = ctx.n_layers, ctx.n_pos
        for i in range(0, nl, batch_size):
            v = n_logits_vecs[i:i + batch_size]
            r = eng.compute_batch(torch.full((len(v),), L), torch.full((len(v),), T - 1), v)
            out[N - nl + i:N - nl + i + len(v), :len(cols)] = r[:, cols.to(r.device)].cpu()
        fl, fp = ctx.feat_layers.cpu(), ctx.feat_pos.cpu()
        for i in range(0, ns, batch_size):
            idx = sel[i:i + batch_size]
            r = eng.compute_batch(fl[idx], fp[idx], ctx.encoder_vecs[idx.to(ctx.encoder_vecs.device)])
            out[i:i + len(idx), :len(cols)] = r[:, cols.to(r.device)].cpu()
        del eng
    finally:
        rm.backend = old
    return out


@torch.no_grad()
def exact_path_split(graph, A_gdn: torch.Tensor, A_attn: torch.Tensor, device="cpu", chunk: int = 1 << 21,
                     top_n: int = 25) -> dict:
    """Fractions of total edge influence (circuit-tracer edge influence on the unpruned graph, as analysis_common)
    carried by same-position paths and, for cross-position edges, by GDN-only / attention-only / mixed paths
    (each cross edge's influence is split in proportion to |component|). Also by distance and for logit rows."""
    from analysis_common import _influence

    A = graph.adjacency_matrix
    N = A.shape[0]
    meta = node_meta(graph)
    pos, kind = meta["pos"].to(device), meta["kind"].to(device)
    nl = meta["n_logits"]
    # influence with B = |A| row-normalised (same as analysis_common)
    Bn = A.to(device=device, dtype=torch.float32).abs()
    rs = Bn.sum(1, keepdim=True).clamp(min=1e-10)
    Bn /= rs
    w = torch.zeros(N, device=device)
    w[-nl:] = graph.logit_probabilities.to(device).float()
    infl = _influence(Bn, w)
    del Bn
    tgt_w = (infl + w)
    rs = rs.squeeze(1)
    bins_t = torch.tensor(DIST_BINS, device=device)
    nb = len(DIST_BINS) - 1
    comp_names = ("gdn_only", "attn_only", "mixed")
    by_dist = torch.zeros(3, nb, dtype=torch.float64, device=device)
    tot = {"same": 0.0, "total": 0.0}
    logit_split = torch.zeros(4, dtype=torch.float64, device=device)  # same, gdn, attn, mixed (top-logit row)
    same_err, same_ref = 0.0, 0.0
    tops = []
    rows_per = max(1, chunk // N)
    for r0 in range(0, N, rows_per):
        r1 = min(N, r0 + rows_per)
        a = A[r0:r1].to(device=device, dtype=torch.float32)
        if not a.any():
            continue
        e = (a.abs() / rs[r0:r1, None] * tgt_w[r0:r1, None]).double()
        cross = pos[r0:r1, None] != pos[None, :]
        ag = A_gdn[r0:r1].to(device=device, dtype=torch.float32)
        aa = A_attn[r0:r1].to(device=device, dtype=torch.float32)
        same = ~cross & (a != 0)
        if same.any():
            same_err = max(same_err, float(((ag - a).abs()[same]).max()), float(((aa - a).abs()[same]).max()))
            same_ref = max(same_ref, float(a.abs()[same].max()))
        tot["total"] += float(e.sum())
        tot["same"] += float(e[~cross].sum())
        mx = a - ag - aa
        comps = torch.stack([ag.abs(), aa.abs(), mx.abs()]).double()  # [3, r, N]
        z = comps.sum(0).clamp(min=1e-30)
        share = comps / z * (e * cross)[None]  # [3, r, N]
        d = (pos[r0:r1, None] - pos[None, :]).clamp(min=0)
        dbin = (torch.bucketize(d, bins_t, right=True) - 1).clamp(0, nb - 1)
        for c in range(3):
            by_dist[c].index_add_(0, dbin[cross], share[c][cross])
        if r0 <= N - nl < r1:  # top-logit row
            j = N - nl - r0
            logit_split[0] += e[j][~cross[j]].sum()
            logit_split[1:] += share[:, j].sum(1)
        ec = (e * cross).flatten()
        k = min(top_n, ec.numel())
        v, ix = ec.topk(k)
        for val, flat in zip(v.tolist(), ix.tolist()):
            if val <= 0:
                continue
            ri, si = divmod(flat, N)
            ri += r0
            c3 = [float(comps[c].flatten()[flat]) for c in range(3)]
            tops.append(dict(influence=val, target=int(ri), source=int(si), t_kind=int(kind[ri]),
                             s_kind=int(kind[si]), t_layer=int(meta["layer"][ri]), s_layer=int(meta["layer"][si]),
                             t_pos=int(pos[ri]), s_pos=int(pos[si]), distance=int(pos[ri] - pos[si]),
                             weight=float(a.flatten()[flat]), gdn_only=float(ag.flatten()[flat]),
                             attn_only=float(aa.flatten()[flat]), mixed=float(mx.flatten()[flat]),
                             dominant=comp_names[max(range(3), key=lambda c: c3[c])]))
    tops = sorted(tops, key=lambda x: -x["influence"])[:top_n]
    T_ = max(tot["total"], 1e-30)
    cross_tot = by_dist.sum(1)
    lt = float(logit_split.sum()) or 1e-30
    labels = _bin_labels()
    return dict(
        same_position=tot["same"] / T_,
        cross_position=float(cross_tot.sum()) / T_,
        cross_split={n: float(cross_tot[c]) / T_ for c, n in enumerate(comp_names)},
        cross_split_by_distance={n: dict(zip(labels, (by_dist[c] / T_).tolist())) for c, n in enumerate(comp_names)},
        top_logit_row_split=dict(zip(("same",) + comp_names, (logit_split / lt).tolist())),
        same_position_check=dict(max_abs_diff=same_err, max_abs_edge=same_ref),
        top_cross_edges=tops,
    )


@torch.no_grad()
def fast_prune(graph, node_threshold=0.8, edge_threshold=0.98, device="cpu"):
    """statetrace.graph.prune_graph computed on the node-pruned submatrix (identical result, far less memory).
    Returns full-size (node_mask [N], edge_mask [N, N] bool on CPU, cumulative_scores [N])."""
    from statetrace.graph import compute_edge_influence, compute_node_influence, find_threshold

    A = graph.adjacency_matrix
    N = A.shape[0]
    nt, nl, nf = len(graph.input_tokens), len(graph.logit_targets), len(graph.selected_features)
    Ad = A.to(device)
    lw = torch.zeros(N, device=device)
    lw[-nl:] = graph.logit_probabilities.to(device)
    infl = compute_node_influence(Ad, lw)
    nm0 = infl >= find_threshold(infl, node_threshold)
    nm0[-nl - nt:] = True
    K = nm0.nonzero().flatten()
    sub = Ad[K][:, K]
    del Ad
    es = compute_edge_influence(sub, lw[K])
    em = es >= find_threshold(es.flatten(), edge_threshold)
    sp = K >= N - nl - nt
    ft = K < nf
    nm = torch.ones(len(K), dtype=torch.bool, device=device)
    old = nm.clone()
    nm[~sp] &= em[:, ~sp].any(0)
    nm[ft] &= em[ft].any(1)
    while not torch.equal(nm, old):
        old[:] = nm
        em[~nm] = False
        em[:, ~nm] = False
        nm[~sp] &= em[:, ~sp].any(0)
        nm[ft] &= em[ft].any(1)
    node_mask = torch.zeros(N, dtype=torch.bool)
    node_mask[K.cpu()] = nm.cpu()
    edge_mask = torch.zeros(N, N, dtype=torch.bool)
    Kc = K.cpu()
    edge_mask[Kc[:, None], Kc[None, :]] = em.cpu()
    s, ix = torch.sort(infl, descending=True)
    cum = torch.cumsum(s, 0) / s.sum()
    final = torch.zeros_like(infl)
    final[ix] = cum
    return node_mask, edge_mask, final.cpu()
