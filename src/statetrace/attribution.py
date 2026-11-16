"""Attribution graphs for the frozen replacement model (circuit-tracer's algorithm on HF transformers 5).

Phases (as ``circuit_tracer/attribution/attribute_*.py``):
  0. clean run + transcoder components (``ReplacementModel.setup_attribution``)
  1. linearised forward on ``batch_size`` copies, autograd graph retained
  2. logit targets: salient logits (top-k until cumulative prob >= desired_logit_prob) with demeaned unembeddings
  3. logit rows: one backward with the demeaned unembedding injected at the final normed residual (last position)
  4. feature rows: the encoder vector injected at the feature's MLP input; all features in index order, or, with
     ``max_feature_nodes``, in order of (partial) influence on the logits, re-ranked every ``update_interval`` batches
  5. package a ``Graph`` (node order: features, errors, tokens, logits; rows = targets, cols = sources)

Each backward returns d target / d (write point) for the token embeddings and every MLP-output write; contracting
with the activation-scaled decoder vectors, error vectors and token embeddings gives the direct effects (edges).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import NamedTuple

import torch
from tqdm import tqdm

from statetrace.graph import Graph, LogitTarget, compute_partial_influences
from statetrace.replacement import AttributionContext, ReplacementModel

logger = logging.getLogger("statetrace.attribution")

__all__ = ["attribute", "AttributionTargets", "CustomTarget", "AttributionEngine"]


class CustomTarget(NamedTuple):
    token_str: str
    prob: float
    vec: torch.Tensor


class AttributionTargets:
    """Logit targets (circuit-tracer ``attribution/targets.py`` semantics): None -> salient logits; a tensor of token
    ids; a list of single-token strings; or a list of ``CustomTarget`` / (str, prob, vec) with arbitrary directions."""

    def __init__(self, attribution_targets, logits: torch.Tensor, unembed_proj: torch.Tensor, tokenizer,
                 max_n_logits: int = 10, desired_logit_prob: float = 0.95):
        self.tokenizer = tokenizer
        logits = logits.float()
        V = logits.shape[0]
        W = unembed_proj if unembed_proj.shape[0] == V else unembed_proj.T  # -> [V, d]
        if attribution_targets is None:
            probs = torch.softmax(logits, -1)
            top_p, top_idx = torch.topk(probs, max_n_logits)
            cutoff = int(torch.searchsorted(torch.cumsum(top_p, 0), desired_logit_prob)) + 1
            idx = top_idx[:cutoff]
        elif isinstance(attribution_targets, torch.Tensor):
            idx = attribution_targets.to(logits.device).long()
            if (idx < 0).any() or (idx >= V).any():
                raise ValueError("token indices out of range")
        elif isinstance(attribution_targets, Sequence) and len(attribution_targets) and isinstance(
                attribution_targets[0], str):
            ids = []
            for s in attribution_targets:
                enc = tokenizer.encode(s, add_special_tokens=False)
                if len(enc) != 1:
                    raise ValueError(f"{s!r} is {len(enc)} tokens; each target must be one token")
                ids.append(enc[0])
            idx = torch.tensor(ids, device=logits.device)
        elif isinstance(attribution_targets, Sequence) and len(attribution_targets):
            ts = [t if isinstance(t, CustomTarget) else CustomTarget(*t) for t in attribution_targets]
            self.logit_targets = [LogitTarget(t.token_str, V + i) for i, t in enumerate(ts)]
            self.logit_probabilities = torch.tensor([float(t.prob) for t in ts], device=logits.device)
            self.logit_vectors = torch.stack([t.vec.to(W.device, W.dtype) for t in ts])
            return
        else:
            raise TypeError(f"unsupported attribution_targets {type(attribution_targets)}")
        probs = torch.softmax(logits, -1)
        self.logit_probabilities = probs[idx]
        self.logit_vectors = W[idx] - W.mean(0, keepdim=True)
        self.logit_targets = [LogitTarget(tokenizer.decode(int(i)), int(i)) for i in idx.tolist()]

    def __len__(self):
        return len(self.logit_targets)

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size


class AttributionEngine:
    """Batched direct-effect rows from the linearised forward (one backward pass per batch of target nodes)."""

    def __init__(self, model: ReplacementModel, ctx: AttributionContext, batch_size: int):
        self.model, self.ctx, self.batch_size = model, ctx, batch_size
        self.lg = model.build_linear_graph(ctx, batch_size)
        self.L, self.T = ctx.n_layers, ctx.n_pos
        self.n_active = ctx.activation_matrix._nnz()
        self.row_size = self.n_active + (self.L + 1) * self.T
        fl = ctx.feat_layers
        bounds = torch.searchsorted(fl, torch.arange(self.L + 1, device=fl.device))
        self.feat_slices = [slice(int(bounds[l]), int(bounds[l + 1])) for l in range(self.L)]
        self.err_offset = self.n_active
        self.tok_offset = self.n_active + self.L * self.T

    def compute_batch(self, layers: torch.Tensor, positions: torch.Tensor, inject_values: torch.Tensor,
                      return_bias: bool = False):
        """Rows for target nodes reading at ``reads[layers]`` (layer == n_layers: final residual), position
        ``positions``, along ``inject_values`` ([b, d]).  Returns [b, row_size] (and the bias contribution [b])."""
        b = len(layers)
        assert b <= self.batch_size
        lg, ctx = self.lg, self.ctx
        layers, positions = layers.to(lg.embed.device), positions.to(lg.embed.device)
        bidx = torch.arange(b, device=layers.device)
        outs, gos = [], []
        for r in sorted(set(layers.tolist())):
            m = layers == r
            g = torch.zeros_like(lg.reads[r])
            g[bidx[m], positions[m]] = inject_values[m].to(g.dtype)
            outs.append(lg.reads[r])
            gos.append(g)
        maxl = int(layers.max())
        inputs = [lg.embed] + lg.writes[: min(maxl, self.L)]
        grads = torch.autograd.grad(outs, inputs, gos, retain_graph=True, allow_unused=True)
        B = lg.batch_size
        rows = torch.zeros(B, self.row_size, device=lg.embed.device, dtype=torch.float32)
        bias = torch.zeros(B, device=lg.embed.device, dtype=torch.float32)
        ge = grads[0]
        if ge is not None:
            rows[:, self.tok_offset:self.tok_offset + self.T] = torch.einsum("btd,td->bt", ge.float(),
                                                                              ctx.token_vectors.float())
        for l, g in enumerate(grads[1:]):
            if g is None:
                continue
            g = g.float()
            o = self.err_offset + l * self.T
            rows[:, o:o + self.T] = torch.einsum("btd,td->bt", g, ctx.error_vectors[l].float())
            sl = self.feat_slices[l]
            if sl.stop > sl.start:
                S = torch.matmul(g, ctx.decoder_vecs[sl].float().T)  # [B, T, n_l]
                pos = ctx.feat_pos[sl]
                rows[:, sl] = S.gather(1, pos.view(1, 1, -1).expand(B, 1, -1)).squeeze(1)
            if return_bias:
                bias += torch.einsum("btd,td->b", g, ctx.bias_vectors[l].float())
        if return_bias:
            return rows[:b], bias[:b]
        return rows[:b]


def attribute(prompt, model: ReplacementModel, *, attribution_targets=None, max_n_logits: int = 10,
              desired_logit_prob: float = 0.95, batch_size: int = 64, max_feature_nodes: int | None = None,
              verbose: bool = False, update_interval: int = 4, return_extras: bool = False):
    """Compute the (unpruned, dense) attribution graph of ``prompt`` (see module docstring).

    With ``return_extras=True`` also returns a dict with, per graph row, the target value (feature pre-activation /
    demeaned logit), the bias contribution (b_enc + transcoder b_dec + position-0 MLP writes, propagated) and timing,
    so that ``A.sum(1) + bias == target`` (completeness) can be checked.
    """
    if verbose:
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            logger.addHandler(logging.StreamHandler())
    t_start = time.time()
    timing = {}
    input_ids = model.ensure_tokenized(prompt)
    ctx = model.setup_attribution(input_ids)
    am = ctx.activation_matrix
    feat_layers, feat_pos = ctx.feat_layers.cpu(), ctx.feat_pos.cpu()
    n_layers, n_pos, _ = am.shape
    total_active = am._nnz()
    timing["setup"] = time.time() - t_start
    logger.info(f"Phase 0: {total_active} active features ({timing['setup']:.2f}s)")

    t = time.time()
    eng = AttributionEngine(model, ctx, batch_size)
    timing["forward"] = time.time() - t

    targets = AttributionTargets(attribution_targets, ctx.logits[0, -1], model.unembed_weight, model.tokenizer,
                                 max_n_logits=max_n_logits, desired_logit_prob=desired_logit_prob)
    logit_offset = total_active + (n_layers + 1) * n_pos
    n_logits = len(targets)
    total_nodes = logit_offset + n_logits
    max_feature_nodes = min(max_feature_nodes or total_active, total_active)
    edge_matrix = torch.zeros(max_feature_nodes + n_logits, total_nodes)
    row_to_node_index = torch.zeros(max_feature_nodes + n_logits, dtype=torch.int32)
    row_bias = torch.zeros(max_feature_nodes + n_logits, dtype=torch.float64)

    t = time.time()
    for i in range(0, n_logits, batch_size):
        vecs = targets.logit_vectors[i:i + batch_size]
        rows, bias = eng.compute_batch(torch.full((vecs.shape[0],), n_layers), torch.full((vecs.shape[0],), n_pos - 1),
                                       vecs, return_bias=True)
        edge_matrix[i:i + vecs.shape[0], :logit_offset] = rows.cpu()
        row_bias[i:i + vecs.shape[0]] = bias.double().cpu()
        row_to_node_index[i:i + vecs.shape[0]] = torch.arange(i, i + vecs.shape[0]) + logit_offset
    timing["logits"] = time.time() - t

    t = time.time()
    st = n_logits
    visited = torch.zeros(total_active, dtype=torch.bool)
    n_visited = 0
    pbar = tqdm(total=max_feature_nodes, desc="Feature influence computation", disable=not verbose)
    while n_visited < max_feature_nodes:
        if max_feature_nodes == total_active:
            pending = torch.arange(total_active)
        else:
            influences = compute_partial_influences(edge_matrix[:st], targets.logit_probabilities,
                                                    row_to_node_index[:st])
            feature_rank = torch.argsort(influences[:total_active], descending=True).cpu()
            queue_size = min(update_interval * batch_size, max_feature_nodes - n_visited)
            pending = feature_rank[~visited[feature_rank]][:queue_size]
        for idx_batch in [pending[i:i + batch_size] for i in range(0, len(pending), batch_size)]:
            n_visited += len(idx_batch)
            rows, bias = eng.compute_batch(feat_layers[idx_batch], feat_pos[idx_batch],
                                           ctx.encoder_vecs[idx_batch.to(ctx.encoder_vecs.device)], return_bias=True)
            end = st + rows.shape[0]
            edge_matrix[st:end, :logit_offset] = rows.cpu()
            row_bias[st:end] = bias.double().cpu()
            row_to_node_index[st:end] = idx_batch.to(torch.int32)
            visited[idx_batch] = True
            st = end
            pbar.update(len(idx_batch))
    pbar.close()
    timing["features"] = time.time() - t
    del eng

    selected_features = torch.where(visited)[0]
    if max_feature_nodes < total_active:
        col_read = torch.cat([selected_features, torch.arange(total_active, total_nodes)])
        edge_matrix = edge_matrix[:, col_read]
    order = row_to_node_index.argsort()
    edge_matrix, row_bias, row_nodes = edge_matrix[order], row_bias[order], row_to_node_index[order]
    n = edge_matrix.shape[1]
    full = torch.zeros(n, n)
    full[:max_feature_nodes] = edge_matrix[:max_feature_nodes]
    full[-n_logits:] = edge_matrix[max_feature_nodes:]

    graph = Graph(
        input_string=model.tokenizer.decode(input_ids.tolist()),
        input_tokens=input_ids.cpu(),
        logit_targets=targets.logit_targets,
        logit_probabilities=targets.logit_probabilities.cpu(),
        vocab_size=targets.vocab_size,
        active_features=am.indices().T.cpu(),
        activation_values=am.values().cpu(),
        selected_features=selected_features,
        adjacency_matrix=full,
        cfg=model.cfg,
        scan_name=model.scan_name,
    )
    timing["total"] = time.time() - t_start
    logger.info(f"Attribution completed in {timing['total']:.2f}s ({timing})")
    if not return_extras:
        return graph

    # per-row target values and bias terms, in graph row order (features then logits)
    feat_rows = row_nodes[:max_feature_nodes].long()
    b_enc = ctx.b_enc.double().cpu()[feat_rows]
    lv = targets.logit_vectors.double()
    final = ctx.cache["final"][-1].double()
    target_logit = (lv @ final).cpu()
    extras = {
        "feature_rows": feat_rows,
        "feature_target": ctx.pre_activations.double().cpu()[feat_rows],
        "feature_bias": row_bias[:max_feature_nodes] + b_enc,
        "logit_target": target_logit,
        "logit_bias": row_bias[max_feature_nodes:],
        "timing": timing,
        "ctx": ctx,
    }
    return graph, extras
