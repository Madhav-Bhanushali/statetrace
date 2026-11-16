"""Attribution graphs: the Graph object, pruning, graph scores, frontend JSON export, reference loading.

Everything here mirrors circuit-tracer (https://github.com/decoderesearch/circuit-tracer, commit 255d989, MIT,
(c) 2024 Michael Hanna and Mateusz Piotrowski; ``circuit_tracer/graph.py`` and ``utils/create_graph_files.py``):
same node order, same ``.pt`` keys, same pruning / influence maths and the same JSON schema, so graphs from either
tool are interchangeable.  ``load_circuit_tracer_graph`` reads circuit-tracer ``.pt`` files without circuit-tracer
being installed.

Node order (rows = targets, columns = sources of ``adjacency_matrix``)::

    [selected features (n_sel), errors (n_layers * n_pos, layer-major), tokens (n_pos), logits (n_logits)]

``A[t, s]`` is the direct effect of source ``s`` on target ``t`` (feature targets: pre-activation; logit targets:
logit minus its mean over the vocabulary), with feature sources already scaled by their activation.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import time
from dataclasses import asdict, dataclass, fields
from typing import Any, NamedTuple

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "LogitTarget",
    "UnifiedConfig",
    "Graph",
    "PruneResult",
    "prune_graph",
    "compute_graph_scores",
    "compute_partial_influences",
    "compute_node_influence",
    "compute_edge_influence",
    "normalize_matrix",
    "create_graph_files",
    "load_circuit_tracer_graph",
    "compare_graphs",
    "total_effects",
    "serve",
]


class LogitTarget(NamedTuple):
    """Token metadata for a logit node (same fields as circuit-tracer's LogitTarget)."""

    token_str: str
    vocab_idx: int


@dataclass
class UnifiedConfig:
    """Same fields as circuit-tracer's ``UnifiedConfig`` (``utils/tl_nnsight_mapping.py``)."""

    n_layers: int
    d_model: int
    d_head: int
    n_heads: int
    d_mlp: int
    d_vocab: int
    tokenizer_name: str
    model_name: str
    original_architecture: str
    n_key_value_heads: int | None = None
    dtype: Any | None = None
    layer_types: list[str] | None = None  # statetrace extra: "full_attention" / "linear_attention" per layer

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_any(cls, cfg) -> "UnifiedConfig":
        if isinstance(cfg, UnifiedConfig):
            return cfg
        d = cfg if isinstance(cfg, dict) else dict(getattr(cfg, "__dict__", {}))
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


class Graph:
    """Attribution graph with circuit-tracer's attributes and ``.pt`` format."""

    def __init__(
        self,
        input_string: str,
        input_tokens: torch.Tensor,
        active_features: torch.Tensor,
        adjacency_matrix: torch.Tensor,
        cfg,
        selected_features: torch.Tensor,
        activation_values: torch.Tensor,
        logit_targets: list[LogitTarget],
        logit_probabilities: torch.Tensor,
        scan_name: str | list[str] | None = None,
        vocab_size: int | None = None,
    ):
        self.cfg = UnifiedConfig.from_any(cfg)
        self.input_string = input_string
        self.input_tokens = input_tokens
        self.active_features = active_features  # [n_active, 3] (layer, pos, feature)
        self.adjacency_matrix = adjacency_matrix
        self.selected_features = selected_features  # indices into active_features, one per feature node
        self.activation_values = activation_values  # [n_active]: node i has activation_values[selected_features[i]]
        self.logit_targets = [LogitTarget(*t) for t in logit_targets]
        self.logit_probabilities = logit_probabilities
        self.vocab_size = vocab_size if vocab_size is not None else self.cfg.d_vocab
        self.scan_name = scan_name
        self.n_pos = len(input_tokens)

    # -- convenience --------------------------------------------------------------------------------
    @property
    def n_features(self) -> int:
        return len(self.selected_features)

    @property
    def n_logits(self) -> int:
        return len(self.logit_targets)

    @property
    def logit_token_ids(self) -> torch.Tensor:
        return torch.tensor([t.vocab_idx for t in self.logit_targets], dtype=torch.long)

    @property
    def selected_activations(self) -> torch.Tensor:
        return self.activation_values[self.selected_features]

    def node_slices(self) -> dict[str, slice]:
        nf, L, T = self.n_features, self.cfg.n_layers, self.n_pos
        return {
            "features": slice(0, nf),
            "errors": slice(nf, nf + L * T),
            "tokens": slice(nf + L * T, nf + L * T + T),
            "logits": slice(nf + L * T + T, nf + L * T + T + self.n_logits),
        }

    def to(self, device):
        self.adjacency_matrix = self.adjacency_matrix.to(device)
        self.active_features = self.active_features.to(device)
        self.logit_probabilities = self.logit_probabilities.to(device)
        return self

    # -- io -----------------------------------------------------------------------------------------
    def to_pt(self, path: str):
        torch.save(
            {
                "input_string": self.input_string,
                "adjacency_matrix": self.adjacency_matrix,
                "cfg": self.cfg,
                "active_features": self.active_features,
                "logit_targets": self.logit_targets,
                "logit_probabilities": self.logit_probabilities,
                "vocab_size": self.vocab_size,
                "input_tokens": self.input_tokens,
                "selected_features": self.selected_features,
                "activation_values": self.activation_values,
                "scan_name": self.scan_name,
            },
            path,
        )

    @staticmethod
    def from_pt(path: str, map_location="cpu") -> "Graph":
        """Load a graph saved by statetrace *or* circuit-tracer (no circuit-tracer install needed)."""
        d = torch.load(path, weights_only=False, map_location=map_location, pickle_module=_RemapPickle)
        if "scan" in d and "scan_name" not in d:
            d["scan_name"] = d.pop("scan")
        lt = d.get("logit_targets")
        if isinstance(lt, torch.Tensor):
            d["logit_targets"] = [LogitTarget("", int(i)) for i in lt.tolist()]
        return Graph(**d)


# circuit-tracer pickles its own LogitTarget / UnifiedConfig classes; map them onto ours when loading.
_REMAP = {
    ("circuit_tracer.attribution.targets", "LogitTarget"): LogitTarget,
    ("circuit_tracer.utils.tl_nnsight_mapping", "UnifiedConfig"): UnifiedConfig,
}


class _RemapUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _REMAP:
            return _REMAP[(module, name)]
        if module.startswith(("circuit_tracer", "transformer_lens")):
            return _Opaque
        return super().find_class(module, name)


class _Opaque(dict):
    """Stand-in for unknown circuit-tracer / TransformerLens classes inside a pickled graph."""

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.update(state)
            self.__dict__.update(state)


class _RemapPickle:
    Unpickler = _RemapUnpickler
    load = pickle.load
    loads = pickle.loads
    dump = pickle.dump
    dumps = pickle.dumps
    HIGHEST_PROTOCOL = pickle.HIGHEST_PROTOCOL
    __name__ = "pickle"


def load_circuit_tracer_graph(path: str) -> Graph:
    return Graph.from_pt(path)


# ------------------------------------------------------------------------------------------------
# Influence / pruning (identical maths to circuit-tracer graph.py)
# ------------------------------------------------------------------------------------------------
def normalize_matrix(matrix: torch.Tensor) -> torch.Tensor:
    normalized = matrix.abs()
    return normalized / normalized.sum(dim=1, keepdim=True).clamp(min=1e-10)


def compute_influence(A: torch.Tensor, logit_weights: torch.Tensor, max_iter: int = 1000):
    current_influence = logit_weights @ A
    influence = current_influence
    iterations = 0
    while current_influence.any():
        if iterations >= max_iter:
            raise RuntimeError(f"Influence computation failed to converge after {iterations} iterations")
        current_influence = current_influence @ A
        influence += current_influence
        iterations += 1
    return influence


def compute_node_influence(adjacency_matrix: torch.Tensor, logit_weights: torch.Tensor):
    return compute_influence(normalize_matrix(adjacency_matrix), logit_weights)


def compute_edge_influence(pruned_matrix: torch.Tensor, logit_weights: torch.Tensor):
    normalized_pruned = normalize_matrix(pruned_matrix)
    pruned_influence = compute_influence(normalized_pruned, logit_weights)
    pruned_influence += logit_weights
    return normalized_pruned * pruned_influence[:, None]


def find_threshold(scores: torch.Tensor, threshold: float):
    sorted_scores = torch.sort(scores, descending=True).values
    cumulative_score = torch.cumsum(sorted_scores, dim=0) / torch.sum(sorted_scores)
    threshold_index = int(torch.searchsorted(cumulative_score, threshold).item())
    n_nonzero = int((sorted_scores > 0).sum().item())
    threshold_index = min(threshold_index, max(n_nonzero - 1, 0))
    return sorted_scores[threshold_index]


class PruneResult(NamedTuple):
    node_mask: torch.Tensor
    edge_mask: torch.Tensor
    cumulative_scores: torch.Tensor


def prune_graph(graph: Graph, node_threshold: float = 0.8, edge_threshold: float = 0.98) -> PruneResult:
    """Keep the nodes / edges carrying ``node_threshold`` / ``edge_threshold`` of the influence on the logits."""
    if not 0.0 <= node_threshold <= 1.0:
        raise ValueError("node_threshold must be between 0.0 and 1.0")
    if not 0.0 <= edge_threshold <= 1.0:
        raise ValueError("edge_threshold must be between 0.0 and 1.0")
    n_tokens, n_logits, n_features = len(graph.input_tokens), len(graph.logit_targets), len(graph.selected_features)
    A = graph.adjacency_matrix
    logit_weights = torch.zeros(A.shape[0], device=A.device)
    logit_weights[-n_logits:] = graph.logit_probabilities.to(A.device)

    node_influence = compute_node_influence(A, logit_weights)
    node_mask = node_influence >= find_threshold(node_influence, node_threshold)
    node_mask[-n_logits - n_tokens :] = True

    pruned_matrix = A.clone()
    pruned_matrix[~node_mask] = 0
    pruned_matrix[:, ~node_mask] = 0
    edge_scores = compute_edge_influence(pruned_matrix, logit_weights)
    edge_mask = edge_scores >= find_threshold(edge_scores.flatten(), edge_threshold)

    old_node_mask = node_mask.clone()
    node_mask[: -n_logits - n_tokens] &= edge_mask[:, : -n_logits - n_tokens].any(0)
    node_mask[:n_features] &= edge_mask[:n_features].any(1)
    while not torch.all(node_mask == old_node_mask):
        old_node_mask[:] = node_mask
        edge_mask[~node_mask] = False
        edge_mask[:, ~node_mask] = False
        node_mask[: -n_logits - n_tokens] &= edge_mask[:, : -n_logits - n_tokens].any(0)
        node_mask[:n_features] &= edge_mask[:n_features].any(1)

    sorted_scores, sorted_indices = torch.sort(node_influence, descending=True)
    cumulative_scores = torch.cumsum(sorted_scores, dim=0) / torch.sum(sorted_scores)
    final_scores = torch.zeros_like(node_influence)
    final_scores[sorted_indices] = cumulative_scores
    return PruneResult(node_mask, edge_mask, final_scores)


def compute_graph_scores(graph: Graph) -> tuple[float, float]:
    """circuit-tracer's (replacement_score, completeness_score).

    replacement: fraction of end-to-end token->logit influence that flows through features rather than errors.
    completeness: influence-weighted fraction of every node's incoming (normalised) edges that are not from errors.
    """
    n_logits, n_tokens, n_features = len(graph.logit_targets), len(graph.input_tokens), len(graph.selected_features)
    error_start = n_features
    error_end = error_start + n_tokens * graph.cfg.n_layers
    token_end = error_end + n_tokens
    A = graph.adjacency_matrix
    logit_weights = torch.zeros(A.shape[0], device=A.device)
    logit_weights[-n_logits:] = graph.logit_probabilities.to(A.device)

    normalized_matrix = normalize_matrix(A)
    node_influence = compute_influence(normalized_matrix, logit_weights)
    token_influence = node_influence[error_end:token_end].sum()
    error_influence = node_influence[error_start:error_end].sum()
    replacement_score = token_influence / (token_influence + error_influence)

    non_error_fractions = 1 - normalized_matrix[:, error_start:error_end].sum(dim=-1)
    output_influence = node_influence + logit_weights
    completeness_score = (non_error_fractions * output_influence).sum() / output_influence.sum()
    return replacement_score.item(), completeness_score.item()


def compute_partial_influences(edge_matrix, logit_p, row_to_node_index, max_iter: int = 128, device=None):
    """Influence of every node from a partially computed edge matrix (power iteration; as circuit-tracer)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    normalized_matrix = torch.empty_like(edge_matrix, device=device).copy_(edge_matrix)
    normalized_matrix = normalized_matrix.abs_()
    normalized_matrix /= normalized_matrix.sum(dim=1, keepdim=True).clamp(min=1e-8)
    influences = torch.zeros(edge_matrix.shape[1], device=normalized_matrix.device)
    prod = torch.zeros(edge_matrix.shape[1], device=normalized_matrix.device)
    prod[-len(logit_p) :] = logit_p.to(device)
    row_to_node_index = row_to_node_index.to(device)
    for _ in range(max_iter):
        prod = prod[row_to_node_index] @ normalized_matrix
        if not prod.any():
            break
        influences += prod
    else:
        raise RuntimeError("Failed to converge")
    return influences


def total_effects(graph: Graph, logit_index: int = 0, max_iter: int = 1000) -> torch.Tensor:
    """Signed total effect of every node on logit ``logit_index`` through all feature paths.

    ``a (I + N + N^2 + ...)`` with ``a = A[logit]`` and ``N[i, j] = A[i, j] / act_i`` for feature rows ``i`` (0 for
    other rows): in the frozen replacement model, scaling source ``s`` by ``(1 - eps)`` changes the demeaned logit by
    ``-eps * total[s]`` to first order (features respond with slope 1 above threshold).
    """
    A = graph.adjacency_matrix.double().cpu()
    nf = graph.n_features
    acts = graph.selected_activations.double().cpu()
    N = torch.zeros_like(A)
    N[:nf] = A[:nf] / acts[:, None]
    a = A[A.shape[0] - graph.n_logits + logit_index].clone()
    cur, tot = a.clone(), a.clone()
    for _ in range(max_iter):
        cur = cur @ N
        if not cur.any():
            break
        tot += cur
    else:
        raise RuntimeError("total effect did not converge (graph not a DAG?)")
    return tot


# ------------------------------------------------------------------------------------------------
# Comparison of two graphs on the same prompt (e.g. statetrace vs circuit-tracer)
# ------------------------------------------------------------------------------------------------
def _node_keys(g: Graph) -> list[tuple]:
    keys: list[tuple] = []
    af = g.active_features[g.selected_features].tolist()
    keys += [("f", int(l), int(p), int(f)) for l, p, f in af]
    keys += [("e", l, p) for l in range(g.cfg.n_layers) for p in range(g.n_pos)]
    keys += [("t", p) for p in range(g.n_pos)]
    keys += [("l", int(t.vocab_idx)) for t in g.logit_targets]
    return keys


def compare_graphs(ours: Graph, ref: Graph) -> dict:
    """Edge agreement on the nodes both graphs share (features matched by (layer, pos, feature id))."""
    if not torch.equal(ours.input_tokens.cpu(), ref.input_tokens.cpu()):
        raise ValueError("graphs are for different token sequences")
    ko, kr = _node_keys(ours), _node_keys(ref)
    ir = {k: i for i, k in enumerate(kr)}
    common_o = [i for i, k in enumerate(ko) if k in ir]
    common_r = [ir[ko[i]] for i in common_o]
    io_t, ir_t = torch.tensor(common_o), torch.tensor(common_r)
    Ao = ours.adjacency_matrix.cpu().double()[io_t][:, io_t]
    Ar = ref.adjacency_matrix.cpu().double()[ir_t][:, ir_t]
    mask = (Ao != 0) | (Ar != 0)
    x, y = Ao[mask], Ar[mask]
    pearson = torch.corrcoef(torch.stack([x, y]))[0, 1].item() if x.numel() > 1 else float("nan")
    rel = ((x - y).norm() / y.norm().clamp(min=1e-30)).item()
    feats_o = {k for k in ko if k[0] == "f"}
    feats_r = {k for k in kr if k[0] == "f"}
    act_o = {("f",) + tuple(map(int, r)): float(v) for r, v in zip(ours.active_features.tolist(), ours.activation_values)}
    act_r = {("f",) + tuple(map(int, r)): float(v) for r, v in zip(ref.active_features.tolist(), ref.activation_values)}
    shared_active = set(act_o) & set(act_r)
    act_err = max((abs(act_o[k] - act_r[k]) / max(abs(act_r[k]), 1e-6) for k in shared_active), default=0.0)
    return {
        "n_nodes_ours": len(ko),
        "n_nodes_ref": len(kr),
        "n_common_nodes": len(common_o),
        "n_active_ours": len(act_o),
        "n_active_ref": len(act_r),
        "active_jaccard": len(shared_active) / max(len(set(act_o) | set(act_r)), 1),
        "max_rel_activation_err": act_err,
        "selected_jaccard": len(feats_o & feats_r) / max(len(feats_o | feats_r), 1),
        "logits_equal": [t.vocab_idx for t in ours.logit_targets] == [t.vocab_idx for t in ref.logit_targets],
        "max_abs_logit_prob_diff": (ours.logit_probabilities.cpu() - ref.logit_probabilities.cpu()).abs().max().item()
        if len(ours.logit_targets) == len(ref.logit_targets) else float("nan"),
        "n_edges_compared": int(mask.sum()),
        "pearson_r": pearson,
        "rel_l2_err": rel,
    }


# ------------------------------------------------------------------------------------------------
# Frontend JSON (same schema as circuit-tracer create_graph_files / frontend.graph_models)
# ------------------------------------------------------------------------------------------------
def _process_token(token: str) -> str:
    return token.replace("\n", "⏎").replace("\t", "→").replace("\r", "↵")


def _cantor(x: int, y: int) -> int:
    return (x + y) * (x + y + 1) // 2 + y


def _node(node_id, feature, layer, ctx_idx, feature_type, jsNodeId, token_prob=0.0, is_target_logit=False,
          clerp="", influence=None, activation=None) -> dict:
    return {
        "node_id": node_id, "feature": feature, "layer": layer, "ctx_idx": ctx_idx, "feature_type": feature_type,
        "token_prob": token_prob, "is_target_logit": is_target_logit, "run_idx": 0, "reverse_ctx_idx": 0,
        "jsNodeId": jsNodeId, "clerp": clerp, "influence": influence, "activation": activation,
    }


def _create_nodes(graph: Graph, node_mask, cumulative_scores) -> dict[int, dict]:
    nodes = {}
    n_features, layers = len(graph.selected_features), graph.cfg.n_layers
    error_end = n_features + graph.n_pos * layers
    token_end = error_end + len(graph.input_tokens)
    for node_idx in node_mask.nonzero().flatten().tolist():
        infl = float(cumulative_scores[node_idx])
        if node_idx < n_features:
            layer, pos, feat = graph.active_features[graph.selected_features[node_idx]].tolist()
            act = float(graph.activation_values[graph.selected_features[node_idx]])
            nodes[node_idx] = _node(f"{layer}_{feat}_{pos}", _cantor(layer, feat), str(layer), pos,
                                    "cross layer transcoder", f"{layer}_{feat}-0", influence=infl, activation=act)
        elif node_idx < error_end:
            layer, pos = divmod(node_idx - n_features, graph.n_pos)
            nodes[node_idx] = _node(f"{layer}_-1_{pos}", -1, str(layer), pos, "mlp reconstruction error",
                                    f"{layer}_-1-{pos}", influence=infl)
        elif node_idx < token_end:
            pos = node_idx - error_end
            vocab_idx = int(graph.input_tokens[pos])
            nodes[node_idx] = _node(f"E_{vocab_idx}_{pos}", pos, "E", pos, "embedding", f"E_{vocab_idx}-{pos}",
                                    influence=infl)
        else:
            pos = node_idx - token_end
            token, vocab_idx = graph.logit_targets[pos]
            prob = float(graph.logit_probabilities[pos])
            layer = str(layers + 1)
            nodes[node_idx] = _node(f"{layer}_{vocab_idx}_{graph.n_pos - 1}", int(vocab_idx), layer, graph.n_pos - 1,
                                    "logit", f"L_{vocab_idx}-{graph.n_pos - 1}", token_prob=prob,
                                    is_target_logit=pos == 0, clerp=f'Output "{token}" (p={prob:.3f})')
    return nodes


def create_graph_files(graph_or_path: Graph | str, slug: str, output_path: str, scan_name=None,
                       node_threshold: float = 0.8, edge_threshold: float = 0.98, tokenizer=None) -> dict:
    """Prune ``graph`` and write ``<output_path>/<slug>.json`` + ``graph-metadata.json`` for the frontend.

    Returns a small summary dict (node / link counts, scores)."""
    t0 = time.time()
    graph = graph_or_path if isinstance(graph_or_path, Graph) else Graph.from_pt(graph_or_path)
    os.makedirs(output_path, exist_ok=True)
    scan_name = scan_name if scan_name is not None else graph.scan_name
    if scan_name is None:
        raise ValueError("Neither scan_name nor graph.scan_name was set.")
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(graph.cfg.tokenizer_name)

    # Pruning sorts the dense [N, N] edge-score matrix. Large graphs (all active features kept) can exceed a
    # shared GPU's budget, so fall back to CPU on OOM instead of failing.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        graph.to(device)
        node_mask, edge_mask, cumulative_scores = (t.cpu() for t in prune_graph(graph, node_threshold, edge_threshold))
    except torch.OutOfMemoryError:
        graph.to("cpu")
        torch.cuda.empty_cache()
        node_mask, edge_mask, cumulative_scores = (t.cpu() for t in prune_graph(graph, node_threshold, edge_threshold))
    graph.to("cpu")

    nodes = _create_nodes(graph, node_mask, cumulative_scores)
    dsts, srcs = edge_mask.numpy().nonzero()
    weights = graph.adjacency_matrix.numpy()[dsts, srcs].tolist()
    links = [{"source": nodes[s]["node_id"], "target": nodes[d]["node_id"], "weight": w}
             for s, d, w in zip(srcs.tolist(), dsts.tolist(), weights) if s in nodes and d in nodes]
    connected = {e["source"] for e in links} | {e["target"] for e in links}
    used_nodes = [n for n in nodes.values() if n["node_id"] in connected or n["feature_type"] in ("embedding", "logit")]

    if isinstance(scan_name, list):
        transcoder_list = scan_name
        scan_name = "custom-" + str(hash("-".join(transcoder_list)))
    else:
        transcoder_list = []
    metadata = {
        "slug": slug, "scan": scan_name, "transcoder_list": transcoder_list,
        "prompt_tokens": [tokenizer.decode(int(t)) for t in graph.input_tokens],
        "prompt": graph.input_string, "node_threshold": node_threshold, "schema_version": 1,
    }
    model = {"metadata": metadata,
             "qParams": {"pinnedIds": [], "supernodes": [], "linkType": "both", "clickedId": "", "sg_pos": ""},
             "nodes": used_nodes, "links": links}
    with open(os.path.join(output_path, f"{slug}.json"), "w") as f:
        json.dump(model, f, indent=2)

    meta_path = os.path.join(output_path, "graph-metadata.json")
    meta = {"graphs": []}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    meta["graphs"] = [g for g in meta["graphs"] if g["slug"] != slug] + [metadata]
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info("wrote %s/%s.json (%d nodes, %d links) in %.2fs", output_path, slug, len(used_nodes), len(links),
                time.time() - t0)
    return {"n_nodes": len(used_nodes), "n_links": len(links)}


def serve(data_dir: str, port: int = 8032, host: str = "127.0.0.1", features_dir: str | None = None):
    """Serve the frontend for graphs written by :func:`create_graph_files` (thin wrapper, see statetrace.frontend)."""
    from statetrace.frontend import serve as _serve

    return _serve(data_dir, features_dir=features_dir, port=port, host=host)


if __name__ == "__main__":  # python -m statetrace.graph <data_dir> [port]
    import sys

    logging.basicConfig(level=logging.INFO)
    srv = serve(sys.argv[1], port=int(sys.argv[2]) if len(sys.argv) > 2 else 8032)
    print(f"serving {sys.argv[1]} on http://127.0.0.1:{srv.port}/index.html  (Ctrl-C to stop)", flush=True)
    try:
        srv.thread.join()
    except KeyboardInterrupt:
        srv.stop()
