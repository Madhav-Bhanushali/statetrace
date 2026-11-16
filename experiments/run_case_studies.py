"""Qwen3.5-0.8B case studies: attribution graphs + analyses on experiments/case_study_prompts.json ("selected").

  python experiments/run_case_studies.py runs/transcoders/qwen35_plt16k_k48/ckpt_000399M [--out runs/qwen35]
         [--only 0,10] [--gpu-gb 14.5]

Per prompt i (resumable: skipped if <out>/prompts/p{i:02d}/summary.json exists):
  attribution with ALL active features (max_n_logits=10, desired_logit_prob=0.95), completeness check,
  replacement / completeness scores, pruning (0.8 / 0.98), viewer JSON (gzipped) in <out>/viewer,
  graph restricted to pruned nodes (graph_pruned.pt),
  analysis_common.layer_mass / path_mass (mixer allocation by mixer_write_norms)  -- same code as for Qwen3,
  exact GDN-only / attention-only / mixed path split (qwen35_paths),
  effective-attention head summaries (+ maps for induction / two-hop / few-shot prompts),
  faithfulness (real model + frozen replacement model) on experiments/faithfulness_subset.json prompts.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

MAP_CATEGORIES = {"induction", "twohop", "multilingual", "completion"}


def _dev_try(fn, *args, **kw):
    """Run fn(device='cuda') and fall back to CPU on OOM."""
    if torch.cuda.is_available():
        try:
            return fn(*args, device="cuda", **kw)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
    return fn(*args, device="cpu", **kw)


def graph_scores(graph, device="cpu"):
    from statetrace.graph import compute_graph_scores

    g_dev = graph.adjacency_matrix
    graph.adjacency_matrix = g_dev.to(device)
    try:
        return compute_graph_scores(graph)
    finally:
        graph.adjacency_matrix = g_dev


def head_summaries(maps: dict, tokens: list[int], layer_types: dict, keep_maps: bool):
    """Per (layer, head): share of |pattern| mass of the last position on tokens >= 4 back, mean distance, and an
    induction score (mass from position t on the token right after an earlier occurrence of token t)."""
    T = len(tokens)
    rows, kept = [], {}
    prev = {}
    ind_targets = {}
    for t, tok in enumerate(tokens):
        if t >= 1 and tok in prev:
            ind_targets[t] = [p + 1 for p in prev[tok] if p + 1 < t]
        prev.setdefault(tok, []).append(t)
    dist = torch.arange(T)
    for l, P in maps.items():
        P = P[0].abs().float().cpu()  # [H, T, T]
        P = P / P.sum(-1, keepdim=True).clamp(min=1e-30)
        last = P[:, -1, 1:]  # ignore the dummy position 0
        d_last = (T - 1 - dist[1:]).float()
        for h in range(P.shape[0]):
            ind = [float(P[h, t, ss].sum()) for t, ss in ind_targets.items() if ss]
            rows.append(dict(layer=l, head=h, type=layer_types[l],
                             last_far_mass=float(last[h][d_last >= 4].sum()),
                             last_mean_distance=float((last[h] * d_last).sum() / last[h].sum().clamp(min=1e-30)),
                             last_self_mass=float(last[h][-1]),
                             induction_score=(sum(ind) / len(ind)) if ind else None))
        if keep_maps:
            kept[l] = P
    return rows, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--out", default="runs/qwen35")
    ap.add_argument("--only", default=None, help="comma-separated prompt indices")
    ap.add_argument("--gpu-gb", type=float, default=14.5)
    ap.add_argument("--no-paths", action="store_true")
    ap.add_argument("--no-prefix", action="store_true", help="trace the raw prompt (no prepended special token)")
    ap.add_argument("--faith-all", action="store_true", help="faithfulness on all prompts, not the shared subset")
    ap.add_argument("--top-k", type=int, default=None, help="ablations per prompt (default: subset file)")
    a = ap.parse_args()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(a.gpu_gb / (torch.cuda.get_device_properties(0).total_memory / 2**30))

    import analysis_common as AC
    import qwen35_paths as QP
    import statetrace.graph as G
    from faithfulness import feature_table, run_faithfulness, summarize
    from statetrace.attribution import attribute
    from statetrace.frozen import effective_attention_maps
    from statetrace.replacement import ReplacementModel, hf_torch_reference

    out = ROOT / a.out
    (out / "prompts").mkdir(parents=True, exist_ok=True)
    (out / "viewer").mkdir(parents=True, exist_ok=True)
    (out / "maps").mkdir(parents=True, exist_ok=True)
    cases = json.load(open(ROOT / "experiments" / "case_study_prompts.json"))["selected"]
    fsub = json.load(open(ROOT / "experiments" / "faithfulness_subset.json"))
    faith_idx, top_k = set(fsub["indices"]), int(fsub["top_k"])
    if a.faith_all:
        faith_idx = set(range(len(cases)))
    if a.top_k is not None:
        top_k = a.top_k
    todo = range(len(cases)) if a.only is None else [int(x) for x in a.only.split(",")]

    t0 = time.time()
    rm = ReplacementModel.from_pretrained(a.model, ROOT / a.ckpt if not Path(a.ckpt).is_absolute() else a.ckpt,
                                          dtype=torch.float32)
    layer_types = AC.layer_types_of(rm.model)
    print(f"loaded in {time.time() - t0:.1f}s; layer types: {''.join('G' if v == 'gdn' else 'A' for v in layer_types.values())}",
          flush=True)
    rm.prepend_special = not a.no_prefix
    decoder_fn = lambda l, f: rm.transcoders[l]._get_decoder_vectors(f.cpu())  # noqa: E731

    for i in todo:
        case = cases[i]
        pdir = out / "prompts" / f"p{i:02d}"
        if (pdir / "summary.json").exists():
            print(f"[{i}] done already, skipping", flush=True)
            continue
        pdir.mkdir(parents=True, exist_ok=True)
        try:
            res = run_one(i, case, rm, a, AC, QP, G, attribute, effective_attention_maps, hf_torch_reference,
                          feature_table, run_faithfulness, summarize, layer_types, decoder_fn, out, pdir,
                          i in faith_idx, top_k)
            json.dump(res, open(pdir / "summary.json.tmp", "w"), indent=1, default=float)
            (pdir / "summary.json.tmp").rename(pdir / "summary.json")
            print(f"[{i}] OK {res['timing']['total']:.0f}s  p={res['target_prob']:.3f} nf={res['n_features']} "
                  f"repl={res['replacement_score']:.3f} compl={res['completeness_score']:.3f} "
                  f"cross={res['path_mass']['cross_position']:.3f} "
                  f"gdn/attn/mixed={[round(v, 3) for v in res.get('exact_paths', {}).get('cross_split', {}).values()]} "
                  f"faith={res.get('faithfulness', {}).get('real', {}).get('spearman_total_vs_demeaned')}", flush=True)
        except Exception:
            traceback.print_exc()
            (pdir / "error.txt").write_text(traceback.format_exc())
            print(f"[{i}] FAILED", flush=True)
        torch.cuda.empty_cache()
    print(f"all done in {(time.time() - t0) / 60:.1f} min", flush=True)


def run_one(i, case, rm, a, AC, QP, G, attribute, effective_attention_maps, hf_torch_reference, feature_table,
            run_faithfulness, summarize, layer_types, decoder_fn, out, pdir, do_faith, top_k):
    timing = {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_all = t = time.time()
    prompt = case["prompt"]
    g, ex = attribute(prompt, rm, max_n_logits=10, desired_logit_prob=0.95, batch_size=64, max_feature_nodes=None,
                      return_extras=True)
    exp_top = case["qwen35_0p8b"]["top1"]
    top_tok = rm.tokenizer.decode([int(g.logit_targets[0].vocab_idx)])
    targets_arg, forced = None, False
    if top_tok != exp_top:  # the prepended <|im_end|> can change the top token: force logit 0 = expected answer
        enc = rm.tokenizer.encode(exp_top, add_special_tokens=False)
        assert len(enc) == 1, (exp_top, enc)
        ids = enc + [int(t.vocab_idx) for t in g.logit_targets if int(t.vocab_idx) != enc[0]]
        targets_arg, forced = torch.tensor(ids), True
        del g, ex
        g, ex = attribute(prompt, rm, attribution_targets=targets_arg, max_n_logits=10, desired_logit_prob=0.95,
                          batch_size=64, max_feature_nodes=None, return_extras=True)
        top_tok = rm.tokenizer.decode([int(g.logit_targets[0].vocab_idx)])
    timing["attribution"] = time.time() - t
    ctx = ex["ctx"]
    A = g.adjacency_matrix.double()
    nl, nf = g.n_logits, g.n_features
    d_l = A[-nl:].sum(1) + ex["logit_bias"] - ex["logit_target"]
    logit_err = float((d_l.abs() / ex["logit_target"].abs()).max())
    d_f = A[:nf].sum(1) + ex["feature_bias"] - ex["feature_target"]
    big = ex["feature_target"].abs() > 0.1 * ex["feature_target"].abs().median()
    feat_err = float((d_f.abs() / ex["feature_target"].abs())[big].max())
    del A, d_f
    res = dict(index=i, category=case["category"], prompt=prompt, expected=case["expected"],
               logit0_token=top_tok, logit0_matches_top1=(top_tok == exp_top), forced_logit0=forced,
               target_prob=float(g.logit_probabilities[0]), n_logits=nl, n_tokens=len(g.input_tokens),
               n_features=nf, logit_completeness_max_rel_err=logit_err,
               feature_completeness_max_rel_err=feat_err)

    t = time.time()
    rs, cs = _dev_try(graph_scores, g)
    res["replacement_score"], res["completeness_score"] = rs, cs
    timing["scores"] = time.time() - t

    t = time.time()
    node_mask, edge_mask, cum = _dev_try(lambda graph, device: QP.fast_prune(graph, device=device), g)
    timing["prune"] = time.time() - t
    res["pruned"] = dict(n_nodes=int(node_mask.sum()), n_feature_nodes=int(node_mask[:nf].sum()),
                         n_edges=int(edge_mask.sum()))

    # viewer files (create_graph_files prunes internally; hand it the result we already have)
    t = time.time()
    slug = f"qwen35-p{i:02d}-{case['category']}"
    orig = G.prune_graph
    G.prune_graph = lambda *_a, **_k: G.PruneResult(node_mask, edge_mask, cum)
    try:
        vf = G.create_graph_files(g, slug, str(out / "viewer"), scan_name=rm.scan_name or "statetrace-qwen35-plt16k",
                                  tokenizer=rm.tokenizer)
    finally:
        G.prune_graph = orig
    jp = out / "viewer" / f"{slug}.json"
    with open(jp, "rb") as fi, gzip.open(str(jp) + ".gz", "wb", compresslevel=6) as fo:
        shutil.copyfileobj(fi, fo)
    jp.unlink()
    res["viewer"] = dict(vf, file=str((out / "viewer" / f"{slug}.json.gz").relative_to(ROOT)))
    timing["viewer"] = time.time() - t

    # graph restricted to the pruned nodes (all error / token / logit nodes kept)
    t = time.time()
    keep_f = node_mask[:nf].nonzero().flatten()
    idx = torch.cat([keep_f, torch.arange(nf, g.adjacency_matrix.shape[0])])
    sub = G.Graph(input_string=g.input_string, input_tokens=g.input_tokens, active_features=g.active_features,
                  adjacency_matrix=g.adjacency_matrix[idx][:, idx].contiguous(), cfg=g.cfg,
                  selected_features=g.selected_features[keep_f], activation_values=g.activation_values,
                  logit_targets=g.logit_targets, logit_probabilities=g.logit_probabilities,
                  scan_name=g.scan_name, vocab_size=g.vocab_size)
    sub.to_pt(str(pdir / "graph_pruned.pt"))
    del sub
    timing["save"] = time.time() - t

    # shared analyses (identical code for Qwen3)
    t = time.time()
    res["layer_mass"] = _dev_try(AC.layer_mass, g)
    mw = AC.mixer_write_norms(rm.model, g.input_tokens)
    res["path_mass"] = _dev_try(lambda graph, device: AC.path_mass(graph, layer_types, mw, device=device), g)
    timing["shared_analysis"] = time.time() - t

    # exact GDN-only / attention-only split
    if not a.no_paths:
        t = time.time()
        tg = QP.logit_targets_like(rm, ctx, attribution_targets=targets_arg)
        assert [t.vocab_idx for t in tg.logit_targets] == [t.vocab_idx for t in g.logit_targets]
        lv = tg.logit_vectors
        # backend sanity: unmasked PathMaskBackend reproduces the graph (logit rows + a few feature rows)
        chk_rows = torch.linspace(0, nf - 1, min(nf, 64)).long()
        A0 = QP.variant_adjacency(rm, ctx, QP.PathMaskBackend(False, False), lv, feature_rows=chk_rows)
        sel = torch.cat([chk_rows, torch.arange(A0.shape[0] - nl, A0.shape[0])])
        ref = g.adjacency_matrix[sel]
        backend_err = float((A0[sel] - ref).abs().max() / ref.abs().max())
        del A0
        A_g = QP.variant_adjacency(rm, ctx, QP.PathMaskBackend(diag_gdn=False, diag_attn=True), lv)
        A_a = QP.variant_adjacency(rm, ctx, QP.PathMaskBackend(diag_gdn=True, diag_attn=False), lv)
        ep = _dev_try(QP.exact_path_split, g, A_g, A_a)
        ep["backend_check_max_rel_err"] = backend_err
        res["exact_paths"] = ep
        del A_g, A_a
        timing["exact_paths"] = time.time() - t

    # effective-attention head summaries
    t = time.time()
    with torch.no_grad(), hf_torch_reference(rm.model):
        maps = effective_attention_maps(rm.model, g.input_tokens[None].to(rm.device))
    keep_maps = case["category"] in MAP_CATEGORIES
    hs, kept = head_summaries(maps, g.input_tokens.tolist(), layer_types, keep_maps)
    res["heads"] = hs
    if keep_maps:
        torch.save({"maps": kept, "tokens": g.input_tokens, "layer_types": layer_types,
                    "token_strs": [rm.tokenizer.decode([int(x)]) for x in g.input_tokens]},
                   out / "maps" / f"p{i:02d}.pt")
    del maps
    timing["maps"] = time.time() - t

    # faithfulness
    if do_faith:
        t = time.time()
        with hf_torch_reference(rm.model):
            real = run_faithfulness(g, rm.model, decoder_fn, top_k=top_k, layers_attr="model.layers")
        tok = int(g.logit_targets[0].vocab_idx)
        sets, which = [], []
        for j, r in enumerate(real["rows"]):
            if r["pos"] == 0:
                continue
            sets.append([(r["layer"], r["pos"], r["feat"], 0.0)])
            which.append(j)
        fro_rows = []
        for b0 in range(0, len(sets), 25):
            ir = rm.intervene(None, sets[b0:b0 + 25], response="all", ctx=ctx)
            dl = ir.delta_logits.double()
            dd = -(dl[:, tok] - dl.mean(1))
            for k, j in enumerate(which[b0:b0 + 25]):
                r = dict(real["rows"][j])
                r["d_demeaned"] = float(dd[k])
                fro_rows.append(r)
        frozen = summarize(fro_rows)
        frozen["rows"] = [dict(layer=r["layer"], pos=r["pos"], feat=r["feat"], d_demeaned=r["d_demeaned"])
                          for r in fro_rows]
        res["faithfulness"] = dict(real=real, frozen=frozen, top_k=top_k)
        timing["faithfulness"] = time.time() - t

    timing["total"] = time.time() - t_all
    res["timing"] = timing
    res["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    del g, ex, ctx
    return res


if __name__ == "__main__":
    main()
