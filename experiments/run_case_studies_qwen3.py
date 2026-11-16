"""Qwen3-0.6B baseline graphs (our engine + mwhanna PLTs) on experiments/case_study_prompts.json["selected"].

  python experiments/run_case_studies_qwen3.py [--out runs/qwen3/graphs] [--only 0,2,8] [--max-gb 15]

For every prompt: pruned graph .pt (node 0.8 / edge 0.98; full graphs are ~1 GB each), gzipped circuit-tracer frontend JSON, faithfulness for the shared subset (real + frozen), and {slug}.summary.json with target prob, n features,
completeness errors, replacement/completeness scores, runtime, peak VRAM, and the analysis_common layer / path masses.
Logit target 0 is always the expected answer (Qwen3.5-0.8B's top-1 string, tokenised with Qwen3's tokenizer); when
Qwen3 does not rank it first, the targets are [answer] + Qwen3's salient logits, and the prompt is flagged.
Resumable: prompts whose summary exists are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

MODEL = "Qwen/Qwen3-0.6B"
TC = "mwhanna/qwen3-0.6b-transcoders-lowl0"
SET = dict(max_n_logits=10, desired_logit_prob=0.95, batch_size=64, max_feature_nodes=None,
           node_threshold=0.8, edge_threshold=0.98, dtype="float32")


def slug_of(i, case):
    return f"p{i:02d}_{case['category']}"


def targets_for(rm, ids, answer: str):
    with torch.no_grad():
        logits = rm.model(ids[None].to(rm.device), use_cache=False).logits[0, -1].float()
    probs = torch.softmax(logits, -1)
    top_p, top_idx = torch.topk(probs, SET["max_n_logits"])
    cutoff = int(torch.searchsorted(torch.cumsum(top_p, 0), SET["desired_logit_prob"])) + 1
    salient = top_idx[:cutoff].tolist()
    enc = rm.tokenizer.encode(answer, add_special_tokens=False)
    tgt = enc[0]
    idx = [tgt] + [i for i in salient if i != tgt]
    idx = idx[:SET["max_n_logits"]]
    info = dict(answer=answer, answer_token=rm.tokenizer.decode(tgt), answer_token_id=tgt,
                answer_multitoken=len(enc) > 1, answer_n_tokens=len(enc),
                answer_prob=float(probs[tgt]), answer_rank=int((probs > probs[tgt]).sum()),
                qwen3_top1=rm.tokenizer.decode(int(top_idx[0])), qwen3_top1_prob=float(top_p[0]),
                forced_target=bool(salient[0] != tgt))
    info["qwen3_correct"] = info["answer_rank"] == 0 and not info["answer_multitoken"]
    return torch.tensor(idx), info


def band(layer: int, n_layers: int) -> str:
    """Relative-depth band (comparable between Qwen3's 28 and Qwen3.5's 24 layers)."""
    return "early" if layer < n_layers / 3 else ("late" if layer >= 2 * n_layers / 3 else "mid")


def pruned_graph(g, prune_graph, Graph):
    """Graph restricted to the pruned feature nodes (errors/tokens/logits kept), edges outside edge_mask zeroed."""
    try:
        g.to("cuda")
        pr = prune_graph(g, SET["node_threshold"], SET["edge_threshold"])
    except torch.OutOfMemoryError:
        g.to("cpu"); torch.cuda.empty_cache()
        pr = prune_graph(g, SET["node_threshold"], SET["edge_threshold"])
    nm, em = pr.node_mask.cpu(), pr.edge_mask.cpu()
    g.to("cpu"); torch.cuda.empty_cache()
    nf, N = g.n_features, g.adjacency_matrix.shape[0]
    keep_feat = nm[:nf].nonzero().flatten()
    keep = torch.cat([keep_feat, torch.arange(nf, N)])
    Ap = (g.adjacency_matrix[keep][:, keep] * em[keep][:, keep]).contiguous()
    return Graph(input_string=g.input_string, input_tokens=g.input_tokens, active_features=g.active_features,
                 adjacency_matrix=Ap, cfg=g.cfg, selected_features=g.selected_features[keep_feat],
                 activation_values=g.activation_values, logit_targets=g.logit_targets,
                 logit_probabilities=g.logit_probabilities, scan_name=g.scan_name, vocab_size=g.vocab_size)


@torch.no_grad()
def faithfulness(g, rm, top_k: int) -> dict:
    """Ablate the top_k features (by |total effect| on logit 0) in the real model and in the frozen replacement
    model (rm.intervene, response='all'); measured = clean - ablated demeaned logit."""
    import faithfulness as fm

    dec = lambda l, f: rm.transcoders[l]._get_decoder_vectors(f.cpu())  # noqa: E731
    r = fm.run_faithfulness(g, rm.model, dec, top_k=top_k, logit_index=0, layers_attr="model.layers")
    tok = int(g.logit_targets[0].vocab_idx)
    ctx = rm.setup_attribution(g.input_tokens.to(rm.device))
    rows = r["rows"]
    idx = [j for j, x in enumerate(rows) if x["pos"] != 0]
    for j in range(len(rows)):
        rows[j]["d_demeaned_frozen"] = None
        rows[j]["band"] = band(rows[j]["layer"], rm.n_layers)
    for c0 in range(0, len(idx), 10):
        js = idx[c0:c0 + 10]
        sets = [[(rows[j]["layer"], rows[j]["pos"], rows[j]["feat"], 0.0)] for j in js]
        dl = rm.intervene(None, sets, response="all", ctx=ctx).delta_logits.double()
        dd = -(dl[:, tok] - dl.mean(1))
        for j, v in zip(js, dd.tolist()):
            rows[j]["d_demeaned_frozen"] = v
    del ctx
    torch.cuda.empty_cache()
    real = {k: r[k] for k in ("direct", "total")}
    fr_rows = [dict(x, d_demeaned=x["d_demeaned_frozen"]) for x in rows if x["d_demeaned_frozen"] is not None]
    frozen = fm.summarize(fr_rows)
    return dict(n_ablated=len(rows), n_pos0_skipped_frozen=len(rows) - len(fr_rows), base=r["base"],
                real={k: real[k] for k in ("direct", "total")},
                frozen={k: frozen[k] for k in ("direct", "total")}, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/qwen3/graphs")
    ap.add_argument("--only", default=None)
    ap.add_argument("--max-gb", type=float, default=15.0)
    ap.add_argument("--transcoders", default=TC, help="HF repo id or local circuit-tracer-format transcoder dir")
    ap.add_argument("--no-prefix", action="store_true", help="trace the raw prompt (no prepended special token)")
    ap.add_argument("--faith-all", action="store_true", help="faithfulness on all prompts, not the shared subset")
    ap.add_argument("--top-k", type=int, default=None, help="ablations per prompt (default: subset file)")
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.max_gb / (torch.cuda.get_device_properties(0).total_memory / 2**30))

    from statetrace.attribution import attribute
    from statetrace.graph import Graph, compute_graph_scores, create_graph_files, prune_graph
    from statetrace.replacement import ReplacementModel
    import analysis_common as ac

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(ROOT / "experiments" / "case_study_prompts.json"))["selected"]
    todo = [int(x) for x in a.only.split(",")] if a.only else list(range(len(cases)))
    fsub = json.load(open(ROOT / "experiments" / "faithfulness_subset.json"))
    t0 = time.time()
    rm = ReplacementModel.from_pretrained(MODEL, a.transcoders, dtype=torch.float32)
    rm.prepend_special = not a.no_prefix
    if a.faith_all:
        fsub["indices"] = list(range(len(cases)))
    if a.top_k is not None:
        fsub["top_k"] = a.top_k
    print(f"loaded in {time.time() - t0:.1f}s", flush=True)
    ltypes = ac.layer_types_of(rm.model)

    for i in todo:
        case = cases[i]
        slug = slug_of(i, case)
        sp = out / f"{slug}.summary.json"
        if sp.exists():
            print(f"skip {slug}", flush=True)
            continue
        prompt = case["prompt"]
        ids = rm.ensure_tokenized(prompt)
        answer = case["qwen35_0p8b"]["top1"]
        idx, info = targets_for(rm, ids, answer)
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        g, ex = attribute(prompt, rm, attribution_targets=idx, max_n_logits=SET["max_n_logits"],
                          desired_logit_prob=SET["desired_logit_prob"], batch_size=SET["batch_size"],
                          max_feature_nodes=SET["max_feature_nodes"], return_extras=True)
        dt = time.time() - t
        A = g.adjacency_matrix.double()
        nl, nf = g.n_logits, g.n_features
        d_l = A[-nl:].sum(1) + ex["logit_bias"].double().cpu() - ex["logit_target"].double().cpu()
        res = dict(index=i, slug=slug, category=case["category"], prompt=prompt, n_tokens=len(g.input_tokens), **info,
                   logit_targets=[(t_.token_str, round(float(p), 4)) for t_, p in zip(g.logit_targets, g.logit_probabilities)],
                   n_active_features=int(g.active_features.shape[0]), n_feature_nodes=int(nf),
                   logit_max_rel_err=float((d_l.abs() / ex["logit_target"].double().cpu().abs()).max()),
                   attribute_seconds=round(dt, 2))
        if "feature_target" in ex and nf:
            ft = ex["feature_target"].double().cpu()
            d_f = A[:nf].sum(1) + ex["feature_bias"].double().cpu() - ft
            big = ft.abs() > 0.1 * ft.abs().median()
            res["feature_max_rel_err"] = float((d_f.abs() / ft.abs())[big].max())
        del A
        dev = "cuda"
        try:
            g.to(dev)
            rep, comp = compute_graph_scores(g)
        except torch.OutOfMemoryError:
            g.to("cpu"); torch.cuda.empty_cache(); dev = "cpu"
            rep, comp = compute_graph_scores(g)
        res.update(replacement_score=rep, completeness_score=comp)
        try:
            res["layer_mass"] = ac.layer_mass(g, dev)
            wn = ac.mixer_write_norms(rm.model, ids)
            res["path_mass"] = ac.path_mass(g, ltypes, wn, dev)
        except torch.OutOfMemoryError:
            g.to("cpu"); torch.cuda.empty_cache(); dev = "cpu"
            res["layer_mass"] = ac.layer_mass(g, dev)
            wn = ac.mixer_write_norms(rm.model, ids)
            res["path_mass"] = ac.path_mass(g, ltypes, wn, dev)
        g.to("cpu"); torch.cuda.empty_cache()
        if i in fsub["indices"]:
            tf = time.time()
            fr = faithfulness(g, rm, fsub["top_k"])
            fr["seconds"] = round(time.time() - tf, 1)
            json.dump(fr, open(out / f"{slug}.faithfulness.json", "w"), indent=1, default=str)
            res["faithfulness"] = {k: fr[k] for k in ("real", "frozen", "n_ablated", "n_pos0_skipped_frozen")}
        # memory-light pruning (identical result to statetrace.graph.prune_graph; see qwen35_paths.fast_prune):
        # the library version sorts the full dense edge matrix and needs >60 GB RAM on the largest graphs
        import qwen35_paths as QP
        import statetrace.graph as G
        try:
            nm, em, cum = QP.fast_prune(g, SET["node_threshold"], SET["edge_threshold"], device="cuda")
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            nm, em, cum = QP.fast_prune(g, SET["node_threshold"], SET["edge_threshold"], device="cpu")
        nm, em = nm.cpu(), em.cpu()
        torch.cuda.empty_cache()
        keep_feat = nm[:nf].nonzero().flatten()
        keep = torch.cat([keep_feat, torch.arange(nf, g.adjacency_matrix.shape[0])])
        gp = Graph(input_string=g.input_string, input_tokens=g.input_tokens, active_features=g.active_features,
                   adjacency_matrix=(g.adjacency_matrix[keep][:, keep] * em[keep][:, keep]).contiguous(), cfg=g.cfg,
                   selected_features=g.selected_features[keep_feat], activation_values=g.activation_values,
                   logit_targets=g.logit_targets, logit_probabilities=g.logit_probabilities,
                   scan_name=g.scan_name, vocab_size=g.vocab_size)
        gp.to_pt(str(out / f"{slug}.pruned.pt"))
        res["pruned_feature_nodes"] = int(gp.n_features)
        del gp
        orig = G.prune_graph
        G.prune_graph = lambda *_a, **_k: G.PruneResult(nm, em, cum)
        try:
            res["graph_files"] = G.create_graph_files(g, slug, str(out), scan_name=Path(a.transcoders.rstrip("/")).name,
                                                      tokenizer=rm.tokenizer)
        finally:
            G.prune_graph = orig
        import gzip, shutil
        with open(out / f"{slug}.json", "rb") as fi, gzip.open(out / f"{slug}.json.gz", "wb") as fo:
            shutil.copyfileobj(fi, fo)
        (out / f"{slug}.json").unlink()
        res["total_seconds"] = round(time.time() - t, 2)
        res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        json.dump(res, open(sp, "w"), indent=1, default=str)
        print(f"{slug}: tgt={info['answer_token']!r} p={info['answer_prob']:.3f} rank={info['answer_rank']} "
              f"feats={nf} logit_err={res['logit_max_rel_err']:.1e} rep={rep:.3f} comp={comp:.3f} "
              f"same={res['path_mass']['same_position']:.3f} {dt:.1f}s peak={res['peak_gb']}GB", flush=True)
        del g, ex
        torch.cuda.empty_cache()

    # collect
    rows = [json.load(open(p)) for p in sorted(out.glob("*.summary.json"))]
    json.dump(dict(settings=dict(SET, model=MODEL, transcoders=a.transcoders), graphs=rows), open(out / "all_summaries.json", "w"),
              indent=1, default=str)
    print(f"done: {len(rows)} summaries", flush=True)


if __name__ == "__main__":
    main()
