"""Sink-excluded path split: how much cross-position influence starts at the first two positions?

Many GDN heads (and attention heads) put large weight on positions 0-1 (the prepended <|im_end|> and the first
content token). This script recomputes the exact GDN-only / attention-only / mixed split of qwen35_paths on the
unpruned graphs, in two variants computed in the same pass:

  (a) all     : every edge, exactly as qwen35_paths.exact_path_split
  (b) no_sink : edges whose *source* node sits at position 0 or 1 (tokens, errors, features) are dropped and the
                remaining mass is renormalised; the dropped (unnormalised) mass is reported too.

Edge influence uses the full graph's node influence in both variants (circuit-tracer definition, as analysis_common),
so (b) is "the same edges, minus the ones that start at a sink position", not a new graph.

  python experiments/sink_paths.py qwen35 [--ckpt runs/transcoders/qwen35_plt16k_k48/ckpt_000399M]
  python experiments/sink_paths.py qwen3  [--transcoders mwhanna/qwen3-0.6b-transcoders-lowl0] [--model Qwen/Qwen3-0.6B]
                                          [--out-tag qwen3_matched]   (e.g. for matched transcoders)
  python experiments/sink_paths.py aggregate

For a pure-attention model (no GDN layers) every cross-position path is attention-only, so the split is trivial
(A_gdn = 0, A_attn = A) and only the sink exclusion and the distance profile are informative.

Outputs: runs/qwen35_sinks/{qwen35,qwen3,<out-tag>}/pXX.json (resumable), results/qwen35_sinks/{summary.json, per_prompt.csv}.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from analysis_common import DIST_BINS, _bin_labels, _influence, node_meta  # noqa: E402

OUT = ROOT / "runs" / "qwen35_sinks"
RES = ROOT / "results" / "qwen35_sinks"
COMP = ("gdn_only", "attn_only", "mixed")
FAR_FROM = 2  # distance-bin index of [4, 8): "far" = distance >= 4 tokens


@torch.no_grad()
def sink_path_split(graph, A_gdn: torch.Tensor | None, A_attn: torch.Tensor | None, sink_pos=(0, 1),
                    device="cpu", chunk: int = 1 << 21) -> dict:
    """Exact path split (as qwen35_paths.exact_path_split) for all edges and for edges whose source is not at a
    sink position. ``A_gdn=None, A_attn=None`` -> pure-attention model (all cross mass is attention-only)."""
    A = graph.adjacency_matrix
    N = A.shape[0]
    meta = node_meta(graph)
    pos = meta["pos"].to(device)
    nl = meta["n_logits"]
    Bn = A.to(device=device, dtype=torch.float32).abs()
    rs = Bn.sum(1, keepdim=True).clamp(min=1e-10)
    Bn /= rs
    w = torch.zeros(N, device=device)
    w[-nl:] = graph.logit_probabilities.to(device).float()
    infl = _influence(Bn, w)
    del Bn
    tgt_w = infl + w
    rs = rs.squeeze(1)
    sink_src = torch.zeros(N, dtype=torch.bool, device=device)
    for p in sink_pos:
        sink_src |= pos == p
    sink_src[-nl:] = False  # logits are never sources
    bins_t = torch.tensor(DIST_BINS, device=device)
    nb = len(DIST_BINS) - 1
    # [variant (0 all, 1 sink-sourced), component, distance bin]
    by_dist = torch.zeros(2, 3, nb, dtype=torch.float64, device=device)
    same = torch.zeros(2, dtype=torch.float64, device=device)
    total = torch.zeros(2, dtype=torch.float64, device=device)
    logit_row = torch.zeros(2, 4, dtype=torch.float64, device=device)  # same, gdn, attn, mixed on top-logit row
    rows_per = max(1, chunk // N)
    for r0 in range(0, N, rows_per):
        r1 = min(N, r0 + rows_per)
        a = A[r0:r1].to(device=device, dtype=torch.float32)
        if not a.any():
            continue
        e = (a.abs() / rs[r0:r1, None] * tgt_w[r0:r1, None]).double()
        cross = pos[r0:r1, None] != pos[None, :]
        if A_gdn is None:
            comps = torch.stack([torch.zeros_like(a), a.abs(), torch.zeros_like(a)]).double()
        else:
            ag = A_gdn[r0:r1].to(device=device, dtype=torch.float32)
            aa = A_attn[r0:r1].to(device=device, dtype=torch.float32)
            comps = torch.stack([ag.abs(), aa.abs(), (a - ag - aa).abs()]).double()
            del ag, aa
        share = comps / comps.sum(0).clamp(min=1e-30) * (e * cross)[None]
        d = (pos[r0:r1, None] - pos[None, :]).clamp(min=0)
        dbin = (torch.bucketize(d, bins_t, right=True) - 1).clamp(0, nb - 1)
        sk = sink_src[None, :].expand_as(cross)
        for v, msk in ((0, cross), (1, cross & sk)):
            for c in range(3):
                by_dist[v, c].index_add_(0, dbin[msk], share[c][msk])
        total[0] += e.sum()
        total[1] += e[:, sink_src].sum()
        same[0] += e[~cross].sum()
        same[1] += e[~cross & sk].sum()
        if r0 <= N - nl < r1:
            j = N - nl - r0
            for v, cm in ((0, torch.ones(N, dtype=torch.bool, device=device)), (1, sink_src)):
                logit_row[v, 0] += e[j][~cross[j] & cm].sum()
                logit_row[v, 1:] += share[:, j][:, cm].sum(1)
        del a, e, cross, comps, share, d, dbin, sk
    labels = _bin_labels()

    def pack(bd, sm, tot, lr):
        T_ = max(float(tot), 1e-30)
        ct = bd.sum(1)
        far = bd[:, FAR_FROM:].sum(1)
        lt = max(float(lr.sum()), 1e-30)
        return dict(
            total_mass=float(tot),
            same_position=float(sm) / T_,
            cross_position=float(ct.sum()) / T_,
            cross_split={n: float(ct[c]) / T_ for c, n in enumerate(COMP)},
            far_split={n: float(far[c]) / T_ for c, n in enumerate(COMP)},
            far_cross=float(far.sum()) / T_,
            cross_split_by_distance={n: dict(zip(labels, (bd[c] / T_).tolist())) for c, n in enumerate(COMP)},
            top_logit_row_split=dict(zip(("same",) + COMP, (lr / lt).tolist())),
        )

    all_ = pack(by_dist[0], same[0], total[0], logit_row[0])
    sink = pack(by_dist[1], same[1], total[1], logit_row[1])
    keep = pack(by_dist[0] - by_dist[1], same[0] - same[1], total[0] - total[1], logit_row[0] - logit_row[1])
    T0 = max(float(total[0]), 1e-30)
    removed = dict(
        fraction_of_total=float(total[1]) / T0,
        cross_fraction_of_total=float(by_dist[1].sum()) / T0,
        cross_split={n: float(by_dist[1, c].sum()) / T0 for c, n in enumerate(COMP)},
        far_split={n: float(by_dist[1, c, FAR_FROM:].sum()) / T0 for c, n in enumerate(COMP)},
        share_of_cross_removed=float(by_dist[1].sum()) / max(float(by_dist[0].sum()), 1e-30),
        share_of_far_removed={n: float(by_dist[1, c, FAR_FROM:].sum()) / max(float(by_dist[0, c, FAR_FROM:].sum()), 1e-30)
                              for c, n in enumerate(COMP)},
    )
    return dict(all=all_, no_sink=keep, sink_sourced=sink, removed=removed, sink_positions=list(sink_pos))


def _dev_try(fn, *args, **kw):
    if torch.cuda.is_available():
        try:
            return fn(*args, device="cuda", **kw)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
    return fn(*args, device="cpu", **kw)


def run_qwen35(a):
    import qwen35_paths as QP
    from statetrace.attribution import attribute
    from statetrace.replacement import ReplacementModel

    cases = json.load(open(ROOT / "experiments" / "case_study_prompts.json"))["selected"]
    out = OUT / (a.out_tag or "qwen35")
    out.mkdir(parents=True, exist_ok=True)
    rm = ReplacementModel.from_pretrained(a.model or "Qwen/Qwen3.5-0.8B", ROOT / a.ckpt, dtype=torch.float32)
    rm.prepend_special = not a.no_prefix
    todo = range(len(cases)) if a.only is None else [int(x) for x in a.only.split(",")]
    for i in todo:
        case = cases[i]
        fp = out / f"p{i:02d}.json"
        if fp.exists():
            continue
        try:
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            prompt = case["prompt"]
            g, ex = attribute(prompt, rm, max_n_logits=10, desired_logit_prob=0.95, batch_size=64,
                              max_feature_nodes=None, return_extras=True)
            exp_top = case["qwen35_0p8b"]["top1"]
            targets_arg = None
            if rm.tokenizer.decode([int(g.logit_targets[0].vocab_idx)]) != exp_top:  # same forcing as run_case_studies
                enc = rm.tokenizer.encode(exp_top, add_special_tokens=False)
                ids = enc + [int(t_.vocab_idx) for t_ in g.logit_targets if int(t_.vocab_idx) != enc[0]]
                targets_arg = torch.tensor(ids)
                del g, ex
                g, ex = attribute(prompt, rm, attribution_targets=targets_arg, max_n_logits=10,
                                  desired_logit_prob=0.95, batch_size=64, max_feature_nodes=None, return_extras=True)
            ctx = ex["ctx"]
            tg = QP.logit_targets_like(rm, ctx, attribution_targets=targets_arg)
            assert [t_.vocab_idx for t_ in tg.logit_targets] == [t_.vocab_idx for t_ in g.logit_targets]
            lv = tg.logit_vectors
            A_g = QP.variant_adjacency(rm, ctx, QP.PathMaskBackend(diag_gdn=False, diag_attn=True), lv)
            A_a = QP.variant_adjacency(rm, ctx, QP.PathMaskBackend(diag_gdn=True, diag_attn=False), lv)
            res = _dev_try(sink_path_split, g, A_g, A_a)
            # cross-check variant (a) against the stored exact split of runs/qwen35
            ref_dir = ("np/" + a.out_tag[3:] if (a.out_tag or "").startswith("np_") else "np/qwen35") if a.no_prefix else "qwen35"
            ref_p = ROOT / "runs" / ref_dir / "prompts" / f"p{i:02d}" / "summary.json"
            if ref_p.exists():
                ref = json.load(open(ref_p)).get("exact_paths", {}).get("cross_split")
                if ref:
                    res["check_vs_runs_qwen35"] = {k: res["all"]["cross_split"][k] - ref[k] for k in COMP}
            res.update(index=i, category=case["category"], prompt=prompt, n_tokens=len(g.input_tokens),
                       tokens=[rm.tokenizer.decode([int(x)]) for x in g.input_tokens],
                       n_features=g.n_features, seconds=time.time() - t,
                       peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0)
            json.dump(res, open(fp, "w"), indent=1)
            print(f"[{i}] {case['category']:<12} far gdn/attn/mixed all={_r(res['all']['far_split'])} "
                  f"no_sink={_r(res['no_sink']['far_split'])} removed={res['removed']['fraction_of_total']:.3f} "
                  f"{res['seconds']:.0f}s {res['peak_vram_gb']:.1f}GB", flush=True)
            del g, ex, ctx, A_g, A_a
        except Exception:
            traceback.print_exc()
            print(f"[{i}] FAILED", flush=True)
        torch.cuda.empty_cache()


def run_qwen3(a):
    import run_case_studies_qwen3 as Q3
    from statetrace.attribution import attribute
    from statetrace.replacement import ReplacementModel

    cases = json.load(open(ROOT / "experiments" / "case_study_prompts.json"))["selected"]
    out = OUT / (a.out_tag or "qwen3")
    out.mkdir(parents=True, exist_ok=True)
    tc = a.transcoders or Q3.TC
    if (ROOT / tc).exists():
        tc = ROOT / tc
    rm = ReplacementModel.from_pretrained(a.model or Q3.MODEL, tc, dtype=torch.float32)
    rm.prepend_special = not a.no_prefix
    todo = range(len(cases)) if a.only is None else [int(x) for x in a.only.split(",")]
    for i in todo:
        case = cases[i]
        fp = out / f"p{i:02d}.json"
        if fp.exists():
            continue
        try:
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            prompt = case["prompt"]
            ids = rm.ensure_tokenized(prompt)
            idx, info = Q3.targets_for(rm, ids, case["qwen35_0p8b"]["top1"])
            g, _ = attribute(prompt, rm, attribution_targets=idx, max_n_logits=10, desired_logit_prob=0.95,
                             batch_size=64, max_feature_nodes=None, return_extras=True)
            res = _dev_try(sink_path_split, g, None, None)
            res.update(index=i, category=case["category"], prompt=prompt, n_tokens=len(g.input_tokens),
                       tokens=[rm.tokenizer.decode([int(x)]) for x in g.input_tokens], n_features=g.n_features,
                       qwen3_correct=info["qwen3_correct"], seconds=time.time() - t,
                       peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0)
            json.dump(res, open(fp, "w"), indent=1)
            print(f"[{i}] {case['category']:<12} far attn all={res['all']['far_cross']:.3f} "
                  f"no_sink={res['no_sink']['far_cross']:.3f} removed={res['removed']['fraction_of_total']:.3f} "
                  f"{res['seconds']:.0f}s {res['peak_vram_gb']:.1f}GB", flush=True)
            del g
        except Exception:
            traceback.print_exc()
            print(f"[{i}] FAILED", flush=True)
        torch.cuda.empty_cache()


def _r(d):
    return [round(v, 3) for v in d.values()]


def _mean(rows, path):
    vals = []
    for r in rows:
        x = r
        for k in path:
            x = x[k]
        vals.append(x)
    return st.fmean(vals) if vals else float("nan")


def aggregate(a):
    RES.mkdir(parents=True, exist_ok=True)
    models = {}
    for d in sorted(p for p in OUT.iterdir() if p.is_dir()):
        m = d.name
        rows = [json.load(open(p)) for p in sorted(d.glob("p*.json"))]
        if rows:
            models[m] = rows
    n_layers = {m: ({"gdn": 18, "attn": 6} if "qwen35" in m else {"gdn": 0, "attn": 28}) for m in models}
    groups = {"all": lambda r: True,
              "induction+twohop": lambda r: r["category"] in ("induction", "twohop"),
              "induction": lambda r: r["category"] == "induction",
              "twohop": lambda r: r["category"] == "twohop"}
    summary = {"definition": __doc__.split("\n\n")[1].strip(), "far_means_distance_ge": 4, "models": {}}
    for m, rows in models.items():
        md = {"n_prompts": len(rows)}
        if "qwen35" not in m:
            md["n_prompts_qwen3_correct"] = sum(bool(r.get("qwen3_correct")) for r in rows)
        for gname, f in groups.items():
            rs = [r for r in rows if f(r)]
            if not rs:
                continue
            gd = {"n": len(rs)}
            for v in ("all", "no_sink"):
                gd[v] = dict(
                    same_position=_mean(rs, [v, "same_position"]),
                    cross_position=_mean(rs, [v, "cross_position"]),
                    far_cross=_mean(rs, [v, "far_cross"]),
                    cross_split={c: _mean(rs, [v, "cross_split", c]) for c in COMP},
                    far_split={c: _mean(rs, [v, "far_split", c]) for c in COMP},
                    top_logit_row_split={c: _mean(rs, [v, "top_logit_row_split", c]) for c in ("same",) + COMP},
                )
                nl = n_layers[m]
                gd[v]["far_per_layer"] = {
                    "gdn_only_per_gdn_layer": gd[v]["far_split"]["gdn_only"] / nl["gdn"] if nl["gdn"] else None,
                    "attn_only_per_attn_layer": gd[v]["far_split"]["attn_only"] / nl["attn"]}
                gd[v]["cross_per_layer"] = {
                    "gdn_only_per_gdn_layer": gd[v]["cross_split"]["gdn_only"] / nl["gdn"] if nl["gdn"] else None,
                    "attn_only_per_attn_layer": gd[v]["cross_split"]["attn_only"] / nl["attn"]}
            gd["removed"] = dict(
                fraction_of_total=_mean(rs, ["removed", "fraction_of_total"]),
                cross_fraction_of_total=_mean(rs, ["removed", "cross_fraction_of_total"]),
                share_of_cross_removed=_mean(rs, ["removed", "share_of_cross_removed"]),
                share_of_far_removed={c: _mean(rs, ["removed", "share_of_far_removed", c]) for c in COMP},
                far_split={c: _mean(rs, ["removed", "far_split", c]) for c in COMP},
            )
            if m == "qwen35":
                ratio = [r["no_sink"]["far_split"]["gdn_only"] / max(r["no_sink"]["far_split"]["attn_only"], 1e-12)
                         for r in rs]
                gd["no_sink_far_gdn_gt_attn_prompts"] = sum(x > 1 for x in ratio)
                gd["no_sink_far_gdn_per_layer_gt_attn_per_layer_prompts"] = sum(
                    r["no_sink"]["far_split"]["gdn_only"] / 18 > r["no_sink"]["far_split"]["attn_only"] / 6 for r in rs)
            md[gname] = gd
        if m == "qwen35":
            chk = [max(abs(v) for v in r["check_vs_runs_qwen35"].values()) for r in rows if "check_vs_runs_qwen35" in r]
            md["max_abs_diff_variant_a_vs_runs_qwen35"] = max(chk) if chk else None
        md["max_peak_vram_gb"] = max(r["peak_vram_gb"] for r in rows)
        summary["models"][m] = md
    json.dump(summary, open(RES / "summary.json", "w"), indent=1)
    with open(RES / "per_prompt.csv", "w", newline="") as fo:
        wr = csv.writer(fo)
        wr.writerow(["model", "index", "category", "n_tokens", "removed_frac", "share_cross_removed",
                     "all_far_gdn", "all_far_attn", "all_far_mixed", "nosink_far_gdn", "nosink_far_attn",
                     "nosink_far_mixed", "all_cross", "nosink_cross", "nosink_cross_gdn", "nosink_cross_attn",
                     "nosink_cross_mixed"])
        for m, rows in models.items():
            for r in rows:
                wr.writerow([m, r["index"], r["category"], r["n_tokens"],
                             f"{r['removed']['fraction_of_total']:.4f}", f"{r['removed']['share_of_cross_removed']:.4f}",
                             *(f"{r['all']['far_split'][c]:.4f}" for c in COMP),
                             *(f"{r['no_sink']['far_split'][c]:.4f}" for c in COMP),
                             f"{r['all']['cross_position']:.4f}", f"{r['no_sink']['cross_position']:.4f}",
                             *(f"{r['no_sink']['cross_split'][c]:.4f}" for c in COMP)])
    print(json.dumps({m: {g: {k: summary["models"][m][g][k] for k in ("n",)} for g in groups
                          if g in summary["models"][m]} for m in summary["models"]}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["qwen35", "qwen3", "aggregate"])
    ap.add_argument("--ckpt", default="runs/transcoders/qwen35_plt16k_k48/ckpt_000399M")
    ap.add_argument("--model", default=None)
    ap.add_argument("--transcoders", default=None, help="qwen3: transcoder repo / path (default mwhanna lowl0)")
    ap.add_argument("--out-tag", default=None, help="output subfolder name (default qwen35 / qwen3)")
    ap.add_argument("--only", default=None)
    ap.add_argument("--no-prefix", action="store_true", help="trace the raw prompt (no prepended special token)")
    ap.add_argument("--gpu-gb", type=float, default=14.5)
    ap.add_argument("--threads", type=int, default=16, help="torch CPU threads (shared server)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.what != "aggregate" and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(a.gpu_gb / (torch.cuda.get_device_properties(0).total_memory / 2**30))
    if a.what == "qwen35":
        run_qwen35(a)
    elif a.what == "qwen3":
        run_qwen3(a)
    else:
        aggregate(a)


if __name__ == "__main__":
    main()
