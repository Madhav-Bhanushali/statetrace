"""Aggregate runs/qwen35/prompts/*/summary.json into runs/qwen35/summary.json + results/qwen35/*.{json,csv}.

  python experiments/qwen35_aggregate.py [--run runs/qwen35] [--results results/qwen35]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from analysis_common import _bin_labels, aggregate  # noqa: E402
from faithfulness import spearman, summarize  # noqa: E402

LONG_CATS = ("induction", "twohop")
FAR_BINS = ("4-7", "8-15", "16-31", "32-63", "64+")


def _w(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def _mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


def band_of(layer, L):
    return "early" if layer < L / 3 else ("mid" if layer < 2 * L / 3 else "late")


def faith_block(rows, L, layer_types):
    out = dict(pooled=summarize(rows), n=len(rows))
    bands = defaultdict(list)
    for r in rows:
        bands[band_of(r["layer"], L)].append(r)
    out["bands_relative_depth"] = {}
    for b in ("early", "mid", "late"):
        rs = bands.get(b, [])
        ratio = [abs(r["pred_total"]) / abs(r["d_demeaned"]) for r in rs if abs(r["d_demeaned"]) > 1e-6]
        out["bands_relative_depth"][b] = dict(n=len(rs), **({k: v for k, v in summarize(rs).items()} if len(rs) >= 3 else {}),
                                              median_abs_pred_over_measured=statistics.median(ratio) if ratio else None)
    by_t = defaultdict(list)
    for r in rows:
        by_t[layer_types[r["layer"]]].append(r)
    out["by_mixer_type_of_feature_layer"] = {t: dict(n=len(v), **summarize(v)) for t, v in by_t.items() if len(v) >= 3}
    by_l = defaultdict(list)
    for r in rows:
        by_l[r["layer"]].append(r)
    out["per_layer"] = {int(l): dict(n=len(v), spearman_total=spearman([x["pred_total"] for x in v],
                                                                       [x["d_demeaned"] for x in v]))
                        for l, v in sorted(by_l.items()) if len(v) >= 5}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/qwen35")
    ap.add_argument("--results", default="results/qwen35")
    a = ap.parse_args()
    run, resd = ROOT / a.run, ROOT / a.results
    resd.mkdir(parents=True, exist_ok=True)
    S = [json.load(open(p)) for p in sorted((run / "prompts").glob("p*/summary.json"))]
    errs = sorted(str(p.parent.name) for p in (run / "prompts").glob("p*/error.txt"))
    if not S:
        raise SystemExit("no summaries")
    L = len(S[0]["layer_mass"]["feature"])
    # layer types from the head summaries
    layer_types = {}
    for h in S[0]["heads"]:
        layer_types[h["layer"]] = h["type"]
    gl = [l for l in range(L) if layer_types[l] == "gdn"]
    al = [l for l in range(L) if layer_types[l] == "attn"]
    labels = _bin_labels()

    # ---------------------------------------------------------------- per-prompt table
    table = []
    for s in S:
        ep, pm, lm = s.get("exact_paths", {}), s["path_mass"], s["layer_mass"]
        cs = ep.get("cross_split", {})
        far = {c: sum(ep["cross_split_by_distance"][c].get(b, 0.0) for b in FAR_BINS) for c in cs} if cs else {}
        far_tot = sum(far.values()) if far else float("nan")
        row = dict(
            index=s["index"], category=s["category"], prompt=s["prompt"], logit0=s["logit0_token"],
            logit0_is_top1=s["logit0_matches_top1"], target_prob=s["target_prob"], n_tokens=s["n_tokens"],
            n_features=s["n_features"], logit_compl_err=s["logit_completeness_max_rel_err"],
            feature_compl_err=s["feature_completeness_max_rel_err"],
            replacement_score=s["replacement_score"], completeness_score=s["completeness_score"],
            pruned_nodes=s["pruned"]["n_nodes"], pruned_edges=s["pruned"]["n_edges"],
            same_position=pm["same_position"], cross_position=pm["cross_position"],
            exact_gdn_only=cs.get("gdn_only"), exact_attn_only=cs.get("attn_only"), exact_mixed=cs.get("mixed"),
            far_cross=far_tot, far_gdn_only=far.get("gdn_only"), far_attn_only=far.get("attn_only"),
            far_mixed=far.get("mixed"),
            alloc_gdn=pm.get("cross_by_mixer_type", {}).get("gdn"), alloc_attn=pm.get("cross_by_mixer_type", {}).get("attn"),
            alloc_gdn_per_layer=pm.get("cross_by_mixer_type_per_layer", {}).get("gdn"),
            alloc_attn_per_layer=pm.get("cross_by_mixer_type_per_layer", {}).get("attn"),
            logit_row_same=ep.get("top_logit_row_split", {}).get("same"),
            logit_row_gdn_only=ep.get("top_logit_row_split", {}).get("gdn_only"),
            logit_row_attn_only=ep.get("top_logit_row_split", {}).get("attn_only"),
            logit_row_mixed=ep.get("top_logit_row_split", {}).get("mixed"),
            feat_mass_gdn_layers=sum(lm["feature"][l] for l in gl), feat_mass_attn_layers=sum(lm["feature"][l] for l in al),
            error_mass=lm["error_total"], token_mass=lm["token"],
            backend_check=ep.get("backend_check_max_rel_err"),
            same_pos_check=(ep["same_position_check"]["max_abs_diff"] / max(ep["same_position_check"]["max_abs_edge"], 1e-30))
            if ep else None,
            seconds=s["timing"]["total"], peak_vram_gb=s["peak_vram_gb"],
        )
        table.append(row)
    _w(resd / "per_prompt.csv", table)

    # ---------------------------------------------------------------- by category
    num_keys = [k for k, v in table[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)
                and k not in ("index",)]
    cat_rows = []
    groups = defaultdict(list)
    for r in table:
        groups[r["category"]].append(r)
        if r["category"] in LONG_CATS:
            groups["_long_range(induction+twohop)"].append(r)
        groups["_all"].append(r)
    for c, rs in sorted(groups.items()):
        cat_rows.append(dict(category=c, n=len(rs), **{k: _mean([r[k] for r in rs]) for k in num_keys}))
    _w(resd / "by_category.csv", cat_rows)

    # ---------------------------------------------------------------- layer mass (mean over prompts)
    lm_rows = []
    for l in range(L):
        lm_rows.append(dict(layer=l, mixer=layer_types[l],
                            feature_mass=_mean([s["layer_mass"]["feature"][l] for s in S]),
                            error_mass=_mean([s["layer_mass"]["error"][l] for s in S]),
                            cross_alloc_by_mixer=_mean([s["path_mass"]["cross_by_mixer_layer"][l] for s in S]),
                            cross_alloc_by_mixer_long=_mean([s["path_mass"]["cross_by_mixer_layer"][l] for s in S
                                                             if s["category"] in LONG_CATS])))
    _w(resd / "layer_mass.csv", lm_rows)

    # ---------------------------------------------------------------- distance profile
    dist_rows = []
    for sub, pred in (("all", lambda s: True), ("long_range", lambda s: s["category"] in LONG_CATS)):
        ss = [s for s in S if pred(s) and "exact_paths" in s]
        for b in labels:
            dist_rows.append(dict(subset=sub, distance=b, **{
                c: _mean([s["exact_paths"]["cross_split_by_distance"][c][b] for s in ss])
                for c in ("gdn_only", "attn_only", "mixed")},
                alloc_gdn=_mean([s["path_mass"]["cross_by_mixer_type_and_distance"]["gdn"][b] for s in ss]),
                alloc_attn=_mean([s["path_mass"]["cross_by_mixer_type_and_distance"]["attn"][b] for s in ss])))
    _w(resd / "distance_profile.csv", dist_rows)

    # top cross edges (long-range prompts)
    edge_rows = []
    kinds = ("feature", "error", "token", "logit")
    for s in S:
        if s["category"] not in LONG_CATS or "exact_paths" not in s:
            continue
        for e in s["exact_paths"]["top_cross_edges"][:10]:
            edge_rows.append(dict(index=s["index"], category=s["category"], influence=e["influence"],
                                  source=f"{kinds[e['s_kind']]}@L{e['s_layer']}:p{e['s_pos']}",
                                  target=f"{kinds[e['t_kind']]}@L{e['t_layer']}:p{e['t_pos']}",
                                  distance=e["distance"], weight=e["weight"], gdn_only=e["gdn_only"],
                                  attn_only=e["attn_only"], mixed=e["mixed"], dominant=e["dominant"]))
    _w(resd / "top_cross_edges_long_range.csv", edge_rows)

    # ---------------------------------------------------------------- heads
    hacc = defaultdict(lambda: defaultdict(list))
    for s in S:
        for h in s["heads"]:
            key = (h["layer"], h["head"], h["type"])
            hacc[key]["far_all"].append(h["last_far_mass"])
            if s["category"] in LONG_CATS:
                hacc[key]["far_long"].append(h["last_far_mass"])
                hacc[key]["dist_long"].append(h["last_mean_distance"])
            if s["category"] == "induction" and h["induction_score"] is not None:
                hacc[key]["induction"].append(h["induction_score"])
    head_rows = [dict(layer=k[0], head=k[1], mixer=k[2], far_mass_all=_mean(v["far_all"]),
                      far_mass_long_range=_mean(v["far_long"]), mean_distance_long_range=_mean(v["dist_long"]),
                      induction_score=_mean(v["induction"])) for k, v in sorted(hacc.items())]
    _w(resd / "heads.csv", head_rows)
    top_heads = {}
    for ty in ("gdn", "attn"):
        hr = [h for h in head_rows if h["mixer"] == ty]
        top_heads[ty] = dict(
            by_induction=sorted(hr, key=lambda h: -(h["induction_score"] if not math.isnan(h["induction_score"]) else -1))[:8],
            by_far_mass_long_range=sorted(hr, key=lambda h: -(h["far_mass_long_range"] if not math.isnan(h["far_mass_long_range"]) else -1))[:8])
    # maps of top heads for figures
    fig_maps = {}
    for mp in sorted((run / "maps").glob("p*.pt")):
        d = torch.load(mp, weights_only=False)
        sel = {}
        for ty in ("gdn", "attn"):
            for h in top_heads[ty]["by_induction"][:4] + top_heads[ty]["by_far_mass_long_range"][:4]:
                k = f"L{h['layer']}H{h['head']}"
                if k not in sel:
                    sel[k] = dict(layer=h["layer"], head=h["head"], mixer=ty,
                                  abs_row_normalised=[[round(x, 4) for x in row] for row in
                                                      d["maps"][h["layer"]][h["head"]].tolist()])
        fig_maps[mp.stem] = dict(tokens=d["token_strs"], heads=sel)
    json.dump(fig_maps, open(resd / "top_head_maps.json", "w"))

    # ---------------------------------------------------------------- faithfulness
    F = [s for s in S if "faithfulness" in s]
    faith = {}
    for kind in ("real", "frozen"):
        rows = []
        per_prompt = []
        for s in F:
            f = s["faithfulness"][kind]
            if kind == "real":
                rs = f["rows"]
            else:
                real_rows = {(r["layer"], r["pos"], r["feat"]): r for r in s["faithfulness"]["real"]["rows"]}
                rs = [dict(real_rows[(r["layer"], r["pos"], r["feat"])], d_demeaned=r["d_demeaned"]) for r in f["rows"]]
            rows += rs
            pp = {k: v for k, v in summarize(rs).items()}
            pp.update(index=s["index"], category=s["category"], input=s["prompt"], n_ablated=len(rs),
                      n_last_pos=sum(r["pos"] == s["n_tokens"] - 1 for r in rs), n_tokens=s["n_tokens"])
            per_prompt.append(pp)
        blk = faith_block(rows, L, layer_types)
        blk["pooled"]["n"] = len(rows)
        blk["pooled"]["frac_last_pos"] = sum(p["n_last_pos"] for p in per_prompt) / max(len(rows), 1)
        faith[kind] = dict(per_prompt=per_prompt, **blk)
        _w(resd / f"faithfulness_{kind}_per_prompt.csv",
           [dict(index=p["index"], category=p["category"], spearman_total=p["total"]["spearman"],
                 spearman_direct=p["direct"]["spearman"], sign_total=p["total"]["sign"], n=p["n_ablated"]) for p in per_prompt])
    top_k = F[0]["faithfulness"]["top_k"] if F else None
    for kind in faith:
        json.dump(dict(per_prompt=faith[kind]["per_prompt"], pooled=faith[kind]["pooled"], top_k=top_k,
                       bands_relative_depth=faith[kind]["bands_relative_depth"],
                       by_mixer_type_of_feature_layer=faith[kind]["by_mixer_type_of_feature_layer"],
                       per_layer=faith[kind]["per_layer"]),
                  open(run / f"faithfulness_{kind}_summary.json", "w"), indent=1)
        json.dump(json.load(open(run / f"faithfulness_{kind}_summary.json")), open(resd / f"faithfulness_{kind}_summary.json", "w"), indent=1)

    # ---------------------------------------------------------------- summary
    def m(k, rs=table):
        return _mean([r[k] for r in rs])
    long_rs = [r for r in table if r["category"] in LONG_CATS]
    summary = dict(
        model="Qwen/Qwen3.5-0.8B", transcoders="runs/transcoders/qwen35_plt16k_k48/ckpt_000399M",
        n_prompts=len(S), failed=errs, layer_types="".join("G" if layer_types[l] == "gdn" else "A" for l in range(L)),
        settings=dict(max_feature_nodes="all", max_n_logits=10, desired_logit_prob=0.95, node_threshold=0.8,
                      edge_threshold=0.98),
        checks=dict(max_logit_completeness_err=max(r["logit_compl_err"] for r in table),
                    max_feature_completeness_err=max(r["feature_compl_err"] for r in table),
                    max_backend_check_err=max((r["backend_check"] or 0) for r in table),
                    max_same_position_rel_diff=max((r["same_pos_check"] or 0) for r in table),
                    all_logit0_is_top1=all(r["logit0_is_top1"] for r in table)),
        graph=dict(mean_n_features=m("n_features"), mean_replacement_score=m("replacement_score"),
                   mean_completeness_score=m("completeness_score"), mean_pruned_nodes=m("pruned_nodes"),
                   mean_pruned_edges=m("pruned_edges"), mean_seconds=m("seconds"),
                   max_peak_vram_gb=max(r["peak_vram_gb"] for r in table)),
        paths_all=dict(same_position=m("same_position"), cross_position=m("cross_position"),
                       exact_gdn_only=m("exact_gdn_only"), exact_attn_only=m("exact_attn_only"),
                       exact_mixed=m("exact_mixed"), alloc_gdn=m("alloc_gdn"), alloc_attn=m("alloc_attn"),
                       alloc_gdn_per_layer=m("alloc_gdn_per_layer"), alloc_attn_per_layer=m("alloc_attn_per_layer"),
                       logit_row=dict(same=m("logit_row_same"), gdn_only=m("logit_row_gdn_only"),
                                      attn_only=m("logit_row_attn_only"), mixed=m("logit_row_mixed"))),
        paths_long_range=dict(n=len(long_rs), cross_position=m("cross_position", long_rs),
                              exact_gdn_only=m("exact_gdn_only", long_rs), exact_attn_only=m("exact_attn_only", long_rs),
                              exact_mixed=m("exact_mixed", long_rs), far_cross=m("far_cross", long_rs),
                              far_gdn_only=m("far_gdn_only", long_rs), far_attn_only=m("far_attn_only", long_rs),
                              far_mixed=m("far_mixed", long_rs),
                              logit_row=dict(same=m("logit_row_same", long_rs), gdn_only=m("logit_row_gdn_only", long_rs),
                                             attn_only=m("logit_row_attn_only", long_rs), mixed=m("logit_row_mixed", long_rs))),
        layer_mass=dict(feature_gdn_layers=m("feat_mass_gdn_layers"), feature_attn_layers=m("feat_mass_attn_layers"),
                        feature_gdn_per_layer=m("feat_mass_gdn_layers") / len(gl),
                        feature_attn_per_layer=m("feat_mass_attn_layers") / len(al),
                        error=m("error_mass"), token=m("token_mass")),
        by_category={r["category"]: {k: r[k] for k in ("n", "target_prob", "replacement_score", "completeness_score",
                                                       "cross_position", "exact_gdn_only", "exact_attn_only",
                                                       "exact_mixed", "far_cross", "far_gdn_only", "far_attn_only",
                                                       "alloc_gdn", "alloc_attn", "logit_row_attn_only",
                                                       "logit_row_gdn_only")} for r in cat_rows},
        top_heads=top_heads,
        faithfulness={k: dict(pooled={kk: faith[k]["pooled"][kk] for kk in ("direct", "total", "n", "frac_last_pos")},
                              bands_relative_depth=faith[k]["bands_relative_depth"],
                              by_mixer_type_of_feature_layer=faith[k]["by_mixer_type_of_feature_layer"])
                      for k in faith},
    )
    json.dump(summary, open(run / "summary.json", "w"), indent=1, default=float)
    json.dump(summary, open(resd / "summary.json", "w"), indent=1, default=float)
    print(json.dumps({k: summary[k] for k in ("n_prompts", "failed", "checks", "graph", "paths_all", "paths_long_range",
                                              "layer_mass")}, indent=1, default=float))
    print("faithfulness", json.dumps(summary["faithfulness"], indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
