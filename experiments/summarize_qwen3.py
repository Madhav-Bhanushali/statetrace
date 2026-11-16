"""Collect the Qwen3-0.6B baseline into runs/qwen3/summary.json and results/qwen3/*.{json,csv}.

  python experiments/summarize_qwen3.py [--graphs runs/qwen3/graphs]
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import analysis_common as ac  # noqa: E402
import faithfulness as fm  # noqa: E402

N_LAYERS = 28


def _faith_block(rows, key):
    rr = [dict(r, d_demeaned=r[key]) for r in rows if r.get(key) is not None]
    s = fm.summarize(rr) if rr else {}
    ratios = [abs(r["pred_total"]) / abs(r["d_demeaned"]) for r in rr if abs(r["d_demeaned"]) > 1e-6]
    return dict(n=len(rr), direct=s.get("direct"), total=s.get("total"),
                median_abs_pred_over_measured=statistics.median(ratios) if ratios else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default="runs/qwen3/graphs")
    ap.add_argument("--results", default="results/qwen3", help="where the JSON/CSV results go")
    ap.add_argument("--summary-out", default="runs/qwen3/summary.json")
    ap.add_argument("--transcoders-label", default="mwhanna/qwen3-0.6b-transcoders-lowl0@f28e5268")
    a = ap.parse_args()
    gd = ROOT / a.graphs
    rows = [json.load(open(p)) for p in sorted(gd.glob("p*.summary.json"))]
    res_dir = ROOT / a.results
    res_dir.mkdir(parents=True, exist_ok=True)

    # per-prompt table
    dist_keys = list(rows[0]["path_mass"]["cross_by_distance"].keys())
    fields = ["index", "slug", "category", "n_tokens", "answer_token", "answer_multitoken", "answer_prob", "answer_rank",
              "qwen3_top1", "qwen3_correct", "forced_target", "n_active_features", "pruned_feature_nodes",
              "logit_max_rel_err", "feature_max_rel_err", "replacement_score", "completeness_score",
              "feature_mass", "error_mass", "token_mass", "same_position", "cross_position"] + \
             [f"cross_d{k}" for k in dist_keys] + ["attribute_seconds", "total_seconds", "peak_gb"]
    table = []
    for r in rows:
        pm, lm = r["path_mass"], r["layer_mass"]
        t = {k: r.get(k) for k in fields if k in r}
        t.update(feature_mass=lm["feature_total"], error_mass=lm["error_total"], token_mass=lm["token"],
                 same_position=pm["same_position"], cross_position=pm["cross_position"],
                 **{f"cross_d{k}": v for k, v in pm["cross_by_distance"].items()})
        table.append(t)
    with open(res_dir / "per_prompt.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(table)

    # per-layer profiles (one CSV row per prompt x layer)
    with open(res_dir / "per_layer.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "category", "layer", "rel_depth", "feature_mass", "error_mass", "cross_by_mixer",
                    "cross_by_target_layer", "same_by_target_layer"])
        for r in rows:
            lm, pm = r["layer_mass"], r["path_mass"]
            for l in range(N_LAYERS):
                w.writerow([r["index"], r["category"], l, (l + 0.5) / N_LAYERS, lm["feature"][l], lm["error"][l],
                            pm["cross_by_mixer_layer"][l], pm["cross_by_target_layer"][l],
                            pm["same_by_target_layer"][l]])

    # category aggregates
    keys = [r["category"] for r in rows]
    agg_items = [dict(layer_mass=r["layer_mass"], path_mass=r["path_mass"],
                      scores=dict(replacement=r["replacement_score"], completeness=r["completeness_score"],
                                  answer_prob=r["answer_prob"], n_active_features=r["n_active_features"],
                                  pruned_feature_nodes=r["pruned_feature_nodes"])) for r in rows]
    by_cat = ac.aggregate(agg_items, keys)
    correct = [r for r in rows if r["answer_rank"] == 0]
    by_cat_correct = ac.aggregate([agg_items[i] for i, r in enumerate(rows) if r["answer_rank"] == 0],
                                  [r["category"] for r in correct])

    # faithfulness
    fr = []
    per_prompt_f = {}
    for p in sorted(gd.glob("p*.faithfulness.json")):
        d = json.load(open(p))
        slug = p.name.split(".")[0]
        per_prompt_f[slug] = dict(real=d["real"], frozen=d["frozen"], n_ablated=d["n_ablated"])
        fr += [dict(x, slug=slug) for x in d["rows"]]
    faith = {}
    for name, key in (("real", "d_demeaned"), ("frozen", "d_demeaned_frozen")):
        faith[name] = dict(pooled=_faith_block(fr, key),
                           by_band={b: _faith_block([x for x in fr if x["band"] == b], key)
                                    for b in ("early", "mid", "late")})
    with open(res_dir / "faithfulness_rows.csv", "w", newline="") as f:
        cols = ["slug", "layer", "band", "pos", "feat", "act", "pred_direct", "pred_total", "d_demeaned",
                "d_demeaned_frozen", "d_logprob"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(fr)

    def med(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return dict(median=statistics.median(v), min=min(v), max=max(v)) if v else None

    summary = dict(
        model="Qwen/Qwen3-0.6B", transcoders=a.transcoders_label, n_layers=N_LAYERS,
        n_prompts=len(rows), n_answer_rank0=len(correct),
        flagged_not_rank0=[(r["index"], r["slug"], r["answer_token"], r["qwen3_top1"]) for r in rows
                           if r["answer_rank"] != 0],
        flagged_multitoken_answer=[(r["index"], r["answer"], r["answer_token"]) for r in rows if r["answer_multitoken"]],
        completeness=dict(logit_max_rel_err=med("logit_max_rel_err"), feature_max_rel_err=med("feature_max_rel_err")),
        replacement_score=med("replacement_score"), completeness_score=med("completeness_score"),
        n_active_features=med("n_active_features"), pruned_feature_nodes=med("pruned_feature_nodes"),
        attribute_seconds=med("attribute_seconds"), peak_gb=med("peak_gb"),
        faithfulness=dict(subset=json.load(open(ROOT / "experiments" / "faithfulness_subset.json")),
                          **faith, per_prompt=per_prompt_f),
        by_category=by_cat, by_category_answer_rank0=by_cat_correct,
        notes=["Engine prepends <|im_end|> (circuit-tracer/TL convention), so Qwen3's answers can differ from the "
               "no-BOS screening in case_study_prompts.json.",
               "Logit 0 is Qwen3.5's top-1 string tokenised by Qwen3 (first token if it splits).",
               "path_mass cross_by_mixer_* uses mixer_write_norms weights (analysis_common)."],
    )
    out = ROOT / a.summary_out
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out, "w"), indent=1, default=str)
    json.dump(summary, open(res_dir / "summary.json", "w"), indent=1, default=str)
    print(json.dumps({k: summary[k] for k in ("n_prompts", "n_answer_rank0", "replacement_score",
                                              "completeness_score")}, default=str))
    for name in ("real", "frozen"):
        p = faith[name]["pooled"]
        print(name, "pooled", p["n"], "total", p["total"], "ratio", p["median_abs_pred_over_measured"])
        for b, v in faith[name]["by_band"].items():
            print("  ", b, v["n"], "rho_total", v["total"] and round(v["total"]["spearman"], 3),
                  "sign", v["total"] and round(v["total"]["sign"], 3), "ratio", v["median_abs_pred_over_measured"])
    print("by category (same / cross / cross_by_mixer peak layer):")
    for c, v in by_cat.items():
        pm = v["mean"]["path_mass"]
        cm = pm["cross_by_mixer_layer"]
        print(f"  {c:12s} n={v['n']:2d} same={pm['same_position']:.3f} cross={pm['cross_position']:.3f} "
              f"peak_mixer={max(range(len(cm)), key=cm.__getitem__)} rep={v['mean']['scores']['replacement']:.3f}")


if __name__ == "__main__":
    main()
