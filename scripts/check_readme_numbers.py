"""Check that the headline numbers in README.md match results/ (and the transcoder training logs copied there).

    python scripts/check_readme_numbers.py        # exit code 1 if any number is missing or stale

Each check recomputes a value from results/*.json|csv, formats it the way the README prints it, and requires that
exact text to appear in README.md.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def j(p):
    return json.load(open(R / p))


def rows(p):
    with open(R / p) as f:
        return list(csv.DictReader(f))


def f2(x):
    return f"{x:.2f}"


def e1(x):
    return f"{x:.1e}".replace("e-0", "e-")


def main() -> int:
    readme = (ROOT / "README.md").read_text()
    s35, s3 = j("qwen35/summary.json"), j("qwen3/summary.json")
    fr35, ff35 = j("qwen35/faithfulness_real_summary.json"), j("qwen35/faithfulness_frozen_summary.json")
    f3 = s3["faithfulness"]
    pp3 = rows("qwen3/per_prompt.csv")
    val = j("validation/test_report.json")
    ev = j("transcoders/final_eval.json")
    tm = j("transcoders/final_train_metrics.json")
    heads = {(int(r["layer"]), int(r["head"])): r for r in rows("qwen35/heads.csv")}
    eif = j("qwen35/eiffel_heads.json")
    edges = rows("qwen35/top_cross_edges_long_range.csv")
    pa, pl = s35["paths_all"], s35["paths_long_range"]
    bands = ("early", "mid", "late")

    checks = [
        ("Qwen3.5 max logit completeness", e1(s35["checks"]["max_logit_completeness_err"])),
        ("Qwen3.5 max feature completeness", e1(s35["checks"]["max_feature_completeness_err"])),
        ("Qwen3 max logit completeness", e1(s3["completeness"]["logit_max_rel_err"]["max"])),
        ("pooled real Spearman Qwen3.5", f2(fr35["pooled"]["total"]["spearman"])),
        ("pooled real Spearman Qwen3", f2(f3["real"]["pooled"]["total"]["spearman"])),
        ("pooled frozen Spearman Qwen3.5", f2(ff35["pooled"]["total"]["spearman"])),
        ("pooled frozen Spearman Qwen3", f2(f3["frozen"]["pooled"]["total"]["spearman"])),
        ("n ablations", str(fr35["pooled"]["n"])),
        ("cross-position Qwen3.5", f2(pa["cross_position"])),
        ("cross-position Qwen3", f2(mean(float(r["cross_position"]) for r in pp3))),
        ("GDN-only / attention-only", f"{f2(pa['exact_gdn_only'])} / {f2(pa['exact_attn_only'])}"),
        ("mixed", f"with {f2(pa['exact_mixed'])} mixed"),
        ("per-layer alloc", f"{pa['alloc_gdn_per_layer']:.3f} for a GDN layer and {pa['alloc_attn_per_layer']:.3f}"),
        ("per-layer feature mass", f"{s35['layer_mass']['feature_gdn_per_layer']:.3f} vs "
                                   f"{s35['layer_mass']['feature_attn_per_layer']:.3f}"),
        ("replacement", f"{f2(s35['graph']['mean_replacement_score'])} vs "
                        f"{f2(mean(float(r['replacement_score']) for r in pp3))}"),
        ("completeness score", f"{f2(s35['graph']['mean_completeness_score'])} vs "
                               f"{f2(mean(float(r['completeness_score']) for r in pp3))}"),
        ("error mass", f"{f2(s35['layer_mass']['error'])} vs {f2(mean(float(r['error_mass']) for r in pp3))}"),
        ("induction L11H1", f"L11 H1 induction score {f2(float(heads[(11, 1)]['induction_score']))}"),
        ("induction L15H7", f"L15 H7 {f2(float(heads[(15, 7)]['induction_score']))}"),
        ("Qwen3 rank-0 answers", f"{s3['n_answer_rank0']} of {s3['n_prompts']}"),
        ("transcoder CE orig", f"{ev['ce_orig']:.3f}"),
        ("transcoder CE all", f"{ev['ce_all']:.3f}"),
        ("worst single splice", f"{max(ev['ce_single']):.3f} (layer {ev['ce_single'].index(max(ev['ce_single']))})"),
        ("FVU mean", f"{mean(ev['fvu']):.3f}"),
        ("dead fraction", f"{mean(tm['dead_frac']) if isinstance(tm['dead_frac'], list) else tm['dead_frac']:.1f}"),
        ("training peak memory", f"{tm['peak_mem_gb']:.1f} GB"),
        ("frozen forward error", e1(val["Qwen3.5-0.8B/frozen_forward_rel_err"]["final"])),
        ("eps-intervention error", e1(val["Qwen3.5-0.8B/intervention_vs_total_effect"]["max_rel_err"])),
        ("circuit-tracer rel L2", e1(max(v["rel_l2_err"] for v in val["Qwen3-0.6B/circuit_tracer_agreement"].values()))),
        ("circuit-tracer edges", f"{sum(v['n_edges_compared'] for v in val['Qwen3-0.6B/circuit_tracer_agreement'].values()) / 1e6:.1f}M edges"),
        ("peak VRAM case studies", f"{s35['graph']['max_peak_vram_gb']:.1f} GB"),
        ("peak VRAM Qwen3", f"{s3['peak_gb']['max']:.1f} GB"),
        ("seconds per prompt Qwen3.5", f"{s35['graph']['mean_seconds']:.0f} s / prompt"),
        ("seconds per prompt Qwen3", f"{s3['attribute_seconds']['median']:.1f} s / prompt"),
    ]
    for b in bands:
        checks.append((f"real {b} Qwen3.5", f2(fr35["bands_relative_depth"][b]["total"]["spearman"])))
        checks.append((f"real {b} Qwen3", f2(f3["real"]["by_band"][b]["total"]["spearman"])))
        checks.append((f"frozen {b} Qwen3.5", f2(ff35["bands_relative_depth"][b]["total"]["spearman"])))
        checks.append((f"frozen {b} Qwen3", f2(f3["frozen"]["by_band"][b]["total"]["spearman"])))
    # band composition and re-weighted pooled values (weighted mean of within-band Spearman)
    n35 = [fr35["bands_relative_depth"][b]["n"] for b in bands]
    n3 = [f3["real"]["by_band"][b]["n"] for b in bands]
    r35 = [fr35["bands_relative_depth"][b]["total"]["spearman"] for b in bands]
    r3 = [f3["real"]["by_band"][b]["total"]["spearman"] for b in bands]
    w = lambda r, n: sum(a * b for a, b in zip(r, n)) / sum(n)  # noqa: E731
    checks += [
        ("late share Qwen3.5", f"{100 * n35[2] / sum(n35):.0f}%"),
        ("late share Qwen3", f"{100 * n3[2] / sum(n3):.0f}%"),
        ("re-weighted at Qwen3 mix", f"{f2(w(r35, n3))} vs {f2(w(r3, n3))}"),
        ("re-weighted at Qwen3.5 mix", f"{f2(w(r35, n35))} vs {f2(w(r3, n35))}"),
        ("early over-prediction", f"{fr35['bands_relative_depth']['early']['median_abs_pred_over_measured']:.1f}× (Qwen3.5) and "
                                  f"{f3['real']['by_band']['early']['median_abs_pred_over_measured']:.1f}×"),
    ]
    # the 22-token Eiffel edge
    e = [r for r in edges if r["index"] == "29" and r["distance"] == "22"][0]
    checks.append(("Eiffel edge", f"{f2(float(e['gdn_only']))} GDN-only out of {f2(float(e['weight']))}"))
    g0, a0 = eif["ranking"]["gdn"][0], eif["ranking"]["attn"][0]
    checks.append(("Eiffel head writes", f"attention L{a0['layer']} H{a0['head']} ({f2(a0['write_from_source'])}), "
                                         f"then GDN L{g0['layer']} H{g0['head']} ({f2(g0['write_from_source'])})"))
    # sink caveat: share of top cross-edge influence from positions 0-1, two-hop prompts
    two = sorted({r["index"] for r in edges if r["category"] == "twohop"})
    shares = []
    for i in two:
        es = [r for r in edges if r["index"] == i]
        tot = sum(abs(float(r["influence"])) for r in es)
        sink = sum(abs(float(r["influence"])) for r in es if int(r["source"].split(":p")[1]) <= 1)
        shares.append(sink / tot)
    hi = sorted(shares)[-2:]
    checks.append(("sink caveat", f"in {len(hi)} of the {len(two)} two-hop prompts at least {100 * min(hi):.0f}%"))

    # sink-excluded far-mass split (experiments/sink_paths.py)
    sk = json.load(open(ROOT / "results/qwen35_sinks/summary.json"))["models"]["qwen35"]
    f3 = lambda x: f"{x:.3f}"
    f4 = lambda x: f"{x:.4f}"
    th, ind, al = sk["twohop"], sk["induction"], sk["all"]
    checks += [
        ("two-hop far, all", f"{f3(th['all']['far_split']['gdn_only'])} GDN-only against {f3(th['all']['far_split']['attn_only'])} attention-only"),
        ("two-hop far, no sink", f"it is {f3(th['no_sink']['far_split']['gdn_only'])} vs {f3(th['no_sink']['far_split']['attn_only'])}, or "
                                 f"{f4(th['no_sink']['far_per_layer']['gdn_only_per_gdn_layer'])} vs {f4(th['no_sink']['far_per_layer']['attn_only_per_attn_layer'])} per layer"),
        ("induction per layer, no sink", f"{f4(ind['no_sink']['far_per_layer']['attn_only_per_attn_layer'])} vs {f4(ind['no_sink']['far_per_layer']['gdn_only_per_gdn_layer'])} per GDN layer"),
        ("two-hop sink share", f"only {100 * th['removed']['share_of_far_removed']['gdn_only']:.0f}% of it starts at a sink"),
        ("all-prompt sink share", f"{100 * al['removed']['share_of_far_removed']['gdn_only']:.0f}% of far GDN-only mass vs {100 * al['removed']['share_of_far_removed']['attn_only']:.0f}% for attention"),
        ("all-prompt per layer, no sink", f"({f4(al['no_sink']['far_per_layer']['gdn_only_per_gdn_layer'])} vs {f4(al['no_sink']['far_per_layer']['attn_only_per_attn_layer'])})"),
    ]

    pmin = min(v["pearson_r"] for v in val["Qwen3-0.6B/circuit_tracer_agreement"].values())
    checks.append(("circuit-tracer min Pearson (lower bound)",
                   "min Pearson 0.99999999999" if pmin >= 0.99999999999 else f"min Pearson {pmin}"))
    checks.append(("circuit-tracer prompts", f"{len(val['Qwen3-0.6B/circuit_tracer_agreement'])} prompts, "))

    bad = 0
    for name, text in checks:
        ok = text in readme
        bad += not ok
        print(f"[{'ok ' if ok else 'BAD'}] {name}: {text!r}")
    print(f"\n{len(checks) - bad}/{len(checks)} README numbers match results/")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
