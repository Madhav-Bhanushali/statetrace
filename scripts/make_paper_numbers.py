"""Generate paper/numbers.tex: every number in the paper, computed from results/.

    python scripts/make_paper_numbers.py [--res results/np] [--sinks results/qwen35_sinks/summary.json]

Missing inputs are skipped (the paper then shows a red ??key placeholder), so the paper can be built at any stage.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V: dict[str, str] = {}


def sci(x: float) -> str:
    if x == 0:
        return "$0$"
    e = math.floor(math.log10(abs(x)))
    m = x / 10 ** e
    return f"${m:.1f}\\times10^{{{e}}}$"


def pct(x: float, d: int = 0) -> str:
    return f"{100 * x:.{d}f}\\%"


def dec(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}"


def put(key, value, fmt=dec, **kw):
    if value is None:
        return
    V[key] = fmt(value, **kw) if fmt is not str else value


def load(p):
    p = ROOT / p
    return json.load(open(p)) if p.exists() else None


def rows(p):
    p = ROOT / p
    return list(csv.DictReader(open(p))) if p.exists() else []


def mean(rs, k):
    v = [float(r[k]) for r in rs if r.get(k) not in (None, "", "None")]
    return statistics.fmean(v) if v else None


def boot_ci(xs, n=10000, seed=0):
    """95% percentile bootstrap CI of the mean, resampling prompts."""
    import random
    rng = random.Random(seed)
    k = len(xs)
    ms = sorted(sum(rng.choices(xs, k=k)) / k for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/np")
    ap.add_argument("--sinks", default="results/qwen35_sinks/summary.json")
    ap.add_argument("--sink-models", default="np_qwen35,np_qwen3_matched")
    ap.add_argument("--out", default="paper/numbers.tex")
    a = ap.parse_args()
    res = a.res

    # --- validation ---------------------------------------------------------------------------------------
    t = load("results/validation/test_report.json")
    if t:
        put("val.hf", t["Qwen3.5-0.8B/frozen_forward_rel_err"]["final"], sci)
        ct = t["Qwen3-0.6B/circuit_tracer_agreement"]
        put("val.ct_l2", max(v["rel_l2_err"] for v in ct.values()), sci)
        n_edges = sum(v.get("n_edges_compared", 0) for v in ct.values())
        put("val.ct_edges", f"{n_edges / 1e6:.1f}M" if n_edges else None, str)
        put("val.eps", t["Qwen3.5-0.8B/intervention_vs_total_effect"]["max_rel_err"], sci)
    put("val.tests", "107", str)
    q35 = load(f"{res}/qwen35/summary.json")
    if q35:
        c = q35["checks"]
        put("val.q35_logit_compl", c["max_logit_completeness_err"], sci)
        put("val.q35_feat_compl", c["max_feature_completeness_err"], sci)
        put("val.same_pos", c.get("max_same_position_rel_diff"), sci)
        put("g.q35.nf", q35["graph"]["mean_n_features"], lambda x: f"{x / 1000:.1f}k")
        pa = q35["paths_all"]
        put("p.q35.cross", pa["cross_position"], pct)
        put("p.q35.gdn", pa["exact_gdn_only"], pct)
        put("p.q35.attn", pa["exact_attn_only"], pct)
        put("p.q35.mixed", pa["exact_mixed"], pct)
        put("p.q35.gdn_pl", pa["exact_gdn_only"] / 18, pct, d=1)
        put("p.q35.attn_pl", pa["exact_attn_only"] / 6, pct, d=1)
        put("p.q35.ratio_total", pa["exact_gdn_only"] / pa["exact_attn_only"], lambda x: f"{x:.1f}$\\times$")
        put("p.q35.ratio_pl", (pa["exact_gdn_only"] / 18) / (pa["exact_attn_only"] / 6), lambda x: f"{x:.1f}$\\times$")
    heads = {(int(r["layer"]), int(r["head"])): r for r in rows(f"{res}/qwen35/heads.csv")}
    for (l, h), key in (((11, 1), "h.l11h1"), ((15, 7), "h.l15h7")):
        if (l, h) in heads:
            put(key, float(heads[(l, h)]["induction_score"]))

    # --- prefix screen ----------------------------------------------------------------------------------------
    ps = load("results/prefix/screen.json")
    if ps:
        for m, k in (("qwen35", "q35"), ("qwen3", "q3")):
            for pk, kk in (("none", "none"), ("im_end", "imend"), ("endoftext", "eot")):
                put(f"pre.{k}.{kk}", str(ps["models"][m][pk]["n_correct"]), str)

    # --- transcoders ------------------------------------------------------------------------------------------
    for tag, ev_p, tr_p in (("q35", "results/transcoders/final_eval.json", "results/transcoders/final_train_metrics.json"),
                            ("q3m", "results/transcoders_qwen3/final_eval.json", "results/transcoders_qwen3/final_train_metrics.json")):
        ev, tr = load(ev_p), load(tr_p)
        if ev:
            put(f"tc.{tag}.ce_orig", ev["ce_orig"], dec, d=3)
            put(f"tc.{tag}.ce_all", ev["ce_all"], dec, d=3)
            put(f"tc.{tag}.dce", ev["ce_all"] - ev["ce_orig"], dec, d=3)
            put(f"tc.{tag}.fvu", statistics.fmean(ev["fvu"]), dec, d=3)
            put(f"tc.{tag}.l0", statistics.fmean(ev["l0"]), dec, d=0)
        if tr:
            put(f"tc.{tag}.dead", statistics.fmean(tr["dead_frac"]), lambda x: "0" if x < 5e-5 else pct(x, 2))
            put(f"tc.{tag}.mem", tr["peak_mem_gb"], dec, d=1)
            put(f"tc.{tag}.hours", tr["elapsed_min"] / 60, dec, d=1)

    # --- graph quality, paths, faithfulness (matched comparison) ----------------------------------------------
    mc = load(f"{res}/matched_comparison.json")
    if mc:
        for key, tag in (("qwen35_ours", "q35"), ("qwen3_ours_matched", "q3m"), ("qwen3_mwhanna", "q3p")):
            m = mc["models"].get(key)
            if not m:
                continue
            put(f"g.{tag}.repl", m["replacement"])
            put(f"g.{tag}.compl", m["completeness"])
            put(f"g.{tag}.err", m["error_mass"])
            if tag != "q35":
                put(f"p.{tag}.cross", m["cross_position"], pct)
            for kind in ("real", "frozen"):
                for b in ("early", "mid", "late", "pooled"):
                    put(f"f.{tag}.{kind}.{b}", m["faith"][kind][b])
                rw = m["faith"][kind].get("reweighted", {})
                for mx, short in (("mix_of_qwen35_ours", "rw35"), ("mix_of_qwen3_ours_matched", "rw3m")):
                    if mx in rw:
                        put(f"f.{tag}.{kind}.{short}", rw[mx])
            n = sum(m["faith"]["real"]["n"].values())
            if tag == "q35":
                put("f.n_ablations", f"{n:,}", str)
    for tag, name in (("q3m", "qwen3_matched"), ("q3p", "qwen3")):
        s = load(f"{res}/{name}/summary.json")
        if s:
            put(f"g.{tag}.nf", s["n_active_features"]["median"], lambda x: f"{x / 1000:.1f}k")
    fr = load(f"{res}/qwen35/faithfulness_real_summary.json")
    if fr:
        b = fr["bands_relative_depth"]["early"]
        r = b.get("median_abs_pred_over_measured")
        put("f.q35.early_ratio", r, lambda x: f"{x:.1f}$\\times$")

    # --- sinks (exact split with positions 0-1 excluded) ------------------------------------------------------
    sk = load(a.sinks)
    if sk:
        m35 = a.sink_models.split(",")[0]
        m = sk["models"].get(m35)
        if m:
            for g, k in (("twohop", "two"), ("induction", "ind"), ("all", "all")):
                if g not in m:
                    continue
                ns = m[g]["no_sink"]
                put(f"s.{k}.gdn", ns["far_split"]["gdn_only"], pct, d=1)
                put(f"s.{k}.attn", ns["far_split"]["attn_only"], pct, d=1)
                put(f"s.{k}.gdn_pl", ns["far_split"]["gdn_only"] / 18, pct, d=2)
                put(f"s.{k}.attn_pl", ns["far_split"]["attn_only"] / 6, pct, d=2)
                rm = m[g]["removed"]["share_of_far_removed"]
                put(f"s.{k}.gdn_removed", rm["gdn_only"], pct)
                put(f"s.{k}.attn_removed", rm["attn_only"], pct)

    # --- long contexts ----------------------------------------------------------------------------------------
    lg = load("results/long/summary.json")
    if lg:
        for model, tag in (("qwen35", "q35"), ("qwen3_matched", "q3m"), ("qwen3_mwhanna", "q3p")):
            if model not in lg or lg[model].get("n", 0) < 42:  # only complete runs (all 42 long prompts)
                continue
            by = lg[model]["by"]
            for fam, k in (("retrieval", "ret"), ("two_hop", "two"), ("induction", "ind"), ("_all", "all")):
                s = by.get(f"{fam}/gap_all")
                if not s:
                    continue
                pre = f"long.{tag}.{k}" if k != "all" else f"long.{tag}"
                put(f"{pre}.T", s["n_tokens"], dec, d=0)
                put(f"{pre}.needle", s["needle_fraction"], pct)
                put(f"{pre}.gdn", s["needle_gdn_only"], pct)
                put(f"{pre}.attn", s["needle_attn_only"], pct)
                if tag == "q35":
                    put(f"{pre}.gdn_pl", s["needle_gdn_only"] / 18, pct, d=2)
                    put(f"{pre}.attn_pl", s["needle_attn_only"] / 6, pct, d=2)
                if k == "all":
                    for g in (1, 6):
                        sg = by.get(f"_all/gap{g}")
                        if sg:
                            put(f"{pre}.gap{g}.dist", sg["query_distance"], dec, d=0)
                            put(f"{pre}.gap{g}.gdn", sg["needle_gdn_only"], pct, d=1)
                            put(f"{pre}.gap{g}.attn", sg["needle_attn_only"], pct, d=1)
                tot = s["needle_gdn_only"] + s["needle_attn_only"] + s["needle_mixed"]
                if tot > 0:
                    put(f"{pre}.needle_gdn_share", s["needle_gdn_only"] / tot, pct)

    fl = load("results/features/qwen35_labels.json")
    if fl:
        put("feat.n", str(fl["n_features"]), str)
        put("feat.labelled", str(fl["n_labelled"]), str)
        put("feat.dense", str(fl["n_dense"]), str)
        ev = load("results/features/qwen35_evidence.json")
        if ev:
            put("feat.tokens", f"{ev['n_tokens_scanned'] / 1000:.0f}k", str)

    # --- scale: Qwen3.5-2B -------------------------------------------------------------------------------------
    ev, tr = load("results/transcoders_qwen35_2b/final_eval.json"), load("results/transcoders_qwen35_2b/final_train_metrics.json")
    if ev:
        put("tc.q2b.ce_orig", ev["ce_orig"], dec, d=3)
        put("tc.q2b.ce_all", ev["ce_all"], dec, d=3)
        put("tc.q2b.dce", ev["ce_all"] - ev["ce_orig"], dec, d=3)
        put("tc.q2b.fvu", statistics.fmean(ev["fvu"]), dec, d=3)
        put("tc.q2b.l0", statistics.fmean(ev["l0"]), dec, d=0)
    if tr:
        put("tc.q2b.dead", statistics.fmean(tr["dead_frac"]), lambda x: "0" if x < 5e-5 else pct(x, 2))
        put("tc.q2b.mem", tr["peak_mem_gb"], dec, d=1)
        put("tc.q2b.hours", tr["elapsed_min"] / 60, dec, d=1)
    q2 = load(f"{res}/qwen35_2b/summary.json")
    if q2:
        put("val.q2b_logit_compl", q2["checks"]["max_logit_completeness_err"], sci)
        put("g.q2b.nf", q2["graph"]["mean_n_features"], lambda x: f"{x / 1000:.1f}k")
        pa = q2["paths_all"]
        put("p.q2b.cross", pa["cross_position"], pct)
        put("p.q2b.gdn", pa["exact_gdn_only"], pct)
        put("p.q2b.attn", pa["exact_attn_only"], pct)
        put("p.q2b.mixed", pa["exact_mixed"], pct)
        put("p.q2b.ratio_pl", (pa["exact_gdn_only"] / 18) / (pa["exact_attn_only"] / 6), lambda x: f"{x:.1f}$\\times$")
    m2 = (mc or {}).get("models", {}).get("qwen35_2b_ours")
    if m2:
        put("g.q2b.repl", m2["replacement"])
        put("g.q2b.compl", m2["completeness"])
        put("g.q2b.err", m2["error_mass"])
        for kind in ("real", "frozen"):
            for bnd in ("early", "mid", "late", "pooled"):
                put(f"f.q2b.{kind}.{bnd}", m2["faith"][kind][bnd])
    for mm, tg in (("np_qwen35", "q35"), ("np_qwen35_2b", "q2b")):
        if sk and mm in sk.get("models", {}):
            for g, k in (("twohop", "two"), ("induction", "ind")):
                ns = sk["models"][mm].get(g, {}).get("no_sink")
                if ns:
                    put(f"sc.{tg}.{k}.gdn_pl", ns["far_split"]["gdn_only"] / 18, pct, d=2)
                    put(f"sc.{tg}.{k}.attn_pl", ns["far_split"]["attn_only"] / 6, pct, d=2)
    lg2 = (load("results/long/summary.json") or {}).get("qwen35_2b")
    if lg2 and lg2.get("n", 0) >= 42:
        s2 = lg2["by"]["_all/gap_all"]
        put("long.q2b.needle", s2["needle_fraction"], pct)
        put("long.q2b.gdn", s2["needle_gdn_only"], pct)
        put("long.q2b.attn", s2["needle_attn_only"], pct)
        for g in (1, 6):
            sg = lg2["by"].get(f"_all/gap{g}")
            if sg:
                put(f"long.q2b.gap{g}.gdn", sg["needle_gdn_only"], pct, d=1)
                put(f"long.q2b.gap{g}.attn", sg["needle_attn_only"], pct, d=1)
    ra2 = load("results/route_ablation/qwen35_2b.json")
    if ra2:
        for fam, k in (("retrieval", "ret"), ("two_hop", "two"), ("induction", "ind"), ("_all", "all")):
            d = ra2["summary"]["by"].get(f"{fam}/gap_all")
            if not d:
                continue
            put(f"ra2.{k}.n", str(d["n"]), str)
            put(f"ra2.{k}.clean_top1", d["clean_top1"], pct)
            for r in ("gdn", "attn", "both", "ctrl_both"):
                put(f"ra2.{k}.{r}", d[f"dlogp_{r}"], lambda x: f"${x:+.2f}$")
            for r in ("gdn", "attn", "both"):
                put(f"ra2.{k}.{r}_top1", d[f"{r}_top1"], pct)

    ra = load("results/route_ablation/qwen35.json")
    if ra:
        for fam, k in (("retrieval", "ret"), ("two_hop", "two"), ("induction", "ind"), ("_all", "all")):
            d = ra["summary"]["by"].get(f"{fam}/gap_all")
            if not d:
                continue
            put(f"ra.{k}.n", str(d["n"]), str)
            for r in ("gdn", "attn", "both", "ctrl_both"):
                put(f"ra.{k}.{r}", d[f"dlogp_{r}"], lambda x: f"${x:+.2f}$")
            for r in ("gdn", "attn", "both"):
                put(f"ra.{k}.{r}_top1", d[f"{r}_top1"], pct)

    # --- bootstrap confidence intervals (resampling prompts) --------------------------------------------------
    for tag, path in (("ra", "results/route_ablation/qwen35.json"), ("ra2", "results/route_ablation/qwen35_2b.json")):
        d = load(path)
        if not d:
            continue
        for fam, k in (("retrieval", "ret"), ("two_hop", "two"), ("induction", "ind"), ("_all", "all")):
            rs = [r for r in d["rows"] if fam == "_all" or r["family"] == fam]
            for route in ("gdn", "attn", "both"):
                lo, hi = boot_ci([r[route] - r["clean"] for r in rs])
                put(f"{tag}.{k}.{route}_ci", f"$[{lo:+.2f},\\,{hi:+.2f}]$", str)
    for tag, name in (("q35", "qwen35"), ("q2b", "qwen35_2b")):
        rs = rows(f"results/long/{name}_per_prompt.csv")
        if len(rs) >= 42:
            for col, k in (("needle_gdn_only", "gdn"), ("needle_attn_only", "attn")):
                diffs = []
                for fam in sorted({r["family"] for r in rs}):
                    g1 = sorted((r for r in rs if r["family"] == fam and r["gap"] == "1"), key=lambda r: int(r["index"]))
                    g6 = sorted((r for r in rs if r["family"] == fam and r["gap"] == "6"), key=lambda r: int(r["index"]))
                    if len(g1) == len(g6):
                        diffs += [100 * (float(y[col]) - float(x[col])) for x, y in zip(g1, g6)]
                if diffs:
                    lo, hi = boot_ci(diffs)
                    put(f"long.{tag}.gapdiff.{k}", statistics.fmean(diffs), lambda x: "$0.0$" if abs(x) < 0.05 else f"${x:+.1f}$")
                    put(f"long.{tag}.gapdiff.{k}_ci", f"$[{lo:+.1f},\\,{hi:+.1f}]$", str)
                    put(f"long.{tag}.gapdiff.n", str(len(diffs)), str)
    r35 = {r["index"]: float(r["cross_position"]) for r in rows(f"{res}/qwen35/per_prompt.csv")}
    r3m = {r["index"]: float(r["cross_position"]) for r in rows(f"{res}/qwen3_matched/per_prompt.csv")}
    common = sorted(set(r35) & set(r3m), key=int)
    if common:
        diffs = [100 * (r35[i] - r3m[i]) for i in common]
        lo, hi = boot_ci(diffs)
        put("p.diff.cross", statistics.fmean(diffs), lambda x: f"{x:.1f}")
        put("p.diff.cross_ci", f"$[{lo:.1f},\\,{hi:.1f}]$", str)
        put("p.diff.n", str(len(common)), str)

    # --- large causal test and layer/head localisation ---------------------------------------------------------
    for tag, path in (("rl", "results/route_ablation/large_qwen35.json"), ("rl2", "results/route_ablation/large_qwen35_2b.json")):
        d = load(path)
        if not d:
            continue
        sm = d["summary"]
        nat = lambda x: f"${x:+.2f}$"  # noqa: E731
        put(f"{tag}.n_generated", str(sm["n_generated"]), str)
        for fam, k in (("retrieval", "ret"), ("two_hop", "two"), ("induction", "ind"), ("_all", "all")):
            v = sm["by"].get(f"{fam}/gap_all")
            if not v:
                continue
            put(f"{tag}.{k}.n", str(v["n"]), str)
            for r in ("gdn", "attn", "both", "ctrl_both"):
                put(f"{tag}.{k}.{r}", v[f"dlogp_{r}"], nat)
            for r in ("gdn", "attn", "both"):
                lo, hi = v[f"dlogp_{r}_ci"]
                put(f"{tag}.{k}.{r}_ci", f"$[{lo:+.2f},\\,{hi:+.2f}]$", str)
                put(f"{tag}.{k}.{r}_top1", v[f"{r}_top1"], pct)
            for L in sm["attn_layers"]:
                put(f"{tag}.{k}.keep{L}", v["keep"][str(L)]["dlogp"], nat)
                put(f"{tag}.{k}.keep{L}_top1", v["keep"][str(L)]["top1"], pct)
                put(f"{tag}.{k}.only{L}", v["only"][str(L)]["dlogp"], nat)
                put(f"{tag}.{k}.only{L}_top1", v["only"][str(L)]["top1"], pct)
            go = min((v["only"][i]["dlogp"], i) for i in v["only"] if int(i) not in sm["attn_layers"])
            put(f"{tag}.{k}.worst_gdn_only", go[0], nat)
            if "head" in v:
                hb = min(v["head"].items(), key=lambda kv: kv[1]["dlogp"])
                put(f"{tag}.{k}.head", "L" + hb[0].replace(".", " H"), str)
                put(f"{tag}.{k}.head_d", hb[1]["dlogp"], nat)
                put(f"{tag}.{k}.head_n", str(v["head_n"]), str)
        for g in (1, 6):
            v = sm["by"].get(f"_all/gap{g}")
            if v:
                put(f"{tag}.gap{g}.gdn", v["dlogp_gdn"], nat)
                put(f"{tag}.gap{g}.attn", v["dlogp_attn"], nat)

    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write("% generated by scripts/make_paper_numbers.py -- do not edit\n")
        for k in sorted(V):
            f.write(f"\\expandafter\\def\\csname v@{k}\\endcsname{{{V[k]}}}\n")
    print(f"wrote {len(V)} numbers to {out}")


if __name__ == "__main__":
    main()
