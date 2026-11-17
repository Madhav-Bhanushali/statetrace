"""Side-by-side of Qwen3.5 (our PLTs), Qwen3 (our PLTs, matched recipe) and Qwen3 (mwhanna PLTs).

  python experiments/matched_comparison.py

Reads results/{qwen35,qwen3_matched,qwen3}/ (and results/qwen35_sinks/summary.json if present); writes
results/matched_comparison.json. All graph metrics are means over the 42 prompts, computed from each per_prompt.csv
the same way for every model. Faithfulness is Spearman(predicted total effect, measured ablation effect) on the shared
14-prompt subset, banded by relative depth; "reweighted" pools the per-band Spearman values with a common band mix.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
BANDS = ("early", "mid", "late")
DIST = ("1-1", "2-3", "4-7", "8-15", "16-31", "32-63", "64+")


def rows(p):
    return list(csv.DictReader(open(p)))


def mean(rs, k):
    v = [float(r[k]) for r in rs if r.get(k) not in (None, "", "None")]
    return statistics.fmean(v) if v else None


def qwen3_like(name):
    d = RES / name
    s = json.load(open(d / "summary.json"))
    rs = rows(d / "per_prompt.csv")
    f = s["faithfulness"]
    faith = {}
    for kind in ("real", "frozen"):
        fk = f[kind]
        faith[kind] = dict(pooled=fk["pooled"]["total"]["spearman"],
                           **{b: fk["by_band"][b]["total"]["spearman"] for b in BANDS},
                           n={b: fk["by_band"][b]["n"] for b in BANDS})
    return dict(
        label=s["transcoders"],
        replacement=mean(rs, "replacement_score"), completeness=mean(rs, "completeness_score"),
        error_mass=mean(rs, "error_mass"), cross_position=mean(rs, "cross_position"),
        distance={k: mean(rs, f"cross_d{k}") for k in DIST},
        n_answer_rank0=s.get("n_answer_rank0"), faith=faith)


def qwen35(name="qwen35"):
    d = RES / name
    rs = rows(d / "per_prompt.csv")
    dist = {r["distance"]: sum(float(r[k]) for k in ("gdn_only", "attn_only", "mixed"))
            for r in rows(d / "distance_profile.csv") if r["subset"] == "all"}
    faith = {}
    for kind in ("real", "frozen"):
        fk = json.load(open(d / f"faithfulness_{kind}_summary.json"))
        bd = fk["bands_relative_depth"]
        faith[kind] = dict(pooled=fk["pooled"]["total"]["spearman"], **{b: bd[b]["total"]["spearman"] for b in BANDS},
                           n={b: bd[b]["n"] for b in BANDS})
    return dict(
        label=f"ours ({name})",
        replacement=mean(rs, "replacement_score"), completeness=mean(rs, "completeness_score"),
        error_mass=mean(rs, "error_mass"), cross_position=mean(rs, "cross_position"),
        distance={k: dist.get(k) for k in DIST},
        exact_split=dict(gdn_only=mean(rs, "exact_gdn_only"), attn_only=mean(rs, "exact_attn_only"),
                         mixed=mean(rs, "exact_mixed")),
        faith=faith)


def reweight(f, mix):
    tot = sum(mix.values())
    return sum(f[b] * mix[b] / tot for b in BANDS)


def main():
    global RES
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results", help="results root holding qwen35/, qwen3_matched/, qwen3/")
    ap.add_argument("--sinks", default="results/qwen35_sinks/summary.json")
    a = ap.parse_args()
    RES = ROOT / a.res
    models = {"qwen35_ours": qwen35()}
    if (RES / "qwen35_2b" / "summary.json").exists():
        models["qwen35_2b_ours"] = qwen35("qwen35_2b")
    for key, name in (("qwen3_ours_matched", "qwen3_matched"), ("qwen3_mwhanna", "qwen3")):
        if (RES / name / "summary.json").exists():
            models[key] = qwen3_like(name)
    mixes = {f"mix_of_{m}": models[m]["faith"]["real"]["n"] for m in models if m != "qwen35_2b_ours"}
    for m, v in models.items():
        for kind in ("real", "frozen"):
            v["faith"][kind]["reweighted"] = {mx: reweight(v["faith"][kind], n) for mx, n in mixes.items()}
    out = dict(models=models, band_mixes=mixes)
    sp = ROOT / a.sinks
    if sp.exists():
        out["sinks"] = json.load(open(sp))
    json.dump(out, open(RES / "matched_comparison.json", "w"), indent=1)

    f3 = lambda x: "—" if x is None else f"{x:.3f}"  # noqa: E731
    names = list(models)
    print("metric".ljust(34) + "".join(n.ljust(22) for n in names))
    for k in ("replacement", "completeness", "error_mass", "cross_position"):
        print(k.ljust(34) + "".join(f3(models[n][k]).ljust(22) for n in names))
    for k in DIST[:5]:
        print(f"cross d={k}".ljust(34) + "".join(f3(models[n]["distance"][k]).ljust(22) for n in names))
    for kind in ("real", "frozen"):
        for b in BANDS + ("pooled",):
            print(f"faith {kind} {b}".ljust(34) + "".join(f3(models[n]["faith"][kind][b]).ljust(22) for n in names))
        for mx in mixes:
            print(f"faith {kind} pooled@{mx}".ljust(34)
                  + "".join(f3(models[n]["faith"][kind]["reweighted"][mx]).ljust(22) for n in names))


if __name__ == "__main__":
    main()
