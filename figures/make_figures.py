"""Regenerate every README / report figure from results/ (no GPU, no model needed).

    python figures/make_figures.py            # writes figures/<name>_{light,dark}.{png,svg}

Colours: categorical slots 1-3 of the dataviz reference palette (blue / orange / aqua), validated
for CVD separation in both modes.  Same colour = same entity in every figure:
    blue   = Gated DeltaNet (GDN) paths / the hybrid Qwen3.5
    orange = full-attention paths / the pure-attention Qwen3
    aqua   = mixed paths (cross through both mixer types)
    gray   = same-position (no token mixing)
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
import os  # noqa: E402
RES = ROOT / os.environ.get("ST_RES", "results")  # e.g. results/np
Q3 = os.environ.get("ST_Q3", "qwen3")  # baseline folder: qwen3 (public PLTs) or qwen3_matched
OUT = ROOT / "figures"

THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781", grid="#e1e0d9",
                  axis="#c3c2b7", gdn="#2a78d6", attn="#eb6834", mixed="#1baf7a", same="#c3c2b7",
                  seq=["#fcfcfb", "#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"]),
    "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", muted="#898781", grid="#2c2c2a",
                 axis="#383835", gdn="#3987e5", attn="#d95926", mixed="#199e70", same="#4a4a46",
                 seq=["#1a1a19", "#104281", "#1c5cab", "#3987e5", "#86b6ef", "#cde2fb"]),
}
CATEGORY_ORDER = ["factual", "twohop", "induction", "multilingual", "antonym", "completion", "agreement",
                  "arithmetic"]
CATEGORY_LABEL = {"twohop": "two-hop", "multilingual": "translation"}


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _style(t):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10, "axes.facecolor": t["surface"], "figure.facecolor": t["surface"],
        "savefig.facecolor": t["surface"], "text.color": t["ink"], "axes.labelcolor": t["ink2"],
        "axes.edgecolor": t["axis"], "xtick.color": t["muted"], "ytick.color": t["muted"],
        "xtick.labelcolor": t["ink2"], "ytick.labelcolor": t["ink2"], "axes.titlecolor": t["ink"],
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "grid.color": t["grid"], "grid.linewidth": 0.8, "legend.frameon": False,
        "legend.labelcolor": t["ink2"], "svg.fonttype": "none",
    })


def _save(fig, name, theme):
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}_{theme}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- (a)
def fig_paths_by_category(t, theme):
    q35 = _rows(RES / "qwen35" / "per_prompt.csv")
    q3 = _rows(RES / Q3 / "per_prompt.csv")
    by35, by3 = defaultdict(list), defaultdict(list)
    for r in q35:
        by35[r["category"]].append(r)
    for r in q3:
        by3[r["category"]].append(r)
    cats = ["_all"] + [c for c in CATEGORY_ORDER if c in by35]
    by35["_all"], by3["_all"] = q35, q3

    fig, ax = plt.subplots(figsize=(8.2, 0.62 * len(cats) + 1.4))
    h, gap = 0.36, 0.06
    seg_kw = dict(height=h, edgecolor=t["surface"], linewidth=1.6)
    yticks, ylabels = [], []
    for i, c in enumerate(cats):
        y0 = -i * 1.0
        a = by35[c]
        vals = [mean(float(r[k]) for r in a) for k in ("same_position", "exact_gdn_only", "exact_attn_only",
                                                       "exact_mixed")]
        left = 0.0
        for v, col in zip(vals, (t["same"], t["gdn"], t["attn"], t["mixed"])):
            ax.barh(y0 + (h + gap) / 2, v, left=left, color=col, **seg_kw)
            left += v
        b = by3[c]
        same3 = mean(float(r["same_position"]) for r in b)
        cross3 = mean(float(r["cross_position"]) for r in b)
        ax.barh(y0 - (h + gap) / 2, same3, color=t["same"], **seg_kw)
        ax.barh(y0 - (h + gap) / 2, cross3, left=same3, color=t["attn"], **seg_kw)
        ax.text(1.01, y0 + (h + gap) / 2, f"{1 - vals[0]:.2f}", va="center", fontsize=8, color=t["ink2"])
        ax.text(1.01, y0 - (h + gap) / 2, f"{cross3:.2f}", va="center", fontsize=8, color=t["ink2"])
        ax.text(-0.01, y0 + (h + gap) / 2, "Qwen3.5", va="center", ha="right", fontsize=7.5, color=t["muted"])
        ax.text(-0.01, y0 - (h + gap) / 2, "Qwen3", va="center", ha="right", fontsize=7.5, color=t["muted"])
        name = "all 42 prompts" if c == "_all" else CATEGORY_LABEL.get(c, c)
        ax.text(-0.115, y0, f"{name}\n(n={len(a)})", va="center", ha="right", fontsize=9, color=t["ink"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of total edge influence on the answer logit")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.text(1.01, 0.62, "cross-\nposition", fontsize=7.5, color=t["muted"], va="bottom")
    handles = [plt.Rectangle((0, 0), 1, 1, color=t[k]) for k in ("same", "gdn", "attn", "mixed")]
    ax.legend(handles, ["same position", "GDN-only path", "attention-only path", "mixed path"],
              ncol=4, loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=8.5, handlelength=1.2)
    ax.set_title("Where does information move between tokens?", pad=26)
    _save(fig, "fig_a_paths_by_category", theme)


# ----------------------------------------------------------------------------------------------- (b)
def fig_distance(t, theme):
    d = [r for r in _rows(RES / "qwen35" / "distance_profile.csv")]
    q3 = _rows(RES / Q3 / "per_prompt.csv")
    bins = ["1-1", "2-3", "4-7", "8-15", "16-31"]
    labels = ["1", "2–3", "4–7", "8–15", "16–31"]
    x = np.arange(len(bins))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)
    for ax, subset, title in ((axes[0], "all", "All 42 prompts"),
                              (axes[1], "long_range", "Induction + two-hop (7 prompts)")):
        rows = {r["distance"]: r for r in d if r["subset"] == subset}
        for key, col, lab in (("gdn_only", t["gdn"], "Qwen3.5 · GDN-only"),
                              ("attn_only", t["attn"], "Qwen3.5 · attention-only"),
                              ("mixed", t["mixed"], "Qwen3.5 · mixed")):
            ax.plot(x, [float(rows[b][key]) for b in bins], color=col, lw=2, marker="o", ms=5.5,
                    markeredgecolor=t["surface"], markeredgewidth=1.5, label=lab, zorder=3)
        if subset == "all":
            y3 = [mean(float(r[f"cross_d{b}"]) for r in q3) for b in bins]
            ax.plot(x, y3, color=t["attn"], lw=2, ls=(0, (4, 2.5)), marker="s", ms=5,
                    markeredgecolor=t["surface"], markeredgewidth=1.5, label="Qwen3 · attention (all paths)",
                    zorder=2)
        ax.set_xticks(x, labels)
        ax.set_xlabel("token distance between source and target")
        ax.set_title(title, fontsize=10)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_ylim(0, None)
    axes[0].set_ylabel("share of total edge influence")
    h1, l1 = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    fig.legend(h1, l1, ncol=2, loc="lower left", bbox_to_anchor=(0.06, 0.80), fontsize=8.5)
    fig.suptitle("How far back does influence reach?", x=0.065, y=0.99, ha="left", fontsize=11,
                 fontweight="bold", color=t["ink"])
    _save(fig, "fig_b_distance", theme)


# ----------------------------------------------------------------------------------------------- (c)
def fig_faithfulness(t, theme):
    r35 = json.load(open(RES / "qwen35" / "faithfulness_real_summary.json"))
    f35 = json.load(open(RES / "qwen35" / "faithfulness_frozen_summary.json"))
    q3 = json.load(open(RES / Q3 / "summary.json"))["faithfulness"]
    bands = ["early", "mid", "late"]

    def get35(s):
        return ([s["bands_relative_depth"][b]["total"]["spearman"] for b in bands] + [s["pooled"]["total"]["spearman"]],
                [s["bands_relative_depth"][b]["n"] for b in bands] + [s["pooled"]["n"]])

    def get3(s):
        return ([s["by_band"][b]["total"]["spearman"] for b in bands] + [s["pooled"]["total"]["spearman"]],
                [s["by_band"][b]["n"] for b in bands] + [s["pooled"]["n"]])

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7), sharey=True)
    x = np.arange(4)
    w = 0.36
    for ax, (v35, n35), (v3, n3), title in (
            (axes[0], get35(r35), get3(q3["real"]), "Real model (ablation)"),
            (axes[1], get35(f35), get3(q3["frozen"]), "Frozen (linearised) model")):
        for off, vals, ns, col, lab in ((-w / 2 - 0.01, v35, n35, t["gdn"], "Qwen3.5 (hybrid)"),
                                        (w / 2 + 0.01, v3, n3, t["attn"], "Qwen3 (pure attention)")):
            ax.bar(x + off, vals, width=w, color=col, label=lab, zorder=3)
            for xi, v, n in zip(x + off, vals, ns):
                ax.text(xi, max(v, 0) + 0.02, f"{v:.2f}", ha="center", fontsize=7.5, color=t["ink2"])
                ax.text(xi, -0.075, f"n={n}", ha="center", fontsize=6.5, color=t["muted"])
        ax.axhline(0, color=t["axis"], lw=1)
        ax.set_xticks(x, ["early", "mid", "late", "pooled"])
        ax.tick_params(axis="x", pad=12)
        ax.set_title(title, fontsize=10)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.12, 1.05)
    axes[0].set_ylabel("Spearman ρ, predicted vs measured")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.legend(h, l, ncol=2, loc="lower left", bbox_to_anchor=(0.06, 0.86), fontsize=8.5)
    fig.suptitle("Do graph predictions match feature ablations?", x=0.065, y=0.99, ha="left", fontsize=11,
                 fontweight="bold", color=t["ink"])
    _save(fig, "fig_c_faithfulness", theme)


# ----------------------------------------------------------------------------------------------- (d)
def fig_maps(t, theme):
    """Top row: the two-hop prompt, with the GDN and attention heads that write most from ' Eiff' (position 4) to the
    answer position (experiments/gdn_head_contrib.py). Bottom row: the induction prompt, with a sink-dominated GDN
    head and the strongest induction head. Shared square-root colour scale."""
    from matplotlib.colors import PowerNorm
    from matplotlib.patches import Rectangle

    top = json.load(open(RES / "qwen35" / "top_head_maps.json"))
    ep = RES / "qwen35" / "eiffel_heads.json"
    eif = json.load(open(ep if ep.exists() else ROOT / "results" / "qwen35" / "eiffel_heads.json"))
    g_best = "L{layer}H{head}".format(**eif["ranking"]["gdn"][0])
    a_best = "L{layer}H{head}".format(**eif["ranking"]["attn"][0])
    cmap = LinearSegmentedColormap.from_list("seq", t["seq"])
    norm = PowerNorm(0.5, vmin=0, vmax=1)

    def lab(h):
        return h.replace("L", "L").replace("H", " H")

    panels = [(eif["tokens"], eif["heads"][g_best], f"two-hop · GDN {lab(g_best)}",
               (eif["target"], eif["source"])),
              (eif["tokens"], eif["heads"][a_best], f"two-hop · attention {lab(a_best)}",
               (eif["target"], eif["source"])),
              (top["p10"]["tokens"], top["p10"]["heads"]["L22H13"], "induction · GDN L22 H13 (sink)",
               None),
              (top["p10"]["tokens"], top["p10"]["heads"]["L11H1"], "induction · attention L11 H1",
               None)]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.0), gridspec_kw=dict(height_ratios=[27, 13]),
                             layout="constrained")
    im = None
    for ax, (tokens, head, title, mark) in zip(axes.flat, panels):
        toks = [s.replace("<|im_end|>", "⟨bos⟩").replace("\n", "\\n") for s in tokens]
        m = np.array(head["abs_row_normalised"], dtype=float)
        m = np.where(np.tril(np.ones_like(m)) > 0, m, np.nan)
        im = ax.imshow(m, cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
        if mark:
            r, c = mark
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec=t["attn"], lw=1.8))
        ax.set_xticks(range(len(toks)), toks, rotation=90, fontsize=6.5)
        ax.set_yticks(range(len(toks)), toks, fontsize=6.5)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("source (key) token", fontsize=8)
        ax.set_ylabel("query token", fontsize=8)
    cb = fig.colorbar(im, ax=axes, shrink=0.35, location="right")
    cb.set_label("|effective attention|, row-normalised (sqrt scale)", color=t["ink2"], fontsize=8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=t["muted"], labelsize=7, labelcolor=t["ink2"])
    fig.suptitle("Frozen Gated DeltaNet heads as attention matrices, next to attention heads", x=0.02, ha="left", fontsize=10.5, fontweight="bold",
                 color=t["ink"])
    _save(fig, "fig_d_effective_attention", theme)


# ----------------------------------------------------------------------------------------------- (e)
def fig_layers(t, theme):
    lm = _rows(RES / "qwen35" / "layer_mass.csv")
    q3 = _rows(RES / Q3 / "per_layer.csv")
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.6), sharey=True)
    ax = axes[0]
    xs = [int(r["layer"]) for r in lm]
    cols = [t["gdn"] if r["mixer"] == "gdn" else t["attn"] for r in lm]
    ax.bar(xs, [float(r["feature_mass"]) for r in lm], color=cols, width=0.8, zorder=3)
    ax.set_xticks(xs, [str(x) for x in xs], fontsize=8)
    ax.set_title("Qwen3.5-0.8B: feature influence by layer", fontsize=10)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=t["gdn"]), plt.Rectangle((0, 0), 1, 1, color=t["attn"])],
              ["layer mixer = Gated DeltaNet (18)", "layer mixer = full attention (6)"], fontsize=8.5,
              loc="upper right")
    by = defaultdict(list)
    for r in q3:
        by[int(r["layer"])].append(float(r["feature_mass"]))
    ax2 = axes[1]
    l3 = sorted(by)
    ax2.bar(l3, [mean(by[i]) for i in l3], color=t["attn"], width=0.8, zorder=3)
    ax2.set_xticks(l3, [str(x) for x in l3], fontsize=8)
    ax2.set_title("Qwen3-0.6B (all 28 layers full attention; different transcoders)", fontsize=10)
    ax2.set_xlabel("layer")
    for a in axes:
        a.yaxis.grid(True)
        a.set_axisbelow(True)
        a.set_ylabel("share of influence")
    fig.suptitle("Which layers' features carry the answer?", x=0.065, y=1.0, ha="left", fontsize=11,
                 fontweight="bold", color=t["ink"])
    fig.tight_layout()
    _save(fig, "fig_e_layers", theme)



# ----------------------------------------------------------------------------------------------- (f)
def fig_long(t, theme):
    """Needle-sourced influence on long prompts, by family and needle-to-query gap: recurrent vs attention."""
    sp = ROOT / "results" / "long" / "summary.json"
    if not sp.exists():
        return
    lg = json.load(open(sp))
    if "qwen35" not in lg:
        return
    by = lg["qwen35"]["by"]
    fams = [("retrieval", "Retrieval"), ("two_hop", "Two-hop"), ("induction", "Induction")]
    gaps = sorted({int(k.split("/gap")[1]) for k in by if not k.endswith("_all")})
    fig, axes = plt.subplots(1, len(fams), figsize=(9.6, 3.4), sharey=True)
    for ax, (fam, title) in zip(axes, fams):
        rows = [by.get(f"{fam}/gap{g}") for g in gaps]
        ok = [i for i, r in enumerate(rows) if r]
        if not ok:
            continue
        x = np.array([rows[i]["query_distance"] for i in ok])
        for key, col, lab in (("needle_gdn_only", t["gdn"], "Qwen3.5 · recurrent-only"),
                              ("needle_attn_only", t["attn"], "Qwen3.5 · attention-only"),
                              ("needle_mixed", t["mixed"], "Qwen3.5 · mixed")):
            ax.plot(x, [rows[i][key] for i in ok], color=col, lw=2, marker="o", ms=5.5,
                    markeredgecolor=t["surface"], markeredgewidth=1.5, label=lab, zorder=3)
        for other, ls, lab in (("qwen3_matched", (0, (4, 2.5)), "Qwen3 · attention (matched PLTs)"),):
            if other in lg:
                ob = lg[other]["by"]
                orow = [ob.get(f"{fam}/gap{g}") for g in gaps]
                ok2 = [i for i, r in enumerate(orow) if r]
                if ok2:
                    ax.plot([orow[i]["query_distance"] for i in ok2], [orow[i]["needle_attn_only"] for i in ok2],
                            color=t["attn"], lw=2, ls=ls, marker="s", ms=5, markeredgecolor=t["surface"],
                            markeredgewidth=1.5, label=lab, zorder=2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("tokens between needle and query")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_ylim(0, None)
    axes[0].set_ylabel("needle-sourced share of influence")
    h1, l1 = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    fig.legend(h1, l1, ncol=2, loc="lower left", bbox_to_anchor=(0.06, 0.80), fontsize=8.5)
    fig.suptitle("Where does information from far back in the context travel?", x=0.065, y=0.99, ha="left",
                 fontsize=11, fontweight="bold", color=t["ink"])
    _save(fig, "fig_f_long_context", theme)

def fig_route(t, theme):
    """Attribution vs necessity: the needle's attributed influence by route, next to top-1 survival when the route is cut."""
    sp, rp = ROOT / "results" / "long" / "summary.json", ROOT / "results" / "route_ablation" / "qwen35.json"
    if not (sp.exists() and rp.exists()):
        return
    by = json.load(open(sp)).get("qwen35", {}).get("by", {})
    ra = json.load(open(rp))["summary"]["by"]
    lp = ROOT / "results" / "route_ablation" / "large_qwen35.json"
    if lp.exists():                                   # larger generated prompt set (same cuts)
        ra = json.load(open(lp))["summary"]["by"]
    fams = [("retrieval", "Retrieval"), ("induction", "Copying"), ("two_hop", "Two-hop")]
    if any(f"{f}/gap_all" not in by or f"{f}/gap_all" not in ra for f, _ in fams):
        return
    x, w = np.arange(len(fams)), 0.36
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    share = {k: [] for k in ("gdn", "attn")}
    for f, _ in fams:
        r = by[f"{f}/gap_all"]
        tot = r["needle_gdn_only"] + r["needle_attn_only"] + r["needle_mixed"]
        share["gdn"].append(100 * r["needle_gdn_only"] / tot)
        share["attn"].append(100 * r["needle_attn_only"] / tot)
    surv = {"gdn": [100 * ra[f"{f}/gap_all"]["gdn_top1"] for f, _ in fams],
            "attn": [100 * ra[f"{f}/gap_all"]["attn_top1"] for f, _ in fams]}
    panels = ((axes[0], share, "What the graph shows", "share of the needle's influence (%)",
               ("on recurrent-only paths", "on attention-only paths")),
              (axes[1], surv, "What the model needs", "answer still correct (%)",
               ("after cutting the recurrent route", "after cutting the attention route")))
    for ax, d, title, ylab, labs in panels:
        for i, (k, col) in enumerate((("gdn", t["gdn"]), ("attn", t["attn"]))):
            bars = ax.bar(x + (i - 0.5) * w, d[k], w * 0.94, color=col, label=labs[i], zorder=3)
            for b, v in zip(bars, d[k]):
                ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5,
                        color=t["ink2"])
        ax.set_xticks(x, [n for _, n in fams])
        ax.set_ylim(0, 118)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, fontsize=8.5, frameon=False)
    fig.suptitle("Recurrent paths carry more of the influence, but the model only needs attention", x=0.065, y=0.99,
                 ha="left", fontsize=11, fontweight="bold", color=t["ink"])
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, "fig_g_route_cuts", theme)


def main():
    for theme, t in THEMES.items():
        _style(t)
        fig_paths_by_category(t, theme)
        fig_distance(t, theme)
        fig_faithfulness(t, theme)
        fig_maps(t, theme)
        fig_layers(t, theme)
        fig_long(t, theme)
        fig_route(t, theme)
    print("wrote", sorted(p.name for p in OUT.glob("fig_*")))


if __name__ == "__main__":
    main()
