"""Generate paper/appendix_tables.tex (prompt lists) from experiments/*.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def esc(s: str) -> str:
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in s)


def main():
    cases = json.load(open(ROOT / "experiments" / "case_study_prompts.json"))["selected"]
    out = [r"\begin{small}", r"\begin{longtable}{rlp{0.62\linewidth}l}", r"\toprule",
           r"\# & Category & Prompt & Answer\\\midrule", r"\endhead"]
    for i, c in enumerate(cases):
        out.append(f"{i} & {esc(c['category'])} & {esc(c['prompt'])} & {esc(c['qwen35_0p8b']['top1'].strip())}\\\\")
    out += [r"\bottomrule", r"\end{longtable}", r"\end{small}"]
    lp = ROOT / "experiments" / "long_prompts.json"
    if lp.exists():
        sel = json.load(open(lp))["selected"]
        fams = {}
        for c in sel:
            fams.setdefault(c["family"], []).append(c)
        out += ["", r"\paragraph{Long-context prompts.} " + ", ".join(
            f"{esc(k)}: {len(v)} prompts ({min(c['qwen35']['n_tokens'] for c in v)}--{max(c['qwen35']['n_tokens'] for c in v)} tokens)"
            for k, v in fams.items()) + ". Example needles: " + "; ".join(
            "``" + esc(v[0]["needle"]) + "''" for v in fams.values()) + "."]
    lab = ROOT / "results" / "features" / "qwen35_labels.json"
    if lab.exists():
        L = json.load(open(lab))
        cats = ["antonym", "arithmetic", "completion", "twohop", "factual", "multilingual"]
        rowsf = [r for r in L["features"] if r.get("category") in cats]
        rowsf.sort(key=lambda r: (cats.index(r["category"]), r["layer"]))
        ft = [r"\begin{table}[t]\centering\small", r"\begin{tabularx}{\linewidth}{llrX}\toprule",
              r"Prompt type & Feature & Density & Label (from top held-out contexts and logit lens)\\\midrule"]
        names = {"twohop": "two-hop", "multilingual": "translation"}
        for r in rowsf:
            ft.append(f"{names.get(r['category'], r['category'])} & L{r['layer']}\\,\\#{r['feature']} & "
                      f"{100 * r['density']:.2f}\\% & {esc(r['label'])}\\\\")
        ft += [r"\bottomrule\end{tabularx}",
               r"\caption{Hand labels for the most influential Qwen3.5 features in 12 case-study graphs. Density is the "
               r"fraction of held-out tokens on which the feature fires.}\label{tab:features}", r"\end{table}"]
        (ROOT / "paper" / "features_table.tex").write_text("\n".join(ft) + "\n")
    (ROOT / "paper" / "appendix_tables.tex").write_text("\n".join(out) + "\n")
    print("wrote paper/appendix_tables.tex")


if __name__ == "__main__":
    main()
