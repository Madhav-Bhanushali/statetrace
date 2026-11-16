"""Long-context case studies: where does information from far back in the prompt enter the circuit?

Three task families, each with a "needle" span stated early and a query at the end, separated by neutral filler
(distances ~60-500 tokens):
  retrieval  "The secret word for today is W." ... "The secret word for today is"            -> W
  two_hop    "Fact: NAME lives in CITY." ... "Fact: CITY is in COUNTRY." ... "NAME lives in the country of" -> COUNTRY
  induction  "The code is: a b c d." ... "Repeat the code: a b c"                         -> d

  python experiments/long_prompts.py build              # generate + screen (Qwen3.5 and Qwen3, no prefix)
  python experiments/long_prompts.py run --model qwen35 # graphs + exact path split with needle-sourced mass
  python experiments/long_prompts.py run --model qwen3 [--transcoders DIR --tag T]
  python experiments/long_prompts.py aggregate

Graphs keep the 8192 most influential features (all-feature graphs are too large at these lengths), so feature
completeness is not exact; logit completeness and the path split are unaffected (error nodes absorb the rest).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

PROMPTS = ROOT / "experiments" / "long_prompts.json"
OUT = ROOT / "runs" / "long"
RES = ROOT / "results" / "long"
MODELS = {"qwen35": "Qwen/Qwen3.5-0.8B", "qwen3": "Qwen/Qwen3-0.6B", "qwen35_2b": "Qwen/Qwen3.5-2B"}
DEFAULT_TC = {"qwen35": "runs/transcoders/qwen35_plt16k_k48/ckpt_000399M", "qwen35_2b": None,
              "qwen3": "mwhanna/qwen3-0.6b-transcoders-lowl0"}

FILLER = [
    "Rain fell steadily over the valley for most of the afternoon, and the river rose slowly against its stone "
    "banks. Farmers in the region usually plant barley in early spring, when the soil is still cool and the nights "
    "are long.",
    "The old railway line was built in the late nineteenth century to carry timber from the hills to the coast. "
    "Today only a short section remains, and volunteers run a small steam train on weekends during the summer.",
    "Most garden snails are active at night and during damp weather. They feed on leaves, fruit and decaying plant "
    "matter, and they can seal themselves inside their shells for weeks when conditions become too dry.",
    "The museum's collection includes maps, coins and household tools from several centuries. A small reading room "
    "on the second floor is open to visitors who wish to consult the archive by appointment.",
    "Bread dough needs time to rise because yeast produces gas slowly at room temperature. Bakers often leave it "
    "covered in a warm corner of the kitchen and fold it gently once or twice before shaping the loaf.",
    "The committee met on Tuesday to discuss the new schedule for the community hall. After a long debate, members "
    "agreed to open the building earlier on weekdays and to close it for cleaning on the first Monday of each month.",
    "Mountain goats are surefooted climbers that can stand on narrow ledges high above the valley floor. Their "
    "hooves have hard outer edges and soft inner pads, which give them grip on steep and uneven rock.",
    "During the winter months the harbour is quiet, and many of the fishing boats are pulled onto the shore for "
    "repairs. Fresh paint, new ropes and patched nets are usually ready before the spring season begins.",
]

RETRIEVAL = ["Mango", "violet", "falcon", "copper", "Lisbon", "pepper", "Oslo", "tiger"]
TWO_HOP = [("Alice", "Kyoto", "Japan"), ("Marco", "Lyon", "France"), ("Priya", "Pune", "India"),
           ("Tomas", "Porto", "Portugal"), ("Hana", "Busan", "Korea"), ("Lena", "Munich", "Germany")]
CODES = [("zarq", "meblo", "tifon", "gurp"), ("dax", "ulo", "fenk", "blorp"), ("kiv", "ostra", "pell", "numo"),
         ("vex", "tarn", "quil", "somb"), ("rilo", "gand", "efsu", "markt")]
GAPS = (1, 3, 6)  # number of filler paragraphs between needle and query (~60 / ~180 / ~360 tokens)


def filler(n, offset):
    return " ".join(FILLER[(offset + j) % len(FILLER)] for j in range(n))


def make_cases():
    cases = []
    for k, w in enumerate(RETRIEVAL):
        for gi, g in enumerate(GAPS):
            needle = f"The secret word for today is {w}."
            pre = filler(1, k)
            body = f"{pre} {needle} {filler(g, k + 1)} Question: What is the secret word for today? Answer: The secret word for today is"
            cases.append(dict(family="retrieval", gap=g, prompt=body, needle=needle, expected=w))
    for k, (name, city, country) in enumerate(TWO_HOP):
        for g in GAPS:
            n1, n2 = f"Fact: {name} lives in {city}.", f"Fact: {city} is a city in {country}."
            body = (f"{filler(1, k)} {n1} {filler(g, k + 2)} {n2} {filler(1, k + 5)} "
                    f"Question: Which country does {name} live in? Answer: {name} lives in the country of")
            cases.append(dict(family="two_hop", gap=g, prompt=body, needle=n1, needle2=n2, expected=country))
    for k, code in enumerate(CODES):
        for g in GAPS:
            needle = "The code is: " + " ".join(code) + "."
            body = f"{filler(1, k + 3)} {needle} {filler(g, k + 4)} Repeat the code exactly: " + " ".join(code[:3])
            cases.append(dict(family="induction", gap=g, prompt=body, needle=needle, expected=code[3]))
    return cases


def span_positions(tok, prompt: str, span: str) -> list[int]:
    """Token positions (no prefix) whose character range overlaps the first occurrence of span."""
    start = prompt.index(span)
    end = start + len(span)
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    return [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < end and b > start]


@torch.no_grad()
def build(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cases = make_cases()
    for key, name in MODELS.items():
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).cuda().eval()
        for c in cases:
            ids = tok(c["prompt"], add_special_tokens=False).input_ids
            p = model(torch.tensor([ids], device="cuda")).logits[0, -1].float().softmax(-1)
            top = int(p.argmax())
            exp_ids = tok(" " + c["expected"], add_special_tokens=False).input_ids
            c[key] = dict(top1=tok.decode([top]), p_top1=float(p[top]), n_tokens=len(ids),
                          expected_first_token=tok.decode([exp_ids[0]]), p_expected=float(p[exp_ids[0]]),
                          correct=top == exp_ids[0], expected_multitoken=len(exp_ids) > 1)
            c[key]["needle_positions"] = span_positions(tok, c["prompt"], c["needle"])
            if "needle2" in c:
                c[key]["needle2_positions"] = span_positions(tok, c["prompt"], c["needle2"])
            c[key]["query_distance"] = len(ids) - 1 - max(c[key]["needle_positions"])
        del model
        torch.cuda.empty_cache()
    for fam in ("retrieval", "two_hop", "induction"):
        fc = [c for c in cases if c["family"] == fam]
        for key in MODELS:
            print(f"{fam:10s} {key:7s} correct {sum(c[key]['correct'] for c in fc)}/{len(fc)}  "
                  f"tokens {min(c[key]['n_tokens'] for c in fc)}-{max(c[key]['n_tokens'] for c in fc)}")
    sel = [c for c in cases if c["qwen35"]["correct"] and not c["qwen35"]["expected_multitoken"]]
    print(f"selected (Qwen3.5 correct, single-token answer): {len(sel)}; of which Qwen3 also correct: "
          f"{sum(c['qwen3']['correct'] for c in sel)}")
    json.dump(dict(all=cases, selected=sel), open(PROMPTS, "w"), indent=1)


def run(a):
    import qwen35_paths as QP
    from sink_paths import sink_path_split, _dev_try
    from statetrace.attribution import attribute
    from statetrace.graph import compute_graph_scores
    from statetrace.replacement import ReplacementModel

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(a.gpu_gb / (torch.cuda.get_device_properties(0).total_memory / 2**30))
    key = a.model
    tag = a.tag or key
    tc = a.transcoders or DEFAULT_TC[key]
    tc = str(ROOT / tc) if not tc.startswith(("mwhanna/", "/")) and (ROOT / tc).exists() else tc
    cases = json.load(open(PROMPTS))["selected"]
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    rm = ReplacementModel.from_pretrained(MODELS[key], tc, dtype=torch.float32)
    rm.prepend_special = False
    hybrid = key.startswith("qwen35")
    order = list(enumerate(cases))
    if a.reverse:
        order = order[::-1]
    for i, c in order:
        fp = out / f"l{i:02d}.json"
        if fp.exists() or (a.only and i not in [int(x) for x in a.only.split(",")]):
            continue
        try:
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            exp_ids = rm.tokenizer.encode(" " + c["expected"], add_special_tokens=False)
            g, ex = attribute(c["prompt"], rm, max_n_logits=10, desired_logit_prob=0.95, batch_size=a.batch_size,
                              max_feature_nodes=a.max_feature_nodes, return_extras=True)
            targets_arg = None
            if int(g.logit_targets[0].vocab_idx) != exp_ids[0]:
                ids = [exp_ids[0]] + [int(t_.vocab_idx) for t_ in g.logit_targets if int(t_.vocab_idx) != exp_ids[0]]
                targets_arg = torch.tensor(ids[:10])
                del g, ex
                g, ex = attribute(c["prompt"], rm, attribution_targets=targets_arg, max_n_logits=10,
                                  desired_logit_prob=0.95, batch_size=a.batch_size, max_feature_nodes=a.max_feature_nodes,
                                  return_extras=True)
            nl = g.n_logits
            A = g.adjacency_matrix.double()
            d_l = A[-nl:].sum(1) + ex["logit_bias"].double().cpu() - ex["logit_target"].double().cpu()
            logit_err = float((d_l.abs() / ex["logit_target"].double().cpu().abs()).max())
            del A
            rep, comp = _dev_try(lambda graph, device: compute_graph_scores(graph.to(device)) if device != "cpu"
                                 else compute_graph_scores(graph), g)
            g.to("cpu")
            needle = c[key if key in c else "qwen35"]["needle_positions"]
            if hybrid:
                ctx = ex["ctx"]
                tg = QP.logit_targets_like(rm, ctx, attribution_targets=targets_arg)
                lv = tg.logit_vectors
                sel = g.selected_features
                A_g = QP.variant_adjacency_selected(rm, ctx, QP.PathMaskBackend(diag_gdn=False, diag_attn=True), lv, sel)
                A_a = QP.variant_adjacency_selected(rm, ctx, QP.PathMaskBackend(diag_gdn=True, diag_attn=False), lv, sel)
            else:
                A_g = A_a = None
            split = _dev_try(sink_path_split, g, A_g, A_a, sink_pos=tuple(needle))
            sinks = _dev_try(sink_path_split, g, A_g, A_a, sink_pos=(0, 1))
            res = dict(index=i, family=c["family"], gap=c["gap"], expected=c["expected"], n_tokens=len(g.input_tokens),
                       query_distance=c[key if key in c else "qwen35"]["query_distance"], needle_positions=needle,
                       target_prob=float(g.logit_probabilities[0]), forced=targets_arg is not None,
                       n_features=int(g.n_features), logit_completeness_max_rel_err=logit_err,
                       replacement_score=rep, completeness_score=comp,
                       needle=dict(fraction_of_total=split["removed"]["fraction_of_total"],
                                   cross_split=split["removed"]["cross_split"],
                                   logit_row_split=split["sink_sourced"]["top_logit_row_split"],
                                   logit_row_mass=split["sink_sourced"]["total_mass"] / max(split["all"]["total_mass"], 1e-30)),
                       all=split["all"], sink_removed=sinks["removed"],
                       seconds=time.time() - t,
                       peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0)
            json.dump(res, open(fp, "w"), indent=1)
            ns = res["needle"]["cross_split"]
            print(f"[{i}] {c['family']:9s} gap={c['gap']} T={res['n_tokens']} p={res['target_prob']:.2f} "
                  f"needle mass={res['needle']['fraction_of_total']:.3f} gdn/attn/mixed="
                  f"{ns['gdn_only']:.3f}/{ns['attn_only']:.3f}/{ns['mixed']:.3f} repl={rep:.2f} "
                  f"{res['seconds']:.0f}s {res['peak_vram_gb']:.1f}GB", flush=True)
            del g, ex, A_g, A_a
        except Exception:
            traceback.print_exc()
            print(f"[{i}] FAILED", flush=True)
        torch.cuda.empty_cache()


def aggregate(a):
    RES.mkdir(parents=True, exist_ok=True)
    out = {}
    for d in sorted(p for p in OUT.iterdir() if p.is_dir()):
        rows = [json.load(open(f)) for f in sorted(d.glob("l*.json"))]
        if not rows:
            continue
        by = {}
        for fam in sorted({r["family"] for r in rows}) + ["_all"]:
            for gap in sorted({r["gap"] for r in rows}) + ["_all"]:
                rr = [r for r in rows if (fam == "_all" or r["family"] == fam) and (gap == "_all" or r["gap"] == gap)]
                if not rr:
                    continue
                m = lambda f: sum(f(r) for r in rr) / len(rr)  # noqa: E731
                by[f"{fam}/gap{gap}"] = dict(
                    n=len(rr), n_tokens=m(lambda r: r["n_tokens"]), query_distance=m(lambda r: r["query_distance"]),
                    needle_fraction=m(lambda r: r["needle"]["fraction_of_total"]),
                    needle_gdn_only=m(lambda r: r["needle"]["cross_split"]["gdn_only"]),
                    needle_attn_only=m(lambda r: r["needle"]["cross_split"]["attn_only"]),
                    needle_mixed=m(lambda r: r["needle"]["cross_split"]["mixed"]),
                    replacement=m(lambda r: r["replacement_score"]),
                    target_prob=m(lambda r: r["target_prob"]),
                    max_logit_err=max(r["logit_completeness_max_rel_err"] for r in rr),
                    max_vram_gb=max(r["peak_vram_gb"] for r in rr))
        out[d.name] = dict(n=len(rows), by=by)
        with open(RES / f"{d.name}_per_prompt.csv", "w") as f:
            cols = ["index", "family", "gap", "n_tokens", "query_distance", "target_prob", "forced", "n_features",
                    "replacement_score", "completeness_score", "logit_completeness_max_rel_err"]
            f.write(",".join(cols + ["needle_fraction", "needle_gdn_only", "needle_attn_only", "needle_mixed"]) + "\n")
            for r in rows:
                ns = r["needle"]["cross_split"]
                f.write(",".join(str(r[c]) for c in cols) + f",{r['needle']['fraction_of_total']},{ns['gdn_only']},"
                        f"{ns['attn_only']},{ns['mixed']}\n")
    json.dump(out, open(RES / "summary.json", "w"), indent=1)
    for k, v in out.items():
        print(f"== {k} ({v['n']} prompts)")
        for kk, s in v["by"].items():
            print(f"  {kk:22s} n={s['n']:2d} T={s['n_tokens']:.0f} dist={s['query_distance']:.0f} needle={s['needle_fraction']:.3f} "
                  f"gdn/attn/mixed={s['needle_gdn_only']:.3f}/{s['needle_attn_only']:.3f}/{s['needle_mixed']:.3f} "
                  f"repl={s['replacement']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "aggregate"])
    ap.add_argument("--model", choices=list(MODELS), default="qwen35")
    ap.add_argument("--transcoders", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--max-feature-nodes", type=int, default=8192)
    ap.add_argument("--gpu-gb", type=float, default=12.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--reverse", action="store_true", help="process prompts from the end (second worker)")
    a = ap.parse_args()
    dict(build=build, run=run, aggregate=aggregate)[a.cmd](a)


if __name__ == "__main__":
    main()
