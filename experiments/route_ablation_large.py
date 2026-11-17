"""Large causal route test and layer/head localisation in the real (unfrozen) model.

Extends experiments/route_ablation.py from the 57 hand-built long prompts to a few hundred generated ones per family,
and localises the attention route:

  routes   -- cut the recurrent route, the attention route, or both, at the needle positions P (plus controls on filler)
  only L   -- cut the needle out of one layer's mixer only (necessity of a single layer)
  keep L   -- cut the needle out of every attention layer except L (sufficiency of a single attention layer)
  head L.h -- cut the needle out of one attention head only, by splicing that head's slice of the o_proj input

A cut never changes how the needle itself is processed: rows in P keep the clean mixer output, all other rows get the
output computed with P removed as a source (see route_ablation.py).

    python experiments/route_ablation_large.py --model Qwen/Qwen3.5-0.8B --out results/route_ablation/large_qwen35.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]

FILLER = json.loads(json.dumps([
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
]))
WORDS = ("Mango violet falcon copper Lisbon pepper Oslo tiger apple river silver garden window candle marble forest "
         "rocket piano lemon dragon bridge castle planet button ginger hammer island jacket kitten ladder mirror "
         "orange pencil rabbit saddle tunnel velvet walnut zebra anchor").split()
TWO_HOP = [("Alice", "Kyoto", "Japan"), ("Marco", "Lyon", "France"), ("Priya", "Pune", "India"),
           ("Tomas", "Porto", "Portugal"), ("Hana", "Busan", "Korea"), ("Lena", "Munich", "Germany"),
           ("Omar", "Cairo", "Egypt"), ("Sofia", "Milan", "Italy"), ("Diego", "Seville", "Spain"),
           ("Anna", "Krakow", "Poland"), ("Lucas", "Recife", "Brazil"), ("Mei", "Chengdu", "China"),
           ("Ivan", "Kazan", "Russia"), ("Elif", "Izmir", "Turkey"), ("Noah", "Calgary", "Canada"),
           ("Zara", "Lahore", "Pakistan"), ("Kofi", "Kumasi", "Ghana"), ("Nina", "Bergen", "Norway"),
           ("Pablo", "Cusco", "Peru"), ("Aiko", "Osaka", "Japan"), ("Emma", "Geneva", "Switzerland"),
           ("Hugo", "Malmo", "Sweden"), ("Tariq", "Fez", "Morocco"), ("Linh", "Hue", "Vietnam"),
           ("Mateo", "Cordoba", "Argentina"), ("Freya", "Aarhus", "Denmark"), ("Arjun", "Jaipur", "India"),
           ("Chloe", "Perth", "Australia"), ("Jonas", "Graz", "Austria"), ("Sara", "Haifa", "Israel")]
GAPS = (1, 3, 6)
OFFSETS = (0, 3)


def filler(n, offset):
    return " ".join(FILLER[(offset + j) % len(FILLER)] for j in range(n))


def nonsense_codes(n, seed=0):
    rng = random.Random(seed)
    cons, vow = "bdfgklmnprstvz", "aeiou"
    codes = []
    while len(codes) < n:
        ws = []
        while len(ws) < 4:
            w = rng.choice(cons) + rng.choice(vow) + rng.choice(cons) + rng.choice(vow) + rng.choice(["", rng.choice(cons)])
            if all(w[:2] != x[:2] for x in ws):
                ws.append(w)
        codes.append(tuple(ws))
    return codes


def make_cases():
    cases = []
    for k, w in enumerate(WORDS):
        for g in GAPS:
            for o in OFFSETS:
                needle = f"The secret word for today is {w}."
                body = (f"{filler(1, k + o)} {needle} {filler(g, k + o + 1)} Question: What is the secret word for today? "
                        f"Answer: The secret word for today is")
                cases.append(dict(family="retrieval", gap=g, prompt=body, needles=[needle], expected=w))
    for k, (name, city, country) in enumerate(TWO_HOP):
        for g in GAPS:
            for o in OFFSETS:
                n1, n2 = f"Fact: {name} lives in {city}.", f"Fact: {city} is a city in {country}."
                body = (f"{filler(1, k + o)} {n1} {filler(g, k + o + 2)} {n2} {filler(1, k + o + 5)} "
                        f"Question: Which country does {name} live in? Answer: {name} lives in the country of")
                cases.append(dict(family="two_hop", gap=g, prompt=body, needles=[n1, n2], expected=country))
    for k, code in enumerate(nonsense_codes(40)):
        for g in GAPS:
            for o in OFFSETS:
                needle = "The code is: " + " ".join(code) + "."
                body = f"{filler(1, k + o + 3)} {needle} {filler(g, k + o + 4)} Repeat the code exactly: " + " ".join(code[:3])
                cases.append(dict(family="induction", gap=g, prompt=body, needles=[needle], expected=code[3]))
    return cases


def span_positions(tok, prompt, span):
    start = prompt.index(span)
    end = start + len(span)
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    return [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < end and b > start]


class Cut:
    def __init__(self, model):
        self.mix = []
        for i, layer in enumerate(model.model.layers):
            kind, m = ("gdn", layer.linear_attn) if hasattr(layer, "linear_attn") else ("attn", layer.self_attn)
            self.mix.append((i, kind, m))
            m._st_orig_forward = m.forward
            m.forward = self._wrap(i, kind, m)
        cfg = getattr(model.config, "text_config", model.config)
        self.n_heads = cfg.num_attention_heads
        self.clear()

    def clear(self):
        self.P, self.kinds, self.layers, self.head = [], set(), None, None

    def set(self, P, kinds=(), layers=None, head=None):
        self.P, self.kinds, self.layers, self.head = list(P), set(kinds), layers, head

    def _zero_rows(self, value):
        def hook(mod, inp, out):
            o = out.clone()
            o[:, self.P] = value
            return o
        return hook

    def _cut_run(self, kind, m, args, kw):
        hs = [m.in_proj_qkv.register_forward_hook(self._zero_rows(0.0)),
              m.in_proj_b.register_forward_hook(self._zero_rows(-1e4))] if kind == "gdn" else \
             [m.v_proj.register_forward_hook(self._zero_rows(0.0))]
        try:
            return m._st_orig_forward(*args, **kw)
        finally:
            for h in hs:
                h.remove()

    def _wrap(self, idx, kind, m):
        def fwd(*args, **kw):
            if not self.P:
                return m._st_orig_forward(*args, **kw)
            if self.head is not None and self.head[0] == idx:      # one attention head: splice its o_proj input slice
                cap = {}
                h1 = m.o_proj.register_forward_pre_hook(lambda mod, inp: cap.__setitem__("x", inp[0]))
                try:
                    self._cut_run(kind, m, args, kw)
                finally:
                    h1.remove()

                def pre(mod, inp):
                    x = inp[0].clone()
                    hd = x.shape[-1] // self.n_heads
                    sl = slice(self.head[1] * hd, (self.head[1] + 1) * hd)
                    cutrows = torch.ones(x.shape[1], dtype=torch.bool, device=x.device)
                    cutrows[self.P] = False
                    x[:, cutrows, sl] = cap["x"][:, cutrows, sl]
                    return (x,)
                h2 = m.o_proj.register_forward_pre_hook(pre)
                try:
                    return m._st_orig_forward(*args, **kw)
                finally:
                    h2.remove()
            if kind not in self.kinds or (self.layers is not None and idx not in self.layers):
                return m._st_orig_forward(*args, **kw)
            out = m._st_orig_forward(*args, **kw)
            cut = self._cut_run(kind, m, args, kw)
            o, c = (out[0], cut[0]) if isinstance(out, tuple) else (out, cut)
            keep = torch.zeros(o.shape[1], dtype=torch.bool, device=o.device)
            keep[self.P] = True
            spliced = torch.where(keep[None, :, None], o, c)
            return (spliced,) + tuple(out[1:]) if isinstance(out, tuple) else spliced
        return fwd


def boot_ci(xs, n=5000, seed=0):
    rng = random.Random(seed)
    k = len(xs)
    ms = sorted(sum(rng.choices(xs, k=k)) / k for _ in range(n))
    return [ms[int(0.025 * n)], ms[int(0.975 * n) - 1]]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--out", default="results/route_ablation/large_qwen35.json")
    ap.add_argument("--head-prompts", type=int, default=40, help="prompts per family used for the per-head cuts")
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N cases per family")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).cuda().eval()
    cut = Cut(model)
    attn_layers = [i for i, k, _ in cut.mix if k == "attn"]
    all_layers = [(i, k) for i, k, _ in cut.mix]
    cases = make_cases()
    if a.limit:
        cases = [c for fam in ("retrieval", "two_hop", "induction") for c in [x for x in cases if x["family"] == fam][:a.limit]]
    rows, n_head = [], {}
    t0 = time.time()
    for ci, c in enumerate(cases):
        ids = tok(c["prompt"], add_special_tokens=False).input_ids
        exp = tok(" " + c["expected"], add_special_tokens=False).input_ids[0]
        x = torch.tensor([ids], device="cuda")
        P = sorted({p for s in c["needles"] for p in span_positions(tok, c["prompt"], s)})
        T = len(ids)

        def lp(**kw):
            cut.set(**kw) if kw else cut.clear()
            out = model(x, use_cache=False).logits[0, -1].float().log_softmax(-1)
            cut.clear()
            return float(out[exp]), int(out.argmax() == exp)

        clean, top1 = lp()
        if not top1:
            continue
        r = dict(family=c["family"], gap=c["gap"], n_tokens=T, needle_len=len(P), distance=T - 1 - max(P),
                 expected=c["expected"], clean=clean)
        for name, kinds in (("gdn", {"gdn"}), ("attn", {"attn"}), ("both", {"gdn", "attn"})):
            r[name], r[name + "_top1"] = lp(P=P, kinds=kinds)
        lo, hi = max(P) + 8, T - 12 - len(P)
        if hi > lo:
            ctrlP = list(range(lo, lo + len(P)))
            for name, kinds in (("ctrl_gdn", {"gdn"}), ("ctrl_attn", {"attn"}), ("ctrl_both", {"gdn", "attn"})):
                r[name], _ = lp(P=ctrlP, kinds=kinds)
        r["only"] = {str(i): lp(P=P, kinds={k}, layers={i}) for i, k in all_layers}
        r["keep"] = {str(i): lp(P=P, kinds={"attn"}, layers=set(attn_layers) - {i}) for i in attn_layers}
        if n_head.get(c["family"], 0) < a.head_prompts:
            n_head[c["family"]] = n_head.get(c["family"], 0) + 1
            r["head"] = {f"{i}.{h}": lp(P=P, head=(i, h)) for i in attn_layers for h in range(cut.n_heads)}
        rows.append(r)
        if len(rows) % 20 == 0:
            print(f"[{ci + 1}/{len(cases)}] kept {len(rows)}  {time.time() - t0:.0f}s  last: {c['family']} gap={c['gap']} "
                  f"Δgdn={r['gdn'] - clean:+.2f} Δattn={r['attn'] - clean:+.2f} Δboth={r['both'] - clean:+.2f}", flush=True)

    def agg(rs):
        d = {"n": len(rs)}
        for k in ("gdn", "attn", "both", "ctrl_gdn", "ctrl_attn", "ctrl_both"):
            v = [r[k] - r["clean"] for r in rs if k in r]
            if v:
                d[f"dlogp_{k}"] = statistics.fmean(v)
                d[f"dlogp_{k}_ci"] = boot_ci(v)
        for k in ("gdn", "attn", "both"):
            d[f"{k}_top1"] = statistics.fmean(r[f"{k}_top1"] for r in rs)
        d["attn_hurts_more"] = statistics.fmean(float(r["attn"] < r["gdn"]) for r in rs)
        for grp in ("only", "keep"):
            d[grp] = {i: dict(dlogp=statistics.fmean(r[grp][i][0] - r["clean"] for r in rs),
                              top1=statistics.fmean(r[grp][i][1] for r in rs)) for i in rs[0][grp]}
        hr = [r for r in rs if "head" in r]
        if hr:
            d["head_n"] = len(hr)
            d["head"] = {k: dict(dlogp=statistics.fmean(r["head"][k][0] - r["clean"] for r in hr),
                                 top1=statistics.fmean(r["head"][k][1] for r in hr)) for k in hr[0]["head"]}
        return d

    summary = {"model": a.model, "layers": "".join("G" if k == "gdn" else "A" for _, k in all_layers),
               "attn_layers": attn_layers, "n_heads": cut.n_heads, "n_generated": len(cases), "by": {}}
    for fam in sorted({r["family"] for r in rows}) + ["_all"]:
        for gap in sorted({r["gap"] for r in rows}) + ["_all"]:
            rs = [r for r in rows if (fam == "_all" or r["family"] == fam) and (gap == "_all" or r["gap"] == gap)]
            if rs:
                summary["by"][f"{fam}/gap{gap}"] = agg(rs)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(summary=summary, rows=rows), open(out, "w"))
    for k, v in summary["by"].items():
        if k.endswith("gap_all"):
            best = sorted(v.get("head", {}).items(), key=lambda kv: kv[1]["dlogp"])[:3]
            print(f"{k:20s} n={v['n']:3d} Δlogp gdn={v['dlogp_gdn']:+.2f} attn={v['dlogp_attn']:+.2f} both={v['dlogp_both']:+.2f} "
                  f"ctrl={v.get('dlogp_ctrl_both', float('nan')):+.2f} top1 gdn/attn/both={v['gdn_top1']:.2f}/{v['attn_top1']:.2f}/"
                  f"{v['both_top1']:.2f}\n    only-L attn: " + " ".join(f"L{i}:{v['only'][str(i)]['dlogp']:+.2f}" for i in attn_layers)
                  + "\n    keep-L attn: " + " ".join(f"L{i}:{v['keep'][str(i)]['dlogp']:+.2f}" for i in attn_layers)
                  + "\n    top heads: " + " ".join(f"L{h}:{d['dlogp']:+.2f}" for h, d in best))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
