"""Causal route ablation in the real (unfrozen) model.

For each long-context prompt, information in the needle sentence can reach the query only through the token mixers.
We cut one route at a time at the needle positions P and measure the answer's log-probability:

  gdn   -- recurrent route: in every GDN layer, zero the q/k/v projection input at P (so the causal conv cannot carry
           P into later positions either) and set beta = 0 at P, so P is never written into the recurrent state
  attn  -- attention route: in every softmax-attention layer, zero the values at P (keys stay, so attention weights
           are unchanged; what is read from P is zero)
  both  -- both cuts (should remove the needle almost entirely)
  ctrl  -- the same two cuts applied to an equally long span of filler tokens far from the needle (control)

No freezing, no transcoders: this is a check of the attribution-graph path split in the real network.

    python experiments/route_ablation.py --model Qwen/Qwen3.5-0.8B --out results/route_ablation/qwen35.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def layer_kinds(model):
    kinds = []
    for layer in model.model.layers:
        if hasattr(layer, "linear_attn"):
            kinds.append(("gdn", layer.linear_attn))
        else:
            kinds.append(("attn", layer.self_attn))
    return kinds


class Cut:
    """Route-pure cut: every mixer of the cut type runs twice -- clean, and with the needle positions P removed as
    sources (GDN: zero q/k/v input and beta at P; attention: zero values at P) -- and the two outputs are spliced by
    query position: rows in P keep the clean output (the needle is still processed normally where it is), all other
    rows get the cut output (nothing from P reaches them through this mixer type)."""

    def __init__(self, model):
        self.kinds = layer_kinds(model)
        self.P: list[int] = []
        self.handles = []
        self.routes: set[str] = set()
        for kind, m in self.kinds:
            m._st_orig_forward = m.forward
            m.forward = self._wrap(kind, m)

    def _wrap(self, kind, m):
        def fwd(*args, **kw):
            out = m._st_orig_forward(*args, **kw)
            if kind not in self.routes or not self.P:
                return out
            hs = [m.in_proj_qkv.register_forward_hook(self._zero_rows(0.0)),
                  m.in_proj_b.register_forward_hook(self._zero_rows(-1e4))] if kind == "gdn" else \
                 [m.v_proj.register_forward_hook(self._zero_rows(0.0))]
            try:
                cut = m._st_orig_forward(*args, **kw)
            finally:
                for h in hs:
                    h.remove()
            o, c = (out[0], cut[0]) if isinstance(out, tuple) else (out, cut)
            keep = torch.zeros(o.shape[1], dtype=torch.bool, device=o.device)
            keep[self.P] = True
            spliced = torch.where(keep[None, :, None], o, c)
            return (spliced,) + tuple(out[1:]) if isinstance(out, tuple) else spliced
        return fwd

    def _zero_rows(self, value):
        def hook(mod, inp, out):
            o = out.clone()
            o[:, self.P] = value
            return o
        return hook

    def set(self, routes: set[str], P: list[int]):
        self.routes, self.P = set(routes), list(P)

    def clear(self):
        self.routes, self.P = set(), []


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--key", default="qwen35", help="which needle positions to use from long_prompts.json")
    ap.add_argument("--out", default="results/route_ablation/qwen35.json")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).cuda().eval()
    kinds = [k for k, _ in layer_kinds(model)]
    cut = Cut(model)
    cases = json.load(open(ROOT / "experiments" / "long_prompts.json"))["all"]
    rows = []
    for i, c in enumerate(cases):
        ids = tok(c["prompt"], add_special_tokens=False).input_ids
        exp = tok(" " + c["expected"], add_special_tokens=False).input_ids[0]
        x = torch.tensor([ids], device="cuda")
        meta = c.get(a.key) or c["qwen35"]
        P = sorted(set(meta["needle_positions"]) | set(meta.get("needle2_positions", [])))
        # control span: same length, inside the filler between needle and query, at least 8 tokens from both
        T = len(ids)
        lo, hi = max(P) + 8, T - 12 - len(P)
        ctrlP = list(range(lo, lo + len(P))) if hi > lo else []

        def lp(routes, pos):
            cut.set(routes, pos)
            out = model(x, use_cache=False).logits[0, -1].float().log_softmax(-1)
            cut.clear()
            return float(out[exp]), int(out.argmax() == exp)

        r = dict(index=i, family=c["family"], gap=c["gap"], n_tokens=T, needle_len=len(P),
                 distance=T - 1 - max(P), expected=c["expected"])
        r["clean"], r["clean_top1"] = lp(set(), [])
        for name, routes in (("gdn", {"gdn"}), ("attn", {"attn"}), ("both", {"gdn", "attn"})):
            r[name], r[name + "_top1"] = lp(routes, P)
            if ctrlP:
                r["ctrl_" + name], _ = lp(routes, ctrlP)
        rows.append(r)
        print(f"[{i}] {c['family']:9s} gap={c['gap']} T={T} clean={r['clean']:.2f} "
              f"Δgdn={r['gdn'] - r['clean']:+.2f} Δattn={r['attn'] - r['clean']:+.2f} Δboth={r['both'] - r['clean']:+.2f} "
              f"ctrl Δboth={r.get('ctrl_both', float('nan')) - r['clean']:+.2f}", flush=True)

    def agg(rs):
        d = {}
        for k in ("gdn", "attn", "both", "ctrl_gdn", "ctrl_attn", "ctrl_both"):
            v = [r[k] - r["clean"] for r in rs if k in r]
            if v:
                d[f"dlogp_{k}"] = statistics.fmean(v)
        for k in ("clean_top1", "gdn_top1", "attn_top1", "both_top1"):
            d[k] = statistics.fmean(r[k] for r in rs)
        d["gdn_hurts_more"] = statistics.fmean(float(r["gdn"] < r["attn"]) for r in rs)
        d["n"] = len(rs)
        return d

    summary = {"model": a.model, "layers": "".join("G" if k == "gdn" else "A" for k in kinds), "by": {}}
    for fam in sorted({r["family"] for r in rows}) + ["_all"]:
        for gap in sorted({r["gap"] for r in rows}) + ["_all"]:
            rs = [r for r in rows if (fam == "_all" or r["family"] == fam) and (gap == "_all" or r["gap"] == gap)]
            if rs:
                summary["by"][f"{fam}/gap{gap}"] = agg(rs)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(summary=summary, rows=rows), open(out, "w"), indent=1)
    for k, v in summary["by"].items():
        if k.endswith("gap_all"):
            print(f"{k:22s} n={v['n']:2d} Δlogp gdn={v['dlogp_gdn']:+.2f} attn={v['dlogp_attn']:+.2f} "
                  f"both={v['dlogp_both']:+.2f} ctrl_both={v.get('dlogp_ctrl_both', float('nan')):+.2f} "
                  f"top1 clean/gdn/attn/both={v['clean_top1']:.2f}/{v['gdn_top1']:.2f}/{v['attn_top1']:.2f}/{v['both_top1']:.2f} "
                  f"gdn-hurts-more={v['gdn_hurts_more']:.2f}")


if __name__ == "__main__":
    main()
