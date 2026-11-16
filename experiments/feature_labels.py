"""Evidence for labelling the most influential features in the Qwen3.5 case-study graphs.

For the top features (by influence on the answer logit) of selected case-study graphs, collect:
  * top-activating contexts over a held-out FineWeb-Edu sample (file 013, never used for training),
  * the logit lens of the decoder vector (tokens it most promotes / suppresses through the unembedding),
  * where the feature fires in the prompt.

    python experiments/feature_labels.py --graphs runs/np/qwen35 --out results/features/qwen35_evidence.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "training"))

# one prompt per category, plus all two-hop prompts (the headline finding)
DEFAULT_PROMPTS = [0, 2, 8, 10, 12, 18, 25, 29, 30, 31, 32, 36]


def top_features(graph, k: int):
    from analysis_common import influences
    infl, _ = influences(graph)
    nf = graph.n_features
    af = graph.active_features[graph.selected_features].long()
    order = infl[:nf].argsort(descending=True)[:k]
    return [dict(layer=int(af[j, 0]), pos=int(af[j, 1]), feat=int(af[j, 2]), influence=float(infl[j]),
                 activation=float(graph.activation_values[graph.selected_features[j]])) for j in order]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default="runs/np/qwen35")
    ap.add_argument("--ckpt", default="runs/transcoders/qwen35_plt16k_k48/ckpt_000399M")
    ap.add_argument("--prompts", default=",".join(map(str, DEFAULT_PROMPTS)))
    ap.add_argument("--per-prompt", type=int, default=6)
    ap.add_argument("--n-seqs", type=int, default=3000)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--top-n", type=int, default=12)
    ap.add_argument("--out", default="results/features/qwen35_evidence.json")
    ap.add_argument("--gpu-gb", type=float, default=8.0)
    a = ap.parse_args()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(a.gpu_gb / (torch.cuda.get_device_properties(0).total_memory / 2**30))
    from statetrace.graph import Graph
    from statetrace.replacement import ReplacementModel
    from train_transcoders import PARQUET_FILES, _open_parquet

    cases = json.load(open(ROOT / "experiments" / "case_study_prompts.json"))["selected"]
    feats: dict[tuple[int, int], dict] = {}
    for i in [int(x) for x in a.prompts.split(",")]:
        g = Graph.from_pt(str(ROOT / a.graphs / "prompts" / f"p{i:02d}" / "graph_pruned.pt"))
        toks = g.input_tokens.tolist()
        for f in top_features(g, a.per_prompt):
            key = (f["layer"], f["feat"])
            d = feats.setdefault(key, dict(layer=f["layer"], feat=f["feat"], appears_in=[]))
            d["appears_in"].append(dict(prompt=i, category=cases[i]["category"], pos=f["pos"],
                                        token_index=f["pos"], influence=f["influence"], activation=f["activation"]))
        del g
    print(f"{len(feats)} distinct features from {a.prompts}", flush=True)

    rm = ReplacementModel.from_pretrained("Qwen/Qwen3.5-0.8B", ROOT / a.ckpt, dtype=torch.float32)
    rm.prepend_special = False
    tok = rm.tokenizer
    for d in feats.values():
        for ap_ in d["appears_in"]:
            ids = rm.ensure_tokenized(cases[ap_["prompt"]]["prompt"]).tolist()
            ap_["token"] = tok.decode([ids[ap_["pos"]]])
            ap_["context"] = tok.decode(ids[max(0, ap_["pos"] - 8):ap_["pos"]]) + "⟦" + ap_["token"] + "⟧" + \
                tok.decode(ids[ap_["pos"] + 1:ap_["pos"] + 3])

    # logit lens of each decoder vector
    WU = rm.model.lm_head.weight.float()
    by_layer: dict[int, list[int]] = {}
    for (l, f) in feats:
        by_layer.setdefault(l, []).append(f)
    for l, fs in by_layer.items():
        dec = rm.transcoders[l]._get_decoder_vectors(torch.tensor(fs)).to(WU.device).float()  # [n, d]
        lo = dec @ WU.T
        for j, f in enumerate(fs):
            feats[(l, f)]["promotes"] = [tok.decode([int(t)]) for t in lo[j].topk(10).indices]
            feats[(l, f)]["suppresses"] = [tok.decode([int(t)]) for t in (-lo[j]).topk(6).indices]

    # held-out corpus scan
    pf = _open_parquet(PARQUET_FILES[-1])
    seqs, g_ = [], 0
    while len(seqs) < a.n_seqs:
        for text in pf.read_row_group(g_, columns=["text"]).column("text").to_pylist():
            ids = tok(text, add_special_tokens=False).input_ids
            for s in range(0, len(ids) - a.ctx + 1, a.ctx):
                seqs.append(ids[s:s + a.ctx])
                if len(seqs) >= a.n_seqs:
                    break
            if len(seqs) >= a.n_seqs:
                break
        g_ += 1
    print(f"scanning {len(seqs)} x {a.ctx} held-out tokens", flush=True)
    layers = sorted(by_layer)
    idx = {l: torch.tensor(by_layer[l], device=rm.device) for l in layers}
    best = {k: [] for k in feats}  # list of (act, seq, pos)
    counts = {k: 0 for k in feats}
    t0 = time.time()
    for si, s in enumerate(seqs):
        tokens = torch.tensor(s, device=rm.device)
        _, cache = rm.run_cache(tokens)
        for l in layers:
            acts = rm.transcoders[l].encode(cache["mlp_in"][l].to(rm.transcoders[l].dtype))[:, idx[l]]  # [T, n]
            acts[0] = 0  # position 0 is never a node
            for j, f in enumerate(by_layer[l]):
                col = acts[:, j]
                nz = col > 0
                counts[(l, f)] += int(nz.sum())
                if nz.any():
                    v, p = col.max(0)
                    best[(l, f)].append((float(v), si, int(p)))
        if si % 500 == 0:
            for k in best:
                best[k] = sorted(best[k], reverse=True)[:a.top_n]
            print(f"  {si}/{len(seqs)} {time.time() - t0:.0f}s", flush=True)
    n_tok = len(seqs) * (a.ctx - 1)
    for k, d in feats.items():
        d["density"] = counts[k] / n_tok
        d["top_contexts"] = []
        for v, si, p in sorted(best[k], reverse=True)[:a.top_n]:
            s = seqs[si]
            d["top_contexts"].append(dict(act=round(v, 3), text=tok.decode(s[max(0, p - 12):p]) + "⟦" +
                                          tok.decode([s[p]]) + "⟧" + tok.decode(s[p + 1:p + 4])))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(feats.values(), key=lambda d: -max(x["influence"] for x in d["appears_in"]))
    json.dump(dict(prompts=a.prompts, n_tokens_scanned=n_tok, features=rows), open(out, "w"), indent=1,
              ensure_ascii=False)
    print(f"wrote {out} ({len(rows)} features) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
