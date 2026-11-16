"""Trace one prompt through Qwen3.5-0.8B and open the graph in the browser.

    python examples/quickstart.py                                   # transcoders from the HF Hub
    python examples/quickstart.py --transcoders path/to/ckpt_dir    # or a local checkpoint folder
    python examples/quickstart.py --serve                           # then open http://127.0.0.1:8032

Measured on an H200 for this 15-token prompt: peak about 6 GB with the default 8192 feature nodes and 14.4 GB
with --max-feature-nodes 0 (all ~16k). It also runs on CPU, slowly.
"""
from __future__ import annotations

import argparse

import torch

from statetrace.attribution import attribute
from statetrace.graph import compute_graph_scores, create_graph_files, serve
from statetrace.replacement import ReplacementModel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="Fact: the capital of the country where the Colosseum stands is")
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--transcoders", default="Fealtyy/statetrace-qwen3.5-0.8b-transcoders")
    ap.add_argument("--out", default="graphs")
    ap.add_argument("--slug", default="quickstart")
    ap.add_argument("--max-feature-nodes", type=int, default=8192,
                    help="keep the most influential N features (0 = keep all; exact, but needs more memory)")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--prefix", action="store_true",
                    help="prepend a special token like circuit-tracer (default: trace the raw prompt, as in the paper)")
    a = ap.parse_args()

    rm = ReplacementModel.from_pretrained(a.model, a.transcoders, local_files_only=False)
    rm.prepend_special = a.prefix
    graph = attribute(a.prompt, rm, max_n_logits=10, desired_logit_prob=0.95, batch_size=64,
                      max_feature_nodes=a.max_feature_nodes or None)
    if torch.cuda.is_available():
        print(f"peak VRAM (attribution): {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")

    tok = rm.tokenizer
    top = [(t.token_str, round(float(p), 3)) for t, p in zip(graph.logit_targets, graph.logit_probabilities)][:3]
    replacement, completeness = compute_graph_scores(graph)
    print(f"prompt       : {a.prompt!r}")
    print(f"top logits   : {top}")
    print(f"feature nodes: {graph.n_features}")
    print(f"replacement  : {replacement:.3f}   completeness: {completeness:.3f}")

    info = create_graph_files(graph, a.slug, a.out, tokenizer=tok)
    print(f"viewer files : {a.out}/{a.slug}.json  ({info})")
    if torch.cuda.is_available():
        print(f"peak VRAM (total):  {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    if a.serve:
        serve(a.out)


if __name__ == "__main__":
    main()
