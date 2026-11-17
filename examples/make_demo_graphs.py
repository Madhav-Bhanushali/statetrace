"""Build the four demo graphs from the paper and (optionally) open them in the viewer.

    python examples/make_demo_graphs.py --serve          # then open http://127.0.0.1:8032

The output folder is self-contained: it can be served locally, copied into a static Hugging Face Space together with
the frontend in src/statetrace/frontend/assets, or uploaded to any host of circuit-tracer graph files.
"""
from __future__ import annotations

import argparse

from statetrace.attribution import attribute
from statetrace.graph import compute_graph_scores, create_graph_files, serve
from statetrace.replacement import ReplacementModel

DEMOS = [
    ("two-hop-eiffel", "Fact: the Eiffel Tower is in Paris. Fact: Paris is in France. The Eiffel Tower is in the country of"),
    ("induction-nonsense", "blorp fenk dax ulo blorp fenk dax"),
    ("antonym-big", "The opposite of big is"),
    ("arithmetic-6-plus-7", "6+7=1"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--transcoders", default="Fealtyy/statetrace-qwen3.5-0.8b-transcoders")
    ap.add_argument("--out", default="demo_graphs")
    ap.add_argument("--max-feature-nodes", type=int, default=8192)
    ap.add_argument("--serve", action="store_true")
    a = ap.parse_args()
    rm = ReplacementModel.from_pretrained(a.model, a.transcoders, local_files_only=False)
    rm.prepend_special = False
    for slug, prompt in DEMOS:
        graph = attribute(prompt, rm, max_n_logits=10, desired_logit_prob=0.95, batch_size=64,
                          max_feature_nodes=a.max_feature_nodes or None)
        replacement, completeness = compute_graph_scores(graph)
        info = create_graph_files(graph, slug, a.out, tokenizer=rm.tokenizer)
        top = graph.logit_targets[0].token_str
        print(f"{slug:22s} answer={top!r} p={float(graph.logit_probabilities[0]):.2f} replacement={replacement:.2f} "
              f"completeness={completeness:.2f} nodes={info.get('n_nodes')}", flush=True)
    if a.serve:
        serve(a.out)


if __name__ == "__main__":
    main()
