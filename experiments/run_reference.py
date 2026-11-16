"""Run circuit-tracer attribution on Qwen3-0.6B for experiments/reference_prompts.json (.venv-ct).
Outputs runs/reference/qwen3-0.6b/{slug}.pt, {slug}.json (pruned frontend JSON), summary.json."""
import json, time, sys, os, torch
from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.utils.hf_utils import load_transcoder_from_hub
from circuit_tracer.utils.create_graph_files import create_graph_files

OUT = "runs/reference/qwen3-0.6b"; os.makedirs(OUT, exist_ok=True)
TC = "mwhanna/qwen3-0.6b-transcoders-lowl0"
SET = dict(max_n_logits=10, desired_logit_prob=0.95, batch_size=64, max_feature_nodes=4096,
           node_threshold=0.8, edge_threshold=0.98, dtype="float32", offload="cpu", lazy_encoder=True, lazy_decoder=True)
tcs, cfg = load_transcoder_from_hub(TC, dtype=torch.float32, lazy_encoder=True, lazy_decoder=True)
model = ReplacementModel.from_pretrained_and_transcoders("Qwen/Qwen3-0.6B", tcs, dtype=torch.float32, backend="transformerlens")
summ = []
for p in json.load(open("experiments/reference_prompts.json")):
    torch.cuda.reset_peak_memory_stats(); t = time.time()
    g = attribute(p["prompt"], model, max_n_logits=SET["max_n_logits"], desired_logit_prob=SET["desired_logit_prob"],
                  batch_size=SET["batch_size"], max_feature_nodes=SET["max_feature_nodes"], offload=SET["offload"], verbose=False)
    dt = time.time() - t
    g.to_pt(f"{OUT}/{p['slug']}.pt")
    create_graph_files(graph_or_path=f"{OUT}/{p['slug']}.pt", slug=p["slug"], output_path=OUT,
                       node_threshold=SET["node_threshold"], edge_threshold=SET["edge_threshold"])
    nl = len(g.logit_targets)
    summ.append(dict(**p, n_tokens=len(g.input_tokens), n_active_features=len(g.active_features),
                     n_selected_features=len(g.selected_features),
                     n_edges_nonzero=int((g.adjacency_matrix != 0).sum()),
                     top_logits=[(t_.token_str, round(float(pr), 4)) for t_, pr in zip(g.logit_targets[:5], g.logit_probabilities[:5])],
                     seconds=round(dt, 1), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2)))
    print(summ[-1], flush=True)
json.dump(dict(settings=SET, graphs=summ), open(f"{OUT}/summary.json", "w"), indent=1)
