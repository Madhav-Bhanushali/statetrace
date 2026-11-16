"""End-to-end check that a trained Qwen3.5 transcoder checkpoint works in contributor C's attribution engine.

  python training/check_engine.py runs/transcoders/<run>/ckpt_XXXXXXM [--prompt-index 0] [--out runs/transcoders/<run>/engine_check]

Loads the checkpoint with statetrace.replacement.ReplacementModel.from_pretrained, runs attribute() on a case-study
prompt from experiments/case_study_prompts.json, checks completeness (edges + bias == node targets), prunes, and
writes the frontend JSON.  Uses <= 8 GB of GPU memory.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--prompt-index", type=int, default=0)
    p.add_argument("--max-feature-nodes", type=int, default=0, help="0 = all active features (needed for exact completeness)")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(8 / (torch.cuda.get_device_properties(0).total_memory / 2**30))

    from statetrace.attribution import attribute
    from statetrace.graph import create_graph_files, prune_graph
    from statetrace.replacement import ReplacementModel

    cases = json.load(open(ROOT / "experiments" / "case_study_prompts.json"))["selected"]
    case = cases[a.prompt_index]
    prompt = case["prompt"]
    print(f"prompt: {prompt!r}  expected {case.get('expected')}")

    t0 = time.time()
    rm = ReplacementModel.from_pretrained(a.model, a.ckpt, dtype=torch.float32)
    print(f"ReplacementModel loaded in {time.time() - t0:.1f}s; transcoders: {rm.transcoders.n_layers} layers x "
          f"{rm.transcoders.d_transcoder}, hooks {rm.transcoders.feature_input_hook}/{rm.transcoders.feature_output_hook}")

    t0 = time.time()
    g, ex = attribute(prompt, rm, max_n_logits=10, desired_logit_prob=0.95, batch_size=64,
                      max_feature_nodes=a.max_feature_nodes or None, return_extras=True)
    dt = time.time() - t0
    print(f"attribute(): {g.n_features} feature nodes ({g.active_features.shape[0]} active), "
          f"{g.n_logits} logits, adjacency {tuple(g.adjacency_matrix.shape)} in {dt:.1f}s")
    top = [(t.token_str if hasattr(t, "token_str") else str(t), round(float(pr), 4))
           for t, pr in zip(g.logit_targets, g.logit_probabilities)][:5]
    print("logit targets:", top)

    A = g.adjacency_matrix.double()
    nl = g.n_logits
    d_l = A[-nl:].sum(1) + ex["logit_bias"] - ex["logit_target"]
    logit_err = float((d_l.abs() / ex["logit_target"].abs()).max())
    res = {"prompt": prompt, "n_active": int(g.active_features.shape[0]), "n_feature_nodes": int(g.n_features),
           "logit_max_rel_err": logit_err, "seconds": dt}
    if "feature_target" in ex and g.n_features > 0:
        nf = g.n_features
        d_f = A[:nf].sum(1) + ex["feature_bias"] - ex["feature_target"]
        big = ex["feature_target"].abs() > 0.1 * ex["feature_target"].abs().median()
        res["feature_max_rel_err(|t|>0.1*median)"] = float((d_f.abs() / ex["feature_target"].abs())[big].max())
    n_pos = len(g.input_tokens)
    l0 = torch.bincount(g.active_features[:, 0].long().cpu(), minlength=rm.transcoders.n_layers).float() / n_pos
    res["active_per_token_by_layer"] = [round(v, 1) for v in l0.tolist()]
    pr = prune_graph(g, node_threshold=0.8, edge_threshold=0.98)
    res["pruned"] = {k: (int(v.sum()) if torch.is_tensor(v) and v.dtype == torch.bool else None)
                     for k, v in pr._asdict().items()} if hasattr(pr, "_asdict") else str(type(pr))
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        res["graph_files"] = create_graph_files(g, "qwen35-check", a.out, scan_name=Path(a.ckpt).name,
                                                tokenizer=rm.tokenizer)
    print(json.dumps(res, indent=1, default=str))
    assert logit_err < 1e-3, "logit completeness failed"
    if "feature_max_rel_err(|t|>0.1*median)" in res:
        assert res["feature_max_rel_err(|t|>0.1*median)"] < 1e-3, "feature completeness failed"
    print("ENGINE CHECK PASSED")


if __name__ == "__main__":
    main()
