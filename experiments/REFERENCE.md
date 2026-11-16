# Reference environment and graphs (Qwen3-0.6B, circuit-tracer)

## Environment (separate venv with circuit-tracer, transformers ≤ 4.57)
- `uv venv --system-site-packages --python /usr/bin/python3`; torch 2.12.0+cu130 and numpy 2.4.6 come from the
  system site-packages (NOT reinstalled; torch.__file__ is /usr/local/lib/python3.12/dist-packages).
- circuit-tracer from https://github.com/decoderesearch/circuit-tracer, **commit 255d989e93be1299d53d67b59e9fd76a0e274b14**
  (HEAD on 2026-11-16), installed `--no-deps`; dependencies installed `--no-deps` from the resolved dry-run list
  minus torch/triton/numpy/nvidia/cuda/sympy/networkx/jinja2/markupsafe/setuptools.
  Key pins: transformers 4.57.3, transformer-lens 3.2.1, nnsight 0.8.2.
- Verified: `import circuit_tracer`, CUDA forward OK. The main project venv was not touched.

## Models
- Qwen/Qwen3-0.6B (1.52 GB), snapshot c1899de2 in the server HF cache.
- mwhanna/qwen3-0.6b-transcoders-lowl0: **18.8 GB** of layer_*.safetensors (28 x 671 MB, fp32; excluding `features/`,
  which is another ~34 GB and is not needed). See run_reference.py for settings.

## Settings (run_reference.py)
max_n_logits=10, desired_logit_prob=0.95, batch_size=64, max_feature_nodes=4096, offload=cpu, fp32,
lazy encoder/decoder, node_threshold=0.8, edge_threshold=0.98.

## Run (2026-11-16) — exact settings
`experiments/run_reference.py` (venv-ct, PYTHONPATH=.): backend=transformerlens, fp32, transcoders
`mwhanna/qwen3-0.6b-transcoders-lowl0` (snapshot f28e5268), max_n_logits=10, desired_logit_prob=0.95, batch_size=64,
max_feature_nodes=4096, offload=cpu, lazy enc/dec, create_graph_files node_threshold=0.8, edge_threshold=0.98.
~2-3 s/prompt, peak 4.2 GB VRAM. Outputs: runs/reference/qwen3-0.6b/{slug}.pt/.json, summary.json (copy: reference_summary.json).
The only error is a harmless TypeError in `TransformerLensReplacementModel.__del__` at interpreter exit.

## Loading / node order (for comparing adjacency matrices)
`from circuit_tracer.graph import Graph; g = Graph.from_pt(path)` (torch.load weights_only=False). adjacency_matrix is fp32 [N,N],
rows = targets, cols = sources, order [selected features (n_sel), errors (28*T, layer-major then pos), embeds (T), logits (10)].
`selected_features` indexes `active_features` (layer,pos,feat). CAUTION: `activation_values` covers ALL active features
(not only selected); node i's activation = activation_values[selected_features[i]]. A[t,s] already includes act_s.

## Faithfulness (top-50 by |signed total effect|, 8 prompts, 400 ablations)
Measured = change of demeaned top logit when the feature's MLP contribution is ablated in the real fp32 model.
See faithfulness_summary.json. Pooled: direct-only Spearman 0.06 / Pearson 0.68 / sign 0.54; corrected total Spearman 0.30 / Pearson 0.23 / sign 0.65.
Late layers (>=20, n=24): Spearman ~0.67, sign 0.71. Early layers (<10): direct is uninformative, total rho 0.31.
Predicted early-layer effects are ~30x the measured ones (median): the real model compensates (non-frozen attention/norms), expected for single-feature ablation.
