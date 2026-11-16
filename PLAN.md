# statetrace — build plan (shared by all contributors)

**Goal:** the first attribution-graph ("circuit tracing") toolkit for *hybrid* linear-attention language models.
v1 target: **Qwen/Qwen3.5-0.8B**, with Qwen/Qwen3-0.6B (pure attention) as the validation/comparison model.

## The core idea (why this is exact, not an approximation)

Attribution graphs (Ameisen et al. 2025, "Circuit Tracing"; open-source `circuit-tracer`, MIT, Hanna & Piotrowski)
make the model locally linear by freezing every nonlinearity at its value on the prompt: softmax attention patterns,
norm scales, and MLPs replaced by transcoders (features + error terms). Edges = direct linear effects.

A Gated DeltaNet (GDN) layer keeps a matrix state per head and updates it as
`S_t = α_t · S_{t-1} (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`, output `o_t = S_t q_t`.
Unrolling gives `o_t = Σ_{s≤t} A_{t,s} v_s` with
`A_{t,s} = β_s · k_sᵀ [Π_{r=s+1..t} α_r (I − β_r k_r k_rᵀ)] q_t` (a scalar per head).
So if q, k, β, α (decay) — and the SiLU/sigmoid gates and norm scales — are frozen, the layer is **exactly linear**
in its value path, i.e. it behaves like attention with a fixed "effective attention matrix" A. The standard
attribution method then applies unchanged. Freezing k/q/β/α is the exact analogue of freezing QK in softmax attention.

## Model facts (Qwen3.5-0.8B, verified on the server)
- 24 decoder layers; layer i is full attention iff `i % 4 == 3` (layers 3,7,11,15,19,23); the other 18 are GDN.
- d_model 1024, MLP (SwiGLU) 3584, vocab 248320, tied embeddings, RMSNorm eps 1e-6.
- GDN (`layer.linear_attn`, class `Qwen3_5GatedDeltaNet`): `in_proj_qkv` 1024→6144 (q,k,v = 16 heads × 128 each),
  depthwise causal `conv1d` (6144 ch, kernel 4) then SiLU, `in_proj_z` 1024→2048 (output gate), `in_proj_b` 1024→16 (β),
  `in_proj_a` 1024→16 (decay; with params `A_log`, `dt_bias`), `norm` = `Qwen3_5RMSNormGated`, `out_proj` 2048→1024.
- Full attention (`layer.self_attn`, `Qwen3_5Attention`): `q_proj` 1024→4096 (queries **and** an output gate),
  `k_proj`/`v_proj` 1024→512 (2 KV heads × 256), `q_norm`/`k_norm` (256), `o_proj` 2048→1024, 8 heads × 256, RoPE.
- Each layer: `input_layernorm` → mixer → residual add → `post_attention_layernorm` → `mlp` → residual add.
- HF source on the server: `/home/wrapgatesudo/.local/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py`
  (contains `torch_chunk_gated_delta_rule`, `torch_recurrent_gated_delta_rule`; fla 0.6.0 is installed; `causal_conv1d` is not, so the conv uses the PyTorch fallback).
- Sanity: bf16 forward on "Fact: the capital of the state containing Dallas is" → top-5 Dallas/the/Houston/\n/Austin (Austin only 5th). Pick case-study prompts the model gets right.

## Machines & rules (read before doing anything)
- **Code lives in the local mirror** `/opt/bonsai/dev-tools/statetrace` and is pushed with `scripts/sync.sh`
  (rsync, no `--delete`). **Never edit code on the server.** Only edit files you own (see Layout).
- **Run everything on the server** with `scripts/remote.sh '<cmd>'` (cd's into the project, puts the project venv
  `/opt/bonsai/dev-tools/.venv/bin` first on PATH, sets `CUDA_VISIBLE_DEVICES=0`).
  Python there: 3.12, system torch 2.12.0+cu130, transformers 5.20.2, numpy 2.4.6, datasets 5.2.0, fla 0.6.0; `statetrace` is installed editable.
- **Outputs, checkpoints, caches go only to `runs/` on the server** (excluded from sync). The local disk is ~full — never write large files locally; pull back only small artifacts (json/png/md).
- **The GPU (one H200, ~60 GB free) is shared with other people's long-running services. Never kill, stop, renice
  or restart any process you did not start.** Run `nvidia-smi` before launching anything. Budgets:
  transcoder training ≤ 30 GB, attribution / graph runs ≤ 15 GB (raised 2026-11-16 by the user: "more if needed but not very much"),
  reference/validation ≤ 8 GB, GDN tests ≤ 4 GB. Keep the whole project ≤ ~45 GB total.
  If free memory is below your need + 5 GB, wait or shrink.
- **Packages:** never let an install replace torch/transformers/numpy/huggingface_hub. Install into the project venv with
  `~/.local/bin/uv pip install --python /opt/bonsai/dev-tools/.venv/bin/python -c /opt/bonsai/dev-tools/constraints.txt <pkg>`
  (or `--no-deps`). Tell the coordinator (main) what you added.
- **Downloads:** only what your package needs; check sizes first; total new downloads for the whole project < 25 GB.
  Long jobs: `nohup … > runs/<name>/log.txt 2>&1 &` on the server, and write the PID to `runs/<name>/pid`.
- No secrets in code or logs. No pushing to GitHub/HF (the user does that).

## Layout & ownership
```
src/statetrace/
  frozen.py        (A) exact frozen/linearized forwards: GDN, full attention, RMSNorm
  transcoders.py   (B) PerLayerTranscoder + load/save (circuit-tracer-compatible)
  replacement.py   (C) frozen replacement model for Qwen3.5 (and Qwen3 for validation)
  attribution.py   (C) attribution graph computation
  graph.py         (C) Graph object, pruning, JSON export for the circuit-tracer frontend
training/          (B) transcoder training script + configs
experiments/       (D) reference graphs (circuit-tracer), faithfulness harness, case-study prompts
tests/             test_frozen.py (A), test_transcoders.py (B), test_attribution.py (C), test_faithfulness.py (D)
```

## Interfaces (stable; change only via the coordinator)
`statetrace.frozen` (A):
- `gdn_effective_attention(q, k, beta, g) -> A` — inputs exactly as the gated-delta-rule kernel receives them
  (after conv+SiLU, after any l2-norm/scaling the HF code applies, after head repetition): q,k `[B,T,H,Dk]`, beta,g `[B,T,H]`
  (g = log-decay). Returns `A` `[B,H,T,T]` lower-triangular with `o = A @ v` (per head) equal to the kernel output.
- `frozen_gdn_forward(layer, hidden_states) -> out` — same value as `layer.linear_attn(hidden_states)` (no cache, full sequence),
  but autograd flows only linearly through the value path (q, k, β, g, all SiLU/sigmoid gate factors and norm scales detached).
- `frozen_attention_forward(layer, hidden_states, position_embeddings, attention_mask=None) -> out` — same for `layer.self_attn`
  (softmax pattern and output gate detached; value path linear).
- `frozen_rmsnorm(norm, x) -> y` — RMSNorm with the 1/rms factor detached.
- Optional diagnostics: `return_pattern=True` to also return A (or the softmax pattern) for visualisation.

`statetrace.transcoders` (B):
- `PerLayerTranscoder(d_model, d_transcoder, activation="jumprelu"|"relu"|"topk", ...)` with `encode(x)`, `decode(acts)`,
  `forward(x)`; parameter names, shapes and on-disk format **identical to circuit-tracer's single-layer transcoders**
  (inspect `circuit_tracer/transcoder/` and the files of `mwhanna/qwen3-0.6b-transcoders-lowl0`).
- `load_transcoder_set(path_or_hf_repo, device, dtype) -> TranscoderSet` (dict-like `layer -> PerLayerTranscoder`, plus
  `feature_input_hook`/`feature_output_hook` names) — must load both mwhanna's Qwen3-0.6B PLTs and our own Qwen3.5 PLTs.
- Hook convention: transcoder input = output of `post_attention_layernorm` (MLP input), output = MLP output.

`statetrace.replacement` / `attribution` / `graph` (C):
- `ReplacementModel.from_pretrained(model_name, transcoders, dtype=...)` (HF transformers 5 model inside).
- `attribute(prompt, model, max_n_logits=10, desired_logit_prob=0.95, batch_size=…, max_feature_nodes=None, verbose=True) -> Graph`
  following circuit-tracer's algorithm and node ordering (features, errors, tokens, logits), so graphs are comparable.
- `prune_graph(graph, node_threshold=0.8, edge_threshold=0.98)` and `create_graph_files(graph, slug, output_path, ...)`
  producing JSON the circuit-tracer / Neuronpedia frontend can render.

## Validation targets (definition of done for v1)
1. Frozen forwards reproduce the original layer outputs (fp32 rel. error < 1e-4) and are exactly linear (autograd VJP == finite differences of the frozen map).
2. Our engine reproduces circuit-tracer's adjacency on Qwen3-0.6B + mwhanna PLTs for the reference prompts (Pearson r > 0.99 on edges).
3. Completeness: for every node, incoming edges + bias terms sum to its pre-activation / logit (rel. error < 1e-3).
4. Faithfulness on Qwen3.5: ablating top-attributed features changes the true model's logits in the predicted direction (report Spearman ρ).
5. Transcoders for all 24 Qwen3.5 layers with reported FVU, L0, dead fraction, and CE loss with all transcoders spliced in.
