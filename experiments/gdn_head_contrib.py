"""Per-head write contributions of one source position to one target position, for every GDN and attention head.

    python experiments/gdn_head_contrib.py --prompt-index 29 --source 4 --out results/qwen35/eiffel_heads.json

For each layer we run the frozen (linearised-at-the-clean-prompt) mixer on a batch of T inputs, where batch element s
keeps only position s of the normed residual stream (as analysis_common.mixer_write_norms does). We capture the
input of the mixer's output projection and split it into heads, so

    contrib[layer, head, t, s] = || W_o[:, head] @ y_s[t, head] ||

is exactly that head's write to position t caused by position s (the frozen map is linear, and the T parts add up
to the full output). The script reports the heads ranked by their write from ``--source`` to the last position, and
saves each top head's |effective attention| map (row-normalised) for figures. GPU use is about 4 GB.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--prompt-index", type=int, default=29)
    ap.add_argument("--source", type=int, default=4, help="source position (0 = the prepended <|im_end|>)")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--out", default="results/qwen35/eiffel_heads.json")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from statetrace.frozen import (decoder_parts, effective_attention_maps, frozen_attention_forward,
                                   frozen_gdn_forward, frozen_rmsnorm)

    case = json.load(open(ROOT / "experiments" / "case_study_prompts.json"))["selected"][a.prompt_index]
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).cuda().eval()
    ids = tok(case["prompt"], add_special_tokens=False, return_tensors="pt").input_ids[0]
    ids = torch.cat([torch.tensor([tok.convert_tokens_to_ids("<|im_end|>")]), ids]).cuda()
    toks = [tok.decode([int(i)]) for i in ids]
    T = len(ids)
    tgt = T - 1

    text, _ = decoder_parts(model)
    rows = []
    with torch.no_grad():
        maps = effective_attention_maps(model, ids[None])
        h = text.embed_tokens(ids[None])
        pe = text.rotary_emb(h, torch.arange(T, device=h.device)[None])
        eye = torch.eye(T, device=h.device, dtype=h.dtype)
        for li, layer in enumerate(text.layers):
            hn = frozen_rmsnorm(layer.input_layernorm, h)
            xs = eye[:, :, None] * hn
            x0 = hn.expand(T, -1, -1)
            is_gdn = hasattr(layer, "linear_attn")
            proj = layer.linear_attn.out_proj if is_gdn else layer.self_attn.o_proj
            cap = {}
            hook = proj.register_forward_hook(lambda m, inp, out: cap.__setitem__("y", inp[0].detach()))
            try:
                if is_gdn:
                    parts = frozen_gdn_forward(layer, xs, None, linearize_at=x0)
                else:
                    pe_b = tuple(p.expand(T, *p.shape[1:]) for p in pe)
                    parts = frozen_attention_forward(layer, xs, pe_b, None, linearize_at=x0)
            finally:
                hook.remove()
            full = (frozen_gdn_forward(layer, hn, None) if is_gdn else frozen_attention_forward(layer, hn, pe, None))
            err = float((parts.sum(0) - full[0]).norm() / full.norm().clamp(min=1e-30))
            assert err < 1e-3, f"layer {li}: single-position parts don't add up ({err:.2e})"
            y = cap["y"]  # [T(s), T(t), H*Dv]
            H = maps[li].shape[1]
            dv = y.shape[-1] // H
            W = proj.weight  # [d_model, H*Dv]
            for hd in range(H):
                blk = slice(hd * dv, (hd + 1) * dv)
                wr = (y[:, tgt, blk] @ W[:, blk].T).norm(dim=-1)  # [T(s)] write to the last position from each s
                rows.append(dict(layer=li, head=hd, mixer="gdn" if is_gdn else "attn",
                                 write_from_source=float(wr[a.source]), write_total=float(wr.sum()),
                                 share_from_source=float(wr[a.source] / wr.sum().clamp(min=1e-30)),
                                 share_from_pos01=float(wr[:2].sum() / wr.sum().clamp(min=1e-30))))
            h = h + full
            h = h + layer.mlp(frozen_rmsnorm(layer.post_attention_layernorm, h))

    out = dict(prompt_index=a.prompt_index, prompt=case["prompt"], tokens=toks, source=a.source,
               source_token=toks[a.source], target=tgt, target_token=toks[tgt], heads={}, ranking={})
    for mixer in ("gdn", "attn"):
        rk = sorted((r for r in rows if r["mixer"] == mixer), key=lambda r: -r["write_from_source"])[: a.top]
        out["ranking"][mixer] = rk
        for r in rk:
            P = maps[r["layer"]][0, r["head"]].abs().float()
            P = P / P.sum(-1, keepdim=True).clamp(min=1e-30)
            out["heads"][f"L{r['layer']}H{r['head']}"] = dict(layer=r["layer"], head=r["head"], mixer=mixer,
                                                              abs_row_normalised=P.cpu().tolist())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"))
    print(f"source {a.source} {toks[a.source]!r} -> target {tgt} {toks[tgt]!r}")
    for mixer in ("gdn", "attn"):
        print(f"top {mixer} heads by write from source to target:")
        for r in out["ranking"][mixer]:
            print(f"  L{r['layer']}H{r['head']}: write {r['write_from_source']:.3f}  "
                  f"share of head's write {r['share_from_source']:.2f}  share from pos 0-1 {r['share_from_pos01']:.2f}")
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB -> {a.out}")


if __name__ == "__main__":
    main()
