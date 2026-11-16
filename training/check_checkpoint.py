"""Load a saved transcoder set through statetrace.transcoders.load_transcoder_set (the public loader) and measure
per-layer FVU / L0 on held-out fineweb-edu tokens (file 013, never trained on), positions >= 1.

  python training/check_checkpoint.py runs/transcoders/<run>/ckpt_XXXXXXM [--seqs 8]
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from statetrace.transcoders import load_transcoder_set  # noqa: E402
from train_transcoders import held_out_rows  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--seqs", type=int, default=8)
    a = p.parse_args()
    import transformers

    torch.cuda.set_per_process_memory_fraction(8 / (torch.cuda.get_device_properties(0).total_memory / 2**30))
    ts = load_transcoder_set(a.ckpt, device="cuda", dtype=torch.float32, lazy_decoder=False)
    print(ts, ts.config.get("model_name"))
    tok = transformers.AutoTokenizer.from_pretrained(a.model)
    model = transformers.AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    ids = held_out_rows(argparse.Namespace(eval_seqs=a.seqs, ctx=1024), tok)
    cap = {}
    for li, layer in enumerate(model.model.layers):
        layer.post_attention_layernorm.register_forward_hook(lambda m, i, o, li=li: cap.__setitem__(("x", li), o))
        layer.mlp.register_forward_hook(lambda m, i, o, li=li: cap.__setitem__(("y", li), o))
    rows = []
    with torch.no_grad():
        model.model(input_ids=ids.cuda(), use_cache=False)
        for li in range(ts.n_layers):
            x = cap[("x", li)][:, 1:].reshape(-1, ts.d_model).float()
            y = cap[("y", li)][:, 1:].reshape(-1, ts.d_model).float()
            acts = ts[li].encode(x)
            y_hat = ts[li].decode(acts)
            fvu = float(((y - y_hat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
            l0 = float((acts > 0).float().sum(-1).mean())
            dec_norm = float(ts[li].W_dec.norm(dim=1).mean())
            rows.append((li, fvu, l0))
            print(f"layer {li:2d}  FVU {fvu:.4f}  L0 {l0:6.1f}  |W_dec row| {dec_norm:.3f}  "
                  f"threshold {float(ts[li].activation_function.threshold[0]):.4f}")
    print(f"mean FVU {sum(r[1] for r in rows) / len(rows):.4f}  mean L0 {sum(r[2] for r in rows) / len(rows):.1f}")


if __name__ == "__main__":
    main()
