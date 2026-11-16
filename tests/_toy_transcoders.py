"""Toy transcoders for engine tests on models without trained PLTs (Qwen3.5): random JumpReLU encoders calibrated
to ~2% density on a calibration prompt, random decoders, optional skip connection.  Not interpretable; they only
exercise the attribution maths (features, errors, skip path, JumpReLU thresholds)."""
import torch

from statetrace.transcoders import PerLayerTranscoder, TranscoderSet


@torch.no_grad()
def make_toy_transcoders(model, tokenizer, d_transcoder=2048, skip=True, density=0.02, seed=0,
                         calib="The quick brown fox jumps over the lazy dog because it was late for dinner."):
    lm = model.model
    dev, dt = lm.embed_tokens.weight.device, lm.embed_tokens.weight.dtype
    ins, outs, hs = {}, {}, []
    def hook(l):
        def f(m, a, o):
            ins[l], outs[l] = a[0][0].float(), o[0].float()
        return f

    for l, layer in enumerate(lm.layers):
        hs.append(layer.mlp.register_forward_hook(hook(l)))
    try:
        model(tokenizer(calib, return_tensors="pt").input_ids.to(dev), use_cache=False)
    finally:
        for h in hs:
            h.remove()
    g = torch.Generator(device="cpu").manual_seed(seed)
    d = lm.config.hidden_size if hasattr(lm, "config") else ins[0].shape[-1]
    tcs = {}
    for l in range(len(lm.layers)):
        x, y = ins[l][1:], outs[l][1:]
        W_enc = torch.randn(d_transcoder, d, generator=g).to(dev) / x.norm(dim=-1).mean()
        pre = x @ W_enc.T
        thr = torch.quantile(pre.flatten(), 1 - density).clamp(min=1e-3)
        W_dec = torch.randn(d_transcoder, d, generator=g).to(dev) * (y.std() / (density * d_transcoder) ** 0.5)
        tc = PerLayerTranscoder(d, d_transcoder, "jumprelu", l, skip_connection=skip, device=dev, dtype=torch.float32,
                                threshold=float(thr))
        tc.W_enc.copy_(W_enc)
        tc.W_dec.copy_(W_dec)
        tc.b_dec.copy_(y.mean(0))
        if skip:
            tc.W_skip.copy_(torch.randn(d, d, generator=g).to(dev) * 0.02 / d ** 0.5)
        tcs[l] = tc.to(dt)
    return TranscoderSet(tcs, scan_name="toy-random")
