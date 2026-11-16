"""Train per-layer transcoders (PLTs) for every MLP of Qwen/Qwen3.5-0.8B, all layers at once, on activations computed
on the fly (nothing is written to disk except metrics and checkpoints).

Method (BatchTopK; Bussmann et al. 2024, with the AuxK dead-latent loss of Gao et al. 2024):
  * input  x = output of layer.post_attention_layernorm (MLP input, "mlp.hook_in"), target y = layer.mlp output.
  * per-layer normalisation estimated on the first pools:  x_n = (x - mu_in) / s_in,  y_n = y / s_out
    (s = RMS per dimension, so E|x_n|^2 = E|y_n - mean|^2 = d_model).  Folded into the weights at save time.
  * pre = relu(W_enc x_n + b_enc); keep the batch-wide top (k * batch) values; y_hat = acts @ W_dec + b_dec.
  * loss = FVU(y_n, y_hat) + aux_coef * AuxK, decoder rows kept unit-norm (gradient component along each row removed
    before the Adam step, rows renormalised after it).
  * inference: JumpReLU with one threshold per layer (theta = mean over batches of the smallest selected
    activation), recalibrated on held-out tokens at every checkpoint; written as activation_function.threshold.
  * position 0 (attention sink) and tokens with extreme MLP input/output norm (> outlier_mult x median, any layer)
    are excluded from training.

Data: fineweb-edu sample-10BT parquet files 000..012 streamed with HfFileSystem (text column only, docs joined
with EOS and cut into ctx-token rows); held-out evaluation rows come from file 013.  The model forward is bf16 HF
transformers with fla's Triton GDN kernel; baseline and spliced CE use exactly the same forward path.

Saved checkpoints are circuit-tracer-compatible transcoder sets (config.yaml + layer_{i}.safetensors, fp32,
normalisation folded, unit-norm decoder rows so an activation equals the norm of that feature's write).

Usage (on the server, via scripts/remote.sh):
  python training/train_transcoders.py --run pilot --max-minutes 10 --pilot
  nohup python training/train_transcoders.py --run qwen35_plt16k > runs/transcoders/qwen35_plt16k/log.txt 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import shutil
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
if os.environ.get("TOKENIZERS_PARALLELISM") == "false":  # remote.sh disables it; we use no forked workers
    os.environ["TOKENIZERS_PARALLELISM"] = "true"

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from statetrace.transcoders import TranscoderSet, fold_normalization, load_transcoder_set, save_transcoder_set  # noqa: E402


# ------------------------------------------------------------------------------------------------- args
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out-root", default="runs/transcoders")
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", default="sample-10BT")
    p.add_argument("--ctx", type=int, default=1024)
    p.add_argument("--width", type=int, default=16384)
    p.add_argument("--k", type=int, default=48, help="BatchTopK: average active features per token")
    p.add_argument("--batch-tokens", type=int, default=8192, help="tokens per optimizer step (per layer)")
    p.add_argument("--pool-seqs", type=int, default=64, help="sequences per model forward; tokens shuffled within")
    p.add_argument("--fwd-seqs", type=int, default=16, help="sequences per model forward micro-batch")
    p.add_argument("--total-tokens", type=float, default=300e6)
    p.add_argument("--max-minutes", type=float, default=420.0,
                   help="wall-clock budget of the training loop; lr decay/stop follow max(token, time) progress")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--decay-start", type=float, default=0.8, help="fraction of steps after which lr decays linearly to 0")
    p.add_argument("--aux-k", type=int, default=512)
    p.add_argument("--aux-coef", type=float, default=1 / 32)
    p.add_argument("--aux-dead-tokens", type=float, default=5e6, help="latents silent this long get the AuxK loss")
    p.add_argument("--dead-tokens", type=float, default=10e6, help="'dead' for metrics: silent this long")
    p.add_argument("--outlier-mult", type=float, default=10.0)
    p.add_argument("--norm-pools", type=int, default=2, help="pools used to estimate normalisation statistics")
    p.add_argument("--eval-seqs", type=int, default=32)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--ckpt-minutes", type=float, default=60.0)
    p.add_argument("--keep-ckpts", type=int, default=2)
    p.add_argument("--ckpt-every-steps", type=int, default=0, help="also checkpoint every N steps (tests)")
    p.add_argument("--mem-gb", type=float, default=30.0, help="hard cap on this process's CUDA memory")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pilot", action="store_true", help="short run: no checkpoints, one final eval")
    p.add_argument("--no-resume", action="store_true",
                   help="do not write resume.pt (optimizer state) at checkpoints: saves disk for large models")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


# ------------------------------------------------------------------------------------------------- data
class TokenStream:
    """Background thread: stream fineweb-edu, tokenize, pack docs (each followed by EOS) into ctx-length rows."""

    def __init__(self, args, tok, skip_docs: int, n_rows: int, max_queue: int = 32):
        self.args, self.tok, self.skip_docs, self.n_rows = args, tok, skip_docs, n_rows
        self.q: queue.Queue = queue.Queue(maxsize=max_queue)
        self.data_pos = skip_docs
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _docs(self):
        """Yield texts row-group by row-group; self.data_pos counts row groups (1000 docs each) for resume."""
        rg_done = self.skip_docs
        while True:  # reconnect on transient network errors
            try:
                for gi, text in iter_parquet_texts(self.args, start_group=rg_done):
                    if gi != rg_done:
                        rg_done = gi
                    yield gi, text
                return
            except Exception as e:  # pragma: no cover
                print(f"[data] stream error {e!r}; retrying in 30 s", flush=True)
                time.sleep(30)

    def _run(self):
        try:
            ctx, eos = self.args.ctx, self.tok.eos_token_id
            buf: list[int] = []
            batch: list[str] = []
            rows: list[list[int]] = []
            for gi, text in self._docs():
                batch.append(text)
                if len(batch) < 64:
                    continue
                for ids in self.tok(batch, add_special_tokens=False).input_ids:
                    buf.extend(ids)
                    buf.append(eos)
                self.data_pos = gi  # row group currently being read (resume restarts at this group)
                batch = []
                while len(buf) >= ctx:
                    rows.append(buf[:ctx])
                    buf = buf[ctx:]
                    if len(rows) == self.n_rows:
                        self.q.put((torch.tensor(rows, dtype=torch.long), self.data_pos))
                        rows = []
        except BaseException as e:  # pragma: no cover
            self.error = e
            self.q.put(None)

    def get(self):
        t0 = time.time()
        while True:
            try:
                item = self.q.get(timeout=60)
                break
            except queue.Empty:
                if not self.thread.is_alive():
                    raise RuntimeError("data thread died") from self.error
                print(f"[data] waiting for data for {time.time() - t0:.0f}s (stream position {self.data_pos})", flush=True)
        if item is None:
            raise RuntimeError("data thread failed") from self.error
        return item


PARQUET_FILES = [f"datasets/HuggingFaceFW/fineweb-edu/sample/10BT/{i:03d}_00000.parquet" for i in range(14)]


def _open_parquet(path):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    return pq.ParquetFile(HfFileSystem().open(path, "rb", block_size=16 * 2**20))


def iter_parquet_texts(args, start_group: int = 0):
    """Stream the 'text' column of fineweb-edu sample-10BT (training files 000..012; 013 is held out).
    Global row-group index gi = file * 100000 + group.  (Direct parquet reads: datasets.load_dataset streaming
    stalls resolving this repo.)"""
    f0, g0 = divmod(start_group, 100000)
    for fi in range(f0, len(PARQUET_FILES) - 1):
        pf = _open_parquet(PARQUET_FILES[fi])
        for g in range(g0 if fi == f0 else 0, pf.num_row_groups):
            for text in pf.read_row_group(g, columns=["text"]).column("text").to_pylist():
                yield fi * 100000 + g, text


def held_out_rows(args, tok, retries: int = 5) -> torch.Tensor:
    """args.eval_seqs packed rows from the last row groups of the held-out file 013."""
    for attempt in range(retries):
        try:
            return _held_out_rows(args, tok)
        except Exception as e:  # pragma: no cover
            if attempt == retries - 1:
                raise
            print(f"[data] held-out read failed ({e!r}); retrying in 30 s", flush=True)
            time.sleep(30)


def _held_out_rows(args, tok) -> torch.Tensor:
    pf = _open_parquet(PARQUET_FILES[-1])
    n = args.eval_seqs * args.ctx
    buf: list[int] = []
    g = pf.num_row_groups - 1
    while len(buf) < n:
        texts = pf.read_row_group(g, columns=["text"]).column("text").to_pylist()
        for ids in tok(texts, add_special_tokens=False).input_ids:
            buf.extend(ids + [tok.eos_token_id])
        g -= 1
    return torch.tensor(buf[:n]).view(args.eval_seqs, args.ctx)


# ------------------------------------------------------------------------------------------------- model capture
class Capture:
    """Forward hooks copying every layer's MLP input / output (bf16) into preallocated [L, S*T, d] buffers."""

    def __init__(self, model):
        self.layers = model.model.layers
        self.X = self.Y = None
        self.off = 0
        self.on = False
        for li, layer in enumerate(self.layers):
            layer.post_attention_layernorm.register_forward_hook(self._hook(li, "X"))
            layer.mlp.register_forward_hook(self._hook(li, "Y"))

    def _hook(self, li, which):
        def h(mod, inp, out):
            if self.on:
                o = out.reshape(-1, out.shape[-1])
                getattr(self, which)[li, self.off : self.off + o.shape[0]].copy_(o)
        return h

    @torch.no_grad()
    def run(self, model, ids: torch.Tensor, fwd_seqs: int):
        """ids [S, T] -> (X [L, S*T, d], Y [L, S*T, d]) bf16 on GPU (row = seq * T + pos)."""
        S, T = ids.shape
        d = model.config.hidden_size
        X = torch.empty(len(self.layers), S * T, d, dtype=torch.bfloat16, device="cuda")
        Y = torch.empty_like(X)
        self.X, self.Y, self.on = X, Y, True
        try:
            for i in range(0, S, fwd_seqs):
                self.off = i * T
                model.model(input_ids=ids[i : i + fwd_seqs].cuda(non_blocking=True), use_cache=False)
        finally:
            self.on, self.X, self.Y = False, None, None
        return X, Y


# ------------------------------------------------------------------------------------------------- trainer
class PLTTrainer:
    def __init__(self, args, n_layers: int, d_model: int, device):
        self.args, self.L, self.d, self.F, self.dev = args, n_layers, d_model, args.width, device
        g = torch.Generator(device="cpu").manual_seed(args.seed)
        self.params = []
        for _ in range(n_layers):
            W_dec = torch.randn(self.F, d_model, generator=g)
            W_dec /= W_dec.norm(dim=1, keepdim=True)
            W_enc = 0.1 * torch.randn(self.F, d_model, generator=g) / math.sqrt(d_model)  # small: initial FVU ~ 1, not > 1
            p = {
                "W_enc": torch.nn.Parameter(W_enc.to(device)),
                "b_enc": torch.nn.Parameter(torch.zeros(self.F, device=device)),
                "W_dec": torch.nn.Parameter(W_dec.to(device)),
                "b_dec": torch.nn.Parameter(torch.zeros(d_model, device=device)),
            }
            self.params.append(p)
        self.opts = [torch.optim.Adam(list(p.values()), lr=args.lr, betas=(0.9, 0.999), fused=True) for p in self.params]
        # normalisation + outlier statistics
        self.mu_in = torch.zeros(n_layers, d_model, device=device)
        self.s_in = torch.ones(n_layers, device=device)
        self.s_out = torch.ones(n_layers, device=device)
        self.max_nx = torch.full((n_layers,), float("inf"), device=device)
        self.max_ny = torch.full((n_layers,), float("inf"), device=device)
        # running state
        self.theta = torch.zeros(n_layers, device=device)  # JumpReLU threshold (training units)
        self.theta_n = 0
        self.last_fired = torch.zeros(n_layers, self.F, dtype=torch.long, device=device)
        self.tokens = 0
        self.step = 0
        self.data_pos = 0

    # -- statistics ------------------------------------------------------------------------------------
    @torch.no_grad()
    def estimate_norms(self, pools):
        """pools: list of (X, Y, valid) with X, Y [L, N, d] bf16 and valid [N] (position > 0)."""
        mult = self.args.outlier_mult
        nx = torch.cat([X[:, v].float().norm(dim=-1) for X, _, v in pools], 1)
        ny = torch.cat([Y[:, v].float().norm(dim=-1) for _, Y, v in pools], 1)
        self.max_nx = mult * nx.median(dim=1).values
        self.max_ny = mult * ny.median(dim=1).values
        del nx, ny
        f64 = torch.float64
        n = 0
        sx = torch.zeros(self.L, self.d, dtype=f64, device=self.dev)
        sy = torch.zeros_like(sx)
        sxx = torch.zeros(self.L, dtype=f64, device=self.dev)
        syy = torch.zeros_like(sxx)
        dropped = total = 0
        for X, Y, v in pools:
            keep = v & self.keep_mask(X, Y)
            dropped += int((v & ~keep).sum())
            total += int(v.sum())
            n += int(keep.sum())
            for li in range(self.L):
                x = X[li, keep].to(f64)
                y = Y[li, keep].to(f64)
                sx[li] += x.sum(0)
                sy[li] += y.sum(0)
                sxx[li] += x.pow(2).sum()
                syy[li] += y.pow(2).sum()
        self.mu_in = (sx / n).float()
        mu_out = sy / n
        self.s_in = ((sxx / n - (sx / n).pow(2).sum(1)) / self.d).sqrt().float()
        self.s_out = ((syy / n - mu_out.pow(2).sum(1)) / self.d).sqrt().float()
        for li, p in enumerate(self.params):
            p["b_dec"].data.copy_((mu_out[li] / self.s_out[li]).float())
        return dropped / max(1, total)

    def keep_mask(self, X, Y):
        nx = X.float().norm(dim=-1)
        ny = Y.float().norm(dim=-1)
        return ((nx <= self.max_nx[:, None]) & (ny <= self.max_ny[:, None])).all(0)

    def lr_at(self, step, progress):
        """Linear warmup over warmup_steps; linear decay to 0 once progress (fraction of the token target or of the
        wall-clock budget, whichever is further along) passes decay_start."""
        a = self.args
        w = min(1.0, (step + 1) / a.warmup_steps)
        decay = 1.0 if progress < a.decay_start else max(0.0, (1 - progress) / (1 - a.decay_start))
        return a.lr * w * decay

    # -- one optimisation step for one layer ------------------------------------------------------------
    def train_layer(self, li, x, y, lr):
        a, p = self.args, self.params[li]
        B = x.shape[0]
        x_n = (x.float() - self.mu_in[li]) / self.s_in[li]
        y_n = y.float() / self.s_out[li]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pre = F.relu(F.linear(x_n, p["W_enc"], p["b_enc"]))  # [B, F] bf16
        flat = pre.flatten()
        vals, idx = flat.topk(a.k * B, sorted=False)
        acts = torch.zeros_like(flat).scatter(0, idx, vals).view(B, self.F)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y_hat = acts @ p["W_dec"].to(torch.bfloat16) + p["b_dec"]
        e = y_n - y_hat.float()
        total_var = (y_n - y_n.mean(0)).pow(2).sum()
        fvu = e.pow(2).sum() / total_var
        loss = fvu

        dead = (self.tokens - self.last_fired[li]) > a.aux_dead_tokens
        n_dead = int(dead.sum())
        aux = torch.zeros((), device=x.device)
        if n_dead > 0:
            kk = min(a.aux_k, n_dead)
            if n_dead <= 1024:  # few dead latents: work on the gathered columns
                dead_idx = dead.nonzero().squeeze(1)
                pre_d = pre[:, dead_idx]
                if kk < n_dead:
                    v, i = pre_d.topk(kk, dim=1, sorted=False)
                    pre_d = torch.zeros_like(pre_d).scatter(1, i, v)
                W_d = p["W_dec"][dead_idx]
            else:  # many: masked dense (a column gather's backward is ~5x slower here)
                pre_d = pre.masked_fill(~dead, 0)
                v, i = pre_d.topk(kk, dim=1, sorted=False)
                pre_d = torch.zeros_like(pre_d).scatter(1, i, v)
                W_d = p["W_dec"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e_hat = pre_d @ W_d.to(torch.bfloat16)
            scale = min(n_dead / a.aux_k, 1.0)
            aux = scale * (e_hat.float() - e.detach()).pow(2).sum() / total_var
            if torch.isfinite(aux):
                loss = loss + a.aux_coef * aux

        loss.backward()
        with torch.no_grad():
            W, g = p["W_dec"], p["W_dec"].grad
            g -= (g * W).sum(1, keepdim=True) * W  # keep the step tangent to the unit sphere
        opt = self.opts[li]
        for group in opt.param_groups:
            group["lr"] = lr
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            p["W_dec"].data /= p["W_dec"].data.norm(dim=1, keepdim=True).clamp_min(1e-8)
            fired = torch.unique(idx[vals > 0] % self.F)
            self.last_fired[li, fired] = self.tokens + B
            min_sel = vals[vals > 0].min() if (vals > 0).any() else vals.new_zeros(())
            l0_jr = (pre > self.theta[li]).sum() / B if self.theta_n > 0 else torch.tensor(float(a.k), device=x.device)
        return fvu.detach(), aux.detach(), min_sel.float(), l0_jr.float()

    # -- inference-mode (JumpReLU) transcoder in raw units, straight from the training params ----------
    def apply_jumprelu(self, li, x):
        p = self.params[li]
        x_n = (x.float() - self.mu_in[li]) / self.s_in[li]
        pre = F.linear(x_n, p["W_enc"], p["b_enc"])
        acts = pre * (pre > self.theta[li])
        return (acts @ p["W_dec"] + p["b_dec"]) * self.s_out[li], acts

    def folded_set(self) -> TranscoderSet:
        ts = {}
        for li, p in enumerate(self.params):
            ts[li] = fold_normalization(
                p["W_enc"], p["b_enc"], p["W_dec"], p["b_dec"], in_mean=self.mu_in[li], in_scale=self.s_in[li],
                out_scale=self.s_out[li], threshold=self.theta[li], layer_idx=li, activation="jumprelu",
                dtype=torch.float32, device="cpu",
            )
        return TranscoderSet(ts, feature_input_hook="mlp.hook_in", feature_output_hook="mlp.hook_out")

    # -- resume state ------------------------------------------------------------------------------------
    def state(self):
        def opt_state(o):
            sd = o.state_dict()  # NB: its per-param dicts are the live optimizer state -> build new dicts
            sd["state"] = {
                i: {k: (v.to(torch.bfloat16).cpu() if k in ("exp_avg", "exp_avg_sq") else v.detach().cpu().clone())
                    for k, v in st.items()}
                for i, st in sd["state"].items()
            }
            return sd

        return {
            "params": [{k: v.detach().cpu() for k, v in p.items()} for p in self.params],
            "opts": [opt_state(o) for o in self.opts],
            **{k: getattr(self, k).cpu() for k in ("mu_in", "s_in", "s_out", "max_nx", "max_ny", "theta", "last_fired")},
            "theta_n": self.theta_n, "tokens": self.tokens, "step": self.step, "data_pos": self.data_pos,
        }

    def load_state(self, st):
        for p, sp in zip(self.params, st["params"]):
            for k in p:
                p[k].data.copy_(sp[k])
        for o, so in zip(self.opts, st["opts"]):
            o.load_state_dict(so)
            for s in o.state.values():
                for key in ("exp_avg", "exp_avg_sq"):
                    s[key] = s[key].float().to(self.dev)
        for k in ("mu_in", "s_in", "s_out", "max_nx", "max_ny", "theta", "last_fired"):
            setattr(self, k, st[k].to(self.dev))
        self.theta_n, self.tokens, self.step, self.data_pos = st["theta_n"], st["tokens"], st["step"], st["data_pos"]


# ------------------------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def calibrate_and_eval(trainer: PLTTrainer, model, cap: Capture, eval_ids, args):
    """Recalibrate theta on held-out tokens (so mean L0 = k), then held-out FVU / L0 per layer and next-token CE:
    original model, each single transcoder spliced in, all spliced in (positions >= 1 spliced; position 0 keeps the
    true MLP output, matching circuit-tracer's zeroed position-0 features)."""
    X, Y = cap.run(model, eval_ids, args.fwd_seqs)
    T = args.ctx
    pos = torch.arange(X.shape[1], device=X.device) % T
    keep = (pos > 0) & trainer.keep_mask(X, Y)
    Xk, Yk = X[:, keep], Y[:, keep]
    n = Xk.shape[1]
    res = {"eval_tokens": int(n), "eval_outlier_frac": float(1 - keep[pos > 0].float().mean())}
    fvu, l0, thetas = [], [], []
    for li in range(trainer.L):
        p = trainer.params[li]
        # theta = mean over 8192-token chunks of the (k*chunk)-th largest relu pre-activation (BatchTopK definition)
        ths = []
        cs = min(8192, n)
        for c in range(0, n - cs + 1, cs):
            x_n = (Xk[li, c : c + cs].float() - trainer.mu_in[li]) / trainer.s_in[li]
            pre = F.relu(F.linear(x_n, p["W_enc"], p["b_enc"]))
            ths.append(pre.flatten().topk(args.k * cs, sorted=False).values.min())
        trainer.theta[li] = torch.stack(ths).mean()
        se = tv = nnz = 0.0
        ymean = Yk[li].float().mean(0)
        for c in range(0, n, 8192):
            y = Yk[li, c : c + 8192].float()
            y_hat, acts = trainer.apply_jumprelu(li, Xk[li, c : c + 8192])
            se += float((y - y_hat).pow(2).sum())
            tv += float((y - ymean).pow(2).sum())
            nnz += float((acts > 0).sum())
        fvu.append(se / tv)
        l0.append(nnz / n)
        thetas.append(float(trainer.theta[li]))
    trainer.theta_n = max(trainer.theta_n, 1)
    sample = Xk[:, : min(n, 2048)].clone()  # held-out MLP inputs for verifying the saved (folded) checkpoint
    del X, Y, Xk, Yk
    res.update(fvu=fvu, l0=l0, theta=thetas)

    def ce(spliced: set[int]):
        handles = []
        for li in spliced:
            def hook(mod, inp, out, li=li):
                new = out.clone()
                y_hat, _ = trainer.apply_jumprelu(li, inp[0][:, 1:].reshape(-1, out.shape[-1]))
                new[:, 1:] = y_hat.view(out.shape[0], -1, out.shape[-1]).to(out.dtype)
                return new
            handles.append(cap.layers[li].mlp.register_forward_hook(hook))
        try:
            tot, cnt = 0.0, 0
            for i in range(0, eval_ids.shape[0], args.fwd_seqs):
                ids = eval_ids[i : i + args.fwd_seqs].cuda()
                h = model.model(input_ids=ids, use_cache=False).last_hidden_state
                for b in range(ids.shape[0]):
                    logits = model.lm_head(h[b, :-1]).float()
                    tot += float(F.cross_entropy(logits, ids[b, 1:], reduction="sum"))
                    cnt += ids.shape[1] - 1
            return tot / cnt
        finally:
            for hd in handles:
                hd.remove()

    res["ce_orig"] = ce(set())
    res["ce_single"] = [ce({li}) for li in range(trainer.L)]
    res["ce_all"] = ce(set(range(trainer.L)))
    return res, sample


@torch.no_grad()
def verify_checkpoint(path, trainer: PLTTrainer, sample: torch.Tensor) -> dict:
    """Reload a saved checkpoint with the public loader and compare it with the unfolded training-space model on
    held-out MLP inputs: reconstruction (rel. L2 error) and activations (= s_out * training activations)."""
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False  # strict fp32: TF32 alone flips ~1e-4 of activations at the threshold
    try:
        return _verify_checkpoint(path, trainer, sample)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


def _verify_checkpoint(path, trainer, sample) -> dict:
    ts = load_transcoder_set(str(path), device="cuda", dtype=torch.float32, lazy_encoder=True, lazy_decoder=True)
    assert ts.n_layers == trainer.L and ts.d_transcoder == trainer.F, "shape mismatch"
    assert ts.feature_input_hook == "mlp.hook_in" and ts.feature_output_hook == "mlp.hook_out"
    worst_rec, worst_dec, worst_act, flips, l0 = 0.0, 0.0, 0.0, 0, []
    for li in range(trainer.L):
        x = sample[li].float()
        y_ref, acts_ref = trainer.apply_jumprelu(li, x)
        acts_ref = acts_ref * trainer.s_out[li]  # raw-space activations (decoder rows unit-norm)
        t = ts[li]
        acts = t.encode(x)
        y = t.decode(acts)
        worst_rec = max(worst_rec, float((y - y_ref).norm() / y_ref.norm()))  # end-to-end, includes flips
        worst_dec = max(worst_dec, float((t.decode(acts_ref) - y_ref).norm() / y_ref.norm()))  # decoder folding
        same = (acts > 0) == (acts_ref > 0)
        flips += int((~same).sum())
        worst_act = max(worst_act, float((acts - acts_ref)[same].abs().max() / acts_ref.abs().max().clamp_min(1e-12)))
        l0.append(float((acts > 0).sum(-1).float().mean()))
    out = {"max_rel_recon_err": worst_rec, "max_rel_decoder_err": worst_dec, "max_rel_act_err": worst_act,
           "threshold_flips": flips, "flip_frac": flips / (trainer.L * sample.shape[1] * trainer.args.k),
           "l0_loaded_mean": sum(l0) / len(l0)}
    # threshold flips (pre-activation within fp error of theta) are unavoidable under any reordering of the
    # arithmetic; check the folded encoder (act err, flip rate) and decoder separately
    if not (worst_dec < 1e-5 and worst_act < 1e-4 and out["flip_frac"] < 1e-4):
        raise RuntimeError(f"checkpoint verification failed for {path}: {out}")
    return out


# ------------------------------------------------------------------------------------------------- main
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gb / total_gb))
    out = Path(args.out_root) / args.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "pid").write_text(str(os.getpid()))
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    mlog = open(out / "metrics.jsonl", "a")
    elog = open(out / "evals.jsonl", "a")

    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    cfg = model.config
    n_layers, d_model = cfg.num_hidden_layers, cfg.hidden_size
    cap = Capture(model)
    print(f"model {type(model).__name__} layers={n_layers} d={d_model}", flush=True)

    eval_ids = held_out_rows(args, tok)
    trainer = PLTTrainer(args, n_layers, d_model, dev)
    resume_path = out / "resume.pt"
    if args.resume and resume_path.exists():
        trainer.load_state(torch.load(resume_path, map_location="cpu", weights_only=False))
        print(f"resumed at step {trainer.step}, tokens {trainer.tokens / 1e6:.1f}M", flush=True)
    stream = TokenStream(args, tok, skip_docs=trainer.data_pos, n_rows=args.pool_seqs)

    T = args.ctx
    pos = torch.arange(args.pool_seqs * T, device=dev) % T

    data_wait = [0.0]

    def next_pool():
        t_w = time.time()
        ids, docs = stream.get()
        data_wait[0] += time.time() - t_w
        X, Y = cap.run(model, ids, args.fwd_seqs)
        return X, Y, pos > 0, docs

    if trainer.step == 0:
        t0 = time.time()
        pools = [next_pool()[:3] for _ in range(args.norm_pools)]
        frac = trainer.estimate_norms(pools)
        del pools
        print(f"norm stats from {args.norm_pools} pools in {time.time() - t0:.0f}s; outlier frac {frac:.2e}", flush=True)
        print("s_in", [round(v, 3) for v in trainer.s_in.tolist()], "\ns_out", [round(v, 3) for v in trainer.s_out.tolist()], flush=True)

    total_steps = int(args.total_tokens // args.batch_tokens)
    t_start = time.time()
    t_last_log, tok_last_log = time.time(), trainer.tokens
    t_last_ckpt = time.time()
    last_ckpt_step = trainer.step
    acc = {"fvu": torch.zeros(n_layers, device=dev), "aux": torch.zeros(n_layers, device=dev),
           "l0": torch.zeros(n_layers, device=dev), "n": 0, "dropped": 0, "seen": 0}

    def checkpoint(final=False):
        res, sample = calibrate_and_eval(trainer, model, cap, eval_ids, args)
        res.update(step=trainer.step, tokens=trainer.tokens, final=final, minutes=(time.time() - t_start) / 60)
        elog.write(json.dumps(res) + "\n")
        elog.flush()
        print(f"[eval] step {trainer.step} CE orig {res['ce_orig']:.4f} all-spliced {res['ce_all']:.4f} "
              f"single max {max(res['ce_single']):.4f} | FVU mean {sum(res['fvu']) / n_layers:.3f} "
              f"L0 mean {sum(res['l0']) / n_layers:.1f}", flush=True)
        if args.pilot and not final:
            return
        d = out / f"ckpt_{trainer.tokens // 1_000_000:06d}M"
        stats = {"step": trainer.step, "tokens": trainer.tokens, "k": args.k, "width": args.width,
                 "train": "BatchTopK -> JumpReLU", "eval_fvu": [round(v, 4) for v in res["fvu"]],
                 "eval_l0": [round(v, 2) for v in res["l0"]], "ce_orig": res["ce_orig"], "ce_all": res["ce_all"]}
        save_transcoder_set(trainer.folded_set(), d, model_name=args.model, extra_config={"training": stats})
        ver = verify_checkpoint(d, trainer, sample)
        print(f"[ckpt] verified reload of {d.name}: {ver}", flush=True)
        elog.write(json.dumps({"step": trainer.step, "verify": ver}) + "\n")
        elog.flush()
        ckpts = sorted(out.glob("ckpt_*M"))
        for old in ckpts[: -args.keep_ckpts]:
            shutil.rmtree(old)
        if not args.pilot and not getattr(args, "no_resume", False):
            tmp = out / "resume.pt.tmp"
            torch.save(trainer.state(), tmp)
            os.replace(tmp, resume_path)
        print(f"[ckpt] wrote {d}", flush=True)

    stop = False
    while trainer.step < total_steps and not stop:
        X, Y, valid, docs = next_pool()
        keep = valid & trainer.keep_mask(X, Y)
        idx_all = keep.nonzero().squeeze(1)
        acc["dropped"] += int((valid & ~keep).sum())
        acc["seen"] += int(valid.sum())
        idx_all = idx_all[torch.randperm(idx_all.numel(), device=dev)]
        n_steps = max(1, round(idx_all.numel() / args.batch_tokens))
        for chunk in idx_all.tensor_split(n_steps):
            progress = max(trainer.step / total_steps, (time.time() - t_start) / 60 / args.max_minutes)
            lr = trainer.lr_at(trainer.step, progress)
            for li in range(n_layers):
                fvu, aux, min_sel, l0 = trainer.train_layer(li, X[li, chunk], Y[li, chunk], lr)
                acc["fvu"][li] += fvu
                acc["aux"][li] += aux
                acc["l0"][li] += l0
                # running threshold estimate (mean of per-batch min selected activation)
                a_ema = max(0.005, 1.0 / (trainer.theta_n + 1))  # running mean, then EMA over ~200 steps
                trainer.theta[li] = (1 - a_ema) * trainer.theta[li] + a_ema * min_sel
            trainer.theta_n += 1
            trainer.tokens += chunk.numel()
            trainer.step += 1
            acc["n"] += 1
            if trainer.step % args.log_every == 0:
                torch.cuda.synchronize()
                now = time.time()
                n = acc["n"]
                dead = ((trainer.tokens - trainer.last_fired) > args.dead_tokens).float().mean(1)
                rec = {
                    "step": trainer.step, "tokens": trainer.tokens, "lr": lr,
                    "tok_per_s": (trainer.tokens - tok_last_log) / (now - t_last_log),
                    "elapsed_min": (now - t_start) / 60, "progress": progress, "data_wait_s": data_wait[0],
                    "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
                    "reserved_gb": torch.cuda.memory_reserved() / 2**30,
                    "outlier_frac": acc["dropped"] / max(1, acc["seen"]),
                    "fvu": [round(v, 4) for v in (acc["fvu"] / n).tolist()],
                    "aux": [round(v, 4) for v in (acc["aux"] / n).tolist()],
                    "l0_jumprelu": [round(v, 1) for v in (acc["l0"] / n).tolist()],
                    "dead_frac": [round(v, 4) for v in dead.tolist()],
                    "theta": [round(v, 4) for v in trainer.theta.tolist()],
                }
                mlog.write(json.dumps(rec) + "\n")
                mlog.flush()
                print(f"step {trainer.step}/{total_steps} tok {trainer.tokens / 1e6:.1f}M {rec['tok_per_s']:.0f} tok/s "
                      f"mem {rec['peak_mem_gb']:.1f}GB lr {lr:.2e} FVU mean {sum(rec['fvu']) / n_layers:.3f} "
                      f"[L0 {rec['fvu'][0]:.3f} L12 {rec['fvu'][12]:.3f} L23 {rec['fvu'][23]:.3f}] "
                      f"dead mean {float(dead.mean()):.4f} L0jr mean {sum(rec['l0_jumprelu']) / n_layers:.1f}", flush=True)
                t_last_log, tok_last_log = now, trainer.tokens
                data_wait[0] = 0.0
                acc = {"fvu": acc["fvu"].zero_(), "aux": acc["aux"].zero_(), "l0": acc["l0"].zero_(), "n": 0,
                       "dropped": 0, "seen": 0}
            if progress >= 1.0:
                stop = True
                break
        trainer.data_pos = docs
        del X, Y
        due_steps = args.ckpt_every_steps > 0 and trainer.step - last_ckpt_step >= args.ckpt_every_steps
        if not args.pilot and not stop and (due_steps or (time.time() - t_last_ckpt) / 60 > args.ckpt_minutes):
            last_ckpt_step = trainer.step
            checkpoint()
            t_last_ckpt = time.time()

    checkpoint(final=True)
    print(f"done: {trainer.step} steps, {trainer.tokens / 1e6:.1f}M tokens, {(time.time() - t_start) / 3600:.2f} h", flush=True)
    (out / "DONE").write_text(str(trainer.tokens))


if __name__ == "__main__":
    main()
