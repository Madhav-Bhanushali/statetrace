"""Self-tests for the transcoder trainer's internals (run on the server GPU, < 2 GB, ~1 min):

  python training/selftest.py

1. dead-feature tracking: last_fired is updated for exactly the latents that fired in a step;
2. resume state does not alias the live optimizer state (it once did: the checkpoint replaced Adam's moments with
   bf16 CPU copies) and state() -> load_state() round-trips;
3. lr schedule: warmup, decay driven by max(token, time) progress, 0 at the end;
4. folded save -> load_transcoder_set reproduces the unfolded model (JumpReLU threshold conversion included);
5. data stream survives injected network errors (reconnects and continues from the same row group).
"""

import argparse
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_transcoders as tt  # noqa: E402
from statetrace.transcoders import load_transcoder_set, save_transcoder_set  # noqa: E402


def make_args(**kw):
    a = dict(width=512, k=8, lr=1e-3, warmup_steps=10, decay_start=0.8, aux_k=64, aux_coef=1 / 32,
             aux_dead_tokens=1000, dead_tokens=2000, outlier_mult=10.0, seed=0, ctx=64)
    a.update(kw)
    return argparse.Namespace(**a)


def check_dead_tracking_and_state():
    torch.manual_seed(0)
    L, d, B = 2, 64, 256
    args = make_args()
    tr = tt.PLTTrainer(args, L, d, torch.device("cuda"))
    X, Y = torch.randn(L, 4 * B, d, device="cuda"), torch.randn(L, 4 * B, d, device="cuda")
    tr.estimate_norms([(X.bfloat16(), Y.bfloat16(), torch.ones(4 * B, dtype=torch.bool, device="cuda"))])
    for step in range(3):
        x, y = X[0, step * B:(step + 1) * B], Y[0, step * B:(step + 1) * B]
        # the latents the step selects, computed exactly as train_layer does, before the update
        p = tr.params[0]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pre = torch.relu(torch.nn.functional.linear((x - tr.mu_in[0]) / tr.s_in[0], p["W_enc"], p["b_enc"]))
        vals, idx = pre.flatten().topk(args.k * B, sorted=False)
        expect = torch.unique(idx[vals > 0] % args.width)
        before = tr.last_fired[0].clone()
        tr.train_layer(0, x, y, lr=1e-3)
        tr.tokens += B
        changed = (tr.last_fired[0] != before).nonzero().squeeze(1)
        fired_now = (tr.last_fired[0] == tr.tokens).nonzero().squeeze(1)
        assert torch.equal(fired_now.sort().values, expect.sort().values), "last_fired != latents selected this step"
        assert set(changed.tolist()) <= set(expect.tolist())
    # dead definition used for AuxK / metrics
    tr.tokens += 5000
    dead = (tr.tokens - tr.last_fired[0]) > args.aux_dead_tokens
    assert bool(dead.all()), "everything is silent for 5000 tokens -> all dead"
    print("1. dead-feature tracking OK (fired latents == selected latents; silence -> dead)")

    exp_avg = tr.opts[0].state[tr.params[0]["W_enc"]]["exp_avg"]
    st = tr.state()
    after = tr.opts[0].state[tr.params[0]["W_enc"]]["exp_avg"]
    assert after is exp_avg and after.dtype == torch.float32 and after.is_cuda, "state() mutated the live optimizer"
    tr2 = tt.PLTTrainer(args, L, d, torch.device("cuda"))
    tr2.load_state(st)
    for k in tr.params[0]:
        assert torch.equal(tr.params[0][k], tr2.params[0][k])
    a2 = tr2.opts[0].state[tr2.params[0]["W_enc"]]["exp_avg"]
    assert a2.dtype == torch.float32 and a2.is_cuda and torch.allclose(a2, exp_avg, rtol=1e-2, atol=1e-6)
    assert tr2.tokens == tr.tokens and torch.equal(tr2.last_fired, tr.last_fired)
    tr2.train_layer(0, X[0, :B], Y[0, :B], lr=1e-3)  # optimizer usable after resume
    print("2. resume state round-trips; live optimizer state untouched")

    lrs = [tr.lr_at(s, pr) for s, pr in [(0, 0.0), (9, 0.1), (50, 0.5), (50, 0.9), (50, 1.0)]]
    assert abs(lrs[0] - 1e-4) < 1e-12 and lrs[1] == 1e-3 and lrs[2] == 1e-3 and abs(lrs[3] - 5e-4) < 1e-12 and lrs[4] == 0
    print("3. lr schedule OK", lrs)

    # 4. fold + save + reload == unfolded JumpReLU model
    tr.theta[:] = torch.tensor([0.05, 0.08], device="cuda")
    with tempfile.TemporaryDirectory() as tmp:
        save_transcoder_set(tr.folded_set(), tmp, model_name="test")
        sample = (torch.randn(L, 300, d, device="cuda") * 2 + 0.5)
        ver = tt.verify_checkpoint(tmp, tr, sample)
        ts = load_transcoder_set(tmp, device="cuda", lazy_decoder=False)
        for li in range(L):
            assert torch.allclose(ts[li].activation_function.threshold, tr.theta[li] * tr.s_out[li])
            assert torch.allclose(ts[li].W_dec.norm(dim=1), torch.ones(args.width, device="cuda"), atol=1e-5)
    print("4. folded checkpoint == unfolded model:", ver)


def check_data_retry():
    calls = {"n": 0}
    real = tt.iter_parquet_texts

    def flaky(args, start_group=0):
        calls["n"] += 1
        for i, (gi, text) in enumerate(real(args, start_group)):
            if calls["n"] <= 2 and i == 30:  # fail twice mid-stream
                raise ConnectionError("injected network failure")
            yield gi, text

    tt.iter_parquet_texts = flaky
    tt.time.sleep = lambda s: None  # no 30 s back-off in the test
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    stream = tt.TokenStream(argparse.Namespace(ctx=1024), tok, skip_docs=0, n_rows=8)
    rows = [stream.get()[0] for _ in range(20)]  # > 60 docs of text -> the stream must get past both failures
    assert calls["n"] >= 3, calls
    assert all(r.shape == (8, 1024) for r in rows) and stream.thread.is_alive()
    tt.iter_parquet_texts = real
    print(f"5. data stream survived {calls['n'] - 1} injected failures and kept producing rows")


if __name__ == "__main__":
    check_dead_tracking_and_state()
    check_data_retry()
    print("ALL SELFTESTS PASSED")
