"""Synthetic test: a tiny model whose MLPs are exactly linear in sparse 'features', and a graph built
analytically from it. Ablation must agree perfectly with the (exact) linear prediction."""
import sys, pathlib
import torch
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
import faithfulness as F


class Mlp(torch.nn.Module):
    def __init__(s, d):
        super().__init__(); s.w = torch.nn.Linear(d, d, bias=False)
    def forward(s, x): return s.w(x)


class Block(torch.nn.Module):
    def __init__(s, d):
        super().__init__(); s.mlp = Mlp(d)
    def forward(s, x): return x + s.mlp(x)


class Tiny(torch.nn.Module):
    def __init__(s, V=11, d=8, L=2):
        super().__init__()
        s.emb = torch.nn.Embedding(V, d); s.unemb = torch.nn.Linear(d, V, bias=False)
        s.model = SimpleNamespace(layers=torch.nn.ModuleList(Block(d) for _ in range(L)))
        s.layers = s.model.layers
    def forward(s, ids):
        x = s.emb(ids)
        for b in s.layers: x = b(x)
        return SimpleNamespace(logits=s.unemb(x))
    def parameters(s, recurse=True): return super().parameters(recurse)


def test_spearman_and_ablation_hook():
    assert abs(F.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-9
    assert abs(F.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-9
    torch.manual_seed(0)
    m = Tiny(); ids = torch.tensor([1, 2, 3])
    clean = m(ids[None]).logits
    v = torch.randn(8)
    with F.mlp_ablation(m, [(1, 2, v)], layers_attr="layers"):
        ab = m(ids[None]).logits
    assert not torch.allclose(clean, ab)
    assert torch.allclose(clean[:, :2], ab[:, :2])          # earlier positions untouched
    assert torch.allclose(m(ids[None]).logits, clean)        # hook removed


def test_total_effect_row():
    # chain: node2 <- node1 <- node0 ; target = row 2
    A = torch.zeros(3, 3); A[1, 0] = 2.0; A[2, 1] = 3.0; A[2, 0] = 1.0
    t = F.total_effect_row(A, 2, acts=torch.tensor([1.0, 4.0]))   # node 1 is a feature with act 4
    assert torch.allclose(t, torch.tensor([2.5, 3.0, 0.0]))


def test_end_to_end_linear_last_layer():
    """Features in the last layer at the last position act linearly on the logit: prediction == measurement."""
    torch.manual_seed(0)
    m = Tiny(); ids = torch.tensor([1, 2, 3]); T = 3; L = 2; d = 8
    logits = m(ids[None]).logits[0, -1]; tok = int(logits.argmax())
    Wdec = torch.randn(5, d)
    acts = torch.rand(5) + 0.5
    # direct effect of feature i (layer 1, last pos) on demeaned top logit: act * (u_tok - mean u) . dec
    u = m.unemb.weight
    dvec = u[tok] - u.mean(0)
    direct = acts * (Wdec @ dvec)
    n_sel = 5; N = n_sel + L * T + T + 1
    A = torch.zeros(N, N); A[-1, :n_sel] = direct
    g = SimpleNamespace(input_string="x", input_tokens=ids,
                        active_features=torch.tensor([[1, T - 1, i] for i in range(5)]),
                        selected_features=torch.arange(5), activation_values=acts,
                        adjacency_matrix=A, logit_token_ids=torch.tensor([tok]))
    res = F.run_faithfulness(g, m, lambda l, f: Wdec[f], top_k=5, layers_attr="layers", device="cpu")
    for r in res["rows"]:
        assert abs(r["pred_total"] - r["d_demeaned"]) < 1e-4
    assert res["spearman_total_vs_demeaned"] > 0.99 and res["sign_total_vs_demeaned"] == 1.0


def test_activation_indexing_with_selected_subset():
    g = SimpleNamespace(activation_values=torch.tensor([10., 11., 12., 13.]), active_features=torch.zeros(4, 3),
                        selected_features=torch.tensor([1, 3]))
    assert F.feature_acts(g).tolist() == [11., 13.]
    g.activation_values = torch.tensor([5., 6.])
    assert F.feature_acts(g).tolist() == [5., 6.]
    g.activation_values = torch.tensor([1., 2., 3.])
    try:
        F.feature_acts(g); assert False
    except ValueError:
        pass


class FeatMlp(torch.nn.Module):
    """Exact transcoder-MLP: sum_i relu(enc_i.x + b_i) dec_i."""
    def __init__(s, enc, b, dec):
        super().__init__(); s.enc, s.b, s.dec = enc, b, dec
    def forward(s, x): return torch.relu(x @ s.enc.T + s.b) @ s.dec


def test_two_hop_total_matches_measurement():
    torch.manual_seed(1)
    V, d, T = 11, 8, 3
    m = Tiny(V, d, 2)
    enc0, dec0, b0 = torch.randn(1, d), torch.randn(1, d), torch.full((1,), 5.0)
    enc1, dec1, b1 = torch.randn(2, d), torch.randn(2, d), torch.full((2,), 20.0)   # bias keeps relu active
    m.layers[0].mlp = FeatMlp(enc0, b0, dec0); m.layers[1].mlp = FeatMlp(enc1, b1, dec1)
    ids = torch.tensor([1, 2, 3]); pos = T - 1
    x0 = m.emb(ids)[pos].detach()
    a_j = torch.relu(x0 @ enc0.T + b0)
    x1 = x0 + a_j @ dec0
    a_i = torch.relu(x1 @ enc1.T + b1)
    tok = int(m(ids[None]).logits[0, -1].argmax())
    u = m.unemb.weight; dvec = (u[tok] - u.mean(0)).detach()
    n_sel = 3; N = n_sel + 2 * T + T + 1
    A = torch.zeros(N, N)
    A[0, 0] = 0  # node 0 = layer-0 feature
    A[-1, 0] = a_j[0] * (dec0[0] @ dvec)
    for k in range(2):
        A[1 + k, 0] = a_j[0] * (dec0[0] @ enc1[k])           # hop 1: j -> i_k preactivation
        A[-1, 1 + k] = a_i[k] * (dec1[k] @ dvec)             # i_k -> logit
    g = SimpleNamespace(input_string="x", input_tokens=ids,
                        active_features=torch.tensor([[0, pos, 0], [1, pos, 0], [1, pos, 1]]),
                        selected_features=torch.arange(3), activation_values=torch.cat([a_j, a_i]).detach(),
                        adjacency_matrix=A.detach(), logit_token_ids=torch.tensor([tok]))
    decs = {0: dec0, 1: dec1}
    res = F.run_faithfulness(g, m, lambda l, f: decs[l][f], top_k=3, layers_attr="layers", device="cpu")
    for r in res["rows"]:
        assert abs(r["pred_total"] - r["d_demeaned"]) < 1e-4, r
    assert res["n_last_pos"] == 3
