import pytest
import torch

from src.models.components.muon import MuonAdamW, zeropower_via_newtonschulz5


def test_newton_schulz_orthogonalises_tall_and_wide():
    torch.manual_seed(0)
    for shape in [(64, 16), (16, 64)]:
        x = zeropower_via_newtonschulz5(torch.randn(*shape)).float()
        small = x.T @ x if shape[0] > shape[1] else x @ x.T
        # quintic NS pushes singular values into ~[0.7, 1.2], not exactly 1
        sv = torch.linalg.svdvals(small) ** 0.5
        assert sv.min() > 0.6 and sv.max() < 1.3


def test_adamw_groups_match_torch_adamw():
    torch.manual_seed(0)
    p_ref = torch.nn.Parameter(torch.randn(10))
    p_new = torch.nn.Parameter(p_ref.detach().clone())
    ref = torch.optim.AdamW([p_ref], lr=1e-2, weight_decay=0.1)
    new = MuonAdamW([{"params": [p_new], "use_muon": False}], lr=1e-2, weight_decay=0.1)
    for _ in range(5):
        g = torch.randn(10)
        for p, opt in ((p_ref, ref), (p_new, new)):
            p.grad = g.clone()
            opt.step()
    assert torch.allclose(p_ref, p_new, atol=1e-6)


def test_muon_update_rms_matches_adamw_scale():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.zeros(256, 64))
    opt = MuonAdamW([{"params": [w], "use_muon": True}], lr=1.0, nesterov=False, momentum=0.0)
    w.grad = torch.randn(256, 64)
    opt.step()
    # orthogonal (256x64) has RMS 1/sqrt(256); * 0.2 * sqrt(256) -> RMS ~0.2
    assert w.detach().pow(2).mean().sqrt().item() == pytest.approx(0.2, rel=0.25)


def test_batched_shapes_match_one_matrix_at_a_time():
    torch.manual_seed(0)
    shapes = [(32, 16), (32, 16), (16, 48)]
    a = [torch.nn.Parameter(torch.randn(*s)) for s in shapes]
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    opt_a = MuonAdamW([{"params": a, "use_muon": True}], lr=1e-2, weight_decay=0.1)
    opt_b = [MuonAdamW([{"params": [p], "use_muon": True}], lr=1e-2, weight_decay=0.1) for p in b]
    for _ in range(3):
        grads = [torch.randn(*s) for s in shapes]
        for p, q, g in zip(a, b, grads):
            p.grad, q.grad = g.clone(), g.clone()
        opt_a.step()
        for o in opt_b:
            o.step()
    for p, q in zip(a, b):
        assert torch.allclose(p, q, atol=1e-5)
