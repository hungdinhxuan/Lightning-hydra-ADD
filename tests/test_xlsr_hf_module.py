from functools import partial

import pytest
import torch
from transformers import get_cosine_schedule_with_warmup

from src.models.xlsr_hf_conformertcm_module import XLSRHFConformerTCMLitModule
from test_xlsr_hf_conformertcm import CONFORMER, tiny_w2v_config


def make_module(**kwargs):
    return XLSRHFConformerTCMLitModule(
        optimizer=partial(torch.optim.AdamW, lr=1e-3),
        scheduler=partial(get_cosine_schedule_with_warmup, num_warmup_steps=10, num_training_steps=100),
        args={"conformer": CONFORMER, "frontend": {"config": tiny_w2v_config()}},
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def test_model_step_takes_padded_batch_with_lengths():
    module = make_module(cross_entropy_weight=[0.1, 0.9])
    wav = torch.randn(4, 8000)
    lengths = torch.tensor([8000, 6000, 5000, 3000])
    labels = torch.tensor([1, 0, 1, 0])
    loss, preds, targets = module.model_step((wav, lengths, labels, ["a", "b", "c", "d"]))
    assert torch.isfinite(loss)
    assert preds.shape == (4,)
    assert torch.equal(targets, labels)


def test_cross_entropy_weight_is_honoured():
    module = make_module(cross_entropy_weight=[0.1, 0.9])
    assert module.criterion.weight.tolist() == pytest.approx([0.1, 0.9])
    assert make_module().criterion.weight is None


def test_forward_without_lengths_scores_unpadded_audio():
    module = make_module().eval()
    with torch.no_grad():
        out = module(torch.randn(1, 8000), inference_mode=True)
    assert out.shape == (1, 2)


def test_frontend_gets_scaled_lr_and_scheduler_steps_per_step():
    module = make_module(frontend_lr_scale=0.1)
    conf = module.configure_optimizers()
    groups = conf["optimizer"].param_groups
    assert [g["initial_lr"] for g in groups] == pytest.approx([1e-4, 1e-3])
    n_frontend = sum(p.numel() for p in module.net.front_end.parameters())
    assert sum(p.numel() for p in groups[0]["params"]) == n_frontend
    assert conf["lr_scheduler"]["interval"] == "step"


def test_compile_net_keeps_plain_checkpoint_keys(monkeypatch):
    calls = []

    def fake_compile(model, **kw):
        calls.append(kw)

        def run(*a, **k):
            calls.append("called")
            return model(*a, **k)

        return run

    monkeypatch.setattr(torch, "compile", fake_compile)
    module = make_module(compile_net=True)
    keys_before = set(module.state_dict())
    module.setup("fit")
    assert calls and calls[0].get("dynamic") is True
    module.model_step((torch.randn(2, 8000), torch.tensor([8000, 4000]), torch.tensor([0, 1]), ["a", "b"]))
    assert "called" in calls
    assert set(module.state_dict()) == keys_before  # no "_orig_mod." prefixes


def test_compile_net_off_by_default(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda *a, **k: pytest.fail("compiled without compile_net"))
    module = make_module()
    module.setup("fit")
    module.model_step((torch.randn(2, 8000), torch.tensor([8000, 4000]), torch.tensor([0, 1]), ["a", "b"]))


def test_use_muon_puts_weight_matrices_on_muon_and_keeps_frontend_lr_scale():
    module = make_module(frontend_lr_scale=0.1, use_muon=True)
    conf = module.configure_optimizers()
    opt = conf["optimizer"]
    assert type(opt).__name__ == "MuonAdamW"
    head = {id(p) for p in module.net.backend.fc5.parameters()}
    front = {id(p) for p in module.net.front_end.parameters()}
    for g in opt.param_groups:
        assert all((p.ndim == 2 and id(p) not in head) == g["use_muon"] for p in g["params"])
        is_front = {id(p) in front for p in g["params"]}
        assert len(is_front) == 1
        assert g["initial_lr"] == pytest.approx(1e-4 if is_front.pop() else 1e-3)
    assert sum(len(g["params"]) for g in opt.param_groups) == len(list(module.net.parameters()))
    loss, _, _ = module.model_step((torch.randn(2, 8000), torch.tensor([8000, 4000]), torch.tensor([0, 1]), ["a", "b"]))
    loss.backward()
    opt.step()
    assert all(torch.isfinite(p).all() for p in module.net.parameters())
