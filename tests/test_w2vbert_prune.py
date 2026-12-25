import copy
from functools import partial

import pytest
import torch
from transformers import Wav2Vec2BertConfig, get_cosine_schedule_with_warmup

from src.models.components.w2vbert_mhasp import Model
from src.models.components import w2vbert_prune
from src.models.components.w2vbert_prune import fit_shapes, shrink
from src.models.w2vbert_mhasp_kd_module import W2VBertMHASPKDLitModule, W2VBertMHASPPruneLitModule

CFG = Wav2Vec2BertConfig(hidden_size=32, num_hidden_layers=3, num_attention_heads=4, intermediate_size=64,
                         feature_projection_input_dim=160, conv_depthwise_kernel_size=7,
                         hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0,
                         feat_proj_dropout=0.0, conformer_conv_dropout=0.0)
WAV, LEN = torch.randn(4, 16000) * 0.05, torch.tensor([16000, 12000, 9000, 5000])
BATCH = (WAV, LEN, torch.tensor([1, 0, 1, 0]), list("abcd"))


def make(cls=W2VBertMHASPPruneLitModule, **kw):
    m = cls(optimizer=partial(torch.optim.AdamW, lr=1e-3, weight_decay=0.01),
            scheduler=partial(get_cosine_schedule_with_warmup, num_warmup_steps=1, num_training_steps=4000),
            args={"frontend": {"config": CFG, "num_layers": kw.pop("num_layers", 2)}, "head": {"dropout": 0.0}},
            loss_normalization="utterance", loss_utterance_norm=4, prune_steps=200, prune_every=50, **kw)
    m.log_dict = lambda d: None
    return m


def total(net):
    return sum(p.numel() for p in net.parameters())


@pytest.fixture(autouse=True)
def _seed(monkeypatch):
    torch.manual_seed(0)
    monkeypatch.setattr(w2vbert_prune, "FLOOR", {"ffn1": 4, "ffn2": 4, "heads": 1, "conv": 3})


@pytest.fixture
def pruned():
    m = make(target_params=1)
    m.model_step(BATCH)[0].backward()
    m.gates.draw()  # collects the scores
    m.gates.prune_to(0.4 * m.gates.open_params())
    return m.eval()


def rebuilt(m):
    sd = shrink(m.net.state_dict(), m.gates)
    net = Model({"dropout": 0.0}, frontend={"config": CFG, "num_layers": 2})
    fit_shapes(net, sd)
    net.load_state_dict(sd, strict=True)
    return net.eval(), sd


def test_shrunk_model_equals_gated_model(pruned):
    net, _ = rebuilt(pruned)
    with torch.no_grad():
        for args in ((WAV, LEN), (WAV[:1],)):
            assert torch.allclose(net(*args), pruned.net(*args), atol=1e-5)


def test_unit_costs_match_the_real_parameter_count(pruned):
    net, _ = rebuilt(pruned)
    assert total(net) == pruned.fixed_params + pruned.gates.open_params()
    assert 0.35 * pruned.gates.open_params() < 0.4 * (total(pruned.net) - pruned.fixed_params) and total(net) < total(pruned.net)


def test_floor_is_kept_and_least_important_units_go_first():
    m = make(target_params=1)
    for g in range(len(m.gates.info)):
        m.gates.score(g).copy_(torch.arange(len(m.gates.score(g))).float() + 1)
    m.gates.prune_to(0)
    for g, (_, name, n, _, _) in enumerate(m.gates.info):
        keep = w2vbert_prune.FLOOR[name]
        assert m.gates.mask(g).tolist() == [0.0] * (n - keep) + [1.0] * keep


def test_schedule_ends_at_the_target_size(monkeypatch):
    m = make(target_params=0, layer_weight=1.0, num_layers=3)  # as deep as the teacher
    m.kwargs["target_params"] = goal = m.fixed_params + 0.3 * m.gates.open_params()
    sizes = []
    for step in range(0, 251, 50):
        monkeypatch.setattr(type(m), "global_step", property(lambda _, s=step: s))
        m.model_step(BATCH)[0].backward()
        sizes.append(m.gates.open_params() + m.fixed_params)
    assert sizes == sorted(sizes, reverse=True) and sizes[0] == m.full_params
    assert goal - 1100 < sizes[-1] <= goal and sizes[-1] == sizes[-2]  # one head = 1048 parameters


def test_second_stage_starts_from_the_shrunk_checkpoint(pruned, tmp_path):
    net, sd = rebuilt(pruned)
    torch.save({"state_dict": {f"net.{k}": v for k, v in sd.items()}}, tmp_path / "s.ckpt")
    m = make(W2VBertMHASPKDLitModule, student_ckpt=str(tmp_path / "s.ckpt")).eval()
    with torch.no_grad():
        assert torch.allclose(m.net(WAV, LEN), net(WAV, LEN))
    assert m.model_step(BATCH)[0].requires_grad


def test_fit_shapes_accepts_a_narrower_head(pruned):
    _, sd = rebuilt(pruned)
    dims = [64, 16, 12, 8, 2]
    for (i, o), k in zip(zip(dims, dims[1:]), ("proj.0", "proj.3", "cls.2", "cls.4")):
        sd[f"{k}.weight"], sd[f"{k}.bias"] = torch.randn(o, i), torch.randn(o)
    net = Model({"dropout": 0.0}, frontend={"config": CFG, "num_layers": 2})
    fit_shapes(net, sd)
    net.load_state_dict(sd, strict=True)
    assert net(WAV, LEN).shape == (4, 2)
