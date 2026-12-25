from functools import partial

import pytest
import torch
from transformers import Wav2Vec2BertConfig, get_cosine_schedule_with_warmup

from src.models.w2vbert_mhasp_kd_module import W2VBertMHASPKDLitModule


def make(num_layers=2, **kw):
    cfg = Wav2Vec2BertConfig(hidden_size=32, num_hidden_layers=4, num_attention_heads=4, intermediate_size=64,
                             feature_projection_input_dim=160, conv_depthwise_kernel_size=7,
                             hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0,
                             feat_proj_dropout=0.0, conformer_conv_dropout=0.0)
    m = W2VBertMHASPKDLitModule(
        optimizer=partial(torch.optim.AdamW, lr=1e-3),
        scheduler=partial(get_cosine_schedule_with_warmup, num_warmup_steps=1, num_training_steps=100),
        args={"frontend": {"config": cfg, "num_layers": num_layers}, "head": {"dropout": 0.0}},
        loss_normalization="utterance", loss_utterance_norm=4, **kw)
    m.log_dict = lambda d: m.__dict__.setdefault("logged", {}).update({k: float(v) for k, v in d.items()})
    return m


BATCH = (torch.randn(4, 16000) * 0.05, torch.tensor([16000, 12000, 9000, 5000]), torch.tensor([1, 0, 1, 0]), list("abcd"))


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def test_student_copies_first_blocks_and_teacher_stays_out_of_checkpoint():
    m = make()
    s, t = m.net.state_dict(), m.teacher.state_dict()
    assert len(m.net.encoder.encoder.layers) == 2 and len(m.teacher.encoder.encoder.layers) == 4
    assert m.net.layer_weights.shape == (3,) and m.teacher.layer_weights.shape == (5,)
    assert all(torch.equal(v, t[k]) for k, v in s.items() if k != "layer_weights")
    assert not any("teacher" in k for k in m.state_dict())
    ids = {id(p) for p in m.teacher.parameters()}
    assert not any(id(p) in ids for g in m.configure_optimizers()["optimizer"].param_groups for p in g["params"])


def test_full_depth_student_matches_teacher_so_distillation_terms_vanish():
    m = make(num_layers=4)
    m.model_step(BATCH)
    assert m.logged["train/kd"] == pytest.approx(0, abs=1e-5)
    assert m.logged["train/feat"] == pytest.approx(0, abs=1e-5)


def test_training_reduces_distillation_loss_and_leaves_teacher_fixed():
    m = make()
    before = {k: v.clone() for k, v in m.teacher.state_dict().items()}
    opt = torch.optim.AdamW(m.net.parameters(), lr=1e-3)
    seen = []
    for _ in range(30):
        loss, _, _ = m.model_step(BATCH)
        opt.zero_grad(); loss.backward(); opt.step(); seen.append(m.logged["train/feat"])
    assert seen[-1] < 0.7 * seen[0]
    assert all(torch.equal(v, before[k]) for k, v in m.teacher.state_dict().items())


def test_padding_does_not_change_the_loss():
    m = make()
    a = m.model_step(BATCH)[0]
    b = m.model_step((torch.nn.functional.pad(BATCH[0], (0, 8000)), *BATCH[1:]))[0]
    assert a.item() == pytest.approx(b.item(), abs=1e-3)
