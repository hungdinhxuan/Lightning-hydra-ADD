import os

import pytest
import torch
from transformers import Wav2Vec2Config

from src.models.components.xlsr_hf_conformertcm import HFXLSRFrontend, MaskedConformerTCM, Model

CONFORMER = dict(emb_size=16, heads=4, kernel_size=5, n_encoders=2, pooling="first")


def tiny_w2v_config(**overrides):
    cfg = dict(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        conv_dim=(16,) * 7,
        feat_extract_norm="layer",
        do_stable_layer_norm=True,
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=4,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        activation_dropout=0.0,
        feat_proj_dropout=0.0,
        layerdrop=0.0,
        mask_time_prob=0.0,
    )
    cfg.update(overrides)
    return Wav2Vec2Config(**cfg)


def _pad_with_noise(waves):
    T = max(w.numel() for w in waves)
    batch = torch.randn(len(waves), T) * 5.0  # garbage in the padded region
    for i, w in enumerate(waves):
        batch[i, : w.numel()] = w
    return batch, torch.tensor([w.numel() for w in waves])


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def test_frontend_forces_layerdrop_and_time_masking_off():
    fe = HFXLSRFrontend(config=tiny_w2v_config(layerdrop=0.1, mask_time_prob=0.075))
    assert fe.model.config.layerdrop == 0.0
    assert fe.model.config.mask_time_prob == 0.0
    assert not hasattr(fe.model, "masked_spec_embed")  # would be an unused DDP param


def test_frontend_frame_mask_matches_conv_output_lengths():
    fe = HFXLSRFrontend(config=tiny_w2v_config()).eval()
    wav, lengths = _pad_with_noise([torch.randn(16000), torch.randn(7000)])
    feats, mask = fe(wav, lengths)
    expected = fe.model._get_feat_extract_output_lengths(lengths)
    assert mask.sum(dim=1).tolist() == expected.tolist()
    assert feats.shape[:2] == mask.shape


def test_frontend_features_ignore_padding():
    fe = HFXLSRFrontend(config=tiny_w2v_config()).eval()
    a, b = torch.randn(16000), torch.randn(7000)
    wav, lengths = _pad_with_noise([a, b])
    with torch.no_grad():
        feats, mask = fe(wav, lengths)
        alone, _ = fe(b.unsqueeze(0))
    n = int(mask[1].sum())
    torch.testing.assert_close(feats[1, :n], alone[0], atol=1e-4, rtol=1e-4)


def test_backend_logits_ignore_padding():
    backend = MaskedConformerTCM(**CONFORMER).eval()
    a, b = torch.randn(40, 16), torch.randn(25, 16)
    x = torch.randn(2, 40, 16) * 5.0
    x[0], x[1, :25] = a, b
    mask = torch.zeros(2, 40, dtype=torch.bool)
    mask[0], mask[1, :25] = True, True
    with torch.no_grad():
        batched, _ = backend(x, mask)
        alone, _ = backend(b.unsqueeze(0), torch.ones(1, 25, dtype=torch.bool))
    torch.testing.assert_close(batched[1], alone[0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("pooling", ["mean", "max"])
def test_backend_pooling_ignores_padding(pooling):
    backend = MaskedConformerTCM(**{**CONFORMER, "pooling": pooling}).eval()
    b = torch.randn(25, 16)
    x = torch.randn(1, 40, 16) * 50.0
    x[0, :25] = b
    mask = torch.zeros(1, 40, dtype=torch.bool)
    mask[0, :25] = True
    with torch.no_grad():
        batched, _ = backend(x, mask)
        alone, _ = backend(b.unsqueeze(0), torch.ones(1, 25, dtype=torch.bool))
    torch.testing.assert_close(batched, alone, atol=1e-5, rtol=1e-5)


def test_model_logits_ignore_padding():
    model = Model(CONFORMER, frontend={"config": tiny_w2v_config()}).eval()
    a, b = torch.randn(16000), torch.randn(7000)
    wav, lengths = _pad_with_noise([a, b])
    with torch.no_grad():
        batched = model(wav, lengths)
        alone = model(b.unsqueeze(0))
    assert batched.shape == (2, 2)
    torch.testing.assert_close(batched[1], alone[0], atol=1e-4, rtol=1e-4)


def test_model_backward_reaches_frontend_and_backend():
    model = Model(CONFORMER, frontend={"config": tiny_w2v_config()}).train()
    wav, lengths = _pad_with_noise([torch.randn(8000), torch.randn(5000)])
    model(wav, lengths).sum().backward()
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == []  # plain DDP (no find_unused_parameters) needs every param used


XLSR_FAIRSEQ = os.environ.get("XLSR_PRETRAINED_MODEL_PATH", "pretrained/xlsr2_300m.pt")


@pytest.mark.slow
@pytest.mark.skipif(not os.path.exists(XLSR_FAIRSEQ), reason="fairseq XLS-R checkpoint not available")
def test_hf_xlsr_matches_fairseq_xlsr():
    fairseq = pytest.importorskip("fairseq")
    (fs_model,), _, _ = fairseq.checkpoint_utils.load_model_ensemble_and_task([XLSR_FAIRSEQ])
    fs_model.eval()
    hf = HFXLSRFrontend(pretrained="facebook/wav2vec2-xls-r-300m").eval()
    wav = torch.randn(1, 32000) * 0.1
    with torch.no_grad():
        ref = fs_model(wav, mask=False, features_only=True)["x"]
        out, _ = hf(wav)
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)
