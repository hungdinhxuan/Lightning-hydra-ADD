"""w2v-BERT 2.0 front-end + multi-head attentive statistics pooling (MHASP) back-end, padding-mask aware.

Follows the Teffic-Audio design (arXiv 2607.28351): w2v-BERT 2.0 encoder -> MHASP (4 heads, weighted mean
and std) -> MLP 2048->1536->1024 -> MLP 1024->512 -> logits. Two output logits (col 0 spoof, col 1 bona
fide) keep the contract of the other dec2026 models, the scorer and the TRT engines.

The SeamlessM4T feature extractor (Kaldi fbank, 80 mel bins, per-utterance per-bin CMVN, frame stacking x2)
is numpy and per-utterance; ``KaldiFbank`` re-implements it in torch on the padded batch so features are
computed on GPU, honour the padding mask, and export with the rest of the graph.
"""

import copy
import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2BertConfig, Wav2Vec2BertModel

# pre-training regularisers that must be off for fine-tuning (as _FINETUNE_OVERRIDES in xlsr_hf_conformertcm)
_FINETUNE_OVERRIDES = dict(layerdrop=0.0, mask_time_prob=0.0, mask_feature_prob=0.0)


def _kaldi_mel_filters(sample_rate: int = 16000, n_mels: int = 80) -> np.ndarray:
    from transformers.audio_utils import mel_filter_bank

    return mel_filter_bank(num_frequency_bins=257, num_mel_filters=n_mels, min_frequency=20,
                           max_frequency=sample_rate // 2, sampling_rate=sample_rate, norm=None,
                           mel_scale="kaldi", triangularize_in_mel_space=True)  # [257, n_mels]


class KaldiFbank(nn.Module):
    """Torch port of ``SeamlessM4TFeatureExtractor``: wav [B,T] (+ lengths) -> features [B,F,160], mask [B,F].

    Per frame (400 samples, hop 160, no centering): x*32768, DC removal, pre-emphasis 0.97 (first sample
    scaled by 0.03), Povey window, |rfft_512|^2, Kaldi mel (80), log(max(., 1.1920929e-7)). Per utterance:
    per-bin mean / unbiased-std normalisation over the valid frames, padded frames set to 1.0 (the
    extractor's padding value), frame axis padded to a multiple of 2, frames stacked in pairs; a stacked
    frame is valid when its second frame is (an odd last frame is therefore masked, as in the extractor).
    """

    def __init__(self, sample_rate: int = 16000, n_mels: int = 80, stride: int = 2, padding_value: float = 1.0):
        super().__init__()
        self.frame, self.hop, self.n_fft, self.stride, self.padding_value = 400, 160, 512, stride, padding_value
        self.register_buffer("mel", torch.from_numpy(_kaldi_mel_filters(sample_rate, n_mels)).float(), persistent=False)
        # Everything before |.|^2 is linear in the 400 frame samples (DC removal, pre-emphasis, Povey window,
        # 512-point real DFT), so it folds into one strided conv1d with 2*257 filters (real, imag): exact,
        # cheap, and exports to ONNX/TensorRT as a plain Conv (no unfold / DFT ops).
        n = self.frame
        dc = np.eye(n) - np.full((n, n), 1.0 / n)
        pre = np.eye(n); pre[np.arange(1, n), np.arange(n - 1)] = -0.97; pre[0, 0] = 1 - 0.97
        win = np.diag(np.power(np.hanning(n), 0.85))
        k = np.arange(self.n_fft // 2 + 1)[:, None] * np.arange(n)[None, :] * 2 * np.pi / self.n_fft
        lin = win @ pre @ dc  # [400, 400], frame -> windowed frame
        kernel = np.concatenate([np.cos(k) @ lin, -np.sin(k) @ lin], axis=0)  # [514, 400]
        self.register_buffer("kernel", torch.from_numpy(kernel).float().unsqueeze(1), persistent=False)

    def num_frames(self, lengths: torch.Tensor) -> torch.Tensor:
        return torch.clamp(torch.div(lengths - self.frame, self.hop, rounding_mode="floor") + 1, min=0)

    def forward(self, wav: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        ri = F.conv1d(wav.float().unsqueeze(1) * 32768.0, self.kernel, stride=self.hop)  # [B, 514, F]
        re, im = ri.split(self.n_fft // 2 + 1, dim=1)
        spec = (re.pow(2) + im.pow(2)).transpose(1, 2)  # [B, F, 257]
        feats = torch.log(torch.clamp(spec @ self.mel, min=1.192092955078125e-07))  # [B, F, 80]

        n = feats.shape[1]
        if lengths is None:
            valid = torch.ones(feats.shape[:2], dtype=torch.bool, device=feats.device)
        else:
            valid = torch.arange(n, device=feats.device)[None, :] < self.num_frames(lengths)[:, None]
        w = valid.unsqueeze(-1).to(feats.dtype)
        count = w.sum(dim=1, keepdim=True)
        mean = (feats * w).sum(dim=1, keepdim=True) / count.clamp(min=1)
        var = ((feats - mean).pow(2) * w).sum(dim=1, keepdim=True) / (count - 1).clamp(min=1)
        feats = (feats - mean) / torch.sqrt(var + 1e-7)
        feats = torch.where(valid.unsqueeze(-1), feats, torch.full_like(feats, self.padding_value))

        # the extractor pads the frame axis to a multiple of the stride (pad_to_multiple_of=2) with the
        # padding value; a stacked frame whose second half is padding is masked out
        # unconditional (rem may be 0): a python `if` would be frozen into the traced ONNX graph
        rem = (-n) % self.stride
        feats = F.pad(feats, (0, 0, 0, rem), value=self.padding_value)
        valid = F.pad(valid, (0, rem), value=False)
        n2 = n + rem
        feats = feats.reshape(feats.shape[0], n2 // self.stride, feats.shape[-1] * self.stride)
        mask = valid[:, self.stride - 1 :: self.stride]
        return feats, mask


class MHASP(nn.Module):
    """Masked multi-head attentive statistics pooling: the channels are split into ``heads`` groups, each
    with its own attention over time; per-head weighted mean and std are concatenated -> [B, 2*dim]."""

    def __init__(self, dim: int = 1024, heads: int = 4, hidden: int = 128) -> None:
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.attn = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, heads))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        logits = self.attn(x).float().masked_fill(~mask.unsqueeze(-1), -1e9)  # [B, T, H]
        w = torch.softmax(logits, dim=1).to(x.dtype)  # [B, T, H]
        xh = x.view(B, T, self.heads, D // self.heads)
        mean = torch.einsum("bth,bthd->bhd", w, xh)
        var = torch.einsum("bth,bthd->bhd", w, xh.pow(2)) - mean.pow(2)
        std = torch.sqrt(var.float().clamp(min=1e-6)).to(x.dtype)
        return torch.cat([mean.reshape(B, D), std.reshape(B, D)], dim=-1)


class Model(nn.Module):
    """wav [B,T] (zero-padded) + lengths [B] -> logits [B,2] (spoof, bona fide)."""

    def __init__(self, head: Optional[dict] = None, frontend: Optional[dict] = None) -> None:
        super().__init__()
        frontend, head = dict(frontend or {}), dict(head or {})
        pretrained = frontend.pop("pretrained", "facebook/w2v-bert-2.0")
        config = frontend.pop("config", None)
        self.layer_mix = frontend.pop("layer_mix", True)
        attn = frontend.pop("attn_implementation", "sdpa")
        grad_ckpt = frontend.pop("gradient_checkpointing", False)
        keep = frontend.pop("num_layers", None)  # keep only the first N conformer blocks (depth-cut student)
        if frontend:
            raise ValueError(f"unknown frontend args {sorted(frontend)}")
        if config is not None:
            config = copy.deepcopy(config)  # num_layers below must not leak into a config shared with a teacher
            for k, v in _FINETUNE_OVERRIDES.items():
                setattr(config, k, v)
            self.encoder = Wav2Vec2BertModel._from_config(config, attn_implementation=attn)
        else:
            self.encoder = Wav2Vec2BertModel.from_pretrained(pretrained, attn_implementation=attn, **_FINETUNE_OVERRIDES)
        if keep is not None:
            self.encoder.encoder.layers = self.encoder.encoder.layers[:keep]
            self.encoder.config.num_hidden_layers = keep
        # from_pretrained returns the encoder in eval mode and Lightning >= 2.2 keeps submodule modes, so
        # without this the encoder trains with dropout off and HF gradient checkpointing (needs .training) off
        self.encoder.train()
        if grad_ckpt:  # 240 audio-s/GPU batches OOM on a 32 GB 5090 without it (step-0 benchmark)
            self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.fbank = KaldiFbank()
        dim = self.encoder.config.hidden_size
        num_layers = self.encoder.config.num_hidden_layers + 1
        self.layer_weights = nn.Parameter(torch.zeros(num_layers)) if self.layer_mix else None
        heads = head.get("pool_heads", 4)
        drop = head.get("dropout", 0.1)
        self.pool = MHASP(dim, heads, head.get("pool_hidden", 128))
        self.proj = nn.Sequential(nn.Linear(2 * dim, 1536), nn.GELU(), nn.Dropout(drop), nn.Linear(1536, 1024))
        self.cls = nn.Sequential(nn.GELU(), nn.Dropout(drop), nn.Linear(1024, 512), nn.GELU(), nn.Linear(512, 2))

    def frames(self, wav: torch.Tensor, lengths: Optional[torch.Tensor] = None, states: bool = False):
        """Layer-mixed encoder frames [B, F, D] (what the pooling sees) and their validity mask [B, F].

        ``states`` adds the normalised hidden states [L+1, B, F, D] that are mixed.
        """
        if wav.ndim == 3:
            wav = wav.squeeze(-1)
        with torch.autocast(device_type=wav.device.type, enabled=False):
            feats, mask = self.fbank(wav, lengths)
        # unpadded input (single-file inference, ONNX/TRT export): no mask, so the graph stays mask-free
        attn = None if lengths is None else mask.long()
        out = self.encoder(input_features=feats.to(self.encoder.dtype), attention_mask=attn,
                           output_hidden_states=self.layer_mix)
        if self.layer_mix:
            d = self.encoder.config.hidden_size  # python int: a traced h.shape[-1] breaks ONNX export
            hs = torch.stack([F.layer_norm(h, (d,)) for h in out.hidden_states], dim=0)
            w = torch.softmax(self.layer_weights.float(), dim=0).to(hs.dtype)
            x = torch.einsum("l,lbtd->btd", w, hs)
        else:
            x = out.last_hidden_state
        return (x, mask, hs) if states else (x, mask)

    def embed(self, wav: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.proj(self.pool(*self.frames(wav, lengths)))

    def forward(self, wav: torch.Tensor, lengths: Optional[torch.Tensor] = None, last_emb: bool = False) -> torch.Tensor:
        emb = self.embed(wav, lengths)
        return emb if last_emb else self.cls(emb)
