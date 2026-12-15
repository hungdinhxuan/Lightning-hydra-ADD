"""HF XLS-R front-end + Conformer-TCM back-end that honours padding masks.

Full-length, dynamically padded batches need every stage to ignore padded
frames: the SSL front-end (via ``attention_mask``), the head-token attention,
the depthwise conv (zero-fill before it), normalisation (per-frame LayerNorm
instead of BatchNorm) and pooling. A padded utterance must score the same as the
same utterance run alone; ``tests/test_xlsr_hf_conformertcm.py`` checks that.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Wav2Vec2Config, Wav2Vec2Model

# Pretraining-time regularisers that hurt fine-tuning here: layerdrop skips
# layers (unused params break plain DDP) and SpecAugment time masking is
# computed with numpy on CPU (breaks torch.compile graphs).
_FINETUNE_OVERRIDES = dict(layerdrop=0.0, mask_time_prob=0.0, mask_feature_prob=0.0)


class HFXLSRFrontend(nn.Module):
    def __init__(
        self,
        pretrained: Optional[str] = "facebook/wav2vec2-xls-r-300m",
        config: Optional[Wav2Vec2Config] = None,
        attn_implementation: str = "sdpa",
        layer_mix: bool = False,
        train_mode: bool = False,
    ) -> None:
        super().__init__()
        self.layer_mix = layer_mix
        if config is not None:
            for key, value in _FINETUNE_OVERRIDES.items():
                setattr(config, key, value)
            self.model = Wav2Vec2Model._from_config(config, attn_implementation=attn_implementation)
        else:
            # use_kernels=False: transformers swaps in HF-hub kernels on a train/eval mode switch (downloaded,
            # fails offline); v6/v7 never switched mode, so they never ran with them either
            self.model = Wav2Vec2Model.from_pretrained(
                pretrained, attn_implementation=attn_implementation, use_kernels=False, **_FINETUNE_OVERRIDES
            )
        if train_mode:
            # from_pretrained returns the encoder in eval mode and Lightning >= 2.2 keeps submodule modes, so
            # v6/v7 fine-tuned XLS-R with its dropouts off; train_mode=true turns them on (v8, 2026-12-08).
            # Default False keeps the v6/v7 recipes reproducible.
            self.model.train()
        if self.model.config.feat_extract_norm != "layer":
            # Group-norm feature extractors (wav2vec2-base) normalise over time,
            # so padding leaks into valid frames and must not be masked this way.
            raise ValueError("HFXLSRFrontend expects a layer-norm feature extractor (XLS-R)")
        self.out_dim = self.model.config.hidden_size
        # CNN-projection output + every transformer layer (25 for XLS-R 300M)
        self.num_layers = self.model.config.num_hidden_layers + 1

    def forward(
        self, wav: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """wav [B, T] (zero-padded), lengths [B] in samples -> feats [B, F, D], frame mask [B, F].
        With layer_mix the feats are [B, L, F, D]: every hidden state, each layer-normalised (the
        pre-LN residual stream grows in scale with depth), for a learned weighted sum downstream."""
        attention_mask = None
        if lengths is not None:
            positions = torch.arange(wav.shape[1], device=wav.device)
            attention_mask = (positions[None, :] < lengths[:, None]).long()
        if self.layer_mix:
            hidden = self.model(wav, attention_mask=attention_mask, output_hidden_states=True).hidden_states
            feats = torch.stack([F.layer_norm(h, h.shape[-1:]) for h in hidden], dim=1)
        else:
            feats = self.model(wav, attention_mask=attention_mask).last_hidden_state
        if attention_mask is None:
            frame_mask = torch.ones((feats.shape[0], feats.shape[-2]), dtype=torch.bool, device=feats.device)
        else:
            frame_mask = self.model._get_feature_vector_attention_mask(feats.shape[-2], attention_mask).bool()
        return feats, frame_mask


def sinusoidal_embedding(n_positions: int, dim: int) -> torch.Tensor:
    position = torch.arange(n_positions, dtype=torch.float32)[:, None]
    i = torch.arange(dim)
    angle = position / torch.pow(10000.0, (2 * (i // 2)).float() / dim)
    pe = torch.where(i % 2 == 0, torch.sin(angle), torch.cos(angle))
    return pe.unsqueeze(0)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    weights = mask.to(x.dtype).unsqueeze(-1)
    return (x * weights).sum(dim) / weights.sum(dim).clamp_min(1.0)


class MaskedHeadTokenAttention(nn.Module):
    """Head-token MHSA (arXiv 2210.05958) as in ``conformer.Attention``, with a key-padding mask."""

    def __init__(self, dim: int, heads: int, dim_head: int, proj_drop: float = 0.0) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim_head * heads * 3, bias=False)
        self.proj = nn.Linear(dim_head * heads, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.act = nn.GELU()
        self.ht_proj = nn.Linear(dim_head, dim, bias=True)
        self.ht_norm = nn.LayerNorm(dim_head)
        self.pos_embed = nn.Parameter(torch.zeros(1, heads, dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        h = self.heads
        # One summary token per head, from the mean over *valid* tokens.
        per_head = x.reshape(B, N, h, C // h)
        ht = _masked_mean(per_head.permute(0, 2, 1, 3), mask[:, None, :], dim=2)  # [B, h, C/h]
        ht = self.ht_proj(ht).reshape(B, h, h, C // h)
        ht = self.act(self.ht_norm(ht)).flatten(2) + self.pos_embed
        x = torch.cat([x, ht], dim=1)

        qkv = self.qkv(x).reshape(B, N + h, 3, h, C // h).permute(2, 0, 3, 1, 4)
        key_mask = torch.cat([mask, mask.new_ones(B, h)], dim=1)[:, None, None, :]
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=key_mask)
        out = self.proj(out.transpose(1, 2).reshape(B, N + h, C))

        cls, patch, ht_out = torch.split(out, [1, N - 1, h], dim=1)
        cls = cls + ht_out.mean(dim=1, keepdim=True) + _masked_mean(patch, mask[:, 1:], dim=1).unsqueeze(1)
        return self.proj_drop(torch.cat([cls, patch], dim=1))


class MaskedConvModule(nn.Module):
    """Conformer conv module; padded frames are zeroed before the depthwise conv and
    BatchNorm is replaced by per-frame LayerNorm so padding never enters statistics."""

    def __init__(self, dim: int, expansion_factor: int = 2, kernel_size: int = 31, dropout: float = 0.0) -> None:
        super().__init__()
        inner = dim * expansion_factor
        self.norm_in = nn.LayerNorm(dim)
        self.pointwise_in = nn.Conv1d(dim, inner * 2, 1)
        pad = kernel_size // 2
        self.pad = (pad, pad - (kernel_size + 1) % 2)
        self.depthwise = nn.Conv1d(inner, inner, kernel_size, groups=inner)
        self.norm_mid = nn.LayerNorm(inner)
        self.pointwise_out = nn.Conv1d(inner, dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        y = self.pointwise_in(self.norm_in(x).transpose(1, 2))
        y = F.glu(y, dim=1)
        y = y.masked_fill(~mask[:, None, :], 0.0)
        y = self.depthwise(F.pad(y, self.pad))
        y = self.norm_mid(y.transpose(1, 2))
        y = self.pointwise_out(F.silu(y).transpose(1, 2))
        return self.dropout(y.transpose(1, 2))


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mult, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MaskedConformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        ff_mult: int = 4,
        conv_expansion_factor: int = 2,
        conv_kernel_size: int = 31,
        ff_dropout: float = 0.0,
        conv_dropout: float = 0.0,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.ff1 = FeedForward(dim, ff_mult, ff_dropout)
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = MaskedHeadTokenAttention(dim, heads, dim // heads, proj_drop=attn_dropout)
        self.conv = MaskedConvModule(dim, conv_expansion_factor, conv_kernel_size, conv_dropout)
        self.ff2 = FeedForward(dim, ff_mult, ff_dropout)
        self.post_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = 0.5 * self.ff1(x) + x
        x = self.attn(self.attn_norm(x), mask) + x
        x = self.conv(x, mask) + x
        x = 0.5 * self.ff2(x) + x
        x = self.post_norm(x)
        return x.masked_fill(~mask[:, :, None], 0.0)  # keep padded positions finite and inert


class MaskedConformerTCM(nn.Module):
    """Mask-aware counterpart of ``xlsr_conformertcm.MyConformer`` (same hyper-parameter names)."""

    def __init__(
        self,
        emb_size: int = 144,
        heads: int = 4,
        ffmult: int = 4,
        exp_fac: int = 2,
        kernel_size: int = 31,
        n_encoders: int = 4,
        pooling: str = "first",
        max_frames: int = 10000,
        **kwargs,
    ) -> None:
        super().__init__()
        if pooling not in {"first", "mean", "max"}:
            raise ValueError(f"unknown pooling '{pooling}'")
        self.pooling = pooling
        self.register_buffer("positional_emb", sinusoidal_embedding(max_frames, emb_size), persistent=False)
        self.blocks = nn.ModuleList(
            MaskedConformerBlock(
                emb_size,
                heads,
                ff_mult=ffmult,
                conv_expansion_factor=exp_fac,
                conv_kernel_size=kernel_size,
                ff_dropout=kwargs.get("ff_dropout", 0.0),
                conv_dropout=kwargs.get("conv_dropout", 0.0),
                attn_dropout=kwargs.get("attn_dropout", 0.0),
            )
            for _ in range(n_encoders)
        )
        self.class_token = nn.Parameter(torch.rand(1, 1, emb_size))
        self.fc5 = nn.Linear(emb_size, 2)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        x = x + self.positional_emb[:, :T]
        x = torch.cat([self.class_token.expand(B, -1, -1), x], dim=1)
        mask = torch.cat([frame_mask.new_ones(B, 1), frame_mask], dim=1)
        x = x.masked_fill(~mask[:, :, None], 0.0)
        for block in self.blocks:
            x = block(x, mask)
        if self.pooling == "first":
            embedding = x[:, 0]
        elif self.pooling == "mean":
            embedding = _masked_mean(x, mask, dim=1)
        else:
            embedding = x.masked_fill(~mask[:, :, None], -math.inf).max(dim=1).values
        return self.fc5(embedding), embedding


class Model(nn.Module):
    def __init__(self, conformer: dict, frontend: Optional[dict] = None) -> None:
        super().__init__()
        self.front_end = HFXLSRFrontend(**(frontend or {}))
        emb_size = conformer.get("emb_size", 144)
        # Learned softmax weights over the XLS-R layers (SUPERB-style). Kept outside front_end so they
        # train at the back-end LR; zeros = uniform mix at step 0.
        self.layer_weights = (nn.Parameter(torch.zeros(self.front_end.num_layers))
                              if self.front_end.layer_mix else None)
        self.LL = nn.Linear(self.front_end.out_dim, emb_size)
        # The fairseq model used BatchNorm2d(1): one scalar mean/var over every
        # value in the batch, padding included. Per-frame LayerNorm is mask-safe.
        self.norm = nn.LayerNorm(emb_size)
        self.backend = MaskedConformerTCM(**conformer)

    def forward(
        self, wav: torch.Tensor, lengths: Optional[torch.Tensor] = None, last_emb: bool = False
    ) -> torch.Tensor:
        if wav.ndim == 3:
            wav = wav.squeeze(-1)
        feats, frame_mask = self.front_end(wav, lengths)
        if self.layer_weights is not None:
            w = torch.softmax(self.layer_weights.float(), dim=0).to(feats.dtype)
            feats = torch.einsum("l,blfd->bfd", w, feats)
        x = F.selu(self.norm(self.LL(feats)))
        logits, embedding = self.backend(x, frame_mask)
        return embedding if last_emb else logits
