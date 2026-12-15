"""LightningModule for HF XLS-R + mask-aware Conformer-TCM on full-length padded batches.

Train/val batches come from ``src.data.bucket_datamodule`` as
``(wav [B, T], lengths [B], labels [B], keys)``. Test batches stay
``(wav [1, T], keys)`` (unpadded, batch size 1) so the inherited score export
works unchanged.
"""

from typing import Any, Dict, List, Union

import numpy as np
import torch
import torch.nn.functional as F

from src.models.base.normal_module import NormalLitModule
from src.models.components.muon import MuonAdamW
from src.models.components.xlsr_hf_conformertcm import Model
from src.utils.eer import macro_eer


def gather_records(records: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Concatenate every rank's validation records (uneven sizes are fine)."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return records
    parts: List[Dict[str, np.ndarray]] = [None] * torch.distributed.get_world_size()  # type: ignore[list-item]
    torch.distributed.all_gather_object(parts, records)
    return {k: np.concatenate([p[k] for p in parts]) for k in records}


def summarize_validation(records: Dict[str, np.ndarray], min_cell: int = 50) -> Dict[str, float]:
    """Sample-weighted loss/accuracy plus pooled, macro and per-(corpus, label) EER."""
    score, label = records["score"], records["label"]
    out = macro_eer(score, label, records["corpus"], min_cell=min_cell)
    correct = (score > 0) == (label == 1)
    out.update(
        loss=float(records["loss"].mean()),
        acc=float(correct.mean()),
        bona_acc=float(correct[label == 1].mean()) if (label == 1).any() else float("nan"),
        spoof_acc=float(correct[label == 0].mean()) if (label == 0).any() else float("nan"),
        n_samples=float(len(label)),
        n_duplicate_keys=float(len(records["key"]) - len(np.unique(records["key"]))),
    )
    return out


class XLSRHFConformerTCMLitModule(NormalLitModule):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        args: Union[Dict[str, Any], None] = None,
        **kwargs,
    ) -> None:
        super().__init__(optimizer, scheduler, args, **kwargs)
        self.init_adapter()

    def init_model(self, **kwargs) -> torch.nn.Module:
        return Model(self.args["conformer"], frontend=self.args.get("frontend"))

    def init_criteria(self, **kwargs) -> torch.nn.Module:
        weight = kwargs.get("cross_entropy_weight", None)
        weight = torch.tensor(list(weight), dtype=torch.float32) if weight is not None else None
        self.criterion = torch.nn.CrossEntropyLoss(weight=weight)
        return self.criterion

    def forward(self, x: torch.Tensor, lengths: torch.Tensor = None, inference_mode: bool = False) -> torch.Tensor:
        return self.net(x, lengths)

    def setup(self, stage: str) -> None:
        super().setup(stage)
        # torch.compile view of self.net (+~23% step throughput, less activation memory on
        # bucketed batches). Kept out of the module tree so checkpoints keep plain keys.
        if stage == "fit" and self.kwargs.get("compile_net", False):
            import torch._inductor.config as inductor_config

            # torch 2.8: the coalescing-tiling pass asserts (AssertionError: -1 in
            # tiling_utils.extract_normalized_read_writes) on our dynamic-shape graphs under DDP.
            inductor_config.triton.coalesce_tiling_analysis = False
            object.__setattr__(self, "_net_compiled", torch.compile(self.net, dynamic=True))

    def _logits(self, wav: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        net = self.__dict__.get("_net_compiled")
        return (net if net is not None else self.net)(wav, lengths)

    def model_step(self, batch):
        wav, lengths, targets = batch[0], batch[1], batch[2]
        logits = self._logits(wav, lengths)
        return self._loss(logits, targets), torch.argmax(logits, dim=1), targets

    def _loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Cross-entropy, normalised per ``loss_normalization``.

        ``batch_mean``: mean over this rank's batch; DDP then averages ranks. Batches hold a fixed
        number of audio-seconds, so a batch of short utterances has many more samples than one
        of long utterances, and each utterance's weight is ~1 / (world * its batch size), i.e.
        proportional to its bucket's duration.
        ``utterance``: sum over the batch divided by a constant ``loss_utterance_norm`` (expected
        utterances per rank per step). After DDP's rank average every utterance in the run has
        the same weight 1 / (world * norm): plain utterance-level ERM, whatever its duration,
        bucket or rank. The constant only sets the gradient scale.
        """
        weight = self.criterion.weight
        per_utt = F.cross_entropy(logits, targets, weight=weight, reduction="none")
        if self.kwargs.get("loss_normalization", "batch_mean") == "utterance":
            mean_weight = weight.mean() if weight is not None else 1.0
            return per_utt.sum() / (float(self.kwargs["loss_utterance_norm"]) * mean_weight)
        return self.criterion(logits, targets)

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None) -> None:
        """Clip without Lightning's fused-optimizer guard when there is no GradScaler.

        Lightning's AMP plugin refuses to clip for optimizers that unscale gradients inside
        step() (fused AdamW), because under fp16 the gradients would still be loss-scaled when
        clipped. bf16-mixed has no scaler, so the gradients are true gradients and clipping them
        here is exact; fp16 keeps Lightning's path (and its error).
        """
        if gradient_clip_val and getattr(self.trainer.precision_plugin, "scaler", None) is None:
            params = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
            if gradient_clip_algorithm in (None, "norm"):
                torch.nn.utils.clip_grad_norm_(params, gradient_clip_val)
            else:
                torch.nn.utils.clip_grad_value_(params, gradient_clip_val)
            return
        super().configure_gradient_clipping(optimizer, gradient_clip_val, gradient_clip_algorithm)

    # ---- validation: per-sample records -> macro EER (model selection) -------------------
    # `val_kind` is "fast" (fixed dev subset, monitoring: logged as val_fast/*) or "full"
    # (whole dev set: val/*, drives checkpointing / early stopping); set by ValidationSchedule.
    # src/train.py sets "avg" to score the averaged checkpoint on the full dev set.
    val_kind = "full"

    def on_validation_epoch_start(self) -> None:
        self._val_records: Dict[str, list] = {"score": [], "label": [], "loss": [], "corpus": [], "key": []}

    def validation_step(self, batch, batch_idx: int) -> None:
        wav, lengths, targets, keys = batch[0], batch[1], batch[2], batch[3]
        meta = batch[4] if len(batch) > 4 else {}
        # Eager on purpose: the compiled graph would recompile for no-grad mode and again for the
        # size-1 remainder batches validation produces (dynamo specialises batch sizes 0/1). Each
        # compile takes 1-3 min on whichever rank hits it first while the other rank waits at the
        # next collective (measured on aisrc7). Training batches are always even, so never size 1.
        logits = self.net(wav, lengths).float()
        rec = self._val_records
        rec["score"].append((logits[:, 1] - logits[:, 0]).cpu().numpy())
        rec["loss"].append(F.cross_entropy(logits, targets, reduction="none").cpu().numpy())
        rec["label"].append(targets.cpu().numpy())
        rec["corpus"].append(np.asarray(meta.get("corpus", ["unknown"] * len(keys)), dtype=object))
        rec["key"].append(np.asarray(keys, dtype=object))

    def on_validation_epoch_end(self) -> None:
        if self.trainer.sanity_checking:
            return
        local = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in self._val_records.items()}
        summary = summarize_validation(gather_records(local), int(self.kwargs.get("eer_min_cell", 50)))
        # "full" -> val/*, "fast" -> val_fast/*, anything else (e.g. "avg", the averaged
        # checkpoint scored after training) -> val_<kind>/*, so no run mixes into another's keys
        prefix = {"full": "val", "fast": "val_fast"}.get(self.val_kind, f"val_{self.val_kind}")
        if summary["n_cells"] == 0 and self.trainer.is_global_zero:
            from lightning.pytorch.utilities import rank_zero_warn

            rank_zero_warn(f"{prefix}: no (corpus, label) cell has eer_min_cell samples, macro EER is NaN; "
                           "build the subset with --per-cell >= model.eer_min_cell")
        # every rank holds the same gathered records and values, so no further reduction
        for name, value in summary.items():
            self.log(f"{prefix}/{name}", value, sync_dist=False, prog_bar=name == "macro_eer")

    def configure_optimizers(self) -> Dict[str, Any]:
        lr_scale = float(self.kwargs.get("frontend_lr_scale", 1.0))
        use_muon = bool(self.kwargs.get("use_muon", False))
        # (is_frontend, is_muon) -> params. Muon takes 2-D weight matrices except the
        # classifier head; biases, norms, convs and tokens stay on AdamW.
        groups = {(True, True): [], (True, False): [], (False, True): [], (False, False): []}
        for name, param in self.net.named_parameters():
            if param.requires_grad:
                muon = use_muon and param.ndim == 2 and not name.startswith("backend.fc5.")
                groups[("front_end." in name, muon)].append(param)
        keys = [k for k, ps in groups.items() if ps]
        if use_muon:
            # Muon updates are RMS-matched to AdamW, so the configured lr / weight decay carry over.
            kw = {k: v for k, v in self.hparams.optimizer.keywords.items()
                  if k in ("lr", "weight_decay", "betas", "eps")}
            optimizer = MuonAdamW([{"params": groups[k], "use_muon": k[1]} for k in keys], **kw)
        else:
            optimizer = self.hparams.optimizer(params=[{"params": groups[k]} for k in keys])
        for group, (is_frontend, _) in zip(optimizer.param_groups, keys):
            if is_frontend:
                group["lr"] *= lr_scale
        if self.hparams.scheduler is None:
            return {"optimizer": optimizer}
        # Training is sized in global steps (infinite data stream), so the
        # schedule must advance per optimizer step, not per (virtual) epoch.
        scheduler = self.hparams.scheduler(optimizer=optimizer)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
