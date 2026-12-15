"""LightningModule for w2v-BERT 2.0 + MHASP (v8). Same training / validation / optimiser logic as the
HF XLS-R module; only the network and the front-end parameter prefix differ."""

from typing import Any, Dict

import torch

from src.models.components.w2vbert_mhasp import Model
from src.models.xlsr_hf_conformertcm_module import XLSRHFConformerTCMLitModule


class W2VBertMHASPLitModule(XLSRHFConformerTCMLitModule):
    frontend_prefix = "encoder."

    def init_model(self, **kwargs) -> torch.nn.Module:
        return Model(self.args.get("head"), frontend=self.args.get("frontend"))

    def configure_optimizers(self) -> Dict[str, Any]:
        lr_scale = float(self.kwargs.get("frontend_lr_scale", 1.0))
        front, back = [], []
        for name, p in self.net.named_parameters():
            if p.requires_grad:
                (front if name.startswith(self.frontend_prefix) else back).append(p)
        optimizer = self.hparams.optimizer(params=[{"params": front}, {"params": back}])
        optimizer.param_groups[0]["lr"] *= lr_scale
        if self.hparams.scheduler is None:
            return {"optimizer": optimizer}
        scheduler = self.hparams.scheduler(optimizer=optimizer)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
