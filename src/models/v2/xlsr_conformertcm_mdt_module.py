import torch
from typing import Any, Dict, List, Tuple, Union
from torchmetrics import MeanMetric
from torchmetrics.classification.accuracy import BinaryAccuracy
from src.models.base.mdt_module import MDTLitModule
from src.models.components.xlsr_conformertcm_baseline import Model as XLSRConformerTCM

# Error rate names per validation partition: on a spoof-only partition an error is a missed spoof
# (FNR), on a bona fide partition it is a false alarm (FPR).
PARTITION_METRIC = {
    "novel_spoof": "novel_spoof_fnr",
    "novel_bona": "novel_bona_fpr",
    "replay_spoof": "replay_spoof_fnr",
    "replay_bona": "replay_bona_fpr",
}
# Checkpoint selection and early stopping watch this: half the old-data false alarm rate plus half
# the new-attack miss rate. Selecting on novel val/loss alone is what hid the bona fide regression.
COMPOSITE_TERMS = ("replay_bona_fpr", "novel_spoof_fnr")

class XLSRConformertcmMDTLitModule(MDTLitModule):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        args: Union[Dict[str, Any], None] = None,
        **kwargs,
    ) -> None:
        """Initialize a `MNISTLitModule`.

        :param net: The model to train.
        :param optimizer: The optimizer to use for training.
        :param scheduler: The learning rate scheduler to use for training.
        """
        super().__init__(optimizer, scheduler, args, **kwargs)
        self.net = self.init_model(**kwargs)
        self.init_adapter()
        self.compile_model = kwargs.get("compile_model", False)
        self._is_compiled = False
        self.val_partition_error: Dict[str, MeanMetric] = {}
        # Which partition error rates val/composite averages; a config may widen it to every
        # partition when the novel set carries bona fide too.
        self.composite_terms = tuple(kwargs.get("composite_terms") or COMPOSITE_TERMS)

    def forward(self, x: torch.Tensor, inference_mode=False) -> torch.Tensor:
        return self.net(x)
    
    def init_model(self, **kwargs) -> torch.nn.Module:
        ssl_pretrained_path = kwargs.get("ssl_pretrained_path", None)
        if ssl_pretrained_path is None:
            raise ValueError("ssl_pretrained_path is required for XLSRConformertcmMDTLitModule")
        return XLSRConformerTCM(
            self.args['conformer'], ssl_pretrained_path
        )

    def on_fit_start(self) -> None:
        """Compile after adapters/checkpoint are loaded to avoid key mismatch."""
        if self.compile_model and (not self._is_compiled):
            self.net = torch.compile(self.net)
            self._is_compiled = True

    def _partition_names(self) -> List[str]:
        datamodule = getattr(self.trainer, "datamodule", None)
        return list(getattr(datamodule, "val_partitions", []) or [])

    def validation_step(self, batch, batch_idx: int, dataloader_idx: int = 0) -> None:
        """Validate one partition at a time and keep its error rate separate.

        The datamodule hands over one dataloader per partition, so `dataloader_idx` identifies
        which one this batch came from. Metric names are pinned with `add_dataloader_idx=False`,
        otherwise Lightning would suffix them and the checkpoint monitor would never match.
        """
        loss, preds, targets, loss_detail, view_acc = self.model_step(batch)

        for k, v in view_acc.items():
            self.val_view_acc[k] = self._metric_on_device(self.val_view_acc.get(k, BinaryAccuracy()))
            _preds, _targets = v[0]
            self.val_view_acc[k](_preds, _targets)

        for k, v in loss_detail.items():
            self.val_loss_detail[k] = self._metric_on_device(self.val_loss_detail.get(k, MeanMetric()))
            self.val_loss_detail[k](v)

        # Accumulate across every partition and log once at epoch end. Logging
        # here instead raises "called self.log(val/loss) twice with different
        # arguments": with add_dataloader_idx=False, the same name arriving from
        # three dataloaders is three conflicting calls, not one pooled metric.
        self.val_loss(loss)
        self.val_acc(preds, targets)

        names = self._partition_names()
        if dataloader_idx >= len(names):
            return
        metric_name = PARTITION_METRIC.get(names[dataloader_idx])
        if metric_name is None:
            return
        if metric_name not in self.val_partition_error:
            self.val_partition_error[metric_name] = MeanMetric()
        tracker = self._metric_on_device(self.val_partition_error[metric_name])
        self.val_partition_error[metric_name] = tracker
        # Accumulate only. These trackers live in a plain dict, not as module
        # attributes, so logging the Metric object itself raises: Lightning
        # resolves a logged Metric back to the attribute holding it. Their
        # values are logged from on_validation_epoch_end instead.
        #
        # Weighted by batch size, otherwise the mean is a mean of per-batch means
        # and the last, partial batch counts as much as a full one. novel_spoof is
        # 970 trials, so at batch 32 that last batch of 2 would carry 16x its share
        # of the rate the checkpoint monitor selects on.
        errors = (preds != targets).float()
        tracker.update(errors.mean(), weight=errors.numel())

    def on_validation_epoch_end(self) -> None:
        super().on_validation_epoch_end()
        # Pooled over all partitions. The checkpoint monitor reads val/loss, so
        # it has to be logged every validation event, not only at the end.
        self.log("val/loss", self.val_loss.compute(), prog_bar=True, sync_dist=True)
        self.log("val/acc", self.val_acc.compute(), prog_bar=True, sync_dist=True)
        for name, tracker in self.val_partition_error.items():
            self.log(f"val/{name}", tracker.compute(), prog_bar=True, sync_dist=True)
        available = [
            self.val_partition_error[term].compute()
            for term in getattr(self, "composite_terms", COMPOSITE_TERMS)
            if term in self.val_partition_error
        ]
        if available:
            self.log("val/composite", torch.stack(available).mean(), prog_bar=True, sync_dist=True)
        # Without this the means run across every validation event of the run,
        # so later checks drift toward the first one and the monitor goes flat.
        # Lightning used to reset these for us, back when they were handed to
        # self.log as Metric objects rather than as values.
        for tracker in self.val_partition_error.values():
            tracker.reset()
        self.val_loss.reset()
        self.val_acc.reset()
