"""Callbacks for step-based large-scale training (Dec 2026 stack).

* ``ValidationSchedule``: validation runs every ``fast_every`` optimizer steps
  (``trainer.val_check_interval``). Every ``full_every`` steps, and at
  ``max_steps``, it is a *full* run over the whole dev set; otherwise a *fast* run
  over a fixed stratified dev subset, for monitoring only.
* ``FullValidationCheckpoint`` / ``FullValidationEarlyStopping``: act on full runs
  only, so fast-run metrics can never select a checkpoint or stop training.
  Early stopping also honours ``min_steps``: patience keeps counting, but a
  patience stop is held back until the training budget floor is reached.
* ``TrainingTelemetry``: throughput, data-loading wait, padding, gradient norm,
  GPU utilisation/memory, corpus / augmentation / crop mix, torch.compile graphs.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter, defaultdict
from typing import Any, Dict, Optional, Tuple

import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.utilities import rank_zero_info, rank_zero_warn


def _val_kind(pl_module) -> str:
    return getattr(pl_module, "val_kind", "full")


class ValidationSchedule(Callback):
    def __init__(self, fast_every: int = 5000, full_every: int = 20000) -> None:
        if full_every % fast_every:
            raise ValueError(f"full_every={full_every} must be a multiple of fast_every={fast_every}")
        self.fast_every, self.full_every = int(fast_every), int(full_every)

    def kind_at(self, step: int, max_steps: int) -> str:
        return "full" if step % self.full_every == 0 or (max_steps > 0 and step >= max_steps) else "fast"

    def setup(self, trainer, pl_module, stage: str) -> None:
        if stage != "fit":
            return
        problems = []
        if trainer.check_val_every_n_epoch is not None:
            problems.append("trainer.check_val_every_n_epoch must be null (validation counted in global steps)")
        # Lightning counts val_check_interval in micro-batches; fast_every is in optimizer steps
        acc = trainer.accumulate_grad_batches
        if trainer.val_check_interval != self.fast_every * acc:
            problems.append(f"trainer.val_check_interval={trainer.val_check_interval} != fast_every*accumulate_grad_batches="
                            f"{self.fast_every * acc}")
        if trainer.max_steps > 0 and trainer.max_steps % self.fast_every:
            problems.append(f"trainer.max_steps={trainer.max_steps} is not a multiple of fast_every, so the "
                            "final step would not be validated")
        dm = trainer.datamodule
        if dm is None or getattr(dm.hparams, "fast_val_shards", None) is None:
            problems.append("datamodule needs fast_val_shards (the fixed stratified dev subset)")
        if problems:
            raise ValueError("ValidationSchedule: " + "; ".join(problems))
        self._set(trainer, pl_module, "fast")  # sanity check runs on the small subset

    def _set(self, trainer, pl_module, kind: str) -> None:
        trainer.datamodule.val_mode = kind
        pl_module.val_kind = kind

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        # runs before the evaluation loop calls iter() on the val loader for this step
        self._set(trainer, pl_module, self.kind_at(trainer.global_step, trainer.max_steps))


class FullValidationCheckpoint(ModelCheckpoint):
    def on_validation_end(self, trainer, pl_module) -> None:
        if _val_kind(pl_module) == "full":
            super().on_validation_end(trainer, pl_module)


class RecoveryCheckpoint(ModelCheckpoint):
    """``every_n_train_steps`` checkpoint written *after* that step's validation, if one runs.

    ModelCheckpoint saves step checkpoints in ``on_train_batch_end``, which precedes the
    validation Lightning runs at the same step. Recovery steps (every 5k) coincide with every
    full validation (every 20k), so the recovery checkpoint missed that validation: resuming from
    it restored best-checkpoint and early-stopping state without the latest full result, and the
    validation is not re-run (measured: pilot resumed at step 1500 with ``best_k_models == []``).
    Deferring uses ModelCheckpoint's own deferred-save path in ``on_validation_end``.
    """

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        every, interval = self._every_n_train_steps, trainer.val_check_batch
        if (every > 0 and trainer.global_step % every == 0 and isinstance(interval, int) and interval > 0
                and trainer.global_step % interval == 0 and trainer.limit_val_batches != 0):
            self._defer_save_until_validation = True  # saved by ModelCheckpoint.on_validation_end
            return
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)


class FullValidationEarlyStopping(EarlyStopping):
    def __init__(self, *args, min_steps: int = 0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.min_steps = int(min_steps)
        self._step = 0

    def on_validation_end(self, trainer, pl_module) -> None:
        if _val_kind(pl_module) != "full":
            return
        self._step = trainer.global_step
        super().on_validation_end(trainer, pl_module)

    def _evaluate_stopping_criteria(self, current: torch.Tensor) -> Tuple[bool, Optional[str]]:
        should_stop, reason = super()._evaluate_stopping_criteria(current)
        patience_stop = should_stop and self.wait_count >= self.patience and torch.isfinite(current)
        if patience_stop and self._step < self.min_steps:
            rank_zero_info(f"[early_stopping] patience exhausted at step {self._step}; holding until "
                           f"min_steps={self.min_steps}")
            return False, None
        return should_stop, reason


class TrainingTelemetry(Callback):
    def __init__(self, sample_rate: int = 16000, mix_every: int = 1000, compile_warmup_steps: int = 1000,
                 log_recompiles: bool = True, track_replay_coverage: bool = False) -> None:
        self.sr = sample_rate
        self.mix_every = mix_every
        self.compile_warmup_steps = compile_warmup_steps
        self.log_recompiles = log_recompiles
        self._reset_window()
        self._last_end: Optional[float] = None
        self._grad: Optional[torch.Tensor] = None  # per window: [sum, max, n_clipped, n_nonfinite]
        self._grad_steps = 0
        self._nonfinite_total = 0
        self._corpus, self._aug, self._mix_total = Counter(), Counter(), Counter()
        self._pilot = Counter()
        self._sampled_keys = defaultdict(set) if track_replay_coverage else None
        self._graphs_after_warmup: Optional[int] = None
        self._bucketer: Dict[int, Dict[str, int]] = {}  # worker id -> latest cumulative counters

    def _reset_window(self) -> None:
        self._steps = 0
        self._wait = 0.0
        self._step_time = 0.0
        self._padded = 0
        self._samples = 0
        self._cropped = 0
        self._real = None  # device tensors, read once per window (no per-step host sync)
        self._bona = None
        self._t0 = time.perf_counter()

    def setup(self, trainer, pl_module, stage: str) -> None:
        if stage == "fit" and self.log_recompiles and pl_module.kwargs.get("compile_net", False):
            torch._logging.set_logs(recompiles=True, graph_breaks=True)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        now = time.perf_counter()
        if self._last_end is not None:
            self._wait += now - self._last_end  # fetch + host-to-device copy of this batch

    def on_before_optimizer_step(self, trainer, pl_module, optimizer) -> None:
        # Gradients are all-reduced here (same on every rank) and not yet clipped, so this is the
        # pre-clip global norm. Every step, for clip frequency and non-finite steps; the stats stay
        # on the device and are read once per log window (no per-step host sync).
        grads = [p.grad for p in pl_module.parameters() if p.grad is not None]
        if not grads:
            return
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads))).double()
        finite = torch.isfinite(norm)
        value = torch.where(finite, norm, torch.zeros_like(norm))
        clip = float(trainer.gradient_clip_val or 0.0)
        step = torch.stack([value, value, (finite & (norm > clip)).double() if clip > 0 else value * 0,
                            (~finite).double()])
        if self._grad is None:
            self._grad = step
        else:
            self._grad = torch.stack([self._grad[0] + step[0], torch.maximum(self._grad[1], step[1]),
                                      self._grad[2] + step[2], self._grad[3] + step[3]])
        self._grad_steps += 1

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        now = time.perf_counter()
        if self._last_end is not None:
            self._step_time += now - self._last_end
            self._steps += 1
        self._last_end = now
        wav, lengths, labels = batch[0], batch[1], batch[2]
        meta = batch[4] if len(batch) > 4 else {}
        self._padded += wav.numel()
        self._samples += wav.shape[0]
        real, bona = lengths.sum(), (labels == 1).sum()
        self._real = real if self._real is None else self._real + real
        self._bona = bona if self._bona is None else self._bona + bona
        self._cropped += sum(meta.get("cropped", []))
        self._corpus.update(meta.get("corpus", []))
        if "pilot_pool" in meta:
            if self._sampled_keys is not None:
                for pool, key in zip(meta["pilot_pool"], batch[3]):
                    self._sampled_keys[pool].add(key)
            for pool, corpus, label, lang, duration, bandwidth, source in zip(
                *(meta[key] for key in ("pilot_pool", "corpus", "pilot_label", "pilot_lang",
                                        "pilot_duration", "pilot_bandwidth", "pilot_source"))
            ):
                self._pilot[f"pilot_pool/{pool}"] += 1
                if not label:
                    self._pilot[f"pilot_generator/{pool}/{corpus}/{source}"] += 1
                self._pilot[f"pilot_condition/{pool}/{corpus}/{label}/{lang}/{duration}/{bandwidth}"] += 1
        self._aug.update(a or "off" for a in meta.get("aug", []))
        if meta.get("bucketer"):
            self._bucketer[meta["bucketer"]["worker"]] = meta["bucketer"]

        step = trainer.global_step
        if step % trainer.log_every_n_steps == 0 and self._steps:
            self._log_window(trainer, pl_module, outputs)
        if step % self.mix_every == 0:
            self._log_mix(trainer, pl_module)
        self._watch_compile(trainer, pl_module, step)

    def _reduce(self, trainer, values: Dict[str, float], device) -> Dict[str, float]:
        t = torch.tensor(list(values.values()), dtype=torch.float64, device=device)
        t = trainer.strategy.reduce(t, reduce_op="sum")
        return dict(zip(values, t.tolist()))

    def _log_window(self, trainer, pl_module, outputs) -> None:
        dt = time.perf_counter() - self._t0
        local = {
            "padded": self._padded / self.sr,
            "real": float(self._real) / self.sr,
            "samples": self._samples,
            "bona": float(self._bona),
            "cropped": self._cropped,
            "wait": self._wait,
            "step_time": self._step_time,
            "steps": self._steps,
            # cumulative since the loader started, summed over this rank's workers
            "bk_seen": sum(v["seen"] for v in self._bucketer.values()),
            "bk_cropped": sum(v["cropped"] for v in self._bucketer.values()),
            "bk_dropped": sum(v["dropped"] for v in self._bucketer.values()),
        }
        g = self._reduce(trainer, local, pl_module.device)
        world = trainer.world_size
        metrics = {
            "perf/step_ms": 1e3 * g["step_time"] / g["steps"],
            "perf/data_wait_ms": 1e3 * g["wait"] / g["steps"],
            "perf/data_wait_frac": g["wait"] / max(g["step_time"], 1e-9),
            "perf/audio_s_per_s": g["real"] / dt,
            "perf/padded_s_per_s": g["padded"] / dt,
            "perf/samples_per_s": g["samples"] / dt,
            "perf/padding_ratio": 1.0 - g["real"] / max(g["padded"], 1e-9),
            "sampling/bona_frac": g["bona"] / max(g["samples"], 1),
            "sampling/cropped_frac": g["cropped"] / max(g["samples"], 1),
            "sampling/bucketer_dropped_frac": g["bk_dropped"] / max(g["bk_seen"], 1),
            "sampling/bucketer_cropped_frac": g["bk_cropped"] / max(g["bk_seen"], 1),
        }
        if isinstance(outputs, dict) and "loss" in outputs:
            metrics["train/loss_step"] = float(outputs["loss"])
        if self._grad is not None:
            total, peak, clipped, nonfinite = self._grad.tolist()
            n = self._grad_steps
            metrics["train/grad_norm"] = total / max(n - nonfinite, 1)  # pre-clip, window mean
            metrics["train/grad_norm_max"] = peak
            if trainer.gradient_clip_val:
                metrics["train/clip_frac"] = clipped / n
            metrics["train/nonfinite_grad_steps"] = nonfinite
            if nonfinite:
                self._nonfinite_total += int(nonfinite)
                rank_zero_warn(f"[telemetry] {int(nonfinite)} step(s) with a non-finite gradient norm before "
                               f"step {trainer.global_step} ({self._nonfinite_total} in total); clipping cannot "
                               "repair them, so the weights may now be NaN")
            self._grad, self._grad_steps = None, 0
        if torch.cuda.is_available() and pl_module.device.type == "cuda":
            metrics["perf/gpu_mem_max_gb"] = torch.cuda.max_memory_allocated(pl_module.device) / 2**30
            try:
                metrics["perf/gpu_util"] = float(torch.cuda.utilization(pl_module.device))
            except Exception:  # noqa: BLE001 -- pynvml (nvidia-ml-py) missing or NVML unavailable
                pass
        # per-rank values (gpu, loss, grad norm) are averaged by Lightning's sync_dist
        for name, value in metrics.items():
            per_rank = name.startswith(("perf/gpu", "train/"))
            pl_module.log(name, value, on_step=True, on_epoch=False, sync_dist=per_rank and world > 1)
        self._reset_window()

    def _gather_counters(self, trainer) -> Tuple[Counter, Counter, Counter]:
        if trainer.world_size == 1 or not torch.distributed.is_initialized():
            return self._corpus, self._aug, self._pilot
        parts = [None] * trainer.world_size
        torch.distributed.all_gather_object(parts, (self._corpus, self._aug, self._pilot))
        return tuple(sum(column, Counter()) for column in zip(*parts))

    def _log_mix(self, trainer, pl_module) -> None:
        corpus, aug, pilot = self._gather_counters(trainer)
        self._mix_total.update(pilot)
        self._mix_total.update({f"corpus/{k}": v for k, v in corpus.items()})
        self._mix_total.update({f"aug/{k}": v for k, v in aug.items()})
        for prefix, counts in (("sampling/corpus", corpus), ("sampling/aug", aug)):
            total = sum(counts.values()) or 1
            for name, n in counts.items():
                pl_module.log(f"{prefix}/{name}", n / total, on_step=True, on_epoch=False, sync_dist=False)
        for key, count in pilot.items():
            if key.startswith("pilot_pool/"):
                pl_module.log(f"sampling/{key}", count / sum(corpus.values()),
                              on_step=True, on_epoch=False, sync_dist=False)
        self._corpus, self._aug, self._pilot = Counter(), Counter(), Counter()

    def _watch_compile(self, trainer, pl_module, step: int) -> None:
        if not pl_module.kwargs.get("compile_net", False) or step % trainer.log_every_n_steps:
            return
        from torch._dynamo.utils import counters

        graphs = counters["stats"]["unique_graphs"]
        breaks = sum(counters["graph_break"].values())
        recompiles = sum(counters["recompiles"].values()) if "recompiles" in counters else 0
        pl_module.log("compile/unique_graphs", float(graphs), on_step=True, on_epoch=False, sync_dist=False)
        pl_module.log("compile/graph_breaks", float(breaks), on_step=True, on_epoch=False, sync_dist=False)
        pl_module.log("compile/recompiles", float(recompiles), on_step=True, on_epoch=False, sync_dist=False)
        if step >= self.compile_warmup_steps:
            if self._graphs_after_warmup is None:
                self._graphs_after_warmup = graphs
            elif graphs > self._graphs_after_warmup:
                rank_zero_warn(f"[telemetry] torch.compile built {graphs - self._graphs_after_warmup} new graph(s) "
                               f"after step {self.compile_warmup_steps} (recompiles: {dict(counters['recompiles'])})")
                self._graphs_after_warmup = graphs

    def on_train_end(self, trainer, pl_module) -> None:
        # no self.log() allowed here: just fold the last window into the totals and save them
        corpus, aug, pilot = self._gather_counters(trainer)
        self._mix_total.update(pilot)
        self._mix_total.update({f"corpus/{k}": v for k, v in corpus.items()})
        self._mix_total.update({f"aug/{k}": v for k, v in aug.items()})
        # trainer.log_dir broadcasts, so it must run on every rank: called on rank 0 alone it
        # shifts every later collective by one (the post-training validate then deadlocks)
        log_dir = trainer.log_dir or trainer.default_root_dir
        if self._sampled_keys is not None:
            path = os.path.join(log_dir, f"sampled_keys_rank{trainer.global_rank}.json")
            with open(path, "w") as f:
                json.dump({pool: sorted(keys) for pool, keys in self._sampled_keys.items()}, f)
        if trainer.is_global_zero:
            path = os.path.join(log_dir, "sampling_counts.json")
            with open(path, "w") as f:
                json.dump(dict(self._mix_total), f, indent=1, sort_keys=True)
