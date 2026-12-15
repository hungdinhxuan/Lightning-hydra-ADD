"""Benchmark callback: steady-state step rate and audio throughput of a short fit.

  python src/train.py ... +callbacks.step_timer._target_=scripts.dec2026.step_timer.StepTimer

Prints (rank 0) a line every `every` steps and a summary over steps after `skip`
(so torch.compile warm-up and recompiles are excluded). Throughput is global
(all ranks): padded and real (unpadded) audio seconds per second.
"""

import time

from lightning.pytorch.callbacks import Callback


class StepTimer(Callback):
    def __init__(self, skip: int = 100, every: int = 50, sample_rate: int = 16000):
        self.skip, self.every, self.sr = skip, every, sample_rate
        self.t, self.pad, self.real = [], [], []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.t.append(time.perf_counter())
        self.pad.append(batch[0].numel() / self.sr)
        self.real.append(float(batch[1].sum()) / self.sr)
        n = len(self.t)
        if trainer.is_global_zero and n % self.every == 0 and n > self.every:
            dt = (self.t[-1] - self.t[-1 - self.every]) / self.every
            print(f"[step_timer] step {n}: {dt * 1e3:.0f} ms/step", flush=True)

    def on_train_end(self, trainer, pl_module):
        if not trainer.is_global_zero or len(self.t) <= self.skip + 1:
            return
        s = self.skip
        dt = self.t[-1] - self.t[s]
        steps = len(self.t) - 1 - s
        world = trainer.world_size
        pad = sum(self.pad[s + 1:]) * world / dt
        real = sum(self.real[s + 1:]) * world / dt
        print(f"[step_timer] steady over {steps} steps: {dt / steps * 1e3:.0f} ms/step, "
              f"{steps / dt:.2f} it/s, global padded {pad:.0f} s/s, real {real:.0f} s/s, "
              f"padding {1 - real / pad:.1%}", flush=True)
