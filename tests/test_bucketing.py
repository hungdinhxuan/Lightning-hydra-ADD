import random

import torch

from src.data.bucketing import LabelBalancedBucketer, collate_padded, crop_to_max

SR = 100  # tiny "sample rate" keeps tensors small; boundaries are in samples
BOUNDS = [2 * SR, 4 * SR, 8 * SR]


def _sample(n, label, key=None):
    return {"wav": torch.randn(n), "label": label, "__key__": key or f"k{n}_{label}"}


def _stream(n_items, seed=0, bona_long=False):
    rng = random.Random(seed)
    for i in range(n_items):
        label = rng.randint(0, 1)
        hi = BOUNDS[-1] if (label == 1 or not bona_long) else BOUNDS[0]
        lo = BOUNDS[0] + 1 if (label == 1 and bona_long) else 10
        yield _sample(rng.randint(lo, hi), label, key=f"u{i}")


def test_every_batch_stays_inside_one_bucket():
    bucketer = LabelBalancedBucketer(BOUNDS, max_batch_samples=16 * SR, seed=0)
    batches = list(bucketer(_stream(400)))
    assert batches
    for batch in batches:
        ceilings = {bucketer.bucket_of(s["wav"].numel()) for s in batch}
        assert len(ceilings) == 1


def test_batches_are_label_balanced():
    bucketer = LabelBalancedBucketer(BOUNDS, max_batch_samples=16 * SR, seed=0)
    for batch in bucketer(_stream(400)):
        labels = [s["label"] for s in batch]
        assert labels.count(0) == labels.count(1)


def test_padded_batch_fits_max_batch_samples():
    bucketer = LabelBalancedBucketer(BOUNDS, max_batch_samples=16 * SR, seed=0)
    for batch in bucketer(_stream(400)):
        ceiling = BOUNDS[bucketer.bucket_of(batch[0]["wav"].numel())]
        assert ceiling * len(batch) <= 16 * SR


def test_overflowing_long_bona_is_cropped_into_lower_bucket():
    # Bona is always long and spoof always short: with no rerouting, no bucket
    # could ever pair them. Cropping the overflow down must still yield batches.
    bucketer = LabelBalancedBucketer(BOUNDS, max_batch_samples=16 * SR, queue_cap=8, seed=0)
    batches = list(bucketer(_stream(600, bona_long=True)))
    assert batches
    short = [b for b in batches if bucketer.bucket_of(b[0]["wav"].numel()) == 0]
    assert short, "cropped bona should be paired with short spoof in bucket 0"
    assert bucketer.n_cropped > 0


def test_unbalanced_mode_flushes_every_sample_once():
    bucketer = LabelBalancedBucketer(BOUNDS, max_batch_samples=16 * SR, balance_labels=False, seed=0)
    items = list(_stream(101))
    out = [s["__key__"] for b in bucketer(iter(items)) for s in b]
    assert sorted(out) == sorted(s["__key__"] for s in items)


def test_crop_to_max_limits_length_and_keeps_short_audio():
    long = torch.arange(1000.0)
    cropped = crop_to_max(long, 300, random_start=True)
    assert cropped.numel() == 300
    assert torch.equal(cropped, long[int(cropped[0]) : int(cropped[0]) + 300])
    short = torch.arange(50.0)
    assert torch.equal(crop_to_max(short, 300, random_start=True), short)


def test_collate_pads_to_bucket_ceiling_and_reports_lengths():
    batch = [_sample(150, 1, "a"), _sample(90, 0, "b")]
    wav, lengths, labels, keys, meta = collate_padded(batch, BOUNDS)
    assert wav.shape == (2, BOUNDS[0])
    assert lengths.tolist() == [150, 90]
    assert labels.tolist() == [1, 0]
    assert keys == ["a", "b"]
    assert torch.equal(wav[0, :150], batch[0]["wav"])
    assert torch.count_nonzero(wav[1, 90:]) == 0


def test_batches_report_cumulative_bucketer_counters():
    bucketer = LabelBalancedBucketer(BOUNDS, max_batch_samples=16 * SR, queue_cap=8, seed=0)
    batches = list(bucketer(_stream(600, bona_long=True)))
    last = collate_padded(batches[-1], BOUNDS)[4]["bucketer"]
    assert last["worker"] == 0 and last["seen"] <= 600
    assert last["cropped"] == bucketer.n_cropped or last["cropped"] <= bucketer.n_cropped
    assert last["dropped"] <= bucketer.n_dropped
    seen = [b.stats["seen"] for b in batches]
    assert seen == sorted(seen)  # cumulative


def test_single_label_stream_starves_and_drops_in_bucket_zero():
    # what a worker reading one bona-only shard does: nothing to pair with, overflow cascades down
    bucketer = LabelBalancedBucketer(BOUNDS, max_batch_samples=16 * SR, queue_cap=8, seed=0)
    bona_only = (_sample(random.randint(10, BOUNDS[-1]), 1, key=f"b{i}") for i in range(500))
    assert list(bucketer(bona_only)) == []
    assert bucketer.n_dropped > 0 and bucketer.n_cropped > 0
