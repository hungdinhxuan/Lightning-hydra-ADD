import random

from scripts.dec2026.prepare_partial_replay import contextual_window, overlap


def test_contextual_window_retains_both_speech_labels():
    fake = [(31_000, 34_000)]
    bona = [(0, 30_000), (36_000, 96_000)]
    start, end = contextual_window(fake, bona, 96_000, 48_000, random.Random(11))
    assert end - start == 48_000
    assert overlap(fake, start, end) >= 1920
    assert overlap(bona, start, end) >= 2560


def test_contextual_window_rejects_fake_only_or_incompatible_spans():
    rng = random.Random(11)
    assert contextual_window([(0, 30_000)], [], 96_000, 32_000, rng) is None
    assert contextual_window([(0, 1000)], [(1000, 96_000)], 96_000, 32_000, rng) is None
    assert contextual_window([(0, 30_000)], [(80_000, 96_000)], 96_000, 32_000, rng) is None
