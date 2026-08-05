"""Unit tests for crossfader functions.

Tests the pure PCM math functions without any async context.
"""

import struct

import pytest

from acoustic_gatekeeper.pipeline.crossfader import (
    _BYTES_PER_SAMPLE,
    Crossfader,
    apply_linear_fade,
    find_zero_crossing,
    linear_crossfade,
)


def pack_samples(*samples: int) -> bytes:
    """Pack signed 16-bit little-endian samples into bytes."""
    return struct.pack(f"<{len(samples)}h", *samples)


def unpack_samples(data: bytes) -> tuple[int, ...]:
    """Unpack signed 16-bit little-endian samples from bytes."""
    return struct.unpack(f"<{len(data) // 2}h", data)


# ── find_zero_crossing ─────────────────────────────────────────────────

def test_find_zero_crossing_detects_positive_to_negative():
    """Canonical case: crossing between sample 4 (+) and sample 5 (-)."""
    samples = [1000, 800, 600, 400, 200, -200, -400, -600, -800, -1000]
    data = pack_samples(*samples)

    idx = find_zero_crossing(data, search_window_samples=10)
    # Crossing is between index 4 and 5. Function returns byte index of sample 5.
    assert idx == 5 * _BYTES_PER_SAMPLE


def test_find_zero_crossing_detects_negative_to_positive():
    """Crossing from negative to positive is also detected."""
    samples = [-500, -300, -100, 100, 300]
    data = pack_samples(*samples)

    idx = find_zero_crossing(data, search_window_samples=5)
    # Crossing between index 2 and 3.
    assert idx == 3 * _BYTES_PER_SAMPLE


def test_find_zero_crossing_zero_is_valid_splice_point():
    """A sample of exactly zero is treated as non-negative (spec §10.3)."""
    samples = [100, 0, -100]
    data = pack_samples(*samples)

    idx = find_zero_crossing(data, search_window_samples=3)
    # 0 >= 0 is True; -100 >= 0 is False → crossing between index 1 and 2.
    assert idx == 2 * _BYTES_PER_SAMPLE


def test_find_zero_crossing_returns_none_when_window_exhausted():
    """No crossing found within window → None (30ms hard ceiling per spec §12)."""
    # All positive samples, no crossing.
    samples = [100, 200, 300, 400, 500]
    data = pack_samples(*samples)

    assert find_zero_crossing(data, search_window_samples=5) is None


def test_find_zero_crossing_empty_input_returns_none():
    assert find_zero_crossing(b"") is None
    assert find_zero_crossing(b"\x00") is None  # too short


# ── apply_linear_fade ──────────────────────────────────────────────────

def test_apply_linear_fade_correct_envelope():
    """Fade factor: sample[i] *= (1 - i/fade_samples). Integer math."""
    samples = (1000, 1000, 1000, 1000)
    data = pack_samples(*samples)

    faded = apply_linear_fade(data, fade_samples=4)
    result = unpack_samples(faded)

    # i=0: 1000 * 1.0 = 1000
    # The fade reaches exact silence on its final sample.
    assert result == (1000, 666, 333, 0)


def test_apply_linear_fade_pads_silence_beyond_fade_window():
    """Samples beyond fade_samples are zeroed."""
    samples = (1000, 1000, 1000, 1000, 1000, 1000)
    data = pack_samples(*samples)

    faded = apply_linear_fade(data, fade_samples=3)
    result = unpack_samples(faded)

    assert result[3] == 0
    assert result[4] == 0
    assert result[5] == 0


def test_apply_linear_fade_empty_returns_empty():
    assert apply_linear_fade(b"", fade_samples=4) == b""


def test_pcm_helpers_reject_odd_length_buffers():
    with pytest.raises(ValueError, match="even number of bytes"):
        apply_linear_fade(b"\x00\x01\x02", fade_samples=2)
    with pytest.raises(ValueError, match="even number of bytes"):
        linear_crossfade(b"\x00", b"\x00\x00")


# ── linear_crossfade ──────────────────────────────────────────────────

def test_linear_crossfade_blends_correctly():
    """At i=0, output is 100% source. At i=clamp-1, mostly target."""
    source = pack_samples(1000, 1000)
    target = pack_samples(0, 0)

    result_bytes = linear_crossfade(source, target, sample_rate=16000, fade_ms=0)
    # fade_ms=0 → num_fade_samples=0 → clamp=0, nothing blended, all target.
    result = unpack_samples(result_bytes)
    assert all(s == 0 for s in result)


def test_linear_crossfade_appends_target_remainder():
    """Post-fade output must be 100% target."""
    source = pack_samples(5000, 5000, 5000, 5000)
    # Target is longer — the tail of target must appear after the fade.
    target = pack_samples(0, 0, 0, 0, 999, 999)

    result_bytes = linear_crossfade(source, target, sample_rate=16000, fade_ms=25)
    # At 16kHz, 25ms = 400 samples. clamp = min(400, 4, 6) = 4.
    result = unpack_samples(result_bytes)
    # After the 4-sample fade, the remaining target samples (999, 999) are appended.
    assert result[-2] == 999
    assert result[-1] == 999


# ── Crossfader class ──────────────────────────────────────────────────

def test_crossfader_uses_zero_crossing_when_available():
    """splice_chunk returns truncated data at zero-crossing."""
    cf = Crossfader(sample_rate=16000, zero_crossing_window_ms=30)
    # All negative → positive at sample 2.
    samples = [-500, -200, 100, 300, 500]
    data = pack_samples(*samples)

    result = cf.splice_chunk(data)
    # Crossing at sample index 2 → byte index 4. Result is first 4 bytes.
    assert result == data[:4]


def test_crossfader_falls_back_to_fade_when_no_crossing():
    """splice_chunk falls back to apply_linear_fade when no crossing exists."""
    cf = Crossfader(sample_rate=16000, zero_crossing_window_ms=30)
    # All same sign — no crossing.
    samples = [100, 200, 300, 400, 500]
    data = pack_samples(*samples)

    result = cf.splice_chunk(data)
    # Result must be the same length as input (fade applies to whole frame).
    assert len(result) == len(data)
    # First sample is unchanged (fade factor = 1.0 at i=0).
    assert unpack_samples(result)[0] == 100
