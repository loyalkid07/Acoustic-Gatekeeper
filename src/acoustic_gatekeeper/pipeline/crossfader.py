"""Audio crossfader — click-free stream transitions.

Two public functions + one Crossfader class:

- ``find_zero_crossing``: locate a sign-change in PCM data (spec §10.3).
- ``linear_crossfade``: blend two frames over 30ms (spec §10.4).
- ``apply_linear_fade``: fade a single frame to silence (used in the flush
  sequence when no crossfade target is available, and by tests).

All functions work on raw PCM bytes: 16-bit signed, little-endian, mono.

Why zero-crossing matters (spec §10.2): a sample jump from +18,000 to -4,000
is a 22,000-unit step discontinuity in 62.5 microseconds. By Fourier analysis
this is a broadband transient — the user hears a click. Finding the nearest
zero-crossing eliminates the discontinuity.
"""

import logging
import struct

logger = logging.getLogger(__name__)

# 16-bit PCM: 2 bytes per sample.
_BYTES_PER_SAMPLE = 2


def _validate_pcm(frame: bytes) -> None:
    if len(frame) % _BYTES_PER_SAMPLE:
        raise ValueError("16-bit PCM buffers must contain an even number of bytes")


def find_zero_crossing(
    pcm_data: bytes,
    search_window_samples: int = 480,  # 30ms at 16kHz per spec §10.3
) -> int | None:
    """Find the first zero-crossing in ``pcm_data`` within the search window.

    Returns the **byte index** of the sample immediately after the crossing,
    or ``None`` if no crossing is found within the window.

    The 30ms search window is a hard ceiling per spec §12 — do not expand it
    to find a crossing. If none found, fall back to ``apply_linear_fade``.

    Zero is a valid splice point: ``sample >= 0`` treats zero as non-negative,
    so a transition from 0 to any negative value is correctly detected.
    """
    if not pcm_data or len(pcm_data) < _BYTES_PER_SAMPLE * 2:
        return None
    _validate_pcm(pcm_data)
    if search_window_samples <= 0:
        raise ValueError("search_window_samples must be > 0")

    num_samples = min(len(pcm_data) // _BYTES_PER_SAMPLE, search_window_samples)
    try:
        samples = struct.unpack(f"<{num_samples}h", pcm_data[: num_samples * _BYTES_PER_SAMPLE])
    except struct.error:
        return None

    for i in range(len(samples) - 1):
        if (samples[i] >= 0) != (samples[i + 1] >= 0):
            # Return the byte index of the sample after the crossing.
            return (i + 1) * _BYTES_PER_SAMPLE

    return None


def linear_crossfade(
    source_frame: bytes,
    target_frame: bytes,
    sample_rate: int = 16000,
    fade_ms: int = 30,
) -> bytes:
    """Blend ``source_frame`` into ``target_frame`` over ``fade_ms`` milliseconds.

    After the fade window, output is 100% ``target_frame``. Used as the fallback
    when ``find_zero_crossing`` finds no splice point within the 30ms window.

    The ``clamp`` prevents IndexError when either frame is shorter than the
    fade window — fade over whatever is available.
    """
    num_fade_samples = int(sample_rate * fade_ms / 1000)  # 480 at defaults
    if sample_rate <= 0 or fade_ms < 0:
        raise ValueError("sample_rate must be > 0 and fade_ms must be >= 0")
    _validate_pcm(source_frame)
    _validate_pcm(target_frame)

    source = list(struct.unpack(f"<{len(source_frame) // 2}h", source_frame))
    target = list(struct.unpack(f"<{len(target_frame) // 2}h", target_frame))

    clamp = min(num_fade_samples, len(source), len(target))

    if clamp <= 1:
        blended = target[:clamp]
    else:
        blended = [
            int(
                (1.0 - i / (clamp - 1)) * source[i]
                + (i / (clamp - 1)) * target[i]
            )
            for i in range(clamp)
        ]
    # Append remainder of target after the fade completes.
    blended.extend(target[clamp:])

    return struct.pack(f"<{len(blended)}h", *blended)


def apply_linear_fade(frame: bytes, fade_samples: int) -> bytes:
    """Fade a single PCM frame to silence over ``fade_samples`` samples.

    Used in two contexts:
    1. The crossfader flush sequence when no zero-crossing is found and there
       is no target frame to crossfade into (end of stream).
    2. Unit tests that verify the fade math on a single buffer.

    The fade factor decreases linearly: sample[i] *= (1.0 - i / fade_samples).
    Samples beyond ``fade_samples`` are set to zero (silence).
    """
    if not frame:
        return frame
    _validate_pcm(frame)
    if fade_samples <= 0:
        raise ValueError("fade_samples must be > 0")

    num_samples = len(frame) // _BYTES_PER_SAMPLE
    try:
        samples = list(struct.unpack(f"<{num_samples}h", frame))
    except struct.error:
        return frame

    clamp = min(fade_samples, num_samples)
    if clamp == 1:
        faded = [0]
    else:
        faded = [
            int(samples[i] * (1.0 - i / (clamp - 1)))
            for i in range(clamp)
        ]
    # Silence any samples beyond the fade window.
    faded.extend([0] * (num_samples - clamp))

    return struct.pack(f"<{len(faded)}h", *faded)


class Crossfader:
    """Manages the final output splice on STREAM_TRANSITION.

    The crossfader is the gate between the internal TTS queue and the media
    server outbound path. On STREAM_TRANSITION it executes the flush sequence
    (spec §10.5) and returns the safe tail chunk to emit.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        zero_crossing_window_ms: int = 30,
        linear_fade_ms: int | None = None,
    ) -> None:
        if sample_rate <= 0 or zero_crossing_window_ms <= 0:
            raise ValueError("sample_rate and zero_crossing_window_ms must be > 0")
        if linear_fade_ms is not None and linear_fade_ms <= 0:
            raise ValueError("linear_fade_ms must be > 0")
        self.sample_rate = sample_rate
        self._window_samples = int(sample_rate * zero_crossing_window_ms / 1000)
        self._fade_samples = int(
            sample_rate * (linear_fade_ms or zero_crossing_window_ms) / 1000
        )

    def splice_chunk(self, tail_chunk: bytes) -> bytes:
        """Return the portion of ``tail_chunk`` up to a safe cut point.

        Priority:
        1. Find a zero-crossing within the 30ms window — splice there (cleanest).
        2. If not found, fade the tail to silence over 30ms (audible but no click).

        The returned bytes replace the tail_chunk in the outbound stream.
        Everything queued after this chunk is discarded by the caller.
        """
        zc_idx = find_zero_crossing(tail_chunk, self._window_samples)
        if zc_idx is not None:
            # Clean cut — return everything up to (not including) the crossing.
            logger.debug("Crossfader: zero-crossing found at byte %d.", zc_idx)
            return tail_chunk[:zc_idx]
        else:
            # No zero-crossing found — apply linear fade to silence on the tail.
            logger.debug("Crossfader: no zero-crossing found, applying linear fade.")
            return apply_linear_fade(tail_chunk, self._fade_samples)
