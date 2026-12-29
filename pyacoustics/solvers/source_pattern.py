"""Shared Acoustics Toolbox source-beam-pattern semantics."""

from __future__ import annotations

import numpy as np


def source_beam_pattern_arrays(pattern) -> tuple[np.ndarray, np.ndarray] | None:
    """Validate a ``(angle_deg, level_db)`` source pattern table.

    AT linearly interpolates *linear pressure amplitude* between table points,
    including linear extrapolation from the first or last interval.
    """
    if pattern is None:
        return None
    if hasattr(pattern, "angles_deg") and hasattr(pattern, "levels_db"):
        table = np.column_stack((pattern.angles_deg, pattern.levels_db)).astype(np.float64)
    else:
        table = np.asarray(pattern, dtype=np.float64)
    if table.ndim != 2 or table.shape[1] != 2 or table.shape[0] < 2:
        raise ValueError("source beam pattern must contain at least two (angle_deg, level_db) samples")
    if not np.all(np.isfinite(table)):
        raise ValueError("source beam pattern samples must be finite")
    angles = table[:, 0]
    if np.any(np.diff(angles) <= 0.0):
        raise ValueError("source beam pattern angles must be strictly increasing")
    return angles, np.power(10.0, table[:, 1] / 20.0)


def source_beam_pattern_amplitudes(pattern, angles_deg) -> np.ndarray:
    """Return AT-compatible source amplitudes at launch/grazing angles."""
    parsed = source_beam_pattern_arrays(pattern)
    samples = np.asarray(angles_deg, dtype=np.float64)
    if parsed is None:
        return np.ones_like(samples, dtype=np.float64)
    angles, amplitudes = parsed
    indices = np.searchsorted(angles, samples, side="left") - 1
    indices = np.clip(indices, 0, len(angles) - 2)
    lower = angles[indices]
    upper = angles[indices + 1]
    fraction = (samples - lower) / (upper - lower)
    return amplitudes[indices] + fraction * (amplitudes[indices + 1] - amplitudes[indices])


def enable_source_beam_pattern_option(field_option: str, pattern) -> str:
    """Select AT Field's source-pattern flag when a pattern is configured."""
    if pattern is None:
        return field_option
    source_beam_pattern_arrays(pattern)
    chars = list(str(field_option).ljust(4))
    chars[2] = "*"
    return "".join(chars).rstrip()
