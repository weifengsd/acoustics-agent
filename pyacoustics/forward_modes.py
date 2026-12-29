"""Ragged, solver-normalized modal tables, independent of receiver fields.

No adapter fits an eigenfunction gain or phase. Each profile retains its own
depth grid and mode count. A delivered table does not certify a complete
spectrum, a continuous Green function, or agreement with another solver.
"""
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from .forward import ForwardCapabilityError


@dataclass(frozen=True)
class ModeOutputControls:
    """Limit delivered array storage; excludes solver work arrays and RSS."""
    max_output_mib: float = 256.

    def __post_init__(self):
        value = self.max_output_mib
        if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
            raise ValueError("ModeOutputControls max_output_mib must be finite and positive")
        object.__setattr__(self, "max_output_mib", float(value))

    def admit(self, array_bytes):
        if array_bytes > self.max_output_mib * 1024**2:
            raise ForwardCapabilityError("Canonical modal arrays exceed mode max_output_mib")


def modal_array_bytes(mode_count, depth_count):
    """Complex eigenfunctions/k, real depth grid; optional groups are tuples."""
    return 16 * int(mode_count) * (int(depth_count) + 1) + 8 * int(depth_count)


@dataclass(frozen=True)
class ModeProfile:
    """One frequency/profile, with mode-by-depth pressure eigenfunctions.

    ``available_mode_count`` counts rows in the solver's returned table, not
    all physical poles. ``mode_limit`` is the requested field modal cap.
    Units of the solver normalization are declared in ``normalization``.
    Missing group diagnostics use None; zero is never an unavailable value.
    """
    frequency_hz: float
    depths_m: np.ndarray
    wavenumbers_1pm: np.ndarray
    eigenfunctions: np.ndarray
    available_mode_count: int
    mode_limit: int
    normalization: str
    group_speeds_mps: tuple[float | None, ...] | None = None
    group_velocity_status: tuple[str, ...] | None = None
    group_velocity_definition: str | None = None
    metadata: Mapping = field(default_factory=dict)
    phase_convention: str = "exp(-i omega t); outward exp(+i k r)"
    spectrum_status: str = "solver-discrete-table; completeness-unverified"

    @property
    def mode_count(self):
        return len(self.wavenumbers_1pm)

    @property
    def possibly_truncated(self):
        return self.mode_count >= self.mode_limit or self.mode_count < self.available_mode_count

    @property
    def array_bytes(self):
        return self.depths_m.nbytes + self.wavenumbers_1pm.nbytes + self.eigenfunctions.nbytes

    def validate(self):
        if not np.isfinite(self.frequency_hz) or self.frequency_hz <= 0:
            raise ValueError("ModeProfile frequency must be finite and positive")
        for name in ("depths_m", "wavenumbers_1pm", "eigenfunctions"):
            a = getattr(self, name)
            if not isinstance(a, np.ndarray) or not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all():
                raise TypeError(f"ModeProfile {name} requires a finite numeric numpy array")
        z, k, phi = self.depths_m, self.wavenumbers_1pm, self.eigenfunctions
        if z.ndim != 1 or not z.size or np.iscomplexobj(z) or np.any(np.diff(z) <= 0):
            raise ValueError("ModeProfile depths must be a strictly increasing real vector")
        if k.ndim != 1 or phi.shape != (len(k), len(z)):
            raise ValueError("ModeProfile eigenfunction shape must be (mode, depth)")
        if not np.iscomplexobj(k) or not np.iscomplexobj(phi):
            raise TypeError("ModeProfile requires explicit complex k and eigenfunctions")
        for name in ("available_mode_count", "mode_limit"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < (1 if name == "mode_limit" else 0):
                raise ValueError(f"ModeProfile {name} requires an integer count")
        if len(k) != min(self.available_mode_count, self.mode_limit):
            raise ValueError("ModeProfile count must retain all solver rows up to the declared cap")
        if not isinstance(self.normalization, str) or not self.normalization.strip() or not isinstance(self.metadata, Mapping):
            raise ValueError("ModeProfile requires normalization and metadata")
        if self.phase_convention != "exp(-i omega t); outward exp(+i k r)" or self.spectrum_status != "solver-discrete-table; completeness-unverified":
            raise ValueError("ModeProfile requires the canonical phasor and unverified spectrum status")
        group_fields = (self.group_speeds_mps, self.group_velocity_status, self.group_velocity_definition)
        if any(value is not None for value in group_fields):
            if any(value is None for value in group_fields) or not isinstance(self.group_velocity_definition, str) or not self.group_velocity_definition.strip():
                raise ValueError("ModeProfile group diagnostics require values, status and definition together")
            if len(self.group_speeds_mps) != len(k) or len(self.group_velocity_status) != len(k):
                raise ValueError("ModeProfile group diagnostics require one entry per mode")
            if any(value is not None and not np.isfinite(value) for value in self.group_speeds_mps):
                raise ValueError("ModeProfile unavailable group speeds must use None")
            if any(not isinstance(value, str) or not value for value in self.group_velocity_status):
                raise ValueError("ModeProfile group status entries must be nonempty strings")
        return self


@dataclass(frozen=True)
class ModeGrid:
    """Frequency-major tuples of profiles; ragged depth/mode axes are local.

    ``profile_ranges_m`` locates environmental profiles, not receivers or
    sources. RI providers return one profile at 0 m, regardless of sources.
    """
    frequencies_hz: np.ndarray
    profile_ranges_m: np.ndarray
    profiles: tuple[tuple[ModeProfile, ...], ...]
    axes: tuple[str, ...] = ("frequency", "profile")

    @property
    def array_bytes(self):
        return self.frequencies_hz.nbytes + self.profile_ranges_m.nbytes + sum(p.array_bytes for row in self.profiles for p in row)

    def validate(self):
        if self.axes != ("frequency", "profile"):
            raise ValueError("ModeGrid requires frequency/profile axes")
        for name in ("frequencies_hz", "profile_ranges_m"):
            a = getattr(self, name)
            if not isinstance(a, np.ndarray) or a.ndim != 1 or not len(a) or not np.issubdtype(a.dtype, np.number) or np.iscomplexobj(a) or not np.isfinite(a).all():
                raise ValueError(f"ModeGrid {name} requires a finite real vector")
        if np.any(self.frequencies_hz <= 0) or np.any(self.profile_ranges_m < 0) or np.any(np.diff(self.profile_ranges_m) <= 0):
            raise ValueError("ModeGrid frequencies must be positive and profile ranges ordered")
        if not isinstance(self.profiles, tuple) or len(self.profiles) != len(self.frequencies_hz):
            raise ValueError("ModeGrid requires one row per frequency")
        for frequency, row in zip(self.frequencies_hz, self.profiles):
            if not isinstance(row, tuple) or len(row) != len(self.profile_ranges_m):
                raise ValueError("ModeGrid requires one profile per range at each frequency")
            for profile in row:
                if not isinstance(profile, ModeProfile):
                    raise TypeError("ModeGrid requires typed ModeProfile entries")
                profile.validate()
                if profile.frequency_hz != frequency:
                    raise ValueError("ModeGrid profile frequency identity differs from its axis")
        return self
