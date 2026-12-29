"""Typed ragged arrivals independent of AT file layouts and solver tuples."""
from dataclasses import dataclass
from collections.abc import Mapping
import math

import numpy as np


AXES_2D = ("frequency", "source_depth", "receiver_depth", "range")
AXES_3D = ("frequency", "source_x", "source_y", "source_depth", "bearing", "receiver_depth", "range")


@dataclass(frozen=True)
class ArrivalControls:
    """Per-cell path cap and array admission, separate from physical inputs.

    The cap retains each backend's grouping/strongest-path policy. A cell at
    the cap is reported as possibly truncated, not as a complete path census.
    The byte estimate excludes Python objects, beams, JIT and process RSS.
    """
    max_arrivals: int = 200
    max_output_mib: float = 256.0

    def __post_init__(self):
        from .solvers.bellhop3d.resources import output_budget_mib
        if isinstance(self.max_arrivals, (bool, np.bool_)) or not isinstance(self.max_arrivals, (int, np.integer)) or self.max_arrivals <= 0:
            raise ValueError("max_arrivals must be a positive integer")
        object.__setattr__(self, "max_arrivals", int(self.max_arrivals))
        object.__setattr__(self, "max_output_mib", output_budget_mib(self.max_output_mib))


@dataclass(frozen=True)
class ArrivalPaths:
    """One cell's paths in backend order, with no inferred carrier phase.

    Amplitudes include reflection/caustic phase; delays retain imaginary
    travel time (volume loss). Direction angles use degrees, depth positive
    down. ``phase_rad`` retains the backend's unwrapped phase separately.
    """
    amplitudes: np.ndarray
    delays_s: np.ndarray
    source_declination_deg: np.ndarray
    receiver_declination_deg: np.ndarray
    top_bounces: np.ndarray
    bottom_bounces: np.ndarray
    phase_rad: np.ndarray
    source_azimuth_deg: np.ndarray | None = None
    receiver_azimuth_deg: np.ndarray | None = None

    @property
    def count(self):
        return len(self.amplitudes)

    def validate(self, *, is_3d=False):
        if np.asarray(self.amplitudes).ndim != 1:
            raise ValueError("Arrival amplitudes must be a 1D vector")
        n = self.count
        for name in ("amplitudes", "delays_s", "source_declination_deg", "receiver_declination_deg",
                     "top_bounces", "bottom_bounces", "phase_rad", "source_azimuth_deg", "receiver_azimuth_deg"):
            value = getattr(self, name)
            if name.endswith("azimuth_deg") and value is None and not is_3d:
                continue
            a = np.asarray(value)
            if a.shape != (n,) or not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all():
                raise ValueError(f"Arrival {name} must be a finite vector with one entry per path")
            if name in {"amplitudes", "delays_s"}:
                if not np.iscomplexobj(a):
                    raise TypeError(f"Arrival {name} requires explicit complex data")
            elif np.iscomplexobj(a):
                raise TypeError(f"Arrival {name} must be real")
            if name in {"top_bounces", "bottom_bounces"} and (not np.issubdtype(a.dtype, np.integer) or np.any(a < 0)):
                raise ValueError(f"Arrival {name} must be nonnegative integer counts")
        if not is_3d and (self.source_azimuth_deg is not None or self.receiver_azimuth_deg is not None):
            raise ValueError("2D arrivals must not invent azimuth coordinates")
        return self


@dataclass(frozen=True)
class ArrivalGrid:
    """Ragged cell tensor with explicit frequency/source/receiver coordinates."""
    records: np.ndarray
    axes: tuple[str, ...]
    coordinates: Mapping[str, np.ndarray]
    amplitude_reference: str
    phase_convention: str
    max_arrivals: int

    def __post_init__(self):
        self.validate()

    def validate(self):
        if self.axes not in (AXES_2D, AXES_3D):
            raise ValueError("ArrivalGrid requires canonical 2D or 3D axes")
        if not isinstance(self.coordinates, Mapping) or set(self.coordinates) != set(self.axes):
            raise ValueError("ArrivalGrid coordinates must match its axes exactly")
        for name, value in self.coordinates.items():
            a = np.asarray(value)
            if a.ndim != 1 or not a.size or not np.issubdtype(a.dtype, np.number) or np.iscomplexobj(a) or not np.isfinite(a).all():
                raise ValueError(f"ArrivalGrid {name} must be a nonempty finite real axis")
            if name == "frequency" and np.any(a <= 0):
                raise ValueError("ArrivalGrid frequencies must be positive")
        if not isinstance(self.amplitude_reference, str) or not self.amplitude_reference or not isinstance(self.phase_convention, str) or not self.phase_convention:
            raise ValueError("ArrivalGrid must declare amplitude and phase conventions")
        if isinstance(self.max_arrivals, (bool, np.bool_)) or not isinstance(self.max_arrivals, (int, np.integer)) or self.max_arrivals <= 0:
            raise ValueError("ArrivalGrid max_arrivals must be a positive integer")
        expected = tuple(len(self.coordinates[name]) for name in self.axes)
        if not isinstance(self.records, np.ndarray) or self.records.dtype != object or self.records.shape != expected:
            raise ValueError(f"ArrivalGrid records must be an object tensor with shape {expected}")
        for index in np.ndindex(expected):
            record = self.records[index]
            if not isinstance(record, ArrivalPaths):
                raise TypeError(f"ArrivalGrid cell {index} requires ArrivalPaths, including empty cells")
            record.validate(is_3d=self.axes == AXES_3D)
            if record.count > self.max_arrivals:
                raise ValueError("ArrivalGrid record exceeds declared path cap")
        return self

    @property
    def counts(self):
        return np.asarray([r.count for r in self.records.flat], dtype=np.int64).reshape(self.records.shape)

    @property
    def possibly_truncated_cells(self):
        return np.argwhere(self.counts >= self.max_arrivals).tolist()


def arrival_budget_plan(shape, controls, *, is_3d):
    # Complex amplitude+delay, real phase/directions, int64 bounce counts.
    bytes_per_path = 88 if is_3d else 72
    cells = math.prod(shape)
    estimate = cells * (8 + controls.max_arrivals * bytes_per_path) * 2
    plan = {"cells": cells, "estimated_array_bytes": estimate, "budget_mib": controls.max_output_mib,
            "max_arrivals_per_cell": controls.max_arrivals,
            "scope": "record arrays plus conversion copy; excludes Python objects, beam arrays, JIT and process RSS"}
    if estimate > controls.max_output_mib * 2**20:
        raise MemoryError("Canonical arrivals exceed max_output_mib; no arrival tracing started")
    return plan


def _paths_2d(items, receiver_range):
    # Apply the AT point-source ASCII geometric factor exactly once. Do not
    # quantize by serializing and re-reading a legacy file.
    factor = 1. / np.sqrt(receiver_range)
    return ArrivalPaths(
        np.asarray([a.complex_amplitude * factor for a in items], complex),
        np.asarray([a.delay for a in items], complex),
        np.asarray([a.src_decl_angle for a in items], float),
        np.asarray([a.rcvr_decl_angle for a in items], float),
        np.asarray([a.num_top_bounces for a in items], np.int64),
        np.asarray([a.num_bottom_bounces for a in items], np.int64),
        np.asarray([a.phase_rad for a in items], float))


def _paths_3d(record):
    return ArrivalPaths(record.amplitudes.copy(), record.delays.copy(), record.src_decl_angles.copy(),
        record.rcvr_decl_angles.copy(), record.num_top_bounces.astype(np.int64), record.num_bottom_bounces.astype(np.int64),
        record.phase_angles.copy(), record.src_azim_angles.copy(), record.rcvr_azim_angles.copy())


def compute_arrival_slice(config, controls):
    """Return one frequency's records in canonical spatial axis order."""
    is_3d = config.solver.type == "bellhop3d"
    if not is_3d:
        from .solvers.bellhop.arrivals import compute_arrival_grid
        shape = "gaussian" if config.solver.beam_type == "geometric_gaussian" else "hat"
        raw = compute_arrival_grid(config, max_arrivals=controls.max_arrivals, beam_shape=shape)
        output = np.empty((len(raw.source_depths), len(raw.receiver_depths), len(raw.receiver_ranges)), object)
        for source, depth, distance in np.ndindex(output.shape):
            output[source, depth, distance] = _paths_2d(raw.arrivals[distance, depth, source], raw.receiver_ranges[distance])
    else:
        from .solvers.bellhop3d.arrivals import compute_arrival_grid_3d
        raw = compute_arrival_grid_3d(config, max_arrivals=controls.max_arrivals,
                                    receiver_bearings=np.asarray(config.geometry.receivers.bearings_deg))
        records = raw.arrivals
        if records.ndim == 4:
            records = records[..., None, None]
        output = np.empty((len(raw.source_x), len(raw.source_y), len(raw.source_depths),
                           len(raw.receiver_bearings), len(raw.receiver_depths), len(raw.receiver_ranges)), object)
        for x, y, source, bearing, depth, distance in np.ndindex(output.shape):
            output[x, y, source, bearing, depth, distance] = _paths_3d(records[distance, depth, bearing, source, x, y])
    expected_coordinates = [(raw.source_depths, config.geometry.source.depths),
                            (raw.receiver_depths, config.geometry.receivers.depths), (raw.receiver_ranges, config.geometry.receivers.ranges)]
    if is_3d:
        expected_coordinates += [(raw.source_x, config.geometry.source.x), (raw.source_y, config.geometry.source.y),
                                 (raw.receiver_bearings, config.geometry.receivers.bearings_deg)]
    if raw.frequency != config.frequency or any(not np.array_equal(a, b) for a, b in expected_coordinates):
        raise ValueError("Native arrival execution coordinates differ from the requested scene")
    return output
