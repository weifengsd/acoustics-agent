"""Utilities for Kraken/Field AT parity metrics."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
import tempfile

import numpy as np

from pyacoustics.schema import SimulationConfig
from pyacoustics.solvers.benchmark_thresholds import BenchmarkThresholds, evaluate_benchmark_rows
from pyacoustics.solvers.external import ExternalSolver, KrakenExternal
from pyacoustics.solvers.external_io import (
    ATPRTLog,
    generate_at_field_flp,
    generate_at_kraken_env,
    read_at_mod_profiles,
    read_at_prt,
    read_at_shd_full,
    kraken_frequencies_hz,
)
from pyacoustics.solvers.kraken import PyKraken, _field_axis_values


@dataclass(frozen=True)
class KrakenTLParityMetrics:
    """Summary metrics for native Kraken vs AT Field TL comparisons."""

    sample_count: int
    mae_db: float
    median_abs_db: float
    p90_abs_db: float
    max_abs_db: float
    bias_db: float
    rmse_db: float


@dataclass(frozen=True)
class KrakenATModeData:
    """Modal data emitted by an AT Kraken/KRAKENC ``.mod`` file."""

    modes: np.ndarray
    z_bins_m: np.ndarray
    wavenumbers_1pm: np.ndarray
    frequency_hz: float | None = None


@dataclass(frozen=True)
class KrakenATTLResult:
    """AT Kraken/Field TL grid and parsed run logs."""

    tl_grid: np.ndarray
    receiver_ranges_m: np.ndarray
    receiver_depths_m: np.ndarray
    kraken_log: ATPRTLog | None
    field_log: ATPRTLog | None
    mode_data: KrakenATModeData | None = None
    frequency_hz: float | None = None
    frequency_vector_hz: np.ndarray | None = None
    tl_grids_by_frequency: tuple[np.ndarray, ...] = ()
    mode_data_by_frequency: tuple[KrakenATModeData, ...] = ()
    mode_data_by_profile: tuple[tuple[KrakenATModeData, ...], ...] = ()
    execution_strategy: str = "single-at-run"
    frequency_runs: tuple[KrakenATTLResult, ...] = ()
    source_runs: tuple[KrakenATTLResult, ...] = ()
    source_depths_m: np.ndarray | None = None
    pressure_by_frequency: tuple[np.ndarray, ...] = ()
    phasor_convention: str = "exp(+i omega t)"
    intensity_by_frequency: tuple[np.ndarray, ...] = ()
    pressure_representation: str = "coherent-complex-pressure"


@dataclass(frozen=True)
class KrakenTLParityReport:
    """Complete Kraken/Field parity result for benchmark matrix reporting."""

    tl_metrics: KrakenTLParityMetrics
    mode_metrics: KrakenModeParityMetrics | None
    at_result: KrakenATTLResult
    benchmark_row: dict[str, int | float | str | bool | None]


@dataclass(frozen=True)
class KrakenBroadbandTLParityReport:
    """Frequency-indexed native/AT Kraken parity reports."""

    frequencies_hz: np.ndarray
    reports: tuple[KrakenTLParityReport, ...]


@dataclass(frozen=True)
class KrakenBenchmarkCase:
    """One Kraken/Field parity benchmark scenario."""

    name: str
    config: SimulationConfig
    r_grid: np.ndarray | None = None
    z_grid: np.ndarray | None = None
    at_bin_path: str | Path | None = None
    thresholds: BenchmarkThresholds | None = None


@dataclass(frozen=True)
class KrakenBenchmarkMatrix:
    """Batch Kraken/Field parity reports plus flattened rows."""

    reports: tuple[KrakenTLParityReport, ...]
    rows: tuple[dict[str, int | float | str | bool | None], ...]


@dataclass(frozen=True)
class KrakenModeSummary:
    """Compact mode-table summary for native Kraken or parsed AT ``.prt`` data."""

    mode_count: int | None
    wavenumber_min_1pm: float | None
    wavenumber_max_1pm: float | None
    attenuation_min_1pm: float | None
    attenuation_max_1pm: float | None
    phase_speed_min_mps: float | None
    phase_speed_max_mps: float | None


def _with_receiver_grid(
    config: SimulationConfig,
    r_grid: np.ndarray,
    z_grid: np.ndarray,
) -> SimulationConfig:
    updated = deepcopy(config)
    updated.geometry.receivers.ranges = np.asarray(r_grid, dtype=np.float64).tolist()
    updated.geometry.receivers.depths = np.asarray(z_grid, dtype=np.float64).tolist()
    return updated


def _with_mode_diagnostics_grid(config: SimulationConfig, r_grid: np.ndarray, *, literal_receiver_grid=False) -> SimulationConfig:
    """Tabulate modes at every source and receiver used by AT Field."""

    updated = deepcopy(config)
    updated.geometry.receivers.ranges = np.asarray(r_grid, dtype=np.float64).tolist()
    depths = np.unique(np.concatenate((
        np.asarray(updated.geometry.receivers.depths) if literal_receiver_grid
        else _field_axis_values(updated.geometry.receivers.depths),
        np.asarray(updated.geometry.source.depths, dtype=np.float64),
    )))
    if literal_receiver_grid and depths.size < 3:
        bottom = updated.environment.bottom.depth or updated.environment.ssp.data[-1].depth
        depths = np.unique(np.concatenate((depths, [0., float(bottom)/2, float(bottom)])))
    if depths.size < 2:
        bottom_depth = updated.environment.bottom.depth
        if bottom_depth is None:
            bottom_depth = updated.environment.ssp.data[-1].depth
        depths = np.unique(np.concatenate((depths, [0.0, float(bottom_depth)])))
    updated.geometry.receivers.depths = depths.tolist()
    return updated


def _with_coupled_mode_diagnostics_grid(config: SimulationConfig, r_grid: np.ndarray) -> SimulationConfig:
    """Tabulate full-depth modes required by AT Field's coupled transfer."""

    updated = deepcopy(config)
    updated.geometry.receivers.ranges = np.asarray(r_grid, dtype=np.float64).tolist()
    bottom_depth = updated.environment.bottom.depth
    if bottom_depth is None:
        bottom_depth = updated.environment.ssp.data[-1].depth
    updated.geometry.receivers.depths = np.linspace(0.0, float(bottom_depth), 401).tolist()
    return updated


def _resample_tl_grid(
    tl_grid: np.ndarray,
    source_ranges_m: np.ndarray,
    source_depths_m: np.ndarray,
    target_ranges_m: np.ndarray,
    target_depths_m: np.ndarray,
) -> np.ndarray:
    """Interpolate a TL grid onto an explicit receiver grid.

    ``tl_grid`` may be shaped ``(depth, range)`` for a single source depth or
    ``(source_depth, depth, range)`` when Field carries a source-depth axis.
    """

    tl_grid = np.asarray(tl_grid, dtype=np.float64)
    source_ranges = np.asarray(source_ranges_m, dtype=np.float64)
    source_depths = np.asarray(source_depths_m, dtype=np.float64)
    target_ranges = np.asarray(target_ranges_m, dtype=np.float64)
    target_depths = np.asarray(target_depths_m, dtype=np.float64)

    if tl_grid.ndim == 3:
        return np.stack(
            [
                _resample_tl_grid(source_tl, source_ranges, source_depths, target_ranges, target_depths)
                for source_tl in tl_grid
            ],
            axis=0,
        )

    if tl_grid.shape != (source_depths.size, source_ranges.size):
        raise ValueError("TL grid shape must match source depth/range axes")

    range_interp = np.vstack([np.interp(target_ranges, source_ranges, row) for row in tl_grid])
    depth_interp = np.vstack(
        [np.interp(target_depths, source_depths, range_interp[:, col]) for col in range(target_ranges.size)]
    ).T
    return np.asarray(depth_interp, dtype=np.float64)


def compute_native_tl_grid(
    config: SimulationConfig,
    r_grid: np.ndarray,
    z_grid: np.ndarray,
) -> np.ndarray:
    """Compute a native Kraken TL grid shaped ``(depth, range)``."""

    result = compute_native_result(config, r_grid, z_grid)
    return _resample_tl_grid(
        result["tl_grid"],
        result["r_bins"],
        result["z_bins"],
        r_grid,
        z_grid,
    )


def compute_native_result(
    config: SimulationConfig,
    r_grid: np.ndarray,
    z_grid: np.ndarray,
) -> dict:
    """Compute native Kraken result dict on an explicit receiver grid."""

    return PyKraken(_with_receiver_grid(config, r_grid, z_grid)).run_normal_modes()


def _validate_at_frequency_identity(config, shade_frequencies, mode_profiles):
    expected = kraken_frequencies_hz(config)
    actual = np.asarray(shade_frequencies, dtype=np.float64)
    tolerance = 64 * np.finfo(np.float64).eps
    if (actual.shape != expected.shape or not np.isfinite(actual).all()
            or not np.allclose(actual, expected, rtol=tolerance, atol=0)):
        raise RuntimeError("AT SHD frequencies do not match the requested frequency sequence")
    profile_count = len(getattr(config.solver, "field_profile_ranges_km", None) or [])
    if profile_count > 1 and len(mode_profiles) != profile_count:
        raise RuntimeError("AT MOD profile count does not match the requested profile sequence")
    for profile in mode_profiles:
        modal = np.asarray([item.frequency_hz for item in profile], dtype=np.float64)
        if (modal.shape != actual.shape or not np.isfinite(modal).all()
                or not np.allclose(modal, actual, rtol=tolerance, atol=0)):
            raise RuntimeError("AT MOD frequencies do not match the SHD frequency sequence")


def run_at_tl_grid(
    config: SimulationConfig,
    r_grid: np.ndarray,
    z_grid: np.ndarray,
    *,
    at_bin_path: str | Path | None = None,
    at_timeout_s: float | None = 300.,
    literal_receiver_grid: bool = False,
    modes_only: bool = False,
    require_converged_modes: bool = False,
) -> KrakenATTLResult:
    """Run AT Kraken/KRAKENC + Field and return a comparable TL grid.

    The returned TL grid follows Kraken's native layout: ``(depth, range)``.
    """

    solver=config.solver
    if solver.mode_interpolation!="linear":
        raise ValueError("AT Field does not consume native mode_interpolation")
    if solver.closed_complex_steps!=8 or solver.closed_complex_max_iterations!=20 or solver.closed_eigen_tolerance!=1e-10 or solver.closed_complex_detour!=0.:
        raise ValueError("AT does not consume native complex closed-depth controls")
    if getattr(config.solver, "radial_transform", "asymptotic") != "asymptotic":
        raise ValueError("AT Field does not implement native exact Hankel radial_transform")

    if getattr(config.solver, "closed_depth_modes", 0):
        raise ValueError("AT Field does not consume native closed_depth_modes")
    if not isinstance(require_converged_modes,(bool,np.bool_)):
        raise TypeError("require_converged_modes must be a boolean")
    frequencies = kraken_frequencies_hz(config)
    pattern = config.geometry.source.beam_pattern
    if not modes_only and pattern is not None and len(config.geometry.source.depths) > 1:
        runs = []
        for depth in config.geometry.source.depths:
            single = deepcopy(config)
            single.geometry.source.depths = [depth]
            runs.append(run_at_tl_grid(single, r_grid, z_grid, at_bin_path=at_bin_path, at_timeout_s=at_timeout_s,
                                      literal_receiver_grid=literal_receiver_grid, modes_only=modes_only,
                                      require_converged_modes=require_converged_modes))
        first = runs[0]
        if not all(np.array_equal(item.frequency_vector_hz, first.frequency_vector_hz)
                   and np.array_equal(item.receiver_ranges_m, first.receiver_ranges_m)
                   and np.array_equal(item.receiver_depths_m, first.receiver_depths_m) for item in runs):
            raise RuntimeError("AT source pattern runs returned inconsistent frequencies or receiver grids")
        grids = tuple(np.stack([item.tl_grids_by_frequency[index] for item in runs]) for index in range(len(frequencies)))
        pressure = (tuple(np.concatenate([item.pressure_by_frequency[index] for item in runs], axis=0)
                         for index in range(len(frequencies)))
                    if all(item.pressure_by_frequency for item in runs) else ())
        return replace(first, tl_grid=grids[0], tl_grids_by_frequency=grids, pressure_by_frequency=pressure,
                       intensity_by_frequency=tuple(np.concatenate([item.intensity_by_frequency[index] for item in runs], axis=0)
                                                    for index in range(len(frequencies)))
                       if all(item.intensity_by_frequency for item in runs) else (),
                       source_depths_m=np.asarray(config.geometry.source.depths, dtype=float), source_runs=tuple(runs),
                       execution_strategy="per-source-pattern-runs")
    if len(frequencies) > 1 and ((pattern is not None and not modes_only) or len(getattr(config.solver, "field_profile_ranges_km", None) or []) > 1):
        # AT Field advances a profile after the selected frequency, not the
        # whole broadband block. Use independent original single-frequency
        # profile runs, keeping every frequency's logs and modal tables.
        runs = []
        for frequency in frequencies:
            single = deepcopy(config)
            single.frequency = float(frequency)
            single.solver.frequencies_hz = None
            runs.append(run_at_tl_grid(single, r_grid, z_grid, at_bin_path=at_bin_path, at_timeout_s=at_timeout_s,
                                      literal_receiver_grid=literal_receiver_grid, modes_only=modes_only,
                                      require_converged_modes=require_converged_modes))
        first = runs[0]
        count = len(first.mode_data_by_profile)
        if not all(len(item.mode_data_by_profile) == count
                   and np.array_equal(item.receiver_ranges_m, first.receiver_ranges_m)
                   and np.array_equal(item.receiver_depths_m, first.receiver_depths_m) for item in runs):
            raise RuntimeError("AT frequency profile runs returned inconsistent profiles or receiver grids")
        profiles = tuple(tuple(item.mode_data_by_profile[index][0] for item in runs) for index in range(count))
        actual = np.asarray([item.frequency_hz for item in runs], dtype=np.float64)
        _validate_at_frequency_identity(config, actual, profiles)
        return replace(first, frequency_vector_hz=actual, tl_grids_by_frequency=tuple(item.tl_grid for item in runs),
                       pressure_by_frequency=tuple(item.pressure_by_frequency[0] for item in runs)
                       if all(item.pressure_by_frequency for item in runs) else (),
                       intensity_by_frequency=tuple(item.intensity_by_frequency[0] for item in runs)
                       if all(item.intensity_by_frequency for item in runs) else (),
                       mode_data_by_profile=profiles, mode_data_by_frequency=profiles[0] if profiles else (),
                       execution_strategy="per-frequency-pattern-runs" if pattern is not None else "per-frequency-profile-runs",
                       frequency_runs=tuple(runs))

    field_config = _with_receiver_grid(config, r_grid, z_grid)
    # Field interpolates its modal tables at the .flp receiver depths.  Keep
    # the Kraken output table on that exact grid too; otherwise an unrelated
    # caller grid can force AT to extrapolate modes while the native solver
    # evaluates them directly at the requested depths.
    option = str(getattr(field_config.solver, "field_option", "RA") or "RA").strip().strip("'\"").upper().ljust(4)
    if option[1] == "C" and len(getattr(field_config.solver, "field_profile_ranges_km", None) or []) > 1:
        mode_config = _with_coupled_mode_diagnostics_grid(field_config, r_grid)
    else:
        mode_config = _with_mode_diagnostics_grid(field_config, r_grid, literal_receiver_grid=literal_receiver_grid)
    external = ExternalSolver(field_config, bin_path=str(at_bin_path) if at_bin_path else None, timeout_s=at_timeout_s)
    if not modes_only and not external.is_available("field"):
        raise RuntimeError(f"Legacy field executable not found in {external.bin_path}.")

    is_complex = KrakenExternal._needs_krakenc(field_config)
    exe_name = "krakenc" if is_complex else "kraken"
    if not external.is_available(exe_name):
        raise RuntimeError(f"Legacy {exe_name} executable not found in {external.bin_path}.")

    kraken_exe = external.bin_path / exe_name
    if not kraken_exe.exists():
        kraken_exe = external.bin_path / f"{exe_name}.exe"
    field_exe = external.bin_path / "field"
    if not field_exe.exists():
        field_exe = external.bin_path / "field.exe"

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        case_name = "kraken_tl_parity"
        generate_at_kraken_env(mode_config, tmp_path / f"{case_name}.env")
        if literal_receiver_grid:
            generate_at_field_flp(field_config, tmp_path / f"{case_name}.flp", literal_receiver_grid=True)
        else:
            generate_at_field_flp(field_config, tmp_path / f"{case_name}.flp")

        external.run_command([str(kraken_exe), case_name], cwd=str(tmp_path), stdin_input=f"{case_name}\n")
        prt_path = tmp_path / f"{case_name}.prt"
        kraken_log = read_at_prt(prt_path) if prt_path.exists() else None
        mod_path = tmp_path / f"{case_name}.mod"
        if kraken_log is not None and kraken_log.fatal_error_count > 0:
            detail = prt_path.read_text(errors="replace")[-2000:] if prt_path.exists() else "No Kraken print file generated."
            raise RuntimeError(f"AT {exe_name.upper()} failed before Field; no valid MOD file generated.\n{detail}")
        unresolved=[] if kraken_log is None else [message for message in kraken_log.warnings
            if "inverse" in message.lower() and "failed to converge" in message.lower()]
        if require_converged_modes and unresolved:
            raise RuntimeError("AT Kraken inverse iteration failed; modal eigenvectors are unresolved. Field was not executed.\n"+"\n".join(unresolved))
        mode_data_by_frequency = ()
        mode_data_by_profile = ()
        if mod_path.exists():
            mode_data_by_profile = tuple(
                tuple(
                    KrakenATModeData(
                        modes=np.asarray(mode_set.modes, dtype=np.complex128),
                        z_bins_m=np.asarray(mode_set.z_bins_m, dtype=np.float64),
                        wavenumbers_1pm=np.asarray(mode_set.wavenumbers_1pm, dtype=np.complex128),
                        frequency_hz=float(mode_set.frequency_hz),
                    )
                    for mode_set in profile
                )
                for profile in read_at_mod_profiles(mod_path, frequency_precision="float64")
            )
            mode_data_by_frequency = mode_data_by_profile[0] if mode_data_by_profile else ()
        at_mode_data = mode_data_by_frequency[0] if mode_data_by_frequency else None
        if modes_only:
            if not mode_data_by_profile or any(len(row) != len(frequencies) for row in mode_data_by_profile):
                raise RuntimeError("AT Kraken did not generate complete frequency-resolved modal tables")
            actual = np.asarray([item.frequency_hz for item in mode_data_by_frequency], dtype=float)
            _validate_at_frequency_identity(config, actual, mode_data_by_profile)
            return KrakenATTLResult(np.empty((0, 0)), np.asarray(r_grid), np.asarray(z_grid), kraken_log, None,
                mode_data=at_mode_data, frequency_hz=float(actual[0]), frequency_vector_hz=actual,
                mode_data_by_frequency=mode_data_by_frequency, mode_data_by_profile=mode_data_by_profile,
                source_depths_m=np.asarray(config.geometry.source.depths, dtype=float),
                execution_strategy="modal-only-at-run")
        external.run_command([str(field_exe), case_name], cwd=str(tmp_path), stdin_input=f"{case_name}\n")

        shd_path = tmp_path / f"{case_name}.shd"
        if not shd_path.exists():
            field_prt = tmp_path / "field.prt"
            if not field_prt.exists():
                field_prt = tmp_path / f"{case_name}.prt"
            prt_tail = field_prt.read_text(errors="replace")[-2000:] if field_prt.exists() else ""
            raise RuntimeError(f"AT Field did not generate {shd_path.name}.\n{prt_tail}")

        shade = read_at_shd_full(shd_path)
        frequency_vector_hz = getattr(shade, "frequency_vector_hz", None)
        pressure_frequency_full = getattr(shade, "pressure_frequency_full", None)
        if pressure_frequency_full is None:
            frequency_vector_hz = np.array([config.frequency], dtype=np.float64)
            pressure_by_frequency = (shade.pressure[0],)
        else:
            frequency_vector_hz = np.asarray(frequency_vector_hz, dtype=np.float64)
            pressure_by_frequency = pressure_frequency_full[:, 0, 0, 0]
        _validate_at_frequency_identity(config, frequency_vector_hz, mode_data_by_profile)
        tl_grids_by_frequency = []
        sampled_pressures = []
        sampled_intensities = []
        for pressure in pressure_by_frequency:
            sampled_pressures.append(_resample_tl_grid(pressure.real, shade.receiver_ranges_m, shade.receiver_depths_m, r_grid, z_grid)
                                     + 1j*_resample_tl_grid(pressure.imag, shade.receiver_ranges_m, shade.receiver_depths_m, r_grid, z_grid))
            if option[3] == "I":
                sampled_intensities.append(_resample_tl_grid(abs(pressure)**2, shade.receiver_ranges_m,
                                                             shade.receiver_depths_m, r_grid, z_grid))
            raw_tl_grid = -20.0 * np.log10(np.abs(pressure) + 1.0e-20)
            tl_grid = _resample_tl_grid(raw_tl_grid, shade.receiver_ranges_m, shade.receiver_depths_m, r_grid, z_grid)
            if tl_grid.shape[0] == 1:
                tl_grid = tl_grid[0]
            tl_grids_by_frequency.append(np.asarray(tl_grid, dtype=np.float64))
        if not tl_grids_by_frequency:
            raise RuntimeError("AT Field produced no frequency-resolved pressure grids")
        field_prt_path = tmp_path / "field.prt"
        if not field_prt_path.exists():
            field_prt_path = prt_path
        field_log = read_at_prt(field_prt_path) if field_prt_path.exists() else None
        return KrakenATTLResult(
            tl_grid=tl_grids_by_frequency[0],
            receiver_ranges_m=np.asarray(r_grid, dtype=np.float64),
            receiver_depths_m=np.asarray(z_grid, dtype=np.float64),
            kraken_log=kraken_log,
            field_log=field_log,
            mode_data=at_mode_data,
            frequency_hz=float(frequency_vector_hz[0]) if frequency_vector_hz.size else None,
            frequency_vector_hz=frequency_vector_hz,
            tl_grids_by_frequency=tuple(tl_grids_by_frequency),
            mode_data_by_frequency=mode_data_by_frequency,
            mode_data_by_profile=mode_data_by_profile,
            source_depths_m=np.asarray(shade.source_depths_m, dtype=float),
            pressure_by_frequency=tuple(sampled_pressures) if option[3] != "I" else (),
            intensity_by_frequency=tuple(sampled_intensities),
            pressure_representation="coherent-complex-pressure" if option[3] != "I" else "relative-modal-intensity",
        )


@dataclass(frozen=True)
class KrakenModeParityMetrics:
    """Native/AT modal diagnostics, including optional per-mode ``.mod`` data."""

    native_mode_count: int | None
    at_mode_count: int | None
    mode_count_delta: int | None
    wavenumber_min_error_1pm: float | None
    wavenumber_max_error_1pm: float | None
    attenuation_min_error_1pm: float | None
    attenuation_max_error_1pm: float | None
    phase_speed_min_error_mps: float | None
    phase_speed_max_error_mps: float | None
    matched_mode_count: int | None = None
    wavenumber_mae_1pm: float | None = None
    wavenumber_max_abs_error_1pm: float | None = None
    attenuation_mae_1pm: float | None = None
    attenuation_max_abs_error_1pm: float | None = None
    mode_shape_overlap_mean: float | None = None
    mode_shape_overlap_min: float | None = None
    phase_normalized_shape_error_mean: float | None = None
    phase_normalized_shape_error_max: float | None = None


def _float_or_none(value):
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return value


def kraken_benchmark_row(
    case_name: str,
    tl_metrics: KrakenTLParityMetrics,
    mode_metrics: KrakenModeParityMetrics | None = None,
    *,
    at_log: ATPRTLog | None = None,
    field_log: ATPRTLog | None = None,
) -> dict[str, int | float | str | bool | None]:
    """Flatten Kraken parity metrics into one report/CSV-friendly row."""

    row: dict[str, int | float | str | bool | None] = {
        "case": case_name,
        "kind": "kraken_tl",
        "sample_count": int(tl_metrics.sample_count),
        "tl_mae_db": _float_or_none(tl_metrics.mae_db),
        "tl_median_abs_db": _float_or_none(tl_metrics.median_abs_db),
        "tl_p90_abs_db": _float_or_none(tl_metrics.p90_abs_db),
        "tl_max_abs_db": _float_or_none(tl_metrics.max_abs_db),
        "tl_bias_db": _float_or_none(tl_metrics.bias_db),
        "tl_rmse_db": _float_or_none(tl_metrics.rmse_db),
    }
    if mode_metrics is not None:
        row.update(
            {
                "native_mode_count": mode_metrics.native_mode_count,
                "at_mode_count": mode_metrics.at_mode_count,
                "mode_count_delta": mode_metrics.mode_count_delta,
                "wavenumber_min_error_1pm": _float_or_none(mode_metrics.wavenumber_min_error_1pm),
                "wavenumber_max_error_1pm": _float_or_none(mode_metrics.wavenumber_max_error_1pm),
                "attenuation_min_error_1pm": _float_or_none(mode_metrics.attenuation_min_error_1pm),
                "attenuation_max_error_1pm": _float_or_none(mode_metrics.attenuation_max_error_1pm),
                "phase_speed_min_error_mps": _float_or_none(mode_metrics.phase_speed_min_error_mps),
                "phase_speed_max_error_mps": _float_or_none(mode_metrics.phase_speed_max_error_mps),
                "matched_mode_count": mode_metrics.matched_mode_count,
                "wavenumber_mae_1pm": _float_or_none(mode_metrics.wavenumber_mae_1pm),
                "wavenumber_max_abs_error_1pm": _float_or_none(mode_metrics.wavenumber_max_abs_error_1pm),
                "attenuation_mae_1pm": _float_or_none(mode_metrics.attenuation_mae_1pm),
                "attenuation_max_abs_error_1pm": _float_or_none(mode_metrics.attenuation_max_abs_error_1pm),
                "mode_shape_overlap_mean": _float_or_none(mode_metrics.mode_shape_overlap_mean),
                "mode_shape_overlap_min": _float_or_none(mode_metrics.mode_shape_overlap_min),
                "phase_normalized_shape_error_mean": _float_or_none(mode_metrics.phase_normalized_shape_error_mean),
                "phase_normalized_shape_error_max": _float_or_none(mode_metrics.phase_normalized_shape_error_max),
            }
        )
    if at_log is not None:
        row.update(
            {
                "at_program": at_log.program,
                "at_completed_successfully": at_log.completed_successfully,
                "at_completed_without_errors": at_log.completed_without_errors,
                "at_warning_count": at_log.warning_count,
                "at_error_count": at_log.error_count,
                "at_fatal_error_count": at_log.fatal_error_count,
                "at_cpu_time_s": _float_or_none(at_log.cpu_time_s),
                "at_mode_count": at_log.mode_count,
            }
        )
    if field_log is not None:
        row.update(
            {
                "field_program": field_log.program,
                "field_completed_successfully": field_log.completed_successfully,
                "field_completed_without_errors": field_log.completed_without_errors,
                "field_warning_count": field_log.warning_count,
                "field_error_count": field_log.error_count,
                "field_fatal_error_count": field_log.fatal_error_count,
                "field_cpu_time_s": _float_or_none(field_log.cpu_time_s),
                "field_receiver_range_count": field_log.receiver_range_count,
                "field_receiver_depth_count": field_log.receiver_depth_count,
                "field_profile_range_count": field_log.profile_range_count,
                "field_receiver_range_offset_count": field_log.receiver_range_offset_count,
            }
        )
    return row


def compare_tl_grids(
    at_tl: np.ndarray,
    native_tl: np.ndarray,
    *,
    valid_min_db: float = 0.0,
    valid_max_db: float = 119.0,
) -> KrakenTLParityMetrics:
    """Compare native Kraken and AT Field TL grids on finite active samples."""

    at_tl = np.asarray(at_tl, dtype=np.float64)
    native_tl = np.asarray(native_tl, dtype=np.float64)
    if at_tl.shape != native_tl.shape:
        raise ValueError("AT and native TL grids must have the same shape")

    mask = (
        np.isfinite(at_tl)
        & np.isfinite(native_tl)
        & (at_tl >= valid_min_db)
        & (native_tl >= valid_min_db)
        & (at_tl < valid_max_db)
        & (native_tl < valid_max_db)
    )
    signed = native_tl[mask] - at_tl[mask]
    if signed.size == 0:
        nan = float("nan")
        return KrakenTLParityMetrics(0, nan, nan, nan, nan, nan, nan)

    abs_diff = np.abs(signed)
    return KrakenTLParityMetrics(
        sample_count=int(abs_diff.size),
        mae_db=float(np.mean(abs_diff)),
        median_abs_db=float(np.median(abs_diff)),
        p90_abs_db=float(np.percentile(abs_diff, 90.0)),
        max_abs_db=float(np.max(abs_diff)),
        bias_db=float(np.mean(signed)),
        rmse_db=float(np.sqrt(np.mean(signed * signed))),
    )


def _min_max(values: np.ndarray) -> tuple[float | None, float | None]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None, None
    return float(np.min(values)), float(np.max(values))


def _attenuation_min_max(values: np.ndarray) -> tuple[float | None, float | None]:
    return _min_max(np.abs(np.asarray(values, dtype=np.float64)))


def summarize_native_modes(result: dict) -> KrakenModeSummary:
    """Summarize native Kraken modal diagnostics for AT ``.prt`` comparison."""

    wavenumbers = np.asarray(result.get("wavenumbers", []), dtype=np.complex128)
    mode_count = int(wavenumbers.size)
    wavenumber_min, wavenumber_max = _min_max(np.real(wavenumbers))

    attenuation = result.get("modal_attenuation")
    if attenuation is None:
        attenuation = np.imag(wavenumbers)
    attenuation_min, attenuation_max = _attenuation_min_max(np.asarray(attenuation, dtype=np.float64))

    phase_speeds = result.get("phase_speeds")
    phase_speed_min, phase_speed_max = _min_max(
        np.asarray(phase_speeds, dtype=np.float64) if phase_speeds is not None else np.array([])
    )

    return KrakenModeSummary(
        mode_count=mode_count,
        wavenumber_min_1pm=wavenumber_min,
        wavenumber_max_1pm=wavenumber_max,
        attenuation_min_1pm=attenuation_min,
        attenuation_max_1pm=attenuation_max,
        phase_speed_min_mps=phase_speed_min,
        phase_speed_max_mps=phase_speed_max,
    )


def summarize_prt_modes(log: ATPRTLog) -> KrakenModeSummary:
    """Summarize parsed AT Kraken/KRAKENC mode metadata from ``ATPRTLog``."""

    attenuation_min, attenuation_max = _attenuation_min_max(
        np.asarray(
            [
                value
                for value in (log.mode_attenuation_min_1pm, log.mode_attenuation_max_1pm)
                if value is not None
            ],
            dtype=np.float64,
        )
    )
    return KrakenModeSummary(
        mode_count=log.mode_count,
        wavenumber_min_1pm=log.mode_wavenumber_min_1pm,
        wavenumber_max_1pm=log.mode_wavenumber_max_1pm,
        attenuation_min_1pm=attenuation_min,
        attenuation_max_1pm=attenuation_max,
        phase_speed_min_mps=log.mode_phase_speed_min_mps,
        phase_speed_max_mps=log.mode_phase_speed_max_mps,
    )


def _diff(native_value: float | None, at_value: float | None) -> float | None:
    if native_value is None or at_value is None:
        return None
    return float(native_value - at_value)


def compare_mode_summaries(
    native_summary: KrakenModeSummary,
    at_summary: KrakenModeSummary,
) -> KrakenModeParityMetrics:
    """Compare native and AT mode summary ranges."""

    mode_count_delta = None
    if native_summary.mode_count is not None and at_summary.mode_count is not None:
        mode_count_delta = int(native_summary.mode_count - at_summary.mode_count)

    return KrakenModeParityMetrics(
        native_mode_count=native_summary.mode_count,
        at_mode_count=at_summary.mode_count,
        mode_count_delta=mode_count_delta,
        wavenumber_min_error_1pm=_diff(native_summary.wavenumber_min_1pm, at_summary.wavenumber_min_1pm),
        wavenumber_max_error_1pm=_diff(native_summary.wavenumber_max_1pm, at_summary.wavenumber_max_1pm),
        attenuation_min_error_1pm=_diff(native_summary.attenuation_min_1pm, at_summary.attenuation_min_1pm),
        attenuation_max_error_1pm=_diff(native_summary.attenuation_max_1pm, at_summary.attenuation_max_1pm),
        phase_speed_min_error_mps=_diff(native_summary.phase_speed_min_mps, at_summary.phase_speed_min_mps),
        phase_speed_max_error_mps=_diff(native_summary.phase_speed_max_mps, at_summary.phase_speed_max_mps),
    )


def compare_native_modes_to_prt(result: dict, log: ATPRTLog) -> KrakenModeParityMetrics:
    """Compare native Kraken modal diagnostics against parsed AT ``.prt`` metadata."""

    return compare_mode_summaries(summarize_native_modes(result), summarize_prt_modes(log))


def _resample_complex_mode(mode: np.ndarray, depths_m: np.ndarray, target_depths_m: np.ndarray) -> np.ndarray:
    """Linearly resample a complex mode vector onto a common depth axis."""

    depths = np.asarray(depths_m, dtype=np.float64)
    values = np.asarray(mode, dtype=np.complex128)
    target = np.asarray(target_depths_m, dtype=np.float64)
    order = np.argsort(depths)
    depths = depths[order]
    values = values[order]
    return np.interp(target, depths, values.real) + 1j * np.interp(target, depths, values.imag)


def _mode_shape_overlap_and_error(
    native_mode: np.ndarray,
    native_depths_m: np.ndarray,
    at_mode: np.ndarray,
    at_depths_m: np.ndarray,
) -> tuple[float | None, float | None]:
    """Return phase/scale-invariant overlap and relative mode-shape error."""

    native_depths = np.asarray(native_depths_m, dtype=np.float64)
    at_depths = np.asarray(at_depths_m, dtype=np.float64)
    lower = max(float(np.min(native_depths)), float(np.min(at_depths)))
    upper = min(float(np.max(native_depths)), float(np.max(at_depths)))
    # AT stores modes only at tabulated source/receiver depths.  Sampling the
    # native mode at those physical points avoids measuring an interpolation
    # artifact from expanding AT's sparse output onto the native solve mesh.
    shared_depths = at_depths[(at_depths >= lower) & (at_depths <= upper)]
    if shared_depths.size < 2:
        return None, None

    native_values = _resample_complex_mode(native_mode, native_depths, shared_depths)
    at_values = _resample_complex_mode(at_mode, at_depths, shared_depths)
    native_norm = float(np.linalg.norm(native_values))
    at_norm = float(np.linalg.norm(at_values))
    if native_norm == 0.0 or at_norm == 0.0:
        return None, None

    overlap = float(np.abs(np.vdot(native_values, at_values)) / (native_norm * at_norm))
    overlap = min(max(overlap, 0.0), 1.0)
    # The least-squares complex scale removes arbitrary mode normalization and phase.
    scale = np.vdot(at_values, native_values) / np.vdot(at_values, at_values)
    error = float(np.linalg.norm(native_values - scale * at_values) / native_norm)
    return overlap, error


def compare_native_modes_to_at_mod(
    result: dict,
    at_mode_data: KrakenATModeData,
    *,
    at_log: ATPRTLog | None = None,
) -> KrakenModeParityMetrics:
    """Compare individual native modes with AT's binary ``.mod`` output.

    Modes are paired by real wavenumber order.  Each mode-shape comparison is
    invariant to the arbitrary complex phase and normalization used by modal
    solvers, so it measures the physical shape rather than file conventions.
    """

    summary_metrics = (
        compare_native_modes_to_prt(result, at_log)
        if at_log is not None
        else compare_mode_summaries(summarize_native_modes(result), KrakenModeSummary(None, None, None, None, None, None, None))
    )
    native_wavenumbers = np.asarray(result.get("wavenumbers", []), dtype=np.complex128)
    native_modes = np.asarray(result.get("modes", []), dtype=np.complex128)
    native_depths = np.asarray(result.get("z_bins_mod", []), dtype=np.float64)
    at_wavenumbers = np.asarray(at_mode_data.wavenumbers_1pm, dtype=np.complex128)
    at_modes = np.asarray(at_mode_data.modes, dtype=np.complex128)

    mode_count = min(native_wavenumbers.size, native_modes.shape[0] if native_modes.ndim == 2 else 0, at_modes.shape[0])
    if mode_count == 0 or native_depths.size == 0 or at_mode_data.z_bins_m.size == 0:
        return summary_metrics

    native_order = np.argsort(np.real(native_wavenumbers))[:mode_count]
    if at_wavenumbers.size >= at_modes.shape[0]:
        at_order = np.argsort(np.real(at_wavenumbers))[:mode_count]
        paired_at_wavenumbers = at_wavenumbers[at_order]
    else:
        at_order = np.arange(mode_count)
        paired_at_wavenumbers = np.array([], dtype=np.complex128)

    overlaps: list[float] = []
    shape_errors: list[float] = []
    for native_index, at_index in zip(native_order, at_order):
        # KRAKENC's .mod phasors are the complex conjugate of the convention
        # used by the native field synthesis (matching its wavenumber sign).
        overlap, shape_error = _mode_shape_overlap_and_error(
            native_modes[native_index], native_depths, np.conj(at_modes[at_index]), at_mode_data.z_bins_m
        )
        if overlap is not None and shape_error is not None:
            overlaps.append(overlap)
            shape_errors.append(shape_error)

    kwargs: dict[str, int | float | None] = {
        # A broadband .prt summarizes only its first modal solve, whereas the
        # .mod table is emitted once per frequency.  Use the compared tables
        # for counts so later frequency reports do not inherit that first-row
        # log count.
        "native_mode_count": int(native_wavenumbers.size),
        "at_mode_count": int(at_modes.shape[0]),
        "mode_count_delta": int(native_wavenumbers.size - at_modes.shape[0]),
        "matched_mode_count": int(mode_count),
        "mode_shape_overlap_mean": float(np.mean(overlaps)) if overlaps else None,
        "mode_shape_overlap_min": float(np.min(overlaps)) if overlaps else None,
        "phase_normalized_shape_error_mean": float(np.mean(shape_errors)) if shape_errors else None,
        "phase_normalized_shape_error_max": float(np.max(shape_errors)) if shape_errors else None,
    }
    if paired_at_wavenumbers.size == mode_count:
        # Imaginary wavenumber signs are convention-dependent.  Compare the
        # real propagation roots here and attenuation magnitudes below.
        wavenumber_errors = np.real(native_wavenumbers[native_order]) - np.real(paired_at_wavenumbers)
        attenuation_errors = np.abs(np.imag(native_wavenumbers[native_order])) - np.abs(
            np.imag(paired_at_wavenumbers)
        )
        kwargs.update(
            {
                "wavenumber_mae_1pm": float(np.mean(np.abs(wavenumber_errors))),
                "wavenumber_max_abs_error_1pm": float(np.max(np.abs(wavenumber_errors))),
                "attenuation_mae_1pm": float(np.mean(np.abs(attenuation_errors))),
                "attenuation_max_abs_error_1pm": float(np.max(np.abs(attenuation_errors))),
            }
        )
    return replace(summary_metrics, **kwargs)


def run_kraken_tl_parity(
    config: SimulationConfig,
    r_grid: np.ndarray,
    z_grid: np.ndarray,
    *,
    at_bin_path: str | Path | None = None,
    case_name: str = "kraken-tl-parity",
) -> KrakenTLParityReport:
    """Run native Kraken and AT Kraken/Field, returning metrics plus report row data."""

    frequencies = getattr(config.solver, "frequencies_hz", None)
    if frequencies is not None and len(frequencies) > 1:
        raise ValueError("Use run_kraken_broadband_tl_parity for a Kraken frequencies_hz sweep")

    native_result = compute_native_result(config, r_grid, z_grid)
    native_tl = _resample_tl_grid(
        native_result["tl_grid"],
        native_result["r_bins"],
        native_result["z_bins"],
        r_grid,
        z_grid,
    )
    at_result = run_at_tl_grid(config, r_grid, z_grid, at_bin_path=at_bin_path)
    tl_metrics = compare_tl_grids(at_result.tl_grid, native_tl)

    at_log = at_result.kraken_log or at_result.field_log
    if at_result.mode_data is not None:
        mode_metrics = compare_native_modes_to_at_mod(native_result, at_result.mode_data, at_log=at_log)
    else:
        mode_metrics = compare_native_modes_to_prt(native_result, at_log) if at_log is not None else None
    row = kraken_benchmark_row(case_name, tl_metrics, mode_metrics, at_log=at_log, field_log=at_result.field_log)
    return KrakenTLParityReport(
        tl_metrics=tl_metrics,
        mode_metrics=mode_metrics,
        at_result=at_result,
        benchmark_row=row,
    )


def run_kraken_broadband_tl_parity(
    config: SimulationConfig,
    r_grid: np.ndarray,
    z_grid: np.ndarray,
    *,
    at_bin_path: str | Path | None = None,
    case_name: str = "kraken-broadband-tl-parity",
) -> KrakenBroadbandTLParityReport:
    """Compare every native broadband mode set against one AT Kraken/Field run."""

    at_result = run_at_tl_grid(config, r_grid, z_grid, at_bin_path=at_bin_path)
    frequencies = np.asarray(at_result.frequency_vector_hz, dtype=np.float64)
    if frequencies.size == 0 or len(at_result.tl_grids_by_frequency) != frequencies.size:
        raise RuntimeError("AT broadband run did not return a TL grid for every frequency")
    if at_result.mode_data_by_frequency and len(at_result.mode_data_by_frequency) != frequencies.size:
        raise RuntimeError("AT broadband run did not return a mode set for every frequency")

    reports = []
    for index, frequency in enumerate(frequencies):
        frequency_config = deepcopy(config)
        frequency_config.frequency = float(frequency)
        frequency_config.solver.frequencies_hz = None
        native_result = compute_native_result(frequency_config, r_grid, z_grid)
        native_tl = _resample_tl_grid(
            native_result["tl_grid"],
            native_result["r_bins"],
            native_result["z_bins"],
            r_grid,
            z_grid,
        )
        mode_data = at_result.mode_data_by_frequency[index] if at_result.mode_data_by_frequency else None
        frequency_result = replace(
            at_result,
            tl_grid=at_result.tl_grids_by_frequency[index],
            mode_data=mode_data,
            frequency_hz=float(frequency),
        )
        tl_metrics = compare_tl_grids(frequency_result.tl_grid, native_tl)
        at_log = frequency_result.kraken_log or frequency_result.field_log
        mode_metrics = (
            compare_native_modes_to_at_mod(native_result, mode_data, at_log=at_log)
            if mode_data is not None
            else (compare_native_modes_to_prt(native_result, at_log) if at_log is not None else None)
        )
        row = kraken_benchmark_row(
            f"{case_name}-{float(frequency):.9g}Hz",
            tl_metrics,
            mode_metrics,
            at_log=at_log,
            field_log=frequency_result.field_log,
        )
        reports.append(
            KrakenTLParityReport(
                tl_metrics=tl_metrics,
                mode_metrics=mode_metrics,
                at_result=frequency_result,
                benchmark_row=row,
            )
        )
    return KrakenBroadbandTLParityReport(frequencies_hz=frequencies, reports=tuple(reports))


def run_kraken_benchmark_matrix(
    cases: list[KrakenBenchmarkCase] | tuple[KrakenBenchmarkCase, ...],
    *,
    at_bin_path: str | Path | None = None,
    thresholds: BenchmarkThresholds | None = None,
) -> KrakenBenchmarkMatrix:
    """Run multiple Kraken/Field parity cases and collect report rows."""

    reports: list[KrakenTLParityReport] = []
    rows: list[dict[str, int | float | str | bool | None]] = []
    for case in cases:
        r_grid = (
            np.asarray(case.r_grid, dtype=np.float64)
            if case.r_grid is not None
            else np.asarray(case.config.geometry.receivers.ranges, dtype=np.float64)
        )
        z_grid = (
            np.asarray(case.z_grid, dtype=np.float64)
            if case.z_grid is not None
            else np.asarray(case.config.geometry.receivers.depths, dtype=np.float64)
        )
        report = run_kraken_tl_parity(
            case.config,
            r_grid,
            z_grid,
            at_bin_path=at_bin_path if at_bin_path is not None else case.at_bin_path,
            case_name=case.name,
        )
        reports.append(report)
        row = dict(report.benchmark_row)
        row["benchmark_threshold_source"] = "case" if case.thresholds is not None else (
            "suite" if thresholds is not None else "none"
        )
        rows.append(row)
    if thresholds is None and all(case.thresholds is None for case in cases):
        matrix_rows = tuple(rows)
    elif all(case.thresholds is None for case in cases):
        matrix_rows = evaluate_benchmark_rows(rows, thresholds)
    else:
        matrix_rows = tuple(
            evaluate_benchmark_rows([row], case.thresholds or thresholds)[0]
            if (case.thresholds or thresholds) is not None
            else row
            for row, case in zip(rows, cases)
        )
    return KrakenBenchmarkMatrix(reports=tuple(reports), rows=matrix_rows)


__all__ = [
    "BenchmarkThresholds",
    "KrakenATTLResult",
    "KrakenATModeData",
    "KrakenBroadbandTLParityReport",
    "KrakenBenchmarkCase",
    "KrakenBenchmarkMatrix",
    "KrakenModeParityMetrics",
    "KrakenModeSummary",
    "KrakenTLParityMetrics",
    "KrakenTLParityReport",
    "compare_mode_summaries",
    "compare_native_modes_to_at_mod",
    "compare_native_modes_to_prt",
    "compare_tl_grids",
    "compute_native_result",
    "compute_native_tl_grid",
    "kraken_benchmark_row",
    "run_at_tl_grid",
    "run_kraken_broadband_tl_parity",
    "run_kraken_benchmark_matrix",
    "run_kraken_tl_parity",
    "summarize_native_modes",
    "summarize_prt_modes",
]
