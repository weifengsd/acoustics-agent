"""Utilities for comparing native Bellhop TL grids against AT ``.shd`` output."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import tempfile

import numpy as np

from pyacoustics.schema import SimulationConfig
from pyacoustics.solvers.bellhop.beam import (
    compute_tl_field_hat_coherent,
    compute_tl_field_coherent,
    compute_tl_field_hat_incoherent,
    compute_tl_field_hat_semicoherent,
    compute_tl_field_incoherent,
    compute_tl_field_simple_gaussian_coherent,
    compute_tl_field_semicoherent,
    compute_tl_field_cerveny_ray_centered,
    compute_tl_field_cerveny_cartesian,
)
from pyacoustics.solvers.bellhop.core import PyBellhop
from pyacoustics.solvers.attenuation import volume_attenuation_db_per_km
from pyacoustics.solvers.external import ExternalSolver
from pyacoustics.solvers.external_io import generate_at_bellhop_env, read_at_prt, read_at_shd_full


@dataclass(frozen=True)
class TLParityMetrics:
    """Summary metrics for a TL grid comparison."""

    sample_count: int
    mae_db: float
    median_abs_db: float
    p90_abs_db: float
    max_abs_db: float
    bias_db: float
    rmse_db: float


def _float_or_none(value):
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return value


def _raise_for_at_prt_errors(prt_path: Path) -> None:
    if not prt_path.exists():
        return
    log = read_at_prt(prt_path)
    if not log.errors:
        return
    context: list[str] = []
    for idx, line in enumerate(log.lines):
        if "fatal" not in line.lower() and "error" not in line.lower():
            continue
        for context_line in log.lines[idx : idx + 4]:
            stripped = context_line.strip()
            if stripped and stripped not in context:
                context.append(stripped)
        break
    message = "; ".join(context or log.errors[-3:])
    raise RuntimeError(f"AT Bellhop TL run failed: {message}")


def tl_benchmark_row(
    case_name: str,
    metrics: TLParityMetrics,
    *,
    run_type: str | None = None,
) -> dict[str, int | float | str | None]:
    """Flatten Bellhop TL parity metrics into one report/CSV-friendly row."""

    return {
        "case": case_name,
        "run_type": run_type.upper() if run_type is not None else None,
        "sample_count": int(metrics.sample_count),
        "tl_mae_db": _float_or_none(metrics.mae_db),
        "tl_median_abs_db": _float_or_none(metrics.median_abs_db),
        "tl_p90_abs_db": _float_or_none(metrics.p90_abs_db),
        "tl_max_abs_db": _float_or_none(metrics.max_abs_db),
        "tl_bias_db": _float_or_none(metrics.bias_db),
        "tl_rmse_db": _float_or_none(metrics.rmse_db),
    }


def run_at_tl_grid(
    config: SimulationConfig,
    r_grid: np.ndarray,
    z_grid: np.ndarray,
    *,
    run_type: str = "C",
    at_bin_path: str | Path | None = None,
) -> np.ndarray:
    """Run AT Bellhop TL mode and return a grid shaped ``(range, depth)``."""

    run_type = run_type.upper()
    if run_type not in {"C", "I", "S"}:
        raise ValueError("run_type must be one of 'C', 'I', or 'S'")

    external = ExternalSolver(config, bin_path=str(at_bin_path) if at_bin_path else None)
    if not external.is_available("bellhop"):
        raise RuntimeError(f"Legacy bellhop executable not found in {external.bin_path}.")

    exe_path = external.bin_path / "bellhop"
    if not exe_path.exists():
        exe_path = external.bin_path / "bellhop.exe"

    at_config = deepcopy(config)
    at_config.geometry.receivers.ranges = np.asarray(r_grid, dtype=np.float64).tolist()
    at_config.geometry.receivers.depths = np.asarray(z_grid, dtype=np.float64).tolist()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        env_path = tmp_path / "tl_parity.env"
        generate_at_bellhop_env(at_config, env_path, run_type=run_type)
        external.run_command([str(exe_path), "tl_parity"], cwd=str(tmp_path))
        prt_path = tmp_path / "tl_parity.prt"
        _raise_for_at_prt_errors(prt_path)
        try:
            shade = read_at_shd_full(tmp_path / "tl_parity.shd")
        except ValueError as exc:
            _raise_for_at_prt_errors(prt_path)
            raise RuntimeError(f"AT Bellhop TL run produced an unreadable .shd file: {exc}") from exc
        pressure = shade.pressure[0]
        tl = -20.0 * np.log10(np.abs(pressure) + 1.0e-20)
        if tl.shape[0] == 1:
            return tl[0].T
        return tl.transpose(0, 2, 1)


def compute_native_tl_grid(
    config: SimulationConfig,
    r_grid: np.ndarray,
    z_grid: np.ndarray,
    *,
    run_type: str = "C",
) -> np.ndarray:
    """Compute native Gaussian-beam TL for coherent or intensity modes."""

    run_type = run_type.upper()
    if run_type not in {"C", "I", "S"}:
        raise ValueError("run_type must be one of 'C', 'I', or 'S'")

    native_config = deepcopy(config)
    native_config.geometry.receivers.ranges = np.asarray(r_grid, dtype=np.float64).tolist()
    native_config.geometry.receivers.depths = np.asarray(z_grid, dtype=np.float64).tolist()

    volume_attenuation = volume_attenuation_db_per_km(native_config.environment, native_config.frequency)
    use_thorp = False
    beam_type = getattr(native_config.solver, "beam_type", "default")
    if beam_type == "geometric_gaussian_ray_centered" or (beam_type == "simple_gaussian" and run_type != "C"):
        raise NotImplementedError(f"{beam_type} has no native {run_type} field implementation; no Cartesian fallback")
    if beam_type == "geometric_hat_ray_centered":
        from pyacoustics.simulation import Simulation
        sim = Simulation(native_config)
        compute = {"C":sim.compute_coherent_tl, "I":sim.compute_incoherent_tl,
                   "S":sim.compute_semicoherent_tl}[run_type]
        return compute(r_grid=np.asarray(r_grid, dtype=float), z_grid=np.asarray(z_grid, dtype=float))
    line_source = getattr(native_config.solver, "source_type", "point") == "line"
    use_hat_kernel = beam_type in {"default", "geometric_hat"}
    is_cerveny_ray_centered = beam_type == "cerveny_ray_centered"
    is_cerveny_cartesian = beam_type == "cerveny_cartesian"
    solver = PyBellhop(native_config)
    if solver.has_water_loss:
        volume_attenuation = 0.0
    source_depths = np.asarray(native_config.geometry.source.depths, dtype=np.float64)
    tl_by_source = []

    for source_depth in source_depths:
        beam_data = solver.run_beam_tracing(source_depth=float(source_depth))
        d_alpha = beam_data["d_alpha"]
        args = (
            np.asarray(r_grid, dtype=np.float64),
            np.asarray(z_grid, dtype=np.float64),
            beam_data["ray_r"],
            beam_data["ray_z"],
            beam_data["ray_c"],
            beam_data["ray_tau"],
            beam_data["ray_q"],
            beam_data["ray_amp"],
            beam_data["ray_npts"],
            beam_data["ray_alphas"],
            native_config.frequency,
            beam_data["c_src"],
            d_alpha,
        )
        if is_cerveny_ray_centered:
            tl_by_source.append(
                compute_tl_field_cerveny_ray_centered(
                    np.asarray(r_grid, dtype=np.float64),
                    np.asarray(z_grid, dtype=np.float64),
                    beam_data["ray_r"], beam_data["ray_z"], beam_data["ray_c"], beam_data["ray_tau"],
                    beam_data["ray_p"], beam_data["ray_q"],
                    beam_data["ray_p_secondary"], beam_data["ray_q_secondary"],
                    beam_data["ray_amp"], beam_data["ray_phase"], beam_data["ray_npts"], beam_data["ray_alphas"],
                    native_config.frequency, beam_data["c_src"], d_alpha,
                    width=getattr(native_config.solver, "cerveny_width", "M"),
                    epsilon_multiplier=float(getattr(native_config.solver, "cerveny_epsilon_multiplier", 1.0)),
                    loop_range_km=float(getattr(native_config.solver, "cerveny_loop_range_km", 25.0)),
                    beam_window=int(getattr(native_config.solver, "cerveny_beam_window", 5)),
                    num_images=int(getattr(native_config.solver, "cerveny_num_images", 1)),
                    component=getattr(native_config.solver, "cerveny_component", "P"),
                    source_dc_dz=beam_data["source_dc_dz"],
                    ray_xi=beam_data["ray_xi"], ray_zeta=beam_data["ray_zeta"],
                    ray_top_bnc=beam_data["ray_top_bnc"], ray_bot_bnc=beam_data["ray_bot_bnc"],
                    reflection_phase_in_amplitude=True,
                    surface_depth=float(native_config.environment.surface.depth or 0.0),
                    bottom_depth=float(native_config.environment.bottom.depth or 0.0),
                    line_source=line_source,
                    volume_attenuation_db_per_km=volume_attenuation,
                    coherent=run_type == "C",
                    semicoherent=run_type == "S",
                    source_depth=float(source_depth),
                )
            )
        elif is_cerveny_cartesian:
            tl_by_source.append(
                compute_tl_field_cerveny_cartesian(
                    np.asarray(r_grid, dtype=np.float64),
                    np.asarray(z_grid, dtype=np.float64),
                    beam_data["ray_r"], beam_data["ray_z"], beam_data["ray_c"], beam_data["ray_tau"],
                    beam_data["ray_xi"], beam_data["ray_zeta"],
                    beam_data["ray_p"], beam_data["ray_q"],
                    beam_data["ray_p_secondary"], beam_data["ray_q_secondary"],
                    beam_data["ray_dc_dr"], beam_data["ray_dc_dz"],
                    beam_data["ray_amp"], beam_data["ray_phase"], beam_data["ray_npts"], beam_data["ray_alphas"],
                    native_config.frequency, beam_data["c_src"], d_alpha,
                    ray_top_bnc=beam_data["ray_top_bnc"], ray_bot_bnc=beam_data["ray_bot_bnc"],
                    reflection_phase_in_amplitude=True,
                    width=getattr(native_config.solver, "cerveny_width", "M"),
                    epsilon_multiplier=float(getattr(native_config.solver, "cerveny_epsilon_multiplier", 1.0)),
                    loop_range_km=float(getattr(native_config.solver, "cerveny_loop_range_km", 25.0)),
                    beam_window=int(getattr(native_config.solver, "cerveny_beam_window", 5)),
                    num_images=int(getattr(native_config.solver, "cerveny_num_images", 1)),
                    component=getattr(native_config.solver, "cerveny_component", "P"),
                    source_dc_dz=beam_data["source_dc_dz"],
                    surface_depth=float(native_config.environment.surface.depth or 0.0),
                    bottom_depth=float(native_config.environment.bottom.depth or 0.0),
                    line_source=line_source,
                    volume_attenuation_db_per_km=volume_attenuation,
                    coherent=run_type == "C",
                    semicoherent=run_type == "S",
                    source_depth=float(source_depth),
                )
            )
        elif run_type == "C":
            if use_hat_kernel:
                tl_by_source.append(
                    compute_tl_field_hat_coherent(
                        *args,
                        use_thorp=use_thorp,
                        line_source=line_source,
                        volume_attenuation_db_per_km=volume_attenuation,
                    )
                )
            elif beam_type == "simple_gaussian":
                tl_by_source.append(
                    compute_tl_field_simple_gaussian_coherent(
                        np.asarray(r_grid, dtype=np.float64),
                        np.asarray(z_grid, dtype=np.float64),
                        beam_data["ray_r"],
                        beam_data["ray_z"],
                        beam_data["ray_tau"],
                        beam_data["ray_amp"],
                        beam_data["ray_phase"],
                        beam_data["ray_q"],
                        beam_data["ray_npts"],
                        beam_data["ray_alphas"],
                        native_config.frequency,
                        beam_data["c_src"],
                        d_alpha,
                        float(solver.h),
                        line_source=line_source,
                        volume_attenuation_db_per_km=volume_attenuation,
                    )
                )
            else:
                tl_by_source.append(
                    compute_tl_field_coherent(
                        *args,
                        use_thorp=use_thorp,
                        line_source=line_source,
                        volume_attenuation_db_per_km=volume_attenuation,
                    )
                )
        elif run_type == "S":
            if use_hat_kernel:
                tl_by_source.append(
                    compute_tl_field_hat_semicoherent(
                        *args,
                        float(source_depth),
                        use_thorp=use_thorp,
                        line_source=line_source,
                        volume_attenuation_db_per_km=volume_attenuation,
                    )
                )
            else:
                tl_by_source.append(
                    compute_tl_field_semicoherent(
                        *args,
                        float(source_depth),
                        use_thorp=use_thorp,
                        line_source=line_source,
                        volume_attenuation_db_per_km=volume_attenuation,
                    )
                )
        elif use_hat_kernel:
            tl_by_source.append(
                compute_tl_field_hat_incoherent(
                    *args,
                    use_thorp=use_thorp,
                    line_source=line_source,
                    volume_attenuation_db_per_km=volume_attenuation,
                )
            )
        else:
            tl_by_source.append(
                compute_tl_field_incoherent(
                    *args,
                    use_thorp=use_thorp,
                    line_source=line_source,
                    volume_attenuation_db_per_km=volume_attenuation,
                )
            )

        del args, beam_data
    if source_depths.size == 1:
        return tl_by_source[0]
    return np.stack(tl_by_source, axis=0)


def compare_tl_grids(
    at_tl: np.ndarray,
    native_tl: np.ndarray,
    *,
    valid_min_db: float = 0.0,
    valid_max_db: float = 119.0,
) -> TLParityMetrics:
    """Compare TL grids on finite, active water-column samples."""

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
        return TLParityMetrics(0, nan, nan, nan, nan, nan, nan)

    diffs = np.abs(signed)
    return TLParityMetrics(
        sample_count=int(diffs.size),
        mae_db=float(np.mean(diffs)),
        median_abs_db=float(np.median(diffs)),
        p90_abs_db=float(np.percentile(diffs, 90.0)),
        max_abs_db=float(np.max(diffs)),
        bias_db=float(np.mean(signed)),
        rmse_db=float(np.sqrt(np.mean(signed * signed))),
    )
