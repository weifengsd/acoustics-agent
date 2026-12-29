"""Scene construction, physics pre-flight validation, and adaptive solver routing."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

import numpy as np

from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import ForwardScenario, RunGrid
from pyacoustics.models import MODEL_CATALOG, MODEL_PROVIDERS
from pyacoustics.schema import (
    BoundaryCondition,
    EnvironmentModel,
    ReceiverModel,
    SSPLayer,
    SSPModel,
    SourceModel,
)
from pyacoustics.agent_tools.contracts import ToolResult, classify_exception


KNOWN_MODEL_LIMITATIONS: dict[str, list[str]] = {
    "bellhop": [
        "High-frequency ray/beam approximation; accuracy degrades at low frequency (H/lambda < 5) and near caustics.",
        "Native 2D Bellhop requires constant water density 1.0 g/cm^3 and does not model boundary roughness/scattering.",
    ],
    "bellhop3d": [
        "Canonical 7-axis 3D ray/beam solver; supports multi-core FP64 parallelization via Numba prange.",
        "Does not model boundary roughness/scattering or variable water density; upstream AT-2026 grain-size/province strict thresholds remain tracked in A3.",
    ],
    "kraken": [
        "Default phase-speed band [min(c_water), bottom.c_p] omits high-angle leaky/continuum energy in shallow near-field; set phase_speed_limits and radial_transform='hankel' when needed.",
        "Does not model open continuous spectrum or full non-Hermitian range-dependent coupling.",
    ],
    "snap": [
        "Bound-pole normal-mode sum only; omits continuous/leaky spectrum (e.g. munk50 shadow-zone P95 ~8.96 dB vs OAST).",
    ],
    "snaprd": [
        "Range-independent common scene is bit-identical to SNAP; strong range-dependent mode coupling is outside current verification scope.",
    ],
    "prosim": [
        "Common 2D entry delegates to SNAPRD (shared kernel, not an independent oracle).",
    ],
    "ramgeo": [
        "1000 Hz deep-ocean Munk depth-axis convergence remains open (audit item A5); validate depth_step_m and pade_terms at high frequency.",
    ],
    "oast": [
        "Full-wave wavenumber integration anchor for c-linear common scenes; high-frequency infinite spectral tail remains tracked.",
    ],
    "orca": [
        "Common fluid spectral branch shares OAST (-conj(OAST)); not an independent oracle relative to OAST.",
    ],
    "gama": [
        "Supports isovelocity fast path and stratified 3-leg Snell-slowness multicycle solver; high-frequency ray approximation.",
    ],
    "oasr": ["Reflection loss (dB vs grazing angle/frequency), not propagation TL."],
    "popp": ["Reverberation level (dB vs time), not propagation TL."],
    "tpem": ["Electromagnetic parabolic equation (EM path loss/clutter), not underwater acoustic TL."],
    "field3d": ["External Acoustics Toolbox runtime only; no native Python 3D modal implementation."],
}

COMMON_2D_TL_MODELS = ("bellhop", "kraken", "snap", "snaprd", "prosim", "ramgeo", "oast", "orca", "gama")
AVAILABLE_BENCHMARKS = ("pekeris100", "munk50")


def list_models() -> ToolResult:
    """Return structured catalog of registered models, providers, and known limitations."""
    models = []
    for name, (family, implementation, scope) in MODEL_CATALOG.items():
        providers = list(MODEL_PROVIDERS.get(name, ()))
        models.append(
            {
                "name": name,
                "family": family,
                "implementation": implementation,
                "scope": scope,
                "providers": providers,
                "common_2d_tl": name in COMMON_2D_TL_MODELS,
                "known_limitations": KNOWN_MODEL_LIMITATIONS.get(name, []),
            }
        )
    return ToolResult(
        ok=True,
        tool="list_models",
        data={
            "count": len(models),
            "common_2d_tl_models": list(COMMON_2D_TL_MODELS),
            "models": models,
        },
    )


def list_benchmarks() -> ToolResult:
    """Return available built-in canonical ocean benchmark scenes."""
    entries = []
    for name in AVAILABLE_BENCHMARKS:
        scene = ocean_case(name)
        speeds = [layer.c for layer in scene.environment.ssp.data]
        entries.append(
            {
                "name": name,
                "frequency_hz": float(scene.frequency_hz),
                "water_depth_m": float(scene.environment.bottom.depth),
                "ssp_points": len(scene.environment.ssp.data),
                "ssp_speed_range_mps": [float(min(speeds)), float(max(speeds))],
                "bottom_c_p_mps": float(scene.environment.bottom.c_p),
                "bottom_density_g_cm3": float(scene.environment.bottom.density),
                "bottom_attenuation_p_db_per_lambda": float(scene.environment.bottom.attenuation_p or 0.0),
                "source_depths_m": [float(d) for d in scene.source.depths],
                "receiver_depths_m": [float(d) for d in scene.run_grid.depths_m],
                "receiver_range_m": [
                    float(scene.run_grid.ranges_m[0]),
                    float(scene.run_grid.ranges_m[-1]),
                ],
                "num_ranges": len(scene.run_grid.ranges_m),
            }
        )
    return ToolResult(
        ok=True,
        tool="list_benchmarks",
        data={"count": len(entries), "benchmarks": entries},
    )


def build_scene(spec: dict[str, Any] | ForwardScenario) -> ForwardScenario:
    """Construct a ForwardScenario from a benchmark name or structured dictionary."""
    if isinstance(spec, ForwardScenario):
        return deepcopy(spec)
    if not isinstance(spec, dict):
        raise TypeError("Scene specification must be a dict or ForwardScenario")

    if "benchmark" in spec and spec["benchmark"]:
        scene = ocean_case(str(spec["benchmark"]))
        env = deepcopy(scene.environment)
        frequency_hz = float(spec.get("frequency_hz", scene.frequency_hz))
        source_depths = [float(d) for d in spec.get("source_depths_m", scene.source.depths)]
        rx_depths = [float(d) for d in spec.get("receiver_depths_m", scene.run_grid.depths_m)]
        if "ranges_m" in spec:
            ranges = [float(r) for r in spec["ranges_m"]]
        elif "range_min_m" in spec and "range_max_m" in spec:
            r_min = float(spec["range_min_m"])
            r_max = float(spec["range_max_m"])
            r_step = float(spec.get("range_step_m", (r_max - r_min) / max(len(scene.run_grid.ranges_m) - 1, 1)))
            if r_step <= 0:
                raise ValueError("range_step_m must be positive")
            ranges = np.arange(r_min, r_max + 0.5 * r_step, r_step, dtype=float).tolist()
        else:
            ranges = [float(r) for r in scene.run_grid.ranges_m]

        if "bottom_c_p_mps" in spec:
            env.bottom.c_p = float(spec["bottom_c_p_mps"])
        if "bottom_density_g_cm3" in spec:
            env.bottom.density = float(spec["bottom_density_g_cm3"])
        if "bottom_attenuation_p_db_per_lambda" in spec:
            env.bottom.attenuation_p = float(spec["bottom_attenuation_p_db_per_lambda"])

        name = str(spec.get("name", spec["benchmark"]))
        return ForwardScenario(
            environment=env,
            source=SourceModel(source_depths),
            receivers=ReceiverModel(ranges, rx_depths),
            frequency_hz=frequency_hz,
            run_grid=RunGrid.from_sequences(ranges, rx_depths),
            name=name,
        )

    # Custom scene from explicit parameters
    frequency_hz = float(spec["frequency_hz"])
    water_depth_m = float(spec["water_depth_m"])
    ssp_pairs = spec.get("ssp")
    if ssp_pairs is None:
        c_water = float(spec.get("sound_speed_mps", 1500.0))
        ssp_layers = [SSPLayer(0.0, c_water), SSPLayer(water_depth_m, c_water)]
    else:
        ssp_layers = [SSPLayer(float(pair[0]), float(pair[1])) for pair in ssp_pairs]

    ssp_type = str(spec.get("ssp_type", "c-linear"))
    bottom = BoundaryCondition(
        type=str(spec.get("bottom_type", "acousto-elastic")),
        depth=water_depth_m,
        c_p=float(spec.get("bottom_c_p_mps", 1800.0)),
        c_s=float(spec.get("bottom_c_s_mps", 0.0)),
        density=float(spec.get("bottom_density_g_cm3", 1.8)),
        attenuation_p=float(spec.get("bottom_attenuation_p_db_per_lambda", 0.5)),
    )
    source_depths = [float(d) for d in spec.get("source_depths_m", [min(50.0, 0.25 * water_depth_m)])]
    rx_depths = [float(d) for d in spec.get("receiver_depths_m", [0.25 * water_depth_m, 0.5 * water_depth_m, 0.75 * water_depth_m])]

    if "ranges_m" in spec:
        ranges = [float(r) for r in spec["ranges_m"]]
    else:
        r_min = float(spec.get("range_min_m", 500.0))
        r_max = float(spec.get("range_max_m", 10000.0))
        r_step = float(spec.get("range_step_m", 100.0))
        if r_step <= 0:
            raise ValueError("range_step_m must be positive")
        ranges = np.arange(r_min, r_max + 0.5 * r_step, r_step, dtype=float).tolist()

    return ForwardScenario(
        environment=EnvironmentModel(SSPModel(ssp_layers, type=ssp_type), bottom),
        source=SourceModel(source_depths),
        receivers=ReceiverModel(ranges, rx_depths),
        frequency_hz=frequency_hz,
        run_grid=RunGrid.from_sequences(ranges, rx_depths),
        name=str(spec.get("name", "custom_scene")),
    )


def validate_scene(scene_spec: dict[str, Any] | ForwardScenario) -> ToolResult:
    """Perform deterministic physical and numerical pre-flight validation on a scene."""
    try:
        scene = build_scene(scene_spec)
    except Exception as exc:
        return ToolResult(ok=False, tool="validate_scene", error=classify_exception(exc))

    diagnostics: list[dict[str, Any]] = []
    warnings_list: list[dict[str, Any]] = []

    def add_diag(severity: str, code: str, message: str, suggestion: str | None = None) -> None:
        item = {"severity": severity, "code": code, "message": message}
        if suggestion:
            item["suggestion"] = suggestion
        diagnostics.append(item)
        if severity == "warning":
            warnings_list.append(item)

    freq = float(scene.frequency_hz)
    water_depth = float(scene.environment.bottom.depth)
    ssp_layers = scene.environment.ssp.data
    ssp_depths = np.array([layer.depth for layer in ssp_layers], dtype=float)
    ssp_speeds = np.array([layer.c for layer in ssp_layers], dtype=float)
    source_depths = np.array(scene.source.depths, dtype=float)
    rx_depths = np.array(scene.run_grid.depths_m, dtype=float)
    rx_ranges = np.array(scene.run_grid.ranges_m, dtype=float)

    if freq <= 0.0 or not math.isfinite(freq):
        add_diag("error", "INVALID_FREQUENCY", f"Frequency must be finite and positive, got {freq}.")
    if water_depth <= 0.0 or not math.isfinite(water_depth):
        add_diag("error", "INVALID_WATER_DEPTH", f"Water depth must be finite and positive, got {water_depth}.")
    if len(ssp_layers) < 2:
        add_diag("error", "INSUFFICIENT_SSP_POINTS", "SSP must contain at least 2 depth-speed points.")
    if len(ssp_depths) >= 2 and np.any(np.diff(ssp_depths) <= 0.0):
        add_diag("error", "NON_MONOTONIC_SSP", "SSP depths must be strictly increasing.")
    if np.any(ssp_speeds <= 0.0) or not np.all(np.isfinite(ssp_speeds)):
        add_diag("error", "INVALID_SSP_SPEED", "SSP sound speeds must be finite and positive.")
    if len(ssp_depths) >= 2 and (ssp_depths[0] > 0.0 or ssp_depths[-1] < water_depth):
        add_diag(
            "error",
            "SSP_DEPTH_COVERAGE",
            f"SSP depth span [{ssp_depths[0]}, {ssp_depths[-1]}] m must cover [0, {water_depth}] m.",
        )

    if np.any(source_depths < 0.0) or np.any(source_depths > water_depth):
        add_diag("error", "SOURCE_OUT_OF_WATER", f"Source depths {source_depths.tolist()} must lie in [0, {water_depth}] m.")
    if np.any(rx_depths < 0.0) or np.any(rx_depths > water_depth):
        add_diag("error", "RECEIVER_OUT_OF_WATER", f"Receiver depths {rx_depths.tolist()} must lie in [0, {water_depth}] m.")
    if rx_ranges.size == 0 or np.any(rx_ranges < 0.0) or not np.all(np.isfinite(rx_ranges)):
        add_diag("error", "INVALID_RANGES", "Receiver ranges must be non-empty, finite, and non-negative.")

    c_min = float(np.min(ssp_speeds)) if ssp_speeds.size else 1500.0
    c_max = float(np.max(ssp_speeds)) if ssp_speeds.size else 1500.0
    wavelength_m = (c_min / freq) if freq > 0.0 else math.inf
    depth_in_wavelengths = (water_depth / wavelength_m) if wavelength_m > 0.0 and math.isfinite(wavelength_m) else 0.0

    c_bot = float(scene.environment.bottom.c_p) if scene.environment.bottom.c_p is not None else 0.0
    critical_angle_deg: float | None = None
    if c_bot > c_min > 0.0:
        critical_angle_deg = float(math.degrees(math.acos(min(1.0, c_min / c_bot))))
    elif c_bot > 0.0 and c_bot <= c_min:
        add_diag(
            "warning",
            "SLOW_BOTTOM_NO_CRITICAL_ANGLE",
            f"Bottom c_p ({c_bot} m/s) <= water c_min ({c_min} m/s); no trapped total-internal-reflection modes.",
            "Prefer full-wave models (oast, ramgeo) or wide phase_speed_limits in kraken.",
        )

    # Physical regime heuristics
    if 0.0 < depth_in_wavelengths < 5.0:
        add_diag(
            "warning",
            "LOW_FREQUENCY_WAVE_REGIME",
            f"Waveguide depth is only {depth_in_wavelengths:.2f} wavelengths (H/lambda < 5); high-frequency ray approximations (bellhop/gama) may exhibit noticeable phase/TL error.",
            "Prefer wave-theoretic solvers (kraken, oast, ramgeo).",
        )
    elif depth_in_wavelengths >= 20.0:
        add_diag(
            "info",
            "HIGH_FREQUENCY_REGIME",
            f"Waveguide depth is {depth_in_wavelengths:.1f} wavelengths; ray/beam solvers (bellhop, gama) are well suited alongside wave solvers.",
        )

    if freq >= 500.0 and water_depth >= 1000.0:
        add_diag(
            "warning",
            "HIGH_FREQ_DEEP_OCEAN_PE_CAUTION",
            f"High-frequency deep-ocean scenario ({freq:g} Hz, {water_depth:g} m): RAMGeo depth-axis convergence at ~1000 Hz remains an open audit item (A5).",
            "Prefer bellhop/gama for rays or oast (with cf4/streamed controls) / kraken for wave checks.",
        )

    is_isovelocity = bool(np.ptp(ssp_speeds) == 0.0) if ssp_speeds.size else False
    channel_axis_m: float | None = None
    if not is_isovelocity and ssp_speeds.size >= 3:
        min_idx = int(np.argmin(ssp_speeds))
        if 0 < min_idx < len(ssp_speeds) - 1:
            channel_axis_m = float(ssp_depths[min_idx])

    has_errors = any(d["severity"] == "error" for d in diagnostics)
    summary = {
        "valid": not has_errors,
        "scene_name": scene.name,
        "frequency_hz": freq,
        "water_depth_m": water_depth,
        "wavelength_m": wavelength_m,
        "depth_in_wavelengths": depth_in_wavelengths,
        "is_isovelocity": is_isovelocity,
        "sound_channel_axis_m": channel_axis_m,
        "ssp_speed_range_mps": [c_min, c_max],
        "bottom_c_p_mps": c_bot,
        "critical_angle_deg": critical_angle_deg,
        "grid_shape": [len(rx_depths), len(rx_ranges)],
        "diagnostics": diagnostics,
    }
    return ToolResult(ok=not has_errors, tool="validate_scene", data=summary, warnings=warnings_list)


def recommend_solvers(
    scene_spec: dict[str, Any] | ForwardScenario,
    *,
    outputs: tuple[str, ...] | list[str] = ("tl",),
    range_dependent: bool = False,
    is_3d: bool = False,
    accuracy: str = "standard",
    prefer_fast: bool = False,
) -> ToolResult:
    """Recommend primary and cross-check solvers with explicit physics rationale and controls."""
    val = validate_scene(scene_spec)
    if not val.ok:
        return ToolResult(
            ok=False,
            tool="recommend_solvers",
            data={"validation": val.data},
            warnings=val.warnings,
            error=val.error,
        )

    info = val.data
    requested = {str(o).lower() for o in outputs}
    freq = float(info["frequency_hz"])
    depth = float(info["water_depth_m"])
    h_over_lam = float(info["depth_in_wavelengths"])
    is_iso = bool(info["is_isovelocity"])
    c_min = float(info["ssp_speed_range_mps"][0])

    if is_3d:
        primary = "bellhop3d"
        cross_check = "bellhop"
        controls = {
            "elevation_angles": [-80.0, 80.0],
            "num_elevation_beams": 501 if prefer_fast else 1001,
            "step_size": 50.0,
            "parallel": True,
        }
        rationale = [
            "3D propagation requested; native PyBellhop3D supports canonical 7-axis C/I/S fields with cross-platform multi-core FP64 parallelization.",
            "Field3D is external-AT only and does not provide a native Python 3D modal engine.",
        ]
    elif "modes" in requested:
        primary = "kraken"
        cross_check = "oast"
        controls = {
            "depth_step_m": 0.5 if depth <= 500.0 else 2.5,
            "max_modes": 1000,
            "radial_transform": "hankel",
            "phase_speed_limits": [max(100.0, c_min - 10.0), 20000.0 if depth <= 500.0 else 10000.0],
        }
        rationale = [
            "Typed MODES output requested; Kraken is the canonical provider supporting ForwardOutput.MODES.",
            "Expanded phase_speed_limits + radial_transform='hankel' captures high-angle near-field leaky modes.",
        ]
    elif "arrivals" in requested or "rays" in requested:
        primary = "bellhop"
        cross_check = "gama"
        controls = {"beams": 1001 if prefer_fast else 2001, "step_m": 50.0 if prefer_fast else 25.0}
        rationale = [
            "Ray geometry or eigenray arrivals requested; Bellhop provides typed ARRIVALS and RAYS outputs.",
            "GAMA serves as an independent ray cross-check for coherent TL.",
        ]
    elif range_dependent:
        primary = "ramgeo" if freq < 500.0 else "bellhop"
        cross_check = "snaprd" if freq < 500.0 else "ramgeo"
        controls = (
            {"depth_step_m": 1.25, "range_step_m": 50.0, "pade_terms": 8, "bottom_padding_m": 2000.0}
            if primary == "ramgeo"
            else {"beams": 2001, "step_m": 25.0}
        )
        rationale = [
            "Range-dependent waveguide requested.",
            "RAMGeo (wide-angle Pade PE) is preferred below 500 Hz; Bellhop is preferred at high frequency while RAMGeo 1000 Hz depth convergence (A5) remains open.",
        ]
    elif accuracy == "reference" or h_over_lam < 10.0:
        primary = "oast" if accuracy == "reference" else "kraken"
        cross_check = "kraken" if primary == "oast" else "oast"
        if primary == "kraken":
            controls = {
                "depth_step_m": 0.25 if depth <= 500.0 else 1.0,
                "max_modes": 1000,
                "radial_transform": "hankel",
                "phase_speed_limits": [max(100.0, c_min - 10.0), 20000.0 if depth <= 500.0 else 10000.0],
            }
        else:
            controls = {
                "samples": 65536 if prefer_fast else 131072,
                "depth_step_m": 2.5 if depth > 500.0 else 1.0,
                "minimum_phase_speed_mps": 600.0,
                "radial_transform": "bessel",
            }
        rationale = [
            f"Waveguide H/lambda = {h_over_lam:.2f} (wave-dominated or reference-accuracy mode).",
            "Kraken (with wide phase_speed_limits + Hankel) and OAST (full-wave wavenumber integration) agree within ~0.01 dB median TL on Pekeris100 and Munk50.",
        ]
    else:
        # High-frequency / deep-ocean standard propagation
        primary = "gama" if (prefer_fast and is_iso) else "bellhop"
        cross_check = "kraken" if depth <= 5000.0 and freq <= 250.0 else "gama"
        if primary == "gama":
            controls = {"cutoff_db": 60.0}
        else:
            controls = {"beams": 1001 if prefer_fast else 2001, "step_m": 50.0 if prefer_fast else 25.0}
        rationale = [
            f"High-frequency / large-waveguide regime (H/lambda = {h_over_lam:.1f}); ray/beam solvers offer strong accuracy-speed trade-off.",
            "Cross-check with Kraken or GAMA to identify caustic or shadow-zone discrepancies.",
        ]

    return ToolResult(
        ok=True,
        tool="recommend_solvers",
        data={
            "primary_solver": primary,
            "cross_check_solver": cross_check,
            "recommended_controls": controls,
            "rationale": rationale,
            "primary_limitations": KNOWN_MODEL_LIMITATIONS.get(primary, []),
            "cross_check_limitations": KNOWN_MODEL_LIMITATIONS.get(cross_check, []),
            "scene_summary": {
                "name": info["scene_name"],
                "frequency_hz": freq,
                "water_depth_m": depth,
                "depth_in_wavelengths": h_over_lam,
                "is_isovelocity": is_iso,
            },
        },
        warnings=val.warnings,
    )
