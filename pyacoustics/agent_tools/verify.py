"""Closed-loop numerical self-verification and orthogonal cross-model audit (Phase 2)."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np

from pyacoustics.agent_tools.capabilities import (
    MODEL_CAPABILITY_RULES,
    are_physically_orthogonal,
    is_independent_cross_check,
    select_orthogonal_cross_check,
)
from pyacoustics.agent_tools.contracts import ToolResult, classify_exception
from pyacoustics.agent_tools.features import extract_field_features
from pyacoustics.agent_tools.runner import _normalize_controls
from pyacoustics.agent_tools.scene import build_scene, recommend_solvers, validate_scene
from pyacoustics.forward import ForwardRequest, ForwardScenario
from pyacoustics.models import create_forward_model


def _default_base_controls(model: str, water_depth_m: float, c_min_mps: float) -> dict[str, Any]:
    m = model.lower()
    if m == "kraken":
        return {
            "depth_step_m": 1.0 if water_depth_m <= 500.0 else 4.0,
            "max_modes": 1000,
            "radial_transform": "hankel",
            "phase_speed_limits": (max(100.0, c_min_mps - 10.0), 20000.0 if water_depth_m <= 500.0 else 10000.0),
        }
    if m == "bellhop":
        return {"beams": 1001, "step_m": 50.0}
    if m == "gama":
        return {"cutoff_db": 60.0, "maximum_bounces": 40}
    if m in {"oast", "orca"}:
        return {
            "samples": 16384 if water_depth_m <= 500.0 else 32768,
            "depth_step_m": 2.0 if water_depth_m <= 500.0 else 5.0,
            "minimum_phase_speed_mps": 600.0,
            "radial_transform": "bessel",
        }
    if m in {"snap", "snaprd", "prosim"}:
        return {"depth_step_m": 1.0 if water_depth_m <= 500.0 else 5.0, "max_modes": 1000}
    if m == "ramgeo":
        return {
            "depth_step_m": 2.5,
            "range_step_m": 100.0,
            "pade_terms": 8,
            "bottom_padding_m": 1000.0,
        }
    return {}


def _next_control_value(value: float | int, direction: str, factor: float) -> float | int:
    is_int = isinstance(value, int) and not isinstance(value, bool)
    nxt = (float(value) / factor) if direction == "decrease" else (float(value) * factor)
    if is_int:
        return max(1, int(round(nxt)))
    return float(nxt)


def _field_metrics(left_res, right_res) -> dict[str, float | None]:
    tl_a = np.asarray(left_res.transmission_loss_db, dtype=float)
    tl_b = np.asarray(right_res.transmission_loss_db, dtype=float)
    diff = np.abs(tl_a - tl_b)
    finite = np.isfinite(diff)
    metrics: dict[str, float | None] = {
        "tl_mae_db": float(np.mean(diff[finite])) if np.any(finite) else None,
        "tl_median_abs_db": float(np.median(diff[finite])) if np.any(finite) else None,
        "tl_p95_abs_db": float(np.percentile(diff[finite], 95)) if np.any(finite) else None,
        "tl_max_abs_db": float(np.max(diff[finite])) if np.any(finite) else None,
    }
    if left_res.pressure is not None and right_res.pressure is not None:
        pa = np.asarray(left_res.pressure, dtype=complex).ravel()
        pb = np.asarray(right_res.pressure, dtype=complex).ravel()
        denom = float(np.linalg.norm(pb))
        metrics["pressure_relative_l2"] = float(np.linalg.norm(pa - pb) / denom) if denom > 0.0 else None
    return metrics


def run_auto_verify(
    scene_spec: dict[str, Any] | ForwardScenario,
    *,
    primary_model: str | None = None,
    primary_controls: dict[str, Any] | None = None,
    cross_check_model: str | None = None,
    cross_check_controls: dict[str, Any] | None = None,
    refinement_field: str | None = None,
    refinement_direction: str | None = None,
    max_refinement_steps: int = 3,
    tl_mae_tolerance_db: float = 0.2,
    tl_p95_tolerance_db: float = 1.0,
    cross_check_median_tolerance_db: float | None = None,
    allow_mode_cap_increase: bool = True,
) -> ToolResult:
    """Execute closed-loop numerical self-verification and orthogonal cross-model audit.

    1. Runs deterministic ``validate_scene`` pre-flight checks.
    2. Iteratively refines the primary solver along its control axis until
       adjacent TL errors satisfy ``(tl_mae_tolerance_db, tl_p95_tolerance_db)``
       or ``max_refinement_steps`` is exhausted.
    3. Cross-checks the finest primary field against a kernel-independent
       orthogonal solver (replacing shared-kernel pairs such as OAST/ORCA or
       SNAP/PROSIM with an explicit warning).
    4. Classifies final confidence honestly as ``verified``, ``divergent``, or
       ``budget_exhausted`` with full receipts and rationale.
    """
    try:
        if max_refinement_steps < 2:
            raise ValueError("max_refinement_steps must be at least 2 to compare adjacent refinement levels")

        val = validate_scene(scene_spec)
        if not val.ok:
            return ToolResult(
                ok=False,
                tool="run_auto_verify",
                data={"verdict": "invalid_scene", "validation": val.data},
                warnings=val.warnings,
                error=val.error,
            )

        scenario = build_scene(scene_spec)
        water_depth = float(val.data["water_depth_m"])
        freq = float(val.data["frequency_hz"])
        h_over_lam = float(val.data["depth_in_wavelengths"])
        c_min = float(val.data["ssp_speed_range_mps"][0])

        warnings_list: list[dict[str, Any]] = list(val.warnings)
        reasons: list[str] = []

        # Resolve primary model
        if primary_model is None:
            rec = recommend_solvers(scenario)
            primary = str(rec.data["primary_solver"])
        else:
            primary = str(primary_model).lower()

        primary_rule = MODEL_CAPABILITY_RULES.get(primary)
        if primary_rule is None or not primary_rule.common_2d_tl:
            raise ValueError(f"Primary model '{primary}' does not support common 2D TL auto-verification")

        if primary_rule.min_recommended_h_over_lambda > 0 and h_over_lam < primary_rule.min_recommended_h_over_lambda:
            warnings_list.append(
                {
                    "severity": "warning",
                    "code": "PRIMARY_OUTSIDE_ASYMPTOTIC_REGIME",
                    "message": (
                        f"Primary solver '{primary}' is a {primary_rule.physics_family} model; "
                        f"H/lambda={h_over_lam:.2f} < {primary_rule.min_recommended_h_over_lambda:g}."
                    ),
                }
            )
        if primary_rule.max_verified_freq_hz is not None and freq > primary_rule.max_verified_freq_hz:
            warnings_list.append(
                {
                    "severity": "warning",
                    "code": "PRIMARY_ABOVE_VERIFIED_FREQ",
                    "message": (
                        f"Primary solver '{primary}' frequency {freq:g} Hz exceeds audited threshold "
                        f"{primary_rule.max_verified_freq_hz:g} Hz."
                    ),
                }
            )

        # Resolve refinement axis
        if refinement_field is not None:
            axis_field = str(refinement_field)
            axis_dir = str(refinement_direction or (
                primary_rule.default_refinement_axis[1]
                if primary_rule.default_refinement_axis and primary_rule.default_refinement_axis[0] == axis_field
                else "decrease"
            ))
        elif primary_rule.default_refinement_axis is not None:
            axis_field, axis_dir = primary_rule.default_refinement_axis
        else:
            raise ValueError(f"No default refinement axis defined for model '{primary}'")

        ctrl = _default_base_controls(primary, water_depth, c_min)
        if primary_controls:
            ctrl.update(_normalize_controls(primary_controls))
        if axis_field not in ctrl or ctrl[axis_field] is None:
            raise ValueError(f"Refinement field '{axis_field}' must have an initial numeric value in controls")

        request = ForwardRequest.coherent_field()
        refinement_history: list[dict[str, Any]] = []
        prev_res = None
        converged = False

        for step_idx in range(max_refinement_steps):
            t0 = perf_counter()
            fwd = create_forward_model(primary, provider="native", **ctrl)
            res = fwd.run(scenario, request)
            elapsed_s = perf_counter() - t0

            # Detect mode truncation and optionally bump max_modes once
            if allow_mode_cap_increase and res.diagnostics.get("mode_cap_applied") and "max_modes" in ctrl:
                old_cap = int(ctrl["max_modes"])
                new_cap = old_cap * 2
                warnings_list.append(
                    {
                        "severity": "warning",
                        "code": "AUTO_INCREASED_MAX_MODES",
                        "message": f"'{primary}' hit max_modes={old_cap}; retrying step {step_idx} with max_modes={new_cap}.",
                    }
                )
                ctrl["max_modes"] = new_cap
                t0 = perf_counter()
                fwd = create_forward_model(primary, provider="native", **ctrl)
                res = fwd.run(scenario, request)
                elapsed_s = perf_counter() - t0

            step_record: dict[str, Any] = {
                "step": step_idx,
                "control_field": axis_field,
                "control_value": ctrl[axis_field],
                "elapsed_s": float(elapsed_s),
                "diagnostics": dict(res.diagnostics),
                "receipt": res.provenance.get("execution_receipt") if isinstance(res.provenance, dict) else None,
            }
            if prev_res is not None:
                diff_metrics = _field_metrics(prev_res, res)
                step_record["vs_previous"] = diff_metrics
                mae = diff_metrics["tl_mae_db"]
                p95 = diff_metrics["tl_p95_abs_db"]
                if mae is not None and p95 is not None and mae <= tl_mae_tolerance_db and p95 <= tl_p95_tolerance_db:
                    step_record["within_tolerance"] = True
                    converged = True
                else:
                    step_record["within_tolerance"] = False
            refinement_history.append(step_record)
            prev_res = res

            if converged:
                reasons.append(
                    f"Primary solver '{primary}' converged along '{axis_field}' at step {step_idx} "
                    f"(value={ctrl[axis_field]}, MAE={step_record['vs_previous']['tl_mae_db']:.4f} dB <= {tl_mae_tolerance_db:g} dB)."
                )
                break

            if step_idx + 1 < max_refinement_steps:
                ctrl = dict(ctrl)
                ctrl[axis_field] = _next_control_value(
                    ctrl[axis_field], axis_dir, primary_rule.default_refinement_factor
                )

        if not converged:
            reasons.append(
                f"Primary solver '{primary}' did not meet tolerance ({tl_mae_tolerance_db:g} dB MAE / "
                f"{tl_p95_tolerance_db:g} dB P95) within {max_refinement_steps} refinement steps."
            )

        # Resolve independent orthogonal cross-check solver
        requested_cross = cross_check_model.lower() if cross_check_model else None
        if requested_cross is None:
            cross_model = select_orthogonal_cross_check(primary, frequency_hz=freq)
        elif not is_independent_cross_check(primary, requested_cross):
            replacement = select_orthogonal_cross_check(primary, frequency_hz=freq)
            warnings_list.append(
                {
                    "severity": "warning",
                    "code": "SHARED_KERNEL_CROSS_CHECK_REPLACED",
                    "message": (
                        f"Requested cross-check '{requested_cross}' shares numerical kernel with '{primary}' "
                        f"and is not an independent oracle; automatically switched to '{replacement}'."
                    ),
                }
            )
            cross_model = replacement
            cross_check_controls = None
        else:
            cross_model = requested_cross

        cross_ctrl = _default_base_controls(cross_model, water_depth, c_min)
        if cross_check_controls:
            cross_ctrl.update(_normalize_controls(cross_check_controls))

        t0 = perf_counter()
        cross_fwd = create_forward_model(cross_model, provider="native", **cross_ctrl)
        cross_res = cross_fwd.run(scenario, request)
        cross_elapsed_s = perf_counter() - t0

        cross_metrics = _field_metrics(prev_res, cross_res)
        orthogonal = are_physically_orthogonal(primary, cross_model)
        # Default cross-model median tolerance: stricter for wave-vs-wave (0.25 dB), looser for ray-vs-wave (1.5 dB)
        if cross_check_median_tolerance_db is None:
            p_fam = MODEL_CAPABILITY_RULES[primary].physics_family
            c_fam = MODEL_CAPABILITY_RULES[cross_model].physics_family
            involves_ray = "ray" in (p_fam, c_fam)
            effective_cross_tol = 1.5 if involves_ray else 0.25
        else:
            effective_cross_tol = float(cross_check_median_tolerance_db)

        cross_median = cross_metrics["tl_median_abs_db"]
        cross_passed = cross_median is not None and cross_median <= effective_cross_tol

        if not converged:
            verdict = "budget_exhausted"
        elif cross_passed:
            verdict = "verified"
            reasons.append(
                f"Orthogonal cross-check '{cross_model}' agrees with '{primary}' "
                f"(median |dTL|={cross_median:.4f} dB <= {effective_cross_tol:g} dB)."
            )
        else:
            verdict = "divergent"
            reasons.append(
                f"Cross-check '{cross_model}' diverges from '{primary}' "
                f"(median |dTL|={cross_median:.4f} dB > {effective_cross_tol:g} dB)."
            )

        primary_features = extract_field_features(prev_res)
        return ToolResult(
            ok=True,
            tool="run_auto_verify",
            data={
                "scene_name": scenario.name,
                "verdict": verdict,
                "refinement_converged": converged,
                "cross_check_passed": cross_passed,
                "primary_solver": primary,
                "primary_final_controls": ctrl,
                "refinement_axis": {"field": axis_field, "direction": axis_dir},
                "refinement_history": refinement_history,
                "cross_check": {
                    "solver": cross_model,
                    "controls": cross_ctrl,
                    "elapsed_s": float(cross_elapsed_s),
                    "physically_orthogonal": orthogonal,
                    "kernel_independent": is_independent_cross_check(primary, cross_model),
                    "median_tolerance_db": effective_cross_tol,
                    "metrics": cross_metrics,
                    "receipt": (
                        cross_res.provenance.get("execution_receipt")
                        if isinstance(cross_res.provenance, dict)
                        else None
                    ),
                },
                "primary_features": primary_features.data,
                "confidence_reasons": reasons,
            },
            warnings=warnings_list,
            receipt=primary_features.receipt,
        )
    except Exception as exc:
        return ToolResult(ok=False, tool="run_auto_verify", error=classify_exception(exc))
