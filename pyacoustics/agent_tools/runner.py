"""Execution tools: run_forward, compare_models, and run_refinement_study."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from pyacoustics.convergence import (
    FieldTolerance,
    RefinementAxis,
    run_refinement_study as _core_run_refinement_study,
)
from pyacoustics.forward import ForwardOutput, ForwardRequest, ForwardScenario
from pyacoustics.models import create_forward_model
from pyacoustics.agent_tools.contracts import ToolResult, classify_exception
from pyacoustics.agent_tools.features import extract_field_features
from pyacoustics.agent_tools.scene import build_scene


_OUTPUT_ALIASES = {
    "tl": ForwardOutput.TL,
    "tl_db": ForwardOutput.TL,
    "transmission_loss": ForwardOutput.TL,
    "tf": ForwardOutput.TRANSFER_FUNCTION,
}


def _parse_output(name: str) -> ForwardOutput:
    key = str(name).strip().lower()
    if key in _OUTPUT_ALIASES:
        return _OUTPUT_ALIASES[key]
    return ForwardOutput(key)


def _parse_request(outputs: list[str] | tuple[str, ...] | None) -> ForwardRequest:
    if not outputs:
        return ForwardRequest.coherent_field()
    parsed = frozenset(_parse_output(item) for item in outputs)
    return ForwardRequest(parsed)


def _normalize_controls(controls: dict[str, Any] | None) -> dict[str, Any]:
    if not controls:
        return {}
    out = dict(controls)
    if "phase_speed_limits" in out and isinstance(out["phase_speed_limits"], list):
        out["phase_speed_limits"] = tuple(float(v) for v in out["phase_speed_limits"])
    return out


def run_forward(
    scene_spec: dict[str, Any] | ForwardScenario,
    *,
    model: str = "bellhop",
    provider: str = "native",
    controls: dict[str, Any] | None = None,
    outputs: list[str] | tuple[str, ...] | None = None,
    extract_features: bool = True,
    tl_threshold_db: float = 80.0,
    save_npz_path: str | Path | None = None,
) -> ToolResult:
    """Run a single ForwardModel on a scene and return features + execution receipt."""
    try:
        scenario = build_scene(scene_spec)
        request = _parse_request(outputs)
        ctrl = _normalize_controls(controls)
        fwd = create_forward_model(model, provider=provider, **ctrl)

        t0 = perf_counter()
        result = fwd.run(scenario, request)
        elapsed_s = perf_counter() - t0

        saved_path: str | None = None
        if save_npz_path is not None:
            target = Path(save_npz_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            arrays: dict[str, Any] = {
                "ranges_m": np.asarray(result.ranges_m, dtype=float),
                "receiver_depths_m": np.asarray(result.receiver_depths_m, dtype=float),
                "source_depths_m": np.asarray(result.source_depths_m, dtype=float),
            }
            if result.pressure is not None:
                arrays["pressure"] = np.asarray(result.pressure)
            if result.transmission_loss_db is not None:
                arrays["tl_db"] = np.asarray(result.transmission_loss_db)
            np.savez_compressed(target, **arrays)
            saved_path = str(target)

        data: dict[str, Any] = {
            "model": model,
            "model_id": result.model_id,
            "provider": provider,
            "scene_name": scenario.name,
            "elapsed_s": float(elapsed_s),
            "controls": ctrl,
            "saved_npz_path": saved_path,
        }
        warnings_list: list[dict[str, Any]] = []
        receipt = None

        if extract_features:
            feat = extract_field_features(result, tl_threshold_db=tl_threshold_db)
            data["features"] = feat.data
            warnings_list.extend(feat.warnings)
            receipt = feat.receipt
        else:
            raw_receipt = result.provenance.get("execution_receipt") if isinstance(result.provenance, dict) else None
            receipt = raw_receipt if isinstance(raw_receipt, dict) else None

        return ToolResult(
            ok=True,
            tool="run_forward",
            data=data,
            warnings=warnings_list,
            receipt=receipt,
        )
    except Exception as exc:
        return ToolResult(ok=False, tool="run_forward", error=classify_exception(exc))


def compare_models(
    scene_spec: dict[str, Any] | ForwardScenario,
    *,
    models: list[dict[str, Any]],
    reference_index: int = 0,
) -> ToolResult:
    """Run multiple solvers on the same common scene and compute pairwise TL & complex-field metrics."""
    try:
        if not isinstance(models, list) or len(models) < 2:
            raise ValueError("compare_models requires at least 2 model specifications")
        if reference_index < 0 or reference_index >= len(models):
            raise ValueError(f"reference_index {reference_index} out of range for {len(models)} models")

        scenario = build_scene(scene_spec)
        request = ForwardRequest.coherent_field()
        runs = []
        for entry in models:
            m_name = str(entry["model"])
            provider = str(entry.get("provider", "native"))
            ctrl = _normalize_controls(entry.get("controls"))
            fwd = create_forward_model(m_name, provider=provider, **ctrl)
            t0 = perf_counter()
            res = fwd.run(scenario, request)
            elapsed_s = perf_counter() - t0
            runs.append((f"{m_name}[{provider}]", res, elapsed_s, ctrl))

        ref_label, ref_res, _, _ = runs[reference_index]
        ref_tl = np.asarray(ref_res.transmission_loss_db, dtype=float)
        ref_p = np.asarray(ref_res.pressure, dtype=complex) if ref_res.pressure is not None else None

        comparisons = []
        for idx, (label, res, elapsed_s, ctrl) in enumerate(runs):
            tl = np.asarray(res.transmission_loss_db, dtype=float)
            diff = np.abs(tl - ref_tl)
            finite = np.isfinite(diff)
            entry_metrics: dict[str, Any] = {
                "label": label,
                "is_reference": idx == reference_index,
                "elapsed_s": float(elapsed_s),
                "controls": ctrl,
                "tl_median_db": float(np.median(tl[np.isfinite(tl)])) if np.any(np.isfinite(tl)) else None,
                "finite_fraction": float(np.mean(np.isfinite(tl))),
                "vs_reference": {
                    "reference": ref_label,
                    "tl_mae_db": float(np.mean(diff[finite])) if np.any(finite) else None,
                    "tl_median_abs_db": float(np.median(diff[finite])) if np.any(finite) else None,
                    "tl_p95_abs_db": float(np.percentile(diff[finite], 95)) if np.any(finite) else None,
                    "tl_max_abs_db": float(np.max(diff[finite])) if np.any(finite) else None,
                },
            }
            if ref_p is not None and res.pressure is not None:
                p = np.asarray(res.pressure, dtype=complex)
                denom = float(np.linalg.norm(ref_p.ravel()))
                entry_metrics["vs_reference"]["pressure_relative_l2"] = (
                    float(np.linalg.norm((p - ref_p).ravel()) / denom) if denom > 0 else None
                )
            comparisons.append(entry_metrics)

        return ToolResult(
            ok=True,
            tool="compare_models",
            data={
                "scene_name": scenario.name,
                "reference": ref_label,
                "comparisons": comparisons,
            },
        )
    except Exception as exc:
        return ToolResult(ok=False, tool="compare_models", error=classify_exception(exc))


def run_refinement_study_tool(
    scene_spec: dict[str, Any] | ForwardScenario,
    *,
    model: str,
    control_path: list[str] | tuple[str, ...],
    values: list[float],
    direction: str = "decrease",
    base_controls: dict[str, Any] | None = None,
    provider: str = "native",
    output: str = "tl",
    metric: str = "mean_absolute",
    tolerance: float = 0.2,
) -> ToolResult:
    """Wrap pyacoustics.convergence.run_refinement_study for structured agent consumption."""
    try:
        scenario = build_scene(scene_spec)
        if len(values) < 3:
            raise ValueError("Refinement study requires at least 3 strictly monotonic control values")
        if not control_path:
            raise ValueError("control_path must contain at least one control field name")

        base = _normalize_controls(base_controls)
        field_name = control_path[-1]
        models_list = []
        for val in values:
            ctrl = dict(base)
            ctrl[field_name] = int(val) if isinstance(val, int) and not isinstance(val, bool) else float(val)
            models_list.append(create_forward_model(model, provider=provider, **ctrl))

        from pyacoustics.execution import controls_identity

        resolved_path = tuple(control_path)
        if len(resolved_path) == 1:
            ident = controls_identity(models_list[0])
            if isinstance(ident, dict) and resolved_path[0] not in ident and "controls" in ident:
                inner = ident["controls"]
                if (isinstance(inner, dict) and resolved_path[0] in inner) or hasattr(inner, resolved_path[0]):
                    resolved_path = ("controls", resolved_path[0])

        axis = RefinementAxis(resolved_path, direction=direction)
        criteria = (FieldTolerance(_parse_output(output), float(tolerance), metric=metric),)
        study = _core_run_refinement_study(scenario, models_list, axis, criteria)

        return ToolResult(
            ok=True,
            tool="run_refinement_study",
            data={
                "scene_name": scenario.name,
                "model": model,
                "provider": provider,
                "control_path": list(study.axis.control_path),
                "direction": study.axis.direction,
                "control_values": list(study.control_values),
                "output": output.lower(),
                "metric": metric,
                "tolerance": float(tolerance),
                "sampled_stable": bool(study.sampled_stable),
                "adjacent_differences": [
                    {
                        "coarse_level": d.coarse_level,
                        "fine_level": d.fine_level,
                        "error": float(d.errors[0]),
                        "within_tolerance": bool(d.within_tolerances),
                    }
                    for d in study.adjacent
                ],
                "against_finest": [
                    {
                        "coarse_level": d.coarse_level,
                        "fine_level": d.fine_level,
                        "error": float(d.errors[0]),
                        "within_tolerance": bool(d.within_tolerances),
                    }
                    for d in study.against_finest
                ],
                "retained_field_bytes": int(study.retained_field_bytes),
            },
            receipt={"input_sha256": study.input_sha256},
        )
    except Exception as exc:
        return ToolResult(ok=False, tool="run_refinement_study", error=classify_exception(exc))
