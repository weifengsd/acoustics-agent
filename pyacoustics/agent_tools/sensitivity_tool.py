"""Agent tool wrapper for forward-model Jacobian & TL sensitivity analysis."""

from __future__ import annotations

from time import perf_counter
from typing import Any, Sequence

import numpy as np

from pyacoustics.agent_tools.contracts import ToolResult, classify_exception
from pyacoustics.agent_tools.features import _extract_receipt_summary
from pyacoustics.agent_tools.runner import _normalize_controls
from pyacoustics.agent_tools.scene import build_scene, recommend_solvers, validate_scene
from pyacoustics.forward import ForwardScenario
from pyacoustics.models import create_forward_model
from pyacoustics.sensitivity import compute_forward_sensitivity


def compute_sensitivity(
    scene_spec: dict[str, Any] | ForwardScenario,
    *,
    parameters: Sequence[str] = ("bottom_c_p_mps", "bottom_density_g_cm3", "bottom_attenuation_p_db_per_lambda", "source_depth_m"),
    model: str | None = None,
    provider: str = "native",
    controls: dict[str, Any] | None = None,
    relative_step: float = 1.0e-4,
) -> ToolResult:
    """Compute dimensionless parameter sensitivities and identifiability ranking for inversion."""
    try:
        val = validate_scene(scene_spec)
        if not val.ok:
            return ToolResult(
                ok=False,
                tool="compute_sensitivity",
                data={"validation": val.data},
                warnings=val.warnings,
                error=val.error,
            )

        scenario = build_scene(scene_spec)
        if model is None:
            rec = recommend_solvers(scenario, accuracy="reference", prefer_fast=True)
            chosen_model = str(rec.data["primary_solver"])
            ctrl = _normalize_controls(rec.data["recommended_controls"])
        else:
            chosen_model = str(model).lower()
            ctrl = {}
        if controls:
            ctrl.update(_normalize_controls(controls))

        fwd = create_forward_model(chosen_model, provider=provider, **ctrl)
        t0 = perf_counter()
        sens = compute_forward_sensitivity(
            fwd,
            scenario,
            list(parameters),
            relative_step=relative_step,
        )
        elapsed_s = perf_counter() - t0

        entries = []
        for idx, (name, path, base_v, step_v) in enumerate(
            zip(sens.parameter_names, sens.parameter_paths, sens.base_values, sens.step_sizes)
        ):
            dtl = sens.sensitivity_tl_db[idx]
            finite = dtl[np.isfinite(dtl)]
            entries.append(
                {
                    "parameter": name,
                    "path": path,
                    "base_value": float(base_v),
                    "step_size": float(step_v),
                    "rms_dtl_dp": float(np.sqrt(np.mean(finite ** 2))) if finite.size else 0.0,
                    "max_abs_dtl_dp": float(np.max(np.abs(finite))) if finite.size else 0.0,
                    "normalized_sensitivity_rms_db": float(sens.normalized_sensitivity_rms_db[name]),
                    "normalized_jacobian_l2": float(sens.normalized_jacobian_l2[name]),
                }
            )

        ranked = sorted(
            entries,
            key=lambda item: (item["normalized_sensitivity_rms_db"], item["normalized_jacobian_l2"]),
            reverse=True,
        )
        recommended_for_inversion = [
            item["parameter"]
            for item in ranked
            if item["normalized_sensitivity_rms_db"] >= 0.1
        ]

        return ToolResult(
            ok=True,
            tool="compute_sensitivity",
            data={
                "scene_name": scenario.name,
                "model": chosen_model,
                "provider": provider,
                "controls": ctrl,
                "method": sens.method,
                "elapsed_s": float(elapsed_s),
                "jacobian_shape": list(sens.jacobian.shape),
                "sensitivity_shape": list(sens.sensitivity_tl_db.shape),
                "ranked_parameters": ranked,
                "recommended_inversion_parameters": recommended_for_inversion,
            },
            warnings=val.warnings,
            receipt=_extract_receipt_summary(sens.base_result),
        )
    except Exception as exc:
        return ToolResult(ok=False, tool="compute_sensitivity", error=classify_exception(exc))
