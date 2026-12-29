"""Forward-model Jacobian (dP/dp) and TL sensitivity (dTL/dp) computation.

Provides both a standalone ``compute_forward_sensitivity`` helper built on
``PreparedForwardSession`` and a model-neutral ``SensitivityForwardModel``
adapter that fulfills ``ForwardOutput.JACOBIAN`` and
``ForwardOutput.SENSITIVITY`` for any registered ``ForwardModel`` (Kraken,
OAST, RAMGeo, GAMA, Bellhop, SNAP, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Mapping, Sequence

import numpy as np

from pyacoustics.forward import (
    ForwardModel,
    ForwardOutput,
    ForwardRequest,
    ForwardResult,
    ForwardScenario,
    PreparedForwardSession,
    _resolve_scenario_path,
    _split_scenario_path,
)


DEFAULT_SENSITIVITY_ALIASES: dict[str, str] = {
    "source_depth_m": "source.depths[0]",
    "frequency_hz": "frequency_hz",
    "bottom_c_p_mps": "environment.bottom.c_p",
    "bottom_density_g_cm3": "environment.bottom.density",
    "bottom_attenuation_p_db_per_lambda": "environment.bottom.attenuation_p",
    "water_depth_m": "environment.bottom.depth",
}


def resolve_sensitivity_path(name: str) -> str:
    """Resolve friendly alias or dotted PreparedForwardSession path."""
    return DEFAULT_SENSITIVITY_ALIASES.get(name, name)


@dataclass(frozen=True)
class SensitivityResult:
    """Structured Jacobian and transmission-loss sensitivity bundle."""

    parameter_names: tuple[str, ...]
    parameter_paths: tuple[str, ...]
    base_values: np.ndarray
    step_sizes: np.ndarray
    jacobian: np.ndarray  # complex128, shape (n_params, *field_shape)
    sensitivity_tl_db: np.ndarray  # float64, shape (n_params, *field_shape)
    base_result: ForwardResult
    method: str
    normalized_sensitivity_rms_db: dict[str, float]
    normalized_jacobian_l2: dict[str, float]


def _extract_scalar_value(scenario: ForwardScenario, path: str) -> float:
    segments = _split_scenario_path(path)
    value = _resolve_scenario_path(scenario, segments)
    return float(value)


def _choose_perturbation_step(
    base_value: float,
    path: str,
    scenario: ForwardScenario,
    *,
    relative_step: float,
    min_abs_step: float,
) -> float:
    h = max(abs(base_value) * relative_step, min_abs_step)
    # Keep source depth strictly inside water column and positive physical params positive
    if path.startswith("source.depths"):
        water_depth = float(scenario.environment.bottom.depth)
        margin = min(base_value, water_depth - base_value)
        if margin > 0.0:
            h = min(h, 0.25 * margin)
    elif base_value > 0.0 and h >= 0.5 * base_value:
        h = 0.25 * base_value
    return float(h)


def compute_forward_sensitivity(
    model: ForwardModel,
    scenario: ForwardScenario,
    parameter_names: Sequence[str],
    *,
    relative_step: float = 1.0e-4,
    min_abs_step: float = 1.0e-6,
) -> SensitivityResult:
    """Compute central-difference complex Jacobian (dP/dp) and TL sensitivity (dTL/dp).

    Uses ``PreparedForwardSession`` to reuse model binding and guarantee
    coordinate consistency across perturbations.
    """
    if not parameter_names:
        raise ValueError("parameter_names must be a non-empty sequence")
    if relative_step <= 0.0 or not math.isfinite(relative_step):
        raise ValueError("relative_step must be finite and positive")

    names = tuple(str(n) for n in parameter_names)
    paths = tuple(resolve_sensitivity_path(n) for n in names)
    if len(set(paths)) != len(paths):
        raise ValueError("Resolved sensitivity parameter paths must be unique")

    base_request = ForwardRequest.coherent_field()
    session = PreparedForwardSession(
        model,
        scenario,
        base_request,
        parameter_paths=paths,
    )
    base_vals = np.array([_extract_scalar_value(scenario, p) for p in paths], dtype=np.float64)
    steps = np.array(
        [
            _choose_perturbation_step(v, p, scenario, relative_step=relative_step, min_abs_step=min_abs_step)
            for v, p in zip(base_vals, paths)
        ],
        dtype=np.float64,
    )

    base_res = session.evaluate(base_vals)
    p0 = np.asarray(base_res.pressure, dtype=np.complex128)
    tl0 = np.asarray(base_res.transmission_loss_db, dtype=np.float64)
    p0_norm = float(np.linalg.norm(p0.ravel()))

    jac = np.empty((len(paths),) + p0.shape, dtype=np.complex128)
    sens = np.empty((len(paths),) + tl0.shape, dtype=np.float64)
    norm_sens_rms: dict[str, float] = {}
    norm_jac_l2: dict[str, float] = {}

    for idx, (name, base_v, h) in enumerate(zip(names, base_vals, steps)):
        plus_vals = base_vals.copy()
        minus_vals = base_vals.copy()
        plus_vals[idx] = base_v + h
        minus_vals[idx] = base_v - h

        res_plus = session.evaluate(plus_vals)
        res_minus = session.evaluate(minus_vals)

        dp = (np.asarray(res_plus.pressure, dtype=np.complex128) - np.asarray(res_minus.pressure, dtype=np.complex128)) / (2.0 * h)
        dtl = (np.asarray(res_plus.transmission_loss_db, dtype=np.float64) - np.asarray(res_minus.transmission_loss_db, dtype=np.float64)) / (2.0 * h)

        jac[idx] = dp
        sens[idx] = dtl

        scale = abs(base_v) if abs(base_v) > 0.0 else 1.0
        finite_dtl = dtl[np.isfinite(dtl)]
        norm_sens_rms[name] = float(np.sqrt(np.mean((scale * finite_dtl) ** 2))) if finite_dtl.size else 0.0
        norm_jac_l2[name] = float(scale * np.linalg.norm(dp.ravel()) / p0_norm) if p0_norm > 0.0 else 0.0

    return SensitivityResult(
        parameter_names=names,
        parameter_paths=paths,
        base_values=base_vals,
        step_sizes=steps,
        jacobian=jac,
        sensitivity_tl_db=sens,
        base_result=base_res,
        method="central_difference",
        normalized_sensitivity_rms_db=norm_sens_rms,
        normalized_jacobian_l2=norm_jac_l2,
    )


class SensitivityForwardModel(ForwardModel):
    """ForwardModel wrapper delivering contract-validated JACOBIAN and SENSITIVITY."""

    def __init__(
        self,
        base_model: ForwardModel,
        parameter_names: Sequence[str],
        *,
        relative_step: float = 1.0e-4,
        min_abs_step: float = 1.0e-6,
    ) -> None:
        if not isinstance(base_model, ForwardModel):
            raise TypeError("base_model must be a ForwardModel instance")
        self.base_model = base_model
        self.parameter_names = tuple(str(n) for n in parameter_names)
        if not self.parameter_names:
            raise ValueError("parameter_names must be non-empty")
        self.relative_step = float(relative_step)
        self.min_abs_step = float(min_abs_step)
        self.model_id = f"{base_model.model_id}+sensitivity"

    @property
    def capabilities(self) -> frozenset[ForwardOutput]:
        return self.base_model.capabilities | frozenset(
            {ForwardOutput.JACOBIAN, ForwardOutput.SENSITIVITY}
        )

    def run(self, scenario: ForwardScenario, request: ForwardRequest) -> ForwardResult:
        need_deriv = (
            ForwardOutput.JACOBIAN in request.outputs
            or ForwardOutput.SENSITIVITY in request.outputs
        )
        if not need_deriv:
            return self.base_model.run(scenario, request)

        sens_bundle = compute_forward_sensitivity(
            self.base_model,
            scenario,
            self.parameter_names,
            relative_step=self.relative_step,
            min_abs_step=self.min_abs_step,
        )
        base = sens_bundle.base_result
        diagnostics = dict(base.diagnostics)
        diagnostics["sensitivity_parameters"] = list(sens_bundle.parameter_names)
        diagnostics["sensitivity_paths"] = list(sens_bundle.parameter_paths)
        diagnostics["sensitivity_method"] = sens_bundle.method
        diagnostics["sensitivity_step_sizes"] = sens_bundle.step_sizes.tolist()

        result = replace(
            base,
            model_id=self.model_id,
            jacobian=sens_bundle.jacobian if ForwardOutput.JACOBIAN in request.outputs else None,
            sensitivity=sens_bundle.sensitivity_tl_db if ForwardOutput.SENSITIVITY in request.outputs else None,
            diagnostics=diagnostics,
        )
        return result.validate(request)
