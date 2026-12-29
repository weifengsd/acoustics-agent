"""Unit tests for ForwardOutput.JACOBIAN/SENSITIVITY and compute_sensitivity tool."""

from __future__ import annotations

import math

import numpy as np

from pyacoustics.agent_tools import compute_sensitivity, run_study
from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import ForwardOutput, ForwardRequest
from pyacoustics.mcp import TOOL_DEFINITIONS, dispatch_tool
from pyacoustics.models import create_forward_model
from pyacoustics.sensitivity import SensitivityForwardModel, compute_forward_sensitivity


def _short_pekeris():
    return {
        "benchmark": "pekeris100",
        "range_min_m": 1000.0,
        "range_max_m": 5000.0,
        "range_step_m": 500.0,
    }


def test_sensitivity_forward_model_delivers_contract_validated_jacobian_and_sensitivity():
    base = create_forward_model(
        "kraken",
        depth_step_m=0.5,
        max_modes=1000,
        radial_transform="hankel",
        phase_speed_limits=(1500.0, 20000.0),
    )
    wrapped = SensitivityForwardModel(base, ["bottom_c_p_mps", "source_depth_m"])
    req = ForwardRequest(
        frozenset(
            {
                ForwardOutput.PRESSURE,
                ForwardOutput.TL,
                ForwardOutput.JACOBIAN,
                ForwardOutput.SENSITIVITY,
            }
        )
    )
    assert wrapped.supports(req)

    scene = ocean_case("pekeris100")
    res = wrapped.run(scene, req)
    assert res.jacobian is not None
    assert res.sensitivity is not None
    assert res.jacobian.shape == (2,) + res.pressure.shape
    assert res.sensitivity.shape == (2,) + res.transmission_loss_db.shape
    assert np.all(np.isfinite(res.jacobian))
    assert np.all(np.isfinite(res.sensitivity))

    # Analytical chain rule check: dTL/dp == (-20 / ln(10)) * Re((dP/dp) / P)
    p = res.pressure
    mask = np.abs(p) > 1.0e-8
    for idx in range(2):
        analytic_dtl = (-20.0 / math.log(10.0)) * np.real(res.jacobian[idx][mask] / p[mask])
        numeric_dtl = res.sensitivity[idx][mask]
        rel_err = float(np.linalg.norm(analytic_dtl - numeric_dtl) / np.linalg.norm(analytic_dtl))
        assert rel_err < 1.0e-3


def test_central_difference_step_stability_on_kraken():
    model = create_forward_model(
        "kraken",
        depth_step_m=0.5,
        max_modes=1000,
        radial_transform="hankel",
        phase_speed_limits=(1500.0, 20000.0),
    )
    scene = ocean_case("pekeris100")
    s1 = compute_forward_sensitivity(model, scene, ["bottom_c_p_mps"], relative_step=1.0e-4)
    s2 = compute_forward_sensitivity(model, scene, ["bottom_c_p_mps"], relative_step=5.0e-5)
    rel_diff = float(np.linalg.norm(s1.jacobian - s2.jacobian) / np.linalg.norm(s2.jacobian))
    assert rel_diff < 1.0e-3


def test_compute_sensitivity_tool_mcp_and_study():
    tool_names = {t["name"] for t in TOOL_DEFINITIONS}
    assert "compute_sensitivity" in tool_names

    res = dispatch_tool(
        "compute_sensitivity",
        {
            "scene": _short_pekeris(),
            "parameters": ["bottom_c_p_mps", "bottom_density_g_cm3", "bottom_attenuation_p_db_per_lambda"],
            "model": "kraken",
            "controls": {
                "depth_step_m": 0.5,
                "max_modes": 1000,
                "radial_transform": "hankel",
                "phase_speed_limits": [1500.0, 20000.0],
            },
        },
    )
    assert res.ok is True
    assert len(res.data["ranked_parameters"]) == 3
    assert res.receipt is not None and res.receipt["has_execution_receipt"] is True

    study = run_study(
        {
            "title": "Pekeris100 Geoacoustic Sensitivity",
            "kind": "sensitivity",
            "scene": _short_pekeris(),
            "parameters": {
                "parameters": ["bottom_c_p_mps", "bottom_attenuation_p_db_per_lambda"],
                "model": "gama",
            },
        }
    )
    assert study.ok is True
    assert study.data["kind"] == "sensitivity"
