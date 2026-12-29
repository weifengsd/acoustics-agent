"""Contract tests for PreparedForwardSession, derivative outputs, and unified GPL licensing."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tomllib

import numpy as np
import pytest

from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.execution import verify_result_receipt
from pyacoustics.forward import (
    ForwardCapabilityError,
    ForwardOutput,
    ForwardRequest,
    ForwardResult,
    RunGrid,
)
from pyacoustics.models import COMMON_PRESSURE_MODELS, create_forward_model
from pyacoustics.schema import ReceiverModel


def _scene():
    scenario = ocean_case("pekeris100")
    ranges = [500.0, 1000.0]
    depths = [50.0, 100.0]
    return replace(
        scenario,
        receivers=ReceiverModel(ranges, depths),
        run_grid=RunGrid.from_sequences(ranges, depths),
    )


def test_prepared_session_matches_direct_run_and_keeps_receipt():
    base = _scene()
    model = create_forward_model("snap", depth_step_m=10.0, max_modes=30, scan_points=512)
    request = ForwardRequest.coherent_field()
    session = model.prepare(base, request, parameter_paths=["environment.bottom.c_p"])

    first = session.evaluate([1850.0])
    second = session.evaluate({"environment.bottom.c_p": 1950.0})

    expected_first_scene = deepcopy(base)
    expected_first_scene.environment.bottom.c_p = 1850.0
    direct_first = model.run(expected_first_scene, request)

    expected_second_scene = deepcopy(base)
    expected_second_scene.environment.bottom.c_p = 1950.0
    direct_second = model.run(expected_second_scene, request)

    assert verify_result_receipt(first)
    assert verify_result_receipt(second)
    np.testing.assert_array_equal(first.pressure, direct_first.pressure)
    np.testing.assert_array_equal(second.pressure, direct_second.pressure)
    assert base.environment.bottom.c_p == 1800.0


def test_prepared_session_rejects_bad_paths_and_nonfinite_values():
    base = _scene()
    model = create_forward_model("snap")
    with pytest.raises(AttributeError):
        model.prepare(base, ForwardRequest.coherent_field(), parameter_paths=["environment.missing_attr"])
    session = model.prepare(base, ForwardRequest.coherent_field(), parameter_paths=["environment.bottom.c_p"])
    with pytest.raises(ValueError, match="finite"):
        session.evaluate([float("nan")])
    with pytest.raises(ValueError, match="length"):
        session.evaluate([])


def test_forward_result_validates_jacobian_and_sensitivity_outputs():
    req_jac = ForwardRequest(outputs=frozenset({ForwardOutput.PRESSURE, ForwardOutput.JACOBIAN}))
    res_ok = ForwardResult(
        model_id="test",
        frequency_hz=100.0,
        source_depths_m=np.asarray([30.0]),
        receiver_depths_m=np.asarray([50.0]),
        ranges_m=np.asarray([500.0, 1000.0]),
        pressure=np.ones((1, 1, 2), dtype=np.complex128),
        jacobian=np.zeros((1, 1, 2, 1), dtype=np.complex128),
    ).validate(req_jac)
    assert res_ok.jacobian is not None

    res_missing = ForwardResult(
        model_id="test",
        frequency_hz=100.0,
        source_depths_m=np.asarray([30.0]),
        receiver_depths_m=np.asarray([50.0]),
        ranges_m=np.asarray([500.0, 1000.0]),
        pressure=np.ones((1, 1, 2), dtype=np.complex128),
    )
    with pytest.raises(ForwardCapabilityError, match="jacobian"):
        res_missing.validate(req_jac)

    with pytest.raises(ValueError, match="finite"):
        ForwardResult(
            model_id="test",
            frequency_hz=100.0,
            source_depths_m=np.asarray([30.0]),
            receiver_depths_m=np.asarray([50.0]),
            ranges_m=np.asarray([500.0, 1000.0]),
            pressure=np.ones((1, 1, 2), dtype=np.complex128),
            sensitivity=np.asarray([np.nan]),
        )


def test_license_and_common_model_export():
    root = Path(__file__).resolve().parents[2]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["license"] == "GPL-3.0-or-later"
    assert "GNU GENERAL PUBLIC LICENSE" in (root / "LICENSE").read_text(encoding="utf-8")
    assert {"bellhop", "kraken", "snap", "snaprd", "prosim", "ramgeo", "oast", "orca", "gama"} <= COMMON_PRESSURE_MODELS


def test_snap_cell_energy_matches_high_order_quadrature():
    from scipy.special import roots_legendre
    from pyacoustics.solvers.snap import _propagate_snap_state, _snap_cell_energy

    pts, wts = roots_legendre(12)
    pts = 0.5 * (pts + 1.0)
    wts = 0.5 * wts
    omega = 2.0 * np.pi * 1000.0
    density = 1.5
    speed = 1520.0
    p0, f0 = 0.73, -0.41

    cases = [
        (0.5, omega / 1500.0 - 0.15),   # propagating
        (0.5, omega / 1500.0 + 0.15),   # evanescent
        (0.5, omega / speed + 1.0e-5),  # near turning point (|q^2| h^2 < 1e-6)
    ]
    for h, k in cases:
        for signed_h in (h, -h):
            analytic = _snap_cell_energy(p0, f0, float(k), omega, speed, density, signed_h)
            quad = 0.0
            for pos, weight in zip(pts, wts):
                pv, _ = _propagate_snap_state(
                    np.asarray([p0 + 0.0j]),
                    np.asarray([f0 + 0.0j]),
                    np.asarray([float(k)]),
                    omega=omega,
                    speed=speed,
                    density=density,
                    thickness=signed_h * pos,
                )
                quad += float(weight) * float(np.real(pv[0])) ** 2 * abs(signed_h) / density
            np.testing.assert_allclose(analytic, quad, rtol=1.0e-12, atol=1.0e-14)
