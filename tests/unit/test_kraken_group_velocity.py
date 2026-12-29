from copy import deepcopy
import numpy as np
import pytest

from tools.audit_kraken_complex_norm import scenario
from pyacoustics.schema import BoundaryCondition
from pyacoustics.solvers.kraken import PyKraken


def solve(config):
    config.solver.n_mesh_points=200
    config.solver.mesh_multiplier=[1,2,4]
    return PyKraken(config).run_normal_modes()


def test_ideal_guide_group_speed_is_not_phase_speed():
    config=scenario(0.,0.)
    config.environment.bottom=BoundaryCondition("rigid",depth=100.)
    result=solve(config)
    expected=1500.**2*result["wavenumbers"].real/(2*np.pi*config.frequency)
    np.testing.assert_allclose(result["group_speeds"],expected,rtol=1e-9,atol=1e-7)
    np.testing.assert_allclose(result["at_group_speeds"],expected,rtol=1e-9,atol=1e-7)
    assert max(result["group_speeds"])<1500.<min(result["phase_speeds"])


@pytest.mark.parametrize("model",[None,"thorp","francois-garrison"])
def test_material_and_boundary_derivative_matches_independent_frequency_solves(model):
    config=scenario()
    config.environment.attenuation_units="M"
    for point in config.environment.ssp.data:
        point.attenuation=.003
    config.environment.bottom.attenuation_p=.01
    config.environment.absorption_model=model
    center=solve(config)
    estimates=[]
    for fraction in [.002,.001,.0005]:
        high=deepcopy(config)
        low=deepcopy(config)
        high.frequency=config.frequency*(1+fraction)
        low.frequency=config.frequency*(1-fraction)
        plus=solve(high)["wavenumbers"]
        minus=solve(low)["wavenumbers"]
        assert len(plus)==len(minus)==len(center["wavenumbers"])
        estimates.append((plus-minus)/(4*np.pi*config.frequency*fraction))
    assert np.max(abs(estimates[-1]-estimates[-2])/abs(estimates[-1]))<1e-4
    np.testing.assert_allclose(center["group_slowness_s_per_m"],estimates[-1],rtol=2e-4,atol=1e-9)
    np.testing.assert_allclose(center["group_speeds"],1/estimates[-1].real,rtol=2e-4)
    assert max(abs(np.asarray(center["group_speeds"])-np.asarray(center["at_group_speeds"])))>.001


def test_phase_group_and_at_real_of_complex_reciprocal_are_explicitly_different():
    config=scenario(1.,2.)
    result=solve(config)
    slowness=np.asarray(result["group_slowness_s_per_m"])
    np.testing.assert_allclose(result["group_speeds"],1/slowness.real,rtol=1e-13)
    assert "1/Re" in result["group_velocity_definition"]
    assert "Re(1/Slow)" in result["at_group_velocity_definition"]


def test_perturbative_radiating_mode_is_unavailable_not_zero():
    config=scenario(0.,0.)
    config.solver.phase_speed_limits=(1500.,2200.)
    result=solve(config)
    unavailable=[i for i,status in enumerate(result["group_velocity_status"]) if status!="available"]
    assert unavailable
    assert all(result["group_speeds"][i] is None for i in unavailable)
    assert all(result["group_slowness_s_per_m"][i] is None for i in unavailable)


def test_standard_forward_details_keep_mode_cap_and_definition():
    from pyacoustics.benchmarks.ocean import ocean_case
    from pyacoustics.models import create_forward_model
    from pyacoustics.forward import ForwardRequest
    result=create_forward_model("kraken",depth_step_m=.5,max_modes=3).run(
        ocean_case("pekeris100"),ForwardRequest.coherent_field())
    detail=result.diagnostics["runs"][0]
    assert len(detail["group_speeds_mps"])==detail["mode_count"]==3
    assert detail["group_velocity_status"]==["available"]*3
    assert detail["group_velocity_range_mps"]==[min(detail["group_speeds_mps"]),max(detail["group_speeds_mps"])]
    assert "1/Re" in detail["group_velocity_definition"]


def test_zero_wavenumber_is_explicitly_unavailable_without_nonfinite_numbers():
    from pyacoustics.solvers.kraken.group_velocity import group_velocity_diagnostics
    config=scenario(0.,0.)
    result=group_velocity_diagnostics(config.environment,100.,np.asarray([0j]),
        np.zeros((1,3),complex),np.asarray([0.,50.,100.]),np.asarray([0]),np.asarray([2]),np.asarray([1.]))
    assert result["group_speeds"]==[None]
    assert result["at_group_speeds"]==[None]
    assert result["group_velocity_status"]==["zero-wavenumber"]


@pytest.mark.parametrize("step",[0.,1.,np.nan])
def test_invalid_frequency_step_rejected(step):
    from pyacoustics.solvers.kraken.group_velocity import group_velocity_diagnostics
    config=scenario(0.,0.)
    with pytest.raises(ValueError,match="frequency step"):
        group_velocity_diagnostics(config.environment,100.,np.asarray([],complex),np.zeros((0,3)),
            np.asarray([0.,50.,100.]),np.asarray([0]),np.asarray([2]),np.asarray([1.]),step)
