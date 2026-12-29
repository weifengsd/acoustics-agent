"""Local material scaling, input rejection and reflected-pressure oracle."""
from copy import deepcopy
import os

import numpy as np
import pytest

from pyacoustics.benchmarks.bellhop_grain import grain_reflection_config, grain_pressure_pair
from pyacoustics.solvers.attenuation import grain_size_to_geoacoustic
from pyacoustics.solvers.bellhop.boundary import grain_reflection_material_2d
from pyacoustics.solvers.bellhop.core import PyBellhop
from pyacoustics.solvers.external_io import generate_at_bellhop_env


@pytest.mark.parametrize("speed",[1450.,1500.,1650.])
def test_grain_material_uses_local_water_speed(speed):
    ratio, _, loss = grain_size_to_geoacoustic(3.)
    cp, cs, alpha, alpha_s = grain_reflection_material_2d(ratio,loss,speed)
    np.testing.assert_allclose([cp,cs,alpha,alpha_s],
        [ratio*speed,0.,loss*speed/1500.*8.6858896*2*np.pi,0.],rtol=1e-14)


@pytest.mark.parametrize("side",["surface","bottom"])
@pytest.mark.parametrize("phi",[None,-1.1,9.1,float("nan")])
def test_grain_native_and_export_reject_invalid_phi(side,phi,tmp_path):
    config=grain_reflection_config(side)
    getattr(config.environment,side).grain_size_phi=phi
    with pytest.raises(ValueError):
        PyBellhop(config)
    with pytest.raises(ValueError):
        generate_at_bellhop_env(config,tmp_path/"bad.env")


def test_surface_grain_export_and_configuration(tmp_path):
    config=grain_reflection_config("surface")
    native=PyBellhop(config)
    ratio,rho,loss=grain_size_to_geoacoustic(3.)
    np.testing.assert_allclose([native.surf_grain_speed_ratio,native.surf_rho,native.surf_grain_loss_parameter],[ratio,rho,loss])
    path=tmp_path/"surface.env"
    generate_at_bellhop_env(config,path)
    lines=path.read_text().splitlines()
    assert lines[3]=="'CGW'"
    assert lines[4]=="0.0 3.0 /"


def test_weak_launch_pattern_stops_ray_and_beam_tracing():
    config=grain_reflection_config()
    config.geometry.source.beam_pattern=[(-90.,-60.),(90.,-60.)]
    solver=PyBellhop(config)
    assert all(len(ray[0])==2 for ray in solver.run_ray_tracing())
    beam=solver.run_beam_tracing()
    np.testing.assert_array_equal(beam["ray_npts"],2)
    np.testing.assert_allclose(abs(beam["ray_amp"][:,0]),.001)


@pytest.mark.parametrize("side",["surface","bottom"])
def test_grain_rejects_ambiguous_five_column_material(side,tmp_path):
    config=grain_reflection_config(side)
    boundary=getattr(config.environment,side)
    setattr(boundary,"altimetry_geoacoustics" if side=="surface" else "bathymetry_geoacoustics",[[1600.,0.,1.8,.5,0.]])
    with pytest.raises(ValueError,match="cannot mix"):
        PyBellhop(config)
    with pytest.raises(ValueError,match="cannot mix"):
        generate_at_bellhop_env(config,tmp_path/"bad.env")


@pytest.mark.parametrize("side,water",[("bottom","1600"),("surface","1600"),("bottom","gradient")])
def test_reflected_grain_pressure_matches_at(side,water):
    root=os.environ.get("AT_INTEGRATION_ROOT")
    if not root:
        pytest.skip("AT_INTEGRATION_ROOT selects the grain pressure oracle")
    config=grain_reflection_config(side,water=water)
    native,reference=grain_pressure_pair(config,os.path.join(root,"bin"))
    assert np.linalg.norm(native-reference)/np.linalg.norm(reference)<1e-3
    # No straight path reaches these receivers in the restricted launch fan.
    direct=np.degrees(np.arctan2(np.asarray(config.geometry.receivers.depths)-100.,400.))
    assert not np.any((direct>=config.solver.angles[0]) & (direct<=config.solver.angles[1]))
    changed=deepcopy(config)
    getattr(changed.environment,side).grain_size_phi=9.
    changed_native,_=grain_pressure_pair(changed,os.path.join(root,"bin"))
    assert np.linalg.norm(changed_native-native)/np.linalg.norm(native)>.05


@pytest.mark.parametrize("beam_type,source_type",[("geometric_hat","point"),
    ("geometric_hat","line"),("geometric_gaussian","line")])
def test_geometric_source_phase_and_scaling_match_raw_at_pressure(beam_type,source_type):
    root=os.environ.get("AT_INTEGRATION_ROOT")
    if not root:
        pytest.skip("AT_INTEGRATION_ROOT selects the pressure phase oracle")
    config=grain_reflection_config()
    config.solver.beam_type=beam_type
    config.solver.source_type=source_type
    native,reference=grain_pressure_pair(config,os.path.join(root,"bin"))
    assert np.linalg.norm(native-reference)/np.linalg.norm(reference)<1e-3


@pytest.mark.parametrize("run_type",["I","S"])
def test_gaussian_line_source_intensity_modes_match_at(run_type):
    from pyacoustics.solvers.bellhop.tl_parity import compute_native_tl_grid,run_at_tl_grid
    root=os.environ.get("AT_INTEGRATION_ROOT")
    if not root:
        pytest.skip("AT_INTEGRATION_ROOT selects the intensity oracle")
    config=grain_reflection_config()
    config.solver.source_type="line"
    ranges=np.asarray(config.geometry.receivers.ranges)
    depths=np.asarray(config.geometry.receivers.depths)
    native=compute_native_tl_grid(config,ranges,depths,run_type=run_type)
    reference=run_at_tl_grid(config,ranges,depths,run_type=run_type,at_bin_path=os.path.join(root,"bin"))
    active=(native<119.) & (reference<119.)
    assert active.sum()>=10
    assert np.max(abs(native[active]-reference[active]))<.01
