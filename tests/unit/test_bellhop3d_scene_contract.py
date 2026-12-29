"""3D material defaults, finite-domain endpoints and exact input identity."""
from copy import deepcopy
import numpy as np
import pytest

from pyacoustics.forward import ForwardCapabilityError, ForwardRequest, ForwardScenario
from pyacoustics.forward3d import NativeBellhop3DForwardModel
from pyacoustics.schema import BoundaryCondition
from pyacoustics.simulation import Simulation
from pyacoustics.solvers.bellhop3d.arrivals import compute_arrival_grid_3d
from pyacoustics.solvers.bellhop3d.beam import last_range_segment, receiver_in_segment_range
from pyacoustics.solvers.bellhop3d.material import halfspace_material
from pyacoustics.solvers.external_io import generate_at_bellhop3d_env
from tests.unit.test_bellhop3d_arrivals import _direct_3d_arrival_config
from tests.unit.test_forward3d import small_config


def test_native_bottom_defaults_are_exported_without_new_physics(tmp_path):
    c = small_config()
    c.environment.bottom = BoundaryCondition("acousto-elastic", depth=200., attenuation_p=None)
    material = halfspace_material(c.environment.bottom, "bottom")
    assert material == dict(c_p=1500., c_s=0., density=1., attenuation_p=0., attenuation_s=0.)
    generate_at_bellhop3d_env(c, tmp_path/"implicit.env")
    assert "200.0 1500.0 0.0 1.0 0.0 0.0 /" in (tmp_path/"implicit.env").read_text()
    explicit = deepcopy(c)
    for key, value in material.items(): setattr(explicit.environment.bottom, key, value)
    fields = []
    for config in (c, explicit):
        sim = Simulation(config)
        sim.compute_coherent_tl_3d_receiver_grid(r_grid=np.array([100., 200.]), z_grid=np.array([100.]), theta_grid_deg=np.array([0.]))
        fields.append(sim._coherent_pressure_receiver_grid_3d[0])
    np.testing.assert_array_equal(*fields)


@pytest.mark.parametrize("side,key", [("bottom","c_p"),("bottom","density"),("surface","c_p"),("surface","density")])
def test_standard_missing_halfspace_field_is_rejected_before_numerics(side, key, monkeypatch):
    from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
    c = small_config()
    boundary = BoundaryCondition("acousto-elastic", depth=200. if side == "bottom" else 0., c_p=1700., density=1.8)
    setattr(boundary,key,None);setattr(c.environment,side,boundary)
    monkeypatch.setattr(PyBellhop3D, "run_beam_tracing", lambda *a,**k:pytest.fail("missing material reached tracing"))
    with pytest.raises(ForwardCapabilityError,match=key):
        NativeBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), ForwardRequest.coherent_field())


@pytest.mark.parametrize("key,value",[("c_p",0.),("density",-1.),("c_s",np.inf),("attenuation_p",-1.),("attenuation_s",.1)])
def test_invalid_material_is_rejected_by_native_and_exporter(key,value,tmp_path):
    from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
    c = small_config();c.environment.bottom=BoundaryCondition("acousto-elastic",depth=200.,c_p=1700.,density=1.8)
    setattr(c.environment.bottom,key,value)
    with pytest.raises(ValueError):PyBellhop3D(c).run_ray_tracing()
    with pytest.raises(ValueError):generate_at_bellhop3d_env(c,tmp_path/"bad.env")


def test_terminal_range_endpoint_is_present_in_field_and_arrivals():
    c = _direct_3d_arrival_config();c.geometry.receivers.ranges=[50.,100.];c.solver.box_x=100.;c.solver.box_y=100.;c.solver.step_size=10.
    simulation=Simulation(c)
    simulation.compute_coherent_tl_3d_receiver_grid(r_grid=np.array([50.,100.]),z_grid=np.array([100.]),theta_grid_deg=np.array([0.]))
    field=simulation._coherent_pressure_receiver_grid_3d[0][0,0]
    expected=np.exp(-1j*2*np.pi*c.frequency*np.array([50.,100.])/1500.)/(2*np.pi*np.array([50.,100.]))
    np.testing.assert_allclose(field,expected,rtol=1e-12,atol=1e-14)
    arrivals=compute_arrival_grid_3d(c)
    for i,r in enumerate([50.,100.]):
        a=arrivals.arrivals[i,0,0,0]
        assert a.count==1
        np.testing.assert_allclose(a.amplitudes,[1/(2*np.pi*r)],rtol=1e-12)
        np.testing.assert_allclose(a.delays,[r/1500.],rtol=1e-12)


def test_trailing_event_duplicates_keep_the_last_physical_segment():
    x=np.array([0.,50.,100.,100.]);y=np.zeros(4);z=np.ones(4)*100.
    assert last_range_segment(x,y,z,0.,0.)==2
    assert not receiver_in_segment_range(100.,50.,100.,False)
    assert receiver_in_segment_range(100.,50.,100.,True)
    assert receiver_in_segment_range(50.,100.,50.,False)
    assert not receiver_in_segment_range(100.+1e-8,50.,100.,True)


def test_dense_terminal_receivers_do_not_reverse_the_index_walk():
    c=_direct_3d_arrival_config();c.geometry.receivers.ranges=[99.9999,100.];c.solver.box_x=100.;c.solver.box_y=100.;c.solver.step_size=10.
    sim=Simulation(c)
    sim.compute_coherent_tl_3d_receiver_grid(r_grid=np.asarray(c.geometry.receivers.ranges),z_grid=np.array([100.]),theta_grid_deg=np.array([0.]))
    actual=sim._coherent_pressure_receiver_grid_3d[0][0,0]
    ranges=np.asarray(c.geometry.receivers.ranges)
    expected=np.exp(-1j*2*np.pi*c.frequency*ranges/1500.)/(2*np.pi*ranges)
    np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-14)


def test_reflected_asymmetric_matrix_is_mapped_by_source_family():
    from pyacoustics.schema import Bathymetry3DModel
    from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
    c=small_config();c.solver.elevation_angles=(20.,40.);c.solver.num_elevation_beams=2
    # A planar reflector in constant water has no dynamic curvature jump.
    # Use a real water gradient so this test actually exercises unequal
    # cross-components rather than accepting a diagonal-only fixture.
    c.environment.ssp.data[-1].c=1540.
    c.solver.azimuth_angles=(0.,0.);c.solver.num_azimuth_beams=1
    c.geometry.receivers.ranges=[600.]
    c.environment.bottom.bathymetry_3d=Bathymetry3DModel([-1000.,2000.],[-1000.,2000.],[[170.,200.],[230.,260.]])
    solver=PyBellhop3D(c);raw=solver.run_ray_tracing(include_phi=True);beam=solver.run_beam_tracing()
    assert any(np.linalg.norm(ray[4]-ray[5])>1e-8 for ray in raw)
    for i,ray in enumerate(raw):
        np.testing.assert_array_equal(beam["rays_q12"][i],ray[5])
        np.testing.assert_array_equal(beam["rays_q21"][i],ray[4])
    assert "raw ray tuples retain family rows" in beam["dynamic_matrix_layout"]
