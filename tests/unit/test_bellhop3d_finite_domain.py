"""Independent path/time checks for finite-domain 3D ray integration."""
from copy import deepcopy
import numpy as np
import pytest

from pyacoustics.schema import Bathymetry3DModel, SSPModel, SSPLayer, SourceModel
from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
from pyacoustics.solvers.bellhop3d.domain import finite_domain_limits, domain_accepted_step
from pyacoustics.simulation import Simulation
from pyacoustics.solvers.bellhop3d.arrivals import compute_arrival_grid_3d
from tests.unit.test_bellhop3d_arrivals import _direct_3d_arrival_config


def straight_config(elevation,azimuth):
    c=_direct_3d_arrival_config()
    c.solver.elevation_angles=(elevation,elevation);c.solver.azimuth_angles=(azimuth,azimuth)
    c.solver.step_size=10.;c.solver.box_x=100.0001;c.solver.box_y=73.0002;c.solver.box_z=160.0003
    c.geometry.receivers.ranges=[200.]
    return c


@pytest.mark.parametrize("elevation,azimuth",[(0.,0.),(0.,180.),(0.,90.),(0.,-90.),(25.,30.),(-25.,30.),(60.,0.)])
def test_uniform_ray_ends_exactly_on_first_box_face(elevation,azimuth):
    c=straight_config(elevation,azimuth)
    ray=PyBellhop3D(c).run_ray_tracing(include_phi=True)[0]
    direction=np.array([np.cos(np.radians(elevation))*np.cos(np.radians(azimuth)),
                        np.cos(np.radians(elevation))*np.sin(np.radians(azimuth)),np.sin(np.radians(elevation))])
    origin=np.array([0.,0.,100.]);lower=np.array([-c.solver.box_x,-c.solver.box_y,-c.solver.box_z]);upper=-lower
    times=[]
    for i,v in enumerate(direction):
        if abs(v)>1e-14:times.append(((upper[i] if v>0 else lower[i])-origin[i])/v)
    length=min(times)
    # Selected rays must reach the box before the 0/200 m water reflectors.
    endpoint=origin+length*direction
    assert 0.<endpoint[2]<200.
    np.testing.assert_allclose([ray[j][-1] for j in range(3)],endpoint,rtol=0.,atol=2e-12)
    np.testing.assert_allclose(ray[9][-1],length/1500.,rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose([ray[3][-1],ray[6][-1]],[length,length],rtol=1e-12,atol=1e-12)
    for i in range(3):assert np.min(ray[i])>=lower[i] and np.max(ray[i])<=upper[i]


@pytest.mark.parametrize("kind",["bathymetry","altimetry","hexahedral"])
def test_finite_support_caps_every_record_including_subminimum_final_step(kind):
    c=straight_config(0.,0.);c.solver.box_x=c.solver.box_y=200.
    axes=[-100.,100.0001]
    # An asymmetric y interval keeps the triangulation diagonal behind the
    # launch, so the final interval really is shorter than the h_min floor.
    if kind=="bathymetry":c.environment.bottom.bathymetry_3d=Bathymetry3DModel(axes,[-10.,100.],[[200.,200.],[200.,200.]])
    elif kind=="altimetry":c.environment.surface.altimetry_3d=Bathymetry3DModel(axes,[-10.,100.],[[0.,0.],[0.,0.]])
    else:c.environment.ssp=SSPModel(data=[],type="hexahedral-3d",x=axes,y=[-10.,100.],z=[0.,200.],c=np.full((2,2,2),1500.).tolist())
    ray=PyBellhop3D(c).run_ray_tracing(include_phi=True)[0]
    assert ray[0][-1]==axes[-1] and np.max(ray[0])==axes[-1]
    assert 0.<ray[0][-1]-ray[0][-2]<.001*c.solver.step_size
    np.testing.assert_allclose(ray[9][-1],axes[-1]/1500.,rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose(ray[3][-1],axes[-1],rtol=1e-12)


def test_source_at_edge_can_launch_inward_or_tangent_without_fabricated_escape():
    c=straight_config(0.,180.);c.geometry.source.x=[100.];c.solver.box_x=c.solver.box_y=200.
    c.environment.bottom.bathymetry_3d=Bathymetry3DModel([-100.,100.],[-100.,100.],[[200.,200.],[200.,200.]])
    inward=PyBellhop3D(c).run_ray_tracing()[0]
    assert inward[0][-1]==-100. and len(inward[0])>2
    c.solver.azimuth_angles=(90.,90.)
    tangent=PyBellhop3D(c).run_ray_tracing()[0]
    np.testing.assert_array_equal(tangent[0],np.full(len(tangent[0]),100.))
    assert tangent[1][-1]==100. and len(tangent[0])>2
    c.solver.azimuth_angles=(0.,0.)
    outward=PyBellhop3D(c).run_ray_tracing()[0]
    assert len(outward[0])==1


def test_outside_source_and_empty_support_are_rejected():
    c=straight_config(0.,0.);c.geometry.source.x=[101.]
    c.environment.bottom.bathymetry_3d=Bathymetry3DModel([-100.,100.],[-100.,100.],[[200.,200.],[200.,200.]])
    with pytest.raises(ValueError,match="source is outside"):PyBellhop3D(c).run_ray_tracing()
    empty=np.zeros(0)
    with pytest.raises(ValueError,match="intersection is empty"):
        finite_domain_limits(0.,0.,10.,10.,200.,np.array([20.,30.]),np.array([-10.,10.]),empty,empty,empty,empty,False)


def test_curved_modified_midpoint_hits_first_face_even_if_endpoint_reenters():
    # x(s)=4s-s² reaches x=3 at s=1, then reenters by s=4. Endpoint-only
    # clipping would miss the excursion completely.
    limits=np.array([[-10.,3.],[-10.,10.],[-10.,10.]])
    h,axis,face=domain_accepted_step((0.,0.,0.),(4.,0.,0.),(0.,0.,0.),4.,4.,limits)
    assert h==1. and axis==0 and face==3.


def test_linear_gradient_ray_converges_to_independent_circular_arc_at_domain_edge():
    c=straight_config(5.,0.);c.geometry.source.depths=[100.]
    c.solver.box_x=300.;c.solver.box_y=500.;c.solver.box_z=300.
    c.environment.ssp=SSPModel([SSPLayer(0.,1490.),SSPLayer(200.,1510.)],type="c-linear")
    alpha=np.radians(5.);g=.1;speed=1500.;xi=np.cos(alpha)/speed;k=g*xi
    angle=np.arcsin(np.sin(alpha)-k*c.solver.box_x)
    length=(alpha-angle)/k
    exact_depth=100.+(np.cos(angle)-np.cos(alpha))/k
    exact_tau=(np.log(1/np.cos(alpha)+np.tan(alpha))-np.log(1/np.cos(angle)+np.tan(angle)))/g
    errors=[]
    for step in (10.,5.,2.5):
        c.solver.step_size=step;r=PyBellhop3D(c).run_ray_tracing(include_phi=True)[0]
        assert r[0][-1]==300. and np.max(r[0])==300.
        # For this c-linear, beta=0 medium the normal Hessian vanishes:
        # P stays 1/c0 and both Q components equal x/cos(alpha).
        np.testing.assert_allclose([r[3][-1],r[6][-1]],[300./np.cos(alpha)]*2,rtol=1e-12,atol=1e-11)
        errors.append(max(abs(r[2][-1]-exact_depth),1500.*abs(r[9][-1].real-exact_tau)))
    assert errors[1]<.3*errors[0] and errors[2]<.3*errors[1]
    assert errors[2]<1e-5


def test_actual_endpoint_after_subresolution_record_is_not_dropped():
    c=straight_config(0.,0.);edge=100.+7e-11
    c.solver.box_x=edge;c.solver.box_y=200.;c.geometry.receivers.ranges=[edge]
    sim=Simulation(c)
    sim.compute_coherent_tl_3d_receiver_grid(r_grid=np.array([edge]),z_grid=np.array([100.]),theta_grid_deg=np.array([0.]))
    actual=sim._coherent_pressure_receiver_grid_3d[0][0,0,0]
    expected=np.exp(-1j*2*np.pi*c.frequency*edge/1500.)/(2*np.pi*edge)
    np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-14)
    paths=compute_arrival_grid_3d(c).arrivals[0,0,0,0]
    assert paths.count==1
    np.testing.assert_allclose(paths.amplitudes,[1/(2*np.pi*edge)],rtol=1e-11)


def test_lossy_tiny_terminal_segment_preserves_complex_time_and_power():
    c=straight_config(0.,0.);edge=10000.00005
    c.solver.box_x=edge;c.solver.box_y=200.;c.geometry.receivers.ranges=[edge]
    for layer in c.environment.ssp.data:layer.attenuation=.02
    ci=.02*1500./(8.6858896*2*np.pi);delay=edge/complex(1500.,ci)
    expected=np.exp(-1j*2*np.pi*c.frequency*delay)/(2*np.pi*edge)
    sim=Simulation(c)
    args=dict(r_grid=np.array([edge]),z_grid=np.array([100.]),theta_grid_deg=np.array([0.]))
    sim.compute_coherent_tl_3d_receiver_grid(**args)
    np.testing.assert_allclose(sim._coherent_pressure_receiver_grid_3d[0][0,0,0],expected,rtol=1e-9,atol=1e-14)
    sim.compute_incoherent_tl_3d_receiver_grid(**args)
    np.testing.assert_allclose(sim._incoherent_pressure_receiver_grid_3d[0][0,0,0].real,2*np.pi*abs(expected)**2,rtol=1e-9,atol=1e-18)


def test_ray_buffers_are_compact_and_terminal_metadata_does_not_change_raw_state():
    c=straight_config(0.,0.);solver=PyBellhop3D(c)
    old=solver.run_ray_tracing(include_phi=True)[0]
    recorded=solver.run_ray_tracing(include_phi=True,record_terminal_derivatives=True)[0]
    for a,b in zip(old[:15],recorded[:15]):
        np.testing.assert_array_equal(a,b)
        assert b.flags.owndata and b.base is None
    assert len(recorded[0])<100 and solver.ray_terminal_derivatives[0].shape==(2,9)
    assert sum(a.nbytes for a in recorded[:15])<20000
