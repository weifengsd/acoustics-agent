"""Constant-density 3D water: independent impedance and full AT field checks."""
from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
import numpy as np
import pytest
from pyacoustics.schema import BoundaryCondition
from pyacoustics.forward import ForwardRequest,ForwardScenario,ForwardCapabilityError
from pyacoustics.forward3d import NativeBellhop3DForwardModel
from pyacoustics.forward_at_bellhop3d import ATBellhop3DForwardModel
from pyacoustics.solvers.bellhop3d.material import constant_water_density
from pyacoustics.solvers.bellhop3d.boundary import reflect_ray_3d
from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
from tests.unit.test_forward3d import small_config

@pytest.mark.parametrize('density',[.8,1.,1.025,1.2])
@pytest.mark.parametrize('angle',[20.,60.,90.])
def test_fluid_impedance_is_passive_and_invariant_to_normal_orientation(density,angle):
    c=1500.;cb=1200.;rhob=.9;t=np.radians(angle);empty=np.zeros(0)
    q1=np.sin(t)/c;q2=np.sqrt(1/cb**2-(np.cos(t)/c)**2)
    expected=(rhob*q1-density*q2)/(rhob*q1+density*q2)
    for hit,sign in [(1,-1),(-1,1)]:
        for normal in [-1.,1.]:
            xi,eta,zeta,R=reflect_ray_3d(np.cos(t)/c,0.,sign*np.sin(t)/c,hit,0.,0.,rhob,cb,0.,0.,0.,c,
                empty,empty,empty,empty,empty,empty,surf_rho=rhob,surf_c=cb,normal_z=normal,water_density=density)
            np.testing.assert_allclose(R,expected,rtol=2e-14,atol=2e-15)
            assert abs(R)<=1
            np.testing.assert_allclose([xi,eta,zeta],[np.cos(t)/c,0.,-sign*np.sin(t)/c],atol=1e-18)


def test_density_changes_only_boundary_amplitude_not_geometry_time_or_Q():
    c=small_config();c.geometry.source.depths=[100.];c.geometry.source.x=[0.];c.geometry.source.y=[0.]
    c.geometry.receivers.ranges=[200.];c.solver.elevation_angles=(-45.,-45.);c.solver.azimuth_angles=(0.,0.)
    c.solver.num_elevation_beams=c.solver.num_azimuth_beams=1;c.solver.step_size=2.;c.solver.box_x=150.;c.solver.box_y=150.
    c.environment.surface=BoundaryCondition('acousto-elastic',depth=0.,c_p=1200.,c_s=0.,density=.9)
    engine=PyBellhop3D(c);base=engine.run_ray_tracing(include_phi=True)[0]
    for layer in c.environment.ssp.data:layer.density=1.2
    changed=engine.run_ray_tracing(include_phi=True)[0]
    for i in [0,1,2,3,4,5,6,9,10,11,12,13,14]:np.testing.assert_array_equal(base[i],changed[i])
    assert base[15]==changed[15]==1 and not np.array_equal(base[7],changed[7])
    assert np.max(changed[7])<=1.+1e-14
    assert engine.water_density==1.2


@pytest.mark.parametrize('value',[0.,-1.,np.nan,np.inf,True,1+1j])
def test_invalid_water_density_rejected_before_tracing(value,monkeypatch):
    c=small_config()
    for layer in c.environment.ssp.data:layer.density=value
    def unexpected(*a,**k):pytest.fail('invalid density reached tracing')
    monkeypatch.setattr('pyacoustics.solvers.bellhop3d.core.trace_single_ray_3d',unexpected)
    with pytest.raises(ValueError,match='density'):PyBellhop3D(c)


def test_variable_density_and_nonunit_H_remain_explicitly_unsupported():
    c=small_config();c.environment.ssp.data[0].density=1.025
    with pytest.raises(NotImplementedError,match='constant'):PyBellhop3D(c)
    with pytest.raises(ForwardCapabilityError,match='constant'):
        NativeBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c),ForwardRequest.coherent_field())
    c.environment.ssp.type='hexahedral-3d'
    for layer in c.environment.ssp.data:layer.density=1.025
    with pytest.raises(NotImplementedError,match='hexahedral'):constant_water_density(c.environment)


@pytest.mark.parametrize('boundary',['fluid','elastic','surface-fluid','grain'])
def test_full_nonunit_density_field_matches_unmodified_AT(boundary):
    directory=os.environ.get('AT_BIN_PATH')
    if not directory or not any((Path(directory)/n).is_file() for n in ['bellhop3d','bellhop3d.exe']):pytest.skip('AT_BIN_PATH with Bellhop3D required')
    c=small_config();c.frequency=100.;c.environment.ssp.type='c-linear'
    for layer in c.environment.ssp.data:layer.density=1.025
    c.environment.bottom=BoundaryCondition('acousto-elastic',depth=200.,c_p=1800.,c_s=0.,density=1.8,attenuation_p=.3)
    if boundary=='elastic':c.environment.bottom.c_s=600.;c.environment.bottom.attenuation_s=.1
    elif boundary=='surface-fluid':c.environment.surface=BoundaryCondition('acousto-elastic',depth=0.,c_p=1200.,density=.9,attenuation_p=.1)
    elif boundary=='grain':c.environment.bottom=BoundaryCondition('grain-size',depth=200.,grain_size_phi=3.)
    c.geometry.source.depths=[80.,100.];c.geometry.source.x=[10.,-5.];c.geometry.source.y=[0.,15.]
    c.geometry.receivers.ranges=[300.,500.];c.geometry.receivers.depths=[80.,100.];c.geometry.receivers.bearings_deg=[-10.,10.]
    c.solver.elevation_angles=(-40.,40.);c.solver.azimuth_angles=(-30.,30.);c.solver.num_elevation_beams=41;c.solver.num_azimuth_beams=5
    c.solver.step_size=2.;c.solver.box_x=c.solver.box_y=600.;c.solver.box_z=300.
    scene=replace(ForwardScenario.from_simulation_config(c),frequencies_hz=(100.,200.));request=ForwardRequest.coherent_field()
    native=NativeBellhop3DForwardModel(c.solver).run(scene,request);reference=ATBellhop3DForwardModel(c.solver,at_bin_path=directory).run(scene,request)
    assert native.pressure.shape==reference.pressure.shape==(2,2,2,2,2,2,2)
    assert native.pressure.size==128
    assert np.linalg.norm(native.pressure-reference.pressure)/np.linalg.norm(reference.pressure)<=1e-3
    delta=abs(native.transmission_loss_db-reference.transmission_loss_db)
    assert np.median(delta)<=.2 and np.percentile(delta,95)<=1.
    assert native.diagnostics['water_density_g_cm3']==1.025
