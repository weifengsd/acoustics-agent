"""Continuous Pekeris dispersion checks the native physical interface."""
import numpy as np
import pytest

from pyacoustics.benchmarks.ramgeo_convergence import pekeris_fluid_roots,ramgeo_horizontal_wavenumbers
from pyacoustics.solvers.ramgeo import RamGeoEnvironment,RamGeoProfile,RamGeoProperty


def pekeris_environment(dz=1.25):
    def prop(value):
        return RamGeoProperty(np.array([0.,2200.]),np.array([value,value]))
    return RamGeoEnvironment(np.array([100.]),50.,500.,20000.,100.,50.,2200.,dz,1,50.,150.,1500.,8,1,0.,
        np.array([0.,20100.]),np.array([200.,200.]),
        [RamGeoProfile(0.,(prop(1500.),prop(1800.),prop(1.8),prop(.5)))],np.empty(0))


def test_continuous_pekeris_roots_obey_fluid_boundary_condition():
    values=pekeris_fluid_roots(100.,200.,1500.,1800.,1.8,.5)
    assert len(values)==15
    assert np.all(values.imag>0)
    kw=2*np.pi*100/1500
    kb=2*np.pi*100/1800*(1+1j*.5/(40*np.pi*np.log10(np.e)))
    mu=np.sqrt(kw**2-values**2)
    gamma=np.sqrt(values**2-kb**2)
    np.testing.assert_allclose(mu/np.tan(mu*200)+gamma/1.8,0.,atol=1e-10)


def test_nodal_fluid_modes_reduce_interface_phase_error():
    exact=pekeris_fluid_roots(100.,200.,1500.,1800.,1.8,.5)
    env=pekeris_environment()
    physical=ramgeo_horizontal_wavenumbers(env,100.,18,"nodal-fluid")[:len(exact)]
    legacy=ramgeo_horizontal_wavenumbers(env,100.,18,"legacy")[:len(exact)]
    assert np.max(abs(physical-exact))<2e-6
    assert np.max(abs(physical-exact))<np.max(abs(legacy-exact))/50


def test_physical_interface_rejects_range_dependent_or_offgrid_bathymetry():
    from pyacoustics.solvers.ramgeo import RamGeoForwardModel
    from pyacoustics.solvers.legacy.parameters import ParameterSpace,ParameterSpec
    for depths in ([200.,201.],[200.1,200.1]):
        env=pekeris_environment()
        env.bathymetry_depths=np.asarray(depths)
        solver=RamGeoForwardModel(env,ParameterSpace([ParameterSpec(8,1,50.,50.,1)]))
        with pytest.raises(ValueError,match="Nodal-fluid"):
            solver.predict([50.],receiver_depths_m=[50.],interface_scheme="nodal-fluid")
