"""Declared c-linear mesh, exact fluid pressure, and scale-aware propagation."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import ForwardRequest,RunGrid,ForwardCapabilityError
from pyacoustics.models import create_forward_model,IntegrationControls,compile_oast_scenario
from pyacoustics.schema import ReceiverModel
from pyacoustics.solvers.oases import (OasesLayer,_oast_acoustic_wavenumber,_oast_state_from_surface,
    _oast_state_from_bottom,_oast_scaled_fluid_state)


def test_compiler_midpoints_match_the_declared_c_linear_profile():
    scene=ocean_case("munk50")
    env,detail=compile_oast_scenario(scene,IntegrationControls(depth_step_m=7.))
    z=np.array([p.depth for p in scene.environment.ssp.data]);c=np.array([p.c for p in scene.environment.ssp.data])
    for layer,following in zip(env.layers[1:-1],env.layers[2:]):
        assert following.top_depth-layer.top_depth<=7.
        mid=(layer.top_depth+following.top_depth)/2
        np.testing.assert_allclose(layer.compressional_speed,np.interp(mid,z,c),rtol=1e-14)
        assert not layer.implicit_absorption
    assert detail["maximum_cell_speed_error_mps"]>0
    assert env.layers[-1].top_depth==4000.


def test_uniform_profile_does_not_create_spurious_water_interfaces():
    env,detail=compile_oast_scenario(ocean_case("pekeris100"),IntegrationControls(depth_step_m=.1))
    assert len(env.layers)==3 and detail["fluid_cells"]==1
    assert detail["maximum_cell_speed_error_mps"]==0


def test_common_water_is_lossless_while_raw_legacy_default_is_unchanged():
    implicit=OasesLayer(0,1500,0,0,0,1)
    explicit=deepcopy(implicit);explicit.implicit_absorption=False
    assert _oast_acoustic_wavenumber(implicit,100.).imag<0
    assert _oast_acoustic_wavenumber(explicit,100.).imag==0
    explicit.compressional_attenuation=-1
    with pytest.raises(ValueError,match="nonnegative"):_oast_acoustic_wavenumber(explicit,100.)


@pytest.mark.parametrize("from_bottom",[False,True])
def test_scaled_fluid_state_reconstructs_existing_finite_transfer(from_bottom):
    layers=[OasesLayer(0,1500,0,.1,0,1),OasesLayer(100,1550,0,.2,0,1.1),OasesLayer(200,1800,0,.5,0,1.8)]
    horizontal=np.array([.1+.001j,.2+.001j,.3+.001j])
    alpha=[np.sqrt(horizontal**2-_oast_acoustic_wavenumber(layer,50.)**2) for layer in layers]
    old=(_oast_state_from_bottom if from_bottom else _oast_state_from_surface)(layers,alpha,horizontal,50.,125.)
    p,f,log=_oast_scaled_fluid_state(layers,alpha,125.,from_bottom)
    np.testing.assert_allclose(p*np.exp(log),old[0],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(f*np.exp(log),old[1],rtol=1e-12,atol=1e-12)


def test_scaled_state_remains_finite_for_a_deep_evanescent_column():
    layers=[OasesLayer(0,1500,0,0,0,1,implicit_absorption=False),OasesLayer(4000,1800,0,.5,0,1.8)]
    h=np.array([1.+.001j]);alpha=[np.sqrt(h*h-_oast_acoustic_wavenumber(layer,50.)**2) for layer in layers]
    p,f,log=_oast_scaled_fluid_state(layers,alpha,100.,True)
    assert np.isfinite(p).all() and np.isfinite(f).all() and log[0]>700


@pytest.mark.parametrize("controls",[{"samples":1024},{"minimum_phase_speed_mps":1490.},
    {"contour_offset_per_m":.001}])
def test_unresolved_spectrum_or_invalid_contour_is_rejected(controls):
    with pytest.raises(ForwardCapabilityError):
        create_forward_model("oast",**controls).run(ocean_case("munk50"),ForwardRequest.coherent_field())


def test_resource_budget_rejects_an_unbounded_mesh_before_allocating_cells():
    with pytest.raises(ForwardCapabilityError,match="max_spectral_state_mib"):
        compile_oast_scenario(ocean_case("munk50"),IntegrationControls(depth_step_m=1e-8))


def test_uniform_column_is_also_subject_to_the_spectral_state_budget():
    with pytest.raises(ForwardCapabilityError,match="max_spectral_state_mib"):
        compile_oast_scenario(ocean_case("pekeris100"),IntegrationControls(samples=10**9))


def test_default_contour_is_independent_of_sample_count():
    scene=ocean_case("munk50")
    a,_=compile_oast_scenario(scene,IntegrationControls(samples=32768))
    b,_=compile_oast_scenario(scene,IntegrationControls(samples=65536))
    assert a.contour_offset_per_m==b.contour_offset_per_m==2e-5


def test_exact_bessel_pressure_matches_lossless_halfspace_image_solution():
    scene=deepcopy(ocean_case("pekeris100"))
    scene.environment.bottom.c_p=1500.;scene.environment.bottom.density=1.;scene.environment.bottom.attenuation_p=0.
    ranges=np.array([500.,1000.,1500.,2000.])
    scene=replace(scene,run_grid=RunGrid(tuple(ranges),(50.,)),receivers=ReceiverModel(ranges.tolist(),[50.]))
    p=create_forward_model("oast",samples=65536,minimum_phase_speed_mps=500.,taper_fraction=.2,
        contour_offset_per_m=1e-4).run(scene,ForwardRequest.coherent_field()).pressure[0,0,0]
    image=np.sqrt(ranges*ranges+100**2);k=2*np.pi*100/1500
    exact=-(np.exp(-1j*k*ranges)/ranges-np.exp(-1j*k*image)/image)
    assert np.linalg.norm(p-exact)/np.linalg.norm(exact)<1e-4
