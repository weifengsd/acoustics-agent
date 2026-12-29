"""Canonical ORCA fluid branch: physics, controls and disclosed shared kernel."""
from dataclasses import replace
from copy import deepcopy
import numpy as np
import pytest
from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import ForwardRequest,ForwardOutput,ForwardCapabilityError,RunGrid
from pyacoustics.models import create_forward_model,OrcaSpectralControls,compile_orca_scenario,scenario_fingerprint
from pyacoustics.schema import ReceiverModel
from pyacoustics.solvers.orca import orca_spectral_observation_field
from pyacoustics.solvers.oases import oast_acoustic_field
from pyacoustics.execution import verify_result_receipt


def scene():
    s=ocean_case('pekeris100');r=[500.,1000.];z=[50.,100.]
    return replace(s,source=replace(s.source,depths=[50.,80.,50.]),
        receivers=ReceiverModel(r,z),run_grid=RunGrid.from_sequences(r,z),frequencies_hz=(100.,150.,100.))


def test_multifrequency_multisource_fields_match_actual_spectral_branch_and_keep_inputs():
    s=scene();before=scenario_fingerprint(s);model=create_forward_model('orca',samples=8192)
    result=model.run(s,ForwardRequest.coherent_field())
    assert result.pressure.shape==(3,3,2,2) and verify_result_receipt(result)
    np.testing.assert_array_equal(result.pressure[0],result.pressure[2])
    np.testing.assert_array_equal(result.pressure[:,0],result.pressure[:,2])
    one=replace(s,frequency_hz=150.,frequencies_hz=None,source=replace(s.source,depths=[80.]))
    env,detail=compile_orca_scenario(one,OrcaSpectralControls(samples=8192))
    np.testing.assert_array_equal(result.pressure[1,1],orca_spectral_observation_field(env,150.))
    np.testing.assert_array_equal(result.pressure[1,1],-np.conjugate(oast_acoustic_field(env,150.)))
    assert 'no independent ORCA root search' in detail['shared_numeric_kernel']
    assert scenario_fingerprint(s)==before and all(r['model_branch']=='ORCA complex-fluid compatibility' for r in result.diagnostics['runs'])


def test_gradient_compiler_retains_c_linear_midpoint_physics_not_legacy_n2():
    s=replace(scene(),frequencies_hz=None);s.environment.ssp.data[-1].c=1700.
    env,detail=compile_orca_scenario(s,OrcaSpectralControls(depth_step_m=20.,samples=8192))
    assert len(env.layers)==12 and detail['maximum_cell_speed_error_mps']==10.
    np.testing.assert_array_equal([l.compressional_speed for l in env.layers[1:-1]],np.arange(1510.,1700.,20.))
    assert all(not layer.implicit_absorption for layer in env.layers[1:])


@pytest.mark.parametrize('change',['bearing','source_xy','elastic','water_loss','roughness','range_related','source_pattern'])
def test_unsupported_physics_is_rejected_before_shared_solver(change,monkeypatch):
    s=deepcopy(scene())
    if change=='bearing':s=replace(s,run_grid=replace(s.run_grid,bearings_deg=(0.,)))
    elif change=='source_xy':s.source.x=[0.]
    elif change=='elastic':s.environment.bottom.c_s=800.
    elif change=='water_loss':s.environment.ssp.data[0].attenuation=.1
    elif change=='roughness':s.environment.bottom.rms_roughness_m=.1
    elif change=='range_related':s.environment.bottom.bathymetry=[(0.,200.),(1000.,210.)]
    else:s.source.beam_pattern=[(-90.,1.),(90.,1.)]
    def forbidden(*a,**k):pytest.fail('unsupported input reached numerical solver')
    monkeypatch.setattr('pyacoustics.solvers.orca.orca_spectral_observation_field',forbidden)
    with pytest.raises((ValueError,ForwardCapabilityError)):
        create_forward_model('orca').run(s,ForwardRequest.coherent_field())


@pytest.mark.parametrize('options',[{'max_spectral_state_mib':1e-8},{'samples':16},{'contour_offset_per_m':.1}])
def test_spectral_budgets_and_resolution_gate_before_solver(options,monkeypatch):
    def forbidden(*a,**k):pytest.fail('numerical execution preceded spectral admission')
    monkeypatch.setattr('pyacoustics.solvers.orca.orca_spectral_observation_field',forbidden)
    with pytest.raises(ForwardCapabilityError):create_forward_model('orca',**options).run(scene(),ForwardRequest.coherent_field())


def test_unavailable_modal_output_and_unexposed_legacy_flags_cannot_be_silently_enabled():
    with pytest.raises(TypeError):create_forward_model('orca',elastic_full_spectrum=True)
    with pytest.raises(ForwardCapabilityError):create_forward_model('orca',provider='at')
    with pytest.raises(ForwardCapabilityError):create_forward_model('orca').run(scene(),ForwardRequest(frozenset({ForwardOutput.MODES})))


def test_independent_surface_image_field_has_outgoing_phasor_without_fitting():
    s=deepcopy(scene());s.environment.bottom.c_p=1500.;s.environment.bottom.density=1.;s.environment.bottom.attenuation_p=0.
    result=create_forward_model('orca',samples=65536,minimum_phase_speed_mps=500.,taper_fraction=.2,
        contour_offset_per_m=1e-4).run(s,ForwardRequest.coherent_field())
    for fi,frequency in enumerate(s.frequency_grid_hz):
        for si,source in enumerate(s.source.depths):
            r=np.asarray(s.run_grid.ranges_m)[None,:];z=np.asarray(s.run_grid.depths_m)[:,None]
            direct=np.sqrt(r*r+(z-source)**2);mirror=np.sqrt(r*r+(z+source)**2);k=2*np.pi*frequency/1500.
            expected=np.exp(1j*k*direct)/direct-np.exp(1j*k*mirror)/mirror
            assert np.linalg.norm(result.pressure[fi,si]-expected)/np.linalg.norm(expected)<1e-4
    assert result.diagnostics['phase_convention']=='exp(-i omega t)'
