"""Canonical GAMA rays, independent images and curved same-depth direct rays."""
from copy import deepcopy
from dataclasses import replace
import numpy as np
import pytest
from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import ForwardRequest,ForwardOutput,ForwardCapabilityError,RunGrid
from pyacoustics.schema import ReceiverModel
from pyacoustics.models import create_forward_model,scenario_fingerprint
from pyacoustics.solvers.gama import gama_stratified_eigenrays,gama_stratified_ray_spreading
from pyacoustics.execution import verify_result_receipt


def scene():
    s=ocean_case('pekeris100');r=[500.,1000.];z=[50.,100.]
    return replace(s,receivers=ReceiverModel(r,z),run_grid=RunGrid.from_sequences(r,z))


def test_horizontal_limit_is_finite_without_an_invented_derivative():
    rays=gama_stratified_eigenrays([0.,200.],[1500.,1500.],50.,50.,500.,maximum_bounces=0)
    assert len(rays)==1
    spreading=gama_stratified_ray_spreading([0.,200.],[1500.,1500.],50.,50.,rays[0])
    assert spreading.magnitude==1/500. and spreading.range_derivative is None
    assert 'horizontal-limit' in spreading.range_derivative_status
    assert gama_stratified_eigenrays([0.,200.],[1500.,1520.],50.,50.,500.,maximum_bounces=0)==()


def test_matched_bottom_is_independent_direct_surface_image_and_never_uses_snap(monkeypatch):
    def forbidden(*a,**k):pytest.fail('GAMA canonical path used SNAP modal fallback')
    monkeypatch.setattr('pyacoustics.solvers.snap.solve_snap_modes',forbidden)
    monkeypatch.setattr('pyacoustics.solvers.gama.solve_snap_modes',forbidden)
    s=scene();s.environment.bottom.c_p=1500.;s.environment.bottom.density=1.;s.environment.bottom.attenuation_p=0.
    s=replace(s,source=replace(s.source,depths=[50.,80.,50.]),frequencies_hz=(100.,150.,100.))
    before=scenario_fingerprint(s);r=create_forward_model('gama',maximum_bounces=1).run(s,ForwardRequest.coherent_field())
    assert r.pressure.shape==(3,3,2,2) and verify_result_receipt(r) and scenario_fingerprint(s)==before
    for fi,f in enumerate(s.frequency_grid_hz):
        for si,zs in enumerate(s.source.depths):
            ranges=np.array(s.run_grid.ranges_m)[None,:];depths=np.array(s.run_grid.depths_m)[:,None]
            d=np.sqrt(ranges*ranges+(depths-zs)**2);m=np.sqrt(ranges*ranges+(depths+zs)**2);k=2*np.pi*f/1500.
            expected=np.exp(1j*k*d)/d-np.exp(1j*k*m)/m
            assert np.linalg.norm(r.pressure[fi,si]-expected)/np.linalg.norm(expected)<1e-5


def test_gradient_same_depth_uses_circular_turning_ray_not_a_false_horizontal_path():
    s=scene();s.environment.ssp.data[-1].c=1520.
    s=replace(s,receivers=ReceiverModel([500.],[50.]),run_grid=RunGrid((500.,),(50.,)))
    r=create_forward_model('gama',maximum_bounces=0,turning_samples_per_layer=41).run(s,ForwardRequest.coherent_field())
    c=1505.;g=.1;distance=500.;turn_speed=np.hypot(c,g*distance/2)
    travel=2/g*np.arcsinh(g*distance/(2*c));amplitude=c/turn_speed/distance
    expected=amplitude*np.exp(2j*np.pi*100*travel)
    assert abs(r.pressure.item()-expected)/abs(expected)<1e-5
    stat=r.diagnostics['runs'][0]['receiver_path_statistics'][0]
    assert stat['regular_paths']==0 and stat['direct_turn_paths']==1


def test_bottom_density_speed_and_loss_are_consumed():
    s=scene();model=create_forward_model('gama',maximum_bounces=1)
    original=model.run(s,ForwardRequest.coherent_field()).pressure
    for name,value in (('density',2.4),('c_p',2000.),('attenuation_p',2.)):
        changed=deepcopy(s);setattr(changed.environment.bottom,name,value)
        field=model.run(changed,ForwardRequest.coherent_field()).pressure
        assert np.linalg.norm(field-original)/np.linalg.norm(original)>1e-5


def test_complex_fluid_bottom_factor_matches_independent_pressure_flux_boundary():
    from pyacoustics.solvers.gama import gama_fluid_boundary_reflection
    from pyacoustics.solvers.oases import OasesLayer
    rays=gama_stratified_eigenrays([0.,200.],[1500.,1500.],50.,100.,500.,maximum_bounces=1)
    ray=next(r for r in rays if r.bottom_bounces==1)
    frequency=100.;omega=2*np.pi*frequency;horizontal=omega*np.cos(ray.grazing_angle)/1500.
    water_vertical=np.sqrt((omega/1500.)**2-horizontal**2)
    bottom_wave=omega/1800.*(1+.5j/(2*np.pi*8.685889638))
    bottom_vertical=np.sqrt(bottom_wave**2-horizontal**2)
    if bottom_vertical.imag<0:bottom_vertical=-bottom_vertical
    expected=(1.8*water_vertical-bottom_vertical)/(1.8*water_vertical+bottom_vertical)
    actual=gama_fluid_boundary_reflection([frequency],[0.,200.],[1500.,1500.],50.,ray,
        bottom_layers=(OasesLayer(200.,1800.,0.,.5,0.,1.8,implicit_absorption=False),))
    np.testing.assert_allclose(actual,[expected],rtol=1e-12,atol=1e-12)


def test_full_frequency_source_probe_budget_precedes_any_discovery(monkeypatch):
    def forbidden(*a,**k):pytest.fail('ray discovery preceded batch admission')
    monkeypatch.setattr('pyacoustics.solvers.gama.gama_stratified_eigenrays',forbidden)
    s=replace(scene(),source=replace(scene().source,depths=[50.,80.]),frequencies_hz=(100.,150.))
    with pytest.raises(ForwardCapabilityError,match='full frequency/source'):
        create_forward_model('gama',max_path_probes=100).run(s,ForwardRequest.coherent_field())


@pytest.mark.parametrize('options',[{'maximum_bounces':True},{'maximum_bounces':-1},{'turning_samples_per_layer':1.5},
    {'direct_caustic_corrections':1},{'mixed_cross_path_pairing':1},
    {'cutoff_db':True},{'cutoff_db':0.0},{'cutoff_db':-10.0},{'cutoff_db':float('nan')}])
def test_bad_numerical_controls_are_rejected(options):
    with pytest.raises(ValueError):create_forward_model('gama',**options)


def test_unsupported_outputs_and_legacy_flags_are_not_silently_enabled():
    with pytest.raises(ForwardCapabilityError):create_forward_model('gama').run(scene(),ForwardRequest(frozenset({ForwardOutput.RAYS})))
    with pytest.raises(TypeError):create_forward_model('gama',propagation_kernel='modal')


def test_isovelocity_fast_path_matches_stratified_reference_and_skips_turning(monkeypatch):
    from pyacoustics.solvers.gama import gama_stratified_reflected_field
    from pyacoustics.solvers.oases import OasesLayer

    def forbidden_turning(*a, **k):
        pytest.fail('isovelocity GAMA scene should skip turning/mixed-turning searches')

    monkeypatch.setattr('pyacoustics.solvers.gama.gama_stratified_turning_field', forbidden_turning)
    monkeypatch.setattr('pyacoustics.solvers.gama.gama_stratified_mixed_turning_field', forbidden_turning)

    s = scene()
    res = create_forward_model('gama', maximum_bounces=4, cutoff_db=None).run(s, ForwardRequest.coherent_field())
    assert verify_result_receipt(res)
    diag = res.diagnostics['runs'][0]
    assert diag['isovelocity_fast_path'] is True
    assert diag['bounces_evaluated'] == 4

    depths = np.array([p.depth for p in s.environment.ssp.data])
    speeds = np.array([p.c for p in s.environment.ssp.data])
    bot = s.environment.bottom
    stack = (OasesLayer(bot.depth, bot.c_p, 0.0, bot.attenuation_p or 0.0, 0.0, bot.density, implicit_absorption=False),)
    expected = np.empty((2, 2), dtype=np.complex128)
    for zi, z in enumerate(s.run_grid.depths_m):
        for ri, r in enumerate(s.run_grid.ranges_m):
            expected[zi, ri] = gama_stratified_reflected_field(
                [s.frequency_hz], depths, speeds, s.source.depths[0], z, r,
                maximum_bounces=4, bottom_layers=stack, water_density=1.0,
            )[0]
    assert np.linalg.norm(res.pressure[0, 0] - expected) / np.linalg.norm(expected) < 1e-8


def test_auto_bounces_and_cutoff_on_full_pekeris100():
    s = ocean_case('pekeris100')
    res = create_forward_model('gama').run(s, ForwardRequest.coherent_field())
    assert res.transmission_loss_db.shape == (1, 1, 3, 196)
    assert np.isfinite(res.transmission_loss_db).all()
    diag = res.diagnostics['runs'][0]
    assert diag['isovelocity_fast_path'] is True
    assert diag['maximum_bounces_source'] == 'auto'
    assert diag['bounces_truncated'] is False
    assert diag['stopped_early'] is True
    assert diag['bounces_evaluated'] >= diag['estimated_critical_bounces'] - 5

    trunc = create_forward_model('gama', maximum_bounces=4, cutoff_db=None).run(s, ForwardRequest.coherent_field())
    assert trunc.diagnostics['runs'][0]['bounces_truncated'] is True


def test_stratified_multicycle_grid_matches_isovelocity_fast_path():
    from pyacoustics.solvers.gama import gama_isovelocity_reflected_grid, gama_stratified_multicycle_grid

    s = scene()
    bot = s.environment.bottom
    depths = np.asarray(s.run_grid.depths_m, dtype=float)
    ranges = np.asarray(s.run_grid.ranges_m, dtype=float)
    iso_p, _, _ = gama_isovelocity_reflected_grid(
        float(s.frequency_hz),
        float(bot.depth),
        float(s.environment.ssp.data[0].c),
        float(s.source.depths[0]),
        depths,
        ranges,
        bottom_speed=float(bot.c_p),
        bottom_density=float(bot.density),
        bottom_attenuation_p=float(bot.attenuation_p or 0.0),
        maximum_bounces=12,
        cutoff_db=None,
    )
    strat_p, _, _, _, meta = gama_stratified_multicycle_grid(
        float(s.frequency_hz),
        [0.0, float(bot.depth)],
        [float(s.environment.ssp.data[0].c), float(s.environment.ssp.data[0].c)],
        float(s.source.depths[0]),
        depths,
        ranges,
        bottom_speed=float(bot.c_p),
        bottom_density=float(bot.density),
        bottom_attenuation_p=float(bot.attenuation_p or 0.0),
        maximum_bounces=12,
        cutoff_db=None,
    )
    assert meta['stratified_multicycle_path'] is True
    assert np.linalg.norm(strat_p - iso_p) / np.linalg.norm(iso_p) < 1.0e-6


def test_gama_phase2_munk50_auto_controls_and_bellhop_parity():
    s = ocean_case('munk50')
    gama_res = create_forward_model('gama').run(s, ForwardRequest.coherent_field())
    assert verify_result_receipt(gama_res)
    assert gama_res.transmission_loss_db.shape == (1, 1, 3, 199)
    assert np.isfinite(gama_res.transmission_loss_db).all()
    diag = gama_res.diagnostics['runs'][0]
    assert diag['isovelocity_fast_path'] is False
    assert diag['stratified_multicycle_path'] is True
    assert diag['stopped_early'] is True

    bh_res = create_forward_model('bellhop', beams=2001, step_m=25.0, beam_batch_size=200).run(
        s, ForwardRequest.coherent_field()
    )
    delta = np.abs(gama_res.transmission_loss_db - bh_res.transmission_loss_db)
    assert float(np.median(delta)) < 0.5
    assert float(np.mean(delta)) < 1.5
