"""Independent special-function and image-series checks; no fitted phase."""
from copy import deepcopy
from dataclasses import replace

import mpmath as mp
import numpy as np
import pytest

from pyacoustics.forward import ForwardOutput, ForwardRequest, ForwardCapabilityError
from pyacoustics.models import create_forward_model, KrakenControls, compile_kraken_scenario
from pyacoustics.solvers.kraken import PyKraken
from pyacoustics.solvers.kraken.field import compute_field
from pyacoustics.execution import verify_result_receipt
from tests.unit.test_forward_at import scene


def dirichlet_modes(k0, count, height=100.):
    n = np.arange(1,count+1)
    z = np.array([0.,18.,37.,63.,height])
    phi = np.sqrt(2/height)*np.sin(np.pi*n[:,None]*z[None,:]/height)
    return phi, k0*k0-(n*np.pi/height)**2, z


def image_pressure(k0, ranges, receivers, source=37., height=100., images=128):
    """Independent 3D image Green sum with the AT-conjugated source sign."""
    p = np.zeros((len(receivers),len(ranges)),complex)
    for index in range(-images,images+1):
        direct = np.sqrt(ranges[None,:]**2+(receivers[:,None]-source-2*index*height)**2)
        reflected = np.sqrt(ranges[None,:]**2+(receivers[:,None]+source-2*index*height)**2)
        p -= np.exp(1j*k0*direct)/direct - np.exp(1j*k0*reflected)/reflected
    return p


@pytest.mark.parametrize("wave", [0.02+0j,0.2+.003j,2j])
def test_single_pole_agrees_with_high_precision_hankel_for_complex_and_evanescent_waves(wave):
    ranges=np.array([.1,1.,10.,100.]); z=np.array([0.,1.]); modes=np.array([[.7,1.3]],complex)
    p=compute_field(modes,np.array([wave**2]),z,ranges,0.,np.array([1.]),return_pressure=True,radial_transform="hankel")
    with mp.workdps(250):
        expected=np.array([complex(-1j*mp.pi*mp.mpf('.7')*mp.mpf('1.3')*mp.hankel1(0,mp.mpc(wave)*r)) for r in ranges])
    np.testing.assert_allclose(p[0],expected,rtol=3e-14,atol=2e-15)


def test_complete_ideal_waveguide_converges_to_independent_images_only_when_evanescent_modes_are_retained():
    k0=2*np.pi*100/1500+.005j; ranges=np.array([1.,2.,10.,50.,200.]); receivers=np.array([18.,37.,63.])
    reference=image_pressure(k0,ranges,receivers)
    errors=[]
    for count in (16,64,256,1024):
        phi,roots,z=dirichlet_modes(k0,count)
        p=compute_field(phi,roots,z,ranges,37.,receivers,return_pressure=True,radial_transform="hankel")
        errors.append(np.linalg.norm(p-reference)/np.linalg.norm(reference))
    assert errors[-1]<2e-12
    assert errors[0]>.1 and errors[1]>errors[2]>errors[3]
    np.testing.assert_allclose(image_pressure(k0,ranges,receivers,images=64),reference,rtol=1e-13,atol=1e-14)


def test_exact_radial_transform_converges_to_unchanged_large_range_reference():
    modes=np.array([[1.,1.]],complex); z=np.array([0.,1.]); wave=.2+.001j
    ranges=np.array([5.,50.,500.])
    args=(modes,np.array([wave**2]),z,ranges,0.,np.array([1.]))
    exact=compute_field(*args,return_pressure=True,radial_transform="hankel")
    approx=compute_field(*args,return_pressure=True)
    errors=abs(exact/approx-1).ravel()
    assert errors[0]>errors[1]*5 and errors[1]>errors[2]*5 and errors[-1]<.002


def test_incoherent_hankel_intensity_is_sum_of_pole_magnitudes_and_range_tilt_is_exact():
    modes=np.array([[.7,1.3],[1.1,.4]],complex); roots=np.array([.04+.001j,.02+.003j])
    z=np.array([0.,1.]); r=np.array([2.,10.]); receivers=np.array([0.,1.]); offsets=np.array([.3,.7])
    args=(modes,roots,z,r,0.,receivers)
    tl=compute_field(*args,field_option="RA I",receiver_range_offsets_m=offsets,radial_transform="hankel")
    intensity=np.zeros((2,2))
    for index in range(2):
        p=compute_field(modes[index:index+1],roots[index:index+1],z,r,0.,receivers,
            receiver_range_offsets_m=offsets,return_pressure=True,radial_transform="hankel")
        intensity+=abs(p)**2
    np.testing.assert_allclose(tl,-10*np.log10(intensity),rtol=0,atol=2e-14)
    for index in range(2):
        np.testing.assert_allclose(intensity[index],sum(abs(compute_field(modes[m:m+1],roots[m:m+1],z,r+offsets[index],0.,receivers[index:index+1],return_pressure=True,radial_transform="hankel")[0])**2 for m in range(2)),atol=2e-14)


@pytest.mark.parametrize("change", ["origin","negative_range","cutoff","line_source","scaled_source","legacy_phase","unknown"])
def test_invalid_or_unimplemented_hankel_conditions_are_explicit(change):
    args=[np.ones((1,2)),np.array([.04]),np.array([0.,1.]),np.array([1.]),0.,np.array([1.])]
    kwargs={"radial_transform":"hankel"}
    if change=="origin": args[3]=np.array([0.])
    elif change=="negative_range": kwargs["receiver_range_offsets_m"]=[-2.]
    elif change=="cutoff": args[1]=np.array([0.])
    elif change=="line_source": kwargs["field_option"]="XA"
    elif change=="scaled_source": kwargs["field_option"]="SA"
    elif change=="legacy_phase": kwargs["phase_convention"]="legacy-native"
    elif change=="unknown": kwargs["radial_transform"]="unknown"
    with pytest.raises((ValueError,NotImplementedError)): compute_field(*args,**kwargs)


def test_standard_hankel_control_changes_only_synthesis_and_is_covered_by_receipts():
    s=scene(); request=ForwardRequest(ForwardRequest.coherent_field().outputs|{ForwardOutput.MODES})
    ordinary=create_forward_model("kraken",depth_step_m=.5,max_modes=100).run(s,request)
    hankel=create_forward_model("kraken",depth_step_m=.5,max_modes=100,radial_transform="hankel").run(s,request)
    assert verify_result_receipt(hankel)
    assert ordinary.provenance["execution_receipt"]["controls_sha256"] != hankel.provenance["execution_receipt"]["controls_sha256"]
    for a,b in zip(ordinary.modes.profiles,hankel.modes.profiles):
        np.testing.assert_array_equal(a[0].wavenumbers_1pm,b[0].wavenumbers_1pm)
        np.testing.assert_array_equal(a[0].eigenfunctions,b[0].eigenfunctions)
    assert not np.array_equal(ordinary.pressure,hankel.pressure)
    np.testing.assert_array_equal(hankel.pressure,hankel.transfer_function)
    assert all(r["radial_transform"]=="hankel" for r in hankel.diagnostics["runs"])
    with pytest.raises(ForwardCapabilityError,match="AT Field"):
        create_forward_model("kraken",provider="at",radial_transform="hankel").run(s,request)
    with pytest.raises(ValueError): create_forward_model("oast",radial_transform="hankel")
    with pytest.raises(ValueError): create_forward_model("kraken",radial_transform="bessel")


def test_raw_hankel_rejects_origin_before_root_solve_and_rd_before_partial_computation(monkeypatch):
    s=scene(); c=compile_kraken_scenario(s,KrakenControls(.5,100,"hankel"))
    c.geometry.receivers.ranges=[0.,10.]
    solver=PyKraken(c)
    def unexpected(*args,**kwargs): pytest.fail("mesh allocated before invalid geometry rejection")
    monkeypatch.setattr(solver,"_mesh",unexpected)
    with pytest.raises(ValueError,match="requested ranges"): solver.run_normal_modes()
    c.geometry.receivers.ranges=[1.,10.]; c.solver.field_profile_ranges_km=[0.,1.]
    c.solver.field_profile_environments=[deepcopy(c.environment),deepcopy(c.environment)]
    with pytest.raises(NotImplementedError): solver.run_normal_modes()
    with pytest.raises(NotImplementedError): solver.run_adiabatic_normal_modes()
    with pytest.raises(NotImplementedError): solver.run_coupled_normal_modes()
    from pyacoustics.solvers.external import KrakenExternal
    from pyacoustics.solvers.kraken.tl_parity import run_at_tl_grid
    with pytest.raises(ValueError,match="AT Field"): KrakenExternal(c).run()
    with pytest.raises(ValueError,match="AT Field"): run_at_tl_grid(c,np.array([1.]),np.array([50.]))


def test_modes_only_skips_internal_field_and_retains_modal_data_without_fake_tl(monkeypatch):
    import pyacoustics.solvers.kraken as kraken
    config=compile_kraken_scenario(scene(),KrakenControls(.5,100))
    complete=PyKraken(config).run_normal_modes()
    def unexpected(*args,**kwargs): pytest.fail("internal diagnostic field was evaluated")
    monkeypatch.setattr(kraken,"compute_field",unexpected)
    only=PyKraken(config).run_normal_modes(include_field=False)
    assert only["tl_grid"] is None and only["field_computed"] is False
    for name in ("modes","wavenumbers","z_bins_mod","complex_roots"):
        np.testing.assert_array_equal(complete[name],only[name])
    assert complete["group_speeds"] == only["group_speeds"]
    # The new option also makes the no-root outcome explicit, instead of a
    # synthetic high-TL field. Its old default remains compatible.
    config.solver.phase_speed_limits=(1e10,2e10)
    empty=PyKraken(config).run_normal_modes(include_field=False)
    assert empty["modes"].shape[0]==0 and empty["tl_grid"] is None
    with pytest.raises(TypeError): PyKraken(config).run_normal_modes(include_field="no")
