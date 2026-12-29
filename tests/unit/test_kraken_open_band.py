"""Frozen full-grid B02 reference; no gain, phase fit, or receiver selection."""
from pathlib import Path
import hashlib
import numpy as np
import pytest
from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import ForwardRequest, ForwardOutput
from pyacoustics.models import create_forward_model, KrakenControls, compile_kraken_scenario, scenario_fingerprint
from pyacoustics.execution import verify_result_receipt

REFERENCE = Path(__file__).parents[1]/'fixtures/b02_open_qualified/reference.npz'
REFERENCE_SHA256 = '494994f45c4196453a502fc9072df202d18591104f5802929adcb0814a2788a7'

@pytest.mark.parametrize('bounds', [(1500,), (1500,1500), (1800,1500), (0,1800), (-1,1800),
                                    (1500,float('inf')), (float('nan'),1800), (True,1800),
                                    ('1500',1800), [1500,1800], 'wide'])
def test_invalid_band_rejected_before_solving(bounds):
    with pytest.raises(ValueError,match='phase_speed_limits'):
        create_forward_model('kraken',phase_speed_limits=bounds)


def test_default_band_and_shared_compilation_preserve_physical_scene():
    scene=ocean_case('pekeris100');before=scenario_fingerprint(scene)
    old=compile_kraken_scenario(scene,KrakenControls())
    wide=compile_kraken_scenario(scene,KrakenControls(phase_speed_limits=(1500.,20000.)))
    assert old.solver.phase_speed_limits==(1500.,1800.)
    assert wide.solver.phase_speed_limits==(1500.,20000.)
    assert old.environment==wide.environment and old.geometry==wide.geometry
    assert scenario_fingerprint(scene)==before


def test_all_588_reference_points_and_explicit_provider_agree():
    assert hashlib.sha256(REFERENCE.read_bytes()).hexdigest()==REFERENCE_SHA256
    scene=ocean_case('pekeris100');before=scenario_fingerprint(scene)
    request=ForwardRequest(ForwardRequest.coherent_field().outputs|{ForwardOutput.MODES})
    controls=dict(depth_step_m=.125,max_modes=1000,radial_transform='hankel',phase_speed_limits=(1500.,20000.))
    result=create_forward_model('kraken',**controls).run(scene,request)
    cfg=compile_kraken_scenario(scene,KrakenControls(**controls))
    explicit=create_forward_model('kraken',solver=cfg.solver).run(scene,request)
    np.testing.assert_allclose(result.pressure,explicit.pressure,rtol=1e-12,atol=0)
    with np.load(REFERENCE) as f:
        ref=f['pressure'];p=result.pressure[0,0]
        np.testing.assert_array_equal(result.ranges_m,f['ranges_m'])
        np.testing.assert_array_equal(result.receiver_depths_m,f['depths_m'])
        assert p.shape==ref.shape==(3,196) and p.size==588
        assert np.linalg.norm(p-ref)/np.linalg.norm(ref)<=1e-3
        delta=abs(20*np.log10(abs(p)/abs(ref)))
        assert np.median(delta)<=.2 and np.percentile(delta,95)<=1.
    assert result.diagnostics['runs'][0]['mode_count']==27
    assert result.diagnostics['runs'][0]['field_mode_cap_applied'] is False
    assert result.provenance['controls']['phase_speed_limits']==(1500.,20000.)
    assert verify_result_receipt(result)
    assert scenario_fingerprint(scene)==before
    # Modes-only is still a discrete table, never labelled a complete continuum.
    only=create_forward_model('kraken',**controls).run(scene,ForwardRequest(frozenset({ForwardOutput.MODES})))
    np.testing.assert_array_equal(only.modes.profiles[0][0].eigenfunctions,result.modes.profiles[0][0].eigenfunctions)
    assert only.pressure is None
