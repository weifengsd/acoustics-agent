"""Original 2D arrival decoding and canonical batch/combined admission."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from pyacoustics.at_arrival_records import read_at_arrivals2d
from pyacoustics.forward import ForwardScenario,ForwardRequest,ForwardOutput,ForwardCapabilityError
from pyacoustics.forward_arrivals import ArrivalControls
from pyacoustics.forward_at_bellhop import ATBellhopForwardModel
from pyacoustics.models import create_forward_model,scenario_fingerprint
from pyacoustics.postprocessing.delay_and_sum import read_arrivals_ascii
from pyacoustics.solvers.external import ExternalSolver
from pyacoustics.execution import verify_result_receipt
from tests.unit.test_forward_at_bellhop import config,binary_directory

ARR=ForwardRequest(frozenset({ForwardOutput.ARRIVALS}))


def test_original_ascii_record_components_match_independent_legacy_reader():
    p=Path(__file__).resolve().parents[2]/'reports/forward_arrivals_followup/current_literal_evidence/2d-geometric_gaussian-f200/case.arr'
    strict=read_at_arrivals2d(p);old=read_arrivals_ascii(p)
    for s,z,r in np.ndindex(strict.records.shape):
        a,b=strict.records[s,z,r],old.arrivals[r,z,s]
        for new,legacy in (('amplitudes','amplitudes'),('delays_s','delays'),('source_declination_deg','src_decl_angles'),
            ('receiver_declination_deg','rcvr_decl_angles'),('phase_rad','phase_angles'),('top_bounces','num_top_bounces'),('bottom_bounces','num_bottom_bounces')):
            np.testing.assert_array_equal(getattr(a,new),getattr(b,legacy))


@pytest.mark.parametrize('beam',['default','geometric_hat','geometric_gaussian','geometric_hat_ray_centered'])
@pytest.mark.parametrize('policy',['literal','independent'])
def test_real_original_arrivals_keep_sources_frequencies_and_duplicate_receivers(beam,policy):
    c=config(beam);c.geometry.source.depths=[100.123456789,50.123456789,100.123456789]
    c.geometry.receivers.depths=[100.123456789,50.123456789,100.123456789];c.geometry.receivers.ranges=[250.,100.,250.]
    s=replace(ForwardScenario.from_simulation_config(c),frequencies_hz=(200.,300.,200.));before=scenario_fingerprint(s)
    r=ATBellhopForwardModel(c.solver,at_bin_path=binary_directory(),arrival_grid_policy=policy).run(s,ARR)
    assert r.arrivals.records.shape==(3,3,3,3) and r.diagnostics['arrival_path_count']>0 and verify_result_receipt(r)
    assert scenario_fingerprint(s)==before
    np.testing.assert_array_equal(r.source_depths_m,np.asarray(c.geometry.source.depths,np.float32).astype(float))
    np.testing.assert_array_equal(r.arrivals.counts[0],r.arrivals.counts[2])
    np.testing.assert_array_equal(r.arrivals.counts[:,0],r.arrivals.counts[:,2])
    assert r.diagnostics['external_runs']==(9 if policy=='literal' else 36)
    tampered=deepcopy(r)
    next(record for record in tampered.arrivals.records.flat if record.count).amplitudes[0]*=.5
    assert not verify_result_receipt(tampered)


@pytest.mark.parametrize('beam',['cerveny_cartesian','cerveny_ray_centered','simple_gaussian'])
@pytest.mark.parametrize('mixed',[False,True])
def test_original_field_only_beams_reject_arrivals_before_any_execution(beam,mixed,monkeypatch):
    c=config(beam);s=ForwardScenario.from_simulation_config(c)
    m=ATBellhopForwardModel(c.solver)
    assert m.supports(ForwardRequest.coherent_field()) and not m.supports(ARR)
    monkeypatch.setattr(ExternalSolver,'run_command',lambda *a,**k:pytest.fail('unsupported arrival request executed AT'))
    request=ForwardRequest(ARR.outputs|ForwardRequest.coherent_field().outputs) if mixed else ARR
    with pytest.raises(ForwardCapabilityError,match='cannot supply requested outputs'):m.run(s,request)


def test_backend_capacity_flag_survives_a_larger_delivery_limit(tmp_path,monkeypatch):
    (tmp_path/'bellhop.exe').write_bytes(b'fake Bellhop for capacity metadata contract')
    c=config('geometric_hat');c.geometry.source.depths=[50.]
    c.geometry.receivers.depths=[50.,50.];c.geometry.receivers.ranges=[100.,100.]
    def fake(self,command,**kwargs):
        leaf=Path(kwargs['cwd'])
        (leaf/'case.prt').write_text('Maximum # of arrivals = 1\n')
        (leaf/'case.arr').write_text("'2D'\n200\n1 50\n1 50\n1 100\n1\n1\n0.1 90 0.1 -0.001 10 -10 0 0\n")
    monkeypatch.setattr(ExternalSolver,'run_command',fake)
    m=ATBellhopForwardModel(c.solver,at_bin_path=tmp_path,arrival_controls=ArrivalControls(max_arrivals=5))
    r=m.run(ForwardScenario.from_simulation_config(c),ARR)
    expected=[[0,0,z,r] for z in range(2) for r in range(2)]
    assert r.diagnostics['arrival_backend_saturated_cells']==expected
    assert r.diagnostics['arrival_possibly_truncated_cells']==expected
    assert r.arrivals.possibly_truncated_cells==[]


def test_ray_centered_literal_single_range_fails_before_fields(monkeypatch):
    c=config('geometric_hat_ray_centered');c.geometry.receivers.ranges=[100.]
    monkeypatch.setattr(ExternalSolver,'run_command',lambda *a,**k:pytest.fail('invalid literal range executed AT'))
    with pytest.raises(ForwardCapabilityError,match='at least two execution ranges'):
        ATBellhopForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c),
            ForwardRequest(ARR.outputs|ForwardRequest.coherent_field().outputs))


def test_combined_field_unchanged_and_total_query_budget_before_execution(monkeypatch):
    c=config('geometric_hat');s=ForwardScenario.from_simulation_config(c)
    m=ATBellhopForwardModel(c.solver,at_bin_path=binary_directory());before=m.run(s,ForwardRequest.coherent_field())
    mixed=m.run(s,ForwardRequest(ForwardRequest.coherent_field().outputs|{ForwardOutput.ARRIVALS}))
    np.testing.assert_array_equal(before.pressure,mixed.pressure);assert mixed.arrivals is not None
    def forbidden(*a,**k):pytest.fail('execution preceded joint admission')
    monkeypatch.setattr(ExternalSolver,'run_command',forbidden)
    with pytest.raises(ForwardCapabilityError,match='combined field/arrival'):
        ATBellhopForwardModel(c.solver,max_external_runs=8).run(s,ForwardRequest(ForwardRequest.coherent_field().outputs|{ForwardOutput.ARRIVALS}))
    with pytest.raises(MemoryError):
        ATBellhopForwardModel(c.solver,arrival_controls=ArrivalControls(max_output_mib=1e-8)).run(s,ARR)


def test_factory_and_delivery_cap_do_not_select_native_numerics():
    c=config('geometric_hat');controls=ArrivalControls(max_arrivals=1)
    m=create_forward_model('bellhop',provider='at',solver=c.solver,arrival_controls=controls,at_bin_path=binary_directory())
    assert m._arrival_controls==controls
    with pytest.raises(MemoryError,match='no truncation'):m.run(ForwardScenario.from_simulation_config(c),ARR)


@pytest.mark.parametrize('change',['extra','fractional_bounce','maximum_mismatch','nonfinite','truncated'])
def test_rectangular_parser_never_returns_partial_or_rounded_integer_data(change,tmp_path):
    text="'2D'\n200\n1 50\n1 50\n1 100\n1\n1\n0.1 90 0.1 -0.001 10 -10 40000 3\n"
    if change=='extra':text+='1\n'
    elif change=='fractional_bounce':text=text.replace('40000','3.0000000000000000001')
    elif change=='maximum_mismatch':text=text.replace('\n1\n1\n','\n2\n1\n')
    elif change=='nonfinite':text=text.replace('0.1 90','nan 90')
    else:text=text.rsplit('40000',1)[0]
    p=tmp_path/'bad.arr';p.write_text(text)
    with pytest.raises(ValueError):read_at_arrivals2d(p)
