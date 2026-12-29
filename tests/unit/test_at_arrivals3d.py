"""Original ASCII arrivals, canonical source restoration and joint admission."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pyacoustics.at_arrival_records import read_at_arrivals3d
from pyacoustics.execution import verify_result_receipt
from pyacoustics.forward import ForwardScenario, ForwardRequest, ForwardOutput, ForwardCapabilityError
from pyacoustics.forward_arrivals import ArrivalControls
from pyacoustics.forward_at_bellhop3d import ATBellhop3DForwardModel
from pyacoustics.models import create_forward_model, scenario_fingerprint
from pyacoustics.postprocessing.delay_and_sum import read_arrivals_ascii
from pyacoustics.solvers.external import ExternalSolver
from tests.unit.test_forward_at_bellhop3d import case, binary_directory

ARRIVALS = ForwardRequest(frozenset({ForwardOutput.ARRIVALS}))


def compare_original(strict, legacy):
    old = legacy.arrivals
    if old.ndim == 4:
        old = old[..., None, None]
    for x,y,s,t,z,r in np.ndindex(strict.records.shape):
        actual = strict.records[x,y,s,t,z,r]
        expected = old[r,z,t,s,x,y]
        for new, previous in (("amplitudes","amplitudes"),("delays_s","delays"),
                ("source_declination_deg","src_decl_angles"),("source_azimuth_deg","src_azim_angles"),
                ("receiver_declination_deg","rcvr_decl_angles"),("receiver_azimuth_deg","rcvr_azim_angles"),
                ("phase_rad","phase_angles"),("top_bounces","num_top_bounces"),("bottom_bounces","num_bottom_bounces")):
            np.testing.assert_array_equal(getattr(actual,new),getattr(expected,previous))


def test_saved_original_all_axes_amplitude_and_complex_delay():
    p=Path(__file__).resolve().parents[2]/'reports/forward_arrivals_followup/current_literal_evidence/3d-uniform-f200/case.arr'
    raw=read_at_arrivals3d(p)
    compare_original(raw,read_arrivals_ascii(p))
    assert raw.records.shape == (2,2,2,2,2,2)
    assert sum(record.count for record in raw.records.flat)>0


TEXT="'3D'\n200\n1 0\n1 0\n1 80\n1 80\n1 100\n1 0\n1\n1\n2D-3 90 0.1D0 -0.001 10 20 -10 -20 40000 3\n"


def test_wrapped_numeric_records_and_no_int16_bounce_overflow(tmp_path):
    p=tmp_path/'case.arr';p.write_text(TEXT.replace('10 20 -10','10\n20 -10'))
    r=read_at_arrivals3d(p).records.flat[0]
    assert r.top_bounces[0]==40000 and r.top_bounces.dtype==np.int64
    np.testing.assert_allclose(r.amplitudes,[0.002j],atol=1e-18)
    np.testing.assert_array_equal(r.delays_s,[0.1-0.001j])


@pytest.mark.parametrize('kind',['truncated','extra','nonfinite','fractional_count','maximum_mismatch','fractional_bounce','byte_limit','cell_limit','invalid_control'])
def test_bad_or_over_budget_file_never_returns_partial_records(kind,tmp_path):
    text=TEXT;kwargs={}
    if kind=='truncated':text=text.rsplit('40000',1)[0]
    elif kind=='extra':text+='1\n'
    elif kind=='nonfinite':text=text.replace('2D-3','NaN')
    elif kind=='fractional_count':text=text.replace('\n1\n1\n','\n1.0000000000000000001\n1\n')
    elif kind=='maximum_mismatch':text=text.replace('\n1\n1\n','\n2\n1\n')
    elif kind=='fractional_bounce':text=text.replace('40000','3.0000000000000000001')
    elif kind=='byte_limit':kwargs['max_array_bytes']=100
    elif kind=='cell_limit':text=text.replace('1 0\n1 0','2 0 1\n1 0');kwargs['max_cells']=1
    else:kwargs['max_arrivals']=True
    p=tmp_path/'case.arr';p.write_text(text)
    with pytest.raises((ValueError,MemoryError)):read_at_arrivals3d(p,**kwargs)


@pytest.mark.parametrize('policy',['literal','independent'])
@pytest.mark.parametrize('kind',['flat','H','terrain'])
def test_actual_original_runs_restore_all_axes_and_receipt(policy,kind):
    c=case(kind);c.geometry.source.depths=[100.123456789,80.123456789,100.123456789]
    c.geometry.receivers.depths=[100.123456789,80.123456789,100.123456789]
    s=replace(ForwardScenario.from_simulation_config(c),frequency_hz=300.,frequencies_hz=(300.,200.,300.))
    before=scenario_fingerprint(s)
    r=ATBellhop3DForwardModel(c.solver,at_bin_path=binary_directory(),source_batch_policy=policy).run(s,ARRIVALS)
    assert r.arrivals.records.shape==(3,2,2,3,3,3,3)
    assert r.diagnostics['arrival_path_count']>0 and verify_result_receipt(r)
    assert scenario_fingerprint(s)==before
    np.testing.assert_array_equal(r.frequencies_hz,[300.,200.,300.])
    np.testing.assert_array_equal(r.source_depths_m,np.array(c.geometry.source.depths,dtype=np.float32).astype(float))
    np.testing.assert_array_equal(r.arrivals.counts[0],r.arrivals.counts[2])
    np.testing.assert_array_equal(r.arrivals.counts[:,:, :,0],r.arrivals.counts[:,:,:,2])
    assert r.diagnostics['external_runs']==(3 if policy=='literal' else 36)
    assert all(run['backend_capacity_per_cell']>=10 for run in r.provenance['manifest'])
    changed=deepcopy(r);changed.arrivals.records.flat[0].delays_s[0]+=0.1
    assert not verify_result_receipt(changed)


def test_joint_all_outputs_preserve_fields_and_admit_runs_before_execution(monkeypatch):
    c=case();s=ForwardScenario.from_simulation_config(c)
    model=ATBellhop3DForwardModel(c.solver,at_bin_path=binary_directory())
    expected=model.run(s,ForwardRequest.coherent_field())
    request=ForwardRequest(ForwardRequest.coherent_field().outputs|{ForwardOutput.ARRIVALS,ForwardOutput.RAYS})
    mixed=model.run(s,request)
    np.testing.assert_array_equal(mixed.pressure,expected.pressure)
    assert mixed.arrivals is not None and mixed.rays is not None and verify_result_receipt(mixed)
    def forbidden(*a,**k):pytest.fail('execution started before joint admission')
    monkeypatch.setattr(ExternalSolver,'run_command',forbidden)
    with pytest.raises(ForwardCapabilityError,match='combined'):
        ATBellhop3DForwardModel(c.solver,max_external_runs=2).run(s,request)
    with pytest.raises(MemoryError):
        ATBellhop3DForwardModel(c.solver,arrival_controls=ArrivalControls(max_output_mib=1e-8)).run(s,request)


def test_factory_controls_and_single_launch_capability():
    c=case();controls=ArrivalControls(max_arrivals=21)
    model=create_forward_model('bellhop3d',provider='at',solver=c.solver,arrival_controls=controls)
    assert model._arrival_controls==controls and ForwardOutput.ARRIVALS in model.capabilities
    c.solver.num_elevation_beams=1;c.solver.elevation_angles=(10.,10.)
    single=ATBellhop3DForwardModel(c.solver)
    assert single.capabilities=={ForwardOutput.RAYS}
    with pytest.raises(ForwardCapabilityError):single.run(ForwardScenario.from_simulation_config(c),ARRIVALS)


def test_path_cap_rejects_original_cells_without_truncation():
    p=Path(__file__).resolve().parents[2]/'reports/forward_arrivals_followup/current_literal_evidence/3d-uniform-f200/case.arr'
    with pytest.raises(MemoryError,match='no truncation'):
        read_at_arrivals3d(p,max_arrivals=1)


def test_reported_backend_saturation_is_distinct_from_requested_delivery_cap(monkeypatch):
    c=case();c.geometry.source.x=c.geometry.source.y=[0.];c.geometry.source.depths=[80.]
    c.geometry.receivers.depths=[80.];c.geometry.receivers.ranges=[100.];c.geometry.receivers.bearings_deg=[0.]
    def simulated_backend(self,command,**kwargs):
        leaf=Path(kwargs['cwd']);(leaf/'case.arr').write_text(TEXT)
        (leaf/'case.prt').write_text('( Maximum # of arrivals = 1 )\n')
    monkeypatch.setattr(ExternalSolver,'run_command',simulated_backend)
    r=ATBellhop3DForwardModel(c.solver,at_bin_path=binary_directory()).run(ForwardScenario.from_simulation_config(c),ARRIVALS)
    assert r.arrivals.max_arrivals==200 and r.arrivals.possibly_truncated_cells==[]
    assert r.diagnostics['arrival_backend_saturated_cells']==[[0,0,0,0,0,0,0]]
    assert r.diagnostics['arrival_possibly_truncated_cells']==[(0,0,0,0,0,0,0)]
