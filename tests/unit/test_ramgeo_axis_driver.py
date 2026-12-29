"""PE study levels keep physical/control identity and refuse rounded orders."""
from dataclasses import asdict
import pytest
from tools.audit_ramgeo_axis import models_for
from pyacoustics.models import PEControls
from pyacoustics.process_execution import ProcessExecutionControls
from tools.audit_ramgeo_axis import prepare_models
from tests.unit.test_ramgeo_saved_anchor import anchor
from pyacoustics.forward import ForwardRequest
from pathlib import Path
import json
import shutil
from tools.verify_ramgeo_axis import verify_report


def test_pade_levels_change_only_the_declared_control():
    controls=asdict(PEControls(range_step_m=1.5625,startup_range_step_m=3.125,startup_range_m=10000.))
    models=models_for(controls,'pade_terms',[20.,24.,28.],ProcessExecutionControls())
    normalized=[]
    for m,n in zip(models,[20,24,28]):
        c=asdict(m._model.controls);assert c.pop('pade_terms')==n;normalized.append(c)
    assert all(c==normalized[0] for c in normalized)


@pytest.mark.parametrize('axis,levels',[('other',[1,2,3]),('pade_terms',[20,24,28.5]),('pade_terms',[20,24]),
    ('pade_terms',[True,2,3]),('pade_terms',[20,24,24]),('pade_terms',[28,24,20]),
    ('range_step_m',[1,2,3]),('pade_terms',[20,24,float('inf')])])
def test_invalid_axis_or_levels_do_not_build_a_solve(axis,levels):
    with pytest.raises(ValueError):models_for(asdict(PEControls()),axis,levels,ProcessExecutionControls())


def test_reused_level_keeps_receipt_and_does_not_claim_new_execution(anchor,tmp_path):
    p,m,s=anchor;cache=tmp_path/'cache';cache.mkdir();output=tmp_path/'output';output.mkdir()
    for suffix in ('.json','.npz'):(cache/('pade_terms-2'+suffix)).write_bytes(p.with_suffix(suffix).read_bytes())
    rows=[];models=prepare_models(asdict(m._model.controls),'pade_terms',[2,4,6],m.controls,s,output,rows,cache)
    r=models[0].run(s,ForwardRequest.coherent_field())
    assert r.pressure.size==4 and len(rows)==1
    assert rows[0]['not_a_new_execution'] and rows[0]['elapsed_s'] is None
    assert rows[0]['process']==r.diagnostics['process_supervision']
    assert (output/'pade_terms-2.npz').is_file()


@pytest.mark.parametrize('failure',['partial','changed_controls','late_partial'])
def test_invalid_saved_level_refuses_entire_study_before_retention(anchor,tmp_path,failure):
    p,m,s=anchor;cache=tmp_path/'cache';cache.mkdir();output=tmp_path/'output';output.mkdir()
    (cache/'pade_terms-2.json').write_bytes(p.with_suffix('.json').read_bytes())
    if failure!='partial':(cache/'pade_terms-2.npz').write_bytes(p.with_suffix('.npz').read_bytes())
    if failure=='late_partial':(cache/'pade_terms-4.json').write_bytes(p.with_suffix('.json').read_bytes())
    controls=asdict(m._model.controls)
    if failure=='changed_controls':controls['range_step_m']=25.
    rows=[]
    with pytest.raises(ValueError):prepare_models(controls,'pade_terms',[2,4,6],m.controls,s,output,rows,cache)
    assert not rows and not list(output.iterdir())


@pytest.mark.parametrize('field',['pressure_sampled_stable','joint_last_two_pass','adjacent_joint_passes'])
def test_offline_verifier_rejects_changed_stability_summary(tmp_path,field):
    source=Path(__file__).resolve().parents[2]/'reports/ramgeo_1000_pade_fine_followup'
    shutil.copytree(source/'evidence',tmp_path/'evidence')
    baseline=verify_report(tmp_path)
    assert not baseline['pressure_sampled_stable'] and not baseline['joint_last_two_pass']
    p=tmp_path/'evidence/audit.json';a=json.loads(p.read_text())
    if field=='adjacent_joint_passes':a['differences'][0]['joint_passes']=True
    else:a[field]=True
    p.write_text(json.dumps(a))
    with pytest.raises(AssertionError):verify_report(tmp_path)
