"""Saved-anchor reuse requires authentic arrays, controls, scene and runtime."""
import json
from dataclasses import replace
import numpy as np
import pytest
from tools.audit_ramgeo_march import load_anchor
from pyacoustics.models import create_forward_model
from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import RunGrid,ForwardRequest
from pyacoustics.schema import ReceiverModel
from pyacoustics.process_execution import SupervisedForwardModel,ProcessExecutionControls


@pytest.fixture(scope='module')
def anchor(tmp_path_factory):
    p=tmp_path_factory.mktemp('pe-anchor')/'anchor'
    s=replace(ocean_case('pekeris100'),run_grid=RunGrid((500.,1000.),(50.,100.)),receivers=ReceiverModel([500.,1000.],[50.,100.]))
    m=SupervisedForwardModel(create_forward_model('ramgeo',depth_step_m=5.,range_step_m=50.,pade_terms=2,bottom_padding_m=100.),
        ProcessExecutionControls(timeout_s=30.,max_process_tree_rss_mib=1024.,poll_interval_s=.02))
    r=m.run(s,ForwardRequest.coherent_field())
    np.savez_compressed(p.with_suffix('.npz'),**{k:getattr(r,k) for k in ('pressure','transfer_function','transmission_loss_db','intensity','frequencies_hz','source_depths_m','receiver_depths_m','ranges_m') if getattr(r,k) is not None})
    p.with_suffix('.json').write_text(json.dumps({k:getattr(r,k) for k in ('model_id','frequency_hz','field_axes','diagnostics','provenance')}))
    return p,m,s


def test_same_anchor_is_accepted(anchor):
    p,m,s=anchor;assert load_anchor(p,m,s).pressure.size==4


def test_decimal_named_anchor_preserves_its_stem(anchor,tmp_path):
    p,m,s=anchor;target=tmp_path/'march-12.5'
    for suffix in ('.json','.npz'):
        (tmp_path/('march-12.5'+suffix)).write_bytes(p.with_suffix(suffix).read_bytes())
    assert load_anchor(target,m,s).pressure.size==4


@pytest.mark.parametrize('change',['scene','controls','runtime','source','numeric'])
def test_changed_anchor_is_not_reused(change,anchor,tmp_path,monkeypatch):
    p,m,s=anchor;meta=json.loads(p.with_suffix('.json').read_text())
    if change=='scene':s=replace(s,frequency_hz=250.)
    elif change=='controls':monkeypatch.setattr(m,'controls',ProcessExecutionControls(timeout_s=31.,max_process_tree_rss_mib=1024.,poll_interval_s=.02))
    elif change=='runtime':monkeypatch.setattr('tools.audit_ramgeo_march.runtime_identity',lambda:{})
    elif change=='source':monkeypatch.setattr('tools.audit_ramgeo_march.source_identity',lambda:{})
    else:
        target=tmp_path/'anchor';target.with_suffix('.json').write_text(json.dumps(meta))
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as data:arrays={k:data[k].copy() for k in data.files}
        arrays['pressure'].flat[0]*=1.001;np.savez_compressed(target.with_suffix('.npz'),**arrays);p=target
    with pytest.raises(ValueError):load_anchor(p,m,s)
