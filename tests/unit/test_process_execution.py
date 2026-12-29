"""Owned-process supervision, child failures and numeric transparency."""
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from pyacoustics.forward import ForwardModel,ForwardResult,ForwardRequest,ForwardOutput
from pyacoustics.process_execution import SupervisedForwardModel,ProcessExecutionControls,ForwardProcessError
from pyacoustics.models import create_forward_model
from pyacoustics.execution import verify_result_receipt
from tests.unit.test_forward_at import scene,at_bin

pytestmark=pytest.mark.skipif(os.name!="posix",reason="POSIX process-group supervisor")


class ProcessProbe(ForwardModel):
    model_id="process-probe"
    def __init__(self,kind,marker=None):self.controls={"kind":kind,"marker":None if marker is None else str(marker)}
    @property
    def capabilities(self):return frozenset({ForwardOutput.PRESSURE})
    def run(self,s,request):
        kind=self.controls["kind"]
        if kind=="exception":raise ValueError("explicit worker failure")
        if kind=="exit":os._exit(7)
        if kind=="sleep":
            child=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"])
            Path(self.controls["marker"]).write_text(str(child.pid))
            time.sleep(60)
        if kind=="memory":
            Path(self.controls["marker"]).write_text(str(os.getpid()))
            data=np.ones(384*1024**2,dtype=np.uint8)
            time.sleep(60)
        return ForwardResult(self.model_id,s.frequency_hz,np.array(s.source.depths),np.array(s.run_grid.depths_m),np.array(s.run_grid.ranges_m),
            frequencies_hz=np.array(s.frequency_grid_hz),field_axes=("frequency","source_depth","receiver_depth","range"),
            pressure=np.ones((len(s.frequency_grid_hz),len(s.source.depths),len(s.run_grid.depths_m),len(s.run_grid.ranges_m)),complex))


def test_native_worker_keeps_fields_and_validates_both_receipts():
    s=scene();model=create_forward_model("kraken",depth_step_m=2.,max_modes=100)
    before=model.run(s,ForwardRequest.coherent_field())
    result=SupervisedForwardModel(model,ProcessExecutionControls(timeout_s=20.)).run(s,ForwardRequest.coherent_field())
    np.testing.assert_array_equal(before.pressure,result.pressure)
    np.testing.assert_array_equal(before.transmission_loss_db,result.transmission_loss_db)
    assert result.model_id=="supervised-native-kraken" and verify_result_receipt(result)
    info=result.diagnostics["process_supervision"]
    assert info["worker_exitcode"]==0 and info["poll_samples"]>0 and info["peak_sampled_process_tree_rss_mib"]>0
    assert not info["remaining_owned_live_pids"]
    assert result.provenance["worker_execution_receipt"]["schema"]=="forward-execution-receipt-1"


@pytest.mark.parametrize("kind,match",[("exception","explicit worker failure"),("exit","without a complete result status")])
def test_worker_error_and_crash_do_not_publish_a_partial_result(kind,match):
    with pytest.raises(ForwardProcessError,match=match) as caught:
        SupervisedForwardModel(ProcessProbe(kind),ProcessExecutionControls(timeout_s=10.)).run(scene(),ForwardRequest())
    assert not caught.value.report["remaining_owned_live_pids"]


def test_timeout_cleans_only_the_owned_worker_and_descendant(tmp_path):
    import psutil
    marker=tmp_path/"descendant.pid"
    with pytest.raises(ForwardProcessError,match="timeout") as caught:
        SupervisedForwardModel(ProcessProbe("sleep",marker),ProcessExecutionControls(timeout_s=2.,poll_interval_s=.01)).run(scene(),ForwardRequest())
    assert marker.exists()
    pid=int(marker.read_text());report=caught.value.report
    assert report["observed_process_count"]>=2 and not report["remaining_owned_live_pids"]
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status()==psutil.STATUS_ZOMBIE


def test_group_signal_permission_failure_still_cleans_verified_processes(tmp_path,monkeypatch):
    import psutil
    marker=tmp_path/"refused-group-child.pid"
    def denied(*args):raise PermissionError("injected group signal refusal")
    monkeypatch.setattr("pyacoustics.process_execution.os.killpg",denied)
    with pytest.raises(ForwardProcessError,match="timeout") as caught:
        SupervisedForwardModel(ProcessProbe("sleep",marker),ProcessExecutionControls(timeout_s=3.,poll_interval_s=.01)).run(scene(),ForwardRequest())
    report=caught.value.report
    assert marker.exists() and report['cleanup_signal_errors']
    assert not report['remaining_owned_live_pids'] and not report['unverified_owned_pids']
    pid=int(marker.read_text());assert not psutil.pid_exists(pid) or psutil.Process(pid).status()==psutil.STATUS_ZOMBIE


def test_unverified_cleanup_rejects_even_a_complete_success(monkeypatch):
    from pyacoustics import process_execution as module
    original=module._cleanup
    def unverified(*args):
        report=original(*args);report['unverified_owned_pids']=[args[1].pid];return report
    monkeypatch.setattr(module,'_cleanup',unverified)
    with pytest.raises(ForwardProcessError,match="cleanup is incomplete") as caught:
        SupervisedForwardModel(ProcessProbe("normal"),ProcessExecutionControls(timeout_s=10.)).run(scene(),ForwardRequest())
    assert caught.value.report['unverified_owned_pids']


def test_sampled_rss_limit_rejects_worker_including_its_import_memory():
    with pytest.raises(ForwardProcessError,match="process-tree-rss") as caught:
        SupervisedForwardModel(ProcessProbe("sleep"),ProcessExecutionControls(timeout_s=10.,max_process_tree_rss_mib=1.,poll_interval_s=.01)).run(scene(),ForwardRequest())
    assert caught.value.report["peak_sampled_process_tree_rss_mib"]>1.
    assert not caught.value.report["remaining_owned_live_pids"]


def test_rss_limit_stops_actual_model_allocation_after_startup(tmp_path):
    marker=tmp_path/"allocating.pid"
    with pytest.raises(ForwardProcessError,match="process-tree-rss") as caught:
        SupervisedForwardModel(ProcessProbe("memory",marker),ProcessExecutionControls(timeout_s=10.,max_process_tree_rss_mib=256.,poll_interval_s=.01)).run(scene(),ForwardRequest())
    assert marker.exists() and caught.value.report["peak_sampled_process_tree_rss_mib"]>256.
    assert not caught.value.report["remaining_owned_live_pids"]


def test_at_provider_works_in_owned_process_and_preserves_no_fallback():
    s=scene();model=create_forward_model("kraken",provider="at",depth_step_m=.5,max_modes=100,at_bin_path=at_bin())
    direct=model.run(s,ForwardRequest.coherent_field())
    result=SupervisedForwardModel(model,ProcessExecutionControls(timeout_s=20.)).run(s,ForwardRequest.coherent_field())
    np.testing.assert_array_equal(direct.pressure,result.pressure)
    assert result.diagnostics["process_supervision"]["observed_process_count"]>=1
    assert verify_result_receipt(result)


@pytest.mark.parametrize("kwargs",[{"timeout_s":0},{"timeout_s":True},{"max_process_tree_rss_mib":np.inf},
    {"poll_interval_s":2.},{"poll_interval_s":0.}])
def test_invalid_process_controls_are_rejected(kwargs):
    with pytest.raises(ValueError):ProcessExecutionControls(**kwargs)


def test_nested_supervision_is_explicitly_rejected():
    model=SupervisedForwardModel(ProcessProbe("normal"))
    with pytest.raises(ValueError):SupervisedForwardModel(model)
