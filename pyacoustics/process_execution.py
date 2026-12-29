"""POSIX isolated canonical execution with sampled process-tree supervision.

No externally supplied pickle is loaded. The temporary result is produced by
the owned child executing the caller's model. Memory observations sum per-PID
RSS, including shared pages more than once; this is not a kernel memory cap.
"""
from dataclasses import dataclass,replace
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import signal
import tempfile
import time
import traceback

import numpy as np

from .forward import ForwardModel
from .execution import controls_identity,verify_result_receipt


@dataclass(frozen=True)
class ProcessExecutionControls:
    timeout_s: float=300.
    max_process_tree_rss_mib: float=1024.
    poll_interval_s: float=.02

    def __post_init__(self):
        for name in ("timeout_s","max_process_tree_rss_mib","poll_interval_s"):
            value=getattr(self,name)
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.integer,np.floating)) or not np.isfinite(value) or value<=0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self,name,float(value))
        if self.poll_interval_s>1.:raise ValueError("poll_interval_s must not exceed one second")


class ForwardProcessError(RuntimeError):
    """An owned worker failed or crossed its declared supervisory limits."""
    def __init__(self,message,report):
        super().__init__(message);self.report=report


def _worker(model,scenario,request,directory,ready):
    os.setsid()
    ready.set()
    folder=Path(directory)
    try:
        result=model.run(scenario,request)
        with (folder/"result.pkl").open("wb") as file:pickle.dump(result,file,protocol=5)
        status={"state":"success"}
    except BaseException as error:
        status={"state":"error","exception_type":type(error).__name__,"message":str(error),"traceback":traceback.format_exc()[-6000:]}
    status["finished_monotonic_s"]=time.monotonic()
    (folder/"status.json").write_text(json.dumps(status)+"\n")


def _sample(psutil,root,known):
    try:
        if not root.is_running():return 0,[]
        processes=[root]+root.children(recursive=True)
    except psutil.NoSuchProcess:return 0,[]
    rss=0;identities=[]
    for process in processes:
        try:
            identity=(process.pid,process.create_time())
            known[identity]=process
            if process.status()!=psutil.STATUS_ZOMBIE:rss+=process.memory_info().rss
            identities.append(identity)
        except psutil.NoSuchProcess:continue
    return int(rss),identities


def _cleanup(psutil,worker,ready,known):
    # A process-group number alone is not a live ownership witness. Recheck
    # creation identities and group/session membership before each group signal.
    errors=[];group_signals=[];direct_signals=[];unverified=set()
    def live():
        found=[]
        for (pid,created),process in known.items():
            try:
                matched=process.is_running() and process.create_time()==created and process.status()!=psutil.STATUS_ZOMBIE
                unverified.discard(pid)
                if matched:
                    found.append(process)
            except psutil.NoSuchProcess:unverified.discard(pid)
            except psutil.AccessDenied:unverified.add(pid)
        return found
    def group_signal(sig):
        if not ready.is_set() or worker.pid==os.getpgrp():return
        witnessed=False
        for process in live():
            try:
                if os.getpgid(process.pid)==worker.pid and os.getsid(process.pid)==worker.pid:
                    witnessed=True;break
            except ProcessLookupError:pass
            except PermissionError:
                errors.append({"action":"verify-group","pid":process.pid,"error":"PermissionError"})
        if not witnessed:return
        try:
            os.killpg(worker.pid,sig);group_signals.append(int(sig))
        except ProcessLookupError:pass
        except PermissionError:
            errors.append({"action":"signal-group","pgid":worker.pid,"signal":int(sig),"error":"PermissionError"})
    group_signal(signal.SIGTERM)
    if not ready.is_set():
        for process in live():
            if process.pid==worker.pid:
                try:process.terminate();direct_signals.append({"pid":process.pid,"signal":int(signal.SIGTERM)})
                except psutil.NoSuchProcess:pass
                except psutil.AccessDenied:errors.append({"action":"terminate-pid","pid":process.pid,"error":"AccessDenied"})
    worker.join(timeout=.3)
    group_signal(signal.SIGKILL)
    targets=live()
    for process in targets:
        # psutil's signalling method also checks its cached creation identity.
        try:process.kill();direct_signals.append({"pid":process.pid,"signal":int(signal.SIGKILL)})
        except psutil.NoSuchProcess:pass
        except psutil.AccessDenied:errors.append({"action":"kill-pid","pid":process.pid,"error":"AccessDenied"})
    # multiprocessing alone must reap its direct child. psutil.wait() on that
    # PID can consume waitpid status and leave Process.exitcode unset forever.
    worker.join(timeout=1.)
    descendants=[process for process in targets if process.pid!=worker.pid]
    if descendants:psutil.wait_procs(descendants,timeout=1.)
    remaining=sorted(process.pid for process in live())
    if worker.is_alive() and worker.pid not in remaining:unverified.add(worker.pid)
    return {"remaining_owned_live_pids":remaining,"unverified_owned_pids":sorted(unverified),
        "cleanup_signal_errors":errors,"cleanup_group_signals":group_signals,"cleanup_direct_signals":direct_signals,
        "cleanup_scope":"recorded PID creation identities; group/session verified from a live owned member before each group signal"}


class SupervisedForwardModel(ForwardModel):
    """Spawn one owned worker; retain the wrapped provider's capabilities."""
    def __init__(self,model,controls=None):
        if not isinstance(model,ForwardModel):raise TypeError("Supervision requires a canonical ForwardModel")
        if isinstance(model,SupervisedForwardModel):raise ValueError("Nested supervised wrappers are not supported")
        self._model=model
        self.controls=controls if controls is not None else ProcessExecutionControls()
        if not isinstance(self.controls,ProcessExecutionControls):raise TypeError("controls requires ProcessExecutionControls")
        self.model_id="supervised-"+model.model_id

    @property
    def field_output_controls(self):return self._model.field_output_controls

    def set_field_output_controls(self,controls):
        self._model.set_field_output_controls(controls);return self

    @property
    def wrapped_model_controls(self):
        return {"model_class":type(self._model).__module__+"."+type(self._model).__qualname__,
                "model_id":self._model.model_id,"controls":controls_identity(self._model)}

    @property
    def capabilities(self):return self._model.capabilities

    def run(self,scenario,request):
        if os.name!="posix":raise NotImplementedError("Isolated forward process-group supervision currently requires POSIX")
        try:import psutil
        except ImportError as error:raise RuntimeError("Process supervision requires the optional supervised dependency psutil") from error
        context=mp.get_context("spawn");ready=context.Event();known={};peak=0;samples=0;cause=None
        started=time.monotonic()
        with tempfile.TemporaryDirectory(prefix="acoustic-forward-worker-") as directory:
            worker=context.Process(target=_worker,args=(self._model,scenario,request,directory,ready),daemon=False)
            try:
                worker.start()
                try:
                    root=psutil.Process(worker.pid)
                    # Cache the creation identity once; psutil.is_running then
                    # excludes PID reuse instead of attaching a fresh process.
                    known[(root.pid,root.create_time())]=root
                except psutil.NoSuchProcess:root=None
                while worker.is_alive():
                    rss,_ids=(0,[]) if root is None else _sample(psutil,root,known)
                    peak=max(peak,rss);samples+=1
                    elapsed=time.monotonic()-started
                    if elapsed>self.controls.timeout_s:cause="timeout";break
                    if rss>self.controls.max_process_tree_rss_mib*1024**2:cause="process-tree-rss";break
                    worker.join(timeout=min(self.controls.poll_interval_s,max(.001,self.controls.timeout_s-elapsed)))
                if cause is None:worker.join()
            except BaseException as error:
                if worker.pid is not None:
                    cleanup=_cleanup(psutil,worker,ready,known)
                    if cleanup["remaining_owned_live_pids"] or cleanup["unverified_owned_pids"]:
                        raise ForwardProcessError("Owned process cleanup is incomplete after interrupted execution",cleanup) from error
                raise
            cleanup=_cleanup(psutil,worker,ready,known)
            report={"supervision":"spawn-owned-posix-process-group","worker_pid":worker.pid,"observed_process_count":len(known),
                "psutil_version":psutil.__version__,"start_method":"spawn",
                "poll_samples":samples,"peak_sampled_process_tree_rss_mib":peak/(1024**2),"wall_time_s":time.monotonic()-started,
                "worker_exitcode":worker.exitcode,"failure_reason":cause,**cleanup,
                "memory_scope":"sampled sum of owned worker/descendant per-PID RSS; shared pages may be counted repeatedly; caller and IPC load excluded",
                "enforcement":"sampled threshold termination, not a kernel hard memory cap or real-time deadline"}
            if cleanup["remaining_owned_live_pids"] or cleanup["unverified_owned_pids"]:raise ForwardProcessError("Owned process cleanup is incomplete",report)
            if cause is not None:raise ForwardProcessError("Forward worker exceeded "+cause,report)
            path=Path(directory)/"status.json"
            if not path.exists():raise ForwardProcessError("Forward worker exited without a complete result status",report)
            status=json.loads(path.read_text())
            if status["finished_monotonic_s"]-started>self.controls.timeout_s:
                report["failure_reason"]="timeout"
                raise ForwardProcessError("Forward worker completed after timeout",report)
            if status["state"]!="success":
                report["worker_error"]=status
                raise ForwardProcessError("Forward worker failed: "+status["exception_type"]+": "+status["message"],report)
            with (Path(directory)/"result.pkl").open("rb") as file:result=pickle.load(file)
            result.validate(request)
            if not verify_result_receipt(result):raise ForwardProcessError("Worker execution receipt is invalid",report)
            return replace(result,model_id=self.model_id,diagnostics={**result.diagnostics,"process_supervision":report},
                provenance={**result.provenance,"wrapped_model_id":result.model_id,
                    "worker_execution_receipt":result.provenance["execution_receipt"]})
