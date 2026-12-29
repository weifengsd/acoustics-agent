"""Deterministic permission/race tests without signalling real foreign PIDs."""
from types import SimpleNamespace
import signal
import pytest
from pyacoustics import process_execution as module


class Gone(Exception):pass
class Denied(Exception):pass
PS=SimpleNamespace(NoSuchProcess=Gone,AccessDenied=Denied,STATUS_ZOMBIE='zombie',wait_procs=lambda *a,**k:None)


class Process:
    def __init__(self,pid=41001,created=1.,alive=True,deny_read=False,deny_kill=False):
        self.pid=pid;self.created=created;self.alive=alive;self.deny_read=deny_read;self.deny_kill=deny_kill;self.killed=0
    def is_running(self):
        if self.deny_read:raise Denied()
        return self.alive
    def create_time(self):return self.created
    def status(self):return 'running'
    def kill(self):
        if self.deny_kill:raise Denied()
        self.killed+=1;self.alive=False
    def terminate(self):self.kill()


def worker(pid=41001):return SimpleNamespace(pid=pid,join=lambda **k:None,is_alive=lambda:False)
def ready(value=True):return SimpleNamespace(is_set=lambda:value)


def setup(monkeypatch):
    monkeypatch.setattr(module.os,'getpgrp',lambda:42001)
    monkeypatch.setattr(module.os,'getpgid',lambda pid:41001)
    monkeypatch.setattr(module.os,'getsid',lambda pid:41001)


def test_dead_group_is_not_signalled(monkeypatch):
    setup(monkeypatch);p=Process(alive=False)
    monkeypatch.setattr(module.os,'killpg',lambda *a:pytest.fail('dead group was signalled'))
    r=module._cleanup(PS,worker(),ready(),{(p.pid,1.):p})
    assert r['remaining_owned_live_pids']==[] and r['cleanup_group_signals']==[]


def test_pid_reuse_is_never_signalled(monkeypatch):
    setup(monkeypatch);p=Process(created=2.)
    monkeypatch.setattr(module.os,'killpg',lambda *a:pytest.fail('reused PID witnessed group ownership'))
    r=module._cleanup(PS,worker(),ready(),{(p.pid,1.):p})
    assert p.killed==0 and r['remaining_owned_live_pids']==[]


def test_group_permission_failure_falls_back_to_verified_pids(monkeypatch):
    setup(monkeypatch);p=Process();child=Process(pid=41002)
    def refused(*args):raise PermissionError('injected group refusal')
    monkeypatch.setattr(module.os,'killpg',refused)
    r=module._cleanup(PS,worker(),ready(),{(p.pid,1.):p,(child.pid,1.):child})
    assert p.killed==child.killed==1 and not r['remaining_owned_live_pids']
    assert [e['action'] for e in r['cleanup_signal_errors']]==['signal-group','signal-group']


def test_second_group_signal_requires_a_current_live_member(monkeypatch):
    setup(monkeypatch);p=Process();calls=[]
    def terminate_group(pid,sig):calls.append(sig);p.alive=False
    monkeypatch.setattr(module.os,'killpg',terminate_group)
    r=module._cleanup(PS,worker(),ready(),{(p.pid,1.):p})
    assert calls==[signal.SIGTERM] and r['cleanup_group_signals']==[int(signal.SIGTERM)]


def test_changed_session_never_witnesses_group_ownership(monkeypatch):
    setup(monkeypatch);p=Process()
    monkeypatch.setattr(module.os,'getsid',lambda pid:42001)
    monkeypatch.setattr(module.os,'killpg',lambda *a:pytest.fail('wrong session group signalled'))
    r=module._cleanup(PS,worker(),ready(),{(p.pid,1.):p})
    assert p.killed==1 and not r['cleanup_group_signals']


def test_pid_permission_failure_reports_live_target(monkeypatch):
    setup(monkeypatch);p=Process(deny_kill=True)
    monkeypatch.setattr(module.os,'killpg',lambda *a:(_ for _ in ()).throw(PermissionError()))
    r=module._cleanup(PS,worker(),ready(),{(p.pid,1.):p})
    assert r['remaining_owned_live_pids']==[p.pid]
    assert r['cleanup_signal_errors'][-1]['action']=='kill-pid'


def test_unreadable_identity_is_not_signalled_or_certified_clean(monkeypatch):
    setup(monkeypatch);p=Process(deny_read=True)
    monkeypatch.setattr(module.os,'killpg',lambda *a:pytest.fail('unverified group signalled'))
    r=module._cleanup(PS,worker(),ready(),{(p.pid,1.):p})
    assert p.killed==0 and r['unverified_owned_pids']==[p.pid]


def test_only_multiprocessing_reaps_the_root_worker(monkeypatch):
    setup(monkeypatch);p=Process();child=Process(pid=41002);waited=[]
    local=SimpleNamespace(NoSuchProcess=Gone,AccessDenied=Denied,STATUS_ZOMBIE='zombie',
        wait_procs=lambda processes,**k:waited.extend(x.pid for x in processes))
    monkeypatch.setattr(module.os,'killpg',lambda *a:(_ for _ in ()).throw(PermissionError()))
    module._cleanup(local,worker(),ready(),{(p.pid,1.):p,(child.pid,1.):child})
    assert waited==[child.pid]
