"""Complete original 2D ray fans, strict decoding and joint output admission."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from pyacoustics.execution import verify_result_receipt
from pyacoustics.forward import ForwardScenario, ForwardRequest, ForwardOutput, ForwardCapabilityError, ForwardResult
from pyacoustics.forward_at_bellhop import ATBellhopForwardModel
from pyacoustics.forward_ray_geometry2d import RayGeometryGrid2D, RayGeometryPath2D, RayGeometryFan2D, read_at_ray_geometry_2d
from pyacoustics.forward_rays import RayOutputControls
from pyacoustics.models import create_forward_model
from pyacoustics.solvers.external import ExternalSolver
from pyacoustics.solvers.external_io import read_at_ray_records
from tests.unit.test_forward_at_bellhop import config, binary_directory

RAYS = ForwardRequest(frozenset({ForwardOutput.RAYS}))


def fixture():
    return "'ray'\n200D0\n1 1 2\n1 1\n0\n200\n'rz'\n10\n2 40000 3\n0 50\n10 51\n-10\n2 1 2\n0 100\n10 99\n"


@pytest.mark.parametrize('angle',[True,1.+0j,np.array([1.]),np.nan])
def test_geometry_launch_angle_is_a_finite_real_scalar(angle):
    with pytest.raises(ValueError):RayGeometryPath2D(np.array([[0.,50.],[10.,51.]]),angle,0,0).validate()


def test_two_dimensional_geometry_cannot_fill_a_three_dimensional_result():
    paths=np.empty(1,object);paths[0]=RayGeometryPath2D(np.array([[0.,50.],[10.,51.]]),0.,0,0)
    fans=np.empty((1,1),object);fans[0,0]=RayGeometryFan2D(paths,np.array([0.]),np.array([0.,50.]))
    grid=RayGeometryGrid2D(fans,{'frequency':np.array([200.]),'source_depth':np.array([50.])})
    with pytest.raises(ValueError,match='cannot describe 3D'):
        ForwardResult('generic-test',200.,np.array([50.]),np.array([50.]),np.array([100.]),rays=grid,
            source_x_m=np.array([1.]),source_y_m=np.array([0.]),
            field_axes=('frequency','source_x','source_y','source_depth','receiver_depth','range'))


def test_strict_and_legacy_readers_keep_all_sources_and_degree_angles(tmp_path):
    p=tmp_path/'case.ray';p.write_text(fixture())
    strict=read_at_ray_geometry_2d(p);old=read_at_ray_records(p)
    assert len(strict.records)==len(old)==2 and strict.source_counts==(1,1,2)
    assert [r[0] for r in strict.records]==[10.,-10.]
    for r,b in zip(strict.records,old):
        np.testing.assert_array_equal(r[3],np.column_stack((b.ranges_m,b.depths_m)))
        assert (r[1],r[2])==(b.num_top_bounces,b.num_bottom_bounces)


@pytest.mark.parametrize('beam',['default','geometric_hat','geometric_gaussian','geometric_hat_ray_centered','cerveny_cartesian','cerveny_ray_centered','simple_gaussian'])
def test_original_full_source_frequency_fans_have_no_invented_quantities(beam):
    c=config(beam);c.geometry.source.depths=[100.123456789,50.123456789,100.123456789]
    s=replace(ForwardScenario.from_simulation_config(c),frequencies_hz=(200.,300.,200.))
    r=ATBellhopForwardModel(c.solver,at_bin_path=binary_directory()).run(s,RAYS)
    assert isinstance(r.rays,RayGeometryGrid2D) and r.rays.fans.shape==(3,3)
    assert r.rays.ray_count==9*21 and r.diagnostics['external_runs']==9 and verify_result_receipt(r)
    assert r.pressure is None and r.arrivals is None
    for p in r.rays.fans[0,0].paths:
        assert p.position_m.shape[1]==2 and not hasattr(p,'travel_time_s') and not hasattr(p,'path_amplitude') and not hasattr(p,'dynamic_q')
    np.testing.assert_array_equal(r.source_depths_m,np.asarray(c.geometry.source.depths,np.float32).astype(float))
    np.testing.assert_array_equal(r.rays.fans[0,0].paths[0].position_m,r.rays.fans[2,2].paths[0].position_m)
    tampered=deepcopy(r);tampered.rays.fans[0,0].paths[0].position_m[1,0]+=1
    assert not verify_result_receipt(tampered)


def test_scalar_launch_uses_only_rays_capability():
    c=config();c.solver.num_beams=1;c.solver.angles=(10.,10.)
    m=ATBellhopForwardModel(c.solver,at_bin_path=binary_directory())
    assert m.capabilities=={ForwardOutput.RAYS}
    r=m.run(ForwardScenario.from_simulation_config(c),RAYS)
    assert r.rays.ray_count==2 and r.rays.fans[0,0].declinations_deg[0]==10.
    with pytest.raises(ForwardCapabilityError):m.run(ForwardScenario.from_simulation_config(c),ForwardRequest.coherent_field())


def test_joint_field_arrival_ray_results_and_budget(monkeypatch):
    c=config('geometric_hat');s=ForwardScenario.from_simulation_config(c)
    m=ATBellhopForwardModel(c.solver,at_bin_path=binary_directory())
    baseline=m.run(s,ForwardRequest.coherent_field())
    request=ForwardRequest(ForwardRequest.coherent_field().outputs|{ForwardOutput.RAYS,ForwardOutput.ARRIVALS})
    r=m.run(s,request)
    np.testing.assert_array_equal(baseline.pressure,r.pressure)
    np.testing.assert_array_equal(baseline.transmission_loss_db,r.transmission_loss_db)
    assert r.arrivals is not None and r.rays is not None and r.diagnostics['combined_external_runs']==12
    monkeypatch.setattr(ExternalSolver,'run_command',lambda *a,**k:pytest.fail('joint admission executed AT'))
    with pytest.raises(ForwardCapabilityError,match='combined field/arrival/ray'):
        ATBellhopForwardModel(c.solver,max_external_runs=11).run(s,request)
    with pytest.raises(ForwardCapabilityError,match='source/launch'):
        ATBellhopForwardModel(c.solver,ray_output_controls=RayOutputControls(max_rays=1)).run(s,request)
    with pytest.raises(MemoryError,match='minimum array'):
        ATBellhopForwardModel(c.solver,ray_output_controls=RayOutputControls(max_output_mib=1e-6)).run(s,request)
    with pytest.raises(ValueError,match='byte limit cannot be represented'):
        ATBellhopForwardModel(c.solver,ray_output_controls=RayOutputControls(max_output_mib=1e308)).run(s,request)


def test_factory_controls_and_source_sidecar_are_consumed(monkeypatch):
    c=config('geometric_hat');c.geometry.source.beam_pattern=[(-90.,-12.),(0.,0.),(90.,-12.)]
    ctl=RayOutputControls(max_rays=100)
    m=create_forward_model('bellhop',provider='at',solver=c.solver,ray_output_controls=ctl,at_bin_path=binary_directory())
    assert m._ray_output_controls==ctl
    r=m.run(ForwardScenario.from_simulation_config(c),RAYS)
    assert all('case.sbp' in run['input_sha256'] for run in r.provenance['manifest'])
    original=ExternalSolver.run_command
    def mutate(self,command,**kwargs):
        answer=original(self,command,**kwargs);p=Path(kwargs['cwd'])/'case.sbp';p.write_text(p.read_text()+'\n');return answer
    monkeypatch.setattr(ExternalSolver,'run_command',mutate)
    with pytest.raises(RuntimeError,match='inputs changed'):m.run(ForwardScenario.from_simulation_config(c),RAYS)


@pytest.mark.parametrize('level',[-10000.,10000.])
def test_zero_or_overflowing_launch_amplitudes_reject_before_execution(level,monkeypatch):
    c=config();c.geometry.source.beam_pattern=[(-90.,level),(90.,level)]
    monkeypatch.setattr(ExternalSolver,'run_command',lambda *a,**k:pytest.fail('invalid launch amplitude reached AT'))
    with pytest.raises(ForwardCapabilityError,match='finite positive'):
        ATBellhopForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c),RAYS)


@pytest.mark.parametrize('kind',['truncated','extra','fractional_points','fractional_bounces','overflow','nonfinite','max_rays','max_points','max_bytes'])
def test_reader_rejects_partial_nonexact_and_over_budget_files(kind,tmp_path):
    text=fixture();kwargs={}
    if kind=='truncated':text=text.rsplit('10 99',1)[0]
    elif kind=='extra':text+='0\n1 0 0\n0 50\n'
    elif kind=='fractional_points':text=text.replace('2 40000','2.0000000000000000001 40000')
    elif kind=='fractional_bounces':text=text.replace('40000','3.0000000000000000001')
    elif kind=='overflow':text=text.replace('40000','9223372036854775808')
    elif kind=='nonfinite':text=text.replace('10 99','inf 99')
    elif kind=='max_rays':kwargs['max_rays']=1
    elif kind=='max_points':kwargs['max_points']=3
    else:kwargs['max_array_bytes']=63
    p=tmp_path/'case.ray';p.write_text(text)
    with pytest.raises((MemoryError,ValueError)):read_at_ray_geometry_2d(p,**kwargs)
