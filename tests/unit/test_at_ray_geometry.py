"""All AT 3D ray records and geometry-only canonical capabilities."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest

from pyacoustics.forward import ForwardScenario,ForwardRequest,ForwardOutput,ForwardCapabilityError
from pyacoustics.forward_ray_geometry import RayGeometryGrid,read_at_ray_geometry_3d
from pyacoustics.forward_rays import RayOutputControls
from pyacoustics.forward_at_bellhop3d import ATBellhop3DForwardModel
from pyacoustics.solvers.external import ExternalSolver
from pyacoustics.solvers.external_io import read_at_ray_records
from pyacoustics.execution import verify_result_receipt
from tests.unit.test_forward_at_bellhop3d import case,binary_directory

RAYS=ForwardRequest(frozenset({ForwardOutput.RAYS}))


def test_original_multisource_file_has_all_72_records_not_only_three():
    p=Path(__file__).resolve().parents[2]/"reports/forward_rays_followup/analytic_evidence/uniform-f200/case.ray"
    strict=read_at_ray_geometry_3d(p);legacy=read_at_ray_records(p)
    assert len(strict.records)==len(legacy)==72
    assert strict.source_counts==(2,2,2) and strict.launch_counts==(3,3)
    for record,old in zip(strict.records,legacy):
        np.testing.assert_array_equal(record[3],np.column_stack((old.ranges_m,old.y_m,old.depths_m)))


@pytest.mark.parametrize("policy",["literal","independent"])
def test_geometry_retains_frequency_sources_launch_axes_and_never_invents_dynamic_values(policy):
    c=case();s=replace(ForwardScenario.from_simulation_config(c),frequencies_hz=(200.,300.))
    model=ATBellhop3DForwardModel(c.solver,at_bin_path=binary_directory(),source_batch_policy=policy)
    r=model.run(s,RAYS)
    assert isinstance(r.rays,RayGeometryGrid) and r.rays.fans.shape==(2,2,2,2)
    assert r.rays.ray_count==2*8*c.solver.num_elevation_beams*c.solver.num_azimuth_beams
    assert r.pressure is None and r.transmission_loss_db is None and verify_result_receipt(r)
    for path in r.rays.fans[0,0,0,0].paths.flat:
        assert not hasattr(path,"travel_time_s") and not hasattr(path,"dynamic_q") and not hasattr(path,"path_amplitude")
    np.testing.assert_array_equal(r.source_x_m,s.source.x)
    np.testing.assert_array_equal(r.source_y_m,s.source.y)
    assert r.diagnostics["ray_output_kind"]=="geometry-only"
    tampered=deepcopy(r);tampered.rays.fans[0,0,0,0].paths[0,0].position_m[1,0]+=1
    assert not verify_result_receipt(tampered)


def test_combined_fields_are_unchanged_and_combined_query_budget_is_admitted_first(monkeypatch):
    c=case();s=ForwardScenario.from_simulation_config(c);bin_path=binary_directory()
    model=ATBellhop3DForwardModel(c.solver,at_bin_path=bin_path)
    ordinary=model.run(s,ForwardRequest.coherent_field())
    mixed=model.run(s,ForwardRequest(ForwardRequest.coherent_field().outputs|{ForwardOutput.RAYS}))
    np.testing.assert_array_equal(ordinary.pressure,mixed.pressure)
    np.testing.assert_array_equal(ordinary.transmission_loss_db,mixed.transmission_loss_db)
    assert mixed.rays.ray_count==8*c.solver.num_elevation_beams*c.solver.num_azimuth_beams
    def unexpected(*args,**kwargs):pytest.fail("external execution ran before mixed query admission")
    monkeypatch.setattr(ExternalSolver,"run_command",unexpected)
    limited=ATBellhop3DForwardModel(c.solver,at_bin_path=bin_path,max_external_runs=1)
    with pytest.raises(ForwardCapabilityError,match="combined field/ray"):
        limited.run(s,ForwardRequest(ForwardRequest.coherent_field().outputs|{ForwardOutput.RAYS}))


def test_single_launch_ray_only_and_missing_receiver_bearing_are_supported():
    c=case();c.solver.elevation_angles=(10.,10.);c.solver.azimuth_angles=(20.,20.)
    c.solver.num_elevation_beams=c.solver.num_azimuth_beams=1;c.geometry.receivers.bearings_deg=None
    s=ForwardScenario.from_simulation_config(c);m=ATBellhop3DForwardModel(c.solver,at_bin_path=binary_directory())
    assert m.capabilities=={ForwardOutput.RAYS}
    r=m.run(s,RAYS);assert r.rays.ray_count==8
    with pytest.raises(ForwardCapabilityError):m.run(s,ForwardRequest.coherent_field())


def test_ray_count_limit_fails_before_any_field_or_ray_execution(monkeypatch):
    c=case();s=ForwardScenario.from_simulation_config(c)
    def unexpected(*args,**kwargs):pytest.fail("external execution preceded ray admission")
    monkeypatch.setattr(ExternalSolver,"run_command",unexpected)
    model=ATBellhop3DForwardModel(c.solver,ray_output_controls=RayOutputControls(max_rays=1))
    with pytest.raises(ForwardCapabilityError,match="ray source/launch"):
        model.run(s,ForwardRequest(ForwardRequest.coherent_field().outputs|{ForwardOutput.RAYS}))


@pytest.mark.parametrize("kind",["truncated","extra","nonfinite","point_budget","header_count"])
def test_strict_reader_never_delivers_partial_or_out_of_budget_records(kind,tmp_path):
    text="'ray'\n100\n1 1 1\n1 1\n0\n200\n'xyz'\n0.1\n2 0 1\n0 0 100\n10 0 101\n"
    kwargs={}
    if kind=="truncated":text=text.rsplit("10 0 101",1)[0]
    elif kind=="extra":text+="0.2\n1 0 0\n0 0 100\n"
    elif kind=="nonfinite":text=text.replace("10 0 101","nan 0 101")
    elif kind=="point_budget":kwargs["max_points"]=1
    elif kind=="header_count":text=text.replace("1 1 1","1.5 1 1")
    p=tmp_path/"case.ray";p.write_text(text)
    with pytest.raises((ValueError,MemoryError)):read_at_ray_geometry_3d(p,**kwargs)
