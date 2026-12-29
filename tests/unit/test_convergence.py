"""Controlled refinement and full complex-field error metrics."""
from dataclasses import dataclass,replace
from copy import deepcopy
import numpy as np
import pytest
from pyacoustics.convergence import FieldTolerance,RefinementAxis,run_refinement_study,field_difference
from pyacoustics.forward import ForwardModel,ForwardResult,ForwardOutput,ForwardScenario
from tests.unit.test_forward3d import small_config


@dataclass(frozen=True)
class Controls:
    step: float
    other: float=1.


class ExampleModel(ForwardModel):
    model_id='refinement-test-model'
    calls=0
    def __init__(self,step,*,other=1.,coordinate_shift=0.,zero=False,binary_id='same'):
        self.controls=Controls(step,other);self.shift=coordinate_shift;self.zero=zero;self.binary_id=binary_id
    @property
    def capabilities(self):return {ForwardOutput.PRESSURE,ForwardOutput.TL}
    def run(self,scene,request):
        type(self).calls+=1
        value=0j if self.zero else 1+1j*self.controls.step**2
        pressure=np.full((len(scene.source.depths),len(scene.run_grid.depths_m),len(scene.run_grid.ranges_m)),value,complex)
        return ForwardResult(self.model_id,scene.frequency_hz,np.asarray(scene.source.depths),np.asarray(scene.run_grid.depths_m),
            np.asarray(scene.run_grid.ranges_m)+self.shift,pressure=pressure,
            transmission_loss_db=-20*np.log10(np.maximum(abs(pressure),1e-15)),
            provenance={'binary':{'path':'test-only','sha256':self.binary_id}})


SCENE=ForwardScenario.from_simulation_config(small_config())
AXIS=RefinementAxis(('controls','step'))
CRITERIA=(FieldTolerance(ForwardOutput.PRESSURE,0.02),)


def test_two_final_comparisons_and_against_finest_are_distinct():
    r=run_refinement_study(SCENE,[ExampleModel(1.),ExampleModel(.1),ExampleModel(.01),ExampleModel(.001)],AXIS,CRITERIA)
    assert r.sampled_stable and not r.adjacent[0].within_tolerances
    assert r.against_finest[0].errors[0]>.9
    assert len(r.results)==4 and r.retained_field_bytes>0
    assert r.control_values==(1.,.1,.01,.001)


def test_one_small_final_change_does_not_certify_stability():
    r=run_refinement_study(SCENE,[ExampleModel(1.),ExampleModel(.1),ExampleModel(.01)],AXIS,CRITERIA)
    assert r.adjacent[-1].within_tolerances and not r.sampled_stable


@pytest.mark.parametrize('kind',['same_axis','other_control','level_limit','retention_budget'])
def test_admission_rejects_uncontrolled_or_oversized_studies_before_execution(kind):
    models=[ExampleModel(1.),ExampleModel(.1),ExampleModel(.01)];options={}
    if kind=='same_axis':models[-1]=ExampleModel(.1)
    elif kind=='other_control':models[-1]=ExampleModel(.01,other=2.)
    elif kind=='level_limit':options['max_levels']=2
    else:options['max_retained_mib']=1e-8
    calls=ExampleModel.calls
    with pytest.raises((ValueError,MemoryError)):run_refinement_study(SCENE,models,AXIS,CRITERIA,**options)
    assert ExampleModel.calls==calls


def test_result_coordinate_change_cannot_hide_in_small_field_error():
    with pytest.raises(ValueError,match='coordinates'):
        run_refinement_study(SCENE,[ExampleModel(1.),ExampleModel(.1),ExampleModel(.01,coordinate_shift=.001)],AXIS,CRITERIA)


def test_changed_external_implementation_cannot_count_as_parameter_refinement():
    with pytest.raises(ValueError,match='external binary changed'):
        run_refinement_study(SCENE,[ExampleModel(1.),ExampleModel(.1,binary_id='changed'),ExampleModel(.01)],AXIS,CRITERIA)


def test_relative_error_preserves_phase_and_handles_zero_or_huge_fields():
    r=run_refinement_study(SCENE,[ExampleModel(1.),ExampleModel(.1),ExampleModel(.01)],AXIS,CRITERIA)
    coarse,fine=deepcopy(r.results[0]),deepcopy(r.results[-1])
    coarse.pressure[:]=1e300;fine.pressure[:]=-1e300
    d=field_difference(coarse,fine,CRITERIA);assert d.errors[0]==2. and not d.within_tolerances
    fine.pressure[:]=0.;assert np.isinf(field_difference(coarse,fine,CRITERIA).errors[0])
    coarse.pressure[:]=0.;assert field_difference(coarse,fine,CRITERIA).errors[0]==0.


def test_db_metrics_are_absolute_and_all_cells_count():
    with pytest.raises(ValueError,match='absolute dB'):FieldTolerance(ForwardOutput.TL,.1)
    r=run_refinement_study(SCENE,[ExampleModel(1.),ExampleModel(.1),ExampleModel(.01)],AXIS,
        (FieldTolerance(ForwardOutput.TL,.001,'max_absolute'),))
    assert not r.sampled_stable


def test_actual_closed_kraken_uses_increasing_mesh_axis_without_ray_specific_logic():
    from pyacoustics.models import create_forward_model
    from tests.unit.test_kraken_closed_spectrum import closed_config
    scene=ForwardScenario.from_simulation_config(closed_config(points=128,count=32))
    models=[create_forward_model('kraken',solver=closed_config(points=n,count=32).solver) for n in (128,256,512)]
    result=run_refinement_study(scene,models,RefinementAxis(('_solver','n_mesh_points'),'increase'),
        (FieldTolerance(ForwardOutput.PRESSURE,1e-3),))
    assert result.control_values==(128.,256.,512.) and len(result.results)==3
    assert all(np.isfinite(d.errors[0]) for d in result.adjacent)
    assert result.adjacent[-1].errors[0]<result.adjacent[0].errors[0]
