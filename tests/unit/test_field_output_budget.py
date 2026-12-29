"""Provider-neutral field admission and actual-byte verification."""
from copy import deepcopy
from dataclasses import replace
import numpy as np
import pytest

from pyacoustics.field_resources import FieldOutputControls,field_output_plan
from pyacoustics.forward import ForwardModel,ForwardResult,ForwardScenario,ForwardRequest,ForwardOutput,ForwardCapabilityError
from pyacoustics.models import create_forward_model
from pyacoustics.execution import verify_result_receipt
from tests.unit.test_forward_at import scene,at_bin
from tests.unit.test_forward3d import small_config


@pytest.mark.parametrize("value",[True,0.,-1.,np.nan,np.inf,"256"])
def test_invalid_byte_limits_are_not_coerced(value):
    with pytest.raises(ValueError):FieldOutputControls(max_output_mib=value)


@pytest.mark.parametrize("value",[True,0,-1,2.,"2"])
def test_invalid_cell_limits_are_not_coerced(value):
    with pytest.raises(ValueError):FieldOutputControls(max_field_cells=value)


def test_multifrequency_multisource_spatial_product_preserves_duplicates_and_uses_python_integer_counts():
    c=small_config();s=ForwardScenario.from_simulation_config(c)
    c.geometry.source.x=[10.,10.,-5.];c.geometry.source.y=[0.,5.]
    c.geometry.source.depths=[100.,120.];c.frequency=100.;c.solver.frequencies_hz=[100.,200.]
    c.geometry.receivers.bearings_deg=[0.,10.]
    s=ForwardScenario.from_simulation_config(c)
    plan=field_output_plan(s,ForwardRequest.coherent_field(),FieldOutputControls())
    expected=2*3*2*2*2*len(s.run_grid.depths_m)*len(s.run_grid.ranges_m)
    assert plan["field_cells"]==expected and plan["estimated_logical_bytes"]==expected*40
    assert isinstance(plan["field_cells"],int)
    no_fields=field_output_plan(s,ForwardRequest(frozenset({ForwardOutput.RAYS})),FieldOutputControls(1e-12,1))
    assert no_fields["field_cells"]==0 and no_fields["estimated_logical_bytes"]==0


@pytest.mark.parametrize("provider",["native","at"])
def test_budget_rejects_before_any_solver_execution(provider,monkeypatch):
    from pyacoustics.solvers.kraken import PyKraken,tl_parity
    def unexpected(*args,**kwargs):pytest.fail("solver ran before field admission")
    monkeypatch.setattr(PyKraken,"run_normal_modes",unexpected);monkeypatch.setattr(tl_parity,"run_at_tl_grid",unexpected)
    model=create_forward_model("kraken",provider=provider,field_output_controls=FieldOutputControls(1e-12))
    with pytest.raises(ForwardCapabilityError,match="FieldOutputControls.max_output_mib"):
        model.run(scene(),ForwardRequest.coherent_field())


def test_family_estimates_and_limit_changes_are_recorded_and_do_not_change_numeric_fields():
    s=scene();model=create_forward_model("kraken",depth_step_m=2.,max_modes=100)
    a=model.run(s,ForwardRequest.coherent_field())
    before=a.provenance["execution_receipt"]
    b=model.set_field_output_controls(FieldOutputControls(128.)).run(s,ForwardRequest.coherent_field())
    np.testing.assert_array_equal(a.pressure,b.pressure)
    detail=b.diagnostics["canonical_field_output"]
    assert detail["actual_logical_bytes"]==b.pressure.nbytes+b.transfer_function.nbytes+b.transmission_loss_db.nbytes
    assert detail["actual_logical_bytes"]==detail["plan"]["estimated_logical_bytes"]
    assert before["controls_sha256"]!=b.provenance["execution_receipt"]["controls_sha256"] and verify_result_receipt(b)
    cells=detail["actual_field_cells"]
    result=model.run(s,ForwardRequest(frozenset({ForwardOutput.TL})))
    assert result.diagnostics["canonical_field_output"]["plan"]["estimated_logical_bytes"]==cells*8
    edited=deepcopy(b);edited.diagnostics["canonical_field_output"]["actual_logical_bytes"]+=1
    assert not verify_result_receipt(edited)


class ActualBytesModel(ForwardModel):
    model_id="actual-field-test"
    @property
    def capabilities(self):return frozenset({ForwardOutput.PRESSURE})
    def run(self,s,request):
        # Unexpected extra delivery is still charged, even when request is P only.
        shape=(len(s.frequency_grid_hz),len(s.source.depths),len(s.run_grid.depths_m),len(s.run_grid.ranges_m))
        return ForwardResult(self.model_id,s.frequency_hz,np.array(s.source.depths),np.array(s.run_grid.depths_m),np.array(s.run_grid.ranges_m),
            frequencies_hz=np.array(s.frequency_grid_hz),field_axes=("frequency","source_depth","receiver_depth","range"),
            pressure=np.ones(shape,complex),transfer_function=np.ones(shape,complex))


def test_actual_extra_arrays_are_rejected_before_publication_even_if_plan_fits():
    s=scene();cells=2*2*2*2
    controls=FieldOutputControls(max_output_mib=cells*20/(1024**2))
    model=ActualBytesModel().set_field_output_controls(controls)
    plan=field_output_plan(s,ForwardRequest(frozenset({ForwardOutput.PRESSURE})),controls)
    assert plan["estimated_logical_bytes"]==cells*16
    with pytest.raises(ForwardCapabilityError,match="max_output_mib"):
        model.run(s,ForwardRequest(frozenset({ForwardOutput.PRESSURE})))


def test_modes_only_uses_its_separate_controls_and_invalid_policy_types_are_rejected():
    s=scene();model=create_forward_model("kraken",depth_step_m=2.,max_modes=100,field_output_controls=FieldOutputControls(1e-12,1))
    result=model.run(s,ForwardRequest(frozenset({ForwardOutput.MODES})))
    assert result.diagnostics["canonical_field_output"]["actual_logical_bytes"]==0
    with pytest.raises(TypeError):model.set_field_output_controls({"max_output_mib":128})
    with pytest.raises(TypeError):create_forward_model("kraken",field_output_controls=128)


def test_cell_limit_rejects_without_allocating_or_truncating_the_grid():
    s=scene();model=create_forward_model("kraken",field_output_controls=FieldOutputControls(max_field_cells=15))
    with pytest.raises(ForwardCapabilityError,match="max_field_cells"):
        model.run(s,ForwardRequest.coherent_field())
    assert s.run_grid.ranges_m==(500.,1000.)


def test_legacy_replay_budget_is_checked_before_predictor_initialization():
    from tests.unit.test_saga_forward import _Predictor,_execution,_scenario
    from pyacoustics.solvers.legacy.adapters import SAGALegacyForwardModel
    predictor=_Predictor();model=SAGALegacyForwardModel(predictor,[1.],_execution())
    s=model.bind_scenario(_scenario().environment)
    model.set_field_output_controls(FieldOutputControls(1e-12))
    with pytest.raises(ForwardCapabilityError,match="max_output_mib"):model.run(s,ForwardRequest.coherent_field())
    assert not predictor.initialized
