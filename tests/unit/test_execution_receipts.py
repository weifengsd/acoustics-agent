"""Execution identity is distinct from physical accuracy and output content."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pytest

from pyacoustics.execution import identity_digest, receipt_matches
from pyacoustics.forward import ForwardModel, ForwardResult, ForwardScenario, ForwardRequest, ForwardOutput
from pyacoustics.forward3d import NativeBellhop3DForwardModel
from tests.unit.test_forward3d import small_config


def test_structural_hash_preserves_nesting_dtype_shape_and_order():
    assert identity_digest({'a': {'b': 1}, 'c': 2}) != identity_digest({'a': {'b': 1, 'c': 2}})
    assert identity_digest({'a': 1, 'b': 2}) == identity_digest({'b': 2, 'a': 1})
    assert identity_digest([1., 2.]) != identity_digest([2., 1.])
    assert identity_digest(np.array([1., 2.], dtype='f4')) != identity_digest(np.array([1., 2.], dtype='f8'))
    assert identity_digest(np.array([[1., 2.]])) != identity_digest(np.array([1., 2.]))
    assert identity_digest(np.arange(12.).reshape(3, 4).T) == identity_digest(np.ascontiguousarray(np.arange(12.).reshape(3, 4).T))
    assert identity_digest(np.array([1.+2j])) != identity_digest(np.array([1.+3j]))
    assert identity_digest(np.empty((0, 2))) == identity_digest(np.empty((0, 2)))


def test_native_receipt_is_stable_and_tracks_input_controls_and_requests():
    c = small_config(); scene = ForwardScenario.from_simulation_config(c)
    a = NativeBellhop3DForwardModel(c.solver).run(scene, ForwardRequest.coherent_field())
    b = NativeBellhop3DForwardModel(c.solver).run(scene, ForwardRequest.coherent_field())
    first, second = a.provenance['execution_receipt'], b.provenance['execution_receipt']
    assert receipt_matches(first, second, require_identical_output=True)
    assert first['automatic_cache_admission'] is False
    assert 'solvers/bellhop3d/contacts.py' in first['implementation']['files']
    json.dumps(first)
    c.solver.step_size /= 2
    changed = NativeBellhop3DForwardModel(c.solver).run(scene, ForwardRequest.coherent_field()).provenance['execution_receipt']
    assert first['controls_sha256'] != changed['controls_sha256'] and not receipt_matches(first, changed)
    c = small_config(); c.frequency = 201.
    changed = NativeBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), ForwardRequest.coherent_field()).provenance['execution_receipt']
    assert first['input_sha256'] != changed['input_sha256']
    subset = NativeBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), ForwardRequest(frozenset({ForwardOutput.TL}))).provenance['execution_receipt']
    assert subset['execution_sha256'] != changed['execution_sha256']


class ReceiptModel(ForwardModel):
    model_id = 'test-receipt'
    controls = {'gain': 1.}
    _capabilities = frozenset({ForwardOutput.PRESSURE})
    @property
    def capabilities(self): return self._capabilities
    def run(self, scenario, request):
        return ForwardResult(self.model_id, scenario.frequency_hz, np.array(scenario.source.depths), np.array(scenario.run_grid.depths_m), np.array(scenario.run_grid.ranges_m),
            pressure=np.ones((1, len(scenario.run_grid.depths_m), len(scenario.run_grid.ranges_m)), complex)*self.controls['gain'])


@pytest.mark.parametrize('target', ['sources', 'input', 'controls'])
def test_changed_execution_context_is_not_published(target, monkeypatch):
    import pyacoustics.execution as execution
    c = small_config(); scene = ForwardScenario.from_simulation_config(c); model = ReceiptModel()
    source = execution.source_identity; digest = execution.identity_digest
    if target == 'sources':
        calls = 0
        def changed():
            nonlocal calls
            calls += 1
            value = source()
            if calls > 1: value['sha256'] = 'changed'
            return value
        monkeypatch.setattr(execution, 'source_identity', changed)
    else:
        original = ReceiptModel.run.__wrapped__
        def mutation(self, s, r):
            result = original(self, s, r)
            if target == 'input': s.source.depths[0] += 1.
            else: self.controls = {'gain': 2.}
            return result
        from pyacoustics.execution import record_execution
        monkeypatch.setattr(ReceiptModel, 'run', record_execution(mutation))
    with pytest.raises(RuntimeError, match='changed during execution'):
        model.run(scene, ForwardRequest(frozenset({ForwardOutput.PRESSURE})))


def test_extension_receipts_do_not_claim_package_coverage():
    c = small_config(); receipt = ReceiptModel().run(ForwardScenario.from_simulation_config(c), ForwardRequest(frozenset({ForwardOutput.PRESSURE}))).provenance['execution_receipt']
    assert not receipt['coverage_complete'] and not receipt_matches(receipt, receipt)


def test_long_double_values_do_not_collapse_to_float64_or_hash_padding():
    if np.dtype(np.longdouble).itemsize <= 8: pytest.skip('No extended precision on this platform')
    a = np.longdouble('1.000000000000000001'); b = np.longdouble('1.')
    assert identity_digest(a) != identity_digest(b)
    assert identity_digest(np.array([a])) == identity_digest(np.array([a]).copy())
    assert identity_digest(np.array([a])) != identity_digest(np.array([b]))


def test_receipt_detects_output_and_observable_metadata_edits():
    from pyacoustics.execution import verify_result_receipt
    c = small_config(); r = NativeBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), ForwardRequest.coherent_field())
    assert verify_result_receipt(r)
    changed = replace(r, pressure=r.pressure.copy()); changed.pressure.flat[0] *= 2.
    assert not verify_result_receipt(changed)
    changed = replace(r, diagnostics={**r.diagnostics, 'pressure_reference': 'different reference'})
    assert not verify_result_receipt(changed)


def test_at_receipt_is_stable_despite_different_log_bytes(monkeypatch):
    import os
    from pyacoustics.forward_at_bellhop3d import ATBellhop3DForwardModel
    path = os.environ.get('AT_BIN_PATH')
    if not path or not (Path(path)/'bellhop3d.exe').exists(): pytest.skip('AT Bellhop3D required')
    c = small_config(); scene = ForwardScenario.from_simulation_config(c)
    model = ATBellhop3DForwardModel(c.solver, at_bin_path=path)
    first = model.run(scene, ForwardRequest.coherent_field()).provenance['execution_receipt']
    second = model.run(scene, ForwardRequest.coherent_field()).provenance['execution_receipt']
    assert receipt_matches(first, second, require_identical_output=True)


def test_receipt_integrity_includes_declared_execution_and_validates_requested_outputs():
    from pyacoustics.execution import verify_result_receipt, record_execution
    c = small_config(); r = NativeBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), ForwardRequest.coherent_field())
    changed = replace(r, provenance={**r.provenance, 'controls': {**r.provenance['controls'], 'step_size': .123}})
    assert not verify_result_receipt(changed)
    model = ReceiptModel()
    with pytest.raises(Exception, match='did not deliver'):
        model.run(ForwardScenario.from_simulation_config(c), ForwardRequest(frozenset({ForwardOutput.TL})))


def test_at_kraken_fatal_error_is_reported_before_field(monkeypatch):
    import os
    from pyacoustics.benchmarks.ocean import ocean_case
    from pyacoustics.forward import RunGrid
    from pyacoustics.schema import ReceiverModel
    from pyacoustics.models import create_forward_model
    from pyacoustics.solvers.external import ExternalSolver
    path = os.environ.get('AT_BIN_PATH')
    if not path or not (Path(path)/'krakenc.exe').exists(): pytest.skip('AT KRAKENC required')
    original = ExternalSolver.run_command; calls = []
    def counted(self, args, **kwargs):
        calls.append(Path(args[0]).stem)
        return original(self, args, **kwargs)
    monkeypatch.setattr(ExternalSolver, 'run_command', counted)
    scene = replace(ocean_case('pekeris100'), receivers=ReceiverModel([500., 1000.], [50.]), run_grid=RunGrid((500.,1000.),(50.,)))
    with pytest.raises(RuntimeError, match='KRAKENC failed before Field') as error:
        create_forward_model('kraken', provider='at', at_bin_path=path, depth_step_m=2.).run(scene, ForwardRequest.coherent_field())
    assert 'Mesh is too coarse' in str(error.value)
    assert calls == ['krakenc']
