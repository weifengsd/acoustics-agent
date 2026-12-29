from copy import deepcopy
from pathlib import Path
import os

import numpy as np
import pytest

from pyacoustics.schema import BoundaryCondition
from pyacoustics.solvers.external import KrakenExternal
from pyacoustics.solvers.kraken import PyKraken
from pyacoustics.solvers.kraken.tl_parity import run_at_tl_grid
from tools.audit_kraken_complex_norm import scenario


def config(pattern=True, frequencies=True):
    value = scenario(0., 0.)
    value.environment.bottom = BoundaryCondition("rigid", depth=100.)
    value.geometry.source.depths = [20., 70.]
    value.geometry.receivers.ranges = [100., 500., 1000.]
    value.geometry.receivers.depths = [20., 50., 80.]
    value.geometry.source.beam_pattern = [(-90., -55.), (0., -25.), (10., 0.), (25., -20.), (90., -55.)] if pattern else None
    value.solver.n_mesh_points = 400
    value.solver.mesh_multiplier = [1, 2]
    value.solver.frequencies_hz = [80., 120.] if frequencies else None
    return value


def at_root():
    root = os.environ.get("AT_BIN_PATH")
    if root is None:
        pytest.skip("AT_BIN_PATH is required")
    root = Path(root)
    if not all(any((root/name).exists() for name in names)
               for names in [("kraken", "kraken.exe"), ("field", "field.exe")]):
        pytest.skip("AT Kraken/Field executables are unavailable")
    return root


@pytest.mark.parametrize("pattern", [False, True])
@pytest.mark.parametrize("frequencies", [False, True])
def test_external_full_frequency_source_pressure_axes_match_independent_runs(pattern, frequencies):
    value = config(pattern, frequencies)
    before = deepcopy(value)
    root = at_root()
    full = KrakenExternal(value, bin_path=root).run()
    axis = [100.] if not frequencies else [80., 120.]
    assert full["pressure_frequency_full"].shape == (len(axis), 2, 3, 3)
    assert full["tl_grids_by_frequency"].shape == (len(axis), 2, 3, 3)
    assert full["tl_grid"].shape == (2, 3, 3)
    assert full["pressure_axes"] == ("frequency", "source_depth", "receiver_depth", "range")
    assert full["phasor_convention"] == "exp(+i omega t)"
    for f_index, frequency in enumerate(axis):
        for s_index, depth in enumerate([20., 70.]):
            single = deepcopy(value)
            single.frequency = frequency
            single.solver.frequencies_hz = None
            single.geometry.source.depths = [depth]
            reference = KrakenExternal(single, bin_path=root).run()
            observed = full["pressure_frequency_full"][f_index, s_index]
            expected = reference["pressure_frequency_full"][0, 0]
            assert np.linalg.norm(observed-expected)/np.linalg.norm(expected) < 1e-6
    assert value == before


def test_source_pattern_parity_aggregates_pressure_and_tl_with_all_sources():
    value = config()
    root = at_root()
    output = run_at_tl_grid(value, np.asarray(value.geometry.receivers.ranges),
                            np.asarray(value.geometry.receivers.depths), at_bin_path=root)
    assert output.execution_strategy == "per-source-pattern-runs"
    assert len(output.source_runs) == 2
    assert all(r.execution_strategy == "per-frequency-pattern-runs" for r in output.source_runs)
    assert all(p.shape == (2, 3, 3) for p in output.pressure_by_frequency)
    native = PyKraken(value).run_normal_modes_broadband()
    np.testing.assert_allclose(np.asarray(output.tl_grids_by_frequency), native["tl_grid"], rtol=0, atol=.003)


def test_source_pattern_later_failure_does_not_publish_partial_result(monkeypatch):
    from pyacoustics.solvers.kraken import tl_parity
    value = config(frequencies=False)
    original = tl_parity.run_at_tl_grid
    visited = []
    def single(one, ranges, depths, **kwargs):
        source = one.geometry.source.depths[0]
        visited.append(source)
        if source == 70.:
            raise RuntimeError("second source failed")
        grid = np.ones((3, 3))
        return tl_parity.KrakenATTLResult(grid, ranges, depths, None, None, frequency_hz=100.,
                                         frequency_vector_hz=np.array([100.]), tl_grids_by_frequency=(grid,))
    monkeypatch.setattr(tl_parity, "run_at_tl_grid", single)
    with pytest.raises(RuntimeError, match="second source"):
        original(value, np.asarray(value.geometry.receivers.ranges), np.asarray(value.geometry.receivers.depths))
    assert visited == [20., 70.]
    assert value.geometry.source.depths == [20., 70.]


@pytest.mark.parametrize("angles,levels", [([-90., 0., 90.], [-40., 0., -40.]),
                                         ([10., 20., 30.], [-20., -20., -20.])])
def test_field_pattern_guard_preserves_all_queried_amplitudes(angles, levels):
    from pyacoustics.solvers.external_io import ATSourceBeamPattern, field_source_pattern_guard
    from pyacoustics.solvers.source_pattern import source_beam_pattern_amplitudes
    original = ATSourceBeamPattern(np.asarray(angles), np.asarray(levels))
    guarded = field_source_pattern_guard(original)
    samples = np.linspace(0., 90., 1001)
    np.testing.assert_allclose(source_beam_pattern_amplitudes(guarded, samples),
                               source_beam_pattern_amplitudes(original, samples), rtol=1e-13, atol=1e-15)
    assert guarded.angles_deg[0] <= 0 and (guarded.angles_deg.size == 2 or guarded.angles_deg[-2] >= 90)
    np.testing.assert_array_equal(original.angles_deg, angles)


def test_unrepresentable_negative_field_extrapolation_does_not_write_flp(tmp_path):
    from pyacoustics.solvers.external_io import generate_at_field_flp
    value = config()
    value.geometry.source.beam_pattern = [(10., 0.), (20., -20.)]
    path = tmp_path/"invalid.flp"
    with pytest.raises(ValueError, match="positive extrapolated"):
        generate_at_field_flp(value, path)
    assert not path.exists()


def test_external_timeout_stops_owned_child_and_reports_failure(tmp_path):
    import sys
    from pyacoustics.solvers.external import ExternalSolver
    runner = ExternalSolver(config(), timeout_s=.05)
    with pytest.raises(RuntimeError, match="exceeded timeout_s"):
        runner.run_command([sys.executable, "-c", "import time; time.sleep(10)"], cwd=str(tmp_path))


@pytest.mark.parametrize("timeout", [0., -1., np.nan, np.inf, True])
def test_invalid_external_timeout_is_rejected(timeout):
    from pyacoustics.solvers.external import ExternalSolver
    with pytest.raises(ValueError, match="timeout_s"):
        ExternalSolver(config(), timeout_s=timeout)


def test_incoherent_batches_do_not_advertise_a_complex_pressure():
    value = config()
    value.solver.field_option = "RA I"
    root = at_root()
    external = KrakenExternal(value, bin_path=root).run()
    assert external["pressure_frequency_full"] is None
    assert external["intensity_frequency_full"].shape == (2, 2, 3, 3)
    assert external["pressure_representation"] == "relative-modal-intensity"
    parity = run_at_tl_grid(value, np.asarray(value.geometry.receivers.ranges), np.asarray(value.geometry.receivers.depths), at_bin_path=root)
    assert parity.pressure_by_frequency == ()
    assert all(row.shape == (2, 3, 3) for row in parity.intensity_by_frequency)
