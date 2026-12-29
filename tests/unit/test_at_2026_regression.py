"""Numerical gates whose reference semantics changed in AT 2026."""
import os
import pytest


@pytest.mark.parametrize("name", [
    "munk-gaussian-beam-arrivals",
    "iso-direct-geometric-gaussian-tl",
    "iso-direct-geometric-gaussian-incoherent-tl",
    "iso-direct-geometric-gaussian-semicoherent-tl",
])
def test_gaussian_receiver_width_matches_at_2026(name):
    from pyacoustics.benchmarks.at_presets import canonical_bellhop_benchmark_cases, bellhop_thresholds_by_kind
    from pyacoustics.solvers.bellhop.benchmark_matrix import run_bellhop_benchmark_matrix
    root = os.environ.get("AT_INTEGRATION_ROOT")
    if not root:
        pytest.skip("AT_INTEGRATION_ROOT selects the AT 2026 reference")
    from pathlib import Path
    case = next(c for c in canonical_bellhop_benchmark_cases() if c.name == name)
    matrix = run_bellhop_benchmark_matrix((case,), at_bin_path=Path(root).resolve()/"bin",
                                         thresholds=bellhop_thresholds_by_kind())
    assert matrix.rows[0]["passed"], matrix.rows[0]["failures"]


def test_grain_size_reflection_at_nonreference_water_speed_matches_at():
    from copy import deepcopy
    from pathlib import Path
    from pyacoustics.benchmarks.at_presets import canonical_bellhop3d_benchmark_cases
    from pyacoustics.solvers.bellhop3d.tl_parity import run_at_tl_grid_3d, compute_native_tl_grid_3d, compare_tl_grids_3d
    root = os.environ.get("AT_INTEGRATION_ROOT")
    if not root:
        pytest.skip("AT_INTEGRATION_ROOT selects the AT 2026 reference")
    case = canonical_bellhop3d_benchmark_cases()[0]
    config = deepcopy(case.config)
    for layer in config.environment.ssp.data:
        layer.c = 1600.
    config.environment.bottom.type = "grain-size"
    config.environment.bottom.grain_size_phi = 3.
    config.solver.elevation_angles = (-40., 40.)
    config.solver.num_elevation_beams = 81
    reference = run_at_tl_grid_3d(config, case.theta_grid_deg, case.r_grid, case.z_grid, at_bin_path=Path(root).resolve()/"bin")
    native = compute_native_tl_grid_3d(config, case.theta_grid_deg, case.r_grid, case.z_grid)
    metrics = compare_tl_grids_3d(reference, native, active_tl_max_db=190.)
    assert metrics.sample_count == reference.size
    assert metrics.mae_db < 1e-4
