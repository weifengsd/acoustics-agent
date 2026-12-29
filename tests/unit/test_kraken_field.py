from copy import deepcopy

import numpy as np
import pytest

from pyacoustics.benchmarks.at_presets import _rigid_pekeris_kraken_config
from pyacoustics.solvers.kraken import PyKraken, _field_axis_values
from pyacoustics.solvers.kraken.field import (
    align_adiabatic_mode_phases,
    compute_adiabatic_field,
    compute_coupled_field,
    compute_field,
)

def test_compute_field_shapes_and_values():
    M = 2
    N = 100
    R = 50
    Z = 20
    
    modes = np.random.rand(M, N)
    roots = np.array([0.1, 0.05])
    z_arr = np.linspace(0, 100, N)
    r_arr = np.linspace(10, 1000, R)
    z_s = 50.0
    z_r_arr = np.linspace(10, 90, Z)
    
    TL = compute_field(modes, roots, z_arr, r_arr, z_s, z_r_arr)
    
    assert TL.shape == (Z, R)
    # TL should generally be positive for standard scaling
    assert np.all(TL > -50.0) 
    
    # At r=0, we forced a small value, but let's test r=0 behavior
    r_arr_zero = np.array([0.0, 10.0])
    TL_zero = compute_field(modes, roots, z_arr, r_arr_zero, z_s, z_r_arr)
    assert not np.any(np.isnan(TL_zero))
    assert not np.any(np.isinf(TL_zero))


def test_compute_field_ignores_source_density_for_at_evaluate_mod_scaling():
    modes = np.ones((1, 8), dtype=np.float64)
    roots = np.array([0.1])
    z_arr = np.linspace(0, 70, 8)
    r_arr = np.array([100.0])
    z_r_arr = np.array([30.0])

    tl_rho1 = compute_field(modes, roots, z_arr, r_arr, 20.0, z_r_arr, rho_s=1.0)
    tl_rho2 = compute_field(modes, roots, z_arr, r_arr, 20.0, z_r_arr, rho_s=2.0)

    np.testing.assert_allclose(tl_rho2, tl_rho1)


def test_compute_field_supports_incoherent_mode_addition():
    modes = np.ones((2, 8), dtype=np.float64)
    roots = np.array([0.1, 0.1])
    z_arr = np.linspace(0.0, 70.0, 8)
    r_arr = np.array([100.0])
    z_r_arr = np.array([30.0])

    coherent = compute_field(modes, roots, z_arr, r_arr, 20.0, z_r_arr, field_option="RA C")
    incoherent = compute_field(modes, roots, z_arr, r_arr, 20.0, z_r_arr, field_option="RA I")

    np.testing.assert_allclose(incoherent - coherent, 10.0 * np.log10(2.0))


def test_compute_field_applies_at_source_beam_pattern_amplitude():
    args = (
        np.ones((1, 4)),
        np.array([0.1]),
        np.linspace(0.0, 30.0, 4),
        np.array([100.0]),
        10.0,
        np.array([20.0]),
    )
    baseline = compute_field(*args, field_option="RA")
    patterned = compute_field(
        *args,
        field_option="RA* ",
        source_beam_pattern=[(-90.0, -20.0), (90.0, -20.0)],
        frequency_hz=50.0,
        source_sound_speed_mps=1500.0,
    )

    np.testing.assert_allclose(patterned - baseline, 20.0)


def test_compute_field_requires_pattern_for_at_source_beam_option():
    with pytest.raises(ValueError, match="requires SourceModel.beam_pattern"):
        compute_field(
            np.ones((1, 4)),
            np.array([0.1]),
            np.linspace(0.0, 30.0, 4),
            np.array([100.0]),
            10.0,
            np.array([20.0]),
            field_option="RA* ",
        )


def test_compute_adiabatic_field_matches_range_independent_field_for_equal_profiles():
    modes = np.array([[1.0, 1.0, 1.0]], dtype=np.float64)
    roots = np.array([0.1**2], dtype=np.float64)
    ranges = np.array([100.0, 1000.0, 5000.0, 10000.0])
    reference = compute_field(
        modes,
        roots,
        np.array([0.0, 50.0, 100.0]),
        ranges,
        50.0,
        np.array([50.0]),
        field_option="RA",
    )
    adiabatic = compute_adiabatic_field(
        np.array([[0.1], [0.1]], dtype=np.complex128),
        np.array([1.0], dtype=np.complex128),
        np.ones((2, 1, 1), dtype=np.complex128),
        np.array([0.0, 5000.0]),
        ranges,
        field_option="RA",
    )

    np.testing.assert_allclose(adiabatic, reference, atol=1.0e-10)


def test_align_adiabatic_mode_phases_removes_independent_sign_flips():
    depths = np.array([0.0, 50.0, 100.0])
    first = np.array([[1.0, 2.0, 1.0], [1.0, 0.0, -1.0]], dtype=np.complex128)
    second = np.array([[1.0, 2.0, 1.0], [-1.0, 0.0, 1.0]], dtype=np.complex128)

    aligned, factors = align_adiabatic_mode_phases([first, second], [depths, depths])

    np.testing.assert_allclose(aligned[0], first)
    np.testing.assert_allclose(aligned[1], first)
    np.testing.assert_allclose(factors[0], [1.0, 1.0])
    np.testing.assert_allclose(factors[1], [1.0, -1.0])


def test_pykraken_enables_configured_source_beam_pattern_with_default_field_option():
    config = _rigid_pekeris_kraken_config()
    config.geometry.source.beam_pattern = [(-90.0, -3.0), (90.0, -3.0)]
    config.solver.field_option = "RA"

    result = PyKraken(config).run_normal_modes()

    assert np.isfinite(result["tl_grid"]).all()


def test_pykraken_requires_profile_environments_for_adiabatic_field():
    config = _rigid_pekeris_kraken_config()
    config.solver.field_option = "RA"
    config.solver.field_profile_ranges_km = [0.0, 10.0]

    with pytest.raises(ValueError, match="field_profile_environments"):
        PyKraken(config).run_normal_modes()


def test_pykraken_adiabatic_field_matches_range_independent_result_for_equal_profiles():
    config = _rigid_pekeris_kraken_config()
    config.solver.n_mesh_points = 300
    baseline = PyKraken(deepcopy(config)).run_normal_modes()

    config.solver.field_option = "RA"
    config.solver.field_profile_ranges_km = [0.0, 5.0]
    config.solver.field_profile_environments = [
        deepcopy(config.environment),
        deepcopy(config.environment),
    ]
    adiabatic = PyKraken(config).run_normal_modes()

    assert adiabatic["adiabatic_profile_ranges_m"].tolist() == [0.0, 5000.0]
    assert len(adiabatic["adiabatic_profile_results"]) == 2
    np.testing.assert_allclose(adiabatic["tl_grid"], baseline["tl_grid"], atol=1.0e-8)


def test_compute_coupled_field_preserves_a_range_independent_profile():
    depths = np.array([0.0, 50.0, 100.0])
    modes = np.array(
        [[0.1, 0.1, 0.1], [1.0 / np.sqrt(50.0), 0.0, -1.0 / np.sqrt(50.0)]],
        dtype=np.complex128,
    )
    wavenumbers = np.array([1.0, 0.8], dtype=np.complex128)
    ranges = np.array([100.0, 200.0, 500.0])
    receiver_depths = np.array([25.0, 75.0])
    baseline = compute_field(modes, wavenumbers**2, depths, ranges, 50.0, receiver_depths, field_option="RC")
    coupled = compute_coupled_field(
        [wavenumbers, wavenumbers],
        [modes, modes],
        [depths, depths],
        [np.ones_like(depths), np.ones_like(depths)],
        np.array([np.interp(50.0, depths, mode) for mode in modes], dtype=np.complex128),
        np.array([0.0, 0.25]),
        ranges,
        receiver_depths,
        field_option="RC",
    )

    np.testing.assert_allclose(coupled, baseline, atol=1.0e-10)


def test_pykraken_coupled_field_matches_range_independent_result_for_equal_profiles():
    config = _rigid_pekeris_kraken_config()
    config.solver.field_option = "RC"
    config.solver.field_profile_ranges_km = [0.0, 10.0]
    config.solver.field_profile_environments = [
        deepcopy(config.environment),
        deepcopy(config.environment),
    ]

    baseline = PyKraken(_rigid_pekeris_kraken_config()).run_normal_modes()
    coupled = PyKraken(config).run_normal_modes()

    assert coupled["coupled_profile_ranges_m"].tolist() == [0.0, 10000.0]
    assert len(coupled["coupled_profile_results"]) == 2
    np.testing.assert_allclose(coupled["tl_grid"], baseline["tl_grid"], atol=1.0e-8)


def test_pykraken_coupled_field_supports_different_acoustic_halfspace_boundaries():
    config = _rigid_pekeris_kraken_config()
    config.solver.field_option = "RC"
    config.solver.field_profile_ranges_km = [0.0, 10.0]
    config.environment.bottom.type = "acousto-elastic"
    config.environment.bottom.c_p = 1700.0
    config.environment.bottom.density = 1.5
    deeper_profile = deepcopy(config.environment)
    deeper_profile.bottom.depth = 120.0
    deeper_profile.ssp.data[-1].depth = 120.0
    config.solver.field_profile_environments = [deepcopy(config.environment), deeper_profile]

    result = PyKraken(config).run_normal_modes()

    assert np.isfinite(result["tl_grid"]).all()
    assert [profile["z_bins_mod"][-1] for profile in result["coupled_profile_results"]] == [100.0, 120.0]


def test_pykraken_coupled_field_supports_different_acoustic_surface_halfspaces():
    config = _rigid_pekeris_kraken_config()
    config.solver.field_option = "RC"
    config.solver.field_profile_ranges_km = [0.0, 10.0]
    config.environment.surface = type(config.environment.surface)(
        type="acousto-elastic", depth=0.0, c_p=2000.0, density=1.2
    )
    second_profile = deepcopy(config.environment)
    second_profile.surface.c_p = 2100.0
    config.solver.field_profile_environments = [deepcopy(config.environment), second_profile]

    result = PyKraken(config).run_normal_modes()

    assert np.isfinite(result["tl_grid"]).all()
    assert [profile["mode_metadata"]["top"]["bc"] for profile in result["coupled_profile_results"]] == ["A", "A"]
    assert [profile["mode_metadata"]["top"]["c_p"].real for profile in result["coupled_profile_results"]] == [2000.0, 2100.0]


def test_pykraken_rejects_unimplemented_elastic_surface_halfspace():
    config = _rigid_pekeris_kraken_config()
    config.environment.surface = type(config.environment.surface)(
        type="acousto-elastic", depth=0.0, c_p=1800.0, c_s=600.0, density=1.8
    )

    with pytest.raises(NotImplementedError, match="external AT krakenc adapter"):
        PyKraken(config).run_normal_modes()


def test_pykraken_rejects_field3d_mesh_on_native_path():
    config = _rigid_pekeris_kraken_config()
    config.solver.field_node_x_km = [0.0, 10.0]

    with pytest.raises(NotImplementedError, match="external AT adapter"):
        PyKraken(config).run_normal_modes()


def test_field_axis_values_match_at_endpoint_grid_semantics():
    np.testing.assert_allclose(_field_axis_values([42.0]), [42.0])

    expanded = _field_axis_values([10.0, 20.0], interpolated_count=5)
    np.testing.assert_allclose(expanded, [10.0, 12.5, 15.0, 17.5, 20.0])

    explicit = _field_axis_values([10.0, 20.0, 40.0])
    np.testing.assert_allclose(explicit, [10.0, 20.0, 40.0])

    range_axis = _field_axis_values([0.0, 10.0], start_floor=1.0, interpolated_count=4)
    np.testing.assert_allclose(range_axis, [1.0, 4.0, 7.0, 10.0])


def test_pykraken_max_modes_limits_field_synthesis_without_truncating_diagnostics():
    base_config = _rigid_pekeris_kraken_config()
    full_result = PyKraken(deepcopy(base_config)).run_normal_modes()

    truncated_config = deepcopy(base_config)
    truncated_config.solver.max_modes = 3
    truncated_result = PyKraken(truncated_config).run_normal_modes()

    assert len(full_result["roots"]) == len(truncated_result["roots"]) == 6
    assert full_result["tl_grid"].shape == truncated_result["tl_grid"].shape
    assert np.max(np.abs(full_result["tl_grid"] - truncated_result["tl_grid"])) > 1.0


def test_pykraken_field_synthesis_keeps_multi_source_depth_axis():
    config = _rigid_pekeris_kraken_config()
    config.geometry.source.depths = [40.0, 60.0]

    result = PyKraken(config).run_normal_modes()

    assert result["tl_grid"].shape == (2, len(result["z_bins"]), len(result["r_bins"]))
    assert np.isfinite(result["tl_grid"]).all()
    assert not np.allclose(result["tl_grid"][0], result["tl_grid"][1])
