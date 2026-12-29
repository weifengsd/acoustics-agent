from copy import deepcopy

import numpy as np
import pytest

from pyacoustics.solvers.kraken import PyKraken
from pyacoustics.solvers.kraken.field import sample_field_modes, compute_field
from pyacoustics.solvers.external_io import read_at_mod_profiles, read_at_mod_metadata, write_at_mod
from tools.audit_kraken_complex_norm import scenario


def result(config=None):
    config = scenario() if config is None else config
    config.solver.n_mesh_points = 100
    config.solver.mesh_multiplier = [1, 2]
    return PyKraken(config).run_normal_modes()


def test_at_export_conjugates_phasors_and_boundary_speeds_without_mutating_result(tmp_path):
    raw = result()
    original = deepcopy(raw)
    path = tmp_path / "case.mod"
    PyKraken.write_modes(raw, path)
    stored = read_at_mod_profiles(path)[0][0]
    np.testing.assert_array_equal(stored.modes, raw["modes"].conj().astype(np.complex64))
    np.testing.assert_array_equal(stored.wavenumbers_1pm, raw["wavenumbers"].conj().astype(np.complex64))
    assert stored.model_family == "KRAKENC"
    assert stored.bottom_halfspace["c_p"].imag > 0
    np.testing.assert_allclose(stored.bottom_halfspace["c_p"], raw["mode_metadata"]["bottom"]["c_p"].conjugate(), rtol=1e-6)
    for key in ["modes", "wavenumbers", "complex_roots", "tl_grid"]:
        np.testing.assert_array_equal(raw[key], original[key])
    assert raw["mode_metadata"] == original["mode_metadata"]


def test_legacy_native_export_is_explicit_and_does_not_revert_frequency_format(tmp_path):
    raw = result()
    path = tmp_path / "legacy.mod"
    PyKraken.write_modes(raw, path, phase_convention="legacy-native")
    stored = read_at_mod_profiles(path)[0][0]
    np.testing.assert_array_equal(stored.modes, raw["modes"].astype(np.complex64))
    np.testing.assert_array_equal(stored.wavenumbers_1pm, raw["wavenumbers"].astype(np.complex64))
    assert read_at_mod_metadata(path)["frequency_encoding"] == "float64"
    assert stored.bottom_halfspace["c_p"].imag < 0


def test_broadband_each_frequency_has_its_own_halfspaces(tmp_path):
    config = scenario()
    config.environment.attenuation_units = "M"
    config.solver.n_mesh_points = 100
    config.solver.mesh_multiplier = [1, 2]
    config.solver.frequencies_hz = [80., 120., 200.]
    raw = PyKraken(config).run_normal_modes_broadband()
    path = tmp_path / "broad.mod"
    PyKraken.write_modes(raw, path)
    stored = read_at_mod_profiles(path)[0]
    assert len({item.bottom_halfspace["c_p"].imag for item in stored}) == 3
    for item, frame in zip(stored, raw["frequency_results"]):
        np.testing.assert_allclose(item.bottom_halfspace["c_p"], frame["mode_metadata"]["bottom"]["c_p"].conjugate(), rtol=1e-6)


@pytest.mark.parametrize("option", ["RA", "RC"])
def test_multifrequency_profile_export_preserves_every_profile_and_frequency(tmp_path, option):
    config = scenario()
    config.solver.n_mesh_points = 100
    config.solver.mesh_multiplier = [1, 2]
    config.solver.field_option = option
    config.solver.frequencies_hz = [80., 120.]
    config.solver.field_profile_ranges_km = [0., 1.]
    second = deepcopy(config.environment)
    for point in second.ssp.data:
        point.c += 5.
    config.solver.field_profile_environments = [deepcopy(config.environment), second]
    raw = PyKraken(config).run_normal_modes_broadband()
    before = deepcopy(raw)
    path = tmp_path / "profiles.mod"
    PyKraken.write_modes(raw, path)
    profiles = read_at_mod_profiles(path)
    assert len(profiles) == 2
    assert [[item.frequency_hz for item in p] for p in profiles] == [[80., 120.], [80., 120.]]
    key = "adiabatic_profile_results" if option == "RA" else "coupled_profile_results"
    for p_index, profile in enumerate(profiles):
        for f_index, stored in enumerate(profile):
            frame = raw["frequency_results"][f_index][key][p_index]
            np.testing.assert_array_equal(stored.wavenumbers_1pm, frame["wavenumbers"].conj().astype(np.complex64))
            assert stored.z_bins_m.size == (401 if option == "RC" else 201)
            np.testing.assert_array_equal(frame["modes"], before["frequency_results"][f_index][key][p_index]["modes"])


def test_invalid_later_frequency_preserves_existing_destination(tmp_path):
    raw = result()
    bad = deepcopy(raw)
    bad["z_bins_mod"] = bad["z_bins_mod"][1:]
    bad["modes"] = bad["modes"][:, 1:]
    raw["frequency_results"] = [deepcopy(raw), bad]
    raw["frequencies_hz"] = [100., 100.]
    path = tmp_path / "existing.mod"
    path.write_bytes(b"existing content")
    with pytest.raises(ValueError, match="identical depth"):
        PyKraken.write_modes(raw, path)
    assert path.read_bytes() == b"existing content"


def test_real_radiating_modes_use_kraken_tail_rules_in_title(tmp_path):
    config = scenario(0., 0.)
    config.solver.phase_speed_limits = (1500., 2200.)
    raw = result(config)
    assert not np.iscomplexobj(raw["modes"]) and np.any(raw["wavenumbers"].imag > 0)
    path = tmp_path / "real.mod"
    PyKraken.write_modes(raw, path, title="KRAKENC user caption")
    assert read_at_mod_profiles(path)[0][0].model_family == "KRAKEN"


def test_acoustic_tail_matches_analytic_exponential_for_source_and_receivers():
    raw = result()
    samples = np.array([50., 100., 105., 120.])
    values = sample_field_modes(raw["modes"], raw["z_bins_mod"], raw["wavenumbers"], samples,
                                mode_metadata=raw["mode_metadata"])
    from pyacoustics.solvers.kraken.core import pekeris_root
    cp = raw["mode_metadata"]["bottom"]["c_p"]
    gamma = np.array([pekeris_root(k*k-(2*np.pi*100/cp)**2) for k in raw["wavenumbers"]])
    expected = raw["modes"][:, -1, None]*np.exp(-gamma[:, None]*np.array([0., 5., 20.]))
    np.testing.assert_allclose(values[:, 1:], expected, rtol=1e-14)
    pressure = compute_field(raw["modes"], raw["complex_roots"], raw["z_bins_mod"], np.array([100.]),
                             120., np.array([50.]), return_pressure=True, mode_metadata=raw["mode_metadata"])
    assert np.isfinite(pressure).all()


def test_outside_water_without_metadata_does_not_clamp_endpoint_values():
    with pytest.raises(ValueError, match="mode_metadata"):
        sample_field_modes(np.ones((1, 3)), [0., 50., 100.], [.4], [120.])


@pytest.mark.parametrize("boundary", [{"bc": "R"}, {"bc": "A", "c_p": 1800., "c_s": 500.}])
def test_unimplemented_outside_hard_or_elastic_medium_is_rejected(boundary):
    with pytest.raises(NotImplementedError, match="acoustic halfspace"):
        sample_field_modes(np.ones((1, 3)), [0., 50., 100.], [.4], [120.],
                           mode_metadata={"frequency": 100., "bottom": boundary})


def test_zero_mode_frequency_blocks_do_not_corrupt_later_frequencies(tmp_path):
    path = tmp_path / "zero.mod"
    write_at_mod(path, [np.zeros((0, 3)), np.ones((1, 3)), np.zeros((0, 3))], [0., 50., 100.],
                 wavenumbers=[np.array([]), np.array([.4]), np.array([])], metadata={"freq_vec": [80., 120., 200.]})
    profiles = read_at_mod_profiles(path)
    assert [len(item.wavenumbers_1pm) for item in profiles[0]] == [0, 1, 0]
    assert [item.frequency_hz for item in profiles[0]] == [80., 120., 200.]


def test_profile_complex_pressure_matches_its_tl_and_incoherent_is_rejected():
    from pyacoustics.solvers.kraken.field import compute_adiabatic_field, compute_coupled_field
    waves = np.array([[.4+.001j], [.4+.001j]])
    ranges = np.array([100., 1000.])
    depths = np.array([0., 50., 100.])
    receiver_modes = np.ones((2, 1, 1), dtype=complex)
    args = (waves, np.ones(1), receiver_modes, np.array([0., 1000.]), ranges)
    pressure = compute_adiabatic_field(*args, return_pressure=True)
    np.testing.assert_allclose(compute_adiabatic_field(*args), -20*np.log10(np.maximum(abs(pressure), 1e-20)))
    with pytest.raises(ValueError, match="no complex pressure"):
        compute_adiabatic_field(*args, field_option="RA I", return_pressure=True)
    coupled_args = (waves, [np.ones((1, 3)), np.ones((1, 3))], [depths, depths],
                    [np.ones(3), np.ones(3)], np.ones(1), np.array([0., 1000.]), ranges, np.array([50.]))
    pressure = compute_coupled_field(*coupled_args, return_pressure=True)
    np.testing.assert_allclose(compute_coupled_field(*coupled_args), -20*np.log10(np.maximum(abs(pressure), 1e-20)))
