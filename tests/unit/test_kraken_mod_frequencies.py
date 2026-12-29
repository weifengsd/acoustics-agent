from copy import deepcopy
from pathlib import Path
import os
import struct

import numpy as np
import pytest

from pyacoustics.solvers.external_io import (
    _decode_at_mod_frequencies, generate_at_kraken_env, read_at_mod,
    read_at_mod_frequency_sets, read_at_mod_metadata, read_at_mod_profiles,
    read_at_mod_wavenumbers, write_at_mod,
)
from pyacoustics.solvers.kraken.tl_parity import (
    KrakenATModeData, _validate_at_frequency_identity, run_at_tl_grid,
)
from tools.audit_kraken_complex_norm import scenario


def write_fixture(path, frequencies):
    modes = [np.full((index + 1, 3), 1 + index, dtype=complex) for index in range(len(frequencies))]
    roots = [np.full(index + 1, .1 + index * .02, dtype=complex) for index in range(len(frequencies))]
    write_at_mod(path, modes, [0., 50., 100.], wavenumbers=roots, metadata={"freq_vec": frequencies})
    return modes, roots


def test_native_frequency_record_uses_at_doubles_without_float32_rounding(tmp_path):
    path = tmp_path / "case.mod"
    frequencies = [80.000000123456, 120.000000987654, 200.125000123456]
    write_fixture(path, frequencies)
    raw = path.read_bytes()
    record_size = struct.unpack("<i", raw[:4])[0] * 4
    np.testing.assert_array_equal(np.frombuffer(raw[3 * record_size:3 * record_size + 24], dtype="<f8"), frequencies)
    np.testing.assert_array_equal(read_at_mod_metadata(path)["freq_vec"], frequencies)
    assert read_at_mod_metadata(path)["frequency_encoding"] == "float64"
    assert [item.frequency_hz for item in read_at_mod_frequency_sets(path)] == frequencies


@pytest.mark.parametrize("frequencies", [[120.], [80., 120., 200.], [80.125, 120.375]])
def test_old_zero_padded_native_float32_files_remain_readable(tmp_path, frequencies):
    path = tmp_path / "legacy.mod"
    modes, roots = write_fixture(path, frequencies)
    raw = bytearray(path.read_bytes())
    size = struct.unpack("<i", raw[:4])[0] * 4
    payload = np.asarray(frequencies, dtype="<f4").tobytes()
    raw[3 * size:4 * size] = payload + bytes(size - len(payload))
    path.write_bytes(raw)
    parsed = read_at_mod_metadata(path)
    assert parsed["frequency_encoding"] == "legacy-float32"
    np.testing.assert_array_equal(parsed["freq_vec"], frequencies)
    for automatic, explicit in zip(read_at_mod_frequency_sets(path),
                                   read_at_mod_frequency_sets(path, frequency_precision="legacy-float32")):
        assert automatic.frequency_hz == explicit.frequency_hz
        np.testing.assert_array_equal(automatic.modes, explicit.modes)
    np.testing.assert_array_equal(read_at_mod(path)[0], modes[0])
    np.testing.assert_allclose(read_at_mod_wavenumbers(path), roots[0])


def test_fractional_standard_doubles_are_not_misidentified_as_legacy():
    for frequencies in [[50.123456789], [50.123456789, 25.87654321], [1e-9, 9e7]]:
        values, encoding = _decode_at_mod_frequencies(np.asarray(frequencies, dtype="<f8").tobytes(), len(frequencies))
        assert encoding == "float64"
        np.testing.assert_array_equal(values, frequencies)


def test_explicit_double_precision_is_available_for_ambiguous_subnormal_record():
    tiny = np.nextafter(0., 1.)
    values, encoding = _decode_at_mod_frequencies(struct.pack("<d", tiny), 1, "float64")
    assert encoding == "float64" and values[0] == tiny


@pytest.mark.parametrize("precision", ["auto", "float64", "legacy-float32"])
def test_nonfinite_frequency_record_rejects(precision):
    dtype = "<f4" if precision == "legacy-float32" else "<f8"
    with pytest.raises(ValueError, match="non-finite"):
        _decode_at_mod_frequencies(np.asarray([np.nan], dtype=dtype).tobytes(), 1, precision)


def test_truncated_frequency_record_does_not_cross_into_the_depth_record():
    with pytest.raises(ValueError, match="Truncated"):
        _decode_at_mod_frequencies(struct.pack("<d", 120.), 2, "float64")


def test_unknown_precision_is_rejected():
    with pytest.raises(ValueError, match="frequency_precision"):
        _decode_at_mod_frequencies(struct.pack("<d", 120.), 1, "guess")


def test_sequential_profiles_can_mix_old_and_standard_records(tmp_path):
    standard = tmp_path / "standard.mod"
    legacy = tmp_path / "legacy.mod"
    write_fixture(standard, [80., 120.])
    write_fixture(legacy, [80., 120.])
    raw = bytearray(legacy.read_bytes())
    size = struct.unpack("<i", raw[:4])[0] * 4
    payload = np.asarray([80., 120.], dtype="<f4").tobytes()
    raw[3 * size:4 * size] = payload + bytes(size - len(payload))
    combined = tmp_path / "profiles.mod"
    combined.write_bytes(standard.read_bytes() + raw)
    profiles = read_at_mod_profiles(combined)
    assert len(profiles) == 2
    assert [[item.frequency_hz for item in profile] for profile in profiles] == [[80., 120.], [80., 120.]]


def test_env_broadband_vector_preserves_double_precision(tmp_path):
    config = scenario()
    config.solver.frequencies_hz = [80.000000123456, 120.000000987654]
    path = tmp_path / "case.env"
    generate_at_kraken_env(config, path)
    values = np.fromstring(path.read_text().splitlines()[-1].replace("/", ""), sep=" ")
    np.testing.assert_array_equal(values, config.solver.frequencies_hz)


@pytest.mark.parametrize("bad", [[0., 120.], [120., 80.], [80.], [80., np.nan]])
def test_parity_rejects_a_mod_frequency_identity_mismatch(bad):
    config = scenario()
    config.solver.frequencies_hz = [80., 120.]
    modes = tuple(KrakenATModeData(np.zeros((1, 2)), np.array([0., 100.]), np.array([.1]), value)
                  for value in bad)
    with pytest.raises(RuntimeError, match="MOD frequencies"):
        _validate_at_frequency_identity(config, np.array([80., 120.]), (modes,))


def test_parity_rejects_shd_frequencies_different_from_request():
    config = scenario()
    config.solver.frequencies_hz = [80., 120.]
    with pytest.raises(RuntimeError, match="SHD frequencies"):
        _validate_at_frequency_identity(config, np.array([80., 120.00001]), ())


def test_actual_at_broadband_mod_and_shd_preserve_fractional_frequency_identity():
    root = os.environ.get("AT_BIN_PATH")
    if root is None:
        pytest.skip("AT_BIN_PATH is not set")
    root = Path(root)
    if not all(any((root / name).exists() for name in names)
               for names in [("krakenc", "krakenc.exe"), ("field", "field.exe")]):
        pytest.skip("AT KRAKENC/Field executables are not available")
    config = deepcopy(scenario())
    config.solver.n_mesh_points = 200
    config.solver.frequencies_hz = [80.000000123456, 120.000000987654, 200.125000123456]
    output = run_at_tl_grid(config, np.array([100., 500., 1000.]), np.array([25., 50., 75.]), at_bin_path=root)
    np.testing.assert_array_equal(output.frequency_vector_hz, config.solver.frequencies_hz)
    assert [m.frequency_hz for m in output.mode_data_by_frequency] == config.solver.frequencies_hz


def profile_config():
    config = scenario(0., 0.)
    config.environment.bottom.type = "rigid"
    config.solver.field_profile_ranges_km = [0., 1.]
    second = deepcopy(config.environment)
    for point in second.ssp.data:
        point.c += 5.
    config.solver.field_profile_environments = [deepcopy(config.environment), second]
    config.solver.frequencies_hz = [80., 120., 200.]
    return config


@pytest.mark.parametrize("entry", ["parity", "external"])
@pytest.mark.parametrize("frequencies", [[80., 80.], [], [80., np.nan], list(range(1, 1002))])
def test_full_broadband_sequence_is_validated_before_any_profile_run(entry, frequencies, monkeypatch):
    from pyacoustics.solvers.external import ExternalSolver, KrakenExternal
    config = profile_config()
    config.solver.frequencies_hz = frequencies
    def unexpected(*args, **kwargs):
        pytest.fail("An invalid frequency sequence reached AT execution")
    monkeypatch.setattr(ExternalSolver, "run_command", unexpected)
    with pytest.raises(ValueError, match="frequencies"):
        if entry == "parity":
            run_at_tl_grid(config, np.array([100., 500.]), np.array([25., 50.]))
        else:
            KrakenExternal(config).run()


def test_broadband_profile_parity_preserves_order_logs_and_atomic_failure(monkeypatch):
    from pyacoustics.solvers.kraken import tl_parity
    config = profile_config()
    original = tl_parity.run_at_tl_grid
    visited = []
    def single_run(single, ranges, depths, **kwargs):
        visited.append(single.frequency)
        assert single.solver.frequencies_hz is None
        if single.frequency == 200.:
            raise RuntimeError("last frequency failed")
        modes = KrakenATModeData(np.zeros((1, 2)), np.array([0., 100.]), np.array([.1]), single.frequency)
        return tl_parity.KrakenATTLResult(np.full((2, 2), single.frequency), ranges, depths, None, None,
                frequency_hz=single.frequency, mode_data=modes, mode_data_by_profile=((modes,), (modes,)))
    monkeypatch.setattr(tl_parity, "run_at_tl_grid", single_run)
    with pytest.raises(RuntimeError, match="last frequency"):
        original(config, np.array([100., 500.]), np.array([25., 50.]))
    assert visited == [80., 120., 200.]
    assert config.solver.frequencies_hz == [80., 120., 200.]
    config.solver.frequencies_hz = [120., 80.]
    result = original(config, np.array([100., 500.]), np.array([25., 50.]))
    assert result.execution_strategy == "per-frequency-profile-runs"
    assert len(result.frequency_runs) == 2
    np.testing.assert_array_equal(result.frequency_vector_hz, [120., 80.])
    assert [[m.frequency_hz for m in profile] for profile in result.mode_data_by_profile] == [[120., 80.], [120., 80.]]


def test_later_profile_loss_selects_krakenc_instead_of_real_kraken():
    from pyacoustics.solvers.external import KrakenExternal
    config = profile_config()
    assert not KrakenExternal._needs_krakenc(config)
    config.solver.field_profile_environments[1].ssp.data[0].attenuation = .1
    assert KrakenExternal._needs_krakenc(config)


def test_broadband_external_profile_failure_does_not_return_a_partial_stack(monkeypatch):
    from pyacoustics.solvers.external import KrakenExternal
    config = profile_config()
    original = KrakenExternal.run
    visited = []
    def single_run(self):
        frequency = self.config.frequency
        visited.append(frequency)
        assert self.config.solver.frequencies_hz is None
        if frequency == 200.:
            raise RuntimeError("last frequency failed")
        mode = KrakenATModeData(np.zeros((1, 2)), np.array([0., 100.]), np.array([.1]), frequency)
        return {"tl_grid": np.full((2, 2), frequency), "r_bins": np.array([100., 500.]),
                "z_bins": np.array([25., 50.]), "frequencies_hz": np.array([frequency]),
                "mode_sets_by_profile": ((mode,), (mode,))}
    monkeypatch.setattr(KrakenExternal, "run", single_run)
    with pytest.raises(RuntimeError, match="last frequency"):
        original(KrakenExternal(config))
    assert visited == [80., 120., 200.]
    assert config.solver.frequencies_hz == [80., 120., 200.]
    config.solver.frequencies_hz = [120., 80.]
    result = original(KrakenExternal(config))
    assert result["at_execution_strategy"] == "per-frequency-profile-runs"
    np.testing.assert_array_equal(result["frequencies_hz"], [120., 80.])
    assert len(result["frequency_results"]) == 2


def test_more_than_at_frequency_limit_rejects_before_writing_mod(tmp_path):
    with pytest.raises(ValueError, match="at most 1000"):
        write_at_mod(tmp_path / "case.mod", np.ones((1, 2)), [0., 1.], metadata={"freq_vec": list(range(1001))})
    assert not (tmp_path / "case.mod").exists()
