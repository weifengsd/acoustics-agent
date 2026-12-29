"""Evidence-cache acceptance is stricter than a stored green result."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from pyacoustics.solvers.external_io import generate_at_bellhop_env, write_at_shd
from tools.audit_bellhop_joint_refinement import (
    analyze_ladder, cached_level, cases, config_for, source_manifest, validate_cache_identity,
)


@pytest.fixture
def cached_case(tmp_path):
    config = config_for(cases()["varying_C"], 6401, .1)
    folder = tmp_path / "case"
    folder.mkdir()
    generate_at_bellhop_env(config, folder / "case.env", run_type="C")
    pressure = np.full((4, 3), 2.+1.j)
    ranges = np.asarray(config.geometry.receivers.ranges)
    depths = np.asarray(config.geometry.receivers.depths)
    write_at_shd(folder / "case.shd", pressure.T, depths, ranges,
                 frequency=config.frequency, source_depths_m=config.geometry.source.depths)
    np.savez_compressed(folder / "pressure.npz", native=pressure, at=pressure,
                        ranges_m=ranges, depths_m=depths)
    row = {"label": "case", "scenario": asdict(config), "complex_relative_l2": 0.,
           "input_sha256": sha256((folder / "case.env").read_bytes()).hexdigest(),
           "shd_sha256": sha256((folder / "case.shd").read_bytes()).hexdigest(),
           "pressure_sha256": sha256((folder / "pressure.npz").read_bytes()).hexdigest()}
    return tmp_path, row, config


def test_valid_full_grid_cache_is_accepted(cached_case):
    path, row, config = cached_case
    native, oracle = cached_level(path, row, config)
    np.testing.assert_array_equal(native, oracle)
    assert native.shape == (4, 3)


@pytest.mark.parametrize("artifact", ["case.env", "case.shd", "pressure.npz"])
def test_changed_artifact_is_rejected(cached_case, artifact):
    path, row, config = cached_case
    file = path / "case" / artifact
    file.write_bytes(file.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        cached_level(path, row, config)


def test_changed_material_is_rejected(cached_case):
    path, row, config = cached_case
    config.environment.ssp.data[0].c += 1.
    with pytest.raises(ValueError, match="scenario"):
        cached_level(path, row, config)


def test_changed_metric_is_rejected(cached_case):
    path, row, config = cached_case
    row["complex_relative_l2"] = .1
    with pytest.raises(ValueError, match="metric"):
        cached_level(path, row, config)


def test_symlink_run_directory_cannot_escape_evidence(cached_case, tmp_path):
    path, row, config = cached_case
    link = tmp_path / "other" / "case"
    link.parent.mkdir()
    link.symlink_to(path / "case", target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        cached_level(link.parent, row, config)


def test_symlink_artifact_cannot_escape_run(cached_case):
    path, row, config = cached_case
    external = path / "elsewhere.env"
    target = path / "case/case.env"
    external.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(external)
    with pytest.raises(ValueError, match="escapes"):
        cached_level(path, row, config)


def test_source_and_binary_are_both_required():
    root = Path(__file__).resolve().parents[2]
    metadata = {"complete": True, "source_sha256": source_manifest(root),
                "batch_size": 64, "state_budget_mib": 512.}
    identity = {"binary_sha256": "expected", "end_hash_matches": True}
    validate_cache_identity(metadata, root, identity, "expected")
    altered = deepcopy(metadata)
    altered["source_sha256"]["pyacoustics/simulation.py"] = "changed"
    with pytest.raises(ValueError, match="source"):
        validate_cache_identity(altered, root, identity, "expected")
    with pytest.raises(ValueError, match="binary"):
        validate_cache_identity(metadata, root, identity, "changed")
    with pytest.raises(ValueError, match="incomplete"):
        validate_cache_identity({**metadata, "complete": False}, root, identity, "expected")


def test_matching_oracle_does_not_imply_refinement_convergence():
    fields = [(np.full((4, 3), value), np.full((4, 3), value)) for value in (1., 1.5, 2.)]
    result = analyze_ladder([100, 200, 400], fields, "count")
    assert result["finest_at_l2"] == 0.
    assert not result["refinement_passed"]
