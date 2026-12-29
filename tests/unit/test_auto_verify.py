"""Unit tests for Phase 2 capability rules and run_auto_verify closed loop."""

from __future__ import annotations

import json

from pyacoustics.agent_tools import (
    are_physically_orthogonal,
    get_model_capabilities,
    is_independent_cross_check,
    run_auto_verify,
)
from pyacoustics.cli import main as cli_main
from pyacoustics.mcp import dispatch_tool, read_resource


def test_capability_rules_and_shared_kernel_orthogonality_guards():
    caps = get_model_capabilities()
    assert caps.ok is True
    assert caps.data["count"] >= 14
    assert "kraken" in caps.data["models"]

    # Shared-kernel pairs must NOT be treated as independent oracles
    assert is_independent_cross_check("oast", "orca") is False
    assert is_independent_cross_check("snap", "prosim") is False
    assert is_independent_cross_check("snaprd", "prosim") is False
    assert is_independent_cross_check("kraken", "oast") is True
    assert are_physically_orthogonal("kraken", "oast") is True
    assert are_physically_orthogonal("bellhop", "gama") is False

    raw = json.loads(read_resource("acoustics://models/capabilities"))
    assert raw["ok"] is True


def test_auto_verify_pekeris100_reaches_verified_with_orthogonal_cross_check():
    scene = {
        "benchmark": "pekeris100",
        "range_min_m": 1000.0,
        "range_max_m": 5000.0,
        "range_step_m": 500.0,
    }
    res = run_auto_verify(
        scene,
        primary_model="kraken",
        primary_controls={
            "depth_step_m": 1.0,
            "max_modes": 1000,
            "radial_transform": "hankel",
            "phase_speed_limits": [1500.0, 20000.0],
        },
        cross_check_model="oast",
        cross_check_controls={"samples": 16384, "depth_step_m": 2.0, "minimum_phase_speed_mps": 600.0},
        max_refinement_steps=3,
        tl_mae_tolerance_db=0.2,
        tl_p95_tolerance_db=1.0,
    )
    assert res.ok is True
    assert res.data["verdict"] == "verified"
    assert res.data["refinement_converged"] is True
    assert res.data["cross_check_passed"] is True
    assert res.data["cross_check"]["physically_orthogonal"] is True
    assert res.data["cross_check"]["kernel_independent"] is True
    assert res.receipt is not None and res.receipt["has_execution_receipt"] is True


def test_auto_verify_replaces_shared_kernel_cross_check_and_warns():
    scene = {
        "benchmark": "pekeris100",
        "range_min_m": 1000.0,
        "range_max_m": 4000.0,
        "range_step_m": 1000.0,
    }
    res = run_auto_verify(
        scene,
        primary_model="oast",
        primary_controls={"samples": 8192, "depth_step_m": 2.0, "minimum_phase_speed_mps": 600.0},
        cross_check_model="orca",  # shares OAST kernel!
        max_refinement_steps=2,
        tl_mae_tolerance_db=0.5,
        tl_p95_tolerance_db=2.0,
    )
    assert res.ok is True
    assert res.data["cross_check"]["solver"] != "orca"
    assert any(w["code"] == "SHARED_KERNEL_CROSS_CHECK_REPLACED" for w in res.warnings)


def test_auto_verify_reports_budget_exhausted_honestly():
    scene = {
        "benchmark": "pekeris100",
        "range_min_m": 1000.0,
        "range_max_m": 4000.0,
        "range_step_m": 1000.0,
    }
    # Deliberately impossible tolerance (1e-12 dB) with only 2 steps -> must report budget_exhausted
    res = run_auto_verify(
        scene,
        primary_model="kraken",
        primary_controls={
            "depth_step_m": 4.0,
            "max_modes": 1000,
            "radial_transform": "hankel",
            "phase_speed_limits": [1500.0, 20000.0],
        },
        cross_check_model="gama",
        max_refinement_steps=2,
        tl_mae_tolerance_db=1.0e-12,
        tl_p95_tolerance_db=1.0e-12,
    )
    assert res.ok is True
    assert res.data["verdict"] == "budget_exhausted"
    assert res.data["refinement_converged"] is False


def test_auto_verify_reports_divergent_when_cross_check_fails_and_works_via_cli(capsys):
    scene = {
        "benchmark": "pekeris100",
        "range_min_m": 1000.0,
        "range_max_m": 4000.0,
        "range_step_m": 1000.0,
    }
    # GAMA vs Kraken on Pekeris100 has ~0.5 dB median diff; a 0.01 dB cross-check gate must classify as divergent
    res = dispatch_tool(
        "run_auto_verify",
        {
            "scene": scene,
            "primary_model": "gama",
            "primary_controls": {"cutoff_db": 60.0, "maximum_bounces": 40},
            "cross_check_model": "kraken",
            "max_refinement_steps": 2,
            "tl_mae_tolerance_db": 0.5,
            "tl_p95_tolerance_db": 2.0,
            "cross_check_median_tolerance_db": 0.01,
        },
    )
    assert res.ok is True
    assert res.data["verdict"] == "divergent"
    assert res.data["cross_check_passed"] is False

    assert cli_main(["tools", "call", "get_model_capabilities"]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is True
    assert cli_out["data"]["count"] >= 14
