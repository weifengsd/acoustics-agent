"""Unit tests for Phase 3 goal-driven workflows (placement, UQ, study) and CLI."""

from __future__ import annotations

import json

import yaml

from pyacoustics.agent_tools import (
    resolve_parameter_path,
    run_placement_search,
    run_study,
    run_uq_sweep,
)
from pyacoustics.cli import main as cli_main
from pyacoustics.mcp import TOOL_DEFINITIONS, dispatch_tool


def test_placement_search_ranks_source_depths_with_prepared_session():
    scene = {
        "benchmark": "pekeris100",
        "range_min_m": 1000.0,
        "range_max_m": 6000.0,
        "range_step_m": 500.0,
    }
    res = run_placement_search(
        scene,
        candidate_source_depths_m=[20.0, 50.0, 100.0],
        model="gama",
        controls={"cutoff_db": 60.0},
        tl_threshold_db=65.0,
        target_range_m=[2000.0, 5000.0],
        objective="min_shadow_fraction",
    )
    assert res.ok is True
    assert res.data["num_candidates"] == 3
    best = res.data["best_placement"]
    worst = res.data["worst_placement"]
    assert best["metrics"]["shadow_fraction"] <= worst["metrics"]["shadow_fraction"]
    assert res.receipt is not None and res.receipt["has_execution_receipt"] is True


def test_uq_sweep_computes_ensemble_quantiles_and_enforces_budget():
    assert resolve_parameter_path("bottom_c_p_mps") == "environment.bottom.c_p"
    scene = {
        "benchmark": "pekeris100",
        "range_min_m": 1000.0,
        "range_max_m": 5000.0,
        "range_step_m": 1000.0,
    }
    res = run_uq_sweep(
        scene,
        parameter_grid={
            "bottom_c_p_mps": [1700.0, 1800.0, 1900.0],
            "bottom_attenuation_p_db_per_lambda": [0.2, 0.8],
        },
        model="gama",
        controls={"cutoff_db": 60.0},
        tl_threshold_db=65.0,
    )
    assert res.ok is True
    assert res.data["num_members"] == 6
    summary = res.data["ensemble_summary"]
    assert summary["global_p10_median_db"] <= summary["global_p50_median_db"] <= summary["global_p90_median_db"]
    assert summary["max_p90_p10_spread_db"] >= summary["median_p90_p10_spread_db"] >= 0.0

    # Budget guard rejects oversized ensembles cleanly
    over_budget = run_uq_sweep(
        scene,
        parameter_grid={"bottom_c_p_mps": [1700.0, 1800.0, 1900.0]},
        model="gama",
        max_members=2,
    )
    assert over_budget.ok is False
    assert over_budget.error is not None
    assert over_budget.error.error_code == "BUDGET_EXCEEDED"


def test_run_study_yaml_and_cli_emit_reproducible_evidence_bundle(tmp_path, capsys):
    study_spec = {
        "title": "Pekeris100 Source Placement Study",
        "kind": "placement_search",
        "scene": {
            "benchmark": "pekeris100",
            "range_min_m": 1000.0,
            "range_max_m": 4000.0,
            "range_step_m": 1000.0,
        },
        "parameters": {
            "candidate_source_depths_m": [30.0, 80.0],
            "model": "gama",
            "controls": {"cutoff_db": 60.0},
            "tl_threshold_db": 65.0,
        },
    }
    spec_path = tmp_path / "study.yaml"
    spec_path.write_text(yaml.safe_dump(study_spec, sort_keys=False), encoding="utf-8")
    out_dir = tmp_path / "bundle"

    exit_code = cli_main(["study", str(spec_path), "--output-dir", str(out_dir), "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["data"]["kind"] == "placement_search"
    assert (out_dir / "study_spec.json").is_file()
    assert (out_dir / "result.json").is_file()
    report_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "Pekeris100 Source Placement Study" in report_text
    assert "Best Source Depth" in report_text


def test_mcp_exposes_phase3_workflow_tools():
    tool_names = {t["name"] for t in TOOL_DEFINITIONS}
    assert {"run_placement_search", "run_uq_sweep", "run_study"} <= tool_names
    res = dispatch_tool(
        "run_study",
        {
            "study": {
                "kind": "uq_sweep",
                "scene": {
                    "benchmark": "pekeris100",
                    "range_min_m": 1000.0,
                    "range_max_m": 3000.0,
                    "range_step_m": 1000.0,
                },
                "parameters": {
                    "samples": [{"bottom_c_p_mps": 1750.0}, {"bottom_c_p_mps": 1850.0}],
                    "model": "gama",
                },
            }
        },
    )
    assert res.ok is True
    assert res.data["result"]["num_members"] == 2
