"""Unit tests for Phase 1 agent_tools, MCP registry/resources, and JSON CLI."""

from __future__ import annotations

import json

from pyacoustics.agent_tools import (
    ToolError,
    classify_exception,
    compare_models,
    list_benchmarks,
    list_models,
    recommend_solvers,
    run_forward,
    run_refinement_study_tool,
    validate_scene,
)
from pyacoustics.cli import main as cli_main
from pyacoustics.forward import ForwardCapabilityError
from pyacoustics.mcp import RESOURCE_DEFINITIONS, TOOL_DEFINITIONS, dispatch_tool, read_resource


def test_list_models_and_benchmarks_return_structured_catalogs():
    models_res = list_models()
    assert models_res.ok is True
    assert models_res.data["count"] >= 14
    names = {m["name"] for m in models_res.data["models"]}
    assert {"bellhop", "bellhop3d", "kraken", "oast", "gama", "ramgeo"} <= names

    bench_res = list_benchmarks()
    assert bench_res.ok is True
    bench_names = {b["name"] for b in bench_res.data["benchmarks"]}
    assert {"pekeris100", "munk50"} <= bench_names


def test_validate_scene_detects_physics_regime_and_invalid_inputs():
    ok_res = validate_scene({"benchmark": "pekeris100"})
    assert ok_res.ok is True
    assert ok_res.data["valid"] is True
    assert ok_res.data["is_isovelocity"] is True
    assert ok_res.data["critical_angle_deg"] > 30.0

    # Low-frequency waveguide triggers wave-regime warning
    low_freq = validate_scene(
        {
            "frequency_hz": 20.0,
            "water_depth_m": 100.0,
            "sound_speed_mps": 1500.0,
            "source_depths_m": [25.0],
            "receiver_depths_m": [50.0],
            "ranges_m": [500.0, 1000.0],
        }
    )
    assert low_freq.ok is True
    assert any(w["code"] == "LOW_FREQUENCY_WAVE_REGIME" for w in low_freq.warnings)

    # Source outside water column is rejected deterministically
    bad = validate_scene(
        {
            "frequency_hz": 100.0,
            "water_depth_m": 100.0,
            "sound_speed_mps": 1500.0,
            "source_depths_m": [150.0],
            "receiver_depths_m": [50.0],
            "ranges_m": [500.0, 1000.0],
        }
    )
    assert bad.ok is False
    assert any(d["code"] == "SOURCE_OUT_OF_WATER" for d in bad.data["diagnostics"])


def test_recommend_solvers_routes_by_physics_and_outputs():
    rec_3d = recommend_solvers({"benchmark": "pekeris100"}, is_3d=True)
    assert rec_3d.ok is True
    assert rec_3d.data["primary_solver"] == "bellhop3d"

    rec_modes = recommend_solvers({"benchmark": "pekeris100"}, outputs=["modes"])
    assert rec_modes.ok is True
    assert rec_modes.data["primary_solver"] == "kraken"
    assert rec_modes.data["recommended_controls"]["radial_transform"] == "hankel"

    rec_fast_iso = recommend_solvers({"benchmark": "pekeris100"}, prefer_fast=True)
    assert rec_fast_iso.ok is True
    assert rec_fast_iso.data["primary_solver"] == "gama"


def test_run_forward_and_feature_extraction_on_pekeris100(tmp_path):
    npz_out = tmp_path / "pekeris_gama.npz"
    res = run_forward(
        {"benchmark": "pekeris100"},
        model="gama",
        controls={"cutoff_db": 60.0},
        tl_threshold_db=70.0,
        save_npz_path=npz_out,
    )
    assert res.ok is True
    assert npz_out.is_file()
    assert res.receipt is not None and res.receipt["has_execution_receipt"] is True
    tl_feat = res.data["features"]["tl_features"]
    assert tl_feat["finite_fraction"] == 1.0
    assert 60.0 < tl_feat["median_db"] < 70.0
    assert 0.0 <= tl_feat["shadow_fraction"] <= 1.0


def test_compare_models_and_refinement_study_end_to_end():
    comp = compare_models(
        {
            "benchmark": "pekeris100",
            "range_min_m": 1000.0,
            "range_max_m": 5000.0,
            "range_step_m": 500.0,
        },
        models=[
            {"model": "gama", "controls": {"cutoff_db": 60.0}},
            {"model": "kraken", "controls": {"depth_step_m": 0.5, "phase_speed_limits": [1500.0, 20000.0], "radial_transform": "hankel"}},
        ],
    )
    assert comp.ok is True
    assert len(comp.data["comparisons"]) == 2
    other = comp.data["comparisons"][1]
    assert other["vs_reference"]["tl_mae_db"] < 3.0

    study = run_refinement_study_tool(
        {
            "benchmark": "pekeris100",
            "range_min_m": 1000.0,
            "range_max_m": 5000.0,
            "range_step_m": 500.0,
        },
        model="kraken",
        control_path=["depth_step_m"],
        values=[2.0, 1.0, 0.5],
        direction="decrease",
        base_controls={"max_modes": 1000, "radial_transform": "hankel", "phase_speed_limits": [1500.0, 20000.0]},
        output="tl",
        metric="mean_absolute",
        tolerance=0.2,
    )
    assert study.ok is True
    assert study.data["sampled_stable"] is True
    assert len(study.data["adjacent_differences"]) == 2


def test_error_classification_and_mcp_dispatch_and_resources():
    err = classify_exception(ForwardCapabilityError("GAMA exceeded max_path_probes"))
    assert isinstance(err, ToolError)
    assert err.error_code == "CAPABILITY_UNSUPPORTED"
    assert len(err.suggested_fixes) >= 1

    unknown = dispatch_tool("nonexistent_tool", {})
    assert unknown.ok is False
    assert unknown.error is not None
    assert unknown.error.error_code == "UNKNOWN_TOOL"

    assert len(TOOL_DEFINITIONS) >= 9
    assert len(RESOURCE_DEFINITIONS) == 4
    for res_def in RESOURCE_DEFINITIONS:
        body = read_resource(res_def["uri"])
        parsed = json.loads(body)
        assert isinstance(parsed, dict)


def test_cli_tools_list_and_call_json(capsys):
    assert cli_main(["tools", "list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert any(item["name"] == "validate_scene" for item in listed)

    assert cli_main(["tools", "call", "validate_scene", "--args", '{"scene": {"benchmark": "pekeris100"}}']) == 0
    called = json.loads(capsys.readouterr().out)
    assert called["ok"] is True
    assert called["data"]["valid"] is True
