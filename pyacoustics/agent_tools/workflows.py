"""Goal-driven exploration, UQ sweep, and reproducible study workflows (Phase 3)."""

from __future__ import annotations

from itertools import product
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import yaml

from pyacoustics.agent_tools.contracts import ToolResult, classify_exception, to_json_compatible
from pyacoustics.agent_tools.features import _extract_receipt_summary
from pyacoustics.agent_tools.runner import _normalize_controls, compare_models, run_forward
from pyacoustics.agent_tools.scene import build_scene, recommend_solvers, validate_scene
from pyacoustics.agent_tools.sensitivity_tool import compute_sensitivity
from pyacoustics.agent_tools.verify import run_auto_verify
from pyacoustics.forward import ForwardRequest, ForwardScenario, PreparedForwardSession
from pyacoustics.models import create_forward_model


PARAMETER_ALIASES: dict[str, str] = {
    "source_depth_m": "source.depths[0]",
    "frequency_hz": "frequency_hz",
    "bottom_c_p_mps": "environment.bottom.c_p",
    "bottom_density_g_cm3": "environment.bottom.density",
    "bottom_attenuation_p_db_per_lambda": "environment.bottom.attenuation_p",
    "water_depth_m": "environment.bottom.depth",
}


def resolve_parameter_path(name: str) -> str:
    """Map friendly parameter alias to a PreparedForwardSession dotted path."""
    return PARAMETER_ALIASES.get(name, name)


def _window_tl_metrics(
    result,
    *,
    tl_threshold_db: float,
    target_range_m: list[float] | tuple[float, float] | None = None,
    target_depth_m: list[float] | tuple[float, float] | None = None,
) -> dict[str, Any]:
    tl = np.asarray(result.transmission_loss_db, dtype=float)
    ranges = np.asarray(result.ranges_m, dtype=float)
    depths = np.asarray(result.receiver_depths_m, dtype=float)
    tl_2d = tl.reshape(-1, depths.size, ranges.size)[0]

    z_mask = np.ones(depths.size, dtype=bool)
    r_mask = np.ones(ranges.size, dtype=bool)
    if target_depth_m is not None:
        z_mask = (depths >= float(target_depth_m[0])) & (depths <= float(target_depth_m[1]))
    if target_range_m is not None:
        r_mask = (ranges >= float(target_range_m[0])) & (ranges <= float(target_range_m[1]))

    sub = tl_2d[np.ix_(z_mask, r_mask)]
    if sub.size == 0:
        raise ValueError("Target range/depth window selected 0 receiver cells")
    finite = sub[np.isfinite(sub)]
    if finite.size == 0:
        return {
            "cells": int(sub.size),
            "finite_fraction": 0.0,
            "shadow_fraction": 1.0,
            "mean_tl_db": float("inf"),
            "median_tl_db": float("inf"),
            "p95_tl_db": float("inf"),
        }
    return {
        "cells": int(sub.size),
        "finite_fraction": float(finite.size / sub.size),
        "shadow_fraction": float(np.mean(finite > tl_threshold_db)),
        "mean_tl_db": float(np.mean(finite)),
        "median_tl_db": float(np.median(finite)),
        "p95_tl_db": float(np.percentile(finite, 95)),
    }


def run_placement_search(
    scene_spec: dict[str, Any] | ForwardScenario,
    *,
    candidate_source_depths_m: list[float],
    model: str | None = None,
    provider: str = "native",
    controls: dict[str, Any] | None = None,
    tl_threshold_db: float = 80.0,
    target_range_m: list[float] | tuple[float, float] | None = None,
    target_depth_m: list[float] | tuple[float, float] | None = None,
    objective: str = "min_shadow_fraction",
    verify_best: bool = False,
) -> ToolResult:
    """Search candidate source depths via PreparedForwardSession to optimize coverage."""
    try:
        if not candidate_source_depths_m:
            raise ValueError("candidate_source_depths_m must be a non-empty list of depths")
        if objective not in {"min_shadow_fraction", "min_median_tl", "min_mean_tl"}:
            raise ValueError(f"Unsupported placement objective: {objective}")

        val = validate_scene(scene_spec)
        if not val.ok:
            return ToolResult(
                ok=False,
                tool="run_placement_search",
                data={"validation": val.data},
                warnings=val.warnings,
                error=val.error,
            )

        scenario = build_scene(scene_spec)
        water_depth = float(scenario.environment.bottom.depth)
        for d in candidate_source_depths_m:
            if not (0.0 < float(d) < water_depth):
                raise ValueError(f"Candidate source depth {d} m must lie strictly inside (0, {water_depth}) m")

        if model is None:
            rec = recommend_solvers(scenario, prefer_fast=True)
            chosen_model = str(rec.data["primary_solver"])
            ctrl = _normalize_controls(rec.data["recommended_controls"])
        else:
            chosen_model = str(model).lower()
            ctrl = {}
        if controls:
            ctrl.update(_normalize_controls(controls))

        fwd = create_forward_model(chosen_model, provider=provider, **ctrl)
        session = PreparedForwardSession(
            fwd,
            scenario,
            ForwardRequest.coherent_field(),
            parameter_paths=("source.depths[0]",),
        )

        t_start = perf_counter()
        candidates = []
        for depth_val in candidate_source_depths_m:
            t0 = perf_counter()
            res = session.evaluate({"source.depths[0]": float(depth_val)})
            elapsed_s = perf_counter() - t0
            metrics = _window_tl_metrics(
                res,
                tl_threshold_db=tl_threshold_db,
                target_range_m=target_range_m,
                target_depth_m=target_depth_m,
            )
            candidates.append(
                {
                    "source_depth_m": float(depth_val),
                    "elapsed_s": float(elapsed_s),
                    "metrics": metrics,
                    "receipt": _extract_receipt_summary(res),
                }
            )
        total_elapsed_s = perf_counter() - t_start

        if objective == "min_shadow_fraction":
            key_fn = lambda c: (c["metrics"]["shadow_fraction"], c["metrics"]["median_tl_db"])
        elif objective == "min_median_tl":
            key_fn = lambda c: (c["metrics"]["median_tl_db"], c["metrics"]["shadow_fraction"])
        else:
            key_fn = lambda c: (c["metrics"]["mean_tl_db"], c["metrics"]["shadow_fraction"])

        ranked = sorted(candidates, key=key_fn)
        best = ranked[0]
        worst = ranked[-1]

        best_verification = None
        if verify_best:
            best_spec = dict(scene_spec) if isinstance(scene_spec, dict) else {"benchmark": scenario.name}
            best_spec["source_depths_m"] = [best["source_depth_m"]]
            v_res = run_auto_verify(
                best_spec,
                primary_model=chosen_model,
                primary_controls=ctrl,
                max_refinement_steps=2,
            )
            best_verification = v_res.data if v_res.ok else {"error": v_res.error.to_dict() if v_res.error else None}

        return ToolResult(
            ok=True,
            tool="run_placement_search",
            data={
                "scene_name": scenario.name,
                "model": chosen_model,
                "provider": provider,
                "controls": ctrl,
                "objective": objective,
                "tl_threshold_db": float(tl_threshold_db),
                "target_range_m": list(target_range_m) if target_range_m is not None else None,
                "target_depth_m": list(target_depth_m) if target_depth_m is not None else None,
                "total_elapsed_s": float(total_elapsed_s),
                "num_candidates": len(candidates),
                "best_placement": best,
                "worst_placement": worst,
                "shadow_fraction_reduction": float(
                    worst["metrics"]["shadow_fraction"] - best["metrics"]["shadow_fraction"]
                ),
                "median_tl_gain_db": float(
                    worst["metrics"]["median_tl_db"] - best["metrics"]["median_tl_db"]
                ),
                "ranked_candidates": ranked,
                "best_verification": best_verification,
            },
            warnings=val.warnings,
            receipt=best["receipt"],
        )
    except Exception as exc:
        return ToolResult(ok=False, tool="run_placement_search", error=classify_exception(exc))


def run_uq_sweep(
    scene_spec: dict[str, Any] | ForwardScenario,
    *,
    parameter_grid: dict[str, list[float]] | None = None,
    samples: list[dict[str, float]] | None = None,
    model: str | None = None,
    provider: str = "native",
    controls: dict[str, Any] | None = None,
    tl_threshold_db: float = 80.0,
    max_members: int = 64,
) -> ToolResult:
    """Evaluate environmental/source parameter uncertainty via PreparedForwardSession."""
    try:
        if (parameter_grid is None) == (samples is None):
            raise ValueError("Provide exactly one of 'parameter_grid' or 'samples'")

        val = validate_scene(scene_spec)
        if not val.ok:
            return ToolResult(
                ok=False,
                tool="run_uq_sweep",
                data={"validation": val.data},
                warnings=val.warnings,
                error=val.error,
            )

        scenario = build_scene(scene_spec)

        if parameter_grid is not None:
            if not parameter_grid:
                raise ValueError("parameter_grid must be non-empty")
            keys = list(parameter_grid.keys())
            value_lists = [list(parameter_grid[k]) for k in keys]
            combos = list(product(*value_lists))
            ensemble_specs = [{k: float(v) for k, v in zip(keys, combo)} for combo in combos]
        else:
            assert samples is not None
            if not samples:
                raise ValueError("samples must be non-empty")
            keys = list(samples[0].keys())
            ensemble_specs = [{k: float(row[k]) for k in keys} for row in samples]

        if len(ensemble_specs) > max_members:
            raise MemoryError(
                f"UQ ensemble size {len(ensemble_specs)} exceeds max_members={max_members}"
            )

        resolved_paths = tuple(resolve_parameter_path(k) for k in keys)

        if model is None:
            rec = recommend_solvers(scenario, prefer_fast=True)
            chosen_model = str(rec.data["primary_solver"])
            ctrl = _normalize_controls(rec.data["recommended_controls"])
        else:
            chosen_model = str(model).lower()
            ctrl = {}
        if controls:
            ctrl.update(_normalize_controls(controls))

        fwd = create_forward_model(chosen_model, provider=provider, **ctrl)
        session = PreparedForwardSession(
            fwd,
            scenario,
            ForwardRequest.coherent_field(),
            parameter_paths=resolved_paths,
        )

        t_start = perf_counter()
        tl_stack = []
        members = []
        for idx, member_params in enumerate(ensemble_specs):
            mapped = {resolve_parameter_path(k): v for k, v in member_params.items()}
            t0 = perf_counter()
            res = session.evaluate(mapped)
            elapsed_s = perf_counter() - t0
            tl_arr = np.asarray(res.transmission_loss_db, dtype=float)
            tl_stack.append(tl_arr)
            finite = tl_arr[np.isfinite(tl_arr)]
            members.append(
                {
                    "member_index": idx,
                    "parameters": member_params,
                    "elapsed_s": float(elapsed_s),
                    "tl_median_db": float(np.median(finite)) if finite.size else None,
                    "shadow_fraction": float(np.mean(finite > tl_threshold_db)) if finite.size else None,
                    "receipt": _extract_receipt_summary(res),
                }
            )
        total_elapsed_s = perf_counter() - t_start

        stacked = np.stack(tl_stack, axis=0)
        p10 = np.nanpercentile(stacked, 10, axis=0)
        p50 = np.nanpercentile(stacked, 50, axis=0)
        p90 = np.nanpercentile(stacked, 90, axis=0)
        spread = p90 - p10
        std_field = np.nanstd(stacked, axis=0)

        shadow_vals = [m["shadow_fraction"] for m in members if m["shadow_fraction"] is not None]
        median_vals = [m["tl_median_db"] for m in members if m["tl_median_db"] is not None]

        return ToolResult(
            ok=True,
            tool="run_uq_sweep",
            data={
                "scene_name": scenario.name,
                "model": chosen_model,
                "provider": provider,
                "controls": ctrl,
                "parameter_paths": {k: resolve_parameter_path(k) for k in keys},
                "num_members": len(members),
                "total_elapsed_s": float(total_elapsed_s),
                "tl_threshold_db": float(tl_threshold_db),
                "ensemble_summary": {
                    "global_p10_median_db": float(np.nanmedian(p10)),
                    "global_p50_median_db": float(np.nanmedian(p50)),
                    "global_p90_median_db": float(np.nanmedian(p90)),
                    "median_p90_p10_spread_db": float(np.nanmedian(spread)),
                    "max_p90_p10_spread_db": float(np.nanmax(spread)),
                    "mean_cell_std_db": float(np.nanmean(std_field)),
                    "min_member_median_tl_db": float(min(median_vals)) if median_vals else None,
                    "max_member_median_tl_db": float(max(median_vals)) if median_vals else None,
                    "worst_case_shadow_fraction": float(max(shadow_vals)) if shadow_vals else None,
                    "best_case_shadow_fraction": float(min(shadow_vals)) if shadow_vals else None,
                },
                "members": members,
            },
            warnings=val.warnings,
            receipt=members[0]["receipt"] if members else None,
        )
    except Exception as exc:
        return ToolResult(ok=False, tool="run_uq_sweep", error=classify_exception(exc))


def _render_study_markdown(title: str, kind: str, result: ToolResult) -> str:
    lines = [
        f"# {title}",
        "",
        f"- **Study Kind**: `{kind}`",
        f"- **Status**: `{'ok' if result.ok else 'failed'}`",
    ]
    if result.receipt:
        lines.append(f"- **Primary Receipt Input SHA256**: `{result.receipt.get('input_sha256')}`")
        lines.append(f"- **Primary Receipt Output SHA256**: `{result.receipt.get('output_sha256')}`")
    lines.append("")

    if not result.ok and result.error is not None:
        lines.extend(
            [
                "## Error",
                f"- **Code**: `{result.error.error_code}`",
                f"- **Message**: {result.error.message}",
            ]
        )
        return "\n".join(lines) + "\n"

    data = result.data
    if kind == "placement_search":
        best = data["best_placement"]
        lines.extend(
            [
                "## Placement Search Summary",
                f"- **Model**: `{data['model']}[{data['provider']}]`",
                f"- **Objective**: `{data['objective']}` (threshold `{data['tl_threshold_db']} dB`)",
                f"- **Best Source Depth**: `{best['source_depth_m']} m` "
                f"(shadow fraction `{best['metrics']['shadow_fraction']:.4f}`, "
                f"median TL `{best['metrics']['median_tl_db']:.2f} dB`)",
                f"- **Shadow Fraction Reduction vs Worst**: `{data['shadow_fraction_reduction']:.4f}`",
                f"- **Median TL Gain vs Worst**: `{data['median_tl_gain_db']:.2f} dB`",
            ]
        )
    elif kind == "uq_sweep":
        s = data["ensemble_summary"]
        lines.extend(
            [
                "## Uncertainty Quantification (UQ) Summary",
                f"- **Model**: `{data['model']}[{data['provider']}]` (`{data['num_members']}` members)",
                f"- **Ensemble Median TL (P10 / P50 / P90)**: "
                f"`{s['global_p10_median_db']:.2f} / {s['global_p50_median_db']:.2f} / {s['global_p90_median_db']:.2f} dB`",
                f"- **P90-P10 Spread (Median / Max)**: "
                f"`{s['median_p90_p10_spread_db']:.2f} / {s['max_p90_p10_spread_db']:.2f} dB`",
                f"- **Shadow Fraction (Best / Worst)**: "
                f"`{s['best_case_shadow_fraction']:.4f} / {s['worst_case_shadow_fraction']:.4f}`",
            ]
        )
    elif kind == "auto_verify":
        lines.extend(
            [
                "## Auto-Verification Summary",
                f"- **Verdict**: `{data['verdict']}`",
                f"- **Primary Solver**: `{data['primary_solver']}` (converged: `{data['refinement_converged']}`)",
                f"- **Cross-Check Solver**: `{data['cross_check']['solver']}` (passed: `{data['cross_check_passed']}`)",
                f"- **Cross-Check Median |dTL|**: `{data['cross_check']['metrics']['tl_median_abs_db']:.4f} dB`",
            ]
        )
    else:
        lines.extend(["## Result Summary", "", "```json", result.to_json(indent=2), "```"])

    if result.warnings:
        lines.extend(["", "## Warnings"])
        for w in result.warnings:
            lines.append(f"- `{w.get('code', 'WARNING')}`: {w.get('message', '')}")
    return "\n".join(lines) + "\n"


def run_study(
    study_spec: dict[str, Any] | str | Path,
    *,
    output_dir: str | Path | None = None,
) -> ToolResult:
    """Execute a declarative task-level study (YAML/JSON/dict) and emit an evidence bundle."""
    try:
        if isinstance(study_spec, (str, Path)):
            spec_path = Path(study_spec)
            raw_text = spec_path.read_text(encoding="utf-8")
            spec = yaml.safe_load(raw_text) if spec_path.suffix.lower() in {".yaml", ".yml"} else json.loads(raw_text)
        else:
            spec = dict(study_spec)

        if not isinstance(spec, dict):
            raise ValueError("Study specification must decode to a mapping/object")

        kind = str(spec["kind"]).lower()
        title = str(spec.get("title", f"Acoustics Study ({kind})"))
        scene = spec["scene"]
        params = dict(spec.get("parameters") or {})

        if kind == "placement_search":
            inner = run_placement_search(scene, **params)
        elif kind == "uq_sweep":
            inner = run_uq_sweep(scene, **params)
        elif kind == "auto_verify":
            inner = run_auto_verify(scene, **params)
        elif kind == "compare_models":
            inner = compare_models(scene, **params)
        elif kind == "forward":
            inner = run_forward(scene, **params)
        elif kind == "sensitivity":
            inner = compute_sensitivity(scene, **params)
        else:
            raise ValueError(
                f"Unsupported study kind '{kind}'; expected one of: "
                "placement_search, uq_sweep, auto_verify, compare_models, forward, sensitivity"
            )

        artifacts: dict[str, str] = {}
        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            spec_file = out_path / "study_spec.json"
            result_file = out_path / "result.json"
            report_file = out_path / "report.md"

            spec_file.write_text(json.dumps(to_json_compatible(spec), ensure_ascii=False, indent=2), encoding="utf-8")
            result_file.write_text(inner.to_json(indent=2), encoding="utf-8")
            report_file.write_text(_render_study_markdown(title, kind, inner), encoding="utf-8")
            artifacts = {
                "study_spec": str(spec_file),
                "result_json": str(result_file),
                "report_md": str(report_file),
            }

        return ToolResult(
            ok=inner.ok,
            tool="run_study",
            data={
                "title": title,
                "kind": kind,
                "result": inner.data,
                "artifacts": artifacts,
            },
            warnings=inner.warnings,
            error=inner.error,
            receipt=inner.receipt,
        )
    except Exception as exc:
        return ToolResult(ok=False, tool="run_study", error=classify_exception(exc))
