"""Protocol-neutral tool registry and optional FastMCP server for acoustics-agent."""

from __future__ import annotations

import json
from typing import Any

from pyacoustics.agent_tools import (
    KNOWN_MODEL_LIMITATIONS,
    ToolError,
    ToolResult,
    build_scene_from_ocean_data,
    classify_exception,
    compare_models,
    compute_sensitivity,
    get_model_capabilities,
    list_benchmarks,
    list_models,
    recommend_solvers,
    run_auto_verify,
    run_forward,
    run_placement_search,
    run_refinement_study_tool,
    run_study,
    run_uq_sweep,
    validate_scene,
)


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "list_models",
        "description": "List all registered underwater acoustic forward models, providers, and known limitations.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_benchmarks",
        "description": "List built-in canonical ocean benchmark scenes (e.g. pekeris100, munk50).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "validate_scene",
        "description": "Run deterministic physical and numerical pre-flight checks on an acoustic scene.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scene": {"type": "object", "description": "Scene specification (benchmark name or custom parameters)."}
            },
            "required": ["scene"],
        },
    },
    {
        "name": "recommend_solvers",
        "description": "Recommend primary and cross-check acoustic solvers with controls and physical rationale.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scene": {"type": "object"},
                "outputs": {"type": "array", "items": {"type": "string"}, "default": ["tl"]},
                "range_dependent": {"type": "boolean", "default": False},
                "is_3d": {"type": "boolean", "default": False},
                "accuracy": {"type": "string", "enum": ["standard", "reference"], "default": "standard"},
                "prefer_fast": {"type": "boolean", "default": False},
            },
            "required": ["scene"],
        },
    },
    {
        "name": "run_forward",
        "description": "Execute a ForwardModel on a scene and return structured acoustic field features and execution_receipt.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scene": {"type": "object"},
                "model": {"type": "string", "default": "bellhop"},
                "provider": {"type": "string", "default": "native"},
                "controls": {"type": "object"},
                "outputs": {"type": "array", "items": {"type": "string"}},
                "extract_features": {"type": "boolean", "default": True},
                "tl_threshold_db": {"type": "number", "default": 80.0},
                "save_npz_path": {"type": "string"},
            },
            "required": ["scene"],
        },
    },
    {
        "name": "compare_models",
        "description": "Run multiple solvers on the same common scene and compute pairwise TL MAE/P95/max and complex-pressure L2 metrics.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scene": {"type": "object"},
                "models": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "model": {"type": "string"},
                            "provider": {"type": "string", "default": "native"},
                            "controls": {"type": "object"},
                        },
                        "required": ["model"],
                    },
                },
                "reference_index": {"type": "integer", "default": 0},
            },
            "required": ["scene", "models"],
        },
    },
    {
        "name": "run_refinement_study",
        "description": "Run a controlled single-axis numerical refinement study using pyacoustics.convergence.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scene": {"type": "object"},
                "model": {"type": "string"},
                "control_path": {"type": "array", "items": {"type": "string"}},
                "values": {"type": "array", "items": {"type": "number"}},
                "direction": {"type": "string", "enum": ["decrease", "increase"], "default": "decrease"},
                "base_controls": {"type": "object"},
                "provider": {"type": "string", "default": "native"},
                "output": {"type": "string", "default": "tl"},
                "metric": {"type": "string", "enum": ["relative_l2", "mean_absolute", "max_absolute"], "default": "mean_absolute"},
                "tolerance": {"type": "number", "default": 0.2},
            },
            "required": ["scene", "model", "control_path", "values"],
        },
    },
    {
        "name": "get_model_capabilities",
        "description": "Return machine-readable model applicability, kernel-sharing groups, default refinement axes, and limitations.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "run_auto_verify",
        "description": "Run closed-loop numerical self-refinement and orthogonal cross-model verification with honest confidence verdict (verified/divergent/budget_exhausted).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scene": {"type": "object"},
                "primary_model": {"type": "string"},
                "primary_controls": {"type": "object"},
                "cross_check_model": {"type": "string"},
                "cross_check_controls": {"type": "object"},
                "refinement_field": {"type": "string"},
                "refinement_direction": {"type": "string", "enum": ["decrease", "increase"]},
                "max_refinement_steps": {"type": "integer", "default": 3},
                "tl_mae_tolerance_db": {"type": "number", "default": 0.2},
                "tl_p95_tolerance_db": {"type": "number", "default": 1.0},
                "cross_check_median_tolerance_db": {"type": "number"},
                "allow_mode_cap_increase": {"type": "boolean", "default": True},
            },
            "required": ["scene"],
        },
    },
    {
        "name": "run_placement_search",
        "description": "Search candidate source depths via PreparedForwardSession to minimize shadow zone or median TL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scene": {"type": "object"},
                "candidate_source_depths_m": {"type": "array", "items": {"type": "number"}},
                "model": {"type": "string"},
                "provider": {"type": "string", "default": "native"},
                "controls": {"type": "object"},
                "tl_threshold_db": {"type": "number", "default": 80.0},
                "target_range_m": {"type": "array", "items": {"type": "number"}},
                "target_depth_m": {"type": "array", "items": {"type": "number"}},
                "objective": {"type": "string", "enum": ["min_shadow_fraction", "min_median_tl", "min_mean_tl"], "default": "min_shadow_fraction"},
                "verify_best": {"type": "boolean", "default": False},
            },
            "required": ["scene", "candidate_source_depths_m"],
        },
    },
    {
        "name": "run_uq_sweep",
        "description": "Quantify TL uncertainty across environmental or source parameter ensembles via PreparedForwardSession.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scene": {"type": "object"},
                "parameter_grid": {"type": "object"},
                "samples": {"type": "array", "items": {"type": "object"}},
                "model": {"type": "string"},
                "provider": {"type": "string", "default": "native"},
                "controls": {"type": "object"},
                "tl_threshold_db": {"type": "number", "default": 80.0},
                "max_members": {"type": "integer", "default": 64},
            },
            "required": ["scene"],
        },
    },
    {
        "name": "run_study",
        "description": "Execute a declarative task-level study (placement_search, uq_sweep, auto_verify, compare_models, forward) and optionally write an evidence bundle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "study": {"type": "object"},
                "output_dir": {"type": "string"},
            },
            "required": ["study"],
        },
    },
    {
        "name": "compute_sensitivity",
        "description": "Compute forward-model Jacobian (dP/dp) and TL sensitivity (dTL/dp) with dimensionless identifiability ranking for geoacoustic inversion.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scene": {"type": "object"},
                "parameters": {"type": "array", "items": {"type": "string"}},
                "model": {"type": "string"},
                "provider": {"type": "string", "default": "native"},
                "controls": {"type": "object"},
                "relative_step": {"type": "number", "default": 1.0e-4},
            },
            "required": ["scene"],
        },
    },
    {
        "name": "build_scene_from_ocean_data",
        "description": "Ingest real ocean CTD/NetCDF T-S-z profiles (Mackenzie/UNESCO) and optional GEBCO/ETOPO bathymetry into a validated acoustic scene.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ctd_table": {"type": "array", "items": {"type": "object"}},
                "ctd_csv_path": {"type": "string"},
                "ocean_nc_path": {"type": "string"},
                "bathymetry_nc_path": {"type": "string"},
                "lat_deg": {"type": "number"},
                "lon_deg": {"type": "number"},
                "lat_bounds": {"type": "array", "items": {"type": "number"}},
                "lon_bounds": {"type": "array", "items": {"type": "number"}},
                "formula": {"type": "string", "enum": ["mackenzie", "unesco"], "default": "mackenzie"},
                "frequency_hz": {"type": "number", "default": 100.0},
                "water_depth_m": {"type": "number"},
                "bottom_c_p_mps": {"type": "number", "default": 1800.0},
                "bottom_density_g_cm3": {"type": "number", "default": 1.8},
                "bottom_attenuation_p_db_per_lambda": {"type": "number", "default": 0.5},
                "source_depths_m": {"type": "array", "items": {"type": "number"}},
                "receiver_depths_m": {"type": "array", "items": {"type": "number"}},
                "range_min_m": {"type": "number", "default": 500.0},
                "range_max_m": {"type": "number", "default": 10000.0},
                "range_step_m": {"type": "number", "default": 250.0},
                "name": {"type": "string", "default": "real_ocean_scene"},
            },
        },
    },
]

RESOURCE_DEFINITIONS: list[dict[str, str]] = [
    {
        "uri": "acoustics://models/catalog",
        "name": "Model Catalog",
        "description": "Registered underwater acoustic forward models, providers, and known limitations.",
        "mimeType": "application/json",
    },
    {
        "uri": "acoustics://models/capabilities",
        "name": "Model Capability Rules",
        "description": "Machine-readable physics families, kernel-sharing groups, refinement axes, and limitations.",
        "mimeType": "application/json",
    },
    {
        "uri": "acoustics://benchmarks/list",
        "name": "Benchmark Scenes",
        "description": "Built-in canonical ocean benchmark scenes.",
        "mimeType": "application/json",
    },
    {
        "uri": "acoustics://status/limitations",
        "name": "Known Model Limitations",
        "description": "Explicit physical and numerical limitations for all registered solvers.",
        "mimeType": "application/json",
    },
]


def dispatch_tool(name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
    """Dispatch an agent tool call by name and return a structured ToolResult."""
    args = dict(arguments or {})
    try:
        if name == "list_models":
            return list_models()
        if name == "list_benchmarks":
            return list_benchmarks()
        if name == "validate_scene":
            return validate_scene(args["scene"])
        if name == "recommend_solvers":
            return recommend_solvers(
                args["scene"],
                outputs=args.get("outputs", ("tl",)),
                range_dependent=bool(args.get("range_dependent", False)),
                is_3d=bool(args.get("is_3d", False)),
                accuracy=str(args.get("accuracy", "standard")),
                prefer_fast=bool(args.get("prefer_fast", False)),
            )
        if name == "run_forward":
            return run_forward(
                args["scene"],
                model=str(args.get("model", "bellhop")),
                provider=str(args.get("provider", "native")),
                controls=args.get("controls"),
                outputs=args.get("outputs"),
                extract_features=bool(args.get("extract_features", True)),
                tl_threshold_db=float(args.get("tl_threshold_db", 80.0)),
                save_npz_path=args.get("save_npz_path"),
            )
        if name == "compare_models":
            return compare_models(
                args["scene"],
                models=args["models"],
                reference_index=int(args.get("reference_index", 0)),
            )
        if name == "run_refinement_study":
            return run_refinement_study_tool(
                args["scene"],
                model=str(args["model"]),
                control_path=args["control_path"],
                values=args["values"],
                direction=str(args.get("direction", "decrease")),
                base_controls=args.get("base_controls"),
                provider=str(args.get("provider", "native")),
                output=str(args.get("output", "tl")),
                metric=str(args.get("metric", "mean_absolute")),
                tolerance=float(args.get("tolerance", 0.2)),
            )
        if name == "get_model_capabilities":
            return get_model_capabilities()
        if name == "run_auto_verify":
            return run_auto_verify(
                args["scene"],
                primary_model=args.get("primary_model"),
                primary_controls=args.get("primary_controls"),
                cross_check_model=args.get("cross_check_model"),
                cross_check_controls=args.get("cross_check_controls"),
                refinement_field=args.get("refinement_field"),
                refinement_direction=args.get("refinement_direction"),
                max_refinement_steps=int(args.get("max_refinement_steps", 3)),
                tl_mae_tolerance_db=float(args.get("tl_mae_tolerance_db", 0.2)),
                tl_p95_tolerance_db=float(args.get("tl_p95_tolerance_db", 1.0)),
                cross_check_median_tolerance_db=(
                    float(args["cross_check_median_tolerance_db"])
                    if args.get("cross_check_median_tolerance_db") is not None
                    else None
                ),
                allow_mode_cap_increase=bool(args.get("allow_mode_cap_increase", True)),
            )
        if name == "run_placement_search":
            return run_placement_search(
                args["scene"],
                candidate_source_depths_m=args["candidate_source_depths_m"],
                model=args.get("model"),
                provider=str(args.get("provider", "native")),
                controls=args.get("controls"),
                tl_threshold_db=float(args.get("tl_threshold_db", 80.0)),
                target_range_m=args.get("target_range_m"),
                target_depth_m=args.get("target_depth_m"),
                objective=str(args.get("objective", "min_shadow_fraction")),
                verify_best=bool(args.get("verify_best", False)),
            )
        if name == "run_uq_sweep":
            return run_uq_sweep(
                args["scene"],
                parameter_grid=args.get("parameter_grid"),
                samples=args.get("samples"),
                model=args.get("model"),
                provider=str(args.get("provider", "native")),
                controls=args.get("controls"),
                tl_threshold_db=float(args.get("tl_threshold_db", 80.0)),
                max_members=int(args.get("max_members", 64)),
            )
        if name == "run_study":
            return run_study(args["study"], output_dir=args.get("output_dir"))
        if name == "compute_sensitivity":
            return compute_sensitivity(
                args["scene"],
                parameters=args.get("parameters", ("bottom_c_p_mps", "bottom_density_g_cm3", "bottom_attenuation_p_db_per_lambda", "source_depth_m")),
                model=args.get("model"),
                provider=str(args.get("provider", "native")),
                controls=args.get("controls"),
                relative_step=float(args.get("relative_step", 1.0e-4)),
            )
        if name == "build_scene_from_ocean_data":
            return build_scene_from_ocean_data(
                ctd_table=args.get("ctd_table"),
                ctd_csv_path=args.get("ctd_csv_path"),
                ocean_nc_path=args.get("ocean_nc_path"),
                bathymetry_nc_path=args.get("bathymetry_nc_path"),
                lat_deg=args.get("lat_deg"),
                lon_deg=args.get("lon_deg"),
                lat_bounds=args.get("lat_bounds"),
                lon_bounds=args.get("lon_bounds"),
                formula=str(args.get("formula", "mackenzie")),
                frequency_hz=float(args.get("frequency_hz", 100.0)),
                water_depth_m=args.get("water_depth_m"),
                bottom_c_p_mps=float(args.get("bottom_c_p_mps", 1800.0)),
                bottom_density_g_cm3=float(args.get("bottom_density_g_cm3", 1.8)),
                bottom_attenuation_p_db_per_lambda=float(args.get("bottom_attenuation_p_db_per_lambda", 0.5)),
                source_depths_m=args.get("source_depths_m"),
                receiver_depths_m=args.get("receiver_depths_m"),
                range_min_m=float(args.get("range_min_m", 500.0)),
                range_max_m=float(args.get("range_max_m", 10000.0)),
                range_step_m=float(args.get("range_step_m", 250.0)),
                name=str(args.get("name", "real_ocean_scene")),
            )
        return ToolResult(
            ok=False,
            tool=name,
            error=ToolError(
                error_code="UNKNOWN_TOOL",
                message=f"Unknown tool: {name}",
                cause="UnknownTool",
                suggested_fixes=[
                    f"Use one of: {', '.join(t['name'] for t in TOOL_DEFINITIONS)}",
                ],
            ),
        )
    except Exception as exc:
        return ToolResult(ok=False, tool=name, error=classify_exception(exc))


def read_resource(uri: str) -> str:
    """Return JSON payload for a read-only acoustics-agent MCP resource URI."""
    if uri == "acoustics://models/catalog":
        return list_models().to_json()
    if uri == "acoustics://models/capabilities":
        return get_model_capabilities().to_json()
    if uri == "acoustics://benchmarks/list":
        return list_benchmarks().to_json()
    if uri == "acoustics://status/limitations":
        return json.dumps(KNOWN_MODEL_LIMITATIONS, ensure_ascii=False, indent=2)
    raise ValueError(f"Unknown resource URI: {uri}")


def create_mcp_server():
    """Instantiate a FastMCP server exposing all acoustics-agent tools and resources."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise ImportError(
            "The optional 'mcp' package is required to run the MCP server. "
            "Install it with: pip install 'acoustics-agent[mcp]'"
        ) from exc

    server = FastMCP("acoustics-agent")

    @server.tool(name="list_models", description=TOOL_DEFINITIONS[0]["description"])
    def _tool_list_models() -> dict[str, Any]:
        return dispatch_tool("list_models").to_dict()

    @server.tool(name="list_benchmarks", description=TOOL_DEFINITIONS[1]["description"])
    def _tool_list_benchmarks() -> dict[str, Any]:
        return dispatch_tool("list_benchmarks").to_dict()

    @server.tool(name="validate_scene", description=TOOL_DEFINITIONS[2]["description"])
    def _tool_validate_scene(scene: dict[str, Any]) -> dict[str, Any]:
        return dispatch_tool("validate_scene", {"scene": scene}).to_dict()

    @server.tool(name="recommend_solvers", description=TOOL_DEFINITIONS[3]["description"])
    def _tool_recommend_solvers(
        scene: dict[str, Any],
        outputs: list[str] | None = None,
        range_dependent: bool = False,
        is_3d: bool = False,
        accuracy: str = "standard",
        prefer_fast: bool = False,
    ) -> dict[str, Any]:
        return dispatch_tool(
            "recommend_solvers",
            {
                "scene": scene,
                "outputs": outputs or ["tl"],
                "range_dependent": range_dependent,
                "is_3d": is_3d,
                "accuracy": accuracy,
                "prefer_fast": prefer_fast,
            },
        ).to_dict()

    @server.tool(name="run_forward", description=TOOL_DEFINITIONS[4]["description"])
    def _tool_run_forward(
        scene: dict[str, Any],
        model: str = "bellhop",
        provider: str = "native",
        controls: dict[str, Any] | None = None,
        outputs: list[str] | None = None,
        extract_features: bool = True,
        tl_threshold_db: float = 80.0,
        save_npz_path: str | None = None,
    ) -> dict[str, Any]:
        return dispatch_tool(
            "run_forward",
            {
                "scene": scene,
                "model": model,
                "provider": provider,
                "controls": controls,
                "outputs": outputs,
                "extract_features": extract_features,
                "tl_threshold_db": tl_threshold_db,
                "save_npz_path": save_npz_path,
            },
        ).to_dict()

    @server.tool(name="compare_models", description=TOOL_DEFINITIONS[5]["description"])
    def _tool_compare_models(
        scene: dict[str, Any],
        models: list[dict[str, Any]],
        reference_index: int = 0,
    ) -> dict[str, Any]:
        return dispatch_tool(
            "compare_models",
            {"scene": scene, "models": models, "reference_index": reference_index},
        ).to_dict()

    @server.tool(name="run_refinement_study", description=TOOL_DEFINITIONS[6]["description"])
    def _tool_run_refinement_study(
        scene: dict[str, Any],
        model: str,
        control_path: list[str],
        values: list[float],
        direction: str = "decrease",
        base_controls: dict[str, Any] | None = None,
        provider: str = "native",
        output: str = "tl",
        metric: str = "mean_absolute",
        tolerance: float = 0.2,
    ) -> dict[str, Any]:
        return dispatch_tool(
            "run_refinement_study",
            {
                "scene": scene,
                "model": model,
                "control_path": control_path,
                "values": values,
                "direction": direction,
                "base_controls": base_controls,
                "provider": provider,
                "output": output,
                "metric": metric,
                "tolerance": tolerance,
            },
        ).to_dict()

    @server.tool(name="get_model_capabilities", description=TOOL_DEFINITIONS[7]["description"])
    def _tool_get_model_capabilities() -> dict[str, Any]:
        return dispatch_tool("get_model_capabilities").to_dict()

    @server.tool(name="run_auto_verify", description=TOOL_DEFINITIONS[8]["description"])
    def _tool_run_auto_verify(
        scene: dict[str, Any],
        primary_model: str | None = None,
        primary_controls: dict[str, Any] | None = None,
        cross_check_model: str | None = None,
        cross_check_controls: dict[str, Any] | None = None,
        refinement_field: str | None = None,
        refinement_direction: str | None = None,
        max_refinement_steps: int = 3,
        tl_mae_tolerance_db: float = 0.2,
        tl_p95_tolerance_db: float = 1.0,
        cross_check_median_tolerance_db: float | None = None,
        allow_mode_cap_increase: bool = True,
    ) -> dict[str, Any]:
        return dispatch_tool(
            "run_auto_verify",
            {
                "scene": scene,
                "primary_model": primary_model,
                "primary_controls": primary_controls,
                "cross_check_model": cross_check_model,
                "cross_check_controls": cross_check_controls,
                "refinement_field": refinement_field,
                "refinement_direction": refinement_direction,
                "max_refinement_steps": max_refinement_steps,
                "tl_mae_tolerance_db": tl_mae_tolerance_db,
                "tl_p95_tolerance_db": tl_p95_tolerance_db,
                "cross_check_median_tolerance_db": cross_check_median_tolerance_db,
                "allow_mode_cap_increase": allow_mode_cap_increase,
            },
        ).to_dict()

    @server.tool(name="run_placement_search", description=TOOL_DEFINITIONS[9]["description"])
    def _tool_run_placement_search(
        scene: dict[str, Any],
        candidate_source_depths_m: list[float],
        model: str | None = None,
        provider: str = "native",
        controls: dict[str, Any] | None = None,
        tl_threshold_db: float = 80.0,
        target_range_m: list[float] | None = None,
        target_depth_m: list[float] | None = None,
        objective: str = "min_shadow_fraction",
        verify_best: bool = False,
    ) -> dict[str, Any]:
        return dispatch_tool(
            "run_placement_search",
            {
                "scene": scene,
                "candidate_source_depths_m": candidate_source_depths_m,
                "model": model,
                "provider": provider,
                "controls": controls,
                "tl_threshold_db": tl_threshold_db,
                "target_range_m": target_range_m,
                "target_depth_m": target_depth_m,
                "objective": objective,
                "verify_best": verify_best,
            },
        ).to_dict()

    @server.tool(name="run_uq_sweep", description=TOOL_DEFINITIONS[10]["description"])
    def _tool_run_uq_sweep(
        scene: dict[str, Any],
        parameter_grid: dict[str, list[float]] | None = None,
        samples: list[dict[str, float]] | None = None,
        model: str | None = None,
        provider: str = "native",
        controls: dict[str, Any] | None = None,
        tl_threshold_db: float = 80.0,
        max_members: int = 64,
    ) -> dict[str, Any]:
        return dispatch_tool(
            "run_uq_sweep",
            {
                "scene": scene,
                "parameter_grid": parameter_grid,
                "samples": samples,
                "model": model,
                "provider": provider,
                "controls": controls,
                "tl_threshold_db": tl_threshold_db,
                "max_members": max_members,
            },
        ).to_dict()

    @server.tool(name="run_study", description=TOOL_DEFINITIONS[11]["description"])
    def _tool_run_study(
        study: dict[str, Any],
        output_dir: str | None = None,
    ) -> dict[str, Any]:
        return dispatch_tool("run_study", {"study": study, "output_dir": output_dir}).to_dict()

    @server.tool(name="compute_sensitivity", description=TOOL_DEFINITIONS[12]["description"])
    def _tool_compute_sensitivity(
        scene: dict[str, Any],
        parameters: list[str] | None = None,
        model: str | None = None,
        provider: str = "native",
        controls: dict[str, Any] | None = None,
        relative_step: float = 1.0e-4,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "scene": scene,
            "model": model,
            "provider": provider,
            "controls": controls,
            "relative_step": relative_step,
        }
        if parameters is not None:
            payload["parameters"] = parameters
        return dispatch_tool("compute_sensitivity", payload).to_dict()

    @server.tool(name="build_scene_from_ocean_data", description=TOOL_DEFINITIONS[13]["description"])
    def _tool_build_scene_from_ocean_data(
        ctd_table: list[dict[str, Any]] | None = None,
        ctd_csv_path: str | None = None,
        ocean_nc_path: str | None = None,
        bathymetry_nc_path: str | None = None,
        lat_deg: float | None = None,
        lon_deg: float | None = None,
        lat_bounds: list[float] | None = None,
        lon_bounds: list[float] | None = None,
        formula: str = "mackenzie",
        frequency_hz: float = 100.0,
        water_depth_m: float | None = None,
        bottom_c_p_mps: float = 1800.0,
        bottom_density_g_cm3: float = 1.8,
        bottom_attenuation_p_db_per_lambda: float = 0.5,
        source_depths_m: list[float] | None = None,
        receiver_depths_m: list[float] | None = None,
        range_min_m: float = 500.0,
        range_max_m: float = 10000.0,
        range_step_m: float = 250.0,
        name: str = "real_ocean_scene",
    ) -> dict[str, Any]:
        return dispatch_tool(
            "build_scene_from_ocean_data",
            {
                "ctd_table": ctd_table,
                "ctd_csv_path": ctd_csv_path,
                "ocean_nc_path": ocean_nc_path,
                "bathymetry_nc_path": bathymetry_nc_path,
                "lat_deg": lat_deg,
                "lon_deg": lon_deg,
                "lat_bounds": lat_bounds,
                "lon_bounds": lon_bounds,
                "formula": formula,
                "frequency_hz": frequency_hz,
                "water_depth_m": water_depth_m,
                "bottom_c_p_mps": bottom_c_p_mps,
                "bottom_density_g_cm3": bottom_density_g_cm3,
                "bottom_attenuation_p_db_per_lambda": bottom_attenuation_p_db_per_lambda,
                "source_depths_m": source_depths_m,
                "receiver_depths_m": receiver_depths_m,
                "range_min_m": range_min_m,
                "range_max_m": range_max_m,
                "range_step_m": range_step_m,
                "name": name,
            },
        ).to_dict()

    @server.resource("acoustics://models/catalog")
    def _res_models() -> str:
        return read_resource("acoustics://models/catalog")

    @server.resource("acoustics://models/capabilities")
    def _res_capabilities() -> str:
        return read_resource("acoustics://models/capabilities")

    @server.resource("acoustics://benchmarks/list")
    def _res_benchmarks() -> str:
        return read_resource("acoustics://benchmarks/list")

    @server.resource("acoustics://status/limitations")
    def _res_limitations() -> str:
        return read_resource("acoustics://status/limitations")

    return server


def serve_mcp(*, transport: str = "stdio") -> int:
    """Start the acoustics-agent MCP server over stdio (or supported FastMCP transport)."""
    server = create_mcp_server()
    server.run(transport=transport)
    return 0
