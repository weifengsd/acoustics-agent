"""Command-line interface for running pyacoustics simulations."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Sequence

from pyacoustics import __version__


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="acoustics-agent",
        description="Run pyacoustics simulations, agent tools, and MCP server.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run a simulation config.")
    run_parser.add_argument("config", type=Path, help="Path to a YAML simulation config.")
    run_parser.add_argument(
        "--mode",
        choices=("native", "legacy"),
        default="native",
        help="Use the native Python solver or legacy Acoustics Toolbox executables.",
    )
    run_parser.add_argument(
        "--at-bin-path",
        type=Path,
        help="Directory containing optional Acoustics Toolbox executables for legacy mode.",
    )
    run_parser.add_argument("--ray-output", type=Path, help="Write AT-compatible ray output.")
    run_parser.add_argument("--tl-output", type=Path, help="Write a transmission-loss plot.")
    run_parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip plotting even when the selected solver can produce a default plot.",
    )

    tools_parser = subparsers.add_parser("tools", help="Inspect and invoke structured agent tools.")
    tools_sub = tools_parser.add_subparsers(dest="tools_command", required=True)

    tools_list = tools_sub.add_parser("list", help="List available structured agent tools.")
    tools_list.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON schema definitions.")

    tools_call = tools_sub.add_parser("call", help="Invoke a structured agent tool with JSON arguments.")
    tools_call.add_argument("name", help="Tool name (run `acoustics-agent tools list` to inspect).")
    tools_call.add_argument(
        "--args",
        default="{}",
        help="JSON object string of tool arguments (default: '{}').",
    )

    mcp_parser = subparsers.add_parser("mcp", help="Run the Model Context Protocol (MCP) server.")
    mcp_sub = mcp_parser.add_subparsers(dest="mcp_command", required=True)
    mcp_serve = mcp_sub.add_parser("serve", help="Start the acoustics-agent MCP server.")
    mcp_serve.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )

    study_parser = subparsers.add_parser(
        "study",
        help="Run a declarative task-level study (YAML/JSON) and emit an evidence bundle.",
    )
    study_parser.add_argument("spec", type=Path, help="Path to a YAML or JSON study specification.")
    study_parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory to write study_spec.json, result.json, and report.md.",
    )
    study_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print full structured JSON result to stdout.",
    )
    return parser


def _configure_cli_cache_dirs() -> None:
    cache_root = Path(tempfile.gettempdir()) / "acoustics-agent-cache"
    mpl_config_dir = cache_root / "matplotlib"
    xdg_cache_dir = cache_root / "xdg"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    xdg_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache_dir))


def _run_simulation(args: argparse.Namespace) -> int:
    _configure_cli_cache_dirs()

    from pyacoustics.simulation import Simulation

    sim = Simulation(
        args.config,
        external_bin_path=str(args.at_bin_path) if args.at_bin_path else None,
        mode=args.mode,
    )
    result = sim.run(mode=args.mode, save_ray_path=str(args.ray_output) if args.ray_output else None)

    if args.tl_output is not None:
        args.tl_output.parent.mkdir(parents=True, exist_ok=True)
        sim.plot_tl(str(args.tl_output))
    elif not args.no_plot and args.ray_output is None and getattr(sim.config.solver, "type", None) == "bellhop":
        # Keep the CLI side-effect light by not opening an interactive window.
        pass

    solver_type = getattr(sim.config.solver, "type", "unknown")
    result_count = len(result) if hasattr(result, "__len__") else 1
    print(f"Completed {solver_type} simulation: {args.config} ({result_count} result item(s))")
    if args.ray_output is not None:
        print(f"Ray output: {args.ray_output}")
    if args.tl_output is not None:
        print(f"TL plot: {args.tl_output}")
    return 0


def _run_tools_command(args: argparse.Namespace) -> int:
    from pyacoustics.mcp.server import TOOL_DEFINITIONS, dispatch_tool

    if args.tools_command == "list":
        if args.as_json:
            print(json.dumps(TOOL_DEFINITIONS, ensure_ascii=False, indent=2))
        else:
            for item in TOOL_DEFINITIONS:
                print(f"{item['name']}: {item['description']}")
        return 0
    if args.tools_command == "call":
        try:
            payload = json.loads(args.args)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON passed to --args: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("--args must decode to a JSON object")
        result = dispatch_tool(args.name, payload)
        print(result.to_json())
        return 0 if result.ok else 1
    raise ValueError(f"Unknown tools command: {args.tools_command}")


def _run_mcp_command(args: argparse.Namespace) -> int:
    from pyacoustics.mcp.server import serve_mcp

    if args.mcp_command == "serve":
        return serve_mcp(transport=args.transport)
    raise ValueError(f"Unknown mcp command: {args.mcp_command}")


def _run_study_command(args: argparse.Namespace) -> int:
    from pyacoustics.agent_tools import run_study

    result = run_study(args.spec, output_dir=args.output_dir)
    if args.as_json:
        print(result.to_json())
    else:
        status = "OK" if result.ok else "FAILED"
        kind = result.data.get("kind", "unknown")
        print(f"[{status}] study ({kind}): {args.spec}")
        if result.data.get("artifacts"):
            print(f"Report: {result.data['artifacts'].get('report_md')}")
        if not result.ok and result.error is not None:
            print(f"Error ({result.error.error_code}): {result.error.message}")
    return 0 if result.ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""

    args = _build_arg_parser().parse_args(argv)
    if args.command == "run":
        return _run_simulation(args)
    if args.command == "tools":
        return _run_tools_command(args)
    if args.command == "mcp":
        return _run_mcp_command(args)
    if args.command == "study":
        return _run_study_command(args)
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
