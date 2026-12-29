# CLAUDE.md - Development Guidelines for `acoustics-agent` (`v2.2.0`)

This document provides instructions for AI assistants and developers working on the `acoustics-agent` codebase.

## Build & Test Commands
- **Static Syntax Check**: `flake8 --select=E9,F63,F7,F82 pyacoustics/`
- **Core Unit Tests**: `python -m pytest tests/unit/test_cli.py tests/unit/test_agent_tools.py tests/unit/test_auto_verify.py tests/unit/test_agent_workflows.py tests/unit/test_sensitivity.py tests/unit/test_ocean_data.py -q`
- **Cross-Model Benchmark**: `python -m tools.benchmark_forward_models`
- **Documentation Link Check**: `python tools/check_documentation.py`
- **Install in Dev Mode**: `pip install -e ".[dev,mcp]"`

## Code Style & Standards
- **Naming**: Use `snake_case` for functions/variables and `PascalCase` for classes.
- **Typing**: Use Python 3.10+ type hints.
- **Physics Core**: Hot numerical kernels in `pyacoustics/solvers/` use **Numba** (`@njit` / `@njit(parallel=True)` + `prange`).
  - Avoid creating Python objects (classes/dicts) inside jitted functions.
  - Keep parallel kernels cross-platform (macOS / Windows / Linux, FP64, thread-private buffers, deterministic reduction).
- **Configuration**: Use `dataclasses` in `pyacoustics/schema.py`. Keep core dependencies lightweight (optional extras such as `.[mcp]` belong in `pyproject.toml` `[project.optional-dependencies]`).
- **Layer Decoupling**: Never import LLM SDKs or prompts into `pyacoustics/solvers/` or `pyacoustics/forward.py`.

## Architecture Overview
- **Physics Core**: `pyacoustics/solvers/`, `pyacoustics/forward.py`, `pyacoustics/models.py`, `pyacoustics/sensitivity.py`, `pyacoustics/ocean_data.py`.
- **Agent Tooling & MCP**: `pyacoustics/agent_tools/` and `pyacoustics/mcp/server.py` (14 tools + 4 read-only resources).
- **CLI & Host Skill**: `pyacoustics/cli.py` (`run`, `tools`, `mcp`, `study`) and `skills/SKILL.md`.
