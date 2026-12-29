---
name: acoustics-agent
description: Deterministic underwater acoustic simulation, physics pre-flight validation, adaptive solver routing, field feature extraction, and refinement studies via pyacoustics MCP server or JSON CLI.
---

# acoustics-agent Host Agent Skill (`v2.2.0`)

Use `acoustics-agent` as a deterministic, receipt-anchored underwater acoustics engine. Never guess transmission loss (TL), shadow zones, convergence zones, or mode counts from prose or plots—always call the structured tools and cite their returned `receipt` and numeric metrics.

## Access Modes

1. **MCP Server (recommended for MCP-capable hosts)**:
   ```bash
   pip install -e ".[mcp]"
   acoustics-agent mcp serve
   ```
   Exposes 14 tools: `list_models`, `list_benchmarks`, `get_model_capabilities`, `validate_scene`, `recommend_solvers`, `run_forward`, `compare_models`, `run_refinement_study`, `run_auto_verify`, `run_placement_search`, `run_uq_sweep`, `run_study`, `compute_sensitivity`, `build_scene_from_ocean_data`, and 4 read-only resources (`acoustics://models/catalog`, `acoustics://models/capabilities`, `acoustics://benchmarks/list`, `acoustics://status/limitations`).

2. **Structured JSON CLI & Declarative Studies (zero extra dependencies, works offline anywhere)**:
   ```bash
   acoustics-agent tools list --json
   acoustics-agent tools call validate_scene --args '{"scene": {"benchmark": "pekeris100"}}'
   acoustics-agent tools call run_auto_verify --args '{"scene": {"benchmark": "pekeris100"}}'
   acoustics-agent study study.yaml --output-dir scratch/study_out --json
   ```

## Recommended Agent Workflow

1. **Discover & Validate**: Call `validate_scene` first to verify physical units (`Hz`, `m`, `m/s`, `g/cm^3`), $H/\lambda$ regime, critical angle, and sampling bounds.
2. **Route Solvers**: Call `recommend_solvers` with required `outputs` (`tl`, `pressure`, `modes`, `arrivals`, `rays`), `range_dependent`, `is_3d`, and `accuracy`.
3. **Run & Extract**: Call `run_forward` (returns structured `tl_features`, `mode_features`, `arrival_features`, warnings, and `execution_receipt` hashes).
4. **Verify**: Use `run_refinement_study` for single-axis convergence checks and `compare_models` to cross-check physically orthogonal solvers (e.g. `kraken` vs `oast` or `gama` vs `bellhop`).
5. **Self-Correct on Error**: If `ok` is `false`, inspect `error.error_code`, `error.cause`, and `error.suggested_fixes` before retrying.

## Mandatory Guardrails

- Always respect model limitations returned by `list_models` / `acoustics://status/limitations`:
  - `oasr`, `popp`, and `tpem` are specialized reflection/reverberation/EM models, not underwater propagation TL.
  - `ramgeo` 1000 Hz deep-ocean Munk depth convergence remains an open audit item (`A5`).
  - `snap`/`snaprd`/`prosim` sum bound poles only and omit shadow-zone leaky/continuum energy.
  - `orca` common fluid branch shares `oast` and `prosim` shares `snaprd`; do not treat shared kernels as independent oracles.
