# Changelog

## v2.2.0 — 2026-12-29

### Real Ocean Environmental Data Ingestion (Direction 2)
- Add `pyacoustics/ocean_data.py` (zero new hard dependencies):
  - Standard seawater sound-speed equations: `mackenzie_sound_speed` (Mackenzie 1981) and `unesco_sound_speed` (Chen & Millero 1977 / UNESCO 1983 with hydrostatic pressure conversion).
  - CTD/SSP ingestion (`profile_from_ctd_table`, `load_ctd_csv`, `load_ocean_netcdf_profile` via built-in `scipy.io.netcdf_file` or optional `netCDF4`) with automatic sorting, deduplication, and `z=0 m` surface anchoring.
  - GEBCO/ETOPO NetCDF bathymetry slicing (`load_bathymetry_netcdf`) with automatic negative-elevation detection and WGS84 tangent-plane metric projection into `Bathymetry3DModel`.
- Add `build_scene_from_ocean_data` agent tool (`pyacoustics/agent_tools/ocean_ingest.py`) and register as the 14th MCP tool in `pyacoustics.mcp.server` & JSON CLI, directly feeding validated real-ocean scenes into `run_forward`, `run_auto_verify`, `run_placement_search`, `run_uq_sweep`, and `compute_sensitivity`.
- Add `tests/unit/test_ocean_data.py` (wired into CI).

## v2.1.0 — 2026-12-29

### Forward-to-Inversion Sensitivity & Jacobian Backend (Direction 1)
- Add `pyacoustics/sensitivity.py`: `compute_forward_sensitivity` (built on `PreparedForwardSession` with physically bounded central-difference perturbations) and `SensitivityForwardModel` wrapper fulfilling `ForwardOutput.JACOBIAN` (`dP/dp`) and `ForwardOutput.SENSITIVITY` (`dTL/dp`) for any registered `ForwardModel` (Kraken, OAST, RAMGeo, GAMA, Bellhop, SNAP).
- Add `compute_sensitivity` agent tool (`pyacoustics/agent_tools/sensitivity_tool.py`), MCP tool (13th tool), JSON CLI support, and `run_study(kind="sensitivity")`, producing dimensionless parameter identifiability rankings (`normalized_sensitivity_rms_db`, `normalized_jacobian_l2`) and `recommended_inversion_parameters` for downstream `inversion-agent` workflows.
- Add `tests/unit/test_sensitivity.py` (wired into CI) verifying contract validation, analytical chain-rule consistency (`dTL/dp == (-20/ln10)*Re((dP/dp)/P)` `< 1e-3`), and step-size stability.

## v2.0.0 — 2026-12-29

### Physics-Aware Agent Engine Milestone (Roadmap Phase 1–3 Complete)
- **Goal-driven exploration & UQ workflows (`pyacoustics/agent_tools/workflows.py`)**:
  - `run_placement_search`: uses `PreparedForwardSession` to sweep candidate source depths over configurable range/depth target windows, minimizing shadow fraction or median/mean TL, with optional `verify_best` auto-verification.
  - `run_uq_sweep`: evaluates Cartesian `parameter_grid` or explicit `samples` ensembles via `PreparedForwardSession` (with `max_members` budget guard), reporting global/cell P10/P50/P90 quantiles, P90–P10 spread, std, and best/worst shadow fractions.
  - `run_study`: executes declarative YAML/JSON/dict studies (`placement_search`, `uq_sweep`, `auto_verify`, `compare_models`, `forward`) and writes reproducible evidence bundles (`study_spec.json`, `result.json`, `report.md`) anchored to `execution_receipt`.
- **CLI & MCP completion**:
  - Add `acoustics-agent study <spec.yaml|json> [--output-dir <dir>] [--json]`.
  - Register `run_placement_search`, `run_uq_sweep`, and `run_study` in `pyacoustics.mcp.server` (12 MCP tools + 4 read-only resources total).
- **Breaking / cleanup milestone**:
  - Archive legacy single-model prototype scripts `skills/make_env.py`, `skills/run_sim.py`, and `skills/plot_sim.py` to `archive/legacy_skills/` (superseded by `pyacoustics.agent_tools`, `pyacoustics.mcp`, `acoustics-agent tools/study`, and `skills/SKILL.md`); remove `skills` from Python package distribution list in `pyproject.toml`.
  - All `pyacoustics.solvers`, `pyacoustics.forward`, and `PreparedForwardSession` APIs remain 100% backwards-compatible for downstream consumers (`inversion-agent`, `acoustics-agent-web`).

## v1.4.0 — 2026-12-29

### Physics Self-Verification & Cross-Model Audit Loop (Roadmap Phase 2)
- Add `pyacoustics/agent_tools/capabilities.py`: machine-readable `MODEL_CAPABILITY_RULES` registry (physics families, shared-kernel groups, default refinement axes, asymptotic $H/\lambda$ & verified frequency bounds, known limitations) plus `is_independent_cross_check`, `are_physically_orthogonal`, `select_orthogonal_cross_check`, and `get_model_capabilities`.
- Add `pyacoustics/agent_tools/verify.py`: closed-loop `run_auto_verify` tool combining pre-flight `validate_scene`, iterative single-model refinement (with automatic `max_modes` truncation retry), kernel-independent orthogonal cross-model verification (auto-replacing shared-kernel pairs like OAST/ORCA or SNAP/PROSIM with explicit warnings), and honest confidence verdicts (`verified`, `divergent`, `budget_exhausted`).
- Expose `get_model_capabilities` and `run_auto_verify` in `pyacoustics.mcp.server` (`TOOL_DEFINITIONS`, `dispatch_tool`, FastMCP) and JSON CLI, plus read-only MCP resource `acoustics://models/capabilities`.
- Add `tests/unit/test_auto_verify.py` (wired into CI) covering `verified`, `divergent`, `budget_exhausted`, and shared-kernel replacement guardrails.

## v1.3.0 — 2026-12-29

### Agent-Ready Tooling Layer & MCP Server (Roadmap Phase 1)
- Add `pyacoustics.agent_tools` (Layer 2, zero LLM dependencies):
  - `contracts.py`: canonical `ToolResult`, self-correctable `ToolError` (`error_code`, `cause`, `suggested_fixes`), and `classify_exception`.
  - `scene.py`: `list_models`, `list_benchmarks`, `build_scene`, deterministic physics pre-flight checker `validate_scene` ($H/\lambda$, critical angle, SSP/grid bounds, known audit cautions), and physics-aware `recommend_solvers`.
  - `features.py`: deterministic `extract_field_features` compressing TL/pressure/modes/arrivals into receipt-anchored JSON summaries (TL quantiles, shadow-zone fraction & bounding box, convergence-zone peaks, mode truncation warnings, RMS delay spread).
  - `runner.py`: `run_forward`, `compare_models`, and `run_refinement_study_tool` (wrapping `pyacoustics.convergence.run_refinement_study`).
- Add `pyacoustics.mcp` (`server.py`): protocol-neutral tool/resource registry (`dispatch_tool`, `read_resource`) and optional FastMCP server (`create_mcp_server`, `serve_mcp`, optional dependency `acoustics-agent[mcp]`).
- Extend CLI (`pyacoustics/cli.py`) with `acoustics-agent tools list [--json]`, `acoustics-agent tools call <name> --args '<json>'`, and `acoustics-agent mcp serve [--transport stdio]`.
- Add host-agent skill guide `skills/SKILL.md` and unit test suite `tests/unit/test_agent_tools.py` (wired into CI).

## v1.2.2 — 2026-12-29

### Cross-platform multi-core FP64 Bellhop3D parallelization
- Add `pyacoustics/solvers/bellhop3d/parallel.py` (`trace_and_accumulate_receiver_grid_3d_parallel`): fused Numba `@njit(parallel=True)` + `prange` ray-tracing and polar receiver-grid Gaussian beam accumulator with strided ray assignment, thread-private FP64 ray workspaces, non-throwing divergence flags, and deterministic chunked reduction (works natively across macOS, Windows, and Linux with zero new dependencies).
- Refactor `pyacoustics/solvers/bellhop3d/beam.py` to share `_accumulate_single_ray_receiver_grid_3d` across serial, standalone parallel (`compute_pressure_field_receiver_grid_3d_parallel`), and fused parallel paths.
- Add `PyBellhop3D.compute_receiver_grid_pressure(..., parallel=True, num_threads=None)` in `pyacoustics/solvers/bellhop3d/core.py` and enable it by default in `pyacoustics/simulation.py` (with `PYACOUSTICS_BELLHOP3D_PARALLEL=0` serial fallback).
- Add `tests/unit/test_bellhop3d_parallel.py` to CI (`.github/workflows/ci.yml`), verifying coherent/incoherent/semicoherent parity (`rel_L2 = 3.773e-16 < 1e-13`) and `num_threads` restoration.
- Benchmark on Apple M5 (10 cores, Numba `tbb`, FP64):
  - `pekeris100` (`1001×41 = 41,041` rays): `17.470 s -> 2.328 s` (`7.5×` vs serial, `12.5×` vs `1.2.0.dev0` `29.06 s`).
  - `munk50` (`501×21 = 10,521` rays): `67.933 s -> 7.303 s` (`9.3×` vs serial, `~12.6×` vs `1.2.0.dev0`).

## v1.2.1 — 2026-12-29

### P0: Version hygiene, static checks, CI & Docker portability
- Bump package version to `1.2.1` and synchronize `pyproject.toml`, `pyacoustics/__init__.py`, and editable installation metadata; add a regression check in `tests/unit/test_cli.py` asserting `pyacoustics.__version__ == pyproject.toml`.
- Add `acoustics-agent --version` CLI flag.
- Fix 4 `flake8` `F821` undefined-name (`Any`) annotations in `pyacoustics/models.py` and `pyacoustics/solvers/gama.py`.
- Expand `.github/workflows/ci.yml` with a `flake8 --select=E9,F63,F7,F82 pyacoustics/` gate, `acoustics-agent --version` verification, and broader unit test coverage (25 unit test modules, including `test_cli.py`, `test_config.py`, `test_s1_supplemental_reference.py`, and the core Bellhop3D suite).
- Make Debian/PyPI mirrors in `Dockerfile` optional build arguments (`APT_MIRROR`, `PIP_INDEX_URL`) instead of hardcoded regional mirrors.

### P1: Native Bellhop3D ray-tracing performance & consolidated 1.2.x solver updates
- Eliminate per-ray `100,001`-element zero-fill allocations (~16.8 MB/ray) in `pyacoustics/solvers/bellhop3d/tracer.py` and `pyacoustics/solvers/bellhop3d/core.py` via reusable pre-allocated `workspace` buffers (`np.empty`), yielding a ~21.6× speedup on `PyBellhop3D.run_ray_tracing` (2,211-ray benchmark: `1.251 s -> 0.058 s`) with bit-for-bit identical trajectories.
- Consolidate prior `1.2.0.dev0` milestones: SAGA forward-solver unification (`oases`, `orca`, `gama`, `snap`, `snaprd`, `prosim`, `popp`, `ramgeo`, `tpem`), `GPL-3.0-or-later` licensing, `PreparedForwardSession`, GAMA Phase 1–2 stratified multicycle 3-leg slowness solver, and Bellhop3D `1.0e-3` horizontal grazing dynamic-matrix guard (`A3` items 1–2).

### Known open items (retained transparently)
- `A3` (partial): upstream AT-2026 `1600 m/s` grain-size `MAE = 0.002944 dB > 1e-4 dB` and 2 strict 3D province complex-field L2 (`0.001391 / 0.001416 > 1e-3`) remain open under original thresholds (supplemental approved S1 references pass).
- `A5` (pending): RAMGeo 1000 Hz depth-axis refinement and 4-frequency weak-form PE productization remain open.
- Cross-repo `inversion-agent/tests/test_orca.py`: 2 pre-existing legacy assertions from upstream `39f1eb7` phase/oracle convention changes remain tracked in the audit.

## v1.1.0 — 2026-10-18

- Expose optional `KrakenControls.phase_speed_limits=(min_mps, max_mps)` through the common forward-model interface. The interval controls root discovery; `max_modes` only caps the discovered modes used for synthesis and delivery.
- Report the available mode count and whether the field mode cap was applied. Reject invalid search intervals before solving.
- Preserve the existing default search interval and asymptotic radial synthesis for compatibility.
- Align runtime dependency declarations and require setuptools 77.0.3 or newer for the existing package metadata format.

### B02 validation and configuration

The original Pekeris100 physical input, all 588 receivers, and acceptance thresholds are unchanged. The qualified configuration is:

```python
from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import ForwardRequest
from pyacoustics.models import create_forward_model

model = create_forward_model(
    "kraken", depth_step_m=0.125, max_modes=1000,
    phase_speed_limits=(1500.0, 20000.0), radial_transform="hankel")
result = model.run(ocean_case("pekeris100"), ForwardRequest.coherent_field())
```

The expanded search finds 27 discrete modes instead of 15. Against the frozen qualified reference, full-grid complex relative L2 is approximately 9.3084e-5 (threshold 1e-3). The original default configuration still fails this B02 complex-field threshold. Existing root, normalization, and Hankel kernels are unchanged.

The regression fixture is synthetic benchmark output, generated independently of native Kraken modes. It contains no measured research data or external executable. The original local qualification record remains identified in its manifest.

This version number does not certify a complete continuous spectrum, shorter ranges, other physical environments, full AT/SAGA parity, or a public release. Historical numerical failures remain open. Large local research artifacts and unrelated pending numerical changes are excluded from this commit.
