# Forward & Agent API Reference (`v2.2.0`)

## 1. Core Forward Contracts (`pyacoustics.forward`, `pyacoustics.models`)

- **`ForwardScenario`**: Immutable physical scene container (`environment`, `source`, `receivers`, `frequency_hz`, `run_grid`, `name`).
- **`ForwardOutput`**: Canonical output enum:
  - `PRESSURE` (`"pressure"`), `TRANSFER_FUNCTION` (`"transfer_function"`), `TL` (`"transmission_loss"`), `INTENSITY` (`"intensity"`)
  - `ARRIVALS` (`"arrivals"`), `MODES` (`"modes"`), `RAYS` (`"rays"`)
  - `JACOBIAN` (`"jacobian"`), `SENSITIVITY` (`"sensitivity"`)
- **`ForwardRequest`**: Declares requested `frozenset[ForwardOutput]` (helper constructors: `ForwardRequest.coherent_field()`, etc.).
- **`ForwardResult`**: Validated delivery container with coordinate axes, requested arrays, `diagnostics`, and `provenance["execution_receipt"]` (`input_sha256`, `controls_sha256`, `output_sha256`).
- **`PreparedForwardSession`**: Pre-bound forward evaluation session accepting scalar parameter updates along dotted paths (e.g. `source.depths[0]`, `environment.bottom.c_p`) for fast repeated sweeps.
- **`create_forward_model(model_name, provider="native", **controls)`**: Unified factory for `bellhop`, `kraken`, `snap`, `snaprd`, `prosim`, `ramgeo`, `oast`, `orca`, `gama`, and `bellhop3d`.

---

## 2. Convergence & Sensitivity (`pyacoustics.convergence`, `pyacoustics.sensitivity`)

- **`run_refinement_study(scenario, models, axis, criteria)`**: Executes explicit monotonic refinement levels on a fixed scene and reports `sampled_stable` (requires the last two adjacent comparisons to satisfy all `FieldTolerance` criteria).
- **`compute_forward_sensitivity(model, scenario, parameter_names, *, relative_step=1e-4)`**: Computes physically bounded central-difference `jacobian` (`dP/dp`, `complex128`) and `sensitivity_tl_db` (`dTL/dp`, `float64`) plus dimensionless identifiability norms.
- **`SensitivityForwardModel(base_model, parameter_names)`**: `ForwardModel` wrapper fulfilling `ForwardOutput.JACOBIAN` and `ForwardOutput.SENSITIVITY` for any registered solver.

---

## 3. Real Ocean Data (`pyacoustics.ocean_data`)

- **`mackenzie_sound_speed(T, S, z)`** & **`unesco_sound_speed(T, S, z, latitude_deg=30.0)`**: Standard seawater sound-speed equations (m/s).
- **`profile_from_ctd_table` / `load_ctd_csv` / `load_ocean_netcdf_profile`**: Parse CTD/SSP casts into validated `OceanProfile` objects (sorted, deduplicated, surface-anchored at `z=0 m`).
- **`load_bathymetry_netcdf`**: Slice GEBCO/ETOPO NetCDF bathymetry grids by `(lat_bounds, lon_bounds)` and project into local metric `Bathymetry3DModel`.

---

## 4. Agent Tools & MCP Server (`pyacoustics.agent_tools`, `pyacoustics.mcp`)

Every tool returns a canonical `ToolResult(ok, tool, data, warnings, error, receipt)` with self-correctable `ToolError(error_code, message, cause, suggested_fixes)`.

### Registered MCP Tools (14)

| Tool | Purpose |
| :--- | :--- |
| `list_models` | List all 14 registered models, providers, and known limitations |
| `list_benchmarks` | List built-in canonical ocean benchmarks (`pekeris100`, `munk50`) |
| `get_model_capabilities` | Machine-readable physics families, shared-kernel groups, refinement axes, and bounds |
| `build_scene_from_ocean_data` | Convert CTD CSV/table or NetCDF ocean + GEBCO bathymetry into a validated scene |
| `validate_scene` | Deterministic pre-flight physics & sampling checks ($H/\lambda$, critical angle, bounds) |
| `recommend_solvers` | Select primary & orthogonal cross-check solvers with controls and rationale |
| `run_forward` | Execute a `ForwardModel`, extract field features, and return `execution_receipt` |
| `compare_models` | Pairwise TL MAE/median/P95/max and complex-pressure L2 across multiple solvers |
| `run_refinement_study` | Single-axis numerical refinement study via `pyacoustics.convergence` |
| `run_auto_verify` | Closed-loop auto-refinement + kernel-independent orthogonal cross-check (`verified` / `divergent` / `budget_exhausted`) |
| `run_placement_search` | Source-depth optimization via `PreparedForwardSession` over target range/depth windows |
| `run_uq_sweep` | Parameter ensemble uncertainty quantification (P10/P50/P90 quantiles, spread, worst-case shadow) |
| `compute_sensitivity` | Dimensionless geoacoustic sensitivity & identifiability ranking for inversion |
| `run_study` | Declarative YAML/JSON task runner emitting `study_spec.json`, `result.json`, and `report.md` |

### Read-Only MCP Resources (4)

- `acoustics://models/catalog`
- `acoustics://models/capabilities`
- `acoustics://benchmarks/list`
- `acoustics://status/limitations`
