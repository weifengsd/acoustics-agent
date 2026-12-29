# `acoustics-agent` Technical Whitepaper: A Physics-Aware Agent Engine for Auditable Underwater Acoustic Simulation

> **Version**: `acoustics-agent v2.2.0`
> **Author**: Wei Feng (冯玮)
> **Date**: 2026-12-29
> **License**: `GPL-3.0-or-later`
> **Homepage**: [http://uacomm.com](http://uacomm.com) · **Repository**: [https://github.com/weifengsd/acoustics-agent](https://github.com/weifengsd/acoustics-agent)
> **Citation**: Wei Feng (2026). *acoustics-agent: Python-native underwater acoustic simulation & AI agent engine*. [http://uacomm.com](http://uacomm.com) (Source: [https://github.com/weifengsd/acoustics-agent](https://github.com/weifengsd/acoustics-agent))
> **Transparency Statement**: This whitepaper strictly distinguishes **implemented, empirically verified capabilities** from **open numerical and physical limitations**. Every benchmark metric is anchored to isolated measurements under declared scenes and controls; single-scene parity is never extrapolated to full-domain certification.

---

## Abstract

Underwater acoustic propagation modeling has long suffered from fragmented legacy toolchains (Acoustics Toolbox, SAGA, OASES, RAM), steep operational barriers, and a lack of machine-auditable provenance. Meanwhile, connecting general-purpose Large Language Models (LLMs) directly to scientific simulation scripts introduces severe risks of physical hallucination—such as reading plots without numerical grounding, skipping mesh convergence checks, or mistaking shared-kernel solvers for independent cross-validation.

`acoustics-agent` (`v2.2.0`) is a Python-native underwater acoustic simulation and AI agent framework built around a **three-layer decoupled architecture**:

1. **Layer 1 — Deterministic Physics Core (zero LLM dependencies)**: Consolidates 14 registered underwater acoustic and SAGA-family forward models (`Bellhop`, `Bellhop3D`, `Kraken`, `OAST`, `ORCA`, `GAMA`, `RAMGeo`, `SNAP`, `SNAPRD`, `PROSIM`, plus specialized `OASR`, `POPP`, `TPEM` and external `Field3D`) under a model-neutral `ForwardModel` contract, with `PreparedForwardSession` reuse, SHA-256 `execution_receipt` provenance, cross-platform multi-core FP64 `Bellhop3D`, a `ForwardOutput.JACOBIAN`/`SENSITIVITY` derivative engine, and real ocean CTD/NetCDF/GEBCO ingestion.
2. **Layer 2 — Deterministic Agent Tooling & MCP Protocol**: Exposes **14 structured tools** and **4 read-only resources** via the Model Context Protocol (`acoustics-agent mcp serve`) and a zero-extra-dependency JSON CLI (`acoustics-agent tools list/call`), encoding physics pre-flight checks, adaptive solver routing, field feature compression, self-correctable error contracts, and closed-loop orthogonal verification (`run_auto_verify`).
3. **Layer 3 — Goal-Driven Orchestration & Ecosystem Integration**: Provides declarative study workflows (`acoustics-agent study`) for source placement optimization, environmental uncertainty quantification (UQ), and geoacoustic sensitivity ranking, outputting reproducible evidence bundles (`study_spec.json`, `result.json`, `report.md`).

---

## 1. Motivation and Core Challenges

### 1.1 Friction in Legacy Underwater Acoustics Toolchains

Classical underwater acoustic suites—such as the Acoustics Toolbox (AT) and SAGA—remain indispensable physical references, yet pose recurring barriers in modern automated research and engineering:

- **Heterogeneous formats and conventions**: Solvers rely on distinct text formats (`.env`, `.bty`, `.ati`, `.flp`, `.dat`, `ram.in`) with differing time-harmonic conventions ($e^{-i\omega t}$ vs $e^{+i\omega t}$), attenuation units ($\text{dB}/\lambda$, $\text{dB/km}$, $\text{Np/m}$), and source normalizations.
- **Expert-dependent validity domains**: High-frequency ray/beam models degrade in low-frequency waveguides ($H/\lambda < 5$) and caustics; bound-pole normal-mode solvers (`SNAP`) omit steep-angle leaky/continuum energy in deep-ocean shadow zones; wide-angle Padé PE (`RAMGeo`) is sensitive to depth discretization and Padé order at high frequencies.
- **Limited support for modern inversion and digital twins**: Wrapping external binaries incurs process/disk overhead and lacks unified multi-axis tensor outputs, parameter derivatives, and cryptographic execution receipts.

### 1.2 Preventing Physical Hallucination in AI-Driven Simulation

Allowing an LLM to write ad-hoc simulation scripts and visually inspect transmission-loss (TL) plots leads to three failure modes:
1. **Unchecked under-sampling** (e.g., mode truncation when `max_modes` is hit, or coarse ray/depth steps);
2. **False cross-validation** (comparing two models that share the same numerical kernel, such as `OAST` vs `ORCA`'s common fluid branch, or `SNAP` vs `PROSIM`);
3. **Ungrounded numerical claims** (estimating shadow zones, convergence-zone gains, or parameter sensitivities from raster images without array-level provenance).

`acoustics-agent` resolves these by keeping **all numerical computation, validation, and feature extraction 100% deterministic in Python/Numba**, while delegating only intent parsing, planning, tool orchestration, and synthesis to the host agent.

---

## 2. Three-Layer Decoupled Architecture

```mermaid
flowchart TD
    subgraph L3["Layer 3: Orchestration & Applications"]
        CLI["CLI: acoustics-agent run / tools / mcp / study"]
        HOST["Host Agents (Antigravity / Claude Code / Codex)"]
        DOWN["Downstream Apps (inversion-agent / web / digital twin)"]
    end

    subgraph L2["Layer 2: Deterministic Agent Tooling & MCP (Zero LLM SDKs)"]
        MCP["pyacoustics/mcp/server.py (14 Tools + 4 Resources)"]
        TOOLS["pyacoustics/agent_tools/ (validate / route / features / auto_verify / placement / UQ / sensitivity / ocean_ingest)"]
    end

    subgraph L1["Layer 1: Deterministic Physics Core (100% Offline Testable)"]
        CONTRACT["ForwardModel / PreparedForwardSession / Convergence / Sensitivity / OceanData"]
        SOLVERS["pyacoustics/solvers/ (Bellhop, Multi-Core FP64 Bellhop3D, Kraken, OAST, ORCA, GAMA, RAMGeo, SNAP...)"]
        RECEIPT["execution_receipt (Input / Controls / Output SHA-256)"]
    end

    CLI --> MCP
    HOST --> MCP
    MCP --> TOOLS
    TOOLS --> CONTRACT
    DOWN --> CONTRACT
    CONTRACT --> SOLVERS
    SOLVERS --> RECEIPT
```

---

## 3. Multi-Model Physics Core (Layer 1)

### 3.1 Registered Model Matrix (14 Models)

| Model | Physics Family | Providers | Common TL Scope | Kernel Independence & Key Boundaries |
| :--- | :--- | :--- | :---: | :--- |
| `bellhop` | 2D ray / Gaussian beam | `native`, `at` | Common 2D | High-frequency approximation; native requires unit water density `1.0 g/cm³`, no roughness |
| `bellhop3d` | 3D Gaussian beam | `native`, `at` | Canonical 3D (7-axis) | Cross-platform multi-core FP64 parallel (`v1.2.2+`); upstream AT-2026 strict gates tracked in Section 7 |
| `kraken` | Normal modes | `native`, `at` | Common 2D | Supports `phase_speed_limits`, `radial_transform="hankel"`, and typed `MODES` |
| `oast` | Wavenumber integration | `native` | Common 2D | Full-wave reference anchor (bound + continuum); supports `cf4` and streamed depth kernel |
| `gama` | Ray / eigenray hybrid | `native` | Common 2D | Isovelocity fast path + stratified 3-leg Snell-slowness multicycle solver (`cutdb=60 dB`) |
| `ramgeo` | Wide-angle Padé PE | `native` | Common 2D | Range-dependent PE; 1000 Hz deep-ocean depth-axis convergence remains open (`A5`) |
| `snap` | Complex bound modes | `native` | Common 2D | Bound poles only; omits deep-ocean shadow-zone leaky/continuum spectrum |
| `snaprd` | Adiabatic modes | `native` | Common 2D | Bit-identical to `snap` on range-independent scenes |
| `prosim` | Adiabatic modes | `native` | Common 2D | Common 2D path delegates to `snaprd` (shared kernel, not an independent oracle) |
| `orca` | Complex modes / spectrum | `native` | Common 2D | Common fluid branch shares `oast` (`-conj(OAST)`, not an independent oracle) |
| `field3d` | 3D modal synthesis | `at` (external) | External 3D | Requires external `field3d.exe`; no native Python 3D modal solver |
| `oasr` / `popp` / `tpem` | Reflection / Reverb / EM PE | legacy | Non-acoustic TL | Specialized physical outputs; never conflated with underwater acoustic propagation TL |

### 3.2 Contracts, `PreparedForwardSession`, and `execution_receipt`

- **`ForwardModel` & `ForwardResult`** ([pyacoustics/forward.py](../../pyacoustics/forward.py)): Enforces explicit `ForwardOutput` families (`PRESSURE`, `TRANSFER_FUNCTION`, `TL`, `INTENSITY`, `ARRIVALS`, `MODES`, `RAYS`, `JACOBIAN`, `SENSITIVITY`), coordinate integrity, finiteness, and logical array delivery budgets (default `256 MiB` / `10M` cells).
- **`PreparedForwardSession`**: Pre-binds a model, base scenario, and scalar parameter paths (e.g., `source.depths[0]`, `environment.bottom.c_p`) for low-overhead repeated evaluation across placement search, UQ sweeps, and sensitivity/inversion loops.
- **`execution_receipt`**: Every standard forward result carries cryptographic `input_sha256`, `controls_sha256`, and `output_sha256` digests for offline tamper detection and reproducibility.

### 3.3 Cross-Platform Multi-Core FP64 `Bellhop3D` (`v1.2.1`–`v1.2.2`)

To achieve high 3D throughput without requiring NVIDIA CUDA or sacrificing FP64 phase accuracy (Apple Silicon Metal GPUs lack hardware FP64), `Bellhop3D` uses a two-stage CPU optimization portable across **macOS, Windows, and Linux**:

1. **Reusable Ray Workspaces (`v1.2.1`)**: Eliminates per-ray `100,001`-element × 15-array zero-fill allocations (~`16.8 MB/ray`) in [tracer.py](../../pyacoustics/solvers/bellhop3d/tracer.py) and [core.py](../../pyacoustics/solvers/bellhop3d/core.py), accelerating single-core `run_ray_tracing` by **21.6×** (`1.251 s → 0.058 s` on 2,211 rays).
2. **Fused Multi-Core `prange` Kernel (`v1.2.2`)**: [parallel.py](../../pyacoustics/solvers/bellhop3d/parallel.py) fuses 3D ray tracing and polar receiver-grid Gaussian beam accumulation into a single `@njit(parallel=True)` kernel with strided `(azimuth, elevation)` assignment, thread-private ray workspaces and pressure buffers `local_p[chunk_idx]`, non-throwing divergence flags (safe across Windows threading layers), and deterministic fixed-order reduction. Controlled via `num_threads` or `PYACOUSTICS_BELLHOP3D_PARALLEL=0`.

### 3.4 Derivative Engine (`v2.1.0`) and Real Ocean Data Ingestion (`v2.2.0`)

- **Jacobian & TL Sensitivity** ([pyacoustics/sensitivity.py](../../pyacoustics/sensitivity.py)): `compute_forward_sensitivity` and `SensitivityForwardModel` deliver contract-validated complex `dP/dp` (`ForwardOutput.JACOBIAN`) and real `dTL/dp` (`ForwardOutput.SENSITIVITY`) for any registered `ForwardModel`, plus dimensionless identifiability metrics (`normalized_sensitivity_rms_db`, `normalized_jacobian_l2`) for downstream `inversion-agent` workflows.
- **Real Ocean Data Ingestion** ([pyacoustics/ocean_data.py](../../pyacoustics/ocean_data.py)): Implements **Mackenzie (1981)** and **UNESCO 1983 / Chen & Millero (1977)** seawater sound-speed equations, CSV/TSV and NetCDF CTD/SSP readers (built-in `scipy.io.netcdf_file` + optional `netCDF4`), and GEBCO/ETOPO NetCDF bathymetry slicing with automatic negative-elevation conversion and WGS84 tangent-plane metric projection into `Bathymetry3DModel`.

---

## 4. Physics-Aware Agent Tooling & Anti-Hallucination Loop (Layers 2–3)

`pyacoustics/mcp/server.py` exposes **14 deterministic tools** and **4 read-only resources** (`acoustics://models/catalog`, `acoustics://models/capabilities`, `acoustics://benchmarks/list`, `acoustics://status/limitations`):

| Stage | Tools | Role |
| :--- | :--- | :--- |
| Discovery & Ingestion | `list_models`, `list_benchmarks`, `get_model_capabilities`, `build_scene_from_ocean_data` | Query capability/limitation rules and convert real CTD/NetCDF/GEBCO data into validated scenes |
| Pre-Flight & Routing | `validate_scene`, `recommend_solvers` | Check $H/\lambda$, critical angle, SSP/grid bounds, and select orthogonal primary/cross-check solvers |
| Execution & Features | `run_forward`, `compare_models`, `run_refinement_study` | Run models, compress TL/shadow/CZ/mode/arrival features, and execute single-axis refinement |
| Auto-Verification | `run_auto_verify` | Iterative refinement + `max_modes` retry + kernel-independent orthogonal cross-check (`verified` / `divergent` / `budget_exhausted`) |
| Goal-Driven Workflows | `run_placement_search`, `run_uq_sweep`, `compute_sensitivity`, `run_study` | Source depth optimization, ensemble UQ quantiles, inversion sensitivity ranking, and evidence bundles |

---

## 5. Benchmarks, Accuracy, and Performance

### 5.1 Cross-Model TL Comparison (`pekeris100` 588 cells & `munk50` 597 cells)

Measured under identical physical inputs and receiver grids (full report: [forward_tl_comparison_2026_12_06/report.md](../benchmarks/forward_tl_comparison_2026_12_06/report.md); all listed models achieved `finite_fraction = 1.0000`):

| Model [Provider] | `pekeris100` Median TL (dB) | `pekeris100` vs `oast[native]` (Med / P95 / RMSE, dB) | `munk50` Median TL (dB) | `munk50` vs `oast[native]` (Med / P95 / RMSE, dB) |
| :--- | ---: | :---: | ---: | :---: |
| `oast[native]` | 64.68 | 0.000 / 0.000 / 0.000 | 84.69 | 0.000 / 0.000 / 0.000 |
| `orca[native]` (shared OAST) | 64.68 | 0.000 / 0.000 / 0.000 | 84.69 | 0.000 / 0.000 / 0.000 |
| `kraken[native]` (wide + Hankel) | 64.67 | 0.009 / 0.054 / 0.029 | 84.68 | 0.005 / 0.043 / 0.046 |
| `kraken[at]` (Fortran AT) | 64.67 | 0.009 / 0.052 / 0.029 | 84.66 | 0.008 / 0.062 / 0.088 |
| `ramgeo[native]` | 64.69 | 0.010 / 0.081 / 0.042 | 84.70 | 0.003 / 0.024 / 0.013 |
| `snap` / `snaprd` / `prosim` | 64.74 | 0.001 / 0.540 / 0.544 | 84.82 | 0.694 / 8.959 / 3.877 |
| `bellhop[at]` (Fortran AT) | 64.64 | 0.518 / 2.995 / 1.597 | 83.97 | 0.993 / 7.855 / 4.000 |
| `bellhop[native]` | 64.61 | 0.596 / 3.784 / 1.767 | 83.96 | 0.980 / 7.872 / 3.949 |
| `gama[native]` | 64.60 | 0.591 / 3.766 / 1.752 | 83.94 | 0.935 / 7.818 / 3.935 |

### 5.2 Multi-Core FP64 `Bellhop3D` Performance (Apple M5, 10 Cores, Numba `tbb`)

| Scene (Ray Count) | `1.2.0.dev0` | Serial (Workspace Reuse) | 10-Core Fused Parallel | Speedup vs Serial | Speedup vs `1.2.0.dev0` | Complex L2 vs Serial |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `pekeris100` (`1001×41 = 41,041`) | `29.06 s` | `17.470 s` | **`2.328 s`** | **7.5×** | **12.5×** | `3.773e-16` |
| `munk50` (`501×21 = 10,521`) | `~92 s` (`1001×21`: `184.78 s`) | `67.933 s` | **`7.303 s`** | **9.3×** | **~12.6×** | `< 1e-13` |

### 5.3 Automated Quality Baseline (`v2.2.0`)

- **CI Unit Suite (31 modules)**: **`516 passed, 35 skipped, 0 failed`** (`48.07 s`).
- **Bellhop3D + S1 AT-2026 Suite**: **`233 passed, 29 skipped, 0 failed`**.
- **Static Checks**: `flake8 --select=E9,F63,F7,F82 pyacoustics/` `0` errors; `tools/check_documentation.py` `0` errors.

---

## 6. Quick Start

```bash
# CLI structured tools (zero extra dependencies)
acoustics-agent tools list --json
acoustics-agent tools call run_auto_verify --args '{"scene": {"benchmark": "pekeris100"}, "primary_model": "kraken"}'
acoustics-agent study study.yaml --output-dir scratch/study_out --json

# Standard MCP Server (optional .[mcp] extra)
pip install -e ".[mcp]"
acoustics-agent mcp serve
```

---

## 7. Open Limitations and Roadmap

Tracked transparently in [current_status.md](../development/current_status.md):
1. **Bellhop3D upstream AT-2026 strict gates (`A3`)**: Original `1600 m/s` grain-size regression (`MAE = 0.002944 dB > 1e-4 dB`) and 2 strict 3D province complex-field L2 cases (`0.001391 / 0.001416 > 1e-3`) remain open under original thresholds (approved S1 supplemental references pass).
2. **RAMGeo 1000 Hz deep-ocean depth-axis & weak PE (`A5`)**: 1000 Hz Munk depth refinement and 4-frequency weak-form PE certification remain open.
3. **Solver independence & advanced physics (`A6`)**: Independent `CPROSIM` / `ORCA` root solvers, 2D/3D interface roughness scattering, variable-density water, native `Field3D`, and GPU (`bellhopcuda`) remain future milestones.
4. **Next engineering steps (`v2.3+`)**: Extend `prange` multi-core parallelization to `Bellhop 2D`, `OAST`, and ensemble UQ; add Windows & macOS runners to CI; modularize large single-file solvers (`gama.py`, `orca.py`, `oases.py`).

---

## References

See [references.bib](references.bib) for full BibTeX entries (Jensen et al. 2011; Porter 2011; Gerstoft 2007; Collins 1993; Mackenzie 1981; Chen & Millero 1977; Fofonoff & Millard 1983; Westwood et al. 1996).
