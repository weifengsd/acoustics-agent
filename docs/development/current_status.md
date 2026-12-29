# Current Capability & Open Limitations (`v2.2.0`)

This page summarizes verified capabilities and transparently records open numerical and physical limitations as of **`v2.2.0`** (2026-12-29). Single-scene parity is never extrapolated to full-domain certification.

---

## 1. Registered Model Support Matrix (14 Models)

| Model | Physics Family | Providers | Verified Scope | Open Limitations |
| :--- | :--- | :--- | :--- | :--- |
| `bellhop` | 2D ray / Gaussian beam | `native`, `at` | C/I/S fields, typed `ARRIVALS` & `RAYS`, 101/101 AT 2D matrix | High-frequency approximation ($H/\lambda \ge 5$); native requires unit water density `1.0 g/cm³`, no roughness |
| `bellhop3d` | 3D Gaussian beam | `native`, `at` | 7-axis C/I/S, multi-core FP64 `prange` (`7.5×–9.3×` on 10-core M5, `3.773e-16` L2), `0°/25°` grazing guard (`49/53` AT oblique arrivals) | Upstream AT-2026 `1600 m/s` grain-size (`MAE = 0.002944 dB > 1e-4 dB`) and 2 strict 3D province complex L2 (`0.001391 / 0.001416 > 1e-3`) remain open under original thresholds (approved S1 references pass); no roughness or variable density |
| `kraken` | Normal modes | `native`, `at` | C field, typed `MODES`, `phase_speed_limits`, exact `hankel` (`0.005–0.009 dB` median vs OAST on `pekeris100`/`munk50`) | Default narrow band omits leaky near-field; no full open continuous spectrum or non-Hermitian RD coupling |
| `oast` | Wavenumber integration | `native` | Full-wave reference anchor (`c-linear`, `cf4`, streamed depth kernel) | High-frequency infinite spectral tail remains tracked |
| `gama` | Ray / eigenray hybrid | `native` | Isovelocity fast path (`pekeris100` `0.03 s`, `0.014 dB` MAE vs Bellhop) + 3-leg Snell-slowness multicycle solver (`munk50` `2.97 s`, `0.036 dB` median vs Bellhop) | High-frequency ray approximation |
| `ramgeo` | Wide-angle Padé PE | `native` | `pekeris100` & `munk50` (`0.003–0.010 dB` median vs OAST) | 1000 Hz deep-ocean Munk depth-axis convergence & 4-frequency weak-PE productization (`A5`) remain open |
| `snap` | Complex bound modes | `native` | Bound-pole fluid modes | Omits continuous/leaky spectrum (`munk50` shadow-zone P95 `8.959 dB` vs OAST) |
| `snaprd` | Adiabatic modes | `native` | Range-independent common scene bit-identical to `snap` | Strong range-dependent mode coupling unverified |
| `prosim` | Adiabatic modes | `native` | Common 2D entry delegates to `snaprd` | Shares `snaprd` kernel (independent `CPROSIM` not yet implemented) |
| `orca` | Complex modes / spectrum | `native` | Common fluid branch shares `oast` (`-conj(OAST)`) | Shares `oast` kernel in common branch (not an independent oracle vs OAST) |
| `field3d` | 3D modal synthesis | `at` (external) | External AT runtime (`3/3`) | No native Python 3D modal propagation |
| `oasr` / `popp` / `tpem` | Reflection / Reverb / EM PE | legacy | Specialized legacy inputs & outputs | Non-water-acoustic TL; never conflated with acoustic propagation TL |

---

## 2. Verified Agent, Sensitivity & Ocean Data Capabilities (`v2.0.0`–`v2.2.0`)

- **14 MCP Tools + 4 Read-Only Resources** (`pyacoustics/agent_tools/`, `pyacoustics/mcp/server.py`, `acoustics-agent tools/mcp/study`).
- **`run_auto_verify`**: Closed-loop single-model refinement + kernel-independent orthogonal cross-check (automatically replaces shared-kernel pairs such as `OAST`/`ORCA` or `SNAP`/`PROSIM` with explicit warnings).
- **`SensitivityForwardModel` & `compute_sensitivity`**: Contract-validated `ForwardOutput.JACOBIAN` (`dP/dp`) and `ForwardOutput.SENSITIVITY` (`dTL/dp`) verified against the analytical chain rule (`< 1e-3`).
- **Real Ocean Data Ingestion**: Mackenzie (1981) & UNESCO (1983) sound-speed equations, CSV/NetCDF CTD profiles, and GEBCO/ETOPO NetCDF bathymetry slicing (`build_scene_from_ocean_data`).

---

## 3. Automated CI Verification Baseline (`v2.2.0`)

- **`flake8 --select=E9,F63,F7,F82 pyacoustics/`**: `0` errors
- **31 CI unit test modules**: **`516 passed, 35 skipped, 0 failed`**
- **Local documentation link check (`tools/check_documentation.py`)**: **`0` errors**
- Full cross-model TL report: [docs/benchmarks/forward_tl_comparison_2026_12_06/report.md](../benchmarks/forward_tl_comparison_2026_12_06/report.md)
