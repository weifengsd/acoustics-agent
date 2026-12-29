# acoustics-agent (`v2.2.0`)

**A Python-native, physics-aware underwater acoustic simulation & AI agent engine.**

[中文说明](README_ZH.md) · [Technical Whitepaper (EN)](docs/whitepaper/whitepaper_en.md) · [技术白皮书 (ZH)](docs/whitepaper/whitepaper_zh.md) · [Agent Roadmap](docs/architecture/agent_roadmap.md) · [Documentation](docs/index.md) · [Cross-Model TL Report](docs/benchmarks/forward_tl_comparison_2026_12_06/report.md) · [Changelog](CHANGELOG.md)

Official website: [http://uacomm.com](http://uacomm.com)

---

## Why `acoustics-agent`?

1. **14 Registered Underwater Acoustic & SAGA Models under One Contract**: Peer native Python solvers (`Bellhop`, `Bellhop3D`, `Kraken`, `OAST`, `ORCA`, `GAMA`, `RAMGeo`, `SNAP`, `SNAPRD`, `PROSIM`, plus specialized `OASR`, `POPP`, `TPEM` and external `Field3D`) unified behind `ForwardModel`, `PreparedForwardSession`, and SHA-256 `execution_receipt` provenance.
2. **Cross-Platform Multi-Core FP64 `Bellhop3D`**: Native Numba `prange` fused ray-tracing & Gaussian beam accumulation runs in full FP64 across **macOS (Apple Silicon), Windows, and Linux** with zero GPU dependencies (`7.5×–9.3×` multi-core speedup on Apple M5 10-core, `3.773e-16` complex-field parity vs serial).
3. **Physics-Aware, Anti-Hallucination Agent Engine (MCP + JSON CLI)**: 14 deterministic tools and 4 read-only resources (`acoustics-agent mcp serve` / `acoustics-agent tools call`) covering physics pre-flight checks, adaptive solver routing, field feature compression, closed-loop `run_auto_verify` (auto-refinement + orthogonal cross-model verification that guards against shared-kernel false checks), placement search, UQ sweeps, and declarative `acoustics-agent study` evidence bundles.
4. **End-to-End Real Ocean Data to Inversion Sensitivity**: Built-in **Mackenzie (1981)** & **UNESCO (1983)** sound-speed equations, CSV/NetCDF CTD ingestion, GEBCO/ETOPO NetCDF bathymetry slicing (`build_scene_from_ocean_data`), and `ForwardOutput.JACOBIAN`/`SENSITIVITY` (`SensitivityForwardModel` & `compute_sensitivity`).

---

## Installation

Requires Python 3.10+.

```bash
python -m pip install -e .
```

Optional extras:

```bash
python -m pip install -e ".[dev]"   # pytest, flake8, black, isort
python -m pip install -e ".[mcp]"   # FastMCP server for `acoustics-agent mcp serve`
```

Optional Acoustics Toolbox parity runs:

```bash
export AT_BIN_PATH=/path/to/at/bin
```

---

## 30-Second Quick Start

### 1. Python API (Forward + Sensitivity)

```python
from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import ForwardOutput, ForwardRequest
from pyacoustics.models import create_forward_model
from pyacoustics.sensitivity import SensitivityForwardModel

base = create_forward_model(
    "kraken", depth_step_m=0.5, max_modes=1000,
    radial_transform="hankel", phase_speed_limits=(1500.0, 20000.0),
)
model = SensitivityForwardModel(base, ["bottom_c_p_mps", "source_depth_m"])
req = ForwardRequest(frozenset({
    ForwardOutput.PRESSURE, ForwardOutput.TL,
    ForwardOutput.JACOBIAN, ForwardOutput.SENSITIVITY,
}))
result = model.run(ocean_case("pekeris100"), req)
```

### 2. Structured Agent Tools & Declarative Studies (CLI)

```bash
acoustics-agent --version
acoustics-agent tools list --json
acoustics-agent tools call run_auto_verify --args '{"scene": {"benchmark": "pekeris100"}, "primary_model": "kraken"}'
acoustics-agent study study.yaml --output-dir scratch/study_out --json
```

### 3. Standard MCP Server (for Antigravity / Claude Code / Codex)

```bash
acoustics-agent mcp serve
```

See [skills/SKILL.md](skills/SKILL.md) for the host-agent workflow guide.

---

## Highlights & Verified Benchmarks

### Cross-Model Accuracy (`pekeris100` 588 cells & `munk50` 597 cells)
- Full-wave models (`oast`, `ramgeo`, wide-band `kraken[native]` & `kraken[at]`) agree within **`0.003–0.010 dB`** median TL (P95 `0.024–0.081 dB`).
- `gama[native]` matches `bellhop[native]` within `0.014 dB` MAE on `pekeris100` (`0.03 s`) and `0.036 dB` median on 80-layer `munk50` (`2.97 s`).
- See [docs/benchmarks/forward_tl_comparison_2026_12_06/report.md](docs/benchmarks/forward_tl_comparison_2026_12_06/report.md) for full curves and tables.

### Cross-Platform Multi-Core FP64 `Bellhop3D` (Apple M5, 10 cores)

| Benchmark | `1.2.0.dev0` | Serial (workspace reuse) | 10-Core Fused Parallel | Complex L2 vs Serial |
| :--- | ---: | ---: | ---: | :---: |
| `pekeris100` (`1001×41 = 41,041` rays) | `29.06 s` | `17.470 s` | **`2.328 s`** (`12.5×`) | `3.773e-16` |
| `munk50` (`501×21 = 10,521` rays) | `~92 s` | `67.933 s` | **`7.303 s`** (`~12.6×`) | `< 1e-13` |

---

## Citation

If you use `acoustics-agent` in your research, engineering reports, or publications, please cite it as:

> Wei Feng (2026). *acoustics-agent: Python-native underwater acoustic simulation & AI agent engine*. [http://uacomm.com](http://uacomm.com) (Source: [https://github.com/weifengsd/acoustics-agent](https://github.com/weifengsd/acoustics-agent))

```bibtex
@software{feng2026acoustics_agent,
  author  = {Feng, Wei},
  title   = {acoustics-agent: Python-native underwater acoustic simulation and AI agent engine},
  year    = {2026},
  version = {2.2.0},
  url     = {http://uacomm.com},
  note    = {Source code: https://github.com/weifengsd/acoustics-agent}
}
```

---

## Transparent Scope & License

Open numerical items (such as `RAMGeo` 1000 Hz deep-ocean depth-axis convergence, `Bellhop3D` upstream AT-2026 grain-size/province strict thresholds, and shared-kernel status of `ORCA`/`PROSIM`) are tracked openly in [docs/whitepaper/whitepaper_zh.md](docs/whitepaper/whitepaper_zh.md) and [docs/development/current_status.md](docs/development/current_status.md).

This project is distributed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). *(Note: prior `v1.1.0` releases used MIT; starting with SAGA consolidation in `1.2.x`/`2.x`, the repository license is unified under `GPL-3.0-or-later`.)*
