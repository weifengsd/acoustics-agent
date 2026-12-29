# `acoustics-agent` User Manual (`v2.2.0`)

## 1. Installation

Python 3.10 or newer is required:

```bash
python -m pip install -e .
```

Optional extras:

```bash
python -m pip install -e ".[dev]"        # pytest, flake8, black, isort
python -m pip install -e ".[mcp]"        # FastMCP server for `acoustics-agent mcp serve`
python -m pip install -e ".[supervised]" # psutil process supervision
```

Optional external Acoustics Toolbox (AT) parity checks require local AT binaries:

```bash
export AT_BIN_PATH=/path/to/at/bin
```

---

## 2. Running Forward Models in Python

### 2.1 Unified `ForwardModel` Interface

```python
from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import ForwardRequest
from pyacoustics.models import create_forward_model

# Example: Kraken with expanded phase-speed limits and exact Hankel radial transform
model = create_forward_model(
    "kraken",
    depth_step_m=0.25,
    max_modes=1000,
    phase_speed_limits=(1500.0, 20000.0),
    radial_transform="hankel",
)
result = model.run(ocean_case("pekeris100"), ForwardRequest.coherent_field())
print("Median TL (dB):", float(result.transmission_loss_db.mean()))
print("Receipt SHA256:", result.provenance["execution_receipt"]["output_sha256"])
```

### 2.2 Cross-Platform Multi-Core FP64 `Bellhop3D`

Starting with `v1.2.2`, `PyBellhop3D` runs fused ray tracing and Gaussian beam accumulation across all CPU cores in full FP64 on macOS, Windows, and Linux:

```python
from pyacoustics.solvers.bellhop3d.core import PyBellhop3D

solver = PyBellhop3D(config_3d)
pressure = solver.compute_receiver_grid_pressure(
    theta_grid_deg, r_grid, z_grid,
    incoherent=False,
    parallel=True,
    num_threads=None,  # defaults to all available Numba threads
)
```

Set `PYACOUSTICS_BELLHOP3D_PARALLEL=0` to force the legacy serial path for diagnostics.

### 2.3 Parameter Sensitivity & Jacobian (`v2.1.0+`)

```python
from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.forward import ForwardOutput, ForwardRequest
from pyacoustics.models import create_forward_model
from pyacoustics.sensitivity import SensitivityForwardModel

base = create_forward_model("kraken", depth_step_m=0.5, radial_transform="hankel", phase_speed_limits=(1500.0, 20000.0))
wrapped = SensitivityForwardModel(base, ["bottom_c_p_mps", "bottom_density_g_cm3", "source_depth_m"])
req = ForwardRequest(frozenset({ForwardOutput.PRESSURE, ForwardOutput.TL, ForwardOutput.JACOBIAN, ForwardOutput.SENSITIVITY}))
res = wrapped.run(ocean_case("pekeris100"), req)
```

### 2.4 Real Ocean Data Ingestion (`v2.2.0+`)

```python
from pyacoustics.agent_tools import build_scene_from_ocean_data, run_forward

built = build_scene_from_ocean_data(
    ctd_csv_path="path/to/ctd.csv",        # or ocean_nc_path="woa.nc" + bathymetry_nc_path="gebco.nc"
    formula="mackenzie",                   # or "unesco"
    frequency_hz=100.0,
)
fwd = run_forward(built.data["scene"], model="gama")
```

---

## 3. CLI Usage

`acoustics-agent` provides four top-level subcommands:

```bash
# 1. YAML scenario simulation
acoustics-agent run configs/example.yaml --tl-output scratch/example_tl.png

# 2. Structured JSON agent tools (zero extra dependencies)
acoustics-agent tools list --json
acoustics-agent tools call validate_scene --args '{"scene": {"benchmark": "pekeris100"}}'
acoustics-agent tools call run_auto_verify --args '{"scene": {"benchmark": "pekeris100"}, "primary_model": "kraken"}'
acoustics-agent tools call compute_sensitivity --args '{"scene": {"benchmark": "pekeris100"}, "model": "gama"}'

# 3. Declarative task-level study (writes study_spec.json, result.json, report.md)
acoustics-agent study my_study.yaml --output-dir scratch/study_out --json

# 4. Standard MCP Server (requires `pip install -e ".[mcp]"`)
acoustics-agent mcp serve
```

---

## 4. Verification & Testing

```bash
# Static syntax / undefined-name check
flake8 --select=E9,F63,F7,F82 pyacoustics/

# Fast agent + sensitivity + ocean-data tests
python -m pytest tests/unit/test_cli.py tests/unit/test_agent_tools.py tests/unit/test_auto_verify.py tests/unit/test_agent_workflows.py tests/unit/test_sensitivity.py tests/unit/test_ocean_data.py -q

# Documentation local link integrity
python tools/check_documentation.py
```
