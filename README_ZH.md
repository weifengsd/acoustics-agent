# acoustics-agent (`v2.2.0`)

**Python 原生、物理感知的水声正演仿真与智能体计算引擎。**

[English README](README.md) · [技术白皮书（中文）](docs/whitepaper/whitepaper_zh.md) · [Technical Whitepaper (EN)](docs/whitepaper/whitepaper_en.md) · [智能体演进路线图](docs/architecture/agent_roadmap.md) · [文档中心](docs/index.md) · [跨模型 TL 实测对比](docs/benchmarks/forward_tl_comparison_2026_12_06/report.md) · [更新日志](CHANGELOG.md)

项目主页：[http://uacomm.com](http://uacomm.com)

---

## 四大核心特色

1. **14 个水声/SAGA 模型统一契约**：平级原生托管 `Bellhop`、`Bellhop3D`、`Kraken`、`OAST`、`ORCA`、`GAMA`、`RAMGeo`、`SNAP`、`SNAPRD`、`PROSIM`（另含专用 `OASR`/`POPP`/`TPEM` 与外部 `Field3D`），统一接入 `ForwardModel`、`PreparedForwardSession` 与 SHA-256 `execution_receipt` 执行溯源。
2. **跨平台多核 FP64 `Bellhop3D`**：基于 Numba `prange` 的融合式射线追迹与高斯波束叠加核，不依赖 NVIDIA CUDA，在 **macOS / Windows / Linux** 三平台原生运行全双精度（Apple M5 10 核实测提速 `12.5×`，复声压相对 L2 差 `3.773e-16`）。
3. **物理感知、防幻觉的智能体引擎（MCP + JSON CLI）**：内置 **14 个确定性工具 + 4 个只读资源**（`acoustics-agent mcp serve` / `acoustics-agent tools call`），覆盖物理预检、自适应选模、声场特征压缩、`run_auto_verify` 自动加密与正交跨模型防伪核验、布放寻优、参数 UQ 扫描与声明式 `acoustics-agent study` 证据包。
4. **从真实海洋数据直达反演灵敏度**：零新增强依赖，内置 **Mackenzie (1981)** / **UNESCO (1983)** 声速公式、CSV/NetCDF CTD 剖面与 GEBCO/ETOPO 经纬度地形切片（`build_scene_from_ocean_data`），并提供 `ForwardOutput.JACOBIAN`/`SENSITIVITY` 导数后端与 `compute_sensitivity` 参数可辨识度排序。

---

## 安装

需要 Python 3.10 及以上版本：

```bash
python -m pip install -e .
```

可选扩展依赖：

```bash
python -m pip install -e ".[dev]"   # 测试与静态检查
python -m pip install -e ".[mcp]"   # FastMCP 服务支持（acoustics-agent mcp serve）
```

---

## 30 秒快速上手

### 1. 命令行与声明式研究任务（零额外依赖）

```bash
acoustics-agent --version
acoustics-agent tools list --json
acoustics-agent tools call run_auto_verify --args '{"scene": {"benchmark": "pekeris100"}, "primary_model": "kraken"}'
acoustics-agent study study.yaml --output-dir scratch/study_out --json
```

### 2. 标准 MCP 服务接入（Antigravity / Claude Code / Codex）

```bash
acoustics-agent mcp serve
```

宿主 Agent 接入规范见 [skills/SKILL.md](skills/SKILL.md)。

### 3. Python API（正演 + 雅可比/灵敏度）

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

---

## 核心实测指标

- **跨模型 TL 一致性**：在 `pekeris100`（588 格点）与 `munk50`（597 格点）上，全波动模型（`oast`、`ramgeo`、宽谱 `kraken`）中位差 **`0.003–0.010 dB`**；`gama` 对 `bellhop` 中位差 `0.014–0.036 dB`。详见 [跨模型对比报告](docs/benchmarks/forward_tl_comparison_2026_12_06/report.md)。
- **多核 FP64 `Bellhop3D`（Apple M5 10 核）**：`pekeris100`（41,041 射线）`29.06 s → 2.328 s`（**12.5×**）；`munk50`（10,521 射线）`67.933 s → 7.303 s`（相对串行 **9.3×**），复声压 L2 差 `3.773e-16`。

---

## 引用方式

如果在学术论文、技术报告或工程项目中使用了 `acoustics-agent`，请按以下格式引用（注明作者姓名、年份与官网 `uacomm.com`）：

- **中文引用**：冯玮 (2026). *acoustics-agent：Python 原生水声正演仿真与智能体计算引擎*. [http://uacomm.com](http://uacomm.com)（源码：[https://github.com/weifengsd/acoustics-agent](https://github.com/weifengsd/acoustics-agent)）
- **英文引用**：Wei Feng (2026). *acoustics-agent: Python-native underwater acoustic simulation & AI agent engine*. [http://uacomm.com](http://uacomm.com) (Source: [https://github.com/weifengsd/acoustics-agent](https://github.com/weifengsd/acoustics-agent))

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

## 透明边界与开源许可

当前已知的物理与数值限制（如 `RAMGeo` 1000 Hz 深度轴收敛、`Bellhop3D` 上游 AT-2026 严格门禁、`ORCA`/`PROSIM` 共享内核状态）均透明记录在 [技术白皮书](docs/whitepaper/whitepaper_zh.md) 与 [当前能力与证据表](docs/development/current_status.md) 中。

本项目基于 **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** 开源，详见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。*（注：早期 `v1.1.0` 曾使用 MIT 许可；自整合 SAGA 正演系列起，项目统一采用 `GPL-3.0-or-later`。）*
