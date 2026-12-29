# `acoustics-agent` 技术白皮书：面向可审计水声仿真的物理感知智能体引擎

> **版本基线**：`acoustics-agent v2.2.0`（主分支基准 `27e749d6`）
> **作者**：冯玮（Wei Feng）
> **编写日期**：2026-12-29
> **开源许可**：`GPL-3.0-or-later`
> **代码仓库**：[https://github.com/weifengsd/acoustics-agent](https://github.com/weifengsd/acoustics-agent) · **项目主页**：[http://uacomm.com](http://uacomm.com)
> **引用格式**：冯玮 (2026). *acoustics-agent*. [http://uacomm.com](http://uacomm.com)（源码：[https://github.com/weifengsd/acoustics-agent](https://github.com/weifengsd/acoustics-agent)）
> **透明性声明**：本白皮书严格区分**已实现并实测验证的能力**与**仍开放的数值/物理限制**；所有基准数值均来自当前仓库对应版本下的隔离实测记录，不将单场景通过率外推为全物理域认证。

---

## 摘要

水下声传播仿真长期面临“物理模型碎片化、传统 Fortran 工具链工程门槛高、结果难以机器审计”三大痛点；而将通用大语言模型（LLM）直接接入科学计算时，又极易因缺乏物理约束、数值采样检查与交叉验证而产生“看图臆测”式幻觉。

`acoustics-agent`（`v2.2.0`）是一套以 Python 为原生宿主、面向科研与工程应用的水声正演与智能体计算框架。项目采用**三层解耦架构**：底层保持 100% 确定性、零 LLM 依赖的多模型水声正演内核（平级托管 Bellhop、Bellhop3D、Kraken、OAST、ORCA、GAMA、RAMGeo、SNAP、SNAPRD、PROSIM 等 14 个模型，提供跨平台多核 FP64 并行 `Bellhop3D`、导数/灵敏度后端与真实海洋 CTD/NetCDF 数据接入）；中间层构建协议中立的确定性智能体工具集与标准 MCP（Model Context Protocol）服务（14 个结构化工具与 4 个只读资源），将物理预检、声场特征压缩、自动加密收敛与正交跨模型防伪验证编码为确定性原语；顶层支持声明式任务编排（`acoustics-agent study`），可自动产出带 SHA-256 `execution_receipt` 的可复现研究证据包，并为下游 `inversion-agent` 与 `acoustics-agent-web` 提供统一正演真源。

---

## 1. 背景与核心挑战

### 1.1 传统水声仿真工具链的工程瓶颈

经典水声传播软件生态（如 Acoustics Toolbox [AT]、SAGA、OASES、RAM 等）在物理建模上积累深厚，但在现代科研与工程自动化中存在显著摩擦：

1. **输入格式与物理约定高度异构**：不同求解器分别依赖 `.env`、`.bty`、`.ati`、`.flp`、`.dat`、`ram.in` 等专用文本格式，且相位约定（$e^{-i\omega t}$ 与 $e^{+i\omega t}$）、吸收单位（$\text{dB}/\lambda$、$\text{dB/km}$、$\text{Np/m}$）、源归一化各不相同，跨模型横向对比极易引入隐性错误。
2. **数值收敛与模型适用域高度依赖专家经验**：高频射线模型在低频（$H/\lambda < 5$）或焦散区存在近似误差；纯束缚简正波模型（如 SNAP）在深海近场影区缺失大角度泄漏/连续谱；PE 模型在高频深海下对深度步长与 Padé 阶数极为敏感。
3. **难以满足现代反演与数字孪生的交互需求**：外部可执行文件调用存在进程/磁盘 I/O 开销，且缺少统一的多维张量接口、导数/灵敏度输出与机器可读的执行溯源回执。

### 1.2 通用智能体介入科学计算的“物理幻觉”风险

若仅用通用 LLM 生成仿真脚本并让模型“看 TL 云图写结论”，会出现三类典型失效：
- **欠采样误判**：未检查步长收敛或 `max_modes` 截断即得出结论；
- **伪交叉验证**：将共享底层内核的模型（例如 `OAST` 与共享其谱积分分支的 `ORCA`，或 `SNAP` 与委托其求解的 `PROSIM`）当作独立参考互相印证；
- **数值幻觉**：大模型从静态位图中臆测盲区范围、会聚区距离或参数敏感性，无法追溯到精确数组与计算条件。

`acoustics-agent` 的设计目标正是通过**确定性物理内核 + 确定性智能体工具协议 + 强制证据回执**，从架构上消除上述风险。

---

## 2. 三层解耦总体架构

`acoustics-agent v2.2.0` 遵循四项核心设计原则：**物理内核与编排解耦**、**工具确定性优先**、**证据锚定与透明限制**、**协议中立**。

```mermaid
flowchart TD
    subgraph L3["Layer 3: 任务编排与生态应用"]
        CLI["CLI: acoustics-agent run / tools / mcp / study"]
        HOST["外部宿主 Agent (Antigravity / Claude Code / Codex)"]
        DOWN["下游生态 (inversion-agent / acoustics-agent-web)"]
    end

    subgraph L2["Layer 2: 确定性智能体工具与 MCP 协议层 (零 LLM 依赖)"]
        MCP["pyacoustics/mcp/server.py (14 Tools + 4 Resources)"]
        TOOLS["pyacoustics/agent_tools/ (预检 / 选模 / 特征提取 / 自检 / 寻优 / UQ / 灵敏度 / 海洋数据)"]
    end

    subgraph L1["Layer 1: 确定性水声物理正演内核 (100% 离线可测)"]
        CONTRACT["ForwardModel / PreparedForwardSession / Convergence / Sensitivity / OceanData"]
        SOLVERS["pyacoustics/solvers/ (Bellhop, Bellhop3D 多核 FP64, Kraken, OAST, ORCA, GAMA, RAMGeo, SNAP...)"]
        RECEIPT["execution_receipt (输入/控制/输出 SHA-256 溯源)"]
    end

    CLI --> MCP
    HOST --> MCP
    MCP --> TOOLS
    TOOLS --> CONTRACT
    DOWN --> CONTRACT
    CONTRACT --> SOLVERS
    SOLVERS --> RECEIPT
```

- **Layer 1（确定性物理正演内核）**：绝不包含任何 LLM SDK 或提示词；统一托管所有原生求解器、AT 兼容 I/O、收敛研究、灵敏度计算与真实海洋数据解析。
- **Layer 2（确定性智能体工具与协议层）**：将水声建模经验封装为结构化 JSON 工具与自修正错误契约，既可通过 `acoustics-agent mcp serve` 暴露为标准 MCP 服务（可选依赖 `.[mcp]`），也可通过 `acoustics-agent tools list/call` 在离线无额外依赖环境下调用。
- **Layer 3（任务编排与生态应用）**：提供声明式 `acoustics-agent study` CLI，并作为上游源码真源服务 `inversion-agent` 与 Web/数字孪生前端。

---

## 3. 多模型原生正演矩阵与计算内核（Layer 1）

### 3.1 模型清单与支持域矩阵

依据 [pyacoustics/models.py](../../pyacoustics/models.py) 与 [current_status.md](../development/current_status.md)，仓库共正式登记 **14 个模型**（9 个共同 2D 传播模型、1 个规范 3D 传播模型、1 个外部 3D 模型、3 个专用非水声 TL 模型），另含 6 个未注册实验性弱形式辅助模块：

| 模型名 | 物理家族 | 后端 Provider | 共同 2D/3D TL | 独立性 / 共享内核与关键边界 |
| :--- | :--- | :--- | :---: | :--- |
| `bellhop` | 2D 射线 / 高斯波束 | `native`, `at` | 共同 2D | 高频近似；原生需常密度 `1.0 g/cm³`，暂不含界面粗糙度 |
| `bellhop3d` | 3D 高斯波束 | `native`, `at` | 规范 3D（7 轴） | 支持跨平台多核 FP64 并行（`v1.2.2+`）；上游 AT-2026 严格门禁见第 7 章 |
| `kraken` | 简正波 | `native`, `at` | 共同 2D | 支持显式 `phase_speed_limits` 与 `radial_transform="hankel"` 及类型化 `MODES` |
| `oast` | 波数积分（FFP/Bessel） | `native` | 共同 2D | 全波动参考锚点（含连续谱）；支持 `cf4` 与流式深度核 |
| `gama` | 射线 / 本征射线混合 | `native` | 共同 2D | 等声速快路径 + 分层三段慢度 `a`-轴多周期求解器（`cutdb=60 dB`） |
| `ramgeo` | 宽角 Padé PE | `native` | 共同 2D | 支持距离相关；1000 Hz 深海深度轴收敛仍开放（`A5`） |
| `snap` | 复流体束缚简正波 | `native` | 共同 2D | 仅束缚极点求和，深海首影区缺失泄漏/连续谱 |
| `snaprd` | 分段绝热简正波 | `native` | 共同 2D | 距离无关场景与 `snap` 逐位一致 |
| `prosim` | 绝热简正波 | `native` | 共同 2D | 共同 2D 入口共享 `snaprd`（非独立验证） |
| `orca` | 复简正波 / 兼容谱 | `native` | 共同 2D | 共同复流体分支共享 `oast`（`-conj(OAST)`，非独立验证） |
| `field3d` | 3D 简正波场合成 | `at`（外部） | 外部 3D | 依赖外部 `field3d.exe`，无原生 Python 实现 |
| `oasr` / `popp` / `tpem` | 反射 / 混响 / 电磁 PE | legacy | 非水声 TL | 保留各自专用物理语义，不冒充水声传播 TL |

### 3.2 统一契约、预编译会话与执行回执

- **`ForwardModel` 契约**（[pyacoustics/forward.py](../../pyacoustics/forward.py)）：统一定义 `ForwardOutput`（`PRESSURE`、`TRANSFER_FUNCTION`、`TL`、`INTENSITY`、`ARRIVALS`、`MODES`、`RAYS`、`JACOBIAN`、`SENSITIVITY`），所有交付结果在边界强制执行坐标轴序、有限性、数组交付预算（默认 256 MiB / 1000 万格点）与单位校验。
- **`PreparedForwardSession`**：绑定模型、基础场景与标量参数路径（如 `source.depths[0]`、`environment.bottom.c_p`），消除反演、寻优与 UQ 批处理中的重复编译与场景构建开销。
- **`execution_receipt`**：每次标准正演成功交付均附带输入摘要（`input_sha256`）、控制参数摘要（`controls_sha256`）、输出数组摘要（`output_sha256`）与运行时身份，任何输入或结果篡改均可离线检出。

### 3.3 跨平台多核 FP64 `Bellhop3D` 并行架构（`v1.2.1`–`v1.2.2`）

针对原生 Python 3D 射线追迹与波束叠加的性能瓶颈，项目采用两级优化策略，全程保持 **IEEE-754 `float64` 双精度**，不依赖 NVIDIA CUDA 或 Apple Metal（避开 Apple Silicon GPU 缺乏硬件 FP64 的限制），在 **macOS、Windows、Linux** 三平台通用：

1. **工作区复用（`v1.2.1`）**：在 [tracer.py](../../pyacoustics/solvers/bellhop3d/tracer.py) 与 [core.py](../../pyacoustics/solvers/bellhop3d/core.py) 中消除每条声线 `100,001` 长度 × 15 数组（约 `16.8 MB/ray`）的重复零填充分配，单核 `run_ray_tracing` 提速 **21.6×**（2,211 条声线：`1.251 s → 0.058 s`）。
2. **融合多核 `prange` 内核（`v1.2.2`）**：在 [parallel.py](../../pyacoustics/solvers/bellhop3d/parallel.py) 中将射线追迹与极坐标接收网格高斯波束累加融合至单个 `@njit(parallel=True)` 核内：
   - 采用跨步分片（strided `prange`）均衡分配陡/缓仰角声线；
   - 每个工作分片持有独立的声线工作区与私有声压缓冲 `local_p[chunk_idx]`，避免锁竞争与中间轨迹内存驻留；
   - 并行循环内用非抛异常错误码 `err_ray_idx` 捕获动态矩阵发散（兼容 Windows 线程后端），退出后统一抛出带 `(elevation, azimuth)` 信息的 `FloatingPointError`；
   - 最终按固定分片顺序做确定性规约，支持 `num_threads` 控制与 `PYACOUSTICS_BELLHOP3D_PARALLEL=0` 一键回退串行。

### 3.4 导数/灵敏度后端（`v2.1.0`）与真实海洋数据接入（`v2.2.0`）

- **导数与灵敏度引擎**（[pyacoustics/sensitivity.py](../../pyacoustics/sensitivity.py)）：通过 `compute_forward_sensitivity` 与 `SensitivityForwardModel` 为任意 `ForwardModel` 提供契约校验的复声压雅可比 `dP/dp`（`ForwardOutput.JACOBIAN`）与 TL 灵敏度 `dTL/dp`（`ForwardOutput.SENSITIVITY`），并计算无量纲可辨识度指标（`normalized_sensitivity_rms_db`、`normalized_jacobian_l2`），直接服务 `inversion-agent` 反演参数筛选。
- **真实海洋环境数据接入**（[pyacoustics/ocean_data.py](../../pyacoustics/ocean_data.py)）：零新增强依赖，内置 **Mackenzie (1981)** 与 **UNESCO 1983 / Chen & Millero (1977)** 海水声速方程；支持 CSV/TSV CTD 剖面、WOA/HYCOM/Argo NetCDF 温盐深提取（内置 `scipy.io.netcdf_file` + 可选 `netCDF4`）以及 GEBCO/ETOPO NetCDF 经纬度地形切片（自动识别负高程并按 WGS84 切平面投影至 `Bathymetry3DModel`）。

---

## 4. 物理感知智能体工具链与防幻觉闭环（Layer 2 & Layer 3）

### 4.1 标准 MCP 工具与资源全览

通过 `acoustics-agent mcp serve` 或 `acoustics-agent tools call` 暴露 **14 个确定性工具**与 **4 个只读资源**（`acoustics://models/catalog`、`acoustics://models/capabilities`、`acoustics://benchmarks/list`、`acoustics://status/limitations`）：

| 阶段 | 工具名称 | 核心职责 |
| :--- | :--- | :--- |
| 发现与数据接入 | `list_models`、`list_benchmarks`、`get_model_capabilities` | 查询模型支持域、共享内核分组、默认加密轴与已知限制 |
| 发现与数据接入 | `build_scene_from_ocean_data` | 将真实 CTD / NetCDF 与 GEBCO 地形转为通过预检的标准场景 |
| 预检与选模 | `validate_scene`、`recommend_solvers` | 检查 $H/\lambda$、临界角、SSP/网格边界并路由主/备正交求解器 |
| 执行与特征压缩 | `run_forward`、`compare_models`、`run_refinement_study` | 正演求解、压缩 TL/盲区/会聚区/模态/到达特征、单轴加密研究 |
| 物理自检闭环 | `run_auto_verify` | 自动迭代加密 + 自动替换共享内核的正交跨模型核验 |
| 目标探索与反演准备 | `run_placement_search`、`run_uq_sweep`、`compute_sensitivity`、`run_study` | 布放寻优、参数 UQ 扫描、灵敏度排序与声明式研究证据包生成 |

### 4.2 防幻觉核心机制

1. **声场特征确定性压缩**（[features.py](../../pyacoustics/agent_tools/features.py)）：将高维复声压/TL 矩阵压缩为均值/中位数/P05/P95、超过阈值盲区占比与空间包围盒、主会聚区距离与增益、模态截断告警（`mode_cap_applied`）及多途 RMS 时延扩展，强制绑定 `execution_receipt`，消除 LLM 看图臆测。
2. **可自修正错误契约**（[contracts.py](../../pyacoustics/agent_tools/contracts.py)）：所有异常统一映射为含 `error_code`（如 `CAPABILITY_UNSUPPORTED`、`BUDGET_EXCEEDED`、`NUMERICAL_DIVERGENCE`、`INVALID_INPUT`）、`cause` 与 `suggested_fixes` 的 JSON，便于 Agent 自主纠偏重试。
3. **`run_auto_verify` 正交核验与诚实置信判定**（[verify.py](../../pyacoustics/agent_tools/verify.py)）：
   - 自动检测 `max_modes` 截断并尝试加倍重试；
   - 依据 [capabilities.py](../../pyacoustics/agent_tools/capabilities.py) 中的 `shared_kernel_group` 规则，若请求 `OAST` vs `ORCA` 或 `SNAP` vs `PROSIM` 等共享内核组合，自动发出 `SHARED_KERNEL_CROSS_CHECK_REPLACED` 告警并替换为物理正交的独立求解器；
   - 最终严格输出三态置信结论：**`verified`**（收敛且正交核验通过）、**`divergent`**（模型间存在显著物理分歧）或 **`budget_exhausted`**（步数预算耗尽仍未收敛，绝不伪装通过）。

---

## 5. 基准实测、精度对标与性能评估

### 5.1 同环境跨模型 TL 精度横向对比

以下数据取自同源码隔离实测报告（[2026-12-06 跨模型 TL 横向对比报告](../benchmarks/forward_tl_comparison_2026_12_06/report.md)），覆盖浅海等声速 `pekeris100`（`200 m`，`100 Hz`，`0.5–20 km`，`3 × 196 = 588` 格点）与深海 81 层线性 Munk `munk50`（`4000 m`，`50 Hz`，`1–100 km`，`3 × 199 = 597` 格点），所有列出模型 `finite_fraction = 1.0000`：

| 模型 [Provider] | `pekeris100` 中位 TL (dB) | `pekeris100` vs `oast[native]` (Median / P95 / RMSE, dB) | `munk50` 中位 TL (dB) | `munk50` vs `oast[native]` (Median / P95 / RMSE, dB) |
| :--- | ---: | :---: | ---: | :---: |
| `oast[native]` | 64.68 | 0.000 / 0.000 / 0.000 | 84.69 | 0.000 / 0.000 / 0.000 |
| `orca[native]`（共享 OAST） | 64.68 | 0.000 / 0.000 / 0.000 | 84.69 | 0.000 / 0.000 / 0.000 |
| `kraken[native]`（宽谱 + Hankel） | 64.67 | 0.009 / 0.054 / 0.029 | 84.68 | 0.005 / 0.043 / 0.046 |
| `kraken[at]`（Fortran AT） | 64.67 | 0.009 / 0.052 / 0.029 | 84.66 | 0.008 / 0.062 / 0.088 |
| `ramgeo[native]` | 64.69 | 0.010 / 0.081 / 0.042 | 84.70 | 0.003 / 0.024 / 0.013 |
| `snap` / `snaprd` / `prosim` | 64.74 | 0.001 / 0.540 / 0.544 | 84.82 | 0.694 / 8.959 / 3.877 |
| `bellhop[at]`（Fortran AT） | 64.64 | 0.518 / 2.995 / 1.597 | 83.97 | 0.993 / 7.855 / 4.000 |
| `bellhop[native]` | 64.61 | 0.596 / 3.784 / 1.767 | 83.96 | 0.980 / 7.872 / 3.949 |
| `gama[native]` | 64.60 | 0.591 / 3.766 / 1.752 | 83.94 | 0.935 / 7.818 / 3.935 |

- **全波动模型一致性**：`oast`、`ramgeo` 与宽谱 `kraken`（原生/AT）在两场景下中位差仅为 **`0.003–0.010 dB`**（P95 为 `0.024–0.081 dB`）。
- **射线模型一致性**：`gama[native]` 与 `bellhop[native]` 在 `pekeris100` 上 MAE 仅 **`0.014 dB`**（耗时 `0.03 s`），在 80 层深海 `munk50` 上中位差仅 **`0.036 dB`**（耗时 `2.97 s`）。
- **物理机制差异透明呈现**：`snap` 族在 `munk50` 首影区因仅含束缚极点保留 `8.959 dB` P95 偏差；射线族（`bellhop`/`gama`）在 50–100 Hz 下与全波动解存在预期的低频/焦散近似偏差。

### 5.2 `Bellhop3D` 跨平台多核 FP64 性能实测

测试平台：Apple M5（10 核 CPU：4 性能核 + 6 能效核，16 GB 统一内存，Python 3.13.9，Numba 0.62.1 `tbb` 后端，全 FP64）：

| 基准场景（射线数） | `1.2.0.dev0` 基线 | `v1.2.1` 串行工作区复用 | `v1.2.2+` 10 核融合并行 | 相对串行加速 | 相对 `1.2.0.dev0` 加速 | 复压 L2 误差 vs 串行 |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `pekeris100`（`1001×41 = 41,041`） | `29.06 s` | `17.470 s` | **`2.328 s`** | **7.5×** | **12.5×** | `3.773e-16` |
| `munk50`（`501×21 = 10,521`） | `~92 s`（满配 `184.78 s`） | `67.933 s` | **`7.303 s`** | **9.3×** | **~12.6×** | `< 1e-13` |

### 5.3 工程质量与自动化验证基线（`v2.2.0`）

- **CI 核心单元测试套件（31 个模块）**：**`516 passed, 35 skipped, 0 failed`**（`48.07 s`），覆盖契约、SAGA 正演、GAMA、Bellhop3D（含多核并行与掠射防护）、灵敏度链式法则、真实海洋数据接入及全部 Phase 1–3 Agent 工具。
- **Bellhop3D + S1 AT-2026 真实对标套件**（本机 `AT_BIN_PATH` 开启）：**`233 passed, 29 skipped, 0 failed`**，其中 `test_bellhop3d_tl_parity.py`、`test_bellhop3d_grazing_and_boundary.py` 与 `test_bellhop3d_parallel.py` 全部通过。
- **静态检查与文档完整性**：`flake8 --select=E9,F63,F7,F82 pyacoustics/` 0 错误；`tools/check_documentation.py` 校验 `3593` 条本地引用 0 错误。

---

## 6. 典型端到端应用剧本

### 6.1 命令行一键接入（零额外依赖）

```bash
# 1. 列出全部 14 个结构化 Agent 工具 Schema
acoustics-agent tools list --json

# 2. 对标准场景执行物理预检与闭环自检
acoustics-agent tools call run_auto_verify \
  --args '{"scene": {"benchmark": "pekeris100"}, "primary_model": "kraken"}'

# 3. 执行声明式研究任务并生成带 execution_receipt 的证据包
acoustics-agent study study.yaml --output-dir scratch/study_out --json
```

### 6.2 标准 MCP Server 接入外部宿主 Agent

```bash
pip install -e ".[mcp]"
acoustics-agent mcp serve
```

宿主智能体（Antigravity、Claude Code、Codex 等）可按 `build_scene_from_ocean_data → validate_scene → recommend_solvers → run_auto_verify → run_placement_search / run_uq_sweep / compute_sensitivity` 链条自主完成从真实海洋数据到反演参数排序的全流程。

### 6.3 Python API：带导数的正演求解与反演衔接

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
# result.jacobian: complex128 (2, n_s, n_z, n_r)
# result.sensitivity: float64 (2, n_s, n_z, n_r) in dB / unit
```

---

## 7. 已知限制、透明边界与演进路线

遵循仓库审计纪律（[current_status.md](../development/current_status.md)），以下未关闭项继续如实保留：

1. **Bellhop3D 上游 AT-2026 遗留严格门禁（`A3` 部分未闭）**：原 `1600 m/s` 粒径全回归（`MAE = 0.002944 dB > 1e-4 dB`）与 2 组三维省份严格复场 L2（`0.001391 / 0.001416 > 1e-3`）保留原门槛（已批准的 S1 补充参考回归全部通过）。
2. **RAMGeo 1000 Hz 深海深度轴与弱形式 PE 产品化（`A5`）**：1000 Hz 原 Munk 深度加密尚未收敛，6 个实验性弱形式模块尚未完成四频点整场与无限尾项认证。
3. **求解器独立性与高级物理（`A6`）**：`PROSIM` 仍共享 `SNAPRD`、`ORCA` 共同分支仍共享 `OAST`；2D/3D 界面粗糙度散射、变密度水体、`Field3D` 原生实现、`Scooter`/`Sparc`/`Bounce`/`KrakEL` 与 GPU（`bellhopcuda`）均在后续规划中；`inversion-agent/tests/test_orca.py` 的 2 项前序相位/阈值断言待跨仓统一裁定。
4. **工程治理与生态演进（`A7` 与 `v2.3+`）**：
   - 将跨平台 `prange` 多核模式推广至 `Bellhop 2D`、`OAST` 与 `run_uq_sweep` 集合并行；
   - 在 GitHub Actions CI 中扩展 Windows 与 macOS 多平台矩阵；
   - 拆分 `gama.py` / `orca.py` / `oases.py` 超大单文件、推进独立 `acoustic-forward-core` 分包（含按需 Rust/C++ 原生热点核）并清理本地大体积历史缓存目录。

---

## 参考文献

完整 BibTeX 文献条目见 [references.bib](references.bib)，涵盖：
- Porter, M. B. (2011/2026). *The Acoustics Toolbox (BELLHOP, BELLHOP3D, KRAKEN, FIELD)*.
- Gerstoft, P. (1997/2007). *SAGA Users Guide (SNAP, SNAPRD, PROSIM, OASES, ORCA, GAMA, RAMGeo, POPP, TPEM)*.
- Jensen, F. B., Kuperman, W. A., Porter, M. B., & Schmidt, H. (2011). *Computational Ocean Acoustics* (2nd ed.), Springer.
- Collins, M. D. (1993). A split-step Padé solution for the parabolic equation method. *J. Acoust. Soc. Am.*, 93(4), 1736–1742.
- Mackenzie, K. V. (1981). Nine-term equation for sound speed in the oceans. *J. Acoust. Soc. Am.*, 70(3), 807–812.
- Chen, C.-T., & Millero, F. J. (1977) / Fofonoff, N. P., & Millard, R. C. (1983). *Algorithms for computation of fundamental properties of seawater (UNESCO Tech. Pap. Mar. Sci. 44)*.
