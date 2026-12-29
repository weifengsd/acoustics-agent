# Acoustics Agent 智能体功能架构与演进路线图

> **文档状态**：演进路线图（Phase 1–3 已全部落地：Phase 1 `v1.3.0` → Phase 2 `v1.4.0` → Phase 3 `v2.0.0`）
> **制定日期**：2026-12-29
> **当前版本**：`acoustics-agent` `v2.0.0`
> **适用范围**：指导 `acoustics-agent` 从“确定性水声仿真计算库”向“物理感知的智能体引擎”演进，同时保持与下游仓库（如 `inversion-agent`、`acoustics-agent-web`）的正演接口兼容。

---

## 1. 现状基线与核心差距

### 1.1 已实现资产（当前基线）

截至 `v1.2.1`，仓库已具备较强的确定性水声正演与工程审计基础：

- **多模型原生正演内核**：`pyacoustics/solvers/` 统一托管 Bellhop、Bellhop3D、Kraken/Field、SNAP、SNAPRD、OAST、ORCA、GAMA、RAMGeo、PROSIM 等求解器，并作为 `inversion-agent` 等下游项目的上游正演源码宿主。
- **模型中立契约与会话复用**：`pyacoustics/forward.py` 提供 `ForwardModel`、`ForwardRequest`、`ForwardOutput`、`RunGrid` 及 `PreparedForwardSession`；`pyacoustics/models.py` 提供统一创建入口。
- **受控收敛研究与执行溯源**：`pyacoustics/convergence.py` 提供 `RefinementAxis`、`FieldTolerance` 与 `RefinementStudy`；`pyacoustics/execution.py` 提供 `execution_receipt` 与输入哈希摘要，支持可审计复现。

### 1.2 与智能体应用主题的差距

当前对外交互形态仍以静态脚本与单次命令行求解为主，距离智能体应用存在四处结构性缺口：

1. **工具协议层薄弱**：`pyacoustics/cli.py` 仅提供 `run` 子命令；`skills/` 目录下的 `make_env.py`、`run_sim.py`、`plot_sim.py` 仍为早期仅面向单一 Bellhop YAML 的原型脚本，未接入 `ForwardModel` 契约、多模型对比与收敛模块，也未提供标准 MCP（Model Context Protocol）服务。
2. **缺少面向 LLM 的语义压缩层**：仿真输出以复声压数组、TL 矩阵和静态图片为主，缺少确定性的声场物理特征提取工具，大模型难以基于精确数值开展推理，容易出现“看图编造结论”的幻觉。
3. **缺少物理感知的自主决策与自检闭环**：模型选择、网格步长调整、模态截断排查和跨模型交叉验证仍完全依赖人工编写脚本，尚未转化为可由智能体自主触发的闭环流程。
4. **任务形态停留在“单次前向计算”**：现有入口回答的是“给定输入参数，TL 是多少”，尚不支持“面向工程目标（如最小盲区布放、参数不确定性评估、现象归因）自主规划实验并输出带证据报告”的任务级工作流。

---

## 2. 核心设计原则与架构边界

### 2.1 设计原则

1. **物理内核与智能体编排解耦**：绝不将 LLM 调用、提示词或厂商 SDK 硬编码进 `pyacoustics/solvers/` 与 `pyacoustics/forward.py`。正演内核保持 100% 确定性、离线可测、零 LLM 依赖。
2. **工具确定性优先，推理交由 Agent**：所有物理校验、声场特征提取、数值误差评估必须由确定性 Python 工具计算，LLM 仅负责意图理解、策略规划、工具调度与结果综合。
3. **证据锚定与透明限制**：智能体产出的物理结论必须关联 `execution_receipt`（输入哈希、模型版本、控制参数与误差指标），并显式遵守 `docs/development/model_inventory.md` 与 `docs/development/current_status.md` 中登记的模型支持域与已知限制。
4. **协议中立**：通过标准 MCP 与 JSON CLI 暴露能力，使 Claude Code、Antigravity、Codex 或自研编排器等任意宿主智能体均可直接调用，不绑定单一模型供应商。

### 2.2 三层解耦目标架构

```text
+-------------------------------------------------------------------+
| Layer 3: Optional Orchestrator（可选任务编排层）                     |
|   - 轻量 CLI 编排（如 acoustics-agent ask / study）                 |
|   - 或交由独立上层应用（如 acoustics-agent-web）承载                 |
+-------------------------------------------------------------------+
                                 |
                    MCP Protocol / JSON CLI / Python API
                                 v
+-------------------------------------------------------------------+
| Layer 2: Agent Tooling & Protocol（核心新增：智能体工具与协议层）    |
|   - pyacoustics/agent_tools/ : 预检、选模路由、特征提取、自检循环    |
|   - pyacoustics/mcp/         : 标准 MCP Server (Tools & Resources) |
|   - skills/                  : 领域 SKILL.md 与宿主 Agent 接入规范  |
+-------------------------------------------------------------------+
                                 |
                ForwardModel / PreparedForwardSession / Convergence
                                 v
+-------------------------------------------------------------------+
| Layer 1: Deterministic Physics Core（现有内核，保持纯净）            |
|   - pyacoustics/solvers/     : Bellhop/3D, Kraken, SAGA 系列求解器  |
|   - pyacoustics/forward.py   : 统一正演契约与能力声明                |
|   - pyacoustics/convergence.py & execution.py : 收敛研究与执行回执   |
+-------------------------------------------------------------------+
```

---

## 3. 六大核心新功能模块设计（规划）

### 3.1 模块一：标准 MCP Server 与结构化 Tool 层

**定位**：替代当前过时的 `skills/*.py` 原型，成为所有外部与内置 Agent 调用本仓库的唯一标准接口。

- **入口形式**：
  - 新增 `acoustics-agent mcp serve`（stdio / 可选 SSE），提供 MCP Tools 与只读 Resources（如基准环境清单、模型能力矩阵、当前已知限制表）。
  - 扩展 `acoustics-agent` CLI，为常用子命令提供 `--json` 结构化输出模式。
- **核心工具集合（规划草案）**：
  - `list_models` / `list_benchmarks`：返回模型能力边界、支持的输出族（`ForwardOutput`）及基准场景列表。
  - `build_scene` / `validate_scene`：基于模板或结构化参数构建标准场景并执行物理预检。
  - `recommend_solvers`：根据场景物理特征与计算预算推荐主求解器及交叉验证求解器。
  - `run_forward`：执行单次或批量正演计算，返回产物路径、`execution_receipt` 与关键诊断信息。
  - `extract_field_features`：从计算结果中提取结构化声场特征摘要。
  - `run_refinement_study`：封装 `pyacoustics/convergence.py`，执行指定控制轴的加密收敛研究。
  - `compare_models`：在同一共同场景下对多个求解器执行横向对比并输出误差统计（MAE、最大误差、复声场相对 L2）。
- **可自修正错误契约**：将 `ForwardCapabilityError`、参数越界、模式数截断（`max_modes` 命中上限）、射线未命中接收区等异常，统一包装为包含 `error_code`、`cause`、`suggested_fixes` 的结构化 JSON，支持 Agent 自动修正重试。

### 3.2 模块二：声场特征提取器（Acoustic Feature Extractor）

**定位**：将高维声场数值输出压缩为可供 Agent 精确推理的结构化物理摘要，消除看图臆测。

- **输入**：`ForwardModel` 产出的复声压、TL、声强、到达结构（`arrivals`）、简正波（`modes`）或射线轨迹（`rays`）。
- **输出（结构化 JSON 特征）**：
  - **传输损失统计**：指定距离/深度子域内的 TL 均值、中位数、极小/极大值、超过给定阈值（如 > 80 dB）的盲区占比与空间包围盒。
  - **传播结构特征**：声道轴深度、主会聚区（CZ）距离位置与相对增益、表面/深海影区边界。
  - **多途到达特征**：首达波时延、直达/海面反射/海底反射路径数量与能量占比、时延扩展（RMS delay spread）。
  - **模态特征**：发现的离散模态总数、是否触发 `max_modes` 截断、截止频率估算及前 $K$ 阶主控模态能量占比。
  - **溯源绑定**：每份特征摘要强制携带对应结果的 `execution_receipt` 摘要与坐标范围。

### 3.3 模块三：物理合理性预检与自适应模型路由器

**定位**：利用仓库平级整合 10+ 种异构求解器的优势，将水声建模经验编码为确定性预检与路由策略。

- **物理预检器（`validate_scene`）**：
  - 检查无量纲物理尺度：水深-波长比 $H/\lambda$、频段与高频射线近似适用性、海底临界角与声速剖面单调性/极值点。
  - 检查数值采样条件：接收距离/深度步长是否满足空间采样要求、相速度搜索区间是否覆盖水体与海底声速范围、射线发射角覆盖范围是否合理。
  - 输出分级告警：`error`（阻断求解）、`warning`（物理或数值风险提示）、`info`（参数优化建议）。
- **模型路由器（`recommend_solvers`）**：
  - 输入：物理场景、`ForwardRequest`（所需输出族，如 `TL` / `PRESSURE` / `MODES` / `ARRIVALS`）、是否距离相关、是否 3D、精度等级与计算时间预算。
  - 决策规则：结合物理适用域与仓库实测能力矩阵（显式规避已知未关闭限制，如 RAMGeo 1000 Hz 深度轴问题、OASR/POPP/TPEM 非标准水声传播 TL 输出等），返回排序后的求解方案：`primary_solver`、`cross_check_solver`、`recommended_controls` 及物理理由。

### 3.4 模块四：自主收敛验证与跨模型交叉核验循环（Auto-Verify Loop）

**定位**：将 `pyacoustics/convergence.py` 与多模型横向对比能力封装为 Agent 可调用的闭环验证原语。

- **单模型数值收敛闭环**：
  - 仿真完成后自动检查回执与诊断标志（如 `mode_cap_applied`、射线步长/束数覆盖度）。
  - 若未满足目标容限（`FieldTolerance`，如 TL MAE 或复声场相对 L2），沿预设 `RefinementAxis`（如 `depth_step_m`、`num_beams`、`phase_speed_limits`）自动加密重算，直至 `sampled_stable=True` 或触达算力/内存预算上限。
- **跨模型一致性审计**：
  - 针对关键结论，自动调度物理机制正交的第二求解器（例如高频/过渡频段用 Bellhop vs Kraken 或 GAMA）在同场景同网格下核验。
  - 明确区分“相干 vs 非相干”口径，输出偏差指标与置信等级（`verified` / `divergent` / `budget_exhausted`）；若不收敛或模型间分歧超阈，必须如实报告原因而非强行下结论。

### 3.5 模块五：目标驱动的布放优化与不确定性探索工作流

**定位**：基于 `PreparedForwardSession` 的低开销重复求解能力，把单次前向计算升级为目标驱动的闭环探索。

- **典型工程任务流**：
  1. **声源/接收阵布放寻优**：给定海洋环境与目标覆盖区域（距离/深度窗口），以最小化盲区面积或最大化平均接收级为目标，Agent 自主规划“粗网格扫描 → 局部加密/灵敏度分析 → 最优解复核”流程。
  2. **环境参数不确定性量化（UQ）**：当用户提供区间型先验（如“海底声速 1600–1750 m/s、跃层深度 ±5 m”）时，自动展开参数扰动集合计算，汇总 TL 分位数与稳健性结论。
  3. **与下游反演协同**：为 `inversion-agent` 保留统一会话与灵敏度/雅可比扩展点，形成“正演探索—假设筛选—反演估计”的上下游衔接。

### 3.6 模块六：证据驱动的假设检验与可复现研究报告

**定位**：面向科研与工程分析，将多组对照实验自动化整理为可审计交付物。

- **工作流模式**：提出物理假设（如跃层折射 vs 海底吸收导致的异常衰减） → 自动构造控制变量对照实验矩阵 → 批量运行并提取声场特征 → 生成结构化结论与复现配置包。
- **可审计约束**：报告中引用的所有关键数值、图表路径、误差阈值均来源于结构化特征 JSON 与 `execution_receipt`，并遵循仓库现有文档规范（严格区分已验证、未收敛与假设估算）。

---

## 4. 分阶段演进路线图与验收标准

### Phase 1：Agent-Ready 工具层与 MCP 接入（MVP，优先级最高）

- **目标**：在不改动求解器核心的前提下，让任意外部宿主 Agent 能够安全、结构化、带诊断地驱动 `acoustics-agent`。
- **交付物**：
  - 新增 `pyacoustics/agent_tools/`：实现 `validate_scene`、`recommend_solvers`、`extract_field_features` 及统一的 `ToolResult` / 结构化错误契约。
  - 新增 `pyacoustics/mcp/` 与 `acoustics-agent mcp serve` 命令（作为可选依赖 `[mcp]`，不增加核心包强依赖）。
  - 重构或归档旧版 `skills/*.py`，新增面向宿主 Agent 的标准 `SKILL.md` 使用规范与端到端示例。
  - 新增对应单元测试（覆盖工具 Schema 校验、错误自修正字段、特征提取数值正确性与离线可运行性）。
- **验收标准**：外部 Agent 仅通过 MCP 工具即可完成“自然语言需求 → 场景构建与预检 → 自动选模求解 → 提取声场特征并输出带回执的物理结论”全链路，且现有全部正演回归测试 100% 不受影响。

### Phase 2：物理自检与跨模型核验闭环（核心差异化）

- **目标**：把仓库的多模型矩阵与 `convergence.py` 转化为智能体的自动质量门禁。
- **交付物**：
  - 实现 `run_auto_verify`（自动加密收敛 + 跨模型横向比对 + 置信度分级输出）。
  - 将 `docs/development/model_inventory.md` 中的模型适用域与已知限制结构化为机器可读的规则清单，供 `recommend_solvers` 与 `validate_scene` 消费。
  - 在 `pekeris100`、`munk50` 等基准场景上建立闭环自检回归测试。
- **验收标准**：针对故意设置的欠采样参数或受限模型选择，工具闭环能够自动检出风险、触发加密或切换交叉验证模型，并在预算耗尽时如实返回未收敛诊断。

### Phase 3：任务级编排与生态联动（应用深化）

- **目标**：支持面向工程目标的多轮探索工作流，并与周边仓库协同。
- **交付物**：
  - 基于 `PreparedForwardSession` 实现布放寻优与参数不确定性量化工具（`run_placement_search`、`run_uq_sweep`）。
  - 可选提供轻量级内置编排入口（如 `acoustics-agent study`）或标准任务配置模板，供 `acoustics-agent-web` 等前端项目直接复用。
  - 建立与 `inversion-agent` 的联合场景样例，打通“正演预检—参数探索—反演验证”链路。
- **验收标准**：能够针对典型浅海/深海目标任务自动产出可复现实验包、定量对比表与带 `execution_receipt` 的分析报告。

---

## 5. 非目标与风险边界

- **不重造通用 Agent 框架**：不在本仓库内从零维护复杂的通用对话框架、记忆数据库或前端聊天 UI；优先通过 MCP 与工具契约对接成熟宿主 Agent 或独立应用仓库（如 `acoustics-agent-web`）。
- **不以智能体包装掩盖数值局限**：智能体层不得静默忽略模型限制或降低既有回归验收阈值；所有未关闭的数值问题仍按 `docs/development/current_status.md` 与 `docs/development/project_audit_2026_12_06.md` 如实透传。
- **不破坏上游源码宿主职责**：核心依赖列表（`pyproject.toml` 中的 `dependencies`）保持轻量，MCP/Agent 编排相关依赖统一放入 `optional-dependencies`（如 `.[mcp]`、`.[agent]`）。
