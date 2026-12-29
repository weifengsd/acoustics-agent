# CLAUDE_ZH.md - `acoustics-agent` 开发指南（`v2.2.0`）

本文件面向参与 `acoustics-agent` 代码库开发的工程师与 AI 助手。

## 构建与测试命令
- **静态语法检查**：`flake8 --select=E9,F63,F7,F82 pyacoustics/`
- **核心单元测试**：`python -m pytest tests/unit/test_cli.py tests/unit/test_agent_tools.py tests/unit/test_auto_verify.py tests/unit/test_agent_workflows.py tests/unit/test_sensitivity.py tests/unit/test_ocean_data.py -q`
- **跨模型基准测试**：`python -m tools.benchmark_forward_models`
- **文档链接校验**：`python tools/check_documentation.py`
- **开发模式安装**：`pip install -e ".[dev,mcp]"`

## 代码规范
- **命名**：函数/变量使用 `snake_case`，类使用 `PascalCase`。
- **类型标注**：使用 Python 3.10+ 类型注解。
- **物理内核（Numba）**：`pyacoustics/solvers/` 中的热点计算使用 `@njit` / `@njit(parallel=True)` + `prange`：
  - 禁止在 JIT 函数内构造 Python 对象（类/字典）；
  - 并行核保持跨平台（macOS / Windows / Linux）全 FP64，采用线程私有缓冲与确定性规约。
- **配置与解耦**：核心配置使用 `pyacoustics/schema.py` 中的 `dataclass`；绝不在 `pyacoustics/solvers/` 或 `pyacoustics/forward.py` 中引入任何 LLM SDK 或提示词。

## 架构概览
- **物理正演核**：`pyacoustics/solvers/`、`forward.py`、`models.py`、`sensitivity.py`、`ocean_data.py`。
- **智能体工具与 MCP**：`pyacoustics/agent_tools/`、`pyacoustics/mcp/server.py`（14 个工具 + 4 个只读资源）。
- **CLI 与宿主技能**：`pyacoustics/cli.py`（`run`、`tools`、`mcp`、`study`）与 `skills/SKILL.md`。
