# `acoustics-agent` Documentation Center (`v2.2.0`)

Welcome to the `acoustics-agent` documentation. All pages below are synchronized with **`v2.2.0`** and verified for local link integrity.

## Whitepapers & Architecture

| Document | Description |
| :--- | :--- |
| [Technical Whitepaper (English)](whitepaper/whitepaper_en.md) | Complete `v2.2.0` architecture, 14-model matrix, multi-core `Bellhop3D`, MCP tools, benchmarks, and open boundaries |
| [技术白皮书（中文）](whitepaper/whitepaper_zh.md) | `v2.2.0` 三层架构、14 模型矩阵、多核 FP64 `Bellhop3D`、14 个 MCP 工具与实测基准 |
| [BibTeX References](whitepaper/references.bib) | References for Acoustics Toolbox, SAGA, Mackenzie (1981), UNESCO (1983), and RAM |
| [Agent Architecture Roadmap](architecture/agent_roadmap.md) | Three-layer agent architecture (Phase 1–3 completed in `v1.3.0`–`v2.0.0`) |

## User & API Guides

| Document | Description |
| :--- | :--- |
| [User Manual (`v2.2.0`)](user/manual.md) | Installation, Python API, CLI (`run`, `tools`, `mcp`, `study`), multi-core `Bellhop3D`, sensitivity, and real ocean data |
| [Forward & Agent API Reference](api/forward_interface.md) | `ForwardModel`, `PreparedForwardSession`, `SensitivityForwardModel`, `ocean_data`, `agent_tools`, and MCP server contracts |
| [Host Agent Skill Guide](../skills/SKILL.md) | Workflow guide for connecting Antigravity, Claude Code, Codex, or custom MCP clients |

## Benchmarks & Status

| Document | Description |
| :--- | :--- |
| [Cross-Model TL Comparison Report](benchmarks/forward_tl_comparison_2026_12_06/report.md) | Same-environment TL curves & quantitative error tables on `pekeris100` (588 cells) and `munk50` (597 cells) |
| [Current Capability & Limitations](development/current_status.md) | Verified scope, 14-model support matrix, and transparent open numerical items |
| [Changelog](../CHANGELOG.md) | Full release history through `v2.2.0` |
