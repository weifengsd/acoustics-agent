"""Structured result and self-correctable error contracts for agent tools."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np

from pyacoustics.forward import ForwardCapabilityError


def to_json_compatible(value: Any) -> Any:
    """Recursively convert NumPy/Path/complex values into JSON-serializable primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if np.isnan(value):
            return "NaN"
        if np.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return to_json_compatible(float(value))
    if isinstance(value, (complex, np.complexfloating)):
        return {"real": to_json_compatible(float(value.real)), "imag": to_json_compatible(float(value.imag))}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [to_json_compatible(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(k): to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_json_compatible(item) for item in value]
    return str(value)


@dataclass(frozen=True)
class ToolError:
    """Structured error payload designed for autonomous agent self-correction."""

    error_code: str
    message: str
    cause: str
    suggested_fixes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return to_json_compatible(asdict(self))


@dataclass(frozen=True)
class ToolResult:
    """Canonical envelope returned by every pyacoustics agent tool."""

    ok: bool
    tool: str
    data: dict[str, Any] = field(default_factory=dict)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    error: ToolError | None = None
    receipt: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "tool": self.tool,
            "data": to_json_compatible(self.data),
            "warnings": to_json_compatible(self.warnings),
            "error": self.error.to_dict() if self.error is not None else None,
            "receipt": to_json_compatible(self.receipt) if self.receipt is not None else None,
        }
        return payload

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def classify_exception(exc: Exception) -> ToolError:
    """Convert solver/contract exceptions into structured self-correctable ToolError."""
    text = str(exc)
    lower = text.lower()

    if isinstance(exc, ForwardCapabilityError):
        fixes = [
            "Call list_models or recommend_solvers to check supported outputs and providers.",
            "Remove unsupported physical fields or switch to a solver supporting this domain.",
        ]
        if "max_path_probes" in lower:
            fixes.insert(0, "Increase controls.max_path_probes or reduce receiver grid / maximum_bounces.")
        return ToolError(
            error_code="CAPABILITY_UNSUPPORTED",
            message=text,
            cause=type(exc).__name__,
            suggested_fixes=fixes,
        )

    if isinstance(exc, MemoryError):
        return ToolError(
            error_code="BUDGET_EXCEEDED",
            message=text,
            cause="MemoryError",
            suggested_fixes=[
                "Coarsen receiver range/depth grid or reduce num_beams / samples.",
                "Increase max_output_mib or beam_batch_size explicitly if memory allows.",
            ],
        )

    if isinstance(exc, FloatingPointError):
        return ToolError(
            error_code="NUMERICAL_DIVERGENCE",
            message=text,
            cause="FloatingPointError",
            suggested_fixes=[
                "Avoid launching horizontal grazing rays directly on SSP gradient vertices.",
                "Refine step_m / depth_step_m or cross-check with a wave model (kraken/oast).",
            ],
        )

    if isinstance(exc, NotImplementedError):
        return ToolError(
            error_code="NOT_IMPLEMENTED",
            message=text,
            cause="NotImplementedError",
            suggested_fixes=[
                "Call list_models to inspect currently supported physics and outputs.",
                "Use a supported solver or switch provider (e.g. provider='at' when AT_BIN_PATH is configured).",
            ],
        )

    if isinstance(exc, (ValueError, TypeError, KeyError)):
        fixes = [
            "Verify parameter names, units (Hz, m, m/s, g/cm^3), and monotonic depth/range axes.",
            "Run validate_scene before calling run_forward.",
        ]
        if "phase_speed_limits" in lower:
            fixes.insert(0, "Ensure phase_speed_limits=(c_min, c_max) satisfies 0 < c_min < c_max.")
        elif "unknown benchmark" in lower:
            fixes.insert(0, "Call list_benchmarks to inspect available named benchmark scenes.")
        elif "unknown" in lower and "model" in lower:
            fixes.insert(0, "Call list_models to inspect valid model names and providers.")
        return ToolError(
            error_code="INVALID_INPUT",
            message=text,
            cause=type(exc).__name__,
            suggested_fixes=fixes,
        )

    return ToolError(
        error_code="EXECUTION_ERROR",
        message=text,
        cause=type(exc).__name__,
        suggested_fixes=[
            "Inspect the error message and run validate_scene to verify scenario integrity.",
        ],
    )
