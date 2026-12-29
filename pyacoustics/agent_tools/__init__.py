"""Deterministic agent-facing tools for acoustics-agent.

Layer 2 of the architecture roadmap: zero LLM dependencies, structured JSON
contracts, self-correctable errors, physics pre-flight checks, solver routing,
field feature extraction, and receipt-anchored forward/refinement execution.
"""

from pyacoustics.agent_tools.capabilities import (
    MODEL_CAPABILITY_RULES,
    ModelCapabilityRule,
    are_physically_orthogonal,
    get_model_capabilities,
    is_independent_cross_check,
    select_orthogonal_cross_check,
)
from pyacoustics.agent_tools.contracts import ToolError, ToolResult, classify_exception, to_json_compatible
from pyacoustics.agent_tools.features import extract_field_features
from pyacoustics.agent_tools.ocean_ingest import build_scene_from_ocean_data
from pyacoustics.agent_tools.runner import compare_models, run_forward, run_refinement_study_tool
from pyacoustics.agent_tools.scene import (
    AVAILABLE_BENCHMARKS,
    COMMON_2D_TL_MODELS,
    KNOWN_MODEL_LIMITATIONS,
    build_scene,
    list_benchmarks,
    list_models,
    recommend_solvers,
    validate_scene,
)
from pyacoustics.agent_tools.sensitivity_tool import compute_sensitivity
from pyacoustics.agent_tools.verify import run_auto_verify
from pyacoustics.agent_tools.workflows import (
    PARAMETER_ALIASES,
    resolve_parameter_path,
    run_placement_search,
    run_study,
    run_uq_sweep,
)

__all__ = [
    "AVAILABLE_BENCHMARKS",
    "COMMON_2D_TL_MODELS",
    "KNOWN_MODEL_LIMITATIONS",
    "MODEL_CAPABILITY_RULES",
    "ModelCapabilityRule",
    "PARAMETER_ALIASES",
    "ToolError",
    "ToolResult",
    "are_physically_orthogonal",
    "build_scene",
    "build_scene_from_ocean_data",
    "classify_exception",
    "compare_models",
    "compute_sensitivity",
    "extract_field_features",
    "get_model_capabilities",
    "is_independent_cross_check",
    "list_benchmarks",
    "list_models",
    "recommend_solvers",
    "resolve_parameter_path",
    "run_auto_verify",
    "run_forward",
    "run_placement_search",
    "run_refinement_study_tool",
    "run_study",
    "run_uq_sweep",
    "select_orthogonal_cross_check",
    "to_json_compatible",
    "validate_scene",
]
