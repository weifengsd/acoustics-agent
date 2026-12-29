"""Machine-readable model capability, orthogonality, and limitation rules.

Structured mirror of ``docs/development/model_inventory.md`` and
``docs/development/current_status.md`` consumed by ``validate_scene``,
``recommend_solvers``, and ``run_auto_verify``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from pyacoustics.agent_tools.contracts import ToolResult


@dataclass(frozen=True)
class ModelCapabilityRule:
    """Machine-readable applicability, kernel-sharing, and refinement metadata."""

    name: str
    physics_family: str
    common_2d_tl: bool
    supports_range_dependent: bool
    supports_3d: bool
    outputs: tuple[str, ...]
    shared_kernel_group: str
    default_refinement_axis: tuple[str, str] | None  # (control_field, "decrease" | "increase")
    default_refinement_factor: float = 2.0
    min_recommended_h_over_lambda: float = 0.0
    max_verified_freq_hz: float | None = None
    limitations: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL_CAPABILITY_RULES: dict[str, ModelCapabilityRule] = {
    "bellhop": ModelCapabilityRule(
        name="bellhop",
        physics_family="ray",
        common_2d_tl=True,
        supports_range_dependent=True,
        supports_3d=False,
        outputs=("pressure", "transfer_function", "transmission_loss", "intensity", "arrivals", "rays"),
        shared_kernel_group="bellhop_2d",
        default_refinement_axis=("step_m", "decrease"),
        default_refinement_factor=2.0,
        min_recommended_h_over_lambda=5.0,
        limitations=(
            "High-frequency ray/beam approximation; accuracy degrades at low frequency (H/lambda < 5) and near caustics.",
            "Native 2D Bellhop requires constant water density 1.0 g/cm^3 and does not model boundary roughness/scattering.",
        ),
    ),
    "bellhop3d": ModelCapabilityRule(
        name="bellhop3d",
        physics_family="ray_3d",
        common_2d_tl=False,
        supports_range_dependent=True,
        supports_3d=True,
        outputs=("pressure", "transfer_function", "transmission_loss", "intensity", "arrivals", "rays"),
        shared_kernel_group="bellhop_3d",
        default_refinement_axis=("step_size", "decrease"),
        default_refinement_factor=2.0,
        min_recommended_h_over_lambda=5.0,
        limitations=(
            "Canonical 7-axis 3D ray/beam solver with cross-platform multi-core FP64 parallelization (v1.2.2+).",
            "Does not model boundary roughness/scattering or variable water density; upstream AT-2026 grain-size/province strict thresholds remain tracked in A3.",
        ),
    ),
    "kraken": ModelCapabilityRule(
        name="kraken",
        physics_family="normal_mode",
        common_2d_tl=True,
        supports_range_dependent=False,
        supports_3d=False,
        outputs=("pressure", "transfer_function", "transmission_loss", "modes"),
        shared_kernel_group="kraken",
        default_refinement_axis=("depth_step_m", "decrease"),
        default_refinement_factor=2.0,
        limitations=(
            "Default phase-speed band [min(c_water), bottom.c_p] omits high-angle leaky/continuum energy in shallow near-field; set phase_speed_limits and radial_transform='hankel' when needed.",
            "Does not model open continuous spectrum or full non-Hermitian range-dependent coupling.",
        ),
    ),
    "snap": ModelCapabilityRule(
        name="snap",
        physics_family="normal_mode",
        common_2d_tl=True,
        supports_range_dependent=False,
        supports_3d=False,
        outputs=("pressure", "transfer_function", "transmission_loss"),
        shared_kernel_group="snap_family",
        default_refinement_axis=("depth_step_m", "decrease"),
        default_refinement_factor=2.0,
        limitations=(
            "Bound-pole normal-mode sum only; omits continuous/leaky spectrum (e.g. munk50 shadow-zone P95 ~8.96 dB vs OAST).",
        ),
    ),
    "snaprd": ModelCapabilityRule(
        name="snaprd",
        physics_family="normal_mode",
        common_2d_tl=True,
        supports_range_dependent=True,
        supports_3d=False,
        outputs=("pressure", "transfer_function", "transmission_loss"),
        shared_kernel_group="snap_family",
        default_refinement_axis=("depth_step_m", "decrease"),
        default_refinement_factor=2.0,
        limitations=(
            "Range-independent common scene is bit-identical to SNAP; strong range-dependent mode coupling is outside current verification scope.",
        ),
    ),
    "prosim": ModelCapabilityRule(
        name="prosim",
        physics_family="normal_mode",
        common_2d_tl=True,
        supports_range_dependent=True,
        supports_3d=False,
        outputs=("pressure", "transfer_function", "transmission_loss"),
        shared_kernel_group="snap_family",
        default_refinement_axis=("depth_step_m", "decrease"),
        default_refinement_factor=2.0,
        limitations=(
            "Common 2D entry delegates to SNAPRD (shared kernel, not an independent oracle).",
        ),
    ),
    "ramgeo": ModelCapabilityRule(
        name="ramgeo",
        physics_family="parabolic_equation",
        common_2d_tl=True,
        supports_range_dependent=True,
        supports_3d=False,
        outputs=("pressure", "transfer_function", "transmission_loss"),
        shared_kernel_group="ramgeo",
        default_refinement_axis=("depth_step_m", "decrease"),
        default_refinement_factor=2.0,
        max_verified_freq_hz=250.0,
        limitations=(
            "1000 Hz deep-ocean Munk depth-axis convergence remains open (audit item A5); validate depth_step_m and pade_terms at high frequency.",
        ),
    ),
    "oast": ModelCapabilityRule(
        name="oast",
        physics_family="wavenumber_integration",
        common_2d_tl=True,
        supports_range_dependent=False,
        supports_3d=False,
        outputs=("pressure", "transfer_function", "transmission_loss"),
        shared_kernel_group="oast_family",
        default_refinement_axis=("samples", "increase"),
        default_refinement_factor=2.0,
        limitations=(
            "Full-wave wavenumber integration anchor for c-linear common scenes; high-frequency infinite spectral tail remains tracked.",
        ),
    ),
    "orca": ModelCapabilityRule(
        name="orca",
        physics_family="wavenumber_integration",
        common_2d_tl=True,
        supports_range_dependent=False,
        supports_3d=False,
        outputs=("pressure", "transfer_function", "transmission_loss"),
        shared_kernel_group="oast_family",
        default_refinement_axis=("samples", "increase"),
        default_refinement_factor=2.0,
        limitations=(
            "Common fluid spectral branch shares OAST (-conj(OAST)); not an independent oracle relative to OAST.",
        ),
    ),
    "gama": ModelCapabilityRule(
        name="gama",
        physics_family="ray",
        common_2d_tl=True,
        supports_range_dependent=False,
        supports_3d=False,
        outputs=("pressure", "transfer_function", "transmission_loss"),
        shared_kernel_group="gama",
        default_refinement_axis=("maximum_bounces", "increase"),
        default_refinement_factor=2.0,
        min_recommended_h_over_lambda=5.0,
        limitations=(
            "Supports isovelocity fast path and stratified 3-leg Snell-slowness multicycle solver; high-frequency ray approximation.",
        ),
    ),
    "oasr": ModelCapabilityRule(
        name="oasr",
        physics_family="reflection",
        common_2d_tl=False,
        supports_range_dependent=False,
        supports_3d=False,
        outputs=(),
        shared_kernel_group="oasr",
        default_refinement_axis=None,
        limitations=("Reflection loss (dB vs grazing angle/frequency), not propagation TL.",),
    ),
    "popp": ModelCapabilityRule(
        name="popp",
        physics_family="reverberation",
        common_2d_tl=False,
        supports_range_dependent=False,
        supports_3d=False,
        outputs=(),
        shared_kernel_group="popp",
        default_refinement_axis=None,
        limitations=("Reverberation level (dB vs time), not propagation TL.",),
    ),
    "tpem": ModelCapabilityRule(
        name="tpem",
        physics_family="electromagnetic",
        common_2d_tl=False,
        supports_range_dependent=True,
        supports_3d=False,
        outputs=(),
        shared_kernel_group="tpem",
        default_refinement_axis=None,
        limitations=("Electromagnetic parabolic equation (EM path loss/clutter), not underwater acoustic TL.",),
    ),
    "field3d": ModelCapabilityRule(
        name="field3d",
        physics_family="external_3d",
        common_2d_tl=False,
        supports_range_dependent=True,
        supports_3d=True,
        outputs=(),
        shared_kernel_group="field3d",
        default_refinement_axis=None,
        limitations=("External Acoustics Toolbox runtime only; no native Python 3D modal implementation.",),
    ),
}


def is_independent_cross_check(primary: str, cross_check: str) -> bool:
    """Return True iff two solvers do not share an underlying numerical kernel."""
    p_rule = MODEL_CAPABILITY_RULES.get(primary.lower())
    c_rule = MODEL_CAPABILITY_RULES.get(cross_check.lower())
    if p_rule is None or c_rule is None:
        return primary.lower() != cross_check.lower()
    return p_rule.shared_kernel_group != c_rule.shared_kernel_group


def are_physically_orthogonal(primary: str, cross_check: str) -> bool:
    """Return True iff two solvers use distinct physical formulations and kernels."""
    p_rule = MODEL_CAPABILITY_RULES.get(primary.lower())
    c_rule = MODEL_CAPABILITY_RULES.get(cross_check.lower())
    if p_rule is None or c_rule is None:
        return False
    return (
        p_rule.shared_kernel_group != c_rule.shared_kernel_group
        and p_rule.physics_family != c_rule.physics_family
    )


def select_orthogonal_cross_check(primary: str, *, frequency_hz: float = 100.0) -> str:
    """Choose a physically orthogonal, kernel-independent cross-check solver for 2D TL."""
    p = primary.lower()
    if p in {"bellhop", "gama"}:
        return "kraken"
    if p in {"kraken", "snap", "snaprd", "prosim"}:
        return "oast" if frequency_hz <= 250.0 else "bellhop"
    if p in {"oast", "orca"}:
        return "kraken"
    if p == "ramgeo":
        return "kraken" if frequency_hz <= 250.0 else "bellhop"
    return "kraken"


def get_model_capabilities() -> ToolResult:
    """Return machine-readable model capability, orthogonality, and limitation rules."""
    return ToolResult(
        ok=True,
        tool="get_model_capabilities",
        data={
            "count": len(MODEL_CAPABILITY_RULES),
            "models": {name: rule.to_dict() for name, rule in MODEL_CAPABILITY_RULES.items()},
        },
    )
