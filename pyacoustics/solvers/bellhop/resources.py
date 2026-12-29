"""Array-state estimates for one native 2D beam solve, not a process RSS cap."""
import numpy as np


FLOAT_STATE_FIELDS = (
    "ray_r", "ray_z", "ray_c", "ray_tau", "ray_p", "ray_q",
    "ray_p_secondary", "ray_q_secondary", "ray_dc_dr", "ray_dc_dz",
    "ray_phase", "ray_xi", "ray_zeta",
)
INT_STATE_FIELDS = ("ray_top_bnc", "ray_bot_bnc", "ray_npts")
COMPLEX_STATE_FIELDS = ("ray_amp",)
STATE_FIELDS = FLOAT_STATE_FIELDS + INT_STATE_FIELDS + COMPLEX_STATE_FIELDS + ("ray_alphas",)


class BeamStateBudgetError(MemoryError):
    """Raised before allocation when the declared beam-state budget is exceeded."""

    def __init__(self, plan):
        self.plan = dict(plan)
        super().__init__(
            f"Bellhop beam state needs an estimated {plan['estimated_mib']:.3f} MiB, "
            f"budget {plan['budget_mib']:.3f} MiB; beams={plan['beams']}, "
            f"points={plan['points_per_ray']}. No field was computed. "
            "Increase the explicit budget or choose different controls."
        )


def beam_budget_mib(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("max_beam_state_mib must be a finite positive number")
    try:
        budget = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("max_beam_state_mib must be a finite positive number") from error
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("max_beam_state_mib must be a finite positive number")
    return budget


def beam_batch_size(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError("beam_batch_size must be a nonnegative integer")
    return int(value)


def beam_state_plan(beams, points_per_ray, has_water_loss, cerveny, budget_mib):
    budget = beam_budget_mib(budget_mib)
    if beams < 1 or int(beams) != beams or points_per_ray < 2 or int(points_per_ray) != points_per_ray:
        raise ValueError("Beam-state counts must be positive integers, with at least two points")
    beams, points_per_ray = int(beams), int(points_per_ray)
    # Returned matrices: 13 float64, 2 int64, one complex128 per cell.
    cell_bytes = 136 + (8 if has_water_loss else 0)
    retained = beams * points_per_ray * cell_bytes + beams * 16
    # The previous ray/secondary tuple can remain alive during the next RHS
    # allocation. Include two/three trace tuples and four gradient vectors.
    working = points_per_ray * ((3 if cerveny else 2) * 112 + 32) + beams * 16
    estimated = retained + working
    return {
        "beams": beams, "points_per_ray": points_per_ray,
        "has_water_loss": bool(has_water_loss), "cerveny": bool(cerveny),
        "retained_array_bytes": retained, "working_array_bytes": working,
        "estimated_bytes": estimated, "estimated_mib": estimated / 2**20,
        "budget_mib": budget, "scope": "beam NumPy state and working arrays; excludes process RSS and output fields",
    }


def require_beam_state_budget(plan):
    if plan["estimated_mib"] > plan["budget_mib"]:
        raise BeamStateBudgetError(plan)


def returned_beam_state_bytes(data):
    arrays={name for name,value in data.items() if isinstance(value,np.ndarray)}
    if arrays!=set(STATE_FIELDS):
        raise ValueError("Beam state array catalogue changed; update resource estimates")
    return sum(data[name].nbytes for name in STATE_FIELDS)
