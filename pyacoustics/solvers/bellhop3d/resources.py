"""3D output-allocation admission; beam state and process RSS are separate."""
import numpy as np


def output_budget_mib(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("max_output_mib must be finite and positive")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("max_output_mib must be finite and positive") from exc
    if not np.isfinite(result) or result <= 0:
        raise ValueError("max_output_mib must be finite and positive")
    return result
