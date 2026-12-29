"""Interfaces replacing model-specific Fortran symbol substitution."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np
import numpy.typing as npt


class ForwardModelRejected(ValueError):
    """A physically inadmissible candidate rejected before propagation.

    Legacy SAGA communicates this state through ``lwascomp`` and assigns the
    candidate a cost of 10 without aborting the optimization run.  Native
    forward models raise this exception so direct callers retain a useful
    diagnostic while :class:`pyinversion.engine.InversionProblem` can apply
    the historical penalty.
    """


class ForwardModel(Protocol):
    """Contract implemented by SNAP, ORCA, GAMA, and other model ports."""

    name: str

    def initialize(self) -> None:
        """Prepare model-specific immutable state."""

    def predict(self, parameters: Sequence[float]) -> npt.NDArray[np.complex128]:
        """Return response with shape ``(frequency, depth, range)``."""
