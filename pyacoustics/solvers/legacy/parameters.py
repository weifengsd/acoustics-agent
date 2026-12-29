"""Explicit parameter-space data structures for compatibility workflows."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log2
from typing import Iterable, Sequence

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class ParameterSpec:
    physical_index: int
    layer_index: int
    minimum: float
    maximum: float
    points: int
    third_index: int | None = None
    prior_weight: float | None = None
    name: str | None = None
    value_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.points < 1:
            raise ValueError("points must be at least one")
        if self.maximum < self.minimum:
            raise ValueError("maximum must be greater than minimum")
        if not np.isfinite(self.value_scale) or self.value_scale == 0.0:
            raise ValueError("value_scale must be finite and nonzero")

    @property
    def step(self) -> float:
        if self.points == 1:
            return self.maximum - self.minimum
        return (self.maximum - self.minimum) / (self.points - 1)

    @property
    def bits(self) -> int:
        return 0 if self.points == 1 else ceil(log2(self.points))

    def decode(self, index: int) -> float:
        if not 0 <= index < self.points:
            raise ValueError(f"index {index} outside [0, {self.points - 1}]")
        return self.minimum + self.step * index

    def encode(self, value: float, *, strict: bool = True) -> int:
        outside = value < self.minimum or value > self.maximum
        if outside and strict:
            raise ValueError(
                f"value {value} outside [{self.minimum}, {self.maximum}]"
            )
        if self.maximum == self.minimum:
            return 0
        # Fortran assigns (x-min)/df + 0.5 to INTEGER, truncating toward zero.
        return int(np.trunc((value - self.minimum) / self.step + 0.5))


@dataclass(frozen=True)
class ParameterSpace:
    parameters: tuple[ParameterSpec, ...]

    def __init__(self, parameters: Iterable[ParameterSpec]):
        values = tuple(parameters)
        if not values:
            raise ValueError("at least one parameter is required")
        targets: set[tuple[int, int, int | None]] = set()
        for parameter in values:
            target = (
                parameter.physical_index,
                parameter.layer_index,
                parameter.third_index,
            )
            if target in targets:
                raise ValueError(f"duplicate physical parameter target: {target}")
            targets.add(target)
        object.__setattr__(self, "parameters", values)

    def decode(self, indices: Sequence[int]) -> npt.NDArray[np.float64]:
        if len(indices) != len(self.parameters):
            raise ValueError("index vector has the wrong length")
        return np.asarray(
            [spec.decode(int(index)) for spec, index in zip(self.parameters, indices)],
            dtype=np.float64,
        )

    def encode(
        self, values: Sequence[float], *, strict: bool = True
    ) -> npt.NDArray[np.int64]:
        if len(values) != len(self.parameters):
            raise ValueError("value vector has the wrong length")
        return np.asarray(
            [
                spec.encode(float(value), strict=strict)
                for spec, value in zip(self.parameters, values)
            ],
            dtype=np.int64,
        )

    @property
    def points(self) -> npt.NDArray[np.int64]:
        return np.asarray([parameter.points for parameter in self.parameters])

    @property
    def bits(self) -> npt.NDArray[np.int64]:
        return np.asarray([parameter.bits for parameter in self.parameters])

    @property
    def size_log10(self) -> float:
        return float(sum(np.log10(self.points)))
