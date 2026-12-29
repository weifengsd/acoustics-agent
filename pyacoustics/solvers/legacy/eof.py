"""Empirical orthogonal function (EOF) basis-file support."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .legacy_io import LegacyInputError, meaningful_records, numeric_fields


@dataclass(frozen=True)
class EofTarget:
    """One physical model variable driven by an EOF basis."""

    physical_index: int
    layer_index: int
    third_index: int | None = None


@dataclass(frozen=True)
class EofBasis:
    """Parsed EOF targets, shape functions, and starting amplitudes."""

    targets: tuple[EofTarget, ...]
    shape_functions: npt.NDArray[np.float64]
    starting_amplitudes: npt.NDArray[np.float64]
    section_count: int

    @property
    def mode_count(self) -> int:
        return self.shape_functions.shape[1]

    def evaluate(
        self, amplitudes: npt.ArrayLike
    ) -> npt.NDArray[np.float64]:
        values = np.asarray(amplitudes, dtype=np.float64)
        if values.shape != (self.mode_count,):
            raise ValueError("EOF amplitude count does not match the basis")
        return self.shape_functions @ values


def parse_eof_text(text: str, *, three_indices: bool = False) -> EofBasis:
    """Parse the block format consumed by ``gasub.f:eofinit``."""

    records = meaningful_records(text)
    if not records:
        raise LegacyInputError("EOF file is empty")
    header = numeric_fields(records[0])
    if len(header) < 3:
        raise LegacyInputError("EOF header requires mode, point, and block counts")
    mode_count, target_count, section_count = map(int, header[:3])
    if min(mode_count, target_count, section_count) < 1:
        raise LegacyInputError("EOF counts must be positive")
    cursor = 1
    targets: list[EofTarget] = []
    target_width = 3 if three_indices else 2
    for index in range(target_count):
        if cursor >= len(records):
            raise LegacyInputError("EOF target list ended early")
        values = numeric_fields(records[cursor])
        cursor += 1
        if len(values) < target_width:
            raise LegacyInputError(
                f"EOF target {index + 1} requires {target_width} indices"
            )
        targets.append(
            EofTarget(
                physical_index=int(values[0]),
                layer_index=int(values[1]),
                third_index=int(values[2]) if three_indices else None,
            )
        )

    coefficients = np.zeros((target_count, mode_count), dtype=np.float64)
    target_offset = 0
    mode_offset = 0
    for section_index in range(section_count):
        if cursor >= len(records):
            raise LegacyInputError("EOF section list ended early")
        dimensions = numeric_fields(records[cursor])
        cursor += 1
        if len(dimensions) < 2:
            raise LegacyInputError(
                f"EOF section {section_index + 1} requires two dimensions"
            )
        section_modes, section_targets = map(int, dimensions[:2])
        if section_modes < 1 or section_targets < 1:
            raise LegacyInputError("EOF section dimensions must be positive")
        if target_offset + section_targets > target_count:
            raise LegacyInputError("EOF sections contain too many target rows")
        if mode_offset + section_modes > mode_count:
            raise LegacyInputError("EOF sections contain too many modes")
        for row in range(section_targets):
            if cursor >= len(records):
                raise LegacyInputError("EOF coefficient block ended early")
            values = numeric_fields(records[cursor])
            cursor += 1
            if len(values) < section_modes:
                raise LegacyInputError(
                    f"EOF section {section_index + 1} row {row + 1} "
                    f"requires {section_modes} coefficients"
                )
            coefficients[
                target_offset + row,
                mode_offset : mode_offset + section_modes,
            ] = values[:section_modes]
        target_offset += section_targets
        mode_offset += section_modes
    if target_offset != target_count or mode_offset != mode_count:
        raise LegacyInputError(
            "EOF section dimensions do not cover the declared basis"
        )

    starting: list[float] = []
    while cursor < len(records) and len(starting) < mode_count:
        try:
            values = numeric_fields(records[cursor])
        except LegacyInputError:
            cursor += 1
            continue
        cursor += 1
        starting.extend(values)
    if len(starting) < mode_count:
        raise LegacyInputError("EOF starting amplitudes ended early")
    return EofBasis(
        targets=tuple(targets),
        shape_functions=coefficients,
        starting_amplitudes=np.asarray(starting[:mode_count], dtype=np.float64),
        section_count=section_count,
    )
