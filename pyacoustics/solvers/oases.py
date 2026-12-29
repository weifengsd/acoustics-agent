"""Acoustic layered-media state shared by the OASES model family."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import numpy.typing as npt
from scipy.special import airy, airye, jv, roots_legendre

from .legacy.legacy_io import LegacyInputError, numeric_fields
from .legacy.eof import EofBasis
from .legacy.options import LegacyOptions
from .legacy.parameters import ParameterSpace, ParameterSpec
from .base import ForwardModelRejected


@dataclass
class OasesLayer:
    top_depth: float
    compressional_speed: float
    shear_speed: float
    compressional_attenuation: float
    shear_attenuation: float
    density: float
    roughness: float = 0.0
    implicit_absorption: bool = True


@dataclass
class OasrEnvironment:
    layers: list[OasesLayer]
    frequencies: npt.NDArray[np.float64]
    angles: npt.NDArray[np.float64]
    eof_coefficients: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )
    eof_basis: EofBasis | None = None

    def with_eof_basis(
        self, basis: EofBasis, amplitudes: npt.ArrayLike | None = None
    ) -> "OasrEnvironment":
        """Attach the shape-function basis consumed by OASR's EOF path."""

        updated = deepcopy(self)
        values = (
            basis.starting_amplitudes
            if amplitudes is None
            else np.asarray(amplitudes, dtype=np.float64)
        )
        if values.shape != (basis.mode_count,):
            raise ValueError("OASR EOF amplitude count does not match the basis")
        updated.eof_basis = basis
        updated.eof_coefficients = values.copy()
        updated._apply_eof()
        return updated

    def _assign_physical(
        self, physical: int, layer_index: int, value: float
    ) -> None:
        layer = layer_index - 1
        if not 0 <= layer < len(self.layers):
            raise IndexError("OASR layer index is outside the model")
        target = self.layers[layer]
        if physical == 1:
            target.top_depth = value
        elif physical == 2:
            target.compressional_speed = value
        elif physical == 3:
            target.shear_speed = value
        elif physical == 4:
            target.compressional_attenuation = value
        elif physical == 5:
            target.shear_attenuation = value
        elif physical == 6:
            target.density = value
        elif physical == 7:
            if layer + 1 >= len(self.layers):
                raise IndexError("OASR terminal layer has no thickness")
            delta = value - (
                self.layers[layer + 1].top_depth - target.top_depth
            )
            for following in self.layers[layer + 1 :]:
                following.top_depth += delta
        else:
            raise ValueError(f"unsupported OASR physical parameter {physical}")

    def _apply_eof(self) -> None:
        if self.eof_basis is None:
            return
        generated = self.eof_basis.evaluate(self.eof_coefficients)
        for target, value in zip(self.eof_basis.targets, generated):
            self._assign_physical(
                target.physical_index,
                target.layer_index,
                float(value),
            )

    def with_parameters(
        self, space: ParameterSpace, values: Sequence[float]
    ) -> "OasrEnvironment":
        if len(values) != len(space.parameters):
            raise ValueError("parameter vector has the wrong length")
        updated = deepcopy(self)
        for spec, value in zip(space.parameters, values):
            physical = spec.physical_index
            if physical == 11:
                coefficient = spec.layer_index - 1
                if not 0 <= coefficient < updated.eof_coefficients.size:
                    raise IndexError("OASR EOF coefficient is outside the model")
                updated.eof_coefficients[coefficient] = float(value)
            else:
                updated._assign_physical(
                    physical,
                    spec.layer_index,
                    float(value) * spec.value_scale
                )
        updated._apply_eof()
        return updated


@dataclass(frozen=True)
class ParsedOasr:
    environment: OasrEnvironment
    next_record: int


@dataclass
class OastEnvironment:
    model_options: str
    frequencies: npt.NDArray[np.float64]
    layers: list[OasesLayer]
    source_depth: float
    receiver_depths: npt.NDArray[np.float64]
    array_tilt: float
    minimum_phase_speed: float
    maximum_phase_speed: float
    integration_controls: npt.NDArray[np.int64]
    receiver_ranges: npt.NDArray[np.float64]
    output_domain: str = "range_depth"
    wavenumber_reference_ranges: npt.NDArray[np.float64] | None = None
    eof_coefficients: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )
    eof_basis: EofBasis | None = None
    contour_offset_per_m: float | None = None
    radial_transform: str = "asymptotic"
    vertical_root_storage: str = "cached"
    reuse_depth_states: bool = False
    max_depth_state_cache_mib: float = 256.0
    depth_kernel: str = "numpy"
    depth_kernel_threads: int = 4

    def with_eof_basis(
        self, basis: EofBasis, amplitudes: npt.ArrayLike | None = None
    ) -> "OastEnvironment":
        """Attach an EOF basis and initialize its modal amplitudes."""

        updated = deepcopy(self)
        values = (
            basis.starting_amplitudes
            if amplitudes is None
            else np.asarray(amplitudes, dtype=np.float64)
        )
        if values.shape != (basis.mode_count,):
            raise ValueError("OAST EOF amplitude count does not match the basis")
        updated.eof_basis = basis
        updated.eof_coefficients = values.copy()
        return updated

    def with_parameters(
        self, space: ParameterSpace, values: Sequence[float]
    ) -> "OastEnvironment":
        if len(values) != len(space.parameters):
            raise ValueError("parameter vector has the wrong length")
        updated = deepcopy(self)
        for spec, value in zip(space.parameters, values):
            physical = spec.physical_index
            if physical == 11:
                coefficient = spec.layer_index - 1
                if not 0 <= coefficient < updated.eof_coefficients.size:
                    raise IndexError("OAST EOF coefficient is outside the model")
                updated.eof_coefficients[coefficient] = float(value)
            else:
                updated._assign_physical(
                    physical,
                    spec.layer_index,
                    float(value) * spec.value_scale
                )
        if updated.eof_basis is not None:
            generated = updated.eof_basis.evaluate(
                updated.eof_coefficients
            )
            for target, value in zip(updated.eof_basis.targets, generated):
                updated._assign_physical(
                    target.physical_index,
                    target.layer_index,
                    float(value),
                )
        updated._resolve_gradient_markers()
        return updated

    def _resolve_gradient_markers(self) -> None:
        """Replace OASES ``-999.999`` markers by lower-boundary speeds."""

        for index, layer in enumerate(self.layers[:-1]):
            if -1000.0 < layer.shear_speed < -999.998:
                layer.shear_speed = -self.layers[
                    index + 1
                ].compressional_speed

    def _assign_physical(
        self, physical: int, layer_index: int, value: float
    ) -> None:
        layer = layer_index - 1
        if physical == 8:
            # ``oast11.f`` validates every non-EOF ``par2lay`` value before
            # OASTG later resolves pointer 8 to the source's actual layer in
            # ``forw2grad``.  The declaration is therefore a required valid
            # input tag even though it is not the derivative layer itself.
            if not 0 <= layer < len(self.layers):
                raise IndexError("OAST layer index is outside the model")
            self.source_depth = value
        elif physical == 9:
            if not 0 <= layer < len(self.layers):
                raise IndexError("OAST layer index is outside the model")
            if self.output_domain == "wavenumber_depth":
                raise ValueError(
                    "OAST receiver-range parameters are unavailable in "
                    "wavenumber-depth domain"
                )
            self.receiver_ranges[0] = value
        elif physical == 15:
            if not 0 <= layer < len(self.layers):
                raise IndexError("OAST layer index is outside the model")
            self.receiver_depths += value - self.receiver_depths[0]
        elif physical in {1, 2, 3, 4, 5, 6, 7}:
            if not 0 <= layer < len(self.layers):
                raise IndexError("OAST layer index is outside the model")
            target = self.layers[layer]
            if physical == 1:
                target.top_depth = value
            elif physical == 2:
                target.compressional_speed = value
            elif physical == 3:
                target.shear_speed = value
            elif physical == 4:
                target.compressional_attenuation = value
            elif physical == 5:
                target.shear_attenuation = value
            elif physical == 6:
                target.density = value
            else:
                if layer + 1 >= len(self.layers):
                    raise IndexError("OAST terminal layer has no thickness")
                delta = value - (
                    self.layers[layer + 1].top_depth
                    - target.top_depth
                )
                for following in self.layers[layer + 1 :]:
                    following.top_depth += delta
        else:
            raise ValueError(f"unsupported OAST physical parameter {physical}")


@dataclass(frozen=True)
class ParsedOast:
    environment: OastEnvironment
    next_record: int


def _oas_values(
    records: Sequence[str], cursor: int, label: str, minimum: int = 1
) -> tuple[list[float], int]:
    if cursor >= len(records):
        raise LegacyInputError(f"OASR input ended before {label}")
    values = numeric_fields(records[cursor])
    if len(values) < minimum:
        raise LegacyInputError(f"OASR {label} requires {minimum} values")
    return values, cursor + 1


def parse_oasr_records(records: Sequence[str]) -> ParsedOasr:
    """Parse the layered OASR reflection-coefficient input section."""

    if not records:
        raise LegacyInputError("OASR model section is empty")
    cursor = 0
    values, cursor = _oas_values(records, cursor, "layer count")
    layer_count = int(values[0])
    if layer_count < 2:
        raise LegacyInputError("OASR requires at least two half-spaces")
    layers: list[OasesLayer] = []
    for _ in range(layer_count):
        values, cursor = _oas_values(records, cursor, "layer", 6)
        layers.append(
            OasesLayer(
                top_depth=values[0],
                compressional_speed=values[1],
                shear_speed=values[2],
                compressional_attenuation=values[3],
                shear_attenuation=values[4],
                density=values[5],
                # The compatibility OASR input reads exactly six values and later
                # forces OASES ``ROUGH`` to zero.
                roughness=0.0,
            )
        )
    values, cursor = _oas_values(records, cursor, "frequency grid", 3)
    frequencies = np.linspace(
        values[0], values[1], int(values[2]), dtype=np.float64
    )
    values, cursor = _oas_values(records, cursor, "angle grid", 3)
    angles = np.linspace(
        values[0], values[1], int(values[2]), dtype=np.float64
    )
    return ParsedOasr(
        environment=OasrEnvironment(
            layers=layers,
            frequencies=frequencies,
            angles=angles,
        ),
        next_record=cursor,
    )


def parse_oast_records(
    records: Sequence[str], common_options: LegacyOptions
) -> ParsedOast:
    """Parse OAST synthesis records through the range block."""

    if not records:
        raise LegacyInputError("OAST model section is empty")
    cursor = 0
    model_options = records[cursor].split("!", 1)[0].strip()
    cursor += 1
    values, cursor = _oas_values(records, cursor, "frequency grid", 3)
    first_frequency, last_frequency = values[:2]
    signed_count = int(values[2])
    frequency_count = abs(signed_count)
    if signed_count > 0:
        frequencies = np.linspace(
            first_frequency,
            last_frequency,
            frequency_count,
            dtype=np.float64,
        )
    else:
        frequencies, cursor = _oas_consume(
            records, cursor, frequency_count, "individual frequencies"
        )
    values, cursor = _oas_values(records, cursor, "layer count")
    layer_count = int(values[0])
    layers: list[OasesLayer] = []
    for _ in range(layer_count):
        values, cursor = _oas_values(records, cursor, "layer", 6)
        layers.append(
            OasesLayer(
                top_depth=values[0],
                compressional_speed=values[1],
                shear_speed=values[2],
                compressional_attenuation=values[3],
                shear_attenuation=values[4],
                density=values[5],
                # The compatibility OAST input reads exactly six values and later
                # forces OASES ``ROUGH`` to zero.
                roughness=0.0,
            )
        )
    values, cursor = _oas_values(records, cursor, "source depth")
    source_depth = values[0]
    values, cursor = _oas_values(records, cursor, "receiver grid", 3)
    first_depth, last_depth = values[:2]
    signed_depth_count = int(values[2])
    depth_count = abs(signed_depth_count)
    array_tilt = values[3] if len(values) >= 4 else 0.0
    if signed_depth_count > 0:
        receiver_depths = np.linspace(
            first_depth, last_depth, depth_count, dtype=np.float64
        )
    else:
        receiver_depths, cursor = _oas_consume(
            records, cursor, depth_count, "individual receiver depths"
        )
    values, cursor = _oas_values(records, cursor, "phase-speed bounds", 2)
    minimum_phase_speed, maximum_phase_speed = values[:2]
    values, cursor = _oas_values(records, cursor, "integration controls", 3)
    integration_controls = np.asarray(values, dtype=np.int64)

    wavenumber_domain = common_options.domain == "wavenumber_depth"
    if common_options.iopt[2] in {1, 3, 4} or wavenumber_domain:
        values, cursor = _oas_values(records, cursor, "range count")
        signed_range_count = int(values[0])
        range_count = abs(signed_range_count)
        if signed_range_count > 0:
            receiver_ranges, cursor = _oas_consume(
                records, cursor, range_count, "receiver ranges"
            )
        else:
            values, cursor = _oas_values(records, cursor, "range bounds", 2)
            receiver_ranges = np.linspace(
                values[0], values[1], range_count, dtype=np.float64
            )
    else:
        values, cursor = _oas_values(records, cursor, "range bounds", 2)
        receiver_ranges = np.asarray(values[:2], dtype=np.float64)
    environment = OastEnvironment(
        model_options=model_options,
        frequencies=np.asarray(frequencies, dtype=np.float64),
        layers=layers,
        source_depth=source_depth,
        receiver_depths=receiver_depths,
        array_tilt=array_tilt,
        minimum_phase_speed=minimum_phase_speed,
        maximum_phase_speed=maximum_phase_speed,
        integration_controls=integration_controls,
        receiver_ranges=receiver_ranges,
        output_domain=(
            "wavenumber_depth" if wavenumber_domain else "range_depth"
        ),
        wavenumber_reference_ranges=(
            receiver_ranges.copy() if wavenumber_domain else None
        ),
    )
    if wavenumber_domain:
        # ``read_range_inp`` still consumes one dummy range record for the
        # historical wavenumber workflow.  It is not a physical receiver
        # range: the actual samples are OASES' per-frequency WK0/DLWVNO grid.
        # Build the first-frequency axis now so observation readers and the
        # canonical response shape agree with ``oast11.f``'s NX=NWAVE rule.
        # Automatic sampling is accepted too, provided every frequency has
        # the same number of samples required by the dense response tensor.
        try:
            environment.receiver_ranges = oast_wavenumber_axes(environment)[0]
        except ValueError as error:
            raise LegacyInputError(
                "OAST wavenumber-domain frequencies require a common "
                "integration sample count"
            ) from error
    return ParsedOast(
        environment=environment,
        next_record=cursor,
    )


def _oas_consume(
    records: Sequence[str], cursor: int, count: int, label: str
) -> tuple[npt.NDArray[np.float64], int]:
    collected: list[float] = []
    while len(collected) < count:
        values, cursor = _oas_values(records, cursor, label)
        collected.extend(values)
    return np.asarray(collected[:count], dtype=np.float64), cursor


def _complex_acoustic_wavenumber(
    frequency: float, speed: float, attenuation_db_per_wavelength: float
) -> complex:
    if speed <= 0.0:
        raise ValueError("OASES compressional speed must be positive")
    real = 2.0 * np.pi * frequency / speed
    return complex(
        real,
        real
        * abs(attenuation_db_per_wavelength)
        / (2.0 * np.pi * 8.685889638),
    )


def _oas_downward_vertical(
    squared_wavenumber: complex,
    horizontal: npt.NDArray[np.complex128],
) -> npt.NDArray[np.complex128]:
    vertical = np.sqrt(squared_wavenumber - horizontal**2 + 0.0j)
    vertical = np.where(vertical.imag < 0.0, -vertical, vertical)
    return np.where(
        np.abs(vertical) < 1.0e-14,
        1.0e-14 + 0.0j,
        vertical,
    )


def _oas_elastic_halfspace_impedance(
    layer: OasesLayer,
    frequency: float,
    horizontal: npt.NDArray[np.complex128],
) -> npt.NDArray[np.complex128]:
    """Normal P--SV impedance with zero shear traction at a fluid interface."""

    if layer.shear_speed <= 0.0:
        raise ValueError("elastic OASR half-space requires positive S speed")
    angular_frequency = 2.0 * np.pi * frequency
    compressional = _complex_acoustic_wavenumber(
        frequency,
        layer.compressional_speed,
        layer.compressional_attenuation,
    )
    shear = _complex_acoustic_wavenumber(
        frequency,
        layer.shear_speed,
        layer.shear_attenuation,
    )
    vertical_p = _oas_downward_vertical(
        compressional**2, horizontal
    )
    vertical_s = _oas_downward_vertical(shear**2, horizontal)
    shear_modulus = (
        layer.density * (angular_frequency / shear) ** 2
    )
    horizontal_squared = horizontal**2
    normal_modulus = (
        layer.density * angular_frequency**2
        - 2.0 * shear_modulus * horizontal_squared
    )
    numerator = (
        normal_modulus * (vertical_s**2 - horizontal_squared)
        + 4.0
        * shear_modulus
        * horizontal_squared
        * vertical_p
        * vertical_s
    )
    denominator = (
        angular_frequency
        * vertical_p
        * (vertical_s**2 + horizontal_squared)
    )
    denominator = np.where(
        np.abs(denominator) < 1.0e-20,
        1.0e-20 + 0.0j,
        denominator,
    )
    return np.asarray(numerator / denominator, dtype=np.complex128)


def _oas_elastic_fundamental(
    layer: OasesLayer,
    frequency: float,
    horizontal: complex,
    depth: float,
) -> npt.NDArray[np.complex128]:
    """P--SV displacement/traction basis at a local layer depth."""

    angular_frequency = 2.0 * np.pi * frequency
    compressional = _complex_acoustic_wavenumber(
        frequency,
        layer.compressional_speed,
        layer.compressional_attenuation,
    )
    shear = _complex_acoustic_wavenumber(
        frequency,
        layer.shear_speed,
        layer.shear_attenuation,
    )
    vertical_p = complex(
        _oas_downward_vertical(
            compressional**2,
            np.asarray([horizontal], dtype=np.complex128),
        )[0]
    )
    vertical_s = complex(
        _oas_downward_vertical(
            shear**2,
            np.asarray([horizontal], dtype=np.complex128),
        )[0]
    )
    shear_modulus = (
        layer.density * (angular_frequency / shear) ** 2
    )
    horizontal_squared = horizontal**2
    normal_modulus = (
        layer.density * angular_frequency**2
        - 2.0 * shear_modulus * horizontal_squared
    )
    basis = np.empty((4, 4), dtype=np.complex128)
    for column, (kind, direction) in enumerate(
        (("P", 1.0), ("S", 1.0), ("P", -1.0), ("S", -1.0))
    ):
        if kind == "P":
            vertical = direction * vertical_p
            state = np.asarray(
                [
                    1j * vertical,
                    1j * horizontal,
                    -normal_modulus,
                    -2.0 * shear_modulus * horizontal * vertical,
                ],
                dtype=np.complex128,
            )
        else:
            vertical = direction * vertical_s
            state = np.asarray(
                [
                    1j * horizontal,
                    -1j * vertical,
                    -2.0 * shear_modulus * horizontal * vertical,
                    shear_modulus
                    * (vertical_s**2 - horizontal_squared),
                ],
                dtype=np.complex128,
            )
        basis[:, column] = state * np.exp(1j * vertical * depth)
    return basis


def _oas_elastic_state_transfer(
    layer: OasesLayer,
    frequency: float,
    horizontal: complex,
    distance: float,
) -> npt.NDArray[np.complex128]:
    """Propagate OASES' P--SV ``[uz, ux, tzz, tzx]`` state in one solid."""

    if layer.shear_speed <= 0.0:
        raise ValueError("OAST elastic transfer requires positive S speed")
    upper = _oas_elastic_fundamental(layer, frequency, horizontal, 0.0)
    lower = _oas_elastic_fundamental(layer, frequency, horizontal, distance)
    return np.asarray(lower @ np.linalg.inv(upper), dtype=np.complex128)


def _oast_elastic_same_layer_source_kernel(
    layer: OasesLayer,
    frequency: float,
    horizontal: complex,
    source_depth: float,
    receiver_depth: float,
    source_factor: complex = 1.0 + 0.0j,
) -> npt.NDArray[np.complex128]:
    """Direct P--SV source term from OASES ``KERNEL`` solid-layer equations."""

    if layer.shear_speed <= 0.0:
        raise ValueError("OAST elastic source kernel requires positive S speed")
    angular_frequency = 2.0 * np.pi * frequency
    compressional = _complex_acoustic_wavenumber(
        frequency, layer.compressional_speed, layer.compressional_attenuation
    )
    shear = _complex_acoustic_wavenumber(
        frequency, layer.shear_speed, layer.shear_attenuation
    )
    alpha = _oas_downward_vertical(
        compressional**2, np.asarray([horizontal], dtype=np.complex128)
    )[0]
    beta = _oas_downward_vertical(
        shear**2, np.asarray([horizontal], dtype=np.complex128)
    )[0]
    shear_modulus = layer.density * (angular_frequency / shear) ** 2
    normal_modulus = (
        layer.density * angular_frequency**2 - 2.0 * shear_modulus * horizontal**2
    )
    sign = 1.0 if receiver_depth >= source_depth else -1.0
    separation = abs(receiver_depth - source_depth)
    p_term = source_factor * np.exp(-separation * alpha)
    s_term = source_factor * np.exp(-separation * beta)
    return np.asarray(
        [
            sign * (normal_modulus * p_term - 2.0 * shear_modulus * horizontal**2 * s_term),
            -alpha * p_term + horizontal**2 * s_term / beta,
            -sign * horizontal * (p_term - s_term),
        ],
        dtype=np.complex128,
    )


def _oast_solid_wavenumber(
    frequency: float, speed: float, attenuation_db_per_wavelength: float
) -> complex:
    if speed <= 0.0:
        raise ValueError("OAST solid wave speeds must be positive")
    real = 2.0 * np.pi * frequency / speed
    imaginary = (
        frequency
        * abs(attenuation_db_per_wavelength)
        / (8.68588964 * speed)
        if attenuation_db_per_wavelength > 0.0
        else 0.0
    )
    return complex(real, -imaginary)


def _oast_solid_basis(
    layer: OasesLayer,
    frequency: float,
    horizontal: complex,
    depth: float,
    *,
    pinitial_convention: bool = False,
) -> npt.NDArray[np.complex128]:
    """OASES ``SOLLAY`` P--SV state basis at a local solid depth.

    The columns are down-going P/S followed by up-going P/S and the rows are
    ``[uz, ux, tzz, tzx]``.  Keeping the original ``ALFA``/``BETA`` form is
    important here: this basis is also used by OASES' solid point-source RHS.
    """

    angular_frequency = 2.0 * np.pi * frequency
    if pinitial_convention:
        # ``PINIT2`` puts both P and S attenuation in the negative imaginary
        # half-plane (e^{+i*omega*t}) without applying fluid Thorp attenuation
        # when solid attenuation is zero.
        compressional = _oast_solid_wavenumber(
            frequency, layer.compressional_speed, layer.compressional_attenuation
        )
        shear = _oast_solid_wavenumber(
            frequency, layer.shear_speed, layer.shear_attenuation
        )
    else:
        compressional = _complex_acoustic_wavenumber(
            frequency, layer.compressional_speed, layer.compressional_attenuation
        )
        shear = _complex_acoustic_wavenumber(
            frequency, layer.shear_speed, layer.shear_attenuation
        )
    alpha = np.sqrt(horizontal**2 - compressional**2 + 0.0j)
    beta = np.sqrt(horizontal**2 - shear**2 + 0.0j)
    shear_modulus = layer.density * (angular_frequency / shear) ** 2
    con2 = shear_modulus * (2.0 * horizontal**2 - shear**2)
    con3 = 2.0 * shear_modulus * horizontal * alpha
    con4 = 2.0 * shear_modulus * horizontal * beta
    basis = np.asarray(
        [
            [alpha, -horizontal, -alpha, -horizontal],
            [horizontal, -beta, horizontal, beta],
            [-con2, con4, -con2, -con4],
            [-con3, con2, con3, con2],
        ],
        dtype=np.complex128,
    )
    propagation = np.asarray(
        [
            np.exp(-alpha * depth),
            np.exp(-beta * depth),
            np.exp(alpha * depth),
            np.exp(beta * depth),
        ],
        dtype=np.complex128,
    )
    return basis * propagation[np.newaxis, :]


def _oast_solid_state_transfer(
    layer: OasesLayer,
    frequency: float,
    horizontal: complex,
    distance: float,
    *,
    pinitial_convention: bool = False,
) -> npt.NDArray[np.complex128]:
    """Propagate the exact ``SOLLAY`` P--SV state through one solid."""

    upper = _oast_solid_basis(
        layer,
        frequency,
        horizontal,
        0.0,
        pinitial_convention=pinitial_convention,
    )
    lower = _oast_solid_basis(
        layer,
        frequency,
        horizontal,
        distance,
        pinitial_convention=pinitial_convention,
    )
    return np.asarray(lower @ np.linalg.inv(upper), dtype=np.complex128)


def _oast_elastic_bottom_flux(
    layers: Sequence[OasesLayer],
    frequency: float,
    horizontal: npt.NDArray[np.complex128],
) -> npt.NDArray[np.complex128]:
    """Convert OASR substrate impedance (e^{-i*omega*t}) to OAST e^{+i*omega*t} flux."""

    # ``_oas_substrate_impedance`` uses e^{-i*omega*t} (Im(k) > 0). Conjugating
    # both the contour wavenumber input and the returned impedance maps it cleanly
    # to OAST's e^{+i*omega*t} convention (Im(k) < 0, flux = -i*omega / Z).
    substrate_impedance = np.conj(
        _oas_substrate_impedance(layers, frequency, np.conj(horizontal))
    )
    return np.asarray(
        -1j * (2.0 * np.pi * frequency) / substrate_impedance,
        dtype=np.complex128,
    )


def _oast_elastic_stack_receiver_state(
    layers: Sequence[OasesLayer],
    frequency: float,
    horizontal: complex,
    vertical_displacement: complex,
    normal_traction: complex,
    receiver_depth: float,
    *,
    pinitial_convention: bool = False,
) -> npt.NDArray[np.complex128]:
    """Continue a fluid-interface state into a radiating SOLLAY P--SV stack."""

    if not layers or any(layer.shear_speed <= 0.0 for layer in layers):
        raise ValueError("OAST elastic stack requires positive S speeds")
    if receiver_depth < layers[0].top_depth:
        raise ValueError("OAST elastic receiver lies above the elastic stack")

    downward_transfer = np.eye(4, dtype=np.complex128)
    for index, layer in enumerate(layers[:-1]):
        thickness = float(layers[index + 1].top_depth - layer.top_depth)
        downward_transfer = (
            _oast_solid_state_transfer(
                layer,
                frequency,
                horizontal,
                thickness,
                pinitial_convention=pinitial_convention,
            )
            @ downward_transfer
        )
    radiating_top = np.linalg.solve(
        downward_transfer,
        _oast_solid_basis(
            layers[-1],
            frequency,
            horizontal,
            0.0,
            pinitial_convention=pinitial_convention,
        )[:, :2],
    )
    coefficients, _, _, _ = np.linalg.lstsq(
        radiating_top[[0, 2, 3]],
        np.asarray(
            [vertical_displacement, normal_traction, 0.0 + 0.0j],
            dtype=np.complex128,
        ),
        rcond=None,
    )
    state = radiating_top @ coefficients
    for index, layer in enumerate(layers):
        start = float(layer.top_depth)
        stop = (
            float(layers[index + 1].top_depth)
            if index + 1 < len(layers)
            else np.inf
        )
        if receiver_depth <= stop:
            return _oast_solid_state_transfer(
                layer,
                frequency,
                horizontal,
                receiver_depth - start,
                pinitial_convention=pinitial_convention,
            ) @ state
        state = _oast_solid_state_transfer(
            layer,
            frequency,
            horizontal,
            stop - start,
            pinitial_convention=pinitial_convention,
        ) @ state
    raise RuntimeError("OAST elastic receiver propagation did not terminate")


def _oast_finite_solid_source_kernels(
    environment: OastEnvironment,
    frequency: float,
    real_wavenumbers: npt.NDArray[np.float64],
    contour_offset: float,
    *,
    source_depth_derivative: bool = False,
) -> dict[str, npt.NDArray[np.complex128]]:
    """Reproduce OASES' local ``AUP``/``ALO`` block system for a solid source.

    This deliberately uses the same modal amplitudes as ``SOLLAY`` and
    ``LIQLAY``: down-going columns are referenced to a layer's top interface,
    while up-going columns are referenced to its bottom interface.  A source
    in a finite solid consequently enters the two neighbouring interface
    equations through the original ``RUIN`` and ``ROIN`` vectors.  It avoids
    transfer-matrix source jumps, which are not equivalent in a finite stack.

    The branch accepts either OASES' pressure-release upper half-space or an
    acoustic upper half-space.  In the latter case its single upward-radiating
    potential is retained as a block-system unknown at the first interface.
    The remaining scope is an isotropic, fluid-over-solid stack.
    """

    upper_halfspace = environment.layers[0]
    upper_fluid = upper_halfspace.density > 0.0
    upper_solid = upper_fluid and upper_halfspace.shear_speed > 0.0
    if upper_fluid and upper_halfspace.compressional_speed <= 0.0:
        raise ValueError("OAST upper half-space requires positive P speed")
    if upper_fluid and not (upper_halfspace.shear_speed == 0.0 or upper_solid):
        raise ValueError("OAST upper half-space must be acoustic or elastic")
    shear_source = "X" in environment.model_options
    layers = environment.layers[1:]
    source = _oast_source_layer_at_depth(
        layers, environment.source_depth
    )
    source_index = next(
        (index for index, layer in enumerate(layers) if layer is source),
        None,
    )
    if source_index is None:  # Defensive: ``source`` comes from ``layers``.
        raise RuntimeError("OAST solid source layer is not in the physical stack")
    source_is_fluid = layers[source_index].shear_speed == 0.0
    if layers[source_index].shear_speed < 0.0:
        raise ValueError(
            "OAST block-source path requires an isovelocity fluid or elastic source layer"
        )
    horizontal = real_wavenumbers.astype(np.complex128) + 1j * contour_offset
    angular_frequency = 2.0 * np.pi * frequency
    source_density = source.density
    pcorr = 1.0 / (angular_frequency**2 * source_density)
    source_top = float(source.top_depth)
    upper_source_distance = environment.source_depth - source_top
    lower_source_distance = (
        float(layers[source_index + 1].top_depth) - environment.source_depth
        if source_index + 1 < len(layers)
        else 0.0
    )

    kernels = {
        component: np.empty(
            (environment.receiver_depths.size, horizontal.size),
            dtype=np.complex128,
        )
        for component in ("N", "V", "H")
    }

    for horizontal_index, horizontal_value in enumerate(horizontal):
        top_matrices: list[npt.NDArray[np.complex128]] = []
        lower_matrices: list[npt.NDArray[np.complex128]] = []
        allowed_columns: list[tuple[int, ...]] = []
        fluid_alphas: list[complex | None] = []
        solid_alphas: list[tuple[complex, complex] | None] = []
        solid_conventions: list[tuple[complex, complex, complex] | None] = []

        for layer_index, layer in enumerate(layers):
            finite = layer_index != len(layers) - 1
            if layer.shear_speed == 0.0:
                alpha = complex(
                    np.sqrt(
                        horizontal_value**2
                        - _oast_acoustic_wavenumber(layer, frequency) ** 2
                    )
                )
                con1 = layer.density * angular_frequency**2
                basis = np.asarray(
                    [
                        [alpha, -alpha],
                        [horizontal_value, horizontal_value],
                        [con1, con1],
                        [0.0j, 0.0j],
                    ],
                    dtype=np.complex128,
                )
                if finite:
                    thickness = float(layers[layer_index + 1].top_depth - layer.top_depth)
                    decay = np.exp(-alpha * thickness)
                    top = basis * np.asarray([1.0, decay])[np.newaxis, :]
                    lower = -basis * np.asarray([decay, 1.0])[np.newaxis, :]
                    columns = (0, 1)
                else:
                    top = basis[:, :1]
                    lower = np.empty((4, 0), dtype=np.complex128)
                    columns = (0,)
                fluid_alphas.append(alpha)
                solid_alphas.append(None)
                solid_conventions.append(None)
            elif layer.shear_speed < 0.0:
                if not finite:
                    raise ValueError(
                        "OAST bottom half-space cannot be a gradient layer"
                    )
                thickness = float(
                    layers[layer_index + 1].top_depth - layer.top_depth
                )
                basis, lower_basis = _oast_scaled_gradient_state_bases(
                    complex(horizontal_value),
                    layer,
                    frequency,
                    thickness,
                )
                top = basis
                lower = -lower_basis
                columns = (0, 1)
                fluid_alphas.append(None)
                solid_alphas.append(None)
                solid_conventions.append(None)
            else:
                basis = _oast_solid_basis(
                    layer,
                    frequency,
                    complex(horizontal_value),
                    0.0,
                    pinitial_convention=True,
                )
                compressional = _oast_solid_wavenumber(
                    frequency,
                    layer.compressional_speed,
                    layer.compressional_attenuation,
                )
                shear = _oast_solid_wavenumber(
                    frequency, layer.shear_speed, layer.shear_attenuation
                )
                alpha = complex(np.sqrt(horizontal_value**2 - compressional**2 + 0.0j))
                beta = complex(np.sqrt(horizontal_value**2 - shear**2 + 0.0j))
                shear_modulus = layer.density * (angular_frequency / shear) ** 2
                con2 = shear_modulus * (2.0 * horizontal_value**2 - shear**2)
                con3 = 2.0 * shear_modulus * horizontal_value * alpha
                if finite:
                    thickness = float(layers[layer_index + 1].top_depth - layer.top_depth)
                    decay = np.asarray(
                        [
                            np.exp(-alpha * thickness),
                            np.exp(-beta * thickness),
                            1.0,
                            1.0,
                        ],
                        dtype=np.complex128,
                    )
                    top = basis * np.asarray(
                        [1.0, 1.0, decay[0], decay[1]]
                    )[np.newaxis, :]
                    lower = -basis * decay[np.newaxis, :]
                    columns = (0, 1, 2, 3)
                else:
                    top = basis[:, :2]
                    lower = np.empty((4, 0), dtype=np.complex128)
                    columns = (0, 1)
                fluid_alphas.append(None)
                solid_alphas.append((alpha, beta))
                solid_conventions.append((con2, con3, shear_modulus))
            top_matrices.append(np.asarray(top, dtype=np.complex128))
            lower_matrices.append(np.asarray(lower, dtype=np.complex128))
            allowed_columns.append(columns)

        upper_unknowns = 2 if upper_solid else (1 if upper_fluid else 0)
        starts = upper_unknowns + np.cumsum(
            np.asarray([0, *[len(columns) for columns in allowed_columns[:-1]]])
        )
        unknowns = upper_unknowns + int(
            sum(len(columns) for columns in allowed_columns)
        )
        rows: list[npt.NDArray[np.complex128]] = []
        rhs: list[complex] = []
        rhs_derivative: list[complex] = []
        upper_source_rhs = np.zeros(4, dtype=np.complex128)
        if source_is_fluid and source_index == 0:
            alpha = fluid_alphas[source_index]
            assert alpha is not None
            cc = np.exp(-upper_source_distance * alpha)
            upper_source_rhs[:] = (
                cc,
                -horizontal_value * cc / alpha,
                -source_density * angular_frequency**2 * cc / alpha,
                0.0j,
            )

        if upper_solid:
            surface = float(layers[0].top_depth)
            upper_state = _oast_solid_basis(
                upper_halfspace,
                frequency,
                complex(horizontal_value),
                surface - upper_halfspace.top_depth,
                pinitial_convention=True,
            )[:, 2:]
            first_layer = layers[0]
            continuity_rows = (
                (0, 2, 3)
                if first_layer.shear_speed <= 0.0
                else (0, 1, 2, 3)
            )
            for state_row in continuity_rows:
                row = np.zeros(unknowns, dtype=np.complex128)
                row[:2] = -upper_state[state_row]
                row[
                    starts[0] : starts[0] + len(allowed_columns[0])
                ] = top_matrices[0][state_row]
                rows.append(row)
                rhs.append(upper_source_rhs[state_row])
                rhs_derivative.append(0.0j)
        elif upper_fluid:
            # The upper half-space occupies z < layers[0].top_depth.  Its
            # outgoing potential is proportional to exp(alpha*z), i.e. the
            # second fluid basis column at the interface.  The block-system
            # sign convention stores the upper layer's lower interface state
            # with a leading minus sign.
            alpha = complex(
                np.sqrt(
                    horizontal_value**2
                    - _oast_acoustic_wavenumber(upper_halfspace, frequency)
                    ** 2
                )
            )
            upper_state = np.asarray(
                [
                    -alpha,
                    horizontal_value,
                    upper_halfspace.density * angular_frequency**2,
                    0.0j,
                ],
                dtype=np.complex128,
            )
            first_layer = layers[0]
            continuity_rows = (
                (0, 2)
                if first_layer.shear_speed <= 0.0
                else (0, 2, 3)
            )
            for state_row in continuity_rows:
                row = np.zeros(unknowns, dtype=np.complex128)
                row[0] = -upper_state[state_row]
                row[
                    starts[0] : starts[0] + len(allowed_columns[0])
                ] = top_matrices[0][state_row]
                rows.append(row)
                rhs.append(upper_source_rhs[state_row])
                rhs_derivative.append(0.0j)
        else:
            # Pressure release at the vacuum/first-fluid boundary.
            row = np.zeros(unknowns, dtype=np.complex128)
            row[
                starts[0] : starts[0] + len(allowed_columns[0])
            ] = top_matrices[0][2]
            rows.append(row)
            rhs.append(upper_source_rhs[2])
            rhs_derivative.append(0.0j)

        for interface in range(len(layers) - 1):
            upper = layers[interface]
            lower = layers[interface + 1]
            if upper.shear_speed <= 0.0 and lower.shear_speed <= 0.0:
                continuity_rows = (0, 2)
            elif upper.shear_speed <= 0.0 or lower.shear_speed <= 0.0:
                continuity_rows = (0, 2, 3)
            else:
                continuity_rows = (0, 1, 2, 3)
            interface_rhs = np.zeros(4, dtype=np.complex128)
            interface_rhs_derivative = np.zeros(4, dtype=np.complex128)
            if interface == source_index - 1 and source_is_fluid:
                alpha = fluid_alphas[source_index]
                assert alpha is not None
                cc = np.exp(-upper_source_distance * alpha)
                interface_rhs += np.asarray(
                    [
                        cc,
                        -horizontal_value * cc / alpha,
                        -source_density * angular_frequency**2 * cc / alpha,
                        0.0j,
                    ],
                    dtype=np.complex128,
                )
            elif interface == source_index - 1:
                alpha, beta = solid_alphas[source_index]  # type: ignore[misc]
                con2, con3, shear_modulus = solid_conventions[source_index]  # type: ignore[misc]
                cc = np.exp(-upper_source_distance * alpha)
                if shear_source:
                    shear_cc = np.exp(-upper_source_distance * beta)
                    interface_rhs += np.asarray(
                        [
                            -alpha * cc
                            + horizontal_value**2 * shear_cc / beta,
                            horizontal_value * (cc - shear_cc),
                            -con2 * cc
                            + 2.0 * shear_modulus * horizontal_value**2 * shear_cc,
                            con3 * cc
                            - shear_modulus
                            * horizontal_value
                            * (horizontal_value**2 / beta + beta)
                            * shear_cc,
                        ],
                        dtype=np.complex128,
                    )
                    if source_depth_derivative:
                        # The source moves downward from this upper interface.
                        # Both outgoing source exponentials acquire -gamma.
                        interface_rhs_derivative += np.asarray(
                            [
                                alpha**2 * cc
                                - horizontal_value**2 * shear_cc,
                                -horizontal_value
                                * (alpha * cc - beta * shear_cc),
                                con2 * alpha * cc
                                - 2.0
                                * shear_modulus
                                * horizontal_value**2
                                * beta
                                * shear_cc,
                                -con3 * alpha * cc
                                + shear_modulus
                                * horizontal_value
                                * (horizontal_value**2 / beta + beta)
                                * beta
                                * shear_cc,
                            ],
                            dtype=np.complex128,
                        )
                else:
                    interface_rhs += np.asarray(
                        [
                            cc,
                            -horizontal_value * cc / alpha,
                            con2 * cc / alpha,
                            -con3 * cc / alpha,
                        ],
                        dtype=np.complex128,
                    )
                    if source_depth_derivative:
                        interface_rhs_derivative += -alpha * np.asarray(
                            [
                                cc,
                                -horizontal_value * cc / alpha,
                                con2 * cc / alpha,
                                -con3 * cc / alpha,
                            ],
                            dtype=np.complex128,
                        )
            if interface == source_index and source_is_fluid:
                alpha = fluid_alphas[source_index]
                assert alpha is not None
                cc = np.exp(-lower_source_distance * alpha)
                interface_rhs += np.asarray(
                    [
                        cc,
                        horizontal_value * cc / alpha,
                        source_density * angular_frequency**2 * cc / alpha,
                        0.0j,
                    ],
                    dtype=np.complex128,
                )
            elif interface == source_index:
                alpha, beta = solid_alphas[source_index]  # type: ignore[misc]
                con2, con3, shear_modulus = solid_conventions[source_index]  # type: ignore[misc]
                cc = np.exp(-lower_source_distance * alpha)
                if shear_source:
                    shear_cc = np.exp(-lower_source_distance * beta)
                    interface_rhs += np.asarray(
                        [
                            alpha * cc
                            - horizontal_value**2 * shear_cc / beta,
                            horizontal_value * (cc - shear_cc),
                            -con2 * cc
                            + 2.0 * shear_modulus * horizontal_value**2 * shear_cc,
                            -con3 * cc
                            + shear_modulus
                            * horizontal_value
                            * (horizontal_value**2 / beta + beta)
                            * shear_cc,
                        ],
                        dtype=np.complex128,
                    )
                    if source_depth_derivative:
                        # The lower-interface separation decreases as the
                        # source moves downward, so its exponentials gain
                        # +gamma instead.
                        interface_rhs_derivative += np.asarray(
                            [
                                alpha**2 * cc
                                - horizontal_value**2 * shear_cc,
                                horizontal_value
                                * (alpha * cc - beta * shear_cc),
                                -con2 * alpha * cc
                                + 2.0
                                * shear_modulus
                                * horizontal_value**2
                                * beta
                                * shear_cc,
                                -con3 * alpha * cc
                                + shear_modulus
                                * horizontal_value
                                * (horizontal_value**2 / beta + beta)
                                * beta
                                * shear_cc,
                            ],
                            dtype=np.complex128,
                        )
                else:
                    interface_rhs += np.asarray(
                        [
                            cc,
                            horizontal_value * cc / alpha,
                            -con2 * cc / alpha,
                            -con3 * cc / alpha,
                        ],
                        dtype=np.complex128,
                    )
                    if source_depth_derivative:
                        interface_rhs_derivative += alpha * np.asarray(
                            [
                                cc,
                                horizontal_value * cc / alpha,
                                -con2 * cc / alpha,
                                -con3 * cc / alpha,
                            ],
                            dtype=np.complex128,
                        )
            for state_row in continuity_rows:
                row = np.zeros(unknowns, dtype=np.complex128)
                row[
                    starts[interface] : starts[interface]
                    + len(allowed_columns[interface])
                ] = lower_matrices[interface][state_row]
                row[
                    starts[interface + 1] : starts[interface + 1]
                    + len(allowed_columns[interface + 1])
                ] = top_matrices[interface + 1][state_row]
                rows.append(row)
                rhs.append(interface_rhs[state_row])
                rhs_derivative.append(interface_rhs_derivative[state_row])

        system = np.asarray(rows, dtype=np.complex128)
        if system.shape != (unknowns, unknowns):
            raise RuntimeError(
                "OAST finite-solid block system is not square: "
                f"{system.shape} for {unknowns} amplitudes"
            )
        solution = np.linalg.solve(system, np.asarray(rhs, dtype=np.complex128))
        solution_derivative = (
            np.linalg.solve(system, np.asarray(rhs_derivative, dtype=np.complex128))
            if source_depth_derivative
            else None
        )

        for depth_index, receiver_depth in enumerate(environment.receiver_depths):
            receiver_index = next(
                index
                for index, layer in enumerate(layers)
                if layer.top_depth <= receiver_depth
                and (
                    index + 1 == len(layers)
                    or receiver_depth < layers[index + 1].top_depth
                )
            )
            receiver = layers[receiver_index]
            local_depth = float(receiver_depth - receiver.top_depth)
            active_solution = (
                solution_derivative if source_depth_derivative else solution
            )
            assert active_solution is not None
            q = active_solution[
                starts[receiver_index] : starts[receiver_index]
                + len(allowed_columns[receiver_index])
            ]
            if receiver.shear_speed == 0.0:
                alpha = fluid_alphas[receiver_index]
                assert alpha is not None
                if receiver_index == len(layers) - 1:
                    terms = np.asarray([q[0] * np.exp(-alpha * local_depth)])
                else:
                    thickness = float(
                        layers[receiver_index + 1].top_depth - receiver.top_depth
                    )
                    terms = np.asarray(
                        [
                            q[0] * np.exp(-alpha * local_depth),
                            q[1] * np.exp(alpha * (local_depth - thickness)),
                        ]
                    )
                potential = np.sum(terms)
                vertical = alpha * (-terms[0] + (terms[1] if terms.size == 2 else 0.0j))
                normal = -receiver.density * angular_frequency**2 * potential
                horizontal_state = horizontal_value * potential
                if receiver_index == source_index:
                    distance = abs(local_depth - upper_source_distance)
                    cc = np.exp(-distance * alpha)
                    direction = np.sign(local_depth - upper_source_distance)
                    normal -= receiver.density * angular_frequency**2 * cc / alpha
                    vertical -= direction * cc
                    horizontal_state -= horizontal_value * cc / alpha
            elif receiver.shear_speed < 0.0:
                thickness = float(
                    layers[receiver_index + 1].top_depth
                    - receiver.top_depth
                )
                basis = _oast_scaled_gradient_state_basis(
                    complex(horizontal_value),
                    receiver,
                    frequency,
                    thickness,
                    local_depth,
                )
                state = basis @ q
                normal = -state[2]
                vertical = -state[0]
                horizontal_state = state[1]
            else:
                alpha_beta = solid_alphas[receiver_index]
                assert alpha_beta is not None
                alpha, beta = alpha_beta
                if receiver_index == len(layers) - 1:
                    modal = np.asarray(
                        [
                            q[0] * np.exp(-alpha * local_depth),
                            q[1] * np.exp(-beta * local_depth),
                            0.0j,
                            0.0j,
                        ]
                    )
                else:
                    thickness = float(
                        layers[receiver_index + 1].top_depth - receiver.top_depth
                    )
                    modal = np.asarray(
                        [
                            q[0] * np.exp(-alpha * local_depth),
                            q[1] * np.exp(-beta * local_depth),
                            q[2] * np.exp(alpha * (local_depth - thickness)),
                            q[3] * np.exp(beta * (local_depth - thickness)),
                        ]
                    )
                state = _oast_solid_basis(
                    receiver,
                    frequency,
                    complex(horizontal_value),
                    0.0,
                    pinitial_convention=True,
                ) @ modal
                normal = -state[2]
                vertical = -state[0]
                horizontal_state = state[1]
                if receiver_index == source_index:
                    alpha_source, beta_source = solid_alphas[source_index]  # type: ignore[misc]
                    con2, _, shear_modulus = solid_conventions[source_index]  # type: ignore[misc]
                    distance = abs(local_depth - upper_source_distance)
                    cc = np.exp(-distance * alpha_source)
                    # ``KERNELgradrec`` uses Fortran ``SIGN(1., zrec-zsrc)``:
                    # at equality it selects the positive (source-below-
                    # receiver) one-sided branch rather than returning zero.
                    sign = (
                        1.0
                        if local_depth >= upper_source_distance
                        else -1.0
                    )
                    if shear_source:
                        shear_cc = np.exp(-distance * beta_source)
                        normal += sign * (
                            con2 * cc
                            - 2.0
                            * shear_modulus
                            * horizontal_value**2
                            * shear_cc
                        )
                        vertical += (
                            -alpha_source * cc
                            + horizontal_value**2 * shear_cc / beta_source
                        )
                        horizontal_state += sign * horizontal_value * (cc - shear_cc)
                    else:
                        normal += con2 * cc / alpha_source
                        vertical -= sign * cc
                        horizontal_state += horizontal_value * cc / alpha_source
                    if source_depth_derivative:
                        # The selected same-layer branch has d|zr-zs|/dzs
                        # equal to ``-sign``.  Differentiate its explicit
                        # P/S Green term; the reflected amplitudes have
                        # already been replaced by the block-RHS tangent.
                        p_derivative = sign * alpha_source * cc
                        if shear_source:
                            shear_derivative = sign * beta_source * shear_cc
                            normal += sign * (
                                con2 * p_derivative
                                - 2.0
                                * shear_modulus
                                * horizontal_value**2
                                * shear_derivative
                            ) - sign * (
                                con2 * cc
                                - 2.0
                                * shear_modulus
                                * horizontal_value**2
                                * shear_cc
                            )
                            vertical += (
                                -alpha_source * p_derivative
                                + horizontal_value**2
                                * shear_derivative
                                / beta_source
                            ) - (
                                -alpha_source * cc
                                + horizontal_value**2 * shear_cc / beta_source
                            )
                            horizontal_state += sign * horizontal_value * (
                                p_derivative - shear_derivative
                            ) - sign * horizontal_value * (cc - shear_cc)
                        else:
                            normal += con2 * p_derivative / alpha_source - con2 * cc / alpha_source
                            vertical += -sign * p_derivative + sign * cc
                            horizontal_state += (
                                horizontal_value * p_derivative / alpha_source
                                - horizontal_value * cc / alpha_source
                            )
            kernels["N"][depth_index, horizontal_index] = pcorr * normal
            kernels["V"][depth_index, horizontal_index] = (
                1.5j * vertical / source_density
            )
            kernels["H"][depth_index, horizontal_index] = (
                1.5 * horizontal_state / source_density
            )
    return kernels


def _oast_top_solid_source_kernels(
    environment: OastEnvironment,
    frequency: float,
    real_wavenumbers: npt.NDArray[np.float64],
    contour_offset: float,
    *,
    source_depth_derivative: bool = False,
) -> dict[str, npt.NDArray[np.complex128]]:
    """Return OASES kernels for a source in the upper solid half-space.

    ``SOLLAY`` represents layer one by only its outgoing P/S columns at the
    first physical interface.  A point source above that interface supplies
    its down-going P/S state on the right-hand side; the up-going P/S columns
    and every lower fluid/P--SV amplitude form one block system.  This is
    distinct from a finite solid source layer, whose two interfaces receive
    source terms.  ``source_depth_derivative`` differentiates the same linear
    block system with respect to a source inside that upper solid half-space.
    The system matrix is depth-independent; only its P/S exponential RHS and
    the local direct term change.  This is an analytic tangent, not a
    finite-difference re-evaluation.
    """

    source = environment.layers[0]
    layers = environment.layers[1:]
    surface = float(layers[0].top_depth)
    if source.shear_speed <= 0.0 or environment.source_depth > surface:
        raise ValueError("OAST top-solid source must lie at or above the surface")

    angular_frequency = 2.0 * np.pi * frequency
    horizontal = real_wavenumbers.astype(np.complex128) + 1j * contour_offset
    source_wavenumber = _oast_acoustic_wavenumber(source, frequency)
    source_alpha = np.sqrt(horizontal**2 - source_wavenumber**2 + 0.0j)
    shear_source = "X" in environment.model_options
    source_shear_wavenumber = complex(
        2.0 * np.pi * frequency / source.shear_speed,
        -frequency
        * source.shear_attenuation
        / (8.68588964 * source.shear_speed),
    )
    source_beta = np.sqrt(horizontal**2 - source_shear_wavenumber**2 + 0.0j)
    source_shear_modulus = source.density * (
        angular_frequency / source_shear_wavenumber
    ) ** 2
    source_con2 = source_shear_modulus * (
        2.0 * horizontal**2 - source_shear_wavenumber**2
    )
    source_con3 = 2.0 * source_shear_modulus * horizontal * source_alpha
    source_distance = surface - environment.source_depth
    pcorr = 1.0 / (angular_frequency**2 * source.density)
    reference_impedance = 1.5 / source.density
    kernels = {
        component: np.empty(
            (environment.receiver_depths.size, horizontal.size),
            dtype=np.complex128,
        )
        for component in ("N", "V", "H")
    }

    for horizontal_index, horizontal_value in enumerate(horizontal):
        top_matrices: list[npt.NDArray[np.complex128]] = []
        lower_matrices: list[npt.NDArray[np.complex128] | None] = []
        alphas: list[complex | tuple[complex, complex]] = []
        sizes: list[int] = []
        for layer_index, layer in enumerate(layers):
            finite = layer_index + 1 < len(layers)
            if layer.shear_speed == 0.0:
                alpha = complex(
                    np.sqrt(
                        horizontal_value**2
                        - _oast_acoustic_wavenumber(layer, frequency) ** 2
                    )
                )
                basis = np.asarray(
                    [
                        [alpha, -alpha],
                        [horizontal_value, horizontal_value],
                        [layer.density * angular_frequency**2] * 2,
                        [0.0j, 0.0j],
                    ],
                    dtype=np.complex128,
                )
                if finite:
                    thickness = float(
                        layers[layer_index + 1].top_depth - layer.top_depth
                    )
                    decay = np.exp(-alpha * thickness)
                    top_matrices.append(basis * np.asarray([1.0, decay]))
                    lower_matrices.append(-basis * np.asarray([decay, 1.0]))
                    sizes.append(2)
                else:
                    top_matrices.append(basis[:, :1])
                    lower_matrices.append(None)
                    sizes.append(1)
                alphas.append(alpha)
            elif layer.shear_speed < 0.0:
                if not finite:
                    raise ValueError(
                        "OAST bottom half-space cannot be a gradient layer"
                    )
                thickness = float(
                    layers[layer_index + 1].top_depth - layer.top_depth
                )
                top, lower = _oast_scaled_gradient_state_bases(
                    complex(horizontal_value), layer, frequency, thickness
                )
                top_matrices.append(top)
                lower_matrices.append(-lower)
                sizes.append(2)
                alphas.append(None)
            else:
                basis = _oast_solid_basis(
                    layer,
                    frequency,
                    complex(horizontal_value),
                    0.0,
                    pinitial_convention=True,
                )
                compressional = _oast_solid_wavenumber(
                    frequency,
                    layer.compressional_speed,
                    layer.compressional_attenuation,
                )
                shear = _oast_solid_wavenumber(
                    frequency, layer.shear_speed, layer.shear_attenuation
                )
                alpha = complex(np.sqrt(horizontal_value**2 - compressional**2))
                beta = complex(np.sqrt(horizontal_value**2 - shear**2))
                if finite:
                    thickness = float(
                        layers[layer_index + 1].top_depth - layer.top_depth
                    )
                    decay = np.asarray(
                        [
                            np.exp(-alpha * thickness),
                            np.exp(-beta * thickness),
                            1.0,
                            1.0,
                        ],
                        dtype=np.complex128,
                    )
                    top_matrices.append(
                        basis * np.asarray([1.0, 1.0, decay[0], decay[1]])
                    )
                    lower_matrices.append(-basis * decay)
                    sizes.append(4)
                else:
                    top_matrices.append(basis[:, :2])
                    lower_matrices.append(None)
                    sizes.append(2)
                alphas.append((alpha, beta))

        starts = 2 + np.cumsum(np.asarray([0, *sizes[:-1]]))
        unknowns = 2 + int(sum(sizes))
        source_basis = _oast_solid_basis(
            source,
            frequency,
            complex(horizontal_value),
            0.0,
            pinitial_convention=True,
        )
        if shear_source:
            p_term = np.exp(-source_alpha[horizontal_index] * source_distance)
            s_term = np.exp(-source_beta[horizontal_index] * source_distance)
            direct_interface = np.asarray(
                [
                    source_alpha[horizontal_index] * p_term
                    - horizontal_value**2 * s_term / source_beta[horizontal_index],
                    horizontal_value * (p_term - s_term),
                    -source_con2[horizontal_index] * p_term
                    + 2.0
                    * source_shear_modulus
                    * horizontal_value**2
                    * s_term,
                    -source_con3[horizontal_index] * p_term
                    + source_shear_modulus
                    * horizontal_value
                    * (
                        horizontal_value**2 / source_beta[horizontal_index]
                        + source_beta[horizontal_index]
                    )
                    * s_term,
                ],
                dtype=np.complex128,
            )
        else:
            direct_interface = (
                source_basis[:, 0]
                * np.exp(-source_alpha[horizontal_index] * source_distance)
                / source_alpha[horizontal_index]
            )
        if source_depth_derivative:
            # ``source_distance = interface_depth - source_depth``.  Thus
            # d exp(-gamma * source_distance) / dzs = gamma * exp(...).
            if shear_source:
                direct_interface_derivative = np.asarray(
                    [
                        source_alpha[horizontal_index] ** 2 * p_term
                        - horizontal_value**2 * s_term,
                        horizontal_value
                        * (
                            source_alpha[horizontal_index] * p_term
                            - source_beta[horizontal_index] * s_term
                        ),
                        -source_con2[horizontal_index]
                        * source_alpha[horizontal_index]
                        * p_term
                        + 2.0
                        * source_shear_modulus
                        * horizontal_value**2
                        * source_beta[horizontal_index]
                        * s_term,
                        -source_con3[horizontal_index]
                        * source_alpha[horizontal_index]
                        * p_term
                        + source_shear_modulus
                        * horizontal_value
                        * (
                            horizontal_value**2 / source_beta[horizontal_index]
                            + source_beta[horizontal_index]
                        )
                        * source_beta[horizontal_index]
                        * s_term,
                    ],
                    dtype=np.complex128,
                )
            else:
                direct_interface_derivative = (
                    source_basis[:, 0]
                    * np.exp(-source_alpha[horizontal_index] * source_distance)
                )
        else:
            direct_interface_derivative = np.zeros(4, dtype=np.complex128)
        rows: list[npt.NDArray[np.complex128]] = []
        rhs: list[complex] = []
        rhs_derivative: list[complex] = []
        # At the first physical interface: outgoing top-half-space P/S,
        # the source's down-going P state, and the lower fluid state meet.
        first_rows = (0, 2, 3) if layers[0].shear_speed <= 0.0 else (0, 1, 2, 3)
        for state_row in first_rows:
            row = np.zeros(unknowns, dtype=np.complex128)
            row[:2] = -source_basis[state_row, 2:]
            row[starts[0] : starts[0] + sizes[0]] = top_matrices[0][
                state_row
            ]
            rows.append(row)
            rhs.append(direct_interface[state_row])
            rhs_derivative.append(direct_interface_derivative[state_row])
        for interface in range(len(layers) - 1):
            lower = lower_matrices[interface]
            assert lower is not None
            upper_layer = layers[interface]
            lower_layer = layers[interface + 1]
            if upper_layer.shear_speed <= 0.0 and lower_layer.shear_speed <= 0.0:
                continuity_rows = (0, 2)
            elif upper_layer.shear_speed <= 0.0 or lower_layer.shear_speed <= 0.0:
                continuity_rows = (0, 2, 3)
            else:
                continuity_rows = (0, 1, 2, 3)
            for state_row in continuity_rows:
                row = np.zeros(unknowns, dtype=np.complex128)
                row[
                    starts[interface] : starts[interface] + sizes[interface]
                ] = lower[state_row]
                row[
                    starts[interface + 1] : starts[interface + 1]
                    + sizes[interface + 1]
                ] = top_matrices[interface + 1][state_row]
                rows.append(row)
                rhs.append(0.0j)
                rhs_derivative.append(0.0j)
        system = np.asarray(rows, dtype=np.complex128)
        if system.shape != (unknowns, unknowns):
            raise RuntimeError(
                "OAST top-solid block system is not square: "
                f"{system.shape} for {unknowns} amplitudes"
            )
        solution = np.linalg.solve(system, np.asarray(rhs, dtype=np.complex128))
        solution_derivative = (
            np.linalg.solve(system, np.asarray(rhs_derivative, dtype=np.complex128))
            if source_depth_derivative
            else None
        )

        for depth_index, receiver_depth in enumerate(environment.receiver_depths):
            if receiver_depth < surface:
                source_side = (
                    1.0 if receiver_depth >= environment.source_depth else -1.0
                )
                if shear_source:
                    distance = abs(receiver_depth - environment.source_depth)
                    sign = source_side
                    p_term = np.exp(-source_alpha[horizontal_index] * distance)
                    s_term = np.exp(-source_beta[horizontal_index] * distance)
                    normal = sign * (
                        source_con2[horizontal_index] * p_term
                        - 2.0
                        * source_shear_modulus
                        * horizontal_value**2
                        * s_term
                    )
                    vertical = (
                        -source_alpha[horizontal_index] * p_term
                        + horizontal_value**2
                        * s_term
                        / source_beta[horizontal_index]
                    )
                    direct = np.asarray(
                        [
                            -vertical,
                            sign * horizontal_value * (p_term - s_term),
                            -normal,
                            0.0j,
                        ],
                        dtype=np.complex128,
                    )
                else:
                    direction = 0 if receiver_depth >= environment.source_depth else 2
                    direct = (
                        _oast_solid_basis(
                            source,
                            frequency,
                            complex(horizontal_value),
                            float(receiver_depth - environment.source_depth),
                            pinitial_convention=True,
                        )[:, direction]
                        / source_alpha[horizontal_index]
                    )
                if source_depth_derivative:
                    # Away from a co-located receiver the selected direct
                    # P/S column is fixed.  Its local z derivative gives
                    # d/dzs = +gamma below the source and -gamma above it.
                    if shear_source:
                        p_derivative = source_side * source_alpha[horizontal_index] * p_term
                        s_derivative = source_side * source_beta[horizontal_index] * s_term
                        normal_derivative = sign * (
                            source_con2[horizontal_index] * p_derivative
                            - 2.0
                            * source_shear_modulus
                            * horizontal_value**2
                            * s_derivative
                        )
                        vertical_derivative = (
                            -source_alpha[horizontal_index] * p_derivative
                            + horizontal_value**2
                            * s_derivative
                            / source_beta[horizontal_index]
                        )
                        direct = np.asarray(
                            [
                                -vertical_derivative,
                                sign
                                * horizontal_value
                                * (p_derivative - s_derivative),
                                -normal_derivative,
                                0.0j,
                            ],
                            dtype=np.complex128,
                        )
                    else:
                        direct *= source_side * source_alpha[horizontal_index]
                reflected = _oast_solid_basis(
                    source,
                    frequency,
                    complex(horizontal_value),
                    float(receiver_depth - surface),
                    pinitial_convention=True,
                )[:, 2:] @ (
                    solution_derivative[:2]
                    if source_depth_derivative
                    else solution[:2]
                )
                state = direct + reflected
                kernels["N"][depth_index, horizontal_index] = -pcorr * state[2]
                kernels["V"][depth_index, horizontal_index] = (
                    -1j * reference_impedance * state[0]
                )
                kernels["H"][depth_index, horizontal_index] = (
                    reference_impedance * state[1]
                )
                continue

            receiver_index = next(
                index
                for index, layer in enumerate(layers)
                if layer.top_depth <= receiver_depth
                and (
                    index + 1 == len(layers)
                    or receiver_depth < layers[index + 1].top_depth
                )
            )
            receiver = layers[receiver_index]
            local_depth = float(receiver_depth - receiver.top_depth)
            active_solution = (
                solution_derivative if source_depth_derivative else solution
            )
            assert active_solution is not None
            q = active_solution[
                starts[receiver_index] : starts[receiver_index]
                + sizes[receiver_index]
            ]
            alpha_beta = alphas[receiver_index]
            if receiver.shear_speed == 0.0:
                assert isinstance(alpha_beta, complex)
                alpha = alpha_beta
                if receiver_index + 1 == len(layers):
                    terms = np.asarray([q[0] * np.exp(-alpha * local_depth)])
                else:
                    thickness = float(
                        layers[receiver_index + 1].top_depth
                        - receiver.top_depth
                    )
                    terms = np.asarray(
                        [
                            q[0] * np.exp(-alpha * local_depth),
                            q[1] * np.exp(alpha * (local_depth - thickness)),
                        ]
                    )
                potential = np.sum(terms)
                vertical = alpha * (
                    -terms[0] + (terms[1] if terms.size == 2 else 0.0j)
                )
                kernels["N"][depth_index, horizontal_index] = (
                    -pcorr * receiver.density * angular_frequency**2 * potential
                )
                kernels["V"][depth_index, horizontal_index] = (
                    1.5j * vertical / source.density
                )
                kernels["H"][depth_index, horizontal_index] = (
                    1.5 * horizontal_value * potential / source.density
                )
            elif receiver.shear_speed < 0.0:
                thickness = float(
                    layers[receiver_index + 1].top_depth
                    - receiver.top_depth
                )
                state = _oast_scaled_gradient_state_basis(
                    complex(horizontal_value),
                    receiver,
                    frequency,
                    thickness,
                    local_depth,
                ) @ q
                kernels["N"][depth_index, horizontal_index] = -pcorr * state[2]
                kernels["V"][depth_index, horizontal_index] = (
                    -1.5j * state[0] / source.density
                )
                kernels["H"][depth_index, horizontal_index] = (
                    1.5 * state[1] / source.density
                )
            else:
                assert isinstance(alpha_beta, tuple)
                alpha, beta = alpha_beta
                if receiver_index + 1 == len(layers):
                    modal = np.asarray(
                        [
                            q[0] * np.exp(-alpha * local_depth),
                            q[1] * np.exp(-beta * local_depth),
                            0.0j,
                            0.0j,
                        ],
                        dtype=np.complex128,
                    )
                else:
                    thickness = float(
                        layers[receiver_index + 1].top_depth
                        - receiver.top_depth
                    )
                    modal = np.asarray(
                        [
                            q[0] * np.exp(-alpha * local_depth),
                            q[1] * np.exp(-beta * local_depth),
                            q[2] * np.exp(alpha * (local_depth - thickness)),
                            q[3] * np.exp(beta * (local_depth - thickness)),
                        ],
                        dtype=np.complex128,
                    )
                state = _oast_solid_basis(
                    receiver,
                    frequency,
                    complex(horizontal_value),
                    0.0,
                    pinitial_convention=True,
                ) @ modal
                kernels["N"][depth_index, horizontal_index] = -pcorr * state[2]
                kernels["V"][depth_index, horizontal_index] = (
                    -1.5j * state[0] / source.density
                )
                kernels["H"][depth_index, horizontal_index] = (
                    1.5 * state[1] / source.density
                )
    return kernels


def _oast_elastic_halfspace_kernels(
    environment: OastEnvironment,
    frequency: float,
    real_wavenumbers: npt.NDArray[np.float64],
    contour_offset: float,
    *,
    source_depth_derivative: bool = False,
) -> dict[str, npt.NDArray[np.complex128]]:
    """Return N/V/H kernels for a point source in the final solid layer.

    This is the first four-state P--SV OAST branch.  It follows the
    ``SOLLAY`` source amplitudes and reduces the overlying fluid stack to its
    exact displacement/normal-traction condition.  It is intentionally
    limited to a single final elastic half-space; finite or multiple solid
    groups require the full OASES block system and remain separate work.
    """

    first_elastic = next(
        index
        for index, layer in enumerate(environment.layers[1:], start=1)
        if layer.shear_speed > 0.0
    )
    if first_elastic != len(environment.layers) - 1:
        return _oast_finite_solid_source_kernels(
            environment,
            frequency,
            real_wavenumbers,
            contour_offset,
            source_depth_derivative=source_depth_derivative,
        )
    solid = environment.layers[first_elastic]
    interface_depth = float(solid.top_depth)
    fluid = environment.layers[1:first_elastic]
    if not fluid:
        raise ValueError("OAST solid half-space requires an overlying fluid")
    shear_source = "X" in environment.model_options

    horizontal = real_wavenumbers.astype(np.complex128) + 1j * contour_offset
    fluid_alphas = [
        np.sqrt(horizontal**2 - _oast_acoustic_wavenumber(layer, frequency) ** 2)
        for layer in fluid
    ]
    top_layer = _oast_top_fluid(environment)
    top_alpha = (
        np.sqrt(horizontal**2 - _oast_acoustic_wavenumber(top_layer, frequency) ** 2)
        if top_layer is not None
        else None
    )
    pressure, flux = _oast_state_from_surface(
        fluid,
        fluid_alphas,
        horizontal,
        frequency,
        interface_depth,
        top_layer,
        top_alpha,
    )
    angular_frequency = 2.0 * np.pi * frequency
    compressional = _oast_solid_wavenumber(
        frequency, solid.compressional_speed, solid.compressional_attenuation
    )
    shear = _oast_solid_wavenumber(
        frequency, solid.shear_speed, solid.shear_attenuation
    )
    alpha = np.sqrt(horizontal**2 - compressional**2 + 0.0j)
    beta = np.sqrt(horizontal**2 - shear**2 + 0.0j)
    source_offset = environment.source_depth - interface_depth
    if shear_source:
        upward_source = np.stack(
            (
                -np.exp(-alpha * source_offset),
                horizontal * np.exp(-beta * source_offset) / beta,
            ),
            axis=1,
        )
        upward_source_derivative = np.stack(
            (
                alpha * np.exp(-alpha * source_offset),
                -horizontal * np.exp(-beta * source_offset),
            ),
            axis=1,
        )
    else:
        upward_source = np.stack(
            (
                np.exp(-alpha * source_offset) / alpha,
                np.zeros_like(horizontal),
            ),
            axis=1,
        )
        upward_source_derivative = np.stack(
            (
                -np.exp(-alpha * source_offset),
                np.zeros_like(horizontal),
            ),
            axis=1,
        )
    reflected = np.empty_like(upward_source)
    reflected_derivative = (
        np.empty_like(upward_source) if source_depth_derivative else None
    )
    fluid_amplitudes = np.empty(horizontal.size, dtype=np.complex128)
    fluid_amplitudes_derivative = (
        np.empty(horizontal.size, dtype=np.complex128)
        if source_depth_derivative
        else None
    )
    for index, horizontal_value in enumerate(horizontal):
        basis = _oast_solid_basis(
            solid,
            frequency,
            complex(horizontal_value),
            0.0,
            pinitial_convention=True,
        )
        down = basis[:, :2]
        up = basis[:, 2:]
        # The fluid state is ``[p, p'/rho]``.  ``KERNEL`` reports the
        # negative of the first solid-basis row as vertical velocity, so
        # displacement continuity is ``uz=-p'`` in this local convention.
        # The second constraint is the vanishing fluid shear traction.
        down_constraints = np.asarray(
            [
                flux[index] * down[2]
                + angular_frequency**2 * pressure[index] * down[0],
                down[3],
            ],
            dtype=np.complex128,
        )
        up_constraints = np.asarray(
            [
                flux[index] * up[2]
                + angular_frequency**2 * pressure[index] * up[0],
                up[3],
            ],
            dtype=np.complex128,
        )
        reflected[index] = np.linalg.solve(
            down_constraints, -up_constraints @ upward_source[index]
        )
        if source_depth_derivative:
            assert reflected_derivative is not None
            reflected_derivative[index] = np.linalg.solve(
                down_constraints, -up_constraints @ upward_source_derivative[index]
            )
        interface_state = (
            down @ reflected[index] + up @ upward_source[index]
        )
        interface_state_derivative = None
        if source_depth_derivative:
            assert reflected_derivative is not None
            interface_state_derivative = (
                down @ reflected_derivative[index]
                + up @ upward_source_derivative[index]
            )
        normal_denominator = (
            fluid[-1].density
            * angular_frequency**2
            * pressure[index]
        )
        if abs(normal_denominator) > 1.0e-20:
            fluid_amplitudes[index] = (
                interface_state[2] / normal_denominator
            )
            if source_depth_derivative:
                assert (
                    fluid_amplitudes_derivative is not None
                    and interface_state_derivative is not None
                )
                fluid_amplitudes_derivative[index] = (
                    interface_state_derivative[2] / normal_denominator
                )
        else:
            vertical_denominator = -fluid[-1].density * flux[index]
            if abs(vertical_denominator) <= 1.0e-20:
                raise ValueError(
                    "OAST fluid/solid interface state is singular"
                )
            fluid_amplitudes[index] = (
                interface_state[0] / vertical_denominator
            )
            if source_depth_derivative:
                assert (
                    fluid_amplitudes_derivative is not None
                    and interface_state_derivative is not None
                )
                fluid_amplitudes_derivative[index] = (
                    interface_state_derivative[0] / vertical_denominator
                )

    pcorr = 1.0 / (angular_frequency**2 * solid.density)
    # OAST reports particle velocity against its 1.5 MRayl reference
    # impedance.  Densities in this input convention are g/cm^3, hence the
    # historical output factor is 1.5/rho (not 1500/rho).
    reference_impedance = 1.5 / solid.density
    kernels = {
        component: np.empty(
            (environment.receiver_depths.size, horizontal.size), dtype=np.complex128
        )
        for component in ("N", "V", "H")
    }
    for depth_index, receiver_depth in enumerate(environment.receiver_depths):
        if receiver_depth < interface_depth:
            receiver_pressure, receiver_flux = _oast_state_from_surface(
                fluid,
                fluid_alphas,
                horizontal,
                frequency,
                float(receiver_depth),
                top_layer,
                top_alpha,
            )
            receiver_density = _oast_layer_at_depth(
                fluid, float(receiver_depth), top_layer
            ).density
            amplitudes = (
                fluid_amplitudes_derivative
                if source_depth_derivative
                else fluid_amplitudes
            )
            assert amplitudes is not None
            receiver_pressure = receiver_pressure * amplitudes
            receiver_flux = receiver_flux * amplitudes
            kernels["N"][depth_index] = (
                -pcorr
                * receiver_density
                * angular_frequency**2
                * receiver_pressure
            )
            kernels["V"][depth_index] = (
                1j * reference_impedance * receiver_density * receiver_flux
            )
            kernels["H"][depth_index] = (
                reference_impedance * horizontal * receiver_pressure
            )
            continue
        receiver_offset = float(receiver_depth) - interface_depth
        for horizontal_index, horizontal_value in enumerate(horizontal):
            separation = receiver_offset - source_offset
            direct_basis = _oast_solid_basis(
                solid,
                frequency,
                complex(horizontal_value),
                separation,
                pinitial_convention=True,
            )
            if receiver_depth < environment.source_depth:
                source_coefficients = (
                    np.asarray(
                        [-1.0, horizontal_value / beta[horizontal_index]],
                        dtype=np.complex128,
                    )
                    if shear_source
                    else np.asarray(
                        [1.0 / alpha[horizontal_index], 0.0],
                        dtype=np.complex128,
                    )
                )
                direct = direct_basis[:, 2:] @ source_coefficients
                direct_terms = direct_basis[:, 2:] * source_coefficients
                direct_derivative = (
                    -alpha[horizontal_index] * direct_terms[:, 0]
                    - beta[horizontal_index] * direct_terms[:, 1]
                )
            else:
                source_coefficients = (
                    np.asarray(
                        [1.0, horizontal_value / beta[horizontal_index]],
                        dtype=np.complex128,
                    )
                    if shear_source
                    else np.asarray(
                        [1.0 / alpha[horizontal_index], 0.0],
                        dtype=np.complex128,
                    )
                )
                direct = direct_basis[:, :2] @ source_coefficients
                direct_terms = direct_basis[:, :2] * source_coefficients
                direct_derivative = (
                    alpha[horizontal_index] * direct_terms[:, 0]
                    + beta[horizontal_index] * direct_terms[:, 1]
                )
            reflected_basis = _oast_solid_basis(
                solid,
                frequency,
                complex(horizontal_value),
                receiver_offset,
                pinitial_convention=True,
            )
            if source_depth_derivative:
                assert reflected_derivative is not None
            state = (
                direct_derivative
                + reflected_basis[:, :2]
                @ reflected_derivative[horizontal_index]
                if source_depth_derivative
                else direct + reflected_basis[:, :2] @ reflected[horizontal_index]
            )
            # ``KERNEL`` returns ``[-tzz, -uz, -ux]`` before its velocity
            # conversions.  ``CALINT`` then applies omega*1500 to V/H.
            kernels["N"][depth_index, horizontal_index] = -pcorr * state[2]
            kernels["V"][depth_index, horizontal_index] = (
                -1j * reference_impedance * state[0]
            )
            kernels["H"][depth_index, horizontal_index] = (
                reference_impedance * state[1]
            )
    return kernels


def _oas_elastic_group_impedance(
    layers: Sequence[OasesLayer],
    frequency: float,
    horizontal: complex,
    *,
    bottom_depth: float | None = None,
    bottom_impedance: complex | None = None,
) -> complex:
    """Normal impedance atop one contiguous elastic layer group."""

    if not layers or any(layer.shear_speed <= 0.0 for layer in layers):
        raise ValueError("OASR elastic stack requires positive S speeds")
    angular_frequency = 2.0 * np.pi * frequency
    if bottom_impedance is None:
        propagated = _oas_elastic_fundamental(
            layers[-1],
            frequency,
            horizontal,
            0.0,
        )[:, :2]
        finite_bottom = len(layers) - 2
    else:
        if bottom_depth is None:
            raise ValueError("OASR elastic group bottom depth is missing")
        propagated = np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1j * angular_frequency * bottom_impedance, 0.0],
                [0.0, 0.0],
            ],
            dtype=np.complex128,
        )
        finite_bottom = len(layers) - 1
    for layer_index in range(finite_bottom, -1, -1):
        layer = layers[layer_index]
        lower_depth = (
            layers[layer_index + 1].top_depth
            if layer_index + 1 < len(layers)
            else bottom_depth
        )
        if lower_depth is None:
            raise ValueError("OASR elastic group boundary is missing")
        thickness = lower_depth - layer.top_depth
        if thickness <= 0.0:
            raise ValueError(
                "OASR finite elastic layers require positive thickness"
            )
        upper = _oas_elastic_fundamental(
            layer, frequency, horizontal, 0.0
        )
        lower = _oas_elastic_fundamental(
            layer,
            frequency,
            horizontal,
            thickness,
        )
        propagated = upper @ np.linalg.solve(lower, propagated)
    coefficients = np.asarray(
        [propagated[3, 1], -propagated[3, 0]],
        dtype=np.complex128,
    )
    state = propagated @ coefficients
    denominator = angular_frequency * state[0]
    if abs(denominator) < 1.0e-20:
        denominator = 1.0e-20 + 0.0j
    return complex(-1j * state[2] / denominator)


def _oas_fluid_characteristic_impedance(
    layer: OasesLayer,
    frequency: float,
    horizontal: complex,
) -> tuple[complex, complex]:
    angular_frequency = 2.0 * np.pi * frequency
    wavenumber = _complex_acoustic_wavenumber(
        frequency,
        layer.compressional_speed,
        layer.compressional_attenuation,
    )
    vertical = complex(
        _oas_downward_vertical(
            wavenumber**2,
            np.asarray([horizontal], dtype=np.complex128),
        )[0]
    )
    return vertical, layer.density * angular_frequency / vertical


def _oas_fluid_layer_input_impedance(
    layer: OasesLayer,
    frequency: float,
    horizontal: complex,
    thickness: float,
    load: complex,
) -> complex:
    if thickness <= 0.0:
        raise ValueError("OASR finite fluid layers require positive thickness")
    vertical, characteristic = _oas_fluid_characteristic_impedance(
        layer, frequency, horizontal
    )
    cosine = np.cos(vertical * thickness)
    sine = np.sin(vertical * thickness)
    denominator = cosine - 1j * load * sine / characteristic
    if abs(denominator) < 1.0e-20:
        denominator = 1.0e-20 + 0.0j
    return complex(
        (load * cosine - 1j * characteristic * sine) / denominator
    )


def _oas_substrate_impedance(
    layers: Sequence[OasesLayer],
    frequency: float,
    horizontal: npt.NDArray[np.complex128],
) -> npt.NDArray[np.complex128]:
    """Reduce arbitrary contiguous fluid/elastic groups from the bottom."""

    if not layers:
        raise ValueError("OASR substrate is empty")
    result = np.empty(horizontal.shape, dtype=np.complex128)
    for output_index, horizontal_value in np.ndenumerate(horizontal):
        local_horizontal = complex(horizontal_value)
        cursor = len(layers) - 1
        if layers[cursor].shear_speed > 0.0:
            start = cursor
            while start > 0 and layers[start - 1].shear_speed > 0.0:
                start -= 1
            load = _oas_elastic_group_impedance(
                layers[start : cursor + 1],
                frequency,
                local_horizontal,
            )
            cursor = start - 1
        else:
            _, load = _oas_fluid_characteristic_impedance(
                layers[cursor], frequency, local_horizontal
            )
            cursor -= 1
        while cursor >= 0:
            if layers[cursor].shear_speed > 0.0:
                end = cursor
                start = cursor
                while start > 0 and layers[start - 1].shear_speed > 0.0:
                    start -= 1
                load = _oas_elastic_group_impedance(
                    layers[start : end + 1],
                    frequency,
                    local_horizontal,
                    bottom_depth=layers[end + 1].top_depth,
                    bottom_impedance=load,
                )
                cursor = start - 1
            else:
                thickness = (
                    layers[cursor + 1].top_depth
                    - layers[cursor].top_depth
                )
                load = _oas_fluid_layer_input_impedance(
                    layers[cursor],
                    frequency,
                    local_horizontal,
                    thickness,
                    load,
                )
                cursor -= 1
        result[output_index] = load
    return result


def _oas_elastic_stack_radiating_basis(
    layers: Sequence[OasesLayer],
    frequency: float,
    horizontal: complex,
) -> npt.NDArray[np.complex128]:
    """Return the two radiating P--SV states at an all-solid stack top.

    ``OASR`` normally exposes a scalar acoustic impedance because its usual
    incident medium is fluid.  A P wave incident from a solid instead needs
    both displacement and both traction components of the load.  For a
    contiguous elastic stack, carry the final half-space's down-going P/S
    basis upward through each finite ``SOLLAY`` transfer.  The resulting
    two-column state basis is the exact radiation condition at the first
    solid-solid interface; it avoids converting an elastic substrate into an
    artificial acoustic impedance.
    """

    if not layers or any(layer.shear_speed <= 0.0 for layer in layers):
        raise ValueError("elastic radiating stack requires positive S speeds")
    radiating = _oast_solid_basis(
        layers[-1], frequency, horizontal, 0.0
    )[:, :2]
    for index in range(len(layers) - 2, -1, -1):
        layer = layers[index]
        thickness = layers[index + 1].top_depth - layer.top_depth
        if thickness <= 0.0:
            raise ValueError("finite elastic layers require increasing depths")
        upper = _oast_solid_basis(layer, frequency, horizontal, 0.0)
        lower = _oast_solid_basis(layer, frequency, horizontal, thickness)
        transfer = lower @ np.linalg.inv(upper)
        radiating = np.linalg.solve(transfer, radiating)
    return np.asarray(radiating, dtype=np.complex128)


def _oas_elastic_stack_fluid_loaded_basis(
    layers: Sequence[OasesLayer],
    frequency: float,
    horizontal: complex,
    *,
    bottom_depth: float,
    bottom_impedance: complex,
) -> npt.NDArray[np.complex128]:
    """Return a finite elastic group's two states when it terminates in fluid.

    A solid group followed by a fluid is not a radiating P/S half-space, so
    its lower condition cannot use the two down-going columns of ``SOLLAY``.
    At the final solid--fluid interface OASES instead enforces zero shear
    traction and the fluid normal-traction/displacement impedance relation.
    The null space of those two constraints is the two-dimensional P--SV
    state subspace seen from the group top.  Propagating it upward gives the
    same object as :func:`_oas_elastic_stack_radiating_basis`, but with the
    exact lower fluid load retained rather than discarded.
    """

    if not layers or any(layer.shear_speed <= 0.0 for layer in layers):
        raise ValueError("elastic loaded stack requires positive S speeds")
    last = layers[-1]
    thickness = float(bottom_depth - last.top_depth)
    if thickness <= 0.0:
        raise ValueError("finite elastic layer requires positive thickness")
    angular_frequency = 2.0 * np.pi * frequency
    bottom_basis = _oast_solid_basis(last, frequency, horizontal, thickness)
    constraints = np.asarray(
        [
            bottom_basis[3],
            bottom_basis[2] - 1j * angular_frequency * bottom_impedance * bottom_basis[0],
        ],
        dtype=np.complex128,
    )
    _, singular_values, right = np.linalg.svd(constraints, full_matrices=True)
    scale = max(float(singular_values[0]) if singular_values.size else 0.0, 1.0)
    if singular_values.size < 2 or singular_values[1] <= 1.0e-12 * scale:
        raise ValueError("OASR fluid-loaded elastic boundary is rank deficient")
    # The null-space vectors describe the state at the lower interface.
    # ``SOLLAY`` continuity at the upper solid contact needs the same two
    # states referenced to this group's top, including propagation through
    # the final finite solid itself.
    radiating = np.linalg.solve(
        _oast_solid_state_transfer(last, frequency, horizontal, thickness),
        bottom_basis @ right[2:].conj().T,
    )
    for index in range(len(layers) - 2, -1, -1):
        layer = layers[index]
        layer_thickness = float(layers[index + 1].top_depth - layer.top_depth)
        if layer_thickness <= 0.0:
            raise ValueError("finite elastic layers require increasing depths")
        transfer = _oast_solid_state_transfer(
            layer, frequency, horizontal, layer_thickness
        )
        radiating = np.linalg.solve(transfer, radiating)
    return np.asarray(radiating, dtype=np.complex128)


def acoustic_reflection_coefficient(
    layers: Sequence[OasesLayer],
    frequency: float,
    angles: npt.ArrayLike,
) -> npt.NDArray[np.complex128]:
    """Return the plane-wave reflection coefficient of acoustic layers.

    Angles are measured from the layer normal, matching OASR's input grid.
    Finite layers are combined from the bottom upward with the standard
    multiple-reflection recursion.
    """

    if frequency <= 0.0:
        raise ValueError("OASR frequency must be positive")
    if len(layers) < 2:
        raise ValueError("OASR requires at least two layers")
    # The compatibility OASR input sets every OASES ``ROUGH`` entry to zero before
    # synthesis, irrespective of values present in an in-memory environment.
    # Keep the field for structural compatibility, but intentionally ignore it.
    depth = np.asarray([layer.top_depth for layer in layers], dtype=np.float64)
    if np.any(np.diff(depth) < 0.0):
        raise ValueError("OASR layer depths must be nondecreasing")
    theta = np.deg2rad(np.asarray(angles, dtype=np.float64))
    if theta.ndim != 1:
        raise ValueError("OASR angles must be one-dimensional")
    if layers[0].shear_speed > 0.0:
        upper = layers[0]
        # REFLEC uses WVNO=REAL(AK(1,1))*COS(grazing), not the complex
        # attenuating incident wavenumber. Retain loss in the medium state
        # basis, but keep this angular sampling axis real. Including loss
        # here moves the zero-grazing P square-root branch and changes the
        # original reflection coefficient even at stable nonzero angles.
        upper_wavenumber = _oast_acoustic_wavenumber(upper, frequency)
        horizontal = np.asarray(upper_wavenumber.real * np.sin(theta), dtype=np.complex128)
        angular_frequency = 2.0 * np.pi * frequency
        if layers[1].shear_speed > 0.0:
            first_fluid = next(
                (
                    layer_index
                    for layer_index, layer in enumerate(layers[1:], start=1)
                    if layer.shear_speed <= 0.0
                ),
                len(layers),
            )
            solid_stack = layers[1:first_fluid]
            lower_impedance = (
                None
                if first_fluid == len(layers)
                else _oas_substrate_impedance(
                    layers[first_fluid:], frequency, horizontal
                )
            )
            reflection = np.empty(horizontal.size, dtype=np.complex128)
            for index, horizontal_value in enumerate(horizontal):
                incident_basis = _oast_solid_basis(
                    upper, frequency, complex(horizontal_value), 0.0
                )
                transmitted_basis = (
                    _oas_elastic_stack_radiating_basis(
                        solid_stack, frequency, complex(horizontal_value)
                    )
                    if lower_impedance is None
                    else _oas_elastic_stack_fluid_loaded_basis(
                        solid_stack,
                        frequency,
                        complex(horizontal_value),
                        bottom_depth=layers[first_fluid].top_depth,
                        bottom_impedance=lower_impedance[index],
                    )
                )
                # At a solid--solid contact all four SOLLAY components are
                # continuous.  The incident down-going P (column zero) is
                # balanced by the upper up-going P/S columns and the lower
                # radiating down-going P/S state basis.
                system = np.column_stack(
                    (
                        incident_basis[:, 2],
                        incident_basis[:, 3],
                        -transmitted_basis[:, 0],
                        -transmitted_basis[:, 1],
                    )
                )
                reflection[index] = np.linalg.solve(
                    system, -incident_basis[:, 0]
                )[0]
            return reflection
        lower_impedance = _oas_substrate_impedance(
            layers[1:], frequency, horizontal
        )
        reflection = np.empty(horizontal.size, dtype=np.complex128)
        for index, horizontal_value in enumerate(horizontal):
            solid = _oast_solid_basis(
                upper, frequency, complex(horizontal_value), 0.0
            )
            # ``_oas_substrate_impedance`` returns OASES' acoustic
            # pressure/velocity impedance.  SOLLAY's normal-traction /
            # displacement rows use ``i * omega * Z`` instead; for one
            # fluid half-space this reduces exactly to ``rho*omega**2/alpha``.
            fluid = np.asarray(
                [
                    1.0 + 0.0j,
                    0.0j,
                    1j * angular_frequency * lower_impedance[index],
                    0.0j,
                ],
                dtype=np.complex128,
            )
            # A downward P incident in the upper solid produces an upward
            # P/S pair and one downward acoustic potential.  At a solid-
            # fluid interface normal displacement/stress are continuous and
            # shear traction vanishes.  These are the three OASES SOLLAY /
            # LIQLAY rows retained by the OASR driver.
            system = np.column_stack(
                (
                    solid[[0, 2, 3], 2],
                    solid[[0, 2, 3], 3],
                    -fluid[[0, 2, 3]],
                )
            )
            reflection[index] = np.linalg.solve(
                system, -solid[[0, 2, 3], 0]
            )[0]
        return reflection
    upper_wavenumber = _complex_acoustic_wavenumber(
        frequency,
        layers[0].compressional_speed,
        layers[0].compressional_attenuation,
    )
    horizontal = upper_wavenumber * np.sin(theta)
    incident_vertical = _oas_downward_vertical(
        upper_wavenumber**2, horizontal
    )
    incident_impedance = (
        layers[0].density
        * 2.0
        * np.pi
        * frequency
        / incident_vertical
    )
    bottom_impedance = _oas_substrate_impedance(
        layers[1:], frequency, horizontal
    )
    reflection = (
        bottom_impedance - incident_impedance
    ) / (bottom_impedance + incident_impedance)
    return np.asarray(reflection, dtype=np.complex128)


class OasrForwardModel:
    """Acoustic OASR reflection-loss forward model.

    OASR calls its input values grazing angles and returns
    ``-20 log10(abs(reflection))`` as a real-valued response.
    """

    name = "oasr"

    def __init__(
        self, environment: OasrEnvironment, parameters: ParameterSpace
    ) -> None:
        self.environment = environment
        self.parameters = parameters

    def initialize(self) -> None:
        if len(self.environment.layers) < 2:
            raise ValueError("OASR requires at least two layers")

    def predict(
        self, parameters: Sequence[float]
    ) -> npt.NDArray[np.complex128]:
        try:
            environment = self.environment.with_parameters(
                self.parameters, parameters
            )
            result = np.empty(
                (
                    environment.frequencies.size,
                    environment.angles.size,
                    1,
                ),
                dtype=np.complex128,
            )
            for index, frequency in enumerate(environment.frequencies):
                reflection = acoustic_reflection_coefficient(
                    environment.layers,
                    float(frequency),
                    90.0 - environment.angles,
                )
                result[index, :, 0] = -20.0 * np.log10(
                    np.maximum(np.abs(reflection), 1.0e-30)
                )
        except (ValueError, RuntimeError) as error:
            raise ForwardModelRejected(str(error)) from error
        if not np.all(np.isfinite(result)):
            raise ForwardModelRejected("OASR produced a non-finite reflection curve")
        return result


def _oast_acoustic_wavenumber(
    layer: OasesLayer, frequency: float
) -> complex:
    """Match OASES ``PINIT2`` attenuation and Fourier sign conventions."""

    if layer.compressional_speed <= 0.0:
        raise ValueError("OAST fluid sound speeds must be positive")
    attenuation = layer.compressional_attenuation
    if not layer.implicit_absorption and attenuation < 0.0:
        raise ValueError("Explicit OAST attenuation must be nonnegative")
    if attenuation <= 0.0 and layer.implicit_absorption:
        scaled_frequency = frequency / 1000.0
        attenuation = (
            layer.compressional_speed
            * scaled_frequency
            * 1.0e-6
            * (
                0.007
                + 0.264 / (2.89 + scaled_frequency**2)
            )
        )
    imaginary = (
        frequency
        * attenuation
        / (8.68588964 * layer.compressional_speed)
    )
    return complex(
        2.0 * np.pi * frequency / layer.compressional_speed,
        -imaginary,
    )


def _oast_propagate_state(
    pressure: npt.NDArray[np.complex128],
    flux: npt.NDArray[np.complex128],
    alpha: npt.NDArray[np.complex128],
    density: float,
    distance: float,
) -> tuple[
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
]:
    """Propagate ``[pressure, pressure_derivative / density]`` in depth."""

    argument = alpha * distance
    cosine = np.cosh(argument)
    sine = np.sinh(argument)
    sine_over_alpha = np.empty_like(alpha)
    near_zero = np.abs(alpha) < 1.0e-13
    sine_over_alpha[near_zero] = distance
    sine_over_alpha[~near_zero] = (
        sine[~near_zero] / alpha[~near_zero]
    )
    return (
        cosine * pressure
        + density * sine_over_alpha * flux,
        alpha * sine * pressure / density + cosine * flux,
    )


def _oast_gradient_coefficients(
    layer: OasesLayer,
    frequency: float,
    thickness: float,
) -> tuple[complex, complex, complex]:
    """Return OASES ``ACO``, ``BCO`` and ``CCO`` Airy coefficients."""

    if thickness <= 0.0:
        raise ValueError("OAST gradient layer thickness must be positive")
    lower_speed = -layer.shear_speed
    if lower_speed <= 0.0:
        raise ValueError(
            "OAST gradient layer requires a negative lower-boundary speed"
        )
    upper_wavenumber = _oast_acoustic_wavenumber(layer, frequency)
    delta = upper_wavenumber.imag / upper_wavenumber.real
    angular_frequency = 2.0 * np.pi * frequency
    upper_real = upper_wavenumber.real
    lower_real = angular_frequency / lower_speed
    upper_squared = upper_real**2 * (1.0 - delta**2)
    lower_squared = lower_real**2 * (1.0 - delta**2)
    gradient = (lower_squared - upper_squared) / thickness
    if gradient == 0.0:
        raise ValueError("OAST gradient layer has zero squared-slowness slope")
    real_scale = np.copysign(abs(gradient) ** (1.0 / 3.0), gradient)
    aco = real_scale * (1.0 + 1j * delta * (2.0 / 3.0))
    cco = (1.0 / real_scale**2) * (
        1.0 - 1j * delta * (4.0 / 3.0)
    )
    bco = cco * upper_squared * (1.0 + 2.0j * delta)
    return complex(aco), complex(bco), complex(cco)


def _oast_local_vertical_wavenumber_squared(
    layer: OasesLayer,
    frequency: float,
    horizontal: npt.NDArray[np.complex128],
    thickness: float,
    local_depth: float,
) -> npt.NDArray[np.complex128]:
    """Return the local ``alpha**2`` in a fluid or Airy-gradient layer.

    The two-state acoustic system is ``p' = rho*q`` and
    ``q' = alpha**2*p/rho``. In a constant layer, ``alpha**2`` has its
    familiar ``h**2-k**2`` form. For an ``AIRLAY`` record it follows directly
    from the Airy equation used by :func:`_oast_gradient_basis`: with
    ``zeta = C*h**2-A*z-B``, ``d²p/dz² = A²*zeta*p``. Keeping this identity
    here gives source-position derivatives the same local physics as the
    forward Airy propagator, rather than approximating a gradient layer by
    its upper-boundary speed.
    """

    if layer.shear_speed >= 0.0:
        return horizontal**2 - _oast_acoustic_wavenumber(layer, frequency) ** 2
    aco, bco, cco = _oast_gradient_coefficients(layer, frequency, thickness)
    zeta = cco * horizontal**2 - aco * local_depth - bco
    return np.asarray(aco**2 * zeta, dtype=np.complex128)


def _oast_gradient_coefficients_tangent(
    layer: OasesLayer,
    frequency: float,
    thickness: float,
    *,
    speed_derivative: float,
    attenuation_derivative: float,
    thickness_derivative: float = 0.0,
) -> tuple[complex, complex, complex, complex, complex, complex]:
    """Return AIRLAY coefficients and their analytic material tangent.

    OASES describes a gradient by linear squared slowness.  Differentiating
    that representation preserves the ``AIRLAY`` convention: pointer 2 moves
    the upper-boundary P speed while pointer 4 changes its attenuation, and
    the lower-boundary speed encoded by the negative S-speed marker remains
    fixed.
    """

    aco, bco, cco = _oast_gradient_coefficients(layer, frequency, thickness)
    upper_wavenumber = _oast_acoustic_wavenumber(layer, frequency)
    upper_real = upper_wavenumber.real
    delta = upper_wavenumber.imag / upper_real
    attenuation_scale = 8.68588964 * 2.0 * np.pi
    delta_derivative = -attenuation_derivative / attenuation_scale
    upper_real_derivative = (
        -upper_real * speed_derivative / layer.compressional_speed
    )
    upper_squared = upper_real**2 * (1.0 - delta**2)
    upper_squared_derivative = (
        2.0 * upper_real * upper_real_derivative * (1.0 - delta**2)
        - 2.0 * upper_real**2 * delta * delta_derivative
    )
    lower_real = 2.0 * np.pi * frequency / (-layer.shear_speed)
    lower_squared = lower_real**2 * (1.0 - delta**2)
    lower_squared_derivative = -2.0 * lower_real**2 * delta * delta_derivative
    slope = (lower_squared - upper_squared) / thickness
    slope_derivative = (
        (lower_squared_derivative - upper_squared_derivative) / thickness
        - slope * thickness_derivative / thickness
    )
    scale_derivative = slope_derivative / (3.0 * slope)
    real_scale = np.copysign(abs(slope) ** (1.0 / 3.0), slope)
    aco_derivative = aco * scale_derivative + real_scale * (
        2.0j * delta_derivative / 3.0
    )
    cco_derivative = cco * (-2.0 * scale_derivative) + real_scale ** (-2.0) * (
        -4.0j * delta_derivative / 3.0
    )
    bco_derivative = (
        cco_derivative * upper_squared * (1.0 + 2.0j * delta)
        + cco * upper_squared_derivative * (1.0 + 2.0j * delta)
        + cco * upper_squared * (2.0j * delta_derivative)
    )
    return (
        aco,
        bco,
        cco,
        aco_derivative,
        bco_derivative,
        cco_derivative,
    )


def _oast_propagate_gradient_tangent(
    pressure: npt.NDArray[np.complex128],
    flux: npt.NDArray[np.complex128],
    pressure_derivative: npt.NDArray[np.complex128],
    flux_derivative: npt.NDArray[np.complex128],
    layer: OasesLayer,
    horizontal: npt.NDArray[np.complex128],
    frequency: float,
    thickness: float,
    start_depth: float,
    stop_depth: float,
    *,
    speed_derivative: float,
    attenuation_derivative: float,
    density_derivative: float,
    thickness_derivative: float = 0.0,
    start_depth_derivative: float = 0.0,
    stop_depth_derivative: float = 0.0,
) -> tuple[
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
]:
    """Propagate an AIRLAY state and its material tangent exactly.

    This is the derivative form of :func:`_oast_propagate_layer_state`.
    It differentiates its Airy fundamental matrices and the 2-by-2 state
    solve, allowing an upstream derivative to traverse an unmodified gradient
    layer as well as differentiating the gradient layer itself.
    """

    (
        aco,
        bco,
        cco,
        aco_derivative,
        bco_derivative,
        cco_derivative,
    ) = _oast_gradient_coefficients_tangent(
        layer,
        frequency,
        thickness,
        speed_derivative=speed_derivative,
        attenuation_derivative=attenuation_derivative,
        thickness_derivative=thickness_derivative,
    )

    def basis(
        local_depth: float,
        local_depth_derivative: float,
    ) -> tuple[
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
    ]:
        zeta = cco * horizontal**2 - aco * local_depth - bco
        zeta_derivative = (
            cco_derivative * horizontal**2
            - aco_derivative * local_depth
            - aco * local_depth_derivative
            - bco_derivative
        )
        ai, aip, bi, bip = airy(zeta)
        ai_derivative = aip * zeta_derivative
        bi_derivative = bip * zeta_derivative
        aip_derivative = zeta * ai * zeta_derivative
        bip_derivative = zeta * bi * zeta_derivative
        flux_scale = -aco / layer.density
        flux_scale_derivative = (
            -aco_derivative / layer.density
            + aco * density_derivative / layer.density**2
        )
        return (
            np.asarray([ai, bi], dtype=np.complex128),
            np.asarray(
                [flux_scale * aip, flux_scale * bip], dtype=np.complex128
            ),
            np.asarray([ai_derivative, bi_derivative], dtype=np.complex128),
            np.asarray(
                [
                    flux_scale_derivative * aip + flux_scale * aip_derivative,
                    flux_scale_derivative * bip + flux_scale * bip_derivative,
                ],
                dtype=np.complex128,
            ),
        )

    upper_pressure, upper_flux, upper_pressure_derivative, upper_flux_derivative = basis(
        start_depth, start_depth_derivative
    )
    lower_pressure, lower_flux, lower_pressure_derivative, lower_flux_derivative = basis(
        stop_depth, stop_depth_derivative
    )
    determinant = -aco / (np.pi * layer.density)
    determinant_derivative = (
        -aco_derivative / (np.pi * layer.density)
        + aco * density_derivative / (np.pi * layer.density**2)
    )
    numerator_first = pressure * upper_flux[1] - flux * upper_pressure[1]
    numerator_second = -pressure * upper_flux[0] + flux * upper_pressure[0]
    numerator_first_derivative = (
        pressure_derivative * upper_flux[1]
        + pressure * upper_flux_derivative[1]
        - flux_derivative * upper_pressure[1]
        - flux * upper_pressure_derivative[1]
    )
    numerator_second_derivative = (
        -pressure_derivative * upper_flux[0]
        - pressure * upper_flux_derivative[0]
        + flux_derivative * upper_pressure[0]
        + flux * upper_pressure_derivative[0]
    )
    first = numerator_first / determinant
    second = numerator_second / determinant
    first_derivative = (
        numerator_first_derivative * determinant
        - numerator_first * determinant_derivative
    ) / determinant**2
    second_derivative = (
        numerator_second_derivative * determinant
        - numerator_second * determinant_derivative
    ) / determinant**2
    return (
        lower_pressure[0] * first + lower_pressure[1] * second,
        lower_flux[0] * first + lower_flux[1] * second,
        lower_pressure_derivative[0] * first
        + lower_pressure[0] * first_derivative
        + lower_pressure_derivative[1] * second
        + lower_pressure[1] * second_derivative,
        lower_flux_derivative[0] * first
        + lower_flux[0] * first_derivative
        + lower_flux_derivative[1] * second
        + lower_flux[1] * second_derivative,
    )


def _oast_gradient_basis(
    horizontal: npt.NDArray[np.complex128],
    layer: OasesLayer,
    frequency: float,
    thickness: float,
    local_depth: float,
) -> tuple[
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
    complex,
]:
    """Fundamental ``[pressure, pressure'/density]`` Airy state matrix."""

    aco, bco, cco = _oast_gradient_coefficients(
        layer, frequency, thickness
    )
    zeta = cco * horizontal**2 - aco * local_depth - bco
    ai, aip, bi, bip = airy(zeta)
    flux_scale = -aco / layer.density
    return (
        np.asarray(ai, dtype=np.complex128),
        np.asarray(bi, dtype=np.complex128),
        np.asarray(flux_scale * aip, dtype=np.complex128),
        np.asarray(flux_scale * bip, dtype=np.complex128),
        aco,
    )


def _oast_gradient_state_basis(
    horizontal: complex,
    layer: OasesLayer,
    frequency: float,
    thickness: float,
    local_depth: float,
) -> npt.NDArray[np.complex128]:
    """Return an Airy fluid layer's four OAST interface-state rows.

    A velocity-gradient fluid has the same two acoustic amplitudes as an
    isovelocity fluid.  This is the ``AIRLAY`` counterpart of the local
    ``LIQLAY`` block columns: vertical displacement, horizontal displacement,
    normal traction, and zero shear traction.  Keeping this representation in
    the P--SV block solver lets exact Airy layers sit on either side of a
    finite elastic source or an upper solid source.
    """

    ai, bi, ai_flux, bi_flux, _ = _oast_gradient_basis(
        np.asarray([horizontal], dtype=np.complex128),
        layer,
        frequency,
        thickness,
        local_depth,
    )
    angular_frequency = 2.0 * np.pi * frequency
    return np.asarray(
        [
            [-layer.density * ai_flux[0], -layer.density * bi_flux[0]],
            [horizontal, horizontal],
            [
                layer.density * angular_frequency**2 * ai[0],
                layer.density * angular_frequency**2 * bi[0],
            ],
            [0.0j, 0.0j],
        ],
        dtype=np.complex128,
    )


def _oast_scaled_gradient_state_bases(
    horizontal: complex,
    layer: OasesLayer,
    frequency: float,
    thickness: float,
) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.complex128]]:
    """Return consistently normalized AIRLAY states at both interfaces.

    Direct ``Ai``/``Bi`` values overflow at the high-wavenumber end of a
    cylindrical integration contour.  The two columns can be independently
    rescaled because their amplitudes are unknown block-system coordinates.
    This applies one constant scale to each column at *both* interfaces,
    preserving the exact Airy transfer while matching the stable construction
    used by the compiled implementation.
    """

    return (
        _oast_scaled_gradient_state_basis(
            horizontal, layer, frequency, thickness, 0.0
        ),
        _oast_scaled_gradient_state_basis(
            horizontal, layer, frequency, thickness, thickness
        ),
    )


def _oast_scaled_gradient_state_basis(
    horizontal: complex,
    layer: OasesLayer,
    frequency: float,
    thickness: float,
    local_depth: float,
) -> npt.NDArray[np.complex128]:
    """Evaluate an AIRLAY state in the block solver's normalized columns."""

    aco, bco, cco = _oast_gradient_coefficients(layer, frequency, thickness)
    boundary_zetas = tuple(
        cco * horizontal**2 - aco * depth - bco
        for depth in (0.0, thickness)
    )
    boundary_phases = tuple(
        (2.0 / 3.0) * zeta * np.sqrt(zeta) for zeta in boundary_zetas
    )
    ai_scale = min(phase.real for phase in boundary_phases)
    bi_scale = -max(abs(phase.real) for phase in boundary_phases)
    zeta = cco * horizontal**2 - aco * local_depth - bco
    phase = (2.0 / 3.0) * zeta * np.sqrt(zeta)
    ai, aip, bi, bip = airye(zeta)
    ai_factor = np.exp(ai_scale - phase)
    bi_factor = np.exp(bi_scale + abs(phase.real))
    angular_frequency = 2.0 * np.pi * frequency
    return np.asarray(
        [
            [-aco * aip * ai_factor, -aco * bip * bi_factor],
            [horizontal, horizontal],
            [
                layer.density * angular_frequency**2 * ai * ai_factor,
                layer.density * angular_frequency**2 * bi * bi_factor,
            ],
            [0.0j, 0.0j],
        ],
        dtype=np.complex128,
    )


def _oast_propagate_layer_state(
    pressure: npt.NDArray[np.complex128],
    flux: npt.NDArray[np.complex128],
    layer: OasesLayer,
    alpha: npt.NDArray[np.complex128],
    horizontal: npt.NDArray[np.complex128],
    frequency: float,
    thickness: float,
    start_depth: float,
    stop_depth: float,
) -> tuple[
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
]:
    """Propagate a state through an isovelocity or exact Airy fluid layer."""

    if layer.shear_speed >= 0.0:
        return _oast_propagate_state(
            pressure,
            flux,
            alpha,
            layer.density,
            stop_depth - start_depth,
        )
    upper = _oast_gradient_basis(
        horizontal,
        layer,
        frequency,
        thickness,
        start_depth,
    )
    lower = _oast_gradient_basis(
        horizontal,
        layer,
        frequency,
        thickness,
        stop_depth,
    )
    # The Airy Wronskian is exactly Ai*Bi' - Ai'*Bi = 1/pi.
    determinant = -upper[4] / (np.pi * layer.density)
    first_coefficient = (
        pressure * upper[3] - flux * upper[1]
    ) / determinant
    second_coefficient = (
        -pressure * upper[2] + flux * upper[0]
    ) / determinant
    return (
        lower[0] * first_coefficient + lower[1] * second_coefficient,
        lower[2] * first_coefficient + lower[3] * second_coefficient,
    )


def _oast_validate_acoustic_layers(
    environment: OastEnvironment,
) -> tuple[list[OasesLayer], float, float]:
    if len(environment.layers) < 3:
        raise ValueError(
            "OAST requires a top half-space, a fluid layer, and a bottom"
        )
    top = environment.layers[0]
    # OASES identifies its pressure-release vacuum by zero density.  The
    # remaining fields in that record are placeholders and may be nonzero
    # (the distributed ``simpleoast`` case even maps a search parameter to
    # the otherwise-unused top compressional-speed slot).
    vacuum_top = top.density == 0.0
    fluid_top = (
        top.density > 0.0
        and top.compressional_speed > 0.0
        and top.shear_speed == 0.0
    )
    solid_top = (
        top.density > 0.0
        and top.compressional_speed > 0.0
        and top.shear_speed > 0.0
    )
    if not vacuum_top and not fluid_top and not solid_top:
        raise ValueError(
            "OAST top half-space must be vacuum, acoustic fluid, or solid"
        )
    first_elastic = next(
        (
            index
            for index, layer in enumerate(environment.layers[1:], start=1)
            if layer.shear_speed > 0.0
        ),
        None,
    )
    acoustic = (
        environment.layers[1 : first_elastic + 1]
        if first_elastic is not None
        else environment.layers[1:]
    )
    if acoustic[-1].shear_speed < 0.0:
        raise ValueError("OAST bottom half-space cannot be a gradient layer")
    # ``oast11.f`` likewise forces every OASES ``ROUGH`` entry to zero.
    physical_layers = (
        environment.layers
        if fluid_top
        else environment.layers[1:]
    )
    if any(
        layer.compressional_speed <= 0.0 or layer.density <= 0.0
        for layer in physical_layers
    ):
        raise ValueError("OAST acoustic layers require positive speed and density")
    depths = np.asarray(
        [layer.top_depth for layer in environment.layers[1:]],
        dtype=np.float64,
    )
    if np.any(np.diff(depths) <= 0.0):
        raise ValueError("OAST finite layer depths must strictly increase")
    surface = float(depths[0])
    bottom = float(depths[-1])
    requested = np.concatenate(
        (
            np.asarray([environment.source_depth]),
            environment.receiver_depths,
        )
    )
    if vacuum_top and np.any(requested < surface):
        raise ValueError(
            "OAST cannot place sources or receivers in a vacuum half-space"
        )
    return acoustic, surface, bottom


def _oast_top_fluid(environment: OastEnvironment) -> OasesLayer | None:
    top = environment.layers[0]
    if (
        top.density > 0.0
        and top.compressional_speed > 0.0
        and top.shear_speed == 0.0
    ):
        return top
    return None


def _oast_source_layer(environment: OastEnvironment) -> OasesLayer:
    """Return the source layer using OASES' upper-interface convention.

    ``SOURCE`` in ``oasevms12.f`` selects the layer above an exact internal
    interface, whereas ``RECEIV`` selects the one below it. The distinction
    affects source normalization and whether an interface source enters the
    P--SV source block, so it must not share the receiver lookup below.
    """

    surface = float(environment.layers[1].top_depth)
    top = environment.layers[0]
    # The ordinary vacuum record is not a source layer at z=0.  A physical
    # upper fluid/solid layer is, however: SOURCE's equality branch assigns
    # its lower boundary to that upper layer.
    if environment.source_depth < surface or (
        environment.source_depth == surface
        and top.density > 0.0
        and top.compressional_speed > 0.0
    ):
        return environment.layers[0]
    return _oast_source_layer_at_depth(
        environment.layers[1:], environment.source_depth, _oast_top_fluid(environment)
    )


def _oast_output_components(model_options: str) -> tuple[str, ...]:
    """Return OAST outputs in the fixed ``IOUT(1:3)`` packing order."""

    requested = tuple(
        component for component in ("N", "V", "H")
        if component in model_options
    )
    return requested or ("N",)


def _oast_state_from_surface(
    acoustic: Sequence[OasesLayer],
    alphas: Sequence[npt.NDArray[np.complex128]],
    horizontal: npt.NDArray[np.complex128],
    frequency: float,
    depth: float,
    top_layer: OasesLayer | None = None,
    top_alpha: npt.NDArray[np.complex128] | None = None,
) -> tuple[
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
]:
    surface = float(acoustic[0].top_depth)
    if top_layer is None:
        pressure = np.zeros_like(alphas[0])
        flux = np.ones_like(alphas[0])
    else:
        if top_alpha is None:
            raise ValueError("OAST top-fluid vertical wavenumber is missing")
        pressure = np.ones_like(alphas[0])
        flux = top_alpha / top_layer.density
        if depth < surface:
            pressure = np.exp(top_alpha * (depth - surface))
            return pressure, top_alpha * pressure / top_layer.density
    for index, layer in enumerate(acoustic[:-1]):
        start = float(layer.top_depth)
        stop = float(acoustic[index + 1].top_depth)
        if depth <= start:
            break
        distance = min(depth, stop) - start
        pressure, flux = _oast_propagate_layer_state(
            pressure,
            flux,
            layer,
            alphas[index],
            horizontal,
            frequency,
            stop - start,
            0.0,
            distance,
        )
        if depth <= stop:
            break
    bottom_depth = float(acoustic[-1].top_depth)
    if depth > bottom_depth:
        pressure, flux = _oast_propagate_state(
            pressure,
            flux,
            alphas[-1],
            acoustic[-1].density,
            depth - bottom_depth,
        )
    return pressure, flux


def _oast_state_from_bottom(
    acoustic: Sequence[OasesLayer],
    alphas: Sequence[npt.NDArray[np.complex128]],
    horizontal: npt.NDArray[np.complex128],
    frequency: float,
    depth: float,
    top_layer: OasesLayer | None = None,
    top_alpha: npt.NDArray[np.complex128] | None = None,
    bottom_flux: npt.NDArray[np.complex128] | None = None,
) -> tuple[
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
]:
    bottom = acoustic[-1]
    bottom_depth = float(bottom.top_depth)
    if depth > bottom_depth:
        if bottom_flux is not None:
            raise ValueError("OAST depth lies inside an elastic substrate")
        pressure = np.exp(-alphas[-1] * (depth - bottom_depth))
        return pressure, -alphas[-1] * pressure / bottom.density
    pressure = np.ones_like(alphas[-1])
    flux = (
        np.asarray(bottom_flux, dtype=np.complex128)
        if bottom_flux is not None
        else -alphas[-1] / bottom.density
    )
    for index in range(len(acoustic) - 2, -1, -1):
        layer = acoustic[index]
        start = float(layer.top_depth)
        stop = float(acoustic[index + 1].top_depth)
        if depth >= stop:
            break
        local_depth = max(depth, start) - start
        pressure, flux = _oast_propagate_layer_state(
            pressure,
            flux,
            layer,
            alphas[index],
            horizontal,
            frequency,
            stop - start,
            stop - start,
            local_depth,
        )
        if depth >= start:
            break
    surface = float(acoustic[0].top_depth)
    if depth < surface:
        if top_layer is None or top_alpha is None:
            raise ValueError("OAST depth lies above a vacuum interface")
        pressure, flux = _oast_propagate_state(
            pressure,
            flux,
            top_alpha,
            top_layer.density,
            depth - surface,
        )
    return pressure, flux


def _oast_layer_at_depth(
    acoustic: Sequence[OasesLayer],
    depth: float,
    top_layer: OasesLayer | None = None,
) -> OasesLayer:
    boundaries = np.asarray(
        [layer.top_depth for layer in acoustic], dtype=np.float64
    )
    if depth < boundaries[0]:
        if top_layer is None:
            raise ValueError("OAST depth lies in a vacuum half-space")
        return top_layer
    index = min(
        int(np.searchsorted(boundaries, depth, side="right") - 1),
        len(acoustic) - 1,
    )
    return acoustic[max(index, 0)]


def _oast_source_layer_at_depth(
    acoustic: Sequence[OasesLayer],
    depth: float,
    top_layer: OasesLayer | None = None,
) -> OasesLayer:
    """Return an OASES source layer, choosing the upper side at interfaces.

    This mirrors ``SOURCE`` in ``oasevms12.f``. Keep
    :func:`_oast_layer_at_depth` for receiver-side calls: its lower-side
    convention matches the separate ``RECEIV`` routine.
    """

    boundaries = np.asarray(
        [layer.top_depth for layer in acoustic], dtype=np.float64
    )
    if depth < boundaries[0]:
        if top_layer is None:
            raise ValueError("OAST depth lies in a vacuum half-space")
        return top_layer
    index = min(
        int(np.searchsorted(boundaries, depth, side="left") - 1),
        len(acoustic) - 1,
    )
    return acoustic[max(index, 0)]


def _oast_normalize_state(pressure,flux,log_scale):
    scale=np.maximum(abs(pressure),abs(flux))
    if not np.isfinite(scale).all() or np.any(scale<=0):
        raise FloatingPointError("OAST normalized depth state is zero or non-finite")
    return pressure/scale,flux/scale,log_scale+np.log(scale)


def _oast_scaled_constant_step(pressure,flux,log_scale,alpha,density,distance):
    argument=alpha*distance
    shift=abs(argument.real)
    forward=np.exp(argument-shift)
    backward=np.exp(-argument-shift)
    cosine=.5*(forward+backward)
    sine=.5*(forward-backward)
    quotient=np.empty_like(alpha)
    small=abs(alpha)<1e-12
    quotient[small]=distance*np.exp(-shift[small])
    quotient[~small]=sine[~small]/alpha[~small]
    next_pressure=cosine*pressure+density*quotient*flux
    next_flux=alpha*sine*pressure/density+cosine*flux
    return _oast_normalize_state(next_pressure,next_flux,log_scale+shift)


def _oast_scaled_fluid_state(acoustic,alphas,depth,from_bottom=False):
    """Vacuum-top/isovelocity fluid stack state with exact real log scales."""
    if from_bottom:
        pressure=np.ones_like(alphas[-1]);flux=-alphas[-1]/acoustic[-1].density
        indices=range(len(acoustic)-2,-1,-1)
    else:
        pressure=np.zeros_like(alphas[0]);flux=np.ones_like(alphas[0])
        indices=range(len(acoustic)-1)
    pressure,flux,scale=_oast_normalize_state(pressure,flux,np.zeros(pressure.size))
    for index in indices:
        layer=acoustic[index]
        start,stop=layer.top_depth,acoustic[index+1].top_depth
        if (from_bottom and depth>=stop) or (not from_bottom and depth<=start):break
        distance=max(depth,start)-stop if from_bottom else min(depth,stop)-start
        pressure,flux,scale=_oast_scaled_constant_step(pressure,flux,scale,alphas[index],layer.density,distance)
        if start<=depth<=stop:break
    return pressure,flux,scale


def _oast_scaled_fluid_depth_states(acoustic,alphas,depths,from_bottom=False):
    depths=sorted(set(float(z) for z in depths));result={}
    if from_bottom:
        pressure=np.ones_like(alphas[-1]);flux=-alphas[-1]/acoustic[-1].density
        indices=range(len(acoustic)-2,-1,-1)
    else:
        pressure=np.zeros_like(alphas[0]);flux=np.ones_like(alphas[0]);indices=range(len(acoustic)-1)
    pressure,flux,scale=_oast_normalize_state(pressure,flux,np.zeros(pressure.size))
    for index in indices:
        layer=acoustic[index];start=layer.top_depth;stop=acoustic[index+1].top_depth
        full=None;distance=start-stop if from_bottom else stop-start
        for depth in depths:
            if depth in result or not start<=depth<=stop:continue
            local=depth-stop if from_bottom else depth-start
            if local==0.:state=(pressure,flux,scale)
            elif local==distance:
                if full is None:full=_oast_scaled_constant_step(pressure,flux,scale,alphas[index],layer.density,distance)
                state=full
            else:state=_oast_scaled_constant_step(pressure,flux,scale,alphas[index],layer.density,local)
            result[depth]=state
        if len(result)==len(depths):break
        if full is None:full=_oast_scaled_constant_step(pressure,flux,scale,alphas[index],layer.density,distance)
        pressure,flux,scale=full
    if len(result)!=len(depths):raise ValueError('Depth sweep samples outside the finite fluid column')
    return result


def _oast_spectral_grid(
    environment: OastEnvironment, frequency: float
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    float,
]:
    """Reproduce OAST ``AUTSAM`` for automatic cylindrical integration."""

    requested = int(environment.integration_controls[0])
    reference_ranges = (
        environment.wavenumber_reference_ranges
        if (
            environment.output_domain == "wavenumber_depth"
            and environment.wavenumber_reference_ranges is not None
        )
        else environment.receiver_ranges
    )
    sampling_ranges = (
        reference_ranges[None, :]
        + _oast_tilt_offsets(environment)[:, None]
    ).reshape(-1)
    maximum_range = float(np.max(np.abs(sampling_ranges)))
    positive_ranges = np.abs(sampling_ranges)
    positive_ranges = positive_ranges[positive_ranges > 0.0]
    if maximum_range <= 0.0 or positive_ranges.size == 0:
        raise ValueError("OAST receiver ranges must contain a positive value")

    if requested > 1:
        count = requested
        lower = 2.0 * np.pi * frequency / environment.maximum_phase_speed
        upper = 2.0 * np.pi * frequency / environment.minimum_phase_speed
        taper_start = int(environment.integration_controls[2])
    else:
        reference_range = 2.0 * maximum_range
        range_step = 2.0 * np.pi / (1.5 * reference_range)
        separation = float(
            np.min(
                np.abs(
                    environment.receiver_depths
                    - environment.source_depth
                )
            )
        )
        taper_range = float(np.min(positive_ranges)) + 10.0 * separation
        if taper_range == 0.0:
            source_layer = _oast_source_layer(environment)
            taper_range = source_layer.compressional_speed / frequency
        taper_width = 2.0 * np.pi * 10.0 / taper_range
        frequency_maximum = float(np.max(environment.frequencies))
        scaled_minimum_speed = (
            environment.minimum_phase_speed
            * frequency
            / frequency_maximum
        )
        physical_lower = (
            2.0 * np.pi * frequency / environment.maximum_phase_speed
        )
        physical_upper = 2.0 * np.pi * frequency / scaled_minimum_speed
        lower = max(physical_lower - taper_width, range_step * 1.0e-3)
        trial_upper = physical_upper + taper_width
        range_step = min(
            range_step, (trial_upper - lower) / (200 - 1)
        )
        count = int((trial_upper - lower) / range_step) + 1
        upper = lower + (count - 1) * range_step
        taper_start = (
            int(
                (physical_upper - lower)
                / (upper - lower)
                * (count - 1)
                + 1
            )
            - 1
        )

    if count < 2 or not upper > lower:
        raise ValueError("OAST integration grid is invalid")
    real_wavenumbers = np.linspace(lower, upper, count)
    taper = np.ones(count, dtype=np.float64)
    if taper_start < count - 1:
        offsets = np.arange(1, count - taper_start, dtype=np.float64)
        denominator = count - taper_start
        taper[taper_start + 1 :] = (
            0.5
            * (1.0 + np.cos(offsets * np.pi / denominator))
        ) ** 4
    source_layer = _oast_source_layer(environment)
    offdb = (
        60.0
        * source_layer.compressional_speed
        * (1.0 / (2.0 * np.pi * frequency / upper)
           - 1.0 / (2.0 * np.pi * frequency / lower))
        / count
        if "J" in environment.model_options
        else 0.0
    )
    contour_offset = (
        frequency
        * offdb
        / (8.68588964 * source_layer.compressional_speed)
    )
    if environment.contour_offset_per_m is not None:
        value = environment.contour_offset_per_m
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("OAST explicit contour offset must be finite and positive")
        contour_offset = float(value)
    return real_wavenumbers, taper, contour_offset


def oast_wavenumber_axes(
    environment: OastEnvironment,
) -> npt.NDArray[np.float64]:
    """Return OAST's integration-wavenumber axis for every frequency.

    OAST chooses ``WK0`` and ``DLWVNO`` separately at every frequency.  The
    response array always has a common sample *count* for an explicit ``NX``
    request, but its physical horizontal-wavenumber coordinates are not in
    general shared across frequencies.  Keep that distinction visible to
    callers serializing an OAST ``w`` response.
    """

    if environment.output_domain != "wavenumber_depth":
        raise ValueError(
            "OAST wavenumber axes require output_domain='wavenumber_depth'"
        )
    axes = [
        _oast_spectral_grid(environment, float(frequency))[0]
        for frequency in environment.frequencies
    ]
    try:
        return np.stack(axes, axis=0)
    except ValueError as error:
        raise ValueError(
            "OAST wavenumber frequencies use unequal integration sample counts"
        ) from error


def _oast_tilt_offsets(
    environment: OastEnvironment,
) -> npt.NDArray[np.float64]:
    """Return the horizontal array displacement for each receiver depth."""

    if (
        "t" not in environment.model_options.lower().split()
        or environment.array_tilt == 0.0
    ):
        return np.zeros(environment.receiver_depths.size, dtype=np.float64)
    return np.linspace(
        0.0,
        environment.array_tilt,
        environment.receiver_depths.size,
        dtype=np.float64,
    )


def _oast_tilted_ranges(
    environment: OastEnvironment,
) -> npt.NDArray[np.float64]:
    """Return every range sampled by a tilted receiver array.

    Each receiver-depth element has its own horizontal displacement.  The
    integration grid covers their Cartesian product with the requested
    reference ranges, rather than only the final array endpoint.
    """

    return (
        environment.receiver_ranges[None, :]
        + _oast_tilt_offsets(environment)[:, None]
    ).reshape(-1)


def _oast_incoherent_sample_windows(
    environment: OastEnvironment,
    frequency: float,
) -> tuple[
    float,
    tuple[npt.NDArray[np.int64], ...],
    tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        float,
    ],
]:
    """Return OAST's one-based FFT windows for John's ``i`` average.

    ``oast11.f`` uses ``DLRAN=2*pi/(NWVNO*DLWVNO)`` and integer truncation
    for both the target index and the 0.116-range half-window.  The returned
    indices retain its one-based convention so they also map directly to the
    physical sample ranges ``index * DLRAN``.
    """

    spectral_grid = _oast_spectral_grid(environment, frequency)
    real_wavenumbers = spectral_grid[0]
    delta_wavenumber = float(real_wavenumbers[1] - real_wavenumbers[0])
    range_step = 2.0 * np.pi / (
        real_wavenumbers.size * delta_wavenumber
    )
    windows: list[npt.NDArray[np.int64]] = []
    for receiver_range in environment.receiver_ranges:
        if receiver_range <= 0.0:
            raise ValueError("OAST incoherent averaging requires positive ranges")
        center = int((float(receiver_range) - 0.1) / range_step)
        half_width = int(float(receiver_range) * 0.116 / range_step)
        lower = max(1, center - half_width)
        upper = min(real_wavenumbers.size, center + half_width)
        if lower > upper:
            raise ValueError(
                "OAST incoherent averaging range exceeds the FFT range grid"
            )
        windows.append(np.arange(lower, upper + 1, dtype=np.int64))
    return range_step, tuple(windows), spectral_grid


def _oast_incoherent_range_average(
    environment: OastEnvironment,
    frequency: float,
    component: str,
) -> npt.NDArray[np.complex128]:
    """Evaluate and average the FFT-range field exactly as ``oast11.f``."""

    range_step, windows, spectral_grid = _oast_incoherent_sample_windows(
        environment, frequency
    )
    sample_indices = np.unique(np.concatenate(windows))
    local = deepcopy(environment)
    local.model_options = local.model_options.replace("i", "")
    local.receiver_ranges = sample_indices.astype(np.float64) * range_step
    sampled = oast_acoustic_field(
        local,
        frequency,
        component=component,
        _spectral_grid=spectral_grid,
    )
    positions = {
        int(sample_index): offset
        for offset, sample_index in enumerate(sample_indices)
    }
    averaged = np.empty(
        (environment.receiver_depths.size, len(windows)),
        dtype=np.complex128,
    )
    for range_index, window in enumerate(windows):
        offsets = np.asarray(
            [positions[int(sample_index)] for sample_index in window],
            dtype=np.int64,
        )
        averaged[:, range_index] = np.mean(
            np.abs(sampled[:, offsets]), axis=1
        )
    return averaged


class _OastStreamingRoots:
    """Recompute one layer's roots; retain no layer-by-wavenumber table."""

    def __init__(self, layers, horizontal, frequency):
        self.layers = layers
        self.horizontal_squared = horizontal**2
        self.frequency = frequency

    def __len__(self):
        return len(self.layers)

    def __getitem__(self, index):
        return np.sqrt(
            self.horizontal_squared
            - _oast_acoustic_wavenumber(self.layers[index], self.frequency) ** 2
        )


def oast_acoustic_field(
    environment: OastEnvironment,
    frequency: float,
    component: str = "N",
    *,
    _spectral_grid: tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        float,
    ]
    | None = None,
) -> npt.NDArray[np.complex128]:
    """Synthesize one cylindrical fluid OAST sensor component.

    This is the scalar-fluid branch of OASES: it constructs the exact
    depth-domain Green function on the complex horizontal-wavenumber contour
    and applies the same outgoing-wave Hankel asymptote and trapezoidal
    integration used by ``INTGRN_PG``. ``N``, ``V`` and ``H`` select normal
    stress, vertical velocity and radial horizontal velocity respectively.
    """

    component = component.upper()
    if component not in {"N", "V", "H"}:
        raise ValueError(f"unsupported OAST sensor component {component!r}")
    acoustic, _, _ = _oast_validate_acoustic_layers(environment)
    if environment.vertical_root_storage not in {"cached", "streamed"}:
        raise ValueError("OAST vertical_root_storage must be cached or streamed")
    stream_supported = (
        component == "N"
        and environment.layers[0].density == 0
        and all(layer.shear_speed == 0 for layer in acoustic)
        and acoustic[0].top_depth <= environment.source_depth < acoustic[-1].top_depth
        and np.all(
            (environment.receiver_depths >= acoustic[0].top_depth)
            & (environment.receiver_depths < acoustic[-1].top_depth)
        )
    )
    if environment.vertical_root_storage == "streamed" and not stream_supported:
        raise ValueError("Streamed vertical roots require interior fluid pressure with a vacuum top")
    if not isinstance(environment.reuse_depth_states, bool):
        raise ValueError("reuse_depth_states must be bool")
    if environment.reuse_depth_states and not stream_supported:
        raise ValueError("Depth-state reuse requires interior fluid pressure with a vacuum top")
    if environment.depth_kernel not in {"numpy", "numba"}:
        raise ValueError("depth_kernel must be numpy or numba")
    if environment.depth_kernel == "numba" and (
        not environment.reuse_depth_states or environment.vertical_root_storage != "streamed"
    ):
        raise ValueError("Compiled depth kernel requires reuse_depth_states and streamed vertical roots")
    if environment.radial_transform not in {"asymptotic", "bessel"}:
        raise ValueError("Unknown OAST radial transform")
    bessel_transform = environment.radial_transform == "bessel"
    if bessel_transform and (
        component != "N"
        or "P" in environment.model_options
        or environment.layers[0].density != 0
        or any(layer.shear_speed != 0 for layer in acoustic)
        or not acoustic[0].top_depth <= environment.source_depth < acoustic[-1].top_depth
        or not np.all(
            (environment.receiver_depths >= acoustic[0].top_depth)
            & (environment.receiver_depths < acoustic[-1].top_depth)
        )
    ):
        raise ValueError("OAST Bessel transform currently requires interior pressure in a vacuum-top isovelocity fluid stack")
    real_wavenumbers, taper, contour_offset = (
        _oast_spectral_grid(environment, frequency)
        if _spectral_grid is None
        else _spectral_grid
    )
    top_solid_source = (
        environment.layers[0].shear_speed > 0.0
        and environment.source_depth <= environment.layers[1].top_depth
    )
    if top_solid_source:
        kernels = _oast_top_solid_source_kernels(
            environment, frequency, real_wavenumbers, contour_offset
        )
        source_layer = environment.layers[0]
        plane_geometry = "P" in environment.model_options
        response = np.empty(
            (
                environment.receiver_depths.size,
                environment.receiver_ranges.size,
            ),
            dtype=np.complex128,
        )
        tilt_offsets = _oast_tilt_offsets(environment)
        horizontal = real_wavenumbers.astype(np.complex128) + 1j * contour_offset
        for depth_index in range(environment.receiver_depths.size):
            integrand = kernels[component][depth_index] * taper
            if not plane_geometry:
                integrand = integrand * np.sqrt(horizontal)
            for range_index, receiver_range in enumerate(environment.receiver_ranges):
                coordinate = float(receiver_range) + tilt_offsets[depth_index]
                distance = coordinate if plane_geometry else abs(coordinate)
                if not plane_geometry and distance == 0.0:
                    raise ValueError("OAST tilted receiver range must remain nonzero")
                if plane_geometry:
                    phase = np.exp(-1j * real_wavenumbers * distance)
                    scale = np.sqrt(frequency / source_layer.compressional_speed)
                else:
                    phase = np.exp(1j * (np.pi / 4.0 - real_wavenumbers * distance))
                    scale = np.sqrt(2.0 / np.pi) * 0.5 / np.sqrt(distance)
                response[depth_index, range_index] = (
                    np.trapezoid(integrand * phase, real_wavenumbers)
                    * np.exp(contour_offset * distance)
                    * scale
                )
        return response
    first_elastic = next(
        (
            index
            for index, layer in enumerate(environment.layers[1:], start=1)
            if layer.shear_speed > 0.0
        ),
        None,
    )
    source_layer = _oast_source_layer(environment)
    source_in_block_layer = (
        source_layer.shear_speed > 0.0
        and source_layer is not environment.layers[-1]
        and environment.source_depth > environment.layers[1].top_depth
    )
    if source_in_block_layer:
        kernels = _oast_finite_solid_source_kernels(
            environment, frequency, real_wavenumbers, contour_offset
        )
        plane_geometry = "P" in environment.model_options
        response = np.empty(
            (
                environment.receiver_depths.size,
                environment.receiver_ranges.size,
            ),
            dtype=np.complex128,
        )
        tilt_offsets = _oast_tilt_offsets(environment)
        horizontal = real_wavenumbers.astype(np.complex128) + 1j * contour_offset
        for depth_index in range(environment.receiver_depths.size):
            integrand = kernels[component][depth_index] * taper
            if not plane_geometry:
                integrand = integrand * np.sqrt(horizontal)
            for range_index, receiver_range in enumerate(environment.receiver_ranges):
                coordinate = float(receiver_range) + tilt_offsets[depth_index]
                distance = coordinate if plane_geometry else abs(coordinate)
                if not plane_geometry and distance == 0.0:
                    raise ValueError("OAST tilted receiver range must remain nonzero")
                if plane_geometry:
                    phase = np.exp(-1j * real_wavenumbers * distance)
                    scale = np.sqrt(frequency / source_layer.compressional_speed)
                else:
                    phase = np.exp(1j * (np.pi / 4.0 - real_wavenumbers * distance))
                    scale = np.sqrt(2.0 / np.pi) * 0.5 / np.sqrt(distance)
                response[depth_index, range_index] = (
                    np.trapezoid(integrand * phase, real_wavenumbers)
                    * np.exp(contour_offset * distance)
                    * scale
                )
        return response
    source_in_final_solid = (
        first_elastic is not None
        and source_layer is environment.layers[-1]
        and source_layer.shear_speed > 0.0
    )
    if source_in_final_solid:
        simple_halfspace = (
            first_elastic == len(environment.layers) - 1
            and environment.layers[0].shear_speed <= 0.0
        )
        kernels = (
            _oast_elastic_halfspace_kernels(
                environment, frequency, real_wavenumbers, contour_offset
            )
            if simple_halfspace
            else _oast_finite_solid_source_kernels(
                environment, frequency, real_wavenumbers, contour_offset
            )
        )
        source_layer = environment.layers[first_elastic]
        plane_geometry = "P" in environment.model_options
        response = np.empty(
            (
                environment.receiver_depths.size,
                environment.receiver_ranges.size,
            ),
            dtype=np.complex128,
        )
        tilt_offsets = _oast_tilt_offsets(environment)
        horizontal = (
            real_wavenumbers.astype(np.complex128) + 1j * contour_offset
        )
        for depth_index in range(environment.receiver_depths.size):
            integrand = kernels[component][depth_index] * taper
            if not plane_geometry:
                integrand = integrand * np.sqrt(horizontal)
            for range_index, receiver_range in enumerate(
                environment.receiver_ranges
            ):
                coordinate = float(receiver_range) + tilt_offsets[depth_index]
                distance = coordinate if plane_geometry else abs(coordinate)
                if not plane_geometry and distance == 0.0:
                    raise ValueError(
                        "OAST tilted receiver range must remain nonzero"
                    )
                if plane_geometry:
                    phase = np.exp(-1j * real_wavenumbers * distance)
                    scale = np.sqrt(
                        frequency / source_layer.compressional_speed
                    )
                else:
                    phase = np.exp(
                        1j * (np.pi / 4.0 - real_wavenumbers * distance)
                    )
                    scale = np.sqrt(2.0 / np.pi) * 0.5 / np.sqrt(distance)
                response[depth_index, range_index] = (
                    np.trapezoid(integrand * phase, real_wavenumbers)
                    * np.exp(contour_offset * distance)
                    * scale
                )
        return response
    horizontal = (
        real_wavenumbers.astype(np.complex128) + 1j * contour_offset
    )
    if bessel_transform:
        endpoint = complex(real_wavenumbers[0], contour_offset)
        argument = abs(endpoint) * float(np.max(abs(_oast_tilted_ranges(environment))))
        connector_count = max(16, int(np.ceil(argument / 2)) + 16)
        if connector_count > 4096:
            raise ValueError("OAST low-k connector exceeds resource budget; increase maximum phase speed")
        nodes, weights = roots_legendre(connector_count)
        connector = endpoint * (nodes + 1) / 2
        connector_weights = endpoint * weights / 2
        horizontal = np.concatenate((horizontal, connector))
    alphas = (
        _OastStreamingRoots(acoustic, horizontal, frequency)
        if environment.vertical_root_storage == "streamed"
        else [
            np.sqrt(
                horizontal**2
                - _oast_acoustic_wavenumber(layer, frequency) ** 2
            )
            for layer in acoustic
        ]
    )
    top_layer = _oast_top_fluid(environment)
    top_alpha = (
        np.sqrt(
            horizontal**2
            - _oast_acoustic_wavenumber(top_layer, frequency) ** 2
        )
        if top_layer is not None
        else None
    )
    first_elastic = next(
        (
            index
            for index, layer in enumerate(environment.layers[1:], start=1)
            if layer.shear_speed > 0.0
        ),
        None,
    )
    bottom_flux = None
    if first_elastic is not None:
        bottom_flux = _oast_elastic_bottom_flux(
            environment.layers[first_elastic:],
            frequency,
            horizontal,
        )
    scaled_fluid = (
        environment.layers[0].density == 0
        and first_elastic is None
        and all(layer.shear_speed == 0 for layer in acoustic)
        and acoustic[0].top_depth <= environment.source_depth < acoustic[-1].top_depth
        and np.all(
            (environment.receiver_depths >= acoustic[0].top_depth)
            & (environment.receiver_depths < acoustic[-1].top_depth)
        )
    )
    if scaled_fluid:
        upper_states = lower_states = None
        if environment.reuse_depth_states:
            upper_depths = [
                environment.source_depth,
                *environment.receiver_depths[environment.receiver_depths <= environment.source_depth],
            ]
            lower_depths = [
                environment.source_depth,
                *environment.receiver_depths[environment.receiver_depths > environment.source_depth],
            ]
            state_count = len(set(upper_depths)) + len(set(lower_depths))
            budget = environment.max_depth_state_cache_mib
            if isinstance(budget, bool) or not np.isfinite(budget) or budget <= 0:
                raise ValueError("max_depth_state_cache_mib must be finite and positive")
            if state_count * len(horizontal) * 40 > budget * 1024**2:
                raise MemoryError("OAST depth-state cache exceeds max_depth_state_cache_mib")
            if environment.depth_kernel == "numba":
                from .oast_depth import compiled_depth_states

                upper_states = compiled_depth_states(
                    acoustic, horizontal, frequency, upper_depths, threads=environment.depth_kernel_threads
                )
                lower_states = compiled_depth_states(
                    acoustic, horizontal, frequency, lower_depths, True, threads=environment.depth_kernel_threads
                )
            else:
                upper_states = _oast_scaled_fluid_depth_states(acoustic, alphas, upper_depths)
                lower_states = _oast_scaled_fluid_depth_states(acoustic, alphas, lower_depths, True)
            up_p, up_f, up_log = upper_states[float(environment.source_depth)]
            lo_p, lo_f, lo_log = lower_states[float(environment.source_depth)]
        else:
            up_p, up_f, up_log = _oast_scaled_fluid_state(acoustic, alphas, environment.source_depth)
            lo_p, lo_f, lo_log = _oast_scaled_fluid_state(acoustic, alphas, environment.source_depth, True)
        source_upper = (up_p, up_f)
        source_lower = (lo_p, lo_f)
    else:
        source_upper = _oast_state_from_surface(
            acoustic,
            alphas,
            horizontal,
            frequency,
            environment.source_depth,
            top_layer,
            top_alpha,
        )
        source_lower = _oast_state_from_bottom(
            acoustic,
            alphas,
            horizontal,
            frequency,
            environment.source_depth,
            top_layer,
            top_alpha,
            bottom_flux,
        )
    wronskian = (
        source_upper[0] * source_lower[1]
        - source_upper[1] * source_lower[0]
    )
    source_layer = _oast_source_layer_at_depth(
        acoustic, environment.source_depth, top_layer
    )
    source_density = source_layer.density
    elastic_stack = first_elastic is not None
    elastic_interface = (
        float(environment.layers[first_elastic].top_depth)
        if elastic_stack
        else None
    )
    elastic_boundary_state = None
    elastic_boundary_factor = None
    if (
        elastic_stack
        and environment.source_depth <= float(elastic_interface)
    ):
        elastic_boundary_state = _oast_state_from_bottom(
            acoustic,
            alphas,
            horizontal,
            frequency,
            float(elastic_interface),
            top_layer,
            top_alpha,
            bottom_flux,
        )
        elastic_boundary_factor = (
            # The scalar fluid Green function is normalized to its pressure
            # kernel.  OASES' P--SV RHS uses the opposite interface normal
            # and twice that state convention (``LIQLAY``/``SOLLAY``).
            -4.0 * source_upper[0] / (source_density * wronskian)
        )
    plane_geometry = "P" in environment.model_options
    response = np.empty(
        (
            environment.receiver_depths.size,
            environment.receiver_ranges.size,
        ),
        dtype=np.complex128,
    )
    tilt_offsets = _oast_tilt_offsets(environment)
    bessel_greens = []
    for depth_index, receiver_depth in enumerate(
        environment.receiver_depths
    ):
        elastic_receiver = (
            elastic_stack
            and receiver_depth >= float(elastic_interface)
            and environment.source_depth <= float(elastic_interface)
        )
        if elastic_receiver:
            if elastic_boundary_state is None or elastic_boundary_factor is None:
                raise RuntimeError("OAST elastic boundary state is missing")
            elastic_layers = environment.layers[first_elastic:]
            solid = _oast_layer_at_depth(
                elastic_layers, float(receiver_depth)
            )
            pressure_boundary = (
                elastic_boundary_factor * elastic_boundary_state[0]
            )
            flux_boundary = elastic_boundary_factor * elastic_boundary_state[1]
            normal_traction = (
                acoustic[-2].density
                * (2.0 * np.pi * frequency) ** 2
                * pressure_boundary
            )
            vertical_displacement = -acoustic[-2].density * flux_boundary
            states = np.empty((4, horizontal.size), dtype=np.complex128)
            for horizontal_index, horizontal_value in enumerate(horizontal):
                states[:, horizontal_index] = _oast_elastic_stack_receiver_state(
                    elastic_layers,
                    frequency,
                    complex(horizontal_value),
                    vertical_displacement[horizontal_index],
                    normal_traction[horizontal_index],
                    float(receiver_depth),
                    pinitial_convention=True,
                )
            if component == "N":
                depth_green = -states[2] / (
                    (2.0 * np.pi * frequency) ** 2 * solid.density
                )
            elif component == "V":
                depth_green = -1.5j * states[0] / solid.density
            else:
                depth_green = 1.5 * states[1] / solid.density
        elif receiver_depth <= environment.source_depth:
            if scaled_fluid:
                p, f, receiver_log = (
                    upper_states[float(receiver_depth)]
                    if environment.reuse_depth_states
                    else _oast_scaled_fluid_state(acoustic, alphas, float(receiver_depth))
                )
                factor = np.exp(receiver_log - up_log)
                receiver_state = (p * factor, f * factor)
            else:
                receiver_state = _oast_state_from_surface(
                    acoustic,
                    alphas,
                    horizontal,
                    frequency,
                    float(receiver_depth),
                    top_layer,
                    top_alpha,
                )
            pressure_green = (
                2.0
                * receiver_state[0]
                * source_lower[0]
                / (source_density * wronskian)
            )
            flux_green = (
                2.0
                * receiver_state[1]
                * source_lower[0]
                / (source_density * wronskian)
            )
        else:
            if scaled_fluid:
                p, f, receiver_log = (
                    lower_states[float(receiver_depth)]
                    if environment.reuse_depth_states
                    else _oast_scaled_fluid_state(acoustic, alphas, float(receiver_depth), True)
                )
                factor = np.exp(receiver_log - lo_log)
                receiver_state = (p * factor, f * factor)
            else:
                receiver_state = _oast_state_from_bottom(
                    acoustic,
                    alphas,
                    horizontal,
                    frequency,
                    float(receiver_depth),
                    top_layer,
                    top_alpha,
                    bottom_flux,
                )
            pressure_green = (
                2.0
                * source_upper[0]
                * receiver_state[0]
                / (source_density * wronskian)
            )
            flux_green = (
                2.0
                * source_upper[0]
                * receiver_state[1]
                / (source_density * wronskian)
            )
        if not elastic_receiver:
            receiver_density = _oast_layer_at_depth(
                acoustic, float(receiver_depth), top_layer
            ).density
            if component == "N":
                depth_green = pressure_green
            elif component == "V":
                # OAST normalizes particle velocity by the 1.5 MRayl
                # reference impedance while input density is in g/cm^3.
                depth_green = -1.5j * flux_green
            else:
                depth_green = (
                    -1.5
                    * horizontal
                    * pressure_green
                    / receiver_density
                )
        if bessel_transform:
            bessel_greens.append(depth_green)
            continue
        integrand = depth_green * taper
        if not plane_geometry:
            integrand = integrand * np.sqrt(horizontal)
        for range_index, receiver_range in enumerate(
            environment.receiver_ranges
        ):
            coordinate = (
                float(receiver_range) + tilt_offsets[depth_index]
            )
            distance = coordinate if plane_geometry else abs(coordinate)
            if not plane_geometry and distance == 0.0:
                raise ValueError(
                    "OAST tilted receiver range must remain nonzero"
                )
            if plane_geometry:
                phase = np.exp(-1j * real_wavenumbers * distance)
                scale = np.sqrt(
                    frequency / source_layer.compressional_speed
                )
            else:
                phase = np.exp(
                    1j
                    * (
                        np.pi / 4.0
                        - real_wavenumbers * distance
                    )
                )
                scale = (
                    np.sqrt(2.0 / np.pi)
                    * 0.5
                    / np.sqrt(distance)
                )
            compensation = np.exp(contour_offset * distance)
            response[depth_index, range_index] = (
                np.trapezoid(integrand * phase, real_wavenumbers)
                * compensation
                * scale
            )
    if bessel_transform:
        n = len(real_wavenumbers)
        greens = np.asarray(bessel_greens)
        for range_index, coordinate in enumerate(environment.receiver_ranges):
            if np.all(tilt_offsets == 0):
                distance = abs(float(coordinate))
                if distance == 0:
                    raise ValueError("OAST Bessel receiver range must be nonzero")
                radial = horizontal * jv(0, horizontal * distance)
                values = greens * radial
                response[:, range_index] = (
                    np.trapezoid(values[:, :n] * taper, real_wavenumbers, axis=1)
                    + np.sum(values[:, n:] * connector_weights, axis=1)
                )
            else:
                for depth_index, offset in enumerate(tilt_offsets):
                    distance = abs(float(coordinate) + offset)
                    if distance == 0:
                        raise ValueError("OAST Bessel receiver range must be nonzero")
                    values = greens[depth_index] * horizontal * jv(0, horizontal * distance)
                    response[depth_index, range_index] = (
                        np.trapezoid(values[:n] * taper, real_wavenumbers)
                        + np.sum(values[n:] * connector_weights)
                    )
    if not np.isfinite(response).all():
        raise FloatingPointError("OAST pressure is non-finite; check spectral controls and depth propagation", frequency)
    return response


def oast_wavenumber_field(
    environment: OastEnvironment,
    frequency: float,
    component: str = "N",
) -> npt.NDArray[np.complex128]:
    """Return OAST's tapered depth--wavenumber response.

    ``oast11.f`` keeps ``wavenoint`` rather than applying its range-domain
    Hankel transform when global option ``w`` selects ``iopt(1)=1``.  The
    legacy range block is then only an input-format placeholder and NX is the
    requested wavenumber count.  This routine exposes that actual forward
    quantity in the canonical ``(depth, wavenumber)`` plane.

    The returned samples are the same tapered spectral kernels used by
    :func:`oast_acoustic_field` before its cylindrical Hankel transform.
    This includes the local P--SV block kernels used for solid sources and
    receivers; the distinction is therefore output geometry, not a separate
    approximate elastic model.
    """

    component = component.upper()
    if component not in {"N", "V", "H"}:
        raise ValueError(f"unsupported OAST sensor component {component!r}")
    if environment.output_domain != "wavenumber_depth":
        raise ValueError("OAST wavenumber field requires output_domain='wavenumber_depth'")
    acoustic, _, _ = _oast_validate_acoustic_layers(environment)
    real_wavenumbers, taper, contour_offset = _oast_spectral_grid(
        environment, frequency
    )
    horizontal = real_wavenumbers.astype(np.complex128) + 1j * contour_offset
    top_solid_source = (
        environment.layers[0].shear_speed > 0.0
        and environment.source_depth <= environment.layers[1].top_depth
    )
    if top_solid_source:
        kernels = _oast_top_solid_source_kernels(
            environment, frequency, real_wavenumbers, contour_offset
        )
        return kernels[component] * taper
    first_elastic = next(
        (
            index
            for index, layer in enumerate(environment.layers[1:], start=1)
            if layer.shear_speed > 0.0
        ),
        None,
    )
    source_layer = _oast_source_layer(environment)
    source_in_block_layer = (
        source_layer.shear_speed > 0.0
        and source_layer is not environment.layers[-1]
        and environment.source_depth > environment.layers[1].top_depth
    )
    if source_in_block_layer:
        kernels = _oast_finite_solid_source_kernels(
            environment, frequency, real_wavenumbers, contour_offset
        )
        return kernels[component] * taper
    source_in_final_solid = (
        first_elastic is not None
        and source_layer is environment.layers[-1]
        and source_layer.shear_speed > 0.0
    )
    if source_in_final_solid:
        simple_halfspace = (
            first_elastic == len(environment.layers) - 1
            and environment.layers[0].shear_speed <= 0.0
        )
        kernels = (
            _oast_elastic_halfspace_kernels(
                environment, frequency, real_wavenumbers, contour_offset
            )
            if simple_halfspace
            else _oast_finite_solid_source_kernels(
                environment, frequency, real_wavenumbers, contour_offset
            )
        )
        return kernels[component] * taper

    alphas = [
        np.sqrt(
            horizontal**2 - _oast_acoustic_wavenumber(layer, frequency) ** 2
        )
        for layer in acoustic
    ]
    top_layer = _oast_top_fluid(environment)
    top_alpha = (
        np.sqrt(
            horizontal**2
            - _oast_acoustic_wavenumber(top_layer, frequency) ** 2
        )
        if top_layer is not None
        else None
    )
    source_upper = _oast_state_from_surface(
        acoustic,
        alphas,
        horizontal,
        frequency,
        environment.source_depth,
        top_layer,
        top_alpha,
    )
    bottom_flux = None
    if first_elastic is not None:
        bottom_flux = _oast_elastic_bottom_flux(
            environment.layers[first_elastic:], frequency, horizontal
        )
    source_lower = _oast_state_from_bottom(
        acoustic,
        alphas,
        horizontal,
        frequency,
        environment.source_depth,
        top_layer,
        top_alpha,
        bottom_flux,
    )
    wronskian = (
        source_upper[0] * source_lower[1]
        - source_upper[1] * source_lower[0]
    )
    source_density = _oast_source_layer_at_depth(
        acoustic, environment.source_depth, top_layer
    ).density
    elastic_stack = first_elastic is not None
    elastic_interface = (
        float(environment.layers[first_elastic].top_depth)
        if elastic_stack
        else None
    )
    elastic_boundary_state = None
    elastic_boundary_factor = None
    if (
        elastic_stack
        and environment.source_depth <= float(elastic_interface)
    ):
        elastic_boundary_state = _oast_state_from_bottom(
            acoustic,
            alphas,
            horizontal,
            frequency,
            float(elastic_interface),
            top_layer,
            top_alpha,
            bottom_flux,
        )
        elastic_boundary_factor = (
            -4.0 * source_upper[0] / (source_density * wronskian)
        )
    response = np.empty(
        (environment.receiver_depths.size, real_wavenumbers.size),
        dtype=np.complex128,
    )
    for depth_index, receiver_depth in enumerate(environment.receiver_depths):
        elastic_receiver = (
            elastic_stack
            and receiver_depth >= float(elastic_interface)
            and environment.source_depth <= float(elastic_interface)
        )
        if elastic_receiver:
            if elastic_boundary_state is None or elastic_boundary_factor is None:
                raise RuntimeError("OAST elastic boundary state is missing")
            elastic_layers = environment.layers[first_elastic:]
            solid = _oast_layer_at_depth(
                elastic_layers, float(receiver_depth)
            )
            pressure_boundary = elastic_boundary_factor * elastic_boundary_state[0]
            flux_boundary = elastic_boundary_factor * elastic_boundary_state[1]
            normal_traction = (
                acoustic[-2].density
                * (2.0 * np.pi * frequency) ** 2
                * pressure_boundary
            )
            vertical_displacement = -acoustic[-2].density * flux_boundary
            states = np.empty((4, horizontal.size), dtype=np.complex128)
            for horizontal_index, horizontal_value in enumerate(horizontal):
                states[:, horizontal_index] = _oast_elastic_stack_receiver_state(
                    elastic_layers,
                    frequency,
                    complex(horizontal_value),
                    vertical_displacement[horizontal_index],
                    normal_traction[horizontal_index],
                    float(receiver_depth),
                    pinitial_convention=True,
                )
            if component == "N":
                depth_green = -states[2] / (
                    (2.0 * np.pi * frequency) ** 2 * solid.density
                )
            elif component == "V":
                depth_green = -1.5j * states[0] / solid.density
            else:
                depth_green = 1.5 * states[1] / solid.density
        elif receiver_depth <= environment.source_depth:
            receiver_state = _oast_state_from_surface(
                acoustic,
                alphas,
                horizontal,
                frequency,
                float(receiver_depth),
                top_layer,
                top_alpha,
            )
            pressure_green = (
                2.0
                * receiver_state[0]
                * source_lower[0]
                / (source_density * wronskian)
            )
            flux_green = (
                2.0
                * receiver_state[1]
                * source_lower[0]
                / (source_density * wronskian)
            )
        else:
            receiver_state = _oast_state_from_bottom(
                acoustic,
                alphas,
                horizontal,
                frequency,
                float(receiver_depth),
                top_layer,
                top_alpha,
                bottom_flux,
            )
            pressure_green = (
                2.0
                * source_upper[0]
                * receiver_state[0]
                / (source_density * wronskian)
            )
            flux_green = (
                2.0
                * source_upper[0]
                * receiver_state[1]
                / (source_density * wronskian)
            )
        if not elastic_receiver:
            if component == "N":
                depth_green = pressure_green
            elif component == "V":
                depth_green = -1.5j * flux_green
            else:
                receiver_density = _oast_layer_at_depth(
                    acoustic, float(receiver_depth), top_layer
                ).density
                depth_green = (
                    -1.5 * horizontal * pressure_green / receiver_density
                )
        response[depth_index] = depth_green * taper
    return response


def _oast_top_solid_source_depth_spectral_derivative(
    environment: OastEnvironment,
    frequency: float,
    component: str,
) -> npt.NDArray[np.complex128] | None:
    """Differentiate a top-solid OASES source by its physical depth.

    For this geometry the finite block system has a source-independent
    coefficient matrix.  The exact tangent is therefore obtained by solving
    that same matrix against the differentiated P/S source RHS; receiver
    reconstruction is linear in the differentiated amplitudes.  The direct
    same-solid Green term is also differentiated on its selected one-sided
    branch, including the positive one-sided convention selected by
    ``KERNELgrad`` for a co-located receiver.
    """

    if (
        environment.layers[0].shear_speed <= 0.0
        or len(environment.layers) < 2
        or environment.source_depth > environment.layers[1].top_depth
    ):
        return None
    real_wavenumbers, _, contour_offset = _oast_spectral_grid(environment, frequency)
    return _oast_top_solid_source_kernels(
        environment,
        frequency,
        real_wavenumbers,
        contour_offset,
        source_depth_derivative=True,
    )[component]


def _oast_source_depth_spectral_derivative(
    environment: OastEnvironment,
    frequency: float,
    component: str,
) -> npt.NDArray[np.complex128] | None:
    """Dispatch the ported source-depth tangent by source material."""

    # ``SOURCE`` assigns an exact interface to its upper layer.  The scalar
    # fluid and finite P/S source tangents below retain that same one-sided
    # ownership; a caller that needs a cross-interface numerical slope still
    # receives the normal finite-difference fallback outside this method.

    top_solid = (
        len(environment.layers) >= 2
        and environment.layers[0].shear_speed > 0.0
        and environment.source_depth <= environment.layers[1].top_depth
    )
    if top_solid:
        return _oast_top_solid_source_depth_spectral_derivative(
            environment, frequency, component
        )
    if len(environment.layers) > 1:
        try:
            source = _oast_source_layer_at_depth(
                environment.layers[1:], environment.source_depth
            )
        except ValueError:
            source = None
        if (
            source is not None
            and source.shear_speed > 0.0
        ):
            first_elastic = next(
                (
                    index
                    for index, layer in enumerate(environment.layers[1:], start=1)
                    if layer.shear_speed > 0.0
                ),
                None,
            )
            simple_final_halfspace = (
                source is environment.layers[-1]
                and first_elastic == len(environment.layers) - 1
                and environment.layers[0].shear_speed <= 0.0
            )
            if simple_final_halfspace:
                real_wavenumbers, _, contour_offset = _oast_spectral_grid(
                    environment, frequency
                )
                return _oast_elastic_halfspace_kernels(
                    environment,
                    frequency,
                    real_wavenumbers,
                    contour_offset,
                    source_depth_derivative=True,
                )[component]
            real_wavenumbers, _, contour_offset = _oast_spectral_grid(
                environment, frequency
            )
            return _oast_finite_solid_source_kernels(
                environment,
                frequency,
                real_wavenumbers,
                contour_offset,
                source_depth_derivative=True,
            )[component]
    return _oast_acoustic_source_depth_spectral_derivative(
        environment, frequency, component
    )


def _oast_acoustic_source_depth_spectral_derivative(
    environment: OastEnvironment,
    frequency: float,
    component: str,
) -> npt.NDArray[np.complex128] | None:
    """Differentiate the fluid OAST spectral Green function by source depth.

    This is the scalar counterpart of OASTG's source-layer contribution in
    ``gradoas`` and ``kernelgradrec``. For fluid layers, including OASES
    ``AIRLAY`` velocity gradients, the state vector is ``[p, p'/rho]`` and
    its local depth derivative follows directly from the acoustic system.
    P--SV source layers retain the numerical column until their complete
    OASES derivative blocks are ported. For a fluid source, a lower elastic
    stack supplies the unchanged impedance load and its linear receiver-state
    continuation, so a solid receiver does not by itself force this source
    column back to finite differences.
    """

    acoustic, _, _ = _oast_validate_acoustic_layers(environment)
    top_layer = _oast_top_fluid(environment)
    first_elastic = next(
        (
            index
            for index, layer in enumerate(environment.layers[1:], start=1)
            if layer.shear_speed > 0.0
        ),
        None,
    )
    if first_elastic is not None:
        elastic_interface = float(environment.layers[first_elastic].top_depth)
        if environment.source_depth > elastic_interface:
            return None
    surface = float(acoustic[0].top_depth)
    if environment.source_depth <= surface:
        return None
    source_layer = _oast_source_layer_at_depth(
        acoustic, environment.source_depth, top_layer
    )
    source_index = next(
        (index for index, layer in enumerate(acoustic) if layer is source_layer),
        None,
    )
    if source_index is None or source_layer.shear_speed > 0.0:
        return None

    real_wavenumbers, taper, contour_offset = _oast_spectral_grid(
        environment, frequency
    )
    horizontal = real_wavenumbers.astype(np.complex128) + 1j * contour_offset
    alphas = [
        np.sqrt(
            horizontal**2 - _oast_acoustic_wavenumber(layer, frequency) ** 2
        )
        for layer in acoustic
    ]
    bottom_flux: npt.NDArray[np.complex128] | None = None
    if first_elastic is not None:
        bottom_flux = _oast_elastic_bottom_flux(
            environment.layers[first_elastic:], frequency, horizontal
        )
    top_alpha = (
        np.sqrt(
            horizontal**2
            - _oast_acoustic_wavenumber(top_layer, frequency) ** 2
        )
        if top_layer is not None
        else None
    )
    upper = _oast_state_from_surface(
        acoustic,
        alphas,
        horizontal,
        frequency,
        environment.source_depth,
        top_layer,
        top_alpha,
    )
    lower = _oast_state_from_bottom(
        acoustic,
        alphas,
        horizontal,
        frequency,
        environment.source_depth,
        top_layer,
        top_alpha,
        bottom_flux,
    )
    source_density = source_layer.density
    source_stop = (
        float(acoustic[source_index + 1].top_depth)
        if source_index + 1 < len(acoustic)
        else None
    )
    source_thickness = (
        source_stop - float(source_layer.top_depth)
        if source_stop is not None
        else 0.0
    )
    local_vertical_wavenumber_squared = _oast_local_vertical_wavenumber_squared(
        source_layer,
        frequency,
        horizontal,
        source_thickness,
        float(environment.source_depth - source_layer.top_depth),
    )
    upper_derivative = (
        source_density * upper[1],
        local_vertical_wavenumber_squared * upper[0] / source_density,
    )
    lower_derivative = (
        source_density * lower[1],
        local_vertical_wavenumber_squared * lower[0] / source_density,
    )
    wronskian = upper[0] * lower[1] - upper[1] * lower[0]
    wronskian_derivative = (
        upper_derivative[0] * lower[1]
        + upper[0] * lower_derivative[1]
        - upper_derivative[1] * lower[0]
        - upper[1] * lower_derivative[0]
    )
    denominator = source_density * wronskian**2
    elastic_boundary_state: tuple[
        npt.NDArray[np.complex128], npt.NDArray[np.complex128]
    ] | None = None
    elastic_boundary_factor_derivative: npt.NDArray[np.complex128] | None = None
    if first_elastic is not None:
        elastic_interface = float(environment.layers[first_elastic].top_depth)
        elastic_boundary_state = _oast_state_from_bottom(
            acoustic,
            alphas,
            horizontal,
            frequency,
            elastic_interface,
            top_layer,
            top_alpha,
            bottom_flux,
        )
        # This is the derivative of the same fluid-to-solid interface factor
        # used by ``oast_acoustic_field``. The elastic receiver solve is
        # linear in its pressure/flux boundary state, so its P--SV
        # continuation remains analytic for a fluid source-depth column.
        elastic_boundary_factor_derivative = (
            -4.0
            * (upper_derivative[0] * wronskian - upper[0] * wronskian_derivative)
            / denominator
        )
    response = np.empty(
        (environment.receiver_depths.size, real_wavenumbers.size),
        dtype=np.complex128,
    )
    for depth_index, receiver_depth in enumerate(environment.receiver_depths):
        elastic_receiver = (
            first_elastic is not None
            and receiver_depth >= float(environment.layers[first_elastic].top_depth)
        )
        if elastic_receiver:
            if (
                elastic_boundary_state is None
                or elastic_boundary_factor_derivative is None
            ):
                raise RuntimeError("OASTG elastic boundary derivative is missing")
            elastic_layers = environment.layers[first_elastic:]
            solid = _oast_layer_at_depth(elastic_layers, float(receiver_depth))
            pressure_boundary_derivative = (
                elastic_boundary_factor_derivative * elastic_boundary_state[0]
            )
            flux_boundary_derivative = (
                elastic_boundary_factor_derivative * elastic_boundary_state[1]
            )
            normal_traction_derivative = (
                acoustic[-2].density
                * (2.0 * np.pi * frequency) ** 2
                * pressure_boundary_derivative
            )
            vertical_displacement_derivative = (
                -acoustic[-2].density * flux_boundary_derivative
            )
            states = np.empty((4, horizontal.size), dtype=np.complex128)
            for horizontal_index, horizontal_value in enumerate(horizontal):
                states[:, horizontal_index] = _oast_elastic_stack_receiver_state(
                    elastic_layers,
                    frequency,
                    complex(horizontal_value),
                    vertical_displacement_derivative[horizontal_index],
                    normal_traction_derivative[horizontal_index],
                    float(receiver_depth),
                    pinitial_convention=True,
                )
            if component == "N":
                derivative = -states[2] / (
                    (2.0 * np.pi * frequency) ** 2 * solid.density
                )
            elif component == "V":
                derivative = -1.5j * states[0] / solid.density
            else:
                derivative = 1.5 * states[1] / solid.density
            response[depth_index] = derivative * taper
            continue
        # ``kernelgradrec`` selects the source-below-receiver one-sided
        # convention at a co-located fluid receiver (Fortran ``SIGN`` is
        # positive at zero).  ``oast_wavenumber_field`` likewise assigns its
        # unperturbed Green function to the upper-state/lower-state product
        # when ``receiver_depth == source_depth``.  Retain that same branch
        # here; a central numerical column straddles a cusp and is not the
        # OASTG derivative at this record.
        if receiver_depth <= environment.source_depth:
            receiver = _oast_state_from_surface(
                acoustic,
                alphas,
                horizontal,
                frequency,
                float(receiver_depth),
                top_layer,
                top_alpha,
            )
            pressure_derivative = (
                2.0
                * receiver[0]
                * (lower_derivative[0] * wronskian - lower[0] * wronskian_derivative)
                / denominator
            )
            flux_derivative = (
                2.0
                * receiver[1]
                * (lower_derivative[0] * wronskian - lower[0] * wronskian_derivative)
                / denominator
            )
        else:
            receiver = _oast_state_from_bottom(
                acoustic,
                alphas,
                horizontal,
                frequency,
                float(receiver_depth),
                top_layer,
                top_alpha,
                bottom_flux,
            )
            pressure_derivative = (
                2.0
                * receiver[0]
                * (upper_derivative[0] * wronskian - upper[0] * wronskian_derivative)
                / denominator
            )
            flux_derivative = (
                2.0
                * receiver[1]
                * (upper_derivative[0] * wronskian - upper[0] * wronskian_derivative)
                / denominator
            )
        if component == "N":
            derivative = pressure_derivative
        elif component == "V":
            derivative = -1.5j * flux_derivative
        else:
            receiver_density = _oast_layer_at_depth(
                acoustic, float(receiver_depth), top_layer
            ).density
            derivative = -1.5 * horizontal * pressure_derivative / receiver_density
        response[depth_index] = derivative * taper
    return response


def _oast_isovelocity_parameter_spectral_derivative(
    environment: OastEnvironment,
    frequency: float,
    component: str,
    spec: ParameterSpec,
) -> npt.NDArray[np.complex128] | None:
    """Return an exact tangent spectral field for one fluid-layer parameter.

    The implementation differentiates the same two-state propagators used by
    the scalar OAST field. It covers isovelocity pointer-2 sound speeds
    (including the implicit zero-loss rule), positive-attenuation pointer-4
    records, and material pointers 2/4/6 in AIRLAY fluid gradients; P--SV
    derivative blocks and AIRLAY interface-thickness changes retain their
    separate OASES kernels. A lower elastic group supplies an unchanged
    impedance load for fluid-side parameters.  For fixed material parameters
    (2/4/6), its receiver-state continuation is linear in the fluid-interface
    state and can therefore remain analytic even when a receiver is in the
    P--SV stack.  Pointer 7 moves that interface geometry and deliberately
    remains numerical on this path.
    """

    if spec.physical_index not in {2, 4, 6, 7}:
        return None
    target_environment_index = spec.layer_index - 1
    if not 1 <= target_environment_index < len(environment.layers):
        return None
    acoustic, _, _ = _oast_validate_acoustic_layers(environment)
    target = target_environment_index - 1
    if not 0 <= target < len(acoustic):
        return None
    target_layer = acoustic[target]
    first_elastic = next(
        (
            index
            for index, layer in enumerate(environment.layers[1:], start=1)
            if layer.shear_speed > 0.0
        ),
        None,
    )
    if target_layer.shear_speed > 0.0:
        return None
    if first_elastic is not None:
        elastic_interface = float(environment.layers[first_elastic].top_depth)
        # ``gradoas`` differentiates the fluid kernel while the lower elastic
        # group supplies its load.  The source must still be fluid, but a
        # receiver in the lower group is admissible for fixed fluid material
        # columns: the already-portable P--SV receiver solve is linear in the
        # differentiated interface state.  A moved interface (pointer 7)
        # requires the absent geometry/P--SV kernel chain.
        if environment.source_depth >= elastic_interface:
            return None
        if spec.physical_index == 7 and np.any(
            environment.receiver_depths >= elastic_interface
        ):
            return None
    if (
        spec.physical_index == 4
        and target_layer.compressional_attenuation <= 0.0
    ):
        return None
    top_layer = _oast_top_fluid(environment)
    if environment.source_depth <= acoustic[0].top_depth:
        return None
    if spec.physical_index == 7:
        if target + 1 >= len(acoustic):
            return None
        # Pointer 7 moves the target layer's *lower* interface.  Endpoints
        # are held at absolute depth. They may therefore be below the moved
        # interface. ``SOURCE`` defines one source-side exception: a source
        # exactly at this target lower boundary belongs to the target layer,
        # so retain its upper-sided OASTG tangent.  ``KERNELgradrec`` in the
        # original OASTG source supplies the same receiver-side correction
        # when the receiver's nominal ``LAY`` is the target layer.  Preserve
        # that upper-sided convention *only* at this boundary; the original
        # code has no corresponding receiver geometry chain for lower
        # shifted interfaces, which remain numerical.
        moved_interfaces = np.asarray(
            [layer.top_depth for layer in acoustic[target + 1 :]],
            dtype=np.float64,
        )
        source_on_target_lower = bool(
            np.isclose(
                environment.source_depth,
                acoustic[target + 1].top_depth,
            )
        )
        other_moved_interfaces = moved_interfaces[1:]
        if other_moved_interfaces.size and np.any(
            np.isclose(
                environment.receiver_depths[:, None],
                other_moved_interfaces[None, :],
            )
        ):
            return None
        if (
            np.any(np.isclose(environment.source_depth, moved_interfaces))
            and not source_on_target_lower
        ):
            return None
    real_wavenumbers, taper, contour_offset = _oast_spectral_grid(
        environment, frequency
    )
    horizontal = real_wavenumbers.astype(np.complex128) + 1j * contour_offset
    wavenumbers = np.asarray(
        [_oast_acoustic_wavenumber(layer, frequency) for layer in acoustic],
        dtype=np.complex128,
    )
    alphas = [np.sqrt(horizontal**2 - value**2) for value in wavenumbers]
    if np.any(np.abs(alphas[target]) < 1.0e-12):
        return None
    derivative_wavenumber = 0.0j
    if spec.physical_index == 2:
        speed = target_layer.compressional_speed
        attenuation = target_layer.compressional_attenuation
        # ``_oast_acoustic_wavenumber`` inserts the source-compatible
        # default attenuation when a record declares zero loss. That default
        # is proportional to sound speed, and therefore cancels from the
        # imaginary wavenumber term ``f * attenuation / c``. Its exact speed
        # tangent is consequently real-only; returning ``None`` here used to
        # demote an otherwise regular OASTG material column to finite
        # differences.
        derivative_wavenumber = -2.0 * np.pi * frequency / speed**2
        if attenuation > 0.0:
            derivative_wavenumber += (
                1j * frequency * attenuation / (8.68588964 * speed**2)
            )
    elif spec.physical_index == 4:
        derivative_wavenumber = -1j * frequency / (
            8.68588964 * target_layer.compressional_speed
        )
    alpha_derivatives = [np.zeros_like(alpha) for alpha in alphas]
    if spec.physical_index in {2, 4}:
        alpha_derivatives[target] = (
            -wavenumbers[target]
            * derivative_wavenumber
            / alphas[target]
        )
    bottom_flux: npt.NDArray[np.complex128] | None = None
    if first_elastic is not None:
        bottom_flux = _oast_elastic_bottom_flux(
            environment.layers[first_elastic:], frequency, horizontal
        )

    def propagate(
        pressure: npt.NDArray[np.complex128],
        flux: npt.NDArray[np.complex128],
        pressure_derivative: npt.NDArray[np.complex128],
        flux_derivative: npt.NDArray[np.complex128],
        layer_index: int,
        distance: float,
        distance_derivative: float = 0.0,
        gradient_start_depth: float = 0.0,
        gradient_stop_depth: float | None = None,
        gradient_start_depth_derivative: float = 0.0,
        gradient_stop_depth_derivative: float | None = None,
    ) -> tuple[
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
    ]:
        if acoustic[layer_index].shear_speed < 0.0:
            next_layer_top = float(acoustic[layer_index + 1].top_depth)
            return _oast_propagate_gradient_tangent(
                pressure,
                flux,
                pressure_derivative,
                flux_derivative,
                acoustic[layer_index],
                horizontal,
                frequency,
                next_layer_top - float(acoustic[layer_index].top_depth),
                gradient_start_depth,
                (
                    gradient_start_depth + distance
                    if gradient_stop_depth is None
                    else gradient_stop_depth
                ),
                speed_derivative=(
                    1.0
                    if spec.physical_index == 2 and layer_index == target
                    else 0.0
                ),
                attenuation_derivative=(
                    1.0
                    if spec.physical_index == 4 and layer_index == target
                    else 0.0
                ),
                density_derivative=(
                    1.0
                    if spec.physical_index == 6 and layer_index == target
                    else 0.0
                ),
                thickness_derivative=(
                    1.0
                    if spec.physical_index == 7 and layer_index == target
                    else 0.0
                ),
                start_depth_derivative=gradient_start_depth_derivative,
                stop_depth_derivative=(
                    gradient_start_depth_derivative + distance_derivative
                    if gradient_stop_depth_derivative is None
                    else gradient_stop_depth_derivative
                ),
            )
        alpha = alphas[layer_index]
        alpha_derivative = alpha_derivatives[layer_index]
        density = acoustic[layer_index].density
        density_derivative = (
            1.0
            if spec.physical_index == 6 and layer_index == target
            else 0.0
        )
        argument = alpha * distance
        cosine = np.cosh(argument)
        sine = np.sinh(argument)
        argument_derivative = (
            alpha_derivative * distance + alpha * distance_derivative
        )
        cosine_derivative = sine * argument_derivative
        sine_derivative = cosine * argument_derivative
        # ``sinh(alpha * d) / alpha`` is regular at a propagating branch
        # point.  Pointer 7 moves a layer boundary while leaving the local
        # material wavenumber fixed, so its limiting tangent is simply
        # ``d(distance)``.  Forming the otherwise equivalent quotient rule
        # gives 0/0 at the exact fixed-WVNO samples used by OASTG and used to
        # turn the lower-source column into NaNs.
        near_zero_alpha = np.abs(alpha) < 1.0e-13
        sine_over_alpha = np.empty_like(alpha)
        sine_over_alpha[near_zero_alpha] = distance
        sine_over_alpha[~near_zero_alpha] = (
            sine[~near_zero_alpha] / alpha[~near_zero_alpha]
        )
        sine_over_alpha_derivative = np.empty_like(alpha)
        sine_over_alpha_derivative[near_zero_alpha] = distance_derivative
        sine_over_alpha_derivative[~near_zero_alpha] = (
            sine_derivative[~near_zero_alpha] / alpha[~near_zero_alpha]
            - sine[~near_zero_alpha]
            * alpha_derivative[~near_zero_alpha]
            / alpha[~near_zero_alpha] ** 2
        )
        m00 = cosine
        m01 = density * sine_over_alpha
        m10 = alpha * sine / density
        m11 = cosine
        dm00 = cosine_derivative
        dm01 = (
            density_derivative * sine_over_alpha
            + density * sine_over_alpha_derivative
        )
        dm10 = (
            (alpha_derivative * sine + alpha * sine_derivative) / density
            - alpha * sine * density_derivative / density**2
        )
        dm11 = cosine_derivative
        next_pressure = m00 * pressure + m01 * flux
        next_flux = m10 * pressure + m11 * flux
        next_pressure_derivative = (
            m00 * pressure_derivative
            + m01 * flux_derivative
            + dm00 * pressure
            + dm01 * flux
        )
        next_flux_derivative = (
            m10 * pressure_derivative
            + m11 * flux_derivative
            + dm10 * pressure
            + dm11 * flux
        )
        return (
            next_pressure,
            next_flux,
            next_pressure_derivative,
            next_flux_derivative,
        )

    def state_from_surface(depth: float) -> tuple[
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
    ]:
        pressure = np.zeros_like(horizontal)
        flux = np.ones_like(horizontal)
        pressure_derivative = np.zeros_like(horizontal)
        flux_derivative = np.zeros_like(horizontal)
        for index, layer in enumerate(acoustic):
            start = float(layer.top_depth)
            stop = (
                float(acoustic[index + 1].top_depth)
                if index + 1 < len(acoustic)
                else np.inf
            )
            if depth <= start:
                break
            distance = min(depth, stop) - start
            distance_derivative = 0.0
            if spec.physical_index == 7:
                if index == target and depth > stop:
                    # The target layer traverses its displaced lower boundary.
                    distance_derivative = 1.0
                elif index > target and depth < stop:
                    # A fixed endpoint inside a shifted downstream layer has
                    # local coordinate ``z - z_top``.
                    distance_derivative = -1.0
            pressure, flux, pressure_derivative, flux_derivative = propagate(
                pressure,
                flux,
                pressure_derivative,
                flux_derivative,
                index,
                distance,
                distance_derivative,
                gradient_stop_depth_derivative=distance_derivative,
            )
            if depth <= stop:
                break
        return pressure, flux, pressure_derivative, flux_derivative

    def state_from_bottom(depth: float) -> tuple[
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
    ]:
        last = len(acoustic) - 1
        pressure = np.ones_like(horizontal)
        if bottom_flux is None:
            density = acoustic[last].density
            density_derivative = (
                1.0 if spec.physical_index == 6 and last == target else 0.0
            )
            flux = -alphas[last] / density
            flux_derivative = (
                -alpha_derivatives[last] / density
                + alphas[last] * density_derivative / density**2
            )
        else:
            flux = bottom_flux
            flux_derivative = np.zeros_like(horizontal)
        pressure_derivative = np.zeros_like(horizontal)
        bottom_start = float(acoustic[last].top_depth)
        if depth > bottom_start:
            if bottom_flux is not None:
                raise ValueError(
                    "OASTG acoustic tangent does not cover an elastic endpoint"
                )
            distance = depth - bottom_start
            # The lower radiation state is a single decaying exponential.
            # Propagating ``[1, -alpha/rho]`` by its cosh/sinh matrix forms
            # the same value algebraically, but cancels two exponentially
            # large terms at deep sources.  That cancellation previously
            # made pointer-7's lower-source RHS/Wronskian exactly zero on
            # otherwise regular OASTG samples.  Keep the source branch in
            # the stable form used by ``_oast_state_from_bottom`` and take
            # its tangent directly.
            alpha = alphas[last]
            alpha_derivative = alpha_derivatives[last]
            density = acoustic[last].density
            density_derivative = (
                1.0
                if spec.physical_index == 6 and last == target
                else 0.0
            )
            distance_derivative = (
                -1.0
                if spec.physical_index == 7 and last > target
                else 0.0
            )
            pressure = np.exp(-alpha * distance)
            pressure_derivative = -(
                alpha_derivative * distance + alpha * distance_derivative
            ) * pressure
            flux = -alpha * pressure / density
            flux_derivative = (
                -(
                    alpha_derivative / density
                    - alpha * density_derivative / density**2
                )
                * pressure
                - alpha * pressure_derivative / density
            )
            return pressure, flux, pressure_derivative, flux_derivative
        for index in range(last - 1, -1, -1):
            start = float(acoustic[index].top_depth)
            stop = float(acoustic[index + 1].top_depth)
            source_at_target_lower_interface = (
                spec.physical_index == 7
                and index == target
                and np.isclose(depth, stop)
            )
            if depth >= stop and not source_at_target_lower_interface:
                break
            distance = max(depth, start) - stop
            distance_derivative = 0.0
            if spec.physical_index == 7 and (
                index == target
                or (index > target and start < depth < stop)
            ):
                distance_derivative = -1.0
            pressure, flux, pressure_derivative, flux_derivative = propagate(
                pressure,
                flux,
                pressure_derivative,
                flux_derivative,
                index,
                distance,
                distance_derivative,
                stop - start,
                max(depth, start) - start,
                gradient_start_depth_derivative=(
                    1.0
                    if spec.physical_index == 7 and index == target
                    else 0.0
                ),
                gradient_stop_depth_derivative=(
                    -1.0
                    if (
                        spec.physical_index == 7
                        and index > target
                        and start < depth < stop
                    )
                    else 0.0
                ),
            )
            source_at_target_lower_from_below = (
                spec.physical_index == 7
                and index == target + 1
                and np.isclose(depth, start)
            )
            if depth >= start and not source_at_target_lower_from_below:
                break
        return pressure, flux, pressure_derivative, flux_derivative

    upper = state_from_surface(environment.source_depth)
    lower = state_from_bottom(environment.source_depth)
    source_layer = _oast_source_layer_at_depth(
        acoustic, environment.source_depth, top_layer
    )
    source_density = source_layer.density
    source_density_derivative = (
        1.0
        if spec.physical_index == 6 and source_layer is acoustic[target]
        else 0.0
    )
    wronskian = upper[0] * lower[1] - upper[1] * lower[0]
    wronskian_derivative = (
        upper[2] * lower[1]
        + upper[0] * lower[3]
        - upper[3] * lower[0]
        - upper[1] * lower[2]
    )
    denominator = source_density * wronskian
    denominator_derivative = (
        source_density_derivative * wronskian
        + source_density * wronskian_derivative
    )
    elastic_boundary_state: tuple[
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
    ] | None = None
    elastic_boundary_factor: npt.NDArray[np.complex128] | None = None
    elastic_boundary_factor_derivative: npt.NDArray[np.complex128] | None = None
    interface_density_derivative = 0.0
    if first_elastic is not None and spec.physical_index in {2, 4, 6}:
        elastic_interface = float(environment.layers[first_elastic].top_depth)
        elastic_boundary_state = state_from_bottom(elastic_interface)
        # This is the same fluid-to-solid interface amplitude used by the
        # forward field.  Its tangent includes both the source-density factor
        # (pointer 6 can target the source layer) and the fluid Wronskian.
        elastic_boundary_factor = -4.0 * upper[0] / denominator
        reciprocal_denominator = 1.0 / denominator
        elastic_boundary_factor_derivative = -4.0 * (
            upper[2]
            - upper[0] * denominator_derivative * reciprocal_denominator
        ) * reciprocal_denominator
        interface_density_derivative = (
            1.0
            if spec.physical_index == 6 and acoustic[-2] is acoustic[target]
            else 0.0
        )
    response = np.empty(
        (environment.receiver_depths.size, real_wavenumbers.size),
        dtype=np.complex128,
    )
    for depth_index, receiver_depth in enumerate(environment.receiver_depths):
        elastic_receiver = (
            first_elastic is not None
            and receiver_depth >= float(environment.layers[first_elastic].top_depth)
        )
        if elastic_receiver:
            if (
                elastic_boundary_state is None
                or elastic_boundary_factor is None
                or elastic_boundary_factor_derivative is None
            ):
                return None
            pressure_boundary = (
                elastic_boundary_factor * elastic_boundary_state[0]
            )
            flux_boundary = elastic_boundary_factor * elastic_boundary_state[1]
            pressure_boundary_derivative = (
                elastic_boundary_factor_derivative * elastic_boundary_state[0]
                + elastic_boundary_factor * elastic_boundary_state[2]
            )
            flux_boundary_derivative = (
                elastic_boundary_factor_derivative * elastic_boundary_state[1]
                + elastic_boundary_factor * elastic_boundary_state[3]
            )
            interface_density = acoustic[-2].density
            angular_frequency_squared = (2.0 * np.pi * frequency) ** 2
            normal_traction_derivative = angular_frequency_squared * (
                interface_density * pressure_boundary_derivative
                + interface_density_derivative * pressure_boundary
            )
            vertical_displacement_derivative = -(
                interface_density * flux_boundary_derivative
                + interface_density_derivative * flux_boundary
            )
            elastic_layers = environment.layers[first_elastic:]
            solid = _oast_layer_at_depth(elastic_layers, float(receiver_depth))
            states = np.empty((4, horizontal.size), dtype=np.complex128)
            for horizontal_index, horizontal_value in enumerate(horizontal):
                states[:, horizontal_index] = _oast_elastic_stack_receiver_state(
                    elastic_layers,
                    frequency,
                    complex(horizontal_value),
                    vertical_displacement_derivative[horizontal_index],
                    normal_traction_derivative[horizontal_index],
                    float(receiver_depth),
                    pinitial_convention=True,
                )
            if component == "N":
                derivative = -states[2] / (angular_frequency_squared * solid.density)
            elif component == "V":
                derivative = -1.5j * states[0] / solid.density
            else:
                derivative = 1.5 * states[1] / solid.density
            response[depth_index] = derivative * taper
            continue
        if receiver_depth <= environment.source_depth:
            receiver = state_from_surface(float(receiver_depth))
            numerator = 2.0 * receiver[0] * lower[0]
            numerator_derivative = 2.0 * (
                receiver[2] * lower[0] + receiver[0] * lower[2]
            )
            flux_numerator = 2.0 * receiver[1] * lower[0]
            flux_numerator_derivative = 2.0 * (
                receiver[3] * lower[0] + receiver[1] * lower[2]
            )
        else:
            receiver = state_from_bottom(float(receiver_depth))
            numerator = 2.0 * upper[0] * receiver[0]
            numerator_derivative = 2.0 * (
                upper[2] * receiver[0] + upper[0] * receiver[2]
            )
            flux_numerator = 2.0 * upper[0] * receiver[1]
            flux_numerator_derivative = 2.0 * (
                upper[2] * receiver[1] + upper[0] * receiver[3]
            )
        # Preserve the quotient rule without forming ``denominator**2``.
        # Deep lower-source geometries can carry exponentially large paired
        # states whose physical quotient is finite; the expanded numerator
        # and squared denominator overflow independently in that form.
        reciprocal_denominator = 1.0 / denominator
        logarithmic_denominator_derivative = (
            denominator_derivative * reciprocal_denominator
        )
        pressure = numerator * reciprocal_denominator
        pressure_derivative = (
            numerator_derivative * reciprocal_denominator
            - pressure * logarithmic_denominator_derivative
        )
        flux = flux_numerator * reciprocal_denominator
        flux_derivative = (
            flux_numerator_derivative * reciprocal_denominator
            - flux * logarithmic_denominator_derivative
        )
        if component == "N":
            derivative = pressure_derivative
        elif component == "V":
            derivative = -1.5j * flux_derivative
        else:
            receiver_layer = _oast_layer_at_depth(
                acoustic, float(receiver_depth), top_layer
            )
            receiver_density_derivative = (
                1.0
                if spec.physical_index == 6
                and receiver_layer is acoustic[target]
                else 0.0
            )
            derivative = -1.5 * horizontal * (
                pressure_derivative / receiver_layer.density
                - pressure * receiver_density_derivative / receiver_layer.density**2
            )
        response[depth_index] = derivative * taper
    return response


class OastForwardModel:
    """Layered fluid/elastic spectral Green-function forward model."""

    name = "oast"

    def __init__(
        self, environment: OastEnvironment, parameters: ParameterSpace
    ) -> None:
        self.environment = environment
        self.parameters = parameters
        self._initialized = False

    def initialize(self) -> None:
        _oast_validate_acoustic_layers(self.environment)
        if self.environment.output_domain not in {
            "range_depth",
            "wavenumber_depth",
        }:
            raise ValueError("OAST output_domain is not supported")
        if self.environment.output_domain == "wavenumber_depth":
            axes = oast_wavenumber_axes(self.environment)
            if axes.shape[1] != self.environment.receiver_ranges.size:
                raise ValueError(
                    "OAST wavenumber response axis does not match its spectral grid"
                )
        component_count = len(
            _oast_output_components(self.environment.model_options)
        )
        if self.environment.frequencies.size % component_count != 0:
            raise ValueError(
                "OAST frequency count must be a multiple of the "
                "requested sensor-component count"
            )
        self._initialized = True

    def predict(
        self, parameters: Sequence[float]
    ) -> npt.NDArray[np.complex128]:
        if not self._initialized:
            self.initialize()
        try:
            environment = self.environment.with_parameters(
                self.parameters, parameters
            )
            _oast_validate_acoustic_layers(environment)
            response = np.empty(
                (
                    environment.frequencies.size,
                    environment.receiver_depths.size,
                    environment.receiver_ranges.size,
                ),
                dtype=np.complex128,
            )
            components = _oast_output_components(environment.model_options)
            if environment.output_domain == "wavenumber_depth":
                if "i" in environment.model_options:
                    raise ValueError(
                        "OAST incoherent range averaging is unavailable in wavenumber domain"
                    )
                for start in range(0, environment.frequencies.size, len(components)):
                    frequency = float(environment.frequencies[start])
                    for offset, component in enumerate(components):
                        response[start + offset] = oast_wavenumber_field(
                            environment,
                            frequency,
                            component=component,
                        )
            else:
                incoherent_average = "i" in environment.model_options
                for start in range(0, environment.frequencies.size, len(components)):
                    frequency = float(environment.frequencies[start])
                    for offset, component in enumerate(components):
                        response[start + offset] = (
                            _oast_incoherent_range_average(
                                environment,
                                frequency,
                                component,
                            )
                            if incoherent_average
                            else oast_acoustic_field(
                                environment,
                                frequency,
                                component=component,
                            )
                        )
        except (ValueError, RuntimeError) as error:
            raise ForwardModelRejected(str(error)) from error
        if not np.all(np.isfinite(response)):
            raise ForwardModelRejected("OAST produced a non-finite field")
        return response

    def analytic_parameter_derivative(
        self, parameters: Sequence[float], parameter_index: int
    ) -> npt.NDArray[np.complex128] | None:
        """Return an exact OAST spectral derivative where it is ported.

        OASTG's ``forw2grad`` handles pointer 9 directly by multiplying each
        spectral sample by ``-i*WVNO``. Pointer 8 has an exact fluid-source
        derivative, including propagation into an already ported linear P--SV
        receiver block. Keep those identities at the same pre-Hankel level
        here, including the cylindrical spreading derivative for range. The
        remaining OASTG ``gradoas``/``kernelgrad`` columns are deliberately
        not represented by this method until their complete analytic chains
        are ported.
        """

        if not 0 <= parameter_index < len(self.parameters.parameters):
            raise IndexError("OAST parameter index is outside the model")
        spec = self.parameters.parameters[parameter_index]
        if spec.physical_index not in {2, 4, 6, 7, 8, 9, 11}:
            return None
        if self.environment.output_domain not in {
            "range_depth",
            "wavenumber_depth",
        }:
            return None
        if "i" in self.environment.model_options:
            # John Smith's FFT-window amplitude average is non-linear in the
            # coherent field and has no corresponding OASTG pointer-9 rule.
            return None
        if not self._initialized:
            self.initialize()

        environment = self.environment.with_parameters(self.parameters, parameters)
        if spec.physical_index == 11:
            return self._analytic_eof_derivative(environment, spec)
        if spec.physical_index == 8:
            # The Python range-domain forward model re-runs automatic
            # ``AUTSAM`` sampling for every candidate. Its spectral grid then
            # changes with source/receiver separation, while OASTG's
            # ``gradoas`` column differentiates a fixed wavenumber grid.
            # Do not present a partial field derivative as the full
            # candidate derivative in that configuration.
            if (
                environment.output_domain == "range_depth"
                and int(environment.integration_controls[0]) <= 1
            ):
                return None
            return self._analytic_source_depth_derivative(environment)
        if spec.physical_index in {2, 4, 6, 7}:
            return self._analytic_source_depth_derivative(environment, spec)
        response = np.zeros(
            (
                environment.frequencies.size,
                environment.receiver_depths.size,
                environment.receiver_ranges.size,
            ),
            dtype=np.complex128,
        )
        if environment.receiver_ranges.size == 0:
            return response

        spectral_environment = deepcopy(environment)
        spectral_environment.output_domain = "wavenumber_depth"
        spectral_environment.wavenumber_reference_ranges = (
            environment.receiver_ranges.copy()
        )
        components = _oast_output_components(environment.model_options)
        plane_geometry = "P" in environment.model_options
        tilt_offsets = _oast_tilt_offsets(environment)
        source_layer = _oast_source_layer(environment)
        for start in range(0, environment.frequencies.size, len(components)):
            frequency = float(environment.frequencies[start])
            real_wavenumbers, _, contour_offset = _oast_spectral_grid(
                spectral_environment, frequency
            )
            horizontal = (
                real_wavenumbers.astype(np.complex128) + 1j * contour_offset
            )
            for offset, component in enumerate(components):
                spectral = oast_wavenumber_field(
                    spectral_environment, frequency, component
                )
                for depth_index in range(environment.receiver_depths.size):
                    coordinate = (
                        float(environment.receiver_ranges[0])
                        + tilt_offsets[depth_index]
                    )
                    if plane_geometry:
                        distance = coordinate
                        phase = np.exp(-1j * real_wavenumbers * distance)
                        scale = np.sqrt(
                            frequency / source_layer.compressional_speed
                        )
                        response[start + offset, depth_index, 0] = (
                            np.trapezoid(
                                spectral[depth_index]
                                * phase
                                * (-1j * horizontal),
                                real_wavenumbers,
                            )
                            * np.exp(contour_offset * distance)
                            * scale
                        )
                        continue

                    distance = abs(coordinate)
                    if distance == 0.0:
                        raise ValueError(
                            "OAST receiver-range derivative requires nonzero range"
                        )
                    sign = float(np.sign(coordinate))
                    phase = np.exp(
                        1j * (np.pi / 4.0 - real_wavenumbers * distance)
                    )
                    scale = np.sqrt(2.0 / np.pi) * 0.5 / np.sqrt(distance)
                    field = (
                        np.trapezoid(
                            spectral[depth_index]
                            * np.sqrt(horizontal)
                            * phase,
                            real_wavenumbers,
                        )
                        * np.exp(contour_offset * distance)
                        * scale
                    )
                    phase_derivative = (
                        np.trapezoid(
                            spectral[depth_index]
                            * np.sqrt(horizontal)
                            * phase
                            * (-1j * horizontal),
                            real_wavenumbers,
                        )
                        * np.exp(contour_offset * distance)
                        * scale
                    )
                    response[start + offset, depth_index, 0] = sign * (
                        phase_derivative - field / (2.0 * distance)
                    )
        return response

    def _analytic_eof_derivative(
        self, environment: OastEnvironment, spec: ParameterSpec
    ) -> npt.NDArray[np.complex128] | None:
        """Apply the linear EOF target matrix to supported OASTG columns."""

        basis = environment.eof_basis
        coefficient = spec.layer_index - 1
        if basis is None or not 0 <= coefficient < basis.mode_count:
            return None
        result: npt.NDArray[np.complex128] | None = None
        for target_index, target in enumerate(basis.targets):
            physical = target.physical_index
            if physical not in {2, 4, 6, 7, 8, 9}:
                return None
            if (
                physical == 8
                and environment.output_domain == "range_depth"
                and int(environment.integration_controls[0]) <= 1
            ):
                # Match ``analytic_parameter_derivative``: an EOF coefficient
                # must not bypass the fixed-WVNO requirement of its source-
                # depth target.
                return None
            target_spec = ParameterSpec(
                physical,
                target.layer_index,
                0.0,
                1.0,
                1,
            )
            if physical == 9:
                # ``oasinter.f:setmodeleof`` permits an EOF target to update
                # ``xranges(1)``.  Reuse OASTG's exact ``-i*WVNO`` range
                # column on the EOF-resolved environment.  Detach the basis
                # before constructing the single-target view so its own
                # target assignment cannot overwrite the probe parameter.
                range_environment = deepcopy(environment)
                range_environment.eof_basis = None
                range_environment.eof_coefficients = np.empty(
                    0, dtype=np.float64
                )
                range_model = OastForwardModel(
                    range_environment, ParameterSpace([target_spec])
                )
                derivative = range_model.analytic_parameter_derivative(
                    [float(environment.receiver_ranges[0])], 0
                )
            else:
                derivative = (
                    self._analytic_source_depth_derivative(environment)
                    if physical == 8
                    else self._analytic_source_depth_derivative(
                        environment, target_spec
                    )
                )
            if derivative is None:
                return None
            weighted = basis.shape_functions[target_index, coefficient] * derivative
            result = weighted if result is None else result + weighted
        return result

    def _analytic_source_depth_derivative(
        self,
        environment: OastEnvironment,
        spec: ParameterSpec | None = None,
    ) -> npt.NDArray[np.complex128] | None:
        """Transform one supported exact OASTG spectrum to ranges."""

        response = np.empty(
            (
                environment.frequencies.size,
                environment.receiver_depths.size,
                environment.receiver_ranges.size,
            ),
            dtype=np.complex128,
        )
        components = _oast_output_components(environment.model_options)
        if environment.output_domain == "wavenumber_depth":
            for start in range(0, environment.frequencies.size, len(components)):
                frequency = float(environment.frequencies[start])
                for offset, component in enumerate(components):
                    spectral = (
                        _oast_source_depth_spectral_derivative(
                            environment, frequency, component
                        )
                        if spec is None
                        else _oast_isovelocity_parameter_spectral_derivative(
                            environment, frequency, component, spec
                        )
                    )
                    if spectral is None:
                        return None
                    response[start + offset] = spectral
            return response * (1.0 if spec is None else spec.value_scale)
        plane_geometry = "P" in environment.model_options
        tilt_offsets = _oast_tilt_offsets(environment)
        source_layer = _oast_source_layer(environment)
        for start in range(0, environment.frequencies.size, len(components)):
            frequency = float(environment.frequencies[start])
            real_wavenumbers, _, contour_offset = _oast_spectral_grid(
                environment, frequency
            )
            horizontal = (
                real_wavenumbers.astype(np.complex128) + 1j * contour_offset
            )
            for offset, component in enumerate(components):
                spectral = (
                    _oast_source_depth_spectral_derivative(
                        environment, frequency, component
                    )
                    if spec is None
                    else _oast_isovelocity_parameter_spectral_derivative(
                        environment, frequency, component, spec
                    )
                )
                if spectral is None:
                    return None
                for depth_index in range(environment.receiver_depths.size):
                    for range_index, receiver_range in enumerate(
                        environment.receiver_ranges
                    ):
                        coordinate = (
                            float(receiver_range) + tilt_offsets[depth_index]
                        )
                        distance = coordinate if plane_geometry else abs(coordinate)
                        if not plane_geometry and distance == 0.0:
                            raise ValueError(
                                "OAST source-depth derivative requires nonzero range"
                            )
                        if plane_geometry:
                            phase = np.exp(-1j * real_wavenumbers * distance)
                            scale = np.sqrt(
                                frequency / source_layer.compressional_speed
                            )
                            integrand = spectral[depth_index] * phase
                        else:
                            phase = np.exp(
                                1j * (np.pi / 4.0 - real_wavenumbers * distance)
                            )
                            scale = (
                                np.sqrt(2.0 / np.pi)
                                * 0.5
                                / np.sqrt(distance)
                            )
                            integrand = (
                                spectral[depth_index]
                                * np.sqrt(horizontal)
                                * phase
                            )
                        response[start + offset, depth_index, range_index] = (
                            np.trapezoid(integrand, real_wavenumbers)
                            * np.exp(contour_offset * distance)
                            * scale
                        )
        return response * (1.0 if spec is None else spec.value_scale)
