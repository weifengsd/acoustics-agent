"""RAMGeo environment state and legacy input parser."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Sequence
from math import comb, factorial

import numpy as np
import numpy.typing as npt
from numba import njit

from .legacy.eof import EofBasis
from .legacy.legacy_io import LegacyInputError, numeric_fields
from .legacy.parameters import ParameterSpace
from .base import ForwardModelRejected


def _operator_derivatives(
    order: int, sigma: float, alpha: float, nu: float
) -> npt.NDArray[np.complex128]:
    """Port of RAM's ``deriv`` recurrence."""

    dh1 = np.empty(order, dtype=np.complex128)
    dh2 = np.empty(order, dtype=np.complex128)
    dh3 = np.empty(order, dtype=np.complex128)
    dh1[0] = 0.5j * sigma
    dh2[0] = alpha
    dh3[0] = -2.0 * nu
    exponent1 = -0.5
    exponent2 = -1.0
    exponent3 = -1.0
    for index in range(1, order):
        dh1[index] = dh1[index - 1] * exponent1
        dh2[index] = dh2[index - 1] * exponent2
        dh3[index] = -nu * dh3[index - 1] * exponent3
        exponent1 -= 1.0
        exponent2 -= 1.0
        exponent3 -= 1.0

    derivatives = np.empty(order + 1, dtype=np.complex128)
    derivatives[0] = 1.0
    derivatives[1] = dh1[0] + dh2[0] + dh3[0]
    for degree in range(2, order + 1):
        value = dh1[degree - 1] + dh2[degree - 1] + dh3[degree - 1]
        for derivative in range(1, degree):
            value += (
                float(comb(degree - 1, derivative - 1))
                * (dh1[derivative - 1] + dh2[derivative - 1] + dh3[derivative - 1])
                * derivatives[degree - derivative]
            )
        derivatives[degree] = value
    return derivatives


def pade_coefficients(
    terms: int,
    stability_constraints: int,
    operator: int,
    reference_wavenumber: float,
    range_step: float,
    *, precision: str = "legacy",
) -> tuple[npt.NDArray[np.complexfloating], npt.NDArray[np.complexfloating]]:
    """Generate RAM's numerator and denominator Padé factors (``epade``)."""

    if terms < 1:
        raise ValueError("Padé terms must be positive")
    if not 0 <= stability_constraints <= 2:
        raise ValueError("RAM supports zero, one, or two stability constraints")
    if operator not in {1, 2}:
        raise ValueError("operator must be 1 (march) or 2 (self starter)")
    if precision == "extended":
        return _extended_pade_factors(terms,stability_constraints,operator,reference_wavenumber*range_step)
    if precision != "legacy":
        raise ValueError("Unknown RAMGeo Pade precision")
    order = 2 * terms
    sigma = reference_wavenumber * range_step
    nu, alpha = (0.0, 0.0) if operator == 1 else (1.0, -0.25)
    derivatives = _operator_derivatives(order, sigma, alpha, nu)

    matrix = np.zeros((order, order), dtype=np.complex128)
    rhs = derivatives[1:].copy()
    for row_number in range(1, order + 1):
        if 2 * row_number - 1 <= order:
            matrix[row_number - 1, 2 * row_number - 2] = factorial(row_number)
        for column_number in range(1, row_number + 1):
            if 2 * column_number <= order:
                matrix[row_number - 1, 2 * column_number - 1] = (
                    -float(comb(row_number, column_number))
                    * factorial(column_number)
                    * derivatives[row_number - column_number]
                )

    if stability_constraints >= 1:
        rhs[-1] = -1.0
        for term in range(1, terms + 1):
            matrix[-1, 2 * term - 2] = (-3.0) ** term
            matrix[-1, 2 * term - 1] = 0.0
    if stability_constraints >= 2:
        rhs[-2] = -1.0
        for term in range(1, terms + 1):
            matrix[-2, 2 * term - 2] = (-1.5) ** term
            matrix[-2, 2 * term - 1] = 0.0

    solution = np.linalg.solve(matrix, rhs)
    numerator = np.concatenate(
        ([1.0 + 0.0j], solution[0::2])
    )
    denominator = np.concatenate(
        ([1.0 + 0.0j], solution[1::2])
    )
    numerator_roots = np.roots(numerator[::-1])
    denominator_roots = np.roots(denominator[::-1])
    return (
        np.asarray(-1.0 / numerator_roots, dtype=np.complex64),
        np.asarray(-1.0 / denominator_roots, dtype=np.complex64),
    )


def _extended_pade_factors(terms,constraints,operator,sigma):
    """Solve normalized Taylor matching at 90 digits; polish roots before cast.

    High-order derivative equations exceed double-precision conditioning.
    g'=h*g gives Taylor coefficients without differentiating large factorials.
    Legacy callers retain the original recurrence and complex64 factors.
    """
    import mpmath as mp
    from scipy.optimize import linear_sum_assignment
    mp=mp.mp.clone()
    with mp.workdps(90):
        order=2*terms
        alpha,nu=(mp.mpf(0),0) if operator==1 else (mp.mpf("-.25"),1)
        coefficients=[mp.mpc(1)];log_derivative=[];binomial=mp.mpf(1)
        for degree in range(order):
            log_derivative.append(mp.j*mp.mpf(sigma)*binomial/2+alpha*(-1)**degree-2*nu)
            coefficients.append(sum(log_derivative[j]*coefficients[degree-j] for j in range(degree+1))/(degree+1))
            binomial*=(-mp.mpf(".5")-degree)/(degree+1)
        matrix=mp.matrix(order,order);rhs=mp.matrix(coefficients[1:])
        for degree in range(1,order+1):
            for term in range(1,terms+1):
                if degree==term:matrix[degree-1,2*term-2]=1
                if degree>=term:matrix[degree-1,2*term-1]=-coefficients[degree-term]
        for index,x in enumerate((-3,-1.5)[:constraints]):
            for term in range(1,terms+1):
                matrix[order-1-index,2*term-2]=mp.mpf(x)**term
                matrix[order-1-index,2*term-1]=0
            rhs[order-1-index]=-1
        solution=mp.lu_solve(matrix,rhs)
        def factors(offset):
            polynomial=[mp.mpc(1)]+[solution[2*i+offset] for i in range(terms)]
            descending=polynomial[::-1]
            derivative=[descending[i]*(terms-i) for i in range(terms)]
            seeds=np.roots(np.asarray([complex(v) for v in descending]))
            roots=[]
            try:
                for seed in seeds:
                    value=mp.findroot(lambda z:mp.polyval(descending,z),mp.mpc(complex(seed)),
                        df=lambda z:mp.polyval(derivative,z),solver="newton",tol=mp.mpf("1e-65"),maxsteps=100)
                    if any(abs(value-old)<mp.mpf("1e-40") for old in roots):
                        raise ValueError("Polishing collapsed distinct Pade roots")
                    roots.append(value)
            except (ValueError,ZeroDivisionError):
                # Clustered roots can share a Newton basin. Solve them together
                # using the library's simultaneous arbitrary-precision method.
                roots=mp.polyroots(descending,maxsteps=1000,extraprec=80,cleanup=False,
                    roots_init=[mp.mpc(complex(seed)) for seed in seeds])
            if len(roots)!=terms or any(abs(a-b)<mp.mpf("1e-40") for i,a in enumerate(roots) for b in roots[i+1:]):
                raise FloatingPointError("Extended RAMGeo Pade factorization has duplicate or missing roots")
            return np.asarray([complex(-1/v) for v in roots],dtype=np.complex128)
        numerator,denominator=factors(0),factors(1)
    # Rational factors commute for an RI operator. Pair nearby coefficients
    # to reduce intermediate amplification without changing the rational map.
    _,columns=linear_sum_assignment(abs(numerator[:,None]-denominator[None,:]))
    return numerator,denominator[columns]


@dataclass
class RamGeoProperty:
    depths: npt.NDArray[np.float64]
    values: npt.NDArray[np.float64]


@dataclass
class RamGeoProfile:
    start_range: float
    properties: tuple[
        RamGeoProperty, RamGeoProperty, RamGeoProperty, RamGeoProperty
    ]


@dataclass(frozen=True)
class RamGeoAcousticProfile:
    water_speed: npt.NDArray[np.float64]
    bottom_speed: npt.NDArray[np.float64]
    bottom_density: npt.NDArray[np.float64]
    attenuation: npt.NDArray[np.float64]
    water_wavenumber_squared: npt.NDArray[np.float64]
    bottom_wavenumber_squared: npt.NDArray[np.complex128]
    water_factor: npt.NDArray[np.float64]
    bottom_factor: npt.NDArray[np.float64]


@dataclass(frozen=True)
class RamGeoMatrices:
    lower_left: npt.NDArray[np.complex128]
    diagonal: npt.NDArray[np.complex128]
    upper_right: npt.NDArray[np.complex128]
    rhs_left: npt.NDArray[np.complex128]
    rhs_diagonal: npt.NDArray[np.complex128]
    rhs_right: npt.NDArray[np.complex128]
    factor_left: npt.NDArray[np.float64]
    factor_center: npt.NDArray[np.float64]
    factor_right: npt.NDArray[np.float64]
    wavenumber_squared: npt.NDArray[np.complex128]
    bottom_index: int
    nz: int
    interface_scheme: str = "legacy"


@dataclass
class RamGeoEnvironment:
    frequencies: npt.NDArray[np.float64]
    source_depth: float
    minimum_range: float
    maximum_range: float
    receiver_range_step: float
    propagation_range_step: float
    maximum_depth: float
    depth_step: float
    receiver_depth_stride: int
    receiver_minimum_depth: float
    receiver_maximum_depth: float
    reference_sound_speed: float
    pade_terms: int
    stability_constraints: int
    stability_range: float
    bathymetry_ranges: npt.NDArray[np.float64]
    bathymetry_depths: npt.NDArray[np.float64]
    profiles: list[RamGeoProfile]
    eof_coefficients: npt.NDArray[np.float64]
    eof_basis: EofBasis | None = None

    @property
    def receiver_ranges(self) -> npt.NDArray[np.float64]:
        if self.receiver_range_step <= 0:
            return np.asarray([self.minimum_range], dtype=np.float64)
        count = int(
            (self.maximum_range - self.minimum_range)
            / self.receiver_range_step
            + 1
        )
        count = max(1, count)
        return self.minimum_range + self.receiver_range_step * np.arange(count)

    @property
    def receiver_depths(self) -> npt.NDArray[np.float64]:
        first_index = int(self.receiver_minimum_depth / self.depth_step + 0.5)
        first = self.depth_step * first_index
        last = self.depth_step * int(
            self.receiver_maximum_depth / self.depth_step + 0.5
        )
        count = int(
            (last - first)
            / (self.depth_step * self.receiver_depth_stride)
        ) + 1
        return first + self.depth_step * self.receiver_depth_stride * np.arange(
            count
        )

    def with_parameters(
        self, space: ParameterSpace, values: Sequence[float]
    ) -> "RamGeoEnvironment":
        """Return a copied environment with ``ramgeointer.f`` mappings applied."""

        if len(values) != len(space.parameters):
            raise ValueError("parameter vector has the wrong length")
        updated = deepcopy(self)
        for spec, value in zip(space.parameters, values):
            physical = spec.physical_index
            numeric_value = float(value)
            if physical == 11:
                layer = spec.layer_index - 1
                if not 0 <= layer < len(updated.eof_coefficients):
                    raise IndexError("RAMGeo EOF coefficient is outside the model")
                updated.eof_coefficients[layer] = numeric_value
            else:
                updated._assign_physical(
                    physical,
                    spec.layer_index,
                    spec.third_index,
                    numeric_value,
                )
        if updated.eof_basis is not None:
            eof_values = updated.eof_basis.evaluate(updated.eof_coefficients)
            for target, numeric_value in zip(
                updated.eof_basis.targets, eof_values
            ):
                updated._assign_physical(
                    target.physical_index,
                    target.layer_index,
                    target.third_index,
                    float(numeric_value),
                )
        return updated

    def with_eof_basis(
        self,
        basis: EofBasis,
        amplitudes: npt.ArrayLike | None = None,
    ) -> "RamGeoEnvironment":
        """Attach an EOF basis and initialize its modal amplitudes."""

        updated = deepcopy(self)
        updated.eof_basis = basis
        values = (
            basis.starting_amplitudes
            if amplitudes is None
            else np.asarray(amplitudes, dtype=np.float64)
        )
        if values.shape != (basis.mode_count,):
            raise ValueError("RAMGeo EOF amplitude count does not match the basis")
        updated.eof_coefficients = values.copy()
        return updated

    def _assign_physical(
        self,
        physical: int,
        layer_index: int,
        third_index: int | None,
        numeric_value: float,
    ) -> None:
        layer = layer_index - 1
        profile_index = 0 if third_index is None else third_index - 1
        if physical in {1, 2, 3, 4, 5, 6, 7, 10}:
            if not 0 <= profile_index < len(self.profiles):
                raise IndexError("RAMGeo profile index is outside the model")
            property_index = {
                1: 0,
                2: 1,
                3: 2,
                4: 3,
                5: 0,
                6: 1,
                7: 2,
                10: 3,
            }[physical]
            target = self.profiles[profile_index].properties[property_index]
            array = (
                target.values
                if physical in {1, 2, 3, 4}
                else target.depths
            )
            if not 0 <= layer < len(array):
                raise IndexError("RAMGeo property layer is outside the model")
            array[layer] = numeric_value
        elif physical == 8:
            self.source_depth = numeric_value
        elif physical == 9:
            self.minimum_range = numeric_value
        elif physical == 12:
            if not 0 <= layer < len(self.bathymetry_depths):
                raise IndexError("RAMGeo bathymetry point is outside the model")
            self.bathymetry_depths[layer] = numeric_value
        elif physical == 13:
            if not 0 <= layer < len(self.bathymetry_ranges):
                raise IndexError("RAMGeo bathymetry point is outside the model")
            self.bathymetry_ranges[layer] = numeric_value
        else:
            raise ValueError(f"unsupported RAMGeo physical parameter {physical}")


@dataclass(frozen=True)
class ParsedRamGeo:
    environment: RamGeoEnvironment
    next_record: int


def interpolate_ramgeo_property(
    property_data: RamGeoProperty,
    maximum_depth: float,
    depth_step: float,
) -> npt.NDArray[np.float64]:
    """Interpolate one profile onto RAM's 1-based ``nz+2`` depth grid."""

    if depth_step <= 0 or maximum_depth <= 0:
        raise ValueError("RAMGeo depth grid must be positive")
    if len(property_data.depths) != len(property_data.values):
        raise ValueError("profile depth/value lengths differ")
    if len(property_data.depths) == 0:
        raise ValueError("profile property is empty")
    nz = int(maximum_depth / depth_step - 0.5)
    size = nz + 2
    control_indices: list[int] = []
    control_values: list[float] = []
    for depth, value in zip(property_data.depths, property_data.values):
        fortran_index = int(float(depth) / depth_step + 1.5)
        if float(depth) == maximum_depth:
            fortran_index -= 1
        zero_based = fortran_index - 1
        zero_based = min(max(zero_based, 0), size - 1)
        if not control_indices and zero_based != 0:
            control_indices.append(0)
            control_values.append(float(value))
        if control_indices and zero_based == control_indices[-1]:
            zero_based = min(zero_based + 1, size - 1)
        control_indices.append(zero_based)
        control_values.append(float(value))
    if control_indices[-1] != size - 1:
        control_indices.append(size - 1)
        control_values.append(control_values[-1])

    grid = np.empty(size, dtype=np.float64)
    for segment in range(1, len(control_indices)):
        start, stop = control_indices[segment - 1 : segment + 1]
        start_value, stop_value = control_values[segment - 1 : segment + 1]
        if stop <= start:
            continue
        grid[start : stop + 1] = np.linspace(
            start_value, stop_value, stop - start + 1
        )
    grid[: control_indices[0] + 1] = control_values[0]
    return grid


def build_ramgeo_acoustic_profile(
    environment: RamGeoEnvironment,
    profile_index: int,
    frequency: float,
) -> RamGeoAcousticProfile:
    """Port the profile interpolation and derived arrays from ``profl``."""

    if not 0 <= profile_index < len(environment.profiles):
        raise IndexError("RAMGeo profile index is outside the model")
    profile = environment.profiles[profile_index]
    interpolated = [
        interpolate_ramgeo_property(
            property_data, environment.maximum_depth, environment.depth_step
        )
        for property_data in profile.properties
    ]
    water_speed, bottom_speed, density, attenuation = interpolated
    omega = 2.0 * np.pi * frequency
    k0 = omega / environment.reference_sound_speed
    eta = 1.0 / (40.0 * np.pi * np.log10(np.e))
    water_squared = (omega / water_speed) ** 2 - k0**2
    bottom_squared = (
        (omega / bottom_speed) * (1.0 + 1j * eta * attenuation)
    ) ** 2 - k0**2
    return RamGeoAcousticProfile(
        water_speed=water_speed,
        bottom_speed=bottom_speed,
        bottom_density=density,
        attenuation=attenuation,
        water_wavenumber_squared=water_squared,
        bottom_wavenumber_squared=bottom_squared,
        water_factor=np.sqrt(water_speed / environment.reference_sound_speed),
        bottom_factor=np.sqrt(
            density * bottom_speed / environment.reference_sound_speed
        ),
    )


def build_ramgeo_matrices(
    acoustic: RamGeoAcousticProfile,
    *,
    bottom_index: int,
    depth_step: float,
    reference_wavenumber: float,
    numerator: npt.ArrayLike,
    denominator: npt.ArrayLike,
    interface_scheme: str = "legacy",
) -> tuple[RamGeoMatrices, npt.NDArray[np.float64]]:
    """Build and decompose the initial RAM tridiagonal matrices."""

    matrices = _update_ramgeo_matrices(
        None,
        acoustic,
        bottom_index=bottom_index,
        depth_step=depth_step,
        reference_wavenumber=reference_wavenumber,
        numerator=numerator,
        denominator=denominator,
        interface_scheme=interface_scheme,
    )
    return matrices, matrices.factor_right


def update_ramgeo_matrices(
    matrices: RamGeoMatrices,
    acoustic: RamGeoAcousticProfile,
    *,
    bottom_index: int,
    depth_step: float,
    reference_wavenumber: float,
    numerator: npt.ArrayLike,
    denominator: npt.ArrayLike,
    rebuild_profile: bool = False,
    interface_scheme: str = "legacy",
) -> tuple[RamGeoMatrices, npt.NDArray[np.float64]]:
    """Port RAMGeo's incremental ``matrc`` bathymetry/profile update.

    A profile or Padé-coefficient change requires a full matrix rebuild.
    Otherwise, the bottom arrays are shifted in the same direction and order as
    the original Fortran for an upslope or downslope bathymetry change.
    """

    previous = None if rebuild_profile else matrices
    updated = _update_ramgeo_matrices(
        previous,
        acoustic,
        bottom_index=bottom_index,
        depth_step=depth_step,
        reference_wavenumber=reference_wavenumber,
        numerator=numerator,
        denominator=denominator,
        interface_scheme=interface_scheme,
    )
    return updated, updated.factor_right


def _update_ramgeo_matrices(
    previous: RamGeoMatrices | None,
    acoustic: RamGeoAcousticProfile,
    *,
    bottom_index: int,
    depth_step: float,
    reference_wavenumber: float,
    numerator: npt.ArrayLike,
    denominator: npt.ArrayLike,
    interface_scheme: str = "legacy",
) -> RamGeoMatrices:
    if interface_scheme not in {"legacy","nodal-fluid"}:
        raise ValueError("Unknown RAMGeo interface scheme")
    if interface_scheme == "nodal-fluid":
        for values in (acoustic.bottom_speed,acoustic.bottom_density,acoustic.attenuation):
            if not np.all(values==values[0]):
                raise ValueError("Nodal-fluid RAMGeo requires a homogeneous bottom")
        if previous is not None and previous.bottom_index != bottom_index:
            raise ValueError("Nodal-fluid RAMGeo does not support moving bottom interfaces")
    pd1 = np.asarray(numerator, dtype=np.complex128)
    pd2 = np.asarray(denominator, dtype=np.complex128)
    if pd1.ndim != 1 or pd1.shape != pd2.shape:
        raise ValueError("Padé numerator and denominator shapes differ")
    size = len(acoustic.water_speed)
    nz = size - 2
    if not 2 <= bottom_index <= nz:
        raise ValueError("bottom_index must lie in RAM's [2, nz] interval")
    terms = len(pd1)
    # Each RI solve visits depth nodes for one Pade factor at a time.
    # Column storage keeps that traversal contiguous without changing algebra.
    matrix_order = "F" if interface_scheme == "nodal-fluid" else "C"
    if previous is None:
        f1 = np.empty(size, dtype=np.float64)
        f2 = np.empty(size, dtype=np.float64)
        f3 = np.empty(size, dtype=np.float64)
        ksq = np.empty(size, dtype=np.complex128)
        r1 = np.zeros((size, terms), dtype=np.complex128, order=matrix_order)
        r2 = np.zeros((size, terms), dtype=np.complex128, order=matrix_order)
        r3 = np.zeros((size, terms), dtype=np.complex128, order=matrix_order)
        s1 = np.zeros((size, terms), dtype=np.complex128, order=matrix_order)
        s2 = np.zeros((size, terms), dtype=np.complex128, order=matrix_order)
        s3 = np.zeros((size, terms), dtype=np.complex128, order=matrix_order)
        matrix_start = 1
        old_bottom_index = bottom_index
        water_stop = bottom_index
        f1[:water_stop] = 1.0 / acoustic.water_factor[:water_stop]
        f2[:water_stop] = 1.0
        f3[:water_stop] = acoustic.water_factor[:water_stop]
        ksq[:water_stop] = acoustic.water_wavenumber_squared[:water_stop]
        bottom_count = size - water_stop
        f1[water_stop:] = (
            acoustic.bottom_density[:bottom_count]
            / acoustic.bottom_factor[:bottom_count]
        )
        f2[water_stop:] = 1.0 / acoustic.bottom_density[:bottom_count]
        f3[water_stop:] = acoustic.bottom_factor[:bottom_count]
        ksq[water_stop:] = acoustic.bottom_wavenumber_squared[:bottom_count]
    else:
        if previous.interface_scheme != interface_scheme:
            raise ValueError("RAMGeo interface scheme changed without a rebuild")
        if previous.nz != nz:
            raise ValueError("RAMGeo matrix and acoustic depth grids differ")
        if previous.lower_left.shape != (size, terms):
            raise ValueError("RAMGeo Padé term count changed without a rebuild")
        f1 = previous.factor_left.copy()
        f2 = previous.factor_center.copy()
        f3 = previous.factor_right.copy()
        ksq = previous.wavenumber_squared.copy()
        r1 = previous.lower_left.copy(order=matrix_order)
        r2 = previous.diagonal.copy(order=matrix_order)
        r3 = previous.upper_right.copy(order=matrix_order)
        s1 = previous.rhs_left.copy(order=matrix_order)
        s2 = previous.rhs_diagonal.copy(order=matrix_order)
        s3 = previous.rhs_right.copy(order=matrix_order)
        old_bottom_index = previous.bottom_index
        if bottom_index > old_bottom_index:
            # Fortran copies downward from nz+2 to iz+1 (0-based nz+1..bottom_index).
            matrix_start = old_bottom_index - 1
            shift = bottom_index - old_bottom_index
            for index in range(nz + 1, bottom_index - 1, -1):
                source = index - shift
                f1[index] = f1[source]
                f2[index] = f2[source]
                f3[index] = f3[source]
                ksq[index] = ksq[source]
            water_slice = slice(old_bottom_index, bottom_index)
            f1[water_slice] = 1.0 / acoustic.water_factor[water_slice]
            f2[water_slice] = 1.0
            f3[water_slice] = acoustic.water_factor[water_slice]
            ksq[water_slice] = acoustic.water_wavenumber_squared[water_slice]
        elif bottom_index < old_bottom_index:
            # Shift upward from old_bottom_index..nz+1 into bottom_index..nz+1-shift,
            # then replenish deep absorbing bottom layers without touching water nodes.
            matrix_start = bottom_index - 1
            shift = old_bottom_index - bottom_index
            for index in range(bottom_index, nz + 2 - shift):
                source = index + shift
                f1[index] = f1[source]
                f2[index] = f2[source]
                f3[index] = f3[source]
                ksq[index] = ksq[source]
            for index in range(nz + 2 - shift, nz + 2):
                bottom_offset = index - bottom_index
                f1[index] = (
                    acoustic.bottom_density[bottom_offset]
                    / acoustic.bottom_factor[bottom_offset]
                )
                f2[index] = 1.0 / acoustic.bottom_density[bottom_offset]
                f3[index] = acoustic.bottom_factor[bottom_offset]
                ksq[index] = acoustic.bottom_wavenumber_squared[bottom_offset]
        else:
            return previous
    a1 = reference_wavenumber**2 / 6.0
    a2 = 4.0 * a1
    a3 = a1
    cfact = 0.5 / depth_step**2
    dfact = 1.0 / 12.0

    # Fortran i=i1..nz+1 maps to Python matrix_start..nz inclusive.
    for index in range(matrix_start, nz + 1):
        c1 = cfact * f1[index] * (f2[index - 1] + f2[index]) * f3[index - 1]
        c2 = (
            -cfact
            * f1[index]
            * (f2[index - 1] + 2.0 * f2[index] + f2[index + 1])
            * f3[index]
        )
        c3 = cfact * f1[index] * (f2[index] + f2[index + 1]) * f3[index + 1]
        d1 = c1 + dfact * (ksq[index - 1] + ksq[index])
        d2 = c2 + dfact * (
            ksq[index - 1] + 6.0 * ksq[index] + ksq[index + 1]
        )
        d3 = c3 + dfact * (ksq[index] + ksq[index + 1])
        aa1,aa2,aa3=a1,a2,a3
        if interface_scheme == "nodal-fluid":
            aa1,aa2,aa3,d1,d2,d3 = nodal_fluid_stencil(index,bottom_index,depth_step,
                reference_wavenumber,f3,ksq,acoustic.bottom_density[0])
        r1[index] = aa1 + pd2 * d1
        r2[index] = aa2 + pd2 * d2
        r3[index] = aa3 + pd2 * d3
        s1[index] = aa1 + pd1 * d1
        s2[index] = aa2 + pd1 * d2
        s3[index] = aa3 + pd1 * d3

    interface = bottom_index  # Fortran iz+1 converted to zero-based.
    for term in range(terms):
        for index in range(matrix_start, bottom_index):
            factor = 1.0 / (
                r2[index, term]
                - r1[index, term] * r3[index - 1, term]
            )
            r1[index, term] *= factor
            r3[index, term] *= factor
            s1[index, term] *= factor
            s2[index, term] *= factor
            s3[index, term] *= factor
        for index in range(nz, bottom_index, -1):
            factor = 1.0 / (
                r2[index, term]
                - r3[index, term] * r1[index + 1, term]
            )
            r1[index, term] *= factor
            r3[index, term] *= factor
            s1[index, term] *= factor
            s2[index, term] *= factor
            s3[index, term] *= factor
        r2[interface, term] -= (
            r1[interface, term] * r3[interface - 1, term]
            + r3[interface, term] * r1[interface + 1, term]
        )
        r2[interface, term] = 1.0 / r2[interface, term]

    return RamGeoMatrices(
        lower_left=r1,
        diagonal=r2,
        upper_right=r3,
        rhs_left=s1,
        rhs_diagonal=s2,
        rhs_right=s3,
        factor_left=f1,
        factor_center=f2,
        factor_right=f3,
        wavenumber_squared=ksq,
        bottom_index=bottom_index,
        nz=nz,
        interface_scheme=interface_scheme,
    )


def nodal_fluid_stencil(index,bottom_index,dz,k0,factor,q,bottom_density):
    """Compact pressure/normal-velocity matching at the physical bottom node.

    Expanding each side's exact sine/cosine Dirichlet-to-Neumann map gives
    the 1/6,1/3 compact masses. Convert pressure back to RAM's u=p/factor.
    Away from the interface use the fourth-order Numerov mass (1,10,1)/12.
    The first sediment row uses sediment coefficients on both neighbors.
    """
    left_scale=factor[index-1]/factor[index]
    right_scale=factor[index+1]/factor[index]
    if index == bottom_index-1 and not (bottom_density==1. and q[index]==q[index+1]):
        rho=bottom_density
        return (k0*k0/6*left_scale,k0*k0*(1+1/rho)/3,k0*k0/(6*rho)*right_scale,
            (1/dz**2+q[index]/6)*left_scale,
            -(1+1/rho)/dz**2+(q[index]+q[index+1]/rho)/3,
            (1/dz**2+q[index+1]/6)/rho*right_scale)
    left_q=q[index] if index == bottom_index else q[index-1]
    return (k0*k0/12*left_scale,10*k0*k0/12,k0*k0/12*right_scale,
        (1/dz**2+left_q/12)*left_scale,-2/dz**2+10*q[index]/12,
        (1/dz**2+q[index+1]/12)*right_scale)


def solve_ramgeo_step(
    matrices: RamGeoMatrices, field: npt.ArrayLike
) -> npt.NDArray[np.complex128]:
    """Apply every decomposed Padé factor as ``solvegeo`` does."""

    u = np.asarray(field, dtype=np.complex128).copy()
    if u.shape != (matrices.nz + 2,):
        raise ValueError("field length must equal nz+2")
    return _solve_ramgeo_arrays(u,matrices.nz,matrices.bottom_index,matrices.lower_left,
        matrices.diagonal,matrices.upper_right,matrices.rhs_left,matrices.rhs_diagonal,matrices.rhs_right)


@njit(cache=True,fastmath=False)
def _solve_ramgeo_arrays(u,nz,interface,lower_left,diagonal,upper_right,rhs_left,rhs_diagonal,rhs_right):
    """Compile the unchanged scalar elimination order, without fast-math."""
    tiny = 1.0e-30
    terms = lower_left.shape[1]
    work = np.zeros_like(u)
    for term in range(terms):
        for index in range(1, nz + 1):
            work[index] = (
                rhs_left[index, term] * u[index - 1]
                + rhs_diagonal[index, term] * u[index]
                + rhs_right[index, term] * u[index + 1]
                + tiny
            )
        for index in range(2, interface):
            work[index] = (
                work[index]
                - lower_left[index, term] * work[index - 1]
                + tiny
            )
        for index in range(nz - 1, interface, -1):
            work[index] = (
                work[index]
                - upper_right[index, term] * work[index + 1]
                + tiny
            )
        u[interface] = (
            work[interface]
            - lower_left[interface, term] * work[interface - 1]
            - upper_right[interface, term] * work[interface + 1]
        ) * diagonal[interface, term] + tiny
        for index in range(interface - 1, 0, -1):
            u[index] = (
                work[index]
                - upper_right[index, term] * u[index + 1]
                + tiny
            )
        for index in range(interface + 1, nz + 1):
            u[index] = (
                work[index]
                - lower_left[index, term] * u[index - 1]
                + tiny
            )
    return u


@njit(cache=True,fastmath=False)
def require_finite_ramgeo_field(field,frequency,current_range,range_step,pade_terms):
    limit=np.sqrt(np.finfo(np.float64).max/2.)
    for value in field:
        if not np.isfinite(value.real) or not np.isfinite(value.imag) or abs(value)>limit:
            raise FloatingPointError("RAMGeo field diverged at frequency/range/step/Pade terms",frequency,current_range,range_step,pade_terms)


def initialize_ramgeo_field(
    environment: RamGeoEnvironment,
    acoustic: RamGeoAcousticProfile,
    *,
    frequency: float,
    bottom_index: int,
    range_step: float,
    interface_scheme: str = "legacy",
    pade_precision: str = "legacy",
) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.float64]]:
    """Generate RAM's smoothed delta-function self-starter."""

    omega = 2.0 * np.pi * frequency
    k0 = omega / environment.reference_sound_speed
    size = len(acoustic.water_speed)
    field = np.zeros(size, dtype=np.complex128)
    source_position = 1.0 + environment.source_depth / environment.depth_step
    source_index_fortran = int(source_position)
    fraction = source_position - source_index_fortran
    source_index = source_index_fortran - 1
    if not 0 <= source_index < size - 1:
        raise ValueError("source depth lies outside the RAMGeo depth grid")
    scale = np.sqrt(2.0 * np.pi / k0) / environment.depth_step
    field[source_index] = (
        (1.0 - fraction)
        * scale
        / acoustic.water_factor[source_index]
    )
    field[source_index + 1] = (
        fraction * scale / acoustic.water_factor[source_index]
    )

    smoothing, f3 = build_ramgeo_matrices(
        acoustic,
        bottom_index=bottom_index,
        depth_step=environment.depth_step,
        reference_wavenumber=k0,
        numerator=[0.0],
        denominator=[-1.0],
        interface_scheme=interface_scheme,
    )
    field = solve_ramgeo_step(smoothing, field)
    field = solve_ramgeo_step(smoothing, field)
    numerator, denominator = pade_coefficients(
        environment.pade_terms,
        environment.stability_constraints,
        2,
        k0,
        range_step,
        precision=pade_precision,
    )
    starter, f3 = build_ramgeo_matrices(
        acoustic,
        bottom_index=bottom_index,
        depth_step=environment.depth_step,
        reference_wavenumber=k0,
        numerator=numerator,
        denominator=denominator,
        interface_scheme=interface_scheme,
    )
    return solve_ramgeo_step(starter, field), f3


class RamGeoForwardModel:
    """Pure-Python RAMGeo forward model with range-dependent updates."""

    name = "ramgeo"

    def __init__(
        self,
        environment: RamGeoEnvironment,
        parameters: ParameterSpace,
        *,
        legacy_depth_offset: bool = False,
    ) -> None:
        self.environment = environment
        self.parameters = parameters
        self.legacy_depth_offset = bool(legacy_depth_offset)

    def initialize(self) -> None:
        if len(self.environment.bathymetry_ranges) < 2:
            raise ValueError("RAMGeo bathymetry requires a terminal range point")
        if len(self.environment.profiles) < 1:
            raise ValueError("RAMGeo requires at least one acoustic profile")

    def predict(
        self, parameters: Sequence[float], *, receiver_depths_m: npt.ArrayLike | None = None,
        interface_scheme: str = "legacy",
        startup_range_step_m: float | None = None, startup_range_m: float | None = None,
        pade_precision: str = "legacy",
        max_cached_march_matrices: int | None = None,
        max_matrix_state_mib: float | None = None,
        legacy_depth_offset: bool | None = None,
    ) -> npt.NDArray[np.complex128]:
        """March at physical grid nodes (`k = rint(z / dz)`), or legacy `k - 1` when requested."""
        try:
            return self._predict_checked(
                parameters,
                receiver_depths_m=receiver_depths_m,
                interface_scheme=interface_scheme,
                startup_range_step_m=startup_range_step_m,
                startup_range_m=startup_range_m,
                pade_precision=pade_precision,
                max_cached_march_matrices=max_cached_march_matrices,
                max_matrix_state_mib=max_matrix_state_mib,
                legacy_depth_offset=legacy_depth_offset,
            )
        except ForwardModelRejected:
            raise
        except ValueError as error:
            raise ForwardModelRejected(str(error)) from error

    def _predict_checked(
        self, parameters: Sequence[float], *, receiver_depths_m: npt.ArrayLike | None = None,
        interface_scheme: str = "legacy",
        startup_range_step_m: float | None = None, startup_range_m: float | None = None,
        pade_precision: str = "legacy",
        max_cached_march_matrices: int | None = None,
        max_matrix_state_mib: float | None = None,
        legacy_depth_offset: bool | None = None,
    ) -> npt.NDArray[np.complex128]:
        self.last_run_diagnostics = None
        environment = self.environment.with_parameters(
            self.parameters, parameters
        )
        from .ramgeo_cache import matrix_retention_plan, MarchMatrixCache
        cache_plan=matrix_retention_plan(environment.maximum_depth,environment.depth_step,environment.pade_terms,
            max_cached_march_matrices,max_matrix_state_mib)
        cache_diagnostics=[]
        adaptive_startup = startup_range_step_m is not None or startup_range_m is not None
        if adaptive_startup:
            if interface_scheme != "nodal-fluid":
                raise ValueError("RAMGeo fine startup requires the RI nodal-fluid interface")
            if startup_range_step_m is None or startup_range_m is None:
                raise ValueError("RAMGeo startup_range_step_m and startup_range_m must be specified together")
            if not np.isfinite(startup_range_step_m) or not np.isfinite(startup_range_m) or not 0 < startup_range_step_m <= environment.minimum_range or startup_range_m < startup_range_step_m:
                raise ValueError("RAMGeo startup controls require finite positive startup step <= first receiver range and startup range >= startup step")
        if interface_scheme == "nodal-fluid":
            if len(environment.profiles)!=1 or not np.all(environment.bathymetry_depths==environment.bathymetry_depths[0]):
                raise ValueError("Nodal-fluid RAMGeo requires a range-independent flat bottom")
            if not 0 < environment.source_depth < environment.bathymetry_depths[0]:
                raise ValueError("Nodal-fluid RAMGeo source must lie inside the water column")
            node=environment.bathymetry_depths[0]/environment.depth_step
            if not np.isclose(node,round(node),atol=1e-9,rtol=0):
                raise ValueError("Nodal-fluid RAMGeo bottom must lie on a depth node")
        receiver_ranges = environment.receiver_ranges
        receiver_depths = environment.receiver_depths if receiver_depths_m is None else np.asarray(receiver_depths_m,dtype=np.float64)
        if receiver_depths.ndim != 1 or receiver_depths.size == 0 or not np.isfinite(receiver_depths).all():
            raise ValueError("RAMGeo receiver depths must be non-empty finite one-dimensional samples")
        node_positions = receiver_depths / environment.depth_step
        if receiver_depths_m is not None and not np.allclose(node_positions,np.rint(node_positions),atol=1e-9,rtol=0):
            raise ValueError("RAMGeo physical receiver depths must lie on the depth grid")
        use_legacy_offset = self.legacy_depth_offset if legacy_depth_offset is None else bool(legacy_depth_offset)
        depth_indices = np.rint(node_positions).astype(int) - (
            1 if (receiver_depths_m is None and use_legacy_offset) else 0
        )
        response = np.empty(
            (
                len(environment.frequencies),
                len(receiver_depths),
                len(receiver_ranges),
            ),
            dtype=np.complex128,
        )
        minimum_range = environment.minimum_range
        maximum_range = (
            environment.minimum_range
            if len(receiver_ranges) == 1
            else environment.maximum_range
        )
        divisor = int(
            minimum_range / environment.propagation_range_step
        )
        if divisor < 1:
            raise ValueError(
                "minimum range must exceed the propagation range step"
            )
        base_range_step = minimum_range / divisor

        for frequency_index, frequency in enumerate(environment.frequencies):
            range_step = startup_range_step_m if adaptive_startup else base_range_step
            profile_index = 0
            acoustic = build_ramgeo_acoustic_profile(
                environment, profile_index, frequency
            )
            nz = len(acoustic.water_speed) - 2
            if np.any(depth_indices<1) or np.any(depth_indices>nz):
                raise ValueError("RAMGeo receiver depths must lie inside the active depth grid")
            bottom_index = int(
                1.0
                + environment.bathymetry_depths[0] / environment.depth_step
            )
            bottom_index = min(max(2, bottom_index), nz)
            field, f3 = initialize_ramgeo_field(
                environment,
                acoustic,
                frequency=frequency,
                bottom_index=bottom_index,
                range_step=range_step,
                interface_scheme=interface_scheme,
                pade_precision=pade_precision,
            )
            require_finite_ramgeo_field(field,frequency,range_step,range_step,environment.pade_terms)
            omega = 2.0 * np.pi * frequency
            k0 = omega / environment.reference_sound_speed
            stability_constraints = environment.stability_constraints
            numerator, denominator = pade_coefficients(
                environment.pade_terms,
                stability_constraints,
                1,
                k0,
                range_step,
                precision=pade_precision,
            )
            matrices, f3 = build_ramgeo_matrices(
                acoustic,
                bottom_index=bottom_index,
                depth_step=environment.depth_step,
                reference_wavenumber=k0,
                numerator=numerator,
                denominator=denominator,
                interface_scheme=interface_scheme,
            )
            current_range = range_step
            bathymetry_index = 0
            stability_range = environment.stability_range
            if stability_range < range_step:
                stability_range = 2.0 * maximum_range
            output_index = 0
            # RI matrices are immutable during this solve. Cache only within
            # this frequency/environment, keyed by step and stability state.
            march_cache = MarchMatrixCache(cache_plan)
            march_cache.put((range_step,stability_constraints),(matrices,f3,numerator,denominator))
            while output_index < len(receiver_ranges):
                if current_range + 1e-7 >= receiver_ranges[output_index]:
                    phase = np.exp(1j*k0*current_range)/np.sqrt(current_range)
                    response[frequency_index,:,output_index] = field[depth_indices]*f3[depth_indices]*phase
                    output_index += 1
                    if output_index == len(receiver_ranges):
                        break
                if current_range >= maximum_range:
                    break
                if adaptive_startup:
                    desired_step = startup_range_step_m if current_range < startup_range_m - 1e-9 else base_range_step
                    step_limit = min(maximum_range,receiver_ranges[output_index]) - current_range
                    if current_range < startup_range_m - 1e-9:
                        step_limit = min(step_limit,startup_range_m-current_range)
                    desired_step = min(desired_step,step_limit)
                    if desired_step <= 0:
                        raise RuntimeError("RAMGeo startup march cannot make positive progress")
                    if desired_step != range_step:
                        key=(desired_step,stability_constraints)
                        state=march_cache.get(key)
                        if state is None:
                            numerator,denominator=pade_coefficients(environment.pade_terms,stability_constraints,1,k0,desired_step,precision=pade_precision)
                            matrices,f3=build_ramgeo_matrices(acoustic,bottom_index=bottom_index,
                                depth_step=environment.depth_step,reference_wavenumber=k0,
                                numerator=numerator,denominator=denominator,interface_scheme=interface_scheme)
                            state=(matrices,f3,numerator,denominator)
                            march_cache.put(key,state)
                        matrices,f3,numerator,denominator=state
                        range_step=desired_step
                if (
                    bathymetry_index + 1
                    < len(environment.bathymetry_ranges) - 1
                    and current_range
                    >= environment.bathymetry_ranges[bathymetry_index + 1]
                ):
                    # The legacy code advances at most one segment per step.
                    bathymetry_index += 1
                left_range = environment.bathymetry_ranges[bathymetry_index]
                right_range = environment.bathymetry_ranges[
                    bathymetry_index + 1
                ]
                if right_range <= left_range:
                    raise ValueError(
                        "RAMGeo bathymetry ranges must be strictly increasing"
                    )
                fraction = (
                    current_range
                    + 0.5 * range_step
                    - left_range
                ) / (right_range - left_range)
                bottom_depth = (
                    environment.bathymetry_depths[bathymetry_index]
                    + fraction
                    * (
                        environment.bathymetry_depths[bathymetry_index + 1]
                        - environment.bathymetry_depths[bathymetry_index]
                    )
                )
                next_bottom_index = int(
                    1.0 + bottom_depth / environment.depth_step
                )
                next_bottom_index = min(max(2, next_bottom_index), nz)
                if next_bottom_index != bottom_index:
                    matrices, f3 = update_ramgeo_matrices(
                        matrices,
                        acoustic,
                        bottom_index=next_bottom_index,
                        depth_step=environment.depth_step,
                        reference_wavenumber=k0,
                        numerator=numerator,
                        denominator=denominator,
                        interface_scheme=interface_scheme,
                    )
                    bottom_index = next_bottom_index

                if (
                    profile_index + 1 < len(environment.profiles)
                    and current_range
                    >= environment.profiles[profile_index + 1].start_range
                ):
                    profile_index += 1
                    acoustic = build_ramgeo_acoustic_profile(
                        environment, profile_index, frequency
                    )
                    matrices, f3 = update_ramgeo_matrices(
                        matrices,
                        acoustic,
                        bottom_index=bottom_index,
                        depth_step=environment.depth_step,
                        reference_wavenumber=k0,
                        numerator=numerator,
                        denominator=denominator,
                        rebuild_profile=True,
                        interface_scheme=interface_scheme,
                    )

                if current_range >= stability_range:
                    stability_constraints = 0
                    stability_range = 2.0 * maximum_range
                    numerator, denominator = pade_coefficients(
                        environment.pade_terms,
                        stability_constraints,
                        1,
                        k0,
                        range_step,
                        precision=pade_precision,
                    )
                    matrices, f3 = update_ramgeo_matrices(
                        matrices,
                        acoustic,
                        bottom_index=bottom_index,
                        depth_step=environment.depth_step,
                        reference_wavenumber=k0,
                        numerator=numerator,
                        denominator=denominator,
                        rebuild_profile=True,
                        interface_scheme=interface_scheme,
                    )
                    if adaptive_startup:
                        march_cache.put((range_step,stability_constraints),(matrices,f3,numerator,denominator))
                field = solve_ramgeo_step(matrices, field)
                current_range += range_step
                require_finite_ramgeo_field(field,frequency,current_range,range_step,environment.pade_terms)
            if output_index != len(receiver_ranges):
                raise RuntimeError(
                    "RAMGeo march ended before all receiver ranges were sampled"
                )
            cache_diagnostics.append({'frequency_hz':float(frequency),**march_cache.diagnostics()})
        self.last_run_diagnostics={'march_matrix_cache':cache_diagnostics}
        if not np.all(np.isfinite(response)):
            raise ForwardModelRejected("RAMGeo produced a non-finite field")
        return response


def _required_values(
    records: Sequence[str], cursor: int, count: int, label: str
) -> tuple[list[float], int]:
    if cursor >= len(records):
        raise LegacyInputError(f"RAMGeo input ended before {label}")
    values = numeric_fields(records[cursor])
    if len(values) < count:
        raise LegacyInputError(f"RAMGeo {label} requires {count} values")
    return values, cursor + 1


def parse_ramgeo_records(records: Sequence[str]) -> ParsedRamGeo:
    """Parse records following the shared header as ``ramgeoinit.f:input`` does."""

    cursor = 0
    if not records:
        raise LegacyInputError("RAMGeo model section is empty")
    try:
        numeric_fields(records[0])
    except LegacyInputError:
        cursor += 1  # ignored RAM option line

    values, cursor = _required_values(records, cursor, 1, "frequency count")
    frequency_count = int(values[0])
    if frequency_count <= 0:
        raise LegacyInputError("negative RAMGeo frequency count is unsupported")
    values, cursor = _required_values(
        records, cursor, frequency_count, "frequencies"
    )
    frequencies = np.asarray(values[:frequency_count], dtype=np.float64)
    values, cursor = _required_values(records, cursor, 1, "source depth")
    source_depth = values[0]
    values, cursor = _required_values(records, cursor, 3, "receiver ranges")
    minimum_range, maximum_range, receiver_range_step = values[:3]
    values, cursor = _required_values(
        records, cursor, 1, "propagation range step"
    )
    propagation_range_step = values[0]
    values, cursor = _required_values(records, cursor, 3, "depth grid")
    maximum_depth, depth_step = values[:2]
    receiver_depth_stride = int(values[2])
    values, cursor = _required_values(records, cursor, 2, "receiver depths")
    receiver_minimum_depth, receiver_maximum_depth = values[:2]
    values, cursor = _required_values(records, cursor, 4, "solver controls")
    reference_sound_speed = values[0]
    pade_terms, stability_constraints = int(values[1]), int(values[2])
    stability_range = values[3]

    bathymetry_ranges: list[float] = []
    bathymetry_depths: list[float] = []
    while True:
        values, cursor = _required_values(records, cursor, 2, "bathymetry")
        if values[0] < 0:
            break
        bathymetry_ranges.append(values[0])
        bathymetry_depths.append(values[1])
    if not bathymetry_ranges:
        raise LegacyInputError("RAMGeo requires at least one bathymetry point")
    if bathymetry_ranges[-1] <= 200.0 * maximum_range:
        bathymetry_ranges.append(200.0 * maximum_range)
        bathymetry_depths.append(bathymetry_depths[-1])

    profiles: list[RamGeoProfile] = []
    next_profile_range = 0.0
    while True:
        properties: list[RamGeoProperty] = []
        for property_index in range(4):
            depths: list[float] = []
            property_values: list[float] = []
            while True:
                values, cursor = _required_values(
                    records, cursor, 2, f"profile property {property_index + 1}"
                )
                if values[0] < 0:
                    break
                depths.append(values[0])
                property_values.append(values[1])
            if not depths:
                raise LegacyInputError("RAMGeo profile property cannot be empty")
            properties.append(
                RamGeoProperty(
                    depths=np.asarray(depths, dtype=np.float64),
                    values=np.asarray(property_values, dtype=np.float64),
                )
            )
        profiles.append(
            RamGeoProfile(
                start_range=next_profile_range,
                properties=tuple(properties),  # type: ignore[arg-type]
            )
        )
        values, cursor = _required_values(records, cursor, 1, "profile range")
        next_profile_range = values[0]
        if next_profile_range < 0:
            break

    environment = RamGeoEnvironment(
        frequencies=frequencies,
        source_depth=source_depth,
        minimum_range=minimum_range,
        maximum_range=maximum_range,
        receiver_range_step=receiver_range_step,
        propagation_range_step=propagation_range_step,
        maximum_depth=maximum_depth,
        depth_step=depth_step,
        receiver_depth_stride=receiver_depth_stride,
        receiver_minimum_depth=receiver_minimum_depth,
        receiver_maximum_depth=receiver_maximum_depth,
        reference_sound_speed=reference_sound_speed,
        pade_terms=pade_terms,
        stability_constraints=stability_constraints,
        stability_range=stability_range,
        bathymetry_ranges=np.asarray(bathymetry_ranges, dtype=np.float64),
        bathymetry_depths=np.asarray(bathymetry_depths, dtype=np.float64),
        profiles=profiles,
        eof_coefficients=np.zeros(0, dtype=np.float64),
    )
    return ParsedRamGeo(environment=environment, next_record=cursor)
