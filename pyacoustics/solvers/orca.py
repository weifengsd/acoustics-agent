"""ORCA90 environment parsing and scalar-fluid synthesis."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import numpy.typing as npt
from scipy.special import airy, airye, hankel1

from .legacy.eof import EofBasis
from .legacy.legacy_io import LegacyInputError, numeric_fields
from .legacy.options import LegacyOptions
from .legacy.parameters import ParameterSpace
from .oases import (
    OasesLayer,
    OastEnvironment,
    _oas_downward_vertical,
    _complex_acoustic_wavenumber,
    _oast_acoustic_wavenumber,
    _oast_elastic_stack_receiver_state,
    _oast_layer_at_depth,
    _oast_state_from_bottom,
    _oast_state_from_surface,
    _oast_solid_basis,
    _oast_solid_wavenumber,
    _oast_top_fluid,
    _oast_validate_acoustic_layers,
    oast_acoustic_field,
)
from .base import ForwardModelRejected
from .snap import (
    SnapEnvironment,
    SnapOptions,
    snap_modal_field,
    solve_snap_modes,
)


@dataclass(frozen=True)
class _OrcaPekerisSheet:
    """Continuation state for one native ORCA Pekeris branch point.

    Native ORCA retains one sign per P/S vertical wavenumber while it follows
    its contour.  NumPy's square root is stateless, so this small object is
    the required building block for the remaining complex-root elastic path.
    It stays private until the full multi-layer state table is migrated.
    """

    branch_point: complex
    previous: complex | None = None
    sign: int = 1
    cut_point: complex | None = None
    crossings: int = 0
    lower_half_plane: bool = False

    def advance(
        self,
        horizontal: complex,
        *,
        contour_orientation: int = 1,
    ) -> tuple[complex, "_OrcaPekerisSheet"]:
        """Follow ORCA's ``cross_cut_pek`` rule to ``horizontal``.

        The returned value is ORCA's ``gami`` convention, namely ``i`` times
        the Pekeris vertical wavenumber.  The caller owns one instance for
        every independently continued P/S branch.
        """

        if contour_orientation not in {-1, 1}:
            raise ValueError("ORCA contour orientation must be -1 or 1")
        current = complex(horizontal)
        sign = self.sign
        previous = self.previous
        branch = self.branch_point
        cut_point = self.cut_point
        crossings = self.crossings
        if (
            previous is not None
            and (previous.real <= branch.real < current.real
                 or current.real <= branch.real < previous.real)
        ):
            delta = current - previous
            if delta.real != 0.0:
                crossing_imaginary = (
                    previous.imag
                    + (branch.real - previous.real)
                    * delta.imag
                    / delta.real
                )
                if crossing_imaginary > branch.imag:
                    sign = -sign
                    # ``cross_cut_pek`` records the endpoint on the side from
                    # which ``fix_path`` must resume.  In native ORCA this is
                    # selected by ``iiccw * Re(delk)``; retaining it in the
                    # immutable state makes an accepted crossing available to
                    # a later contour-reentry controller without letting a
                    # rejected Newton trial mutate path history.
                    cut_point = (
                        current
                        if contour_orientation * delta.real < 0.0
                        else previous
                    )
                    crossings += 1
        gamma = np.sqrt(branch**2 - current**2 + 0.0j)
        if current.real > branch.real and gamma.imag < 0.0:
            gamma = -gamma
        elif (
            self.lower_half_plane
            and current.real <= branch.real
            and gamma.real > 0.0
        ):
            # ``gami`` is not obtained by simply conjugating the principal
            # square root: conjugation reverses the ``i*gamma`` convention.
            # On the left of a lower-plane Pekeris point ORCA therefore uses
            # the companion root with negative real gamma.  This is most
            # visible for the shear branch of an elastic half-space, where
            # the principal root selects the incoming rather than outgoing
            # S wave.
            gamma = -gamma
        return 1j * sign * gamma, _OrcaPekerisSheet(
            branch_point=branch,
            previous=current,
            sign=sign,
            cut_point=cut_point,
            crossings=crossings,
            lower_half_plane=self.lower_half_plane,
        )


@dataclass(frozen=True)
class _OrcaElasticPekerisState:
    """P/S state plus the optional reference-fluid Pekeris branch.

    ORCA's ``iish`` table tracks the lower P/S halfspace sheets, while
    ``iish_ref`` independently tracks the fluid branch at the sound-speed
    reference.  The latter does not matter for the initial guided roots but
    becomes essential after a reference-wave cut crossing.
    """

    compressional: _OrcaPekerisSheet
    shear: _OrcaPekerisSheet
    reference: _OrcaPekerisSheet | None = None
    cut_snapshot: tuple[_OrcaPekerisSheet, _OrcaPekerisSheet] | None = None

    @classmethod
    def from_layer(
        cls,
        layer: OasesLayer,
        frequency: float,
        *,
        lower_half_plane: bool = False,
    ) -> "_OrcaElasticPekerisState":
        if layer.shear_speed <= 0.0:
            raise ValueError("ORCA elastic Pekeris state requires positive S speed")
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
        if lower_half_plane:
            compressional = np.conj(compressional)
            shear = np.conj(shear)
        return cls(
            compressional=_OrcaPekerisSheet(
                compressional,
                lower_half_plane=lower_half_plane,
            ),
            shear=_OrcaPekerisSheet(
                shear,
                lower_half_plane=lower_half_plane,
            ),
        )

    @classmethod
    def from_context(
        cls,
        context: "_OrcaElasticModalContext",
        frequency: float,
        *,
        lower_half_plane: bool = False,
    ) -> "_OrcaElasticPekerisState":
        """Create a state with ORCA's independent reference-fluid sheet."""

        base = cls.from_layer(
            context.elastic_layer,
            frequency,
            lower_half_plane=lower_half_plane,
        )
        reference = _complex_acoustic_wavenumber(
            frequency,
            context.reference_speed,
            context.reference_attenuation,
        )
        if lower_half_plane:
            reference = np.conj(reference)
        return cls(
            compressional=base.compressional,
            shear=base.shear,
            reference=_OrcaPekerisSheet(
                reference,
                lower_half_plane=lower_half_plane,
            ),
        )

    def advance(
        self,
        horizontal: complex,
        *,
        contour_orientation: int = 1,
    ) -> tuple[complex, complex, "_OrcaElasticPekerisState"]:
        vertical_p, compressional = self.compressional.advance(
            horizontal, contour_orientation=contour_orientation
        )
        vertical_s, shear = self.shear.advance(
            horizontal, contour_orientation=contour_orientation
        )
        reference = (
            None
            if self.reference is None
            else self.reference.advance(
                horizontal, contour_orientation=contour_orientation
            )[1]
        )
        next_state = _OrcaElasticPekerisState(
            compressional=compressional,
            shear=shear,
            reference=reference,
            cut_snapshot=self.cut_snapshot,
        )
        crossed = (
            compressional.crossings != self.compressional.crossings
            or shear.crossings != self.shear.crossings
        )
        if crossed:
            # ``cross_cut_pek`` stores either the previous or current
            # endpoint.  Retain the corresponding *accepted* P/S state, so
            # an eventual ``fix_path`` implementation can restart there
            # without reconstructing branch signs from a rejected Newton
            # trial.  This is the single-final-elastic-layer equivalent of
            # ORCA's iish/iish_ref backup table.
            cut = next_state.latest_cut_point
            if cut is not None:
                if cut == complex(horizontal):
                    snapshot = (compressional, shear)
                else:
                    snapshot = (self.compressional, self.shear)
                next_state = _OrcaElasticPekerisState(
                    compressional=compressional,
                    shear=shear,
                    reference=reference,
                    cut_snapshot=snapshot,
                )
        return vertical_p, vertical_s, next_state

    @property
    def latest_cut_point(self) -> complex | None:
        """Return ORCA's rightmost active P/S cut endpoint, if any.

        ``sheet_look`` selects the negative-sheet branch point farthest to
        the right.  The current fluid/elastic diagnostic has one final
        elastic layer, so this compact form is sufficient until the full
        multi-layer sheet table is migrated.
        """

        candidates = (
            sheet.cut_point
            for sheet in (self.compressional, self.shear)
            if sheet.sign < 0 and sheet.cut_point is not None
        )
        return max(candidates, key=lambda point: point.real, default=None)

    @property
    def latest_cut_state(self) -> "_OrcaElasticPekerisState" | None:
        """Return the accepted P/S state stored at ``latest_cut_point``."""

        if self.latest_cut_point is None or self.cut_snapshot is None:
            return None
        return _OrcaElasticPekerisState(
            compressional=self.cut_snapshot[0],
            shear=self.cut_snapshot[1],
            reference=self.reference,
        )


def _orca_contour_phase_advance(
    log_value: complex,
    contour_orientation: int,
    start_mode: int,
    *,
    cut_phase: float = 0.0,
) -> float:
    """Return ORCA90 ``dph_calc``'s signed phase advance.

    ``traj_mag`` operates on the principal phase at a contour start, while
    an individual continued step may unwrap that phase by several turns.
    Callers must therefore pass the principal representative of
    ``log(R1*R2)`` (``angle(exp(1j * phase))``) rather than an accumulated
    trajectory phase.  ``start_mode`` is the native ``iimst`` flag: a found
    mode (``1``), an arbitrary contour point (``0``), or a repaired Pekeris
    cut start (``-1``).
    """

    if contour_orientation not in {-1, 1}:
        raise ValueError("ORCA contour orientation must be -1 or 1")
    if start_mode not in {-1, 0, 1}:
        raise ValueError("ORCA contour start mode must be -1, 0, or 1")
    phase = float(complex(log_value).imag)
    pi = float(np.pi)
    two_pi = 2.0 * pi

    def signed_pi(value: float) -> float:
        # Fortran ``SIGN(PI, value)`` is positive at exactly zero.
        return pi if value >= 0.0 else -pi

    if contour_orientation > 0:
        if start_mode == 1:
            return two_pi - phase
        advance = pi + signed_pi(phase) - phase
        if start_mode == -1:
            cut_advance = pi + signed_pi(cut_phase) - cut_phase
        else:
            return advance
    else:
        if start_mode == 1:
            return -two_pi - phase
        advance = -pi + signed_pi(phase) - phase
        if start_mode == -1:
            cut_advance = -pi + signed_pi(cut_phase) - cut_phase
        else:
            return advance

    difference = advance - cut_advance
    if difference > pi:
        return advance - two_pi
    if difference < -pi:
        return advance + two_pi
    return advance


@dataclass(frozen=True)
class _OrcaIslandSaddleSeed:
    """One ``sdp_find`` candidate on a closed elastic contour island."""

    point: complex
    log_value: complex
    log_derivative: complex
    radial_direction: complex
    depth: float


def _orca_elastic_halfspace_impedance_from_verticals(
    layer: OasesLayer,
    frequency: float,
    horizontal: npt.NDArray[np.complex128],
    vertical_p: npt.NDArray[np.complex128],
    vertical_s: npt.NDArray[np.complex128],
) -> npt.NDArray[np.complex128]:
    """Evaluate final-half-space impedance from continued P/S verticals."""

    angular_frequency = 2.0 * np.pi * frequency
    shear = _complex_acoustic_wavenumber(
        frequency, layer.shear_speed, layer.shear_attenuation
    )
    shear_modulus = layer.density * (angular_frequency / shear) ** 2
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


def _orca_native_elastic_interface_reflection(
    fluid: OasesLayer,
    solid: OasesLayer,
    frequency: float,
    horizontal: complex,
    *,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
    solid_reflections: tuple[complex, complex, complex, complex, complex]
    | None = None,
    compressional_vertical: complex | None = None,
    shear_vertical: complex | None = None,
) -> complex:
    """Return ORCA's fluid-side reflection at one homogeneous P--SV base.

    This is the no-underlying-reflection branch of the original
    ``rp_sfint`` recurrence.  ``solid_reflections`` is the native five-term
    ``Rmat`` state (P/P, P/S, S/S, S/P, scaled S/P exponent), expressed in
    Pysaga's convention; omitting it selects the homogeneous zero-reflection
    base case.  Keeping the recurrence in reflection form is
    important: the older impedance bridge is adequate near guided roots, but
    it does not retain ORCA's P/S continuation convention in the strongly
    leaky part of the spectrum.  ``horizontal`` uses Pysaga's lower-half-
    plane convention; conjugating the native medium coefficients gives the
    equivalent analytic lower-half-plane recurrence.

    Finite elastic stacks still use the OAST P--SV fallback.  This primitive
    is the exact final-half-space base case needed before migrating ORCA's
    full ``rp_calc`` fluid recursion.
    """

    if fluid.shear_speed > 0.0:
        raise ValueError("ORCA fluid-solid reflection requires a fluid layer")
    if solid.shear_speed <= 0.0:
        raise ValueError("ORCA fluid-solid reflection requires an elastic solid")
    if compressional_sheet not in {-1, 1} or shear_sheet not in {-1, 1}:
        raise ValueError("ORCA Pekeris sheet signs must be -1 or 1")
    if solid_reflections is None:
        rpp = rps = rss = rsp = zsp = 0.0j
    else:
        if len(solid_reflections) != 5:
            raise ValueError("ORCA solid reflection state needs five values")
        rpp, rps, rss, rsp, zsp = (
            complex(value) for value in solid_reflections
        )

    # Conjugating every native coefficient gives an analytic expression in
    # Pysaga's lower-half-plane ``horizontal``.  Do not implement this as
    # ``conj(f(conj(k)))``: although numerically equivalent pointwise, that
    # anti-holomorphic form breaks the complex Newton derivative used by the
    # contour follower.
    lower_horizontal = complex(horizontal)

    def lower_gami(layer: OasesLayer, sheet: int = 1) -> complex:
        wavenumber = np.conj(_complex_acoustic_wavenumber(
            frequency,
            layer.compressional_speed,
            layer.compressional_attenuation,
        ))
        vertical = np.sqrt(wavenumber**2 - lower_horizontal**2 + 0.0j)
        if lower_horizontal.real > wavenumber.real and vertical.imag > 0.0:
            vertical = -vertical
        return -1j * sheet * vertical

    # The exact-gradient OAST representation encodes a fluid layer's lower
    # endpoint speed in a negative S-speed marker.  At the elastic interface
    # ``rp_sfint`` needs that lower endpoint, not the layer's upper record.
    interface_fluid = fluid
    if fluid.shear_speed < 0.0:
        interface_speed = -fluid.shear_speed
        interface_fluid = OasesLayer(
            top_depth=fluid.top_depth,
            compressional_speed=interface_speed,
            shear_speed=0.0,
            # ORCA keeps its input attenuation as dB per wavelength; retain
            # that physical value while changing the endpoint speed.
            compressional_attenuation=(
                fluid.compressional_attenuation
                * interface_speed
                / fluid.compressional_speed
            ),
            shear_attenuation=0.0,
            density=fluid.density,
        )
    fluid_vertical = lower_gami(interface_fluid)
    if compressional_vertical is None:
        compressional_vertical = lower_gami(solid, compressional_sheet)
    else:
        compressional_vertical = complex(compressional_vertical)
    shear_wavenumber = np.conj(_complex_acoustic_wavenumber(
        frequency, solid.shear_speed, solid.shear_attenuation
    ))
    if shear_vertical is None:
        shear_vertical = np.sqrt(
            shear_wavenumber**2 - lower_horizontal**2 + 0.0j
        )
        if (
            lower_horizontal.real > shear_wavenumber.real
            and shear_vertical.imag > 0.0
        ):
            shear_vertical = -shear_vertical
        shear_vertical = -1j * shear_sheet * shear_vertical
    else:
        shear_vertical = complex(shear_vertical)

    inverse_shear_squared = 1.0 / shear_wavenumber**2
    acon = -1.0 + 2.0 * lower_horizontal**2 * inverse_shear_squared
    bcon = 2j * lower_horizontal * inverse_shear_squared
    density_ratio = fluid.density / solid.density
    ik = -1j * lower_horizontal

    # Literal scalar form of ``rp_sfint.f`` (ndv=1), including its Rmat
    # coupling branch.  The latter occurs even for some apparently simple
    # native halfspaces after their internal Airy/continuation setup.
    if rpp == 0.0j and rss == 0.0j:
        q1 = 1.0 + 0.0j
        q2 = compressional_vertical
        r3 = 1.0 + 0.0j
        r4 = shear_vertical
    else:
        q1 = 1.0 + rpp
        q2 = compressional_vertical * (1.0 - rpp)
        r3 = 1.0 + rss
        r4 = shear_vertical * (1.0 - rss)
    q2_density = q2 * density_ratio
    ik_density = ik * density_ratio
    a2gamma = acon * fluid_vertical
    b2gamma = bcon * fluid_vertical
    c1 = q2_density + q1 * a2gamma
    d1 = q2_density - q1 * a2gamma
    f1 = q2 * bcon
    if abs(rps) < 1.0e-50 or abs(rsp) < 1.0e-50:
        delta3 = -q1 * r4
        delta4 = -q2 * r3
        d3 = -q1 * ik_density
        f3 = -q1 * acon
        d4 = q2 * b2gamma
        j1 = c1
        k1 = d1
        m1 = f1
    else:
        spfac = np.exp(zsp)
        r1sp = rsp * spfac
        r2sp = -compressional_vertical * r1sp
        q3sp = rps * spfac
        q4sp = -shear_vertical * q3sp
        delta1 = 2.0 * compressional_vertical * rsp
        delta2 = -2.0 * shear_vertical * rps
        delta3 = q4sp * r1sp - q1 * r4
        delta4 = q3sp * r2sp - q2 * r3
        c2 = q4sp * b2gamma - q3sp * ik_density
        d2 = q4sp * b2gamma + q3sp * ik_density
        f2 = q3sp * acon
        d3 = q4sp * density_ratio - q1 * ik_density
        f3 = q4sp * bcon - q1 * acon
        d4 = q3sp * a2gamma + q2 * b2gamma
        j1 = delta2 * c1 - delta1 * c2
        k1 = delta2 * d1 + delta1 * d2
        m1 = delta2 * f1 + delta1 * f2
    j2 = delta4 * d3 + delta3 * d4
    k2 = delta4 * d3 - delta3 * d4
    m2 = delta4 * f3
    denominator = m2 * k1 - m1 * k2
    if abs(denominator) < 1.0e-20:
        raise ValueError("ORCA fluid-solid reflection is singular")
    return complex((m1 * j2 - m2 * j1) / denominator)


def _orca_native_elastic_interface_reflection_with_derivative(
    fluid: OasesLayer,
    solid: OasesLayer,
    frequency: float,
    horizontal: complex,
    *,
    solid_reflections: tuple[complex, complex, complex, complex, complex]
    | None = None,
    solid_reflection_derivatives: tuple[
        complex, complex, complex, complex, complex
    ]
    | None = None,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
    compressional_vertical: complex | None = None,
    shear_vertical: complex | None = None,
) -> tuple[complex, complex]:
    """Return the no-conversion ``rp_sfint`` value and analytic ``dR/dk``.

    This is the source's ``iiz=1`` derivative branch, extended to the
    diagonal P/P and S/S R-matrix produced by ``h_space``.  Finite stacks
    with nonzero P/S conversion require the remaining ``rp_slay`` derivative
    recurrence and are rejected rather than silently differentiated on the
    wrong state topology.
    """

    if fluid.shear_speed > 0.0 or solid.shear_speed <= 0.0:
        raise ValueError("ORCA fluid-solid derivative needs fluid over elastic solid")
    if solid_reflections is None:
        rpp = rps = rss = rsp = zsp = 0.0j
    else:
        rpp, rps, rss, rsp, zsp = (complex(value) for value in solid_reflections)
    if solid_reflection_derivatives is None:
        drpp = drps = drss = drsp = dzsp = 0.0j
    else:
        drpp, drps, drss, drsp, dzsp = (
            complex(value) for value in solid_reflection_derivatives
        )
    if any(abs(value) >= 1.0e-50 for value in (rps, rsp, drps, drsp, dzsp)):
        return _orca_native_elastic_interface_reflection_full_with_derivative(
            fluid,
            solid,
            frequency,
            horizontal,
            solid_reflections=(rpp, rps, rss, rsp, zsp),
            solid_reflection_derivatives=(drpp, drps, drss, drsp, dzsp),
            compressional_sheet=compressional_sheet,
            shear_sheet=shear_sheet,
            compressional_vertical=compressional_vertical,
            shear_vertical=shear_vertical,
        )

    interface_fluid = fluid
    if fluid.shear_speed < 0.0:
        interface_speed = -fluid.shear_speed
        interface_fluid = OasesLayer(
            top_depth=fluid.top_depth,
            compressional_speed=interface_speed,
            shear_speed=0.0,
            compressional_attenuation=(
                fluid.compressional_attenuation * interface_speed / fluid.compressional_speed
            ),
            shear_attenuation=0.0,
            density=fluid.density,
        )

    def lower_gami(layer: OasesLayer, sheet: int) -> complex:
        wavenumber = np.conj(
            _complex_acoustic_wavenumber(
                frequency, layer.compressional_speed, layer.compressional_attenuation
            )
        )
        vertical = np.sqrt(wavenumber**2 - horizontal**2 + 0.0j)
        if horizontal.real > wavenumber.real and vertical.imag > 0.0:
            vertical = -vertical
        return complex(-1j * sheet * vertical)

    fluid_vertical = lower_gami(interface_fluid, 1)
    gami_p = (
        lower_gami(solid, compressional_sheet)
        if compressional_vertical is None
        else complex(compressional_vertical)
    )
    shear_wavenumber = np.conj(
        _complex_acoustic_wavenumber(
            frequency, solid.shear_speed, solid.shear_attenuation
        )
    )
    if shear_vertical is None:
        vertical_s = np.sqrt(shear_wavenumber**2 - horizontal**2 + 0.0j)
        if horizontal.real > shear_wavenumber.real and vertical_s.imag > 0.0:
            vertical_s = -vertical_s
        gami_s = complex(-1j * shear_sheet * vertical_s)
    else:
        gami_s = complex(shear_vertical)
    if min(abs(fluid_vertical), abs(gami_p), abs(gami_s)) < 1.0e-20:
        raise ValueError("ORCA fluid-solid derivative is singular at a Pekeris point")
    dfluid_vertical = horizontal / fluid_vertical
    dgami_p = horizontal / gami_p
    dgami_s = horizontal / gami_s
    inverse_shear_squared = 1.0 / shear_wavenumber**2
    acon = -1.0 + 2.0 * horizontal**2 * inverse_shear_squared
    bcon = 2j * horizontal * inverse_shear_squared
    dacon = 4.0 * horizontal * inverse_shear_squared
    dbcon = 2j * inverse_shear_squared
    density_ratio = fluid.density / solid.density
    ik_density = -1j * horizontal * density_ratio
    dik_density = -1j * density_ratio
    q1 = 1.0 + rpp
    dq1 = drpp
    q2 = gami_p * (1.0 - rpp)
    dq2 = dgami_p * (1.0 - rpp) - gami_p * drpp
    r3 = 1.0 + rss
    dr3 = drss
    r4 = gami_s * (1.0 - rss)
    dr4 = dgami_s * (1.0 - rss) - gami_s * drss
    q2_density = q2 * density_ratio
    dq2_density = dq2 * density_ratio
    a2gamma = acon * fluid_vertical
    da2gamma = dacon * fluid_vertical + acon * dfluid_vertical
    b2gamma = bcon * fluid_vertical
    db2gamma = dbcon * fluid_vertical + bcon * dfluid_vertical
    c1 = q2_density + q1 * a2gamma
    dc1 = dq2_density + dq1 * a2gamma + q1 * da2gamma
    d1 = q2_density - q1 * a2gamma
    dd1 = dq2_density - dq1 * a2gamma - q1 * da2gamma
    f1 = q2 * bcon
    df1 = dq2 * bcon + q2 * dbcon
    delta3 = -q1 * r4
    ddelta3 = -dq1 * r4 - q1 * dr4
    delta4 = -q2 * r3
    ddelta4 = -dq2 * r3 - q2 * dr3
    d3 = -q1 * ik_density
    dd3 = -dq1 * ik_density - q1 * dik_density
    f3 = -q1 * acon
    df3 = -dq1 * acon - q1 * dacon
    d4 = q2 * b2gamma
    dd4 = dq2 * b2gamma + q2 * db2gamma
    j1, dj1 = c1, dc1
    k1, dk1 = d1, dd1
    m1, dm1 = f1, df1
    j2 = delta4 * d3 + delta3 * d4
    dj2 = ddelta4 * d3 + delta4 * dd3 + ddelta3 * d4 + delta3 * dd4
    k2 = delta4 * d3 - delta3 * d4
    dk2 = ddelta4 * d3 + delta4 * dd3 - ddelta3 * d4 - delta3 * dd4
    m2 = delta4 * f3
    dm2 = ddelta4 * f3 + delta4 * df3
    denominator = m2 * k1 - m1 * k2
    if abs(denominator) < 1.0e-20:
        raise ValueError("ORCA fluid-solid reflection is singular")
    numerator = m1 * j2 - m2 * j1
    dnumerator = dm1 * j2 + m1 * dj2 - dm2 * j1 - m2 * dj1
    ddenominator = dm2 * k1 + m2 * dk1 - dm1 * k2 - m1 * dk2
    reflection = complex(numerator / denominator)
    return reflection, complex((dnumerator - ddenominator * reflection) / denominator)


def _orca_native_elastic_interface_reflection_full_with_derivative(
    fluid: OasesLayer,
    solid: OasesLayer,
    frequency: float,
    horizontal: complex,
    *,
    solid_reflections: tuple[complex, complex, complex, complex, complex],
    solid_reflection_derivatives: tuple[complex, complex, complex, complex, complex],
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
    compressional_vertical: complex | None = None,
    shear_vertical: complex | None = None,
) -> tuple[complex, complex]:
    """Return the P/S-converting ``rp_sfint`` reflection and its tangent."""

    if fluid.shear_speed > 0.0 or solid.shear_speed <= 0.0:
        raise ValueError("ORCA fluid-solid derivative needs fluid over elastic solid")
    rpp, rps, rss, rsp, zsp = (
        _OrcaDual(value, derivative)
        for value, derivative in zip(
            solid_reflections, solid_reflection_derivatives, strict=True
        )
    )
    interface_fluid = fluid
    if fluid.shear_speed < 0.0:
        interface_speed = -fluid.shear_speed
        interface_fluid = OasesLayer(
            top_depth=fluid.top_depth,
            compressional_speed=interface_speed,
            shear_speed=0.0,
            compressional_attenuation=(
                fluid.compressional_attenuation
                * interface_speed
                / fluid.compressional_speed
            ),
            shear_attenuation=0.0,
            density=fluid.density,
        )

    def lower_gami(layer: OasesLayer, sheet: int) -> complex:
        wavenumber = np.conj(
            _complex_acoustic_wavenumber(
                frequency, layer.compressional_speed, layer.compressional_attenuation
            )
        )
        vertical = np.sqrt(wavenumber**2 - horizontal**2 + 0.0j)
        if horizontal.real > wavenumber.real and vertical.imag > 0.0:
            vertical = -vertical
        return complex(-1j * sheet * vertical)

    fluid_value = lower_gami(interface_fluid, 1)
    p_value = (
        lower_gami(solid, compressional_sheet)
        if compressional_vertical is None
        else complex(compressional_vertical)
    )
    shear_wavenumber = np.conj(
        _complex_acoustic_wavenumber(
            frequency, solid.shear_speed, solid.shear_attenuation
        )
    )
    if shear_vertical is None:
        vertical_s = np.sqrt(shear_wavenumber**2 - horizontal**2 + 0.0j)
        if horizontal.real > shear_wavenumber.real and vertical_s.imag > 0.0:
            vertical_s = -vertical_s
        s_value = complex(-1j * shear_sheet * vertical_s)
    else:
        s_value = complex(shear_vertical)
    if min(abs(fluid_value), abs(p_value), abs(s_value)) < 1.0e-20:
        raise ValueError("ORCA fluid-solid derivative is singular at a Pekeris point")
    fluid_vertical = _OrcaDual(fluid_value, horizontal / fluid_value)
    compressional = _OrcaDual(p_value, horizontal / p_value)
    shear = _OrcaDual(s_value, horizontal / s_value)
    inverse_shear_squared = 1.0 / shear_wavenumber**2
    acon = _OrcaDual(
        -1.0 + 2.0 * horizontal**2 * inverse_shear_squared,
        4.0 * horizontal * inverse_shear_squared,
    )
    bcon = _OrcaDual(
        2j * horizontal * inverse_shear_squared,
        2j * inverse_shear_squared,
    )
    density_ratio = fluid.density / solid.density
    ik_density = _OrcaDual(-1j * horizontal * density_ratio, -1j * density_ratio)
    q1 = 1.0 + rpp
    q2 = compressional * (1.0 - rpp)
    r3 = 1.0 + rss
    r4 = shear * (1.0 - rss)
    q2_density = q2 * density_ratio
    a2gamma = acon * fluid_vertical
    b2gamma = bcon * fluid_vertical
    c1 = q2_density + q1 * a2gamma
    d1 = q2_density - q1 * a2gamma
    f1 = q2 * bcon
    scale = zsp.exp()
    r1sp = rsp * scale
    r2sp = -compressional * r1sp
    q3sp = rps * scale
    q4sp = -shear * q3sp
    delta1 = 2.0 * compressional * rsp
    delta2 = -2.0 * shear * rps
    delta3 = q4sp * r1sp - q1 * r4
    delta4 = q3sp * r2sp - q2 * r3
    c2 = q4sp * b2gamma - q3sp * ik_density
    d2 = q4sp * b2gamma + q3sp * ik_density
    f2 = q3sp * acon
    d3 = q4sp * density_ratio - q1 * ik_density
    f3 = q4sp * bcon - q1 * acon
    d4 = q3sp * a2gamma + q2 * b2gamma
    j1 = delta2 * c1 - delta1 * c2
    k1 = delta2 * d1 + delta1 * d2
    m1 = delta2 * f1 + delta1 * f2
    j2 = delta4 * d3 + delta3 * d4
    k2 = delta4 * d3 - delta3 * d4
    m2 = delta4 * f3
    reflection = (m1 * j2 - m2 * j1) / (m2 * k1 - m1 * k2)
    return complex(reflection.value), complex(reflection.tangent)


def _orca_compact_elastic_stack(
    layers: Sequence[OasesLayer],
) -> tuple[OasesLayer, ...]:
    """Coalesce identical finite SOLLAY slices before a native stack trace.

    ``orca_to_oast`` discretises profiles for the OAST Green-function path.
    ORCA's homogeneous ``rp_slay`` propagation, on the other hand, must see
    one finite layer rather than an arbitrary number of numerical slices.
    Preserve every material change and the final half-space while collapsing
    only exactly equal adjacent solid records.
    """

    if not layers or any(layer.shear_speed <= 0.0 for layer in layers):
        raise ValueError("ORCA elastic stack requires positive S speeds")
    compact: list[OasesLayer] = [layers[0]]
    fields = (
        "compressional_speed",
        "shear_speed",
        "compressional_attenuation",
        "shear_attenuation",
        "density",
    )
    for layer in layers[1:]:
        previous = compact[-1]
        same_material = all(
            np.isclose(
                getattr(previous, field), getattr(layer, field), rtol=0.0, atol=1.0e-12
            )
            for field in fields
        )
        if same_material:
            continue
        compact.append(layer)
    if len(compact) < 2:
        raise ValueError("ORCA elastic stack needs a final half-space")
    return tuple(compact)


@dataclass(frozen=True)
class _OrcaElasticStackPekerisState:
    """Independent lower-plane P/S sheets for every solid in a stack.

    ORCA's ``iish`` bookkeeping is per material layer, not merely per final
    half-space.  Finite-stack leaky contours can cross a P or S cut belonging
    to any SOLLAY entry; retaining the sheets separately is therefore the
    prerequisite for a faithful ``rp_slay`` contour port.
    """

    layers: tuple[_OrcaElasticPekerisState, ...]
    # The finite-solid state also needs the independently continued fluid
    # reference branch used by R2.  It is dormant on the initial guided
    # sequence, but becomes essential once the contour reaches the
    # post-guided Pekeris transition.
    reference: _OrcaPekerisSheet | None = None

    @classmethod
    def from_layers(
        cls, layers: Sequence[OasesLayer], frequency: float
    ) -> "_OrcaElasticStackPekerisState":
        stack = _orca_compact_elastic_stack(layers)
        return cls(
            tuple(
                _OrcaElasticPekerisState.from_layer(
                    layer, frequency, lower_half_plane=True
                )
                for layer in stack
            )
        )

    def advance(
        self, horizontal: complex, *, contour_orientation: int = 1
    ) -> tuple[
        tuple[tuple[complex, complex], ...], "_OrcaElasticStackPekerisState"
    ]:
        verticals: list[tuple[complex, complex]] = []
        advanced: list[_OrcaElasticPekerisState] = []
        for state in self.layers:
            vertical_p, vertical_s, next_state = state.advance(
                horizontal, contour_orientation=contour_orientation
            )
            # ``_OrcaPekerisSheet`` stores ORCA's gami direction.  SOLLAY's
            # lower-plane state basis instead uses the propagation exponents
            # alpha/beta = -gami on its initial sheet.
            verticals.append((-vertical_p, -vertical_s))
            advanced.append(next_state)
        reference = (
            None
            if self.reference is None
            else self.reference.advance(
                horizontal, contour_orientation=contour_orientation
            )[1]
        )
        return tuple(verticals), _OrcaElasticStackPekerisState(
            tuple(advanced), reference
        )

    @property
    def latest_cut_point(self) -> complex | None:
        """Return the rightmost active cut among all finite-stack sheets."""

        candidates = (
            point
            for layer in self.layers
            if (point := layer.latest_cut_point) is not None
        )
        points = list(candidates)
        if self.reference is not None and self.reference.cut_point is not None:
            points.append(self.reference.cut_point)
        return max(points, key=lambda point: point.real, default=None)


def _orca_native_pquv_constants(
    upper: OasesLayer,
    lower: OasesLayer,
    frequency: float,
    horizontal: complex,
) -> tuple[complex, complex, complex, complex]:
    """Return ORCA ``pquv_calc``'s scalar solid-interface constants.

    ``rp_slay`` is written in terms of a deliberately scaled P--SV basis,
    rather than a physical transfer matrix.  These four constants are the
    interface part of that basis transformation.  Keeping the calculation in
    its original form is essential once a contour changes an individual P/S
    sheet: reconstructing a transfer matrix at that point loses the separated
    exponential carried by ``Rmat(5)``.
    """

    if upper.shear_speed <= 0.0 or lower.shear_speed <= 0.0:
        raise ValueError("ORCA pquv constants require two elastic media")
    upper_shear = np.conj(_complex_acoustic_wavenumber(
        frequency, upper.shear_speed, upper.shear_attenuation
    ))
    lower_shear = np.conj(_complex_acoustic_wavenumber(
        frequency, lower.shear_speed, lower.shear_attenuation
    ))
    density_ratio = upper.density / lower.density
    # Literal ndv=1 translation of ``pquv_calc``.  In the lower-plane
    # convention ``ik`` is ``-i*xkh`` (the same convention used by
    # ``rp_sfint`` above).
    factor = 2.0 * (
        1.0 / lower_shear**2 - density_ratio / upper_shear**2
    )
    # ``pquv_calc`` is evaluated in the native upper half plane.  After
    # conjugating that state onto Pysaga's lower-plane contour, P/Q retain
    # their direct form but U/V reverse sign.  This distinction is invisible
    # in a single ``rp_slay0`` step (where the cross terms vanish), but is
    # essential when its generated P/S conversion is passed into a second
    # finite layer.
    u = -horizontal * (1j * factor)
    q = 1.0 - horizontal**2 * factor
    p = density_ratio + horizontal**2 * factor
    # The ``-ik*P(2)`` contribution belongs to V(2), not the ndv=1 value
    # used by ``rp_slay``.
    v = -horizontal * (1j * (1.0 - p))
    return complex(p), complex(q), complex(u), complex(v)


@dataclass(frozen=True)
class _OrcaDual:
    """A complex value paired with its analytic horizontal-wavenumber tangent."""

    value: complex
    tangent: complex = 0.0j

    @staticmethod
    def coerce(value: complex | "_OrcaDual") -> "_OrcaDual":
        return value if isinstance(value, _OrcaDual) else _OrcaDual(complex(value))

    def __add__(self, other: complex | "_OrcaDual") -> "_OrcaDual":
        other_dual = self.coerce(other)
        return _OrcaDual(self.value + other_dual.value, self.tangent + other_dual.tangent)

    def __radd__(self, other: complex | "_OrcaDual") -> "_OrcaDual":
        return self + other

    def __sub__(self, other: complex | "_OrcaDual") -> "_OrcaDual":
        other_dual = self.coerce(other)
        return _OrcaDual(self.value - other_dual.value, self.tangent - other_dual.tangent)

    def __rsub__(self, other: complex | "_OrcaDual") -> "_OrcaDual":
        return self.coerce(other) - self

    def __neg__(self) -> "_OrcaDual":
        return _OrcaDual(-self.value, -self.tangent)

    def __mul__(self, other: complex | "_OrcaDual") -> "_OrcaDual":
        other_dual = self.coerce(other)
        return _OrcaDual(
            self.value * other_dual.value,
            self.tangent * other_dual.value + self.value * other_dual.tangent,
        )

    def __rmul__(self, other: complex | "_OrcaDual") -> "_OrcaDual":
        return self * other

    def __truediv__(self, other: complex | "_OrcaDual") -> "_OrcaDual":
        other_dual = self.coerce(other)
        if abs(other_dual.value) < 1.0e-20:
            raise ValueError("ORCA analytic derivative divides by zero")
        value = self.value / other_dual.value
        return _OrcaDual(
            value,
            (self.tangent - value * other_dual.tangent) / other_dual.value,
        )

    def __rtruediv__(self, other: complex | "_OrcaDual") -> "_OrcaDual":
        return self.coerce(other) / self

    def exp(self) -> "_OrcaDual":
        value = np.exp(self.value)
        return _OrcaDual(complex(value), complex(value * self.tangent))


def _orca_native_pquv_constants_with_derivative(
    upper: OasesLayer,
    lower: OasesLayer,
    frequency: float,
    horizontal: complex,
) -> tuple[
    tuple[complex, complex, complex, complex],
    tuple[complex, complex, complex, complex],
]:
    """Return ``pquv_calc`` values plus their analytic horizontal tangents."""

    p, q, u, v = _orca_native_pquv_constants(upper, lower, frequency, horizontal)
    upper_shear = np.conj(
        _complex_acoustic_wavenumber(
            frequency, upper.shear_speed, upper.shear_attenuation
        )
    )
    lower_shear = np.conj(
        _complex_acoustic_wavenumber(
            frequency, lower.shear_speed, lower.shear_attenuation
        )
    )
    density_ratio = upper.density / lower.density
    factor = 2.0 * (
        1.0 / lower_shear**2 - density_ratio / upper_shear**2
    )
    derivative_p = 2.0 * horizontal * factor
    derivative_q = -derivative_p
    derivative_u = -1j * factor
    derivative_v = -1j * ((1.0 - p) - horizontal * derivative_p)
    return (p, q, u, v), (
        complex(derivative_p),
        complex(derivative_q),
        complex(derivative_u),
        complex(derivative_v),
    )


def _orca_native_slay_propagator(
    vertical: complex, thickness: float,
) -> tuple[complex, complex, complex, complex, complex]:
    """Return ORCA ``ep_calc(..., isx=1)``'s isospeed scalar entries."""

    if thickness <= 0.0:
        raise ValueError("ORCA finite elastic layer needs positive thickness")
    product = vertical * thickness
    if product.real > 0.0:
        exponent = product
        factor = np.exp(-2.0 * exponent)
        return 1.0 + 0.0j, factor, vertical, -vertical * factor, exponent
    exponent = -product
    factor = np.exp(-2.0 * exponent)
    return factor, 1.0 + 0.0j, vertical * factor, -vertical, exponent


def _orca_native_slay_propagator_with_derivative(
    vertical: complex, thickness: float, horizontal: complex
) -> tuple[
    tuple[complex, complex, complex, complex, complex],
    tuple[complex, complex, complex, complex, complex],
]:
    """Return homogeneous ``ep_calc`` solid entries and analytic tangents."""

    values = _orca_native_slay_propagator(vertical, thickness)
    if abs(vertical) < 1.0e-20:
        raise ValueError("ORCA solid propagator derivative is singular")
    dvertical = horizontal / vertical
    product = vertical * thickness
    dproduct = dvertical * thickness
    if product.real > 0.0:
        factor = values[1]
        dfactor = -2.0 * factor * dproduct
        return values, (0.0j, dfactor, dvertical, -dvertical * factor - vertical * dfactor, dproduct)
    factor = values[0]
    dfactor = -2.0 * factor * (-dproduct)
    return values, (dfactor, 0.0j, dvertical * factor + vertical * dfactor, -dvertical, -dproduct)


def _orca_native_rp_slay(
    reflections: tuple[complex, complex, complex, complex, complex],
    p: complex,
    q: complex,
    u: complex,
    v: complex,
    p_propagator: tuple[complex, complex, complex, complex, complex],
    s_propagator: tuple[complex, complex, complex, complex, complex],
    compressional_upper: complex,
    shear_upper: complex,
    compressional_lower: complex,
    shear_lower: complex,
) -> tuple[complex, complex, complex, complex, complex]:
    """Port the scalar ``rp_slay.f`` recurrence exactly.

    The five returned values are ORCA's ``Rmat(1,1:5)``.  Cross-conversion
    entries remain unscaled; only their products with ``exp(zsp)`` enter the
    recurrence.  This function intentionally has no numerical fallback so a
    sheet/continuation mistake remains visible to its caller.
    """

    rpp, rps, rss, rsp, zsp = (complex(value) for value in reflections)
    e11, e12, e21, e22, ze = p_propagator
    s11, s12, s21, s22, zs = s_propagator
    if abs(rps) < 1.0e-50 or abs(rsp) < 1.0e-50:
        # Literal ndv=1 ``rp_slay0`` branch.  It is not the limiting form of
        # the coupled equations numerically: both their numerator and
        # denominator vanish when the lower halfspace has no conversion.
        if rpp == 0.0j and rss == 0.0j:
            q1_q, q1_v = q, v
            r3_q, r3_v = q, v
            q2_p, q2_u = compressional_lower * p, compressional_lower * u
            r4_p, r4_u = shear_lower * p, shear_lower * u
        else:
            q1 = 1.0 + rpp
            q2 = compressional_lower * (1.0 - rpp)
            r3 = 1.0 + rss
            r4 = shear_lower * (1.0 - rss)
            q1_q, q1_v = q1 * q, q1 * v
            r3_q, r3_v = r3 * q, r3 * v
            q2_p, q2_u = q2 * p, q2 * u
            r4_p, r4_u = r4 * p, r4 * u
        coupling = 2.0 * (r4_u * q2_p - q1_q * r3_v)
        m1 = q2_p * e11 - q1_q * e21
        f1 = q2_p * e12 - q1_q * e22
        m2 = r4_u * e21 - r3_v * e11
        f2 = r4_u * e22 - r3_v * e12
        t1 = q2_u * s21 - q1_v * s11
        c1 = q2_u * s22 - q1_v * s12
        t2 = r4_p * s11 - r3_q * s21
        c2 = r4_p * s12 - r3_q * s22
        denominator = c2 * f1 + c1 * f2
        if abs(denominator) < 1.0e-20:
            raise ValueError("ORCA rp_slay0 recurrence is singular")
        inverse = 1.0 / denominator
        return (
            complex(-(c2 * m1 + c1 * m2) * inverse),
            complex(compressional_upper * coupling * inverse),
            complex(-(t1 * f2 + t2 * f1) * inverse),
            complex(-shear_upper * coupling * inverse),
            complex(-(ze + zs)),
        )
    q1 = 1.0 + rpp
    q2 = compressional_lower * (1.0 - rpp)
    q3 = rps
    q4 = -shear_lower * rps
    r1 = rsp
    r2 = -compressional_lower * rsp
    r3 = 1.0 + rss
    r4 = shear_lower * (1.0 - rss)
    scale = np.exp(zsp)
    r1_scaled, r2_scaled = scale * r1, scale * r2
    q3_scaled, q4_scaled = scale * q3, scale * q4
    delta1 = -2.0 * r2
    delta2 = 2.0 * q4
    delta3 = q4_scaled * r1_scaled - q1 * r4
    delta4 = q3_scaled * r2_scaled - q2 * r3
    f1 = q4_scaled * p + q1 * v
    f2 = q4_scaled * u - q1 * q
    f3 = q3_scaled * q + q2 * u
    f4 = q3_scaled * v - q2 * p
    x1, x2 = delta4 * f1, delta3 * f3
    x3, x4 = delta4 * f2, delta3 * f4
    w1 = delta2 * q2 * p - delta1 * q3_scaled * v
    w2 = delta2 * q1 * q - delta1 * q4_scaled * u
    w3 = delta2 * q2 * u + delta1 * q3_scaled * q
    w4 = delta2 * q1 * v + delta1 * q4_scaled * p
    # The finite-stack migration currently supports homogeneous SOLLAY
    # records.  Thus ``iso=1`` and ep_calc has already returned the plus/minus
    # combinations consumed by the original recurrence.
    n1, n2 = w1 * e11 - w2 * e21, x1 * e11 - x2 * e21
    k1, k2 = w1 * e12 - w2 * e22, x1 * e12 - x2 * e22
    m1, m2 = w3 * s21 - w4 * s11, x3 * s21 - x4 * s11
    y1, y2 = w3 * s22 - w4 * s12, x3 * s22 - x4 * s12
    denominator = y2 * k1 - y1 * k2
    if abs(denominator) < 1.0e-20:
        raise ValueError("ORCA rp_slay recurrence is singular")
    inverse = 1.0 / denominator
    next_rpp = -(y2 * n1 - y1 * n2) * inverse
    # Keep every entry in the literal conjugated Fortran convention.  In
    # particular, do not reverse the cross terms after one step: the next
    # ``rp_slay`` consumes them as its lower-layer input.
    next_rps = 2.0 * compressional_upper * (w1 * x2 - w2 * x1) * inverse
    next_rss = (k2 * m1 - k1 * m2) * inverse
    next_rsp = -2.0 * shear_upper * (w4 * x3 - w3 * x4) * inverse
    return (
        complex(next_rpp),
        complex(next_rps),
        complex(next_rss),
        complex(next_rsp),
        complex(-(ze + zs)),
    )


def _orca_native_rp_slay_with_derivative(
    reflections: tuple[complex, complex, complex, complex, complex],
    reflection_derivatives: tuple[complex, complex, complex, complex, complex],
    pquv: tuple[complex, complex, complex, complex],
    pquv_derivatives: tuple[complex, complex, complex, complex],
    p_propagator: tuple[complex, complex, complex, complex, complex],
    p_propagator_derivatives: tuple[complex, complex, complex, complex, complex],
    s_propagator: tuple[complex, complex, complex, complex, complex],
    s_propagator_derivatives: tuple[complex, complex, complex, complex, complex],
    compressional_upper: complex,
    compressional_upper_derivative: complex,
    shear_upper: complex,
    shear_upper_derivative: complex,
    compressional_lower: complex,
    compressional_lower_derivative: complex,
    shear_lower: complex,
    shear_lower_derivative: complex,
) -> tuple[
    tuple[complex, complex, complex, complex, complex],
    tuple[complex, complex, complex, complex, complex],
]:
    """Return ORCA ``rp_slay`` values and analytic horizontal tangents.

    The recurrence is deliberately evaluated on a small complex dual number
    type rather than differentiated as a reconstructed transfer matrix.  That
    preserves ORCA's separate P/S exponential ledger in ``Rmat(5)`` and is a
    direct chain-rule port of both ``rp_slay0`` and the P/S-converting branch.
    """

    rpp, rps, rss, rsp, zsp = (
        _OrcaDual(value, derivative)
        for value, derivative in zip(reflections, reflection_derivatives, strict=True)
    )
    p, q, u, v = (
        _OrcaDual(value, derivative)
        for value, derivative in zip(pquv, pquv_derivatives, strict=True)
    )
    e11, e12, e21, e22, ze = (
        _OrcaDual(value, derivative)
        for value, derivative in zip(p_propagator, p_propagator_derivatives, strict=True)
    )
    s11, s12, s21, s22, zs = (
        _OrcaDual(value, derivative)
        for value, derivative in zip(s_propagator, s_propagator_derivatives, strict=True)
    )
    gami_upper = _OrcaDual(compressional_upper, compressional_upper_derivative)
    beti_upper = _OrcaDual(shear_upper, shear_upper_derivative)
    gami_lower = _OrcaDual(compressional_lower, compressional_lower_derivative)
    beti_lower = _OrcaDual(shear_lower, shear_lower_derivative)

    if abs(rps.value) < 1.0e-50 or abs(rsp.value) < 1.0e-50:
        if rpp.value == 0.0j and rss.value == 0.0j:
            q1_q, q1_v = q, v
            r3_q, r3_v = q, v
            q2_p, q2_u = gami_lower * p, gami_lower * u
            r4_p, r4_u = beti_lower * p, beti_lower * u
        else:
            q1 = 1.0 + rpp
            q2 = gami_lower * (1.0 - rpp)
            r3 = 1.0 + rss
            r4 = beti_lower * (1.0 - rss)
            q1_q, q1_v = q1 * q, q1 * v
            r3_q, r3_v = r3 * q, r3 * v
            q2_p, q2_u = q2 * p, q2 * u
            r4_p, r4_u = r4 * p, r4 * u
        coupling = 2.0 * (r4_u * q2_p - q1_q * r3_v)
        m1 = q2_p * e11 - q1_q * e21
        f1 = q2_p * e12 - q1_q * e22
        m2 = r4_u * e21 - r3_v * e11
        f2 = r4_u * e22 - r3_v * e12
        t1 = q2_u * s21 - q1_v * s11
        c1 = q2_u * s22 - q1_v * s12
        t2 = r4_p * s11 - r3_q * s21
        c2 = r4_p * s12 - r3_q * s22
        inverse = 1.0 / (c2 * f1 + c1 * f2)
        result = (
            -(c2 * m1 + c1 * m2) * inverse,
            gami_upper * coupling * inverse,
            -(t1 * f2 + t2 * f1) * inverse,
            -beti_upper * coupling * inverse,
            -(ze + zs),
        )
    else:
        q1 = 1.0 + rpp
        q2 = gami_lower * (1.0 - rpp)
        q3 = rps
        q4 = -beti_lower * rps
        r1 = rsp
        r2 = -gami_lower * rsp
        r3 = 1.0 + rss
        r4 = beti_lower * (1.0 - rss)
        scale = zsp.exp()
        r1_scaled, r2_scaled = scale * r1, scale * r2
        q3_scaled, q4_scaled = scale * q3, scale * q4
        delta1 = -2.0 * r2
        delta2 = 2.0 * q4
        delta3 = q4_scaled * r1_scaled - q1 * r4
        delta4 = q3_scaled * r2_scaled - q2 * r3
        f1 = q4_scaled * p + q1 * v
        f2 = q4_scaled * u - q1 * q
        f3 = q3_scaled * q + q2 * u
        f4 = q3_scaled * v - q2 * p
        x1, x2 = delta4 * f1, delta3 * f3
        x3, x4 = delta4 * f2, delta3 * f4
        w1 = delta2 * q2 * p - delta1 * q3_scaled * v
        w2 = delta2 * q1 * q - delta1 * q4_scaled * u
        w3 = delta2 * q2 * u + delta1 * q3_scaled * q
        w4 = delta2 * q1 * v + delta1 * q4_scaled * p
        n1, n2 = w1 * e11 - w2 * e21, x1 * e11 - x2 * e21
        k1, k2 = w1 * e12 - w2 * e22, x1 * e12 - x2 * e22
        m1, m2 = w3 * s21 - w4 * s11, x3 * s21 - x4 * s11
        y1, y2 = w3 * s22 - w4 * s12, x3 * s22 - x4 * s12
        inverse = 1.0 / (y2 * k1 - y1 * k2)
        result = (
            -(y2 * n1 - y1 * n2) * inverse,
            2.0 * gami_upper * (w1 * x2 - w2 * x1) * inverse,
            (k2 * m1 - k1 * m2) * inverse,
            -2.0 * beti_upper * (w4 * x3 - w3 * x4) * inverse,
            -(ze + zs),
        )
    return (
        tuple(complex(entry.value) for entry in result),
        tuple(complex(entry.tangent) for entry in result),
    )


def _orca_native_elastic_stack_rp_slay_reflections(
    layers: Sequence[OasesLayer],
    frequency: float,
    horizontal: complex,
    *,
    verticals: Sequence[tuple[complex, complex]] | None = None,
) -> tuple[complex, complex, complex, complex, complex]:
    """Build finite-solid ``Rmat`` by ORCA's ``h_space → rp_slay`` chain."""

    stack = _orca_compact_elastic_stack(layers)
    if verticals is None:
        verticals, _ = _OrcaElasticStackPekerisState.from_layers(
            stack, frequency
        ).advance(horizontal)
    if len(verticals) != len(stack):
        raise ValueError("ORCA finite elastic stack needs one P/S state per layer")
    # ``verticals`` stores alpha/beta=-gami; the h_space/rp_slay source uses
    # gami/beti itself.
    reflections = _orca_native_airy_halfspace_reflections(
        stack[-1],
        frequency,
        horizontal,
        compressional_vertical=-verticals[-1][0],
        shear_vertical=-verticals[-1][1],
    )
    for index in range(len(stack) - 2, -1, -1):
        upper, lower = stack[index], stack[index + 1]
        thickness = float(lower.top_depth - upper.top_depth)
        p, q, u, v = _orca_native_pquv_constants(
            upper, lower, frequency, horizontal
        )
        reflections = _orca_native_rp_slay(
            reflections,
            p,
            q,
            u,
            v,
            _orca_native_slay_propagator(-verticals[index][0], thickness),
            _orca_native_slay_propagator(-verticals[index][1], thickness),
            -verticals[index][0],
            -verticals[index][1],
            -verticals[index + 1][0],
            -verticals[index + 1][1],
        )
    # The lower-plane port keeps the literal conjugated Fortran state at its
    # public boundary as well as between layers.  ``rp_sfint`` consumes this
    # scaled-potential convention directly; converting the cross terms here
    # would reintroduce an incompatible state at the fluid/solid interface.
    return reflections


def _orca_native_elastic_stack_rp_slay_reflections_with_derivative(
    layers: Sequence[OasesLayer],
    frequency: float,
    horizontal: complex,
    *,
    verticals: Sequence[tuple[complex, complex]] | None = None,
) -> tuple[
    tuple[complex, complex, complex, complex, complex],
    tuple[complex, complex, complex, complex, complex],
]:
    """Build finite-solid ``Rmat`` plus its exact static-sheet tangent.

    This covers every homogeneous finite SOLLAY element on the uncut sheet.
    Contour-owned P/S branches still enter through ``verticals``; callers
    must not use this static derivative after a P/S sheet transition until
    the continuation tangent ledger is supplied as well.
    """

    stack = _orca_compact_elastic_stack(layers)
    if verticals is None:
        verticals, _ = _OrcaElasticStackPekerisState.from_layers(
            stack, frequency
        ).advance(horizontal)
    if len(verticals) != len(stack):
        raise ValueError("ORCA finite elastic stack needs one P/S state per layer")
    gami = tuple(-complex(values[0]) for values in verticals)
    beti = tuple(-complex(values[1]) for values in verticals)
    if any(abs(value) < 1.0e-20 for value in (*gami, *beti)):
        raise ValueError("ORCA finite elastic stack derivative is singular")
    dgami = tuple(horizontal / value for value in gami)
    dbeti = tuple(horizontal / value for value in beti)
    reflections, derivatives = _orca_native_airy_halfspace_reflections_with_derivative(
        stack[-1],
        frequency,
        horizontal,
        compressional_vertical=gami[-1],
        shear_vertical=beti[-1],
    )
    for index in range(len(stack) - 2, -1, -1):
        upper, lower = stack[index], stack[index + 1]
        thickness = float(lower.top_depth - upper.top_depth)
        pquv, dpquv = _orca_native_pquv_constants_with_derivative(
            upper, lower, frequency, horizontal
        )
        p_propagator, dp_propagator = _orca_native_slay_propagator_with_derivative(
            gami[index], thickness, horizontal
        )
        s_propagator, ds_propagator = _orca_native_slay_propagator_with_derivative(
            beti[index], thickness, horizontal
        )
        reflections, derivatives = _orca_native_rp_slay_with_derivative(
            reflections,
            derivatives,
            pquv,
            dpquv,
            p_propagator,
            dp_propagator,
            s_propagator,
            ds_propagator,
            gami[index],
            dgami[index],
            beti[index],
            dbeti[index],
            gami[index + 1],
            dgami[index + 1],
            beti[index + 1],
            dbeti[index + 1],
        )
    return reflections, derivatives


def _orca_native_elastic_stack_transfer_reflections(
    layers: Sequence[OasesLayer],
    frequency: float,
    horizontal: complex,
    *,
    verticals: Sequence[tuple[complex, complex]] | None = None,
) -> tuple[complex, complex, complex, complex, complex]:
    """Return a direct-basis finite-solid ``Rmat`` diagnostic.

    The state is a two-by-two P/S reflection matrix at the top of the first
    finite elastic layer.  It is derived by matching its up-going P/S basis
    to the radiating down-going P/S basis of the remaining stack.  The
    conjugated OASES basis supplies ORCA's analytic lower-half-plane medium
    convention; unlike a pointwise impedance fallback, it retains P-to-S and
    S-to-P conversion for ``rp_sfint``.

    This is deliberately a *state primitive*.  Native contour ownership and
    modal normalisation are layered above it, so callers can validate the
    multi-solid port independently before enabling a production field path.
    """

    stack = _orca_compact_elastic_stack(layers)
    if verticals is not None and len(verticals) != len(stack):
        raise ValueError("ORCA finite elastic stack needs one P/S state per layer")

    def lower_basis(
        layer: OasesLayer, depth: float, index: int
    ) -> npt.NDArray[np.complex128]:
        # ORCA searches outgoing roots in the lower half plane, whereas
        # OASES stores its material wavenumbers in the upper convention.
        # Conjugating both the argument and resulting state gives the
        # analytic lower-plane counterpart with the same radiation columns.
        if verticals is None:
            return np.asarray(
                _oast_solid_basis(
                    layer, frequency, np.conj(horizontal), depth
                ).conj(),
                dtype=np.complex128,
            )
        alpha, beta = (complex(value) for value in verticals[index])
        angular_frequency = 2.0 * np.pi * frequency
        shear_wavenumber = np.conj(_complex_acoustic_wavenumber(
            frequency, layer.shear_speed, layer.shear_attenuation
        ))
        shear_modulus = layer.density * (angular_frequency / shear_wavenumber) ** 2
        con2 = shear_modulus * (2.0 * horizontal**2 - shear_wavenumber**2)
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
                np.exp(-alpha * depth), np.exp(-beta * depth),
                np.exp(alpha * depth), np.exp(beta * depth),
            ],
            dtype=np.complex128,
        )
        return basis * propagation[np.newaxis, :]

    radiating = lower_basis(stack[-1], 0.0, len(stack) - 1)[:, :2]
    for index in range(len(stack) - 2, -1, -1):
        layer = stack[index]
        thickness = float(stack[index + 1].top_depth - layer.top_depth)
        if thickness <= 0.0:
            raise ValueError("ORCA finite elastic layers require increasing depths")
        upper = lower_basis(layer, 0.0, index)
        lower = lower_basis(layer, thickness, index)
        radiating = np.linalg.solve(lower @ np.linalg.inv(upper), radiating)

    first = lower_basis(stack[0], 0.0, 0)
    system = np.column_stack((first[:, 2:], -radiating))
    try:
        coefficients = np.linalg.solve(system, -first[:, :2])
    except np.linalg.LinAlgError as error:
        raise ValueError("ORCA finite elastic reflection state is singular") from error
    reflection = coefficients[:2, :]

    # ``rp_slay`` does not store P/S conversion in the direct SOLLAY basis
    # convention.  Its second and fourth entries are cross-conversion
    # amplitudes whose *products* with exp(zsp) enter the fluid/solid
    # interface recurrence, with ``zsp = -(ze + zs)``.  ``ep_calc`` chooses
    # ze/zs as the sign-normalised local P/S propagation exponents.  Keeping
    # this factor separate is not cosmetic: ``rp_sfint`` also needs the
    # unscaled entries in delta1/delta2, so folding it into Rps/Rsp changes
    # the finite-layer characteristic equation.
    first_thickness = float(stack[1].top_depth - stack[0].top_depth)
    if first_thickness <= 0.0:
        raise ValueError("ORCA finite elastic layers require increasing depths")
    first_basis = lower_basis(stack[0], 0.0, 0)
    gamma_p = complex(first_basis[0, 0])
    gamma_s = complex(-first_basis[1, 1])

    def propagation_exponent(vertical: complex) -> complex:
        exponent = vertical * first_thickness
        return exponent if exponent.real > 0.0 else -exponent

    zsp = -(propagation_exponent(gamma_p) + propagation_exponent(gamma_s))
    scale = np.exp(zsp)
    if abs(scale) < 1.0e-300:
        raise ValueError("ORCA finite elastic P/S conversion scale underflowed")

    # SOLLAY orders the matrix by incident P/S columns and reflected P/S
    # rows.  ORCA's Rmat packs its P/S and S/P terms in the reciprocal order
    # and its displacement-potential convention adds a quarter turn.  The
    # relations below are verified directly against the original rp_calc
    # diagnostic at the first five guided roots.
    return (
        complex(reflection[0, 0]),
        complex(1j * reflection[1, 0] / scale),
        complex(reflection[1, 1]),
        complex(-1j * reflection[0, 1] / scale),
        complex(zsp),
    )


def _orca_native_elastic_stack_reflections(
    layers: Sequence[OasesLayer],
    frequency: float,
    horizontal: complex,
    *,
    verticals: Sequence[tuple[complex, complex]] | None = None,
) -> tuple[complex, complex, complex, complex, complex]:
    """Return ORCA's finite-solid ``Rmat`` through ``h_space → rp_slay``.

    This is the production finite-stack reflection primitive.  The retained
    direct-basis implementation above is useful for diagnosing simple guided
    states, but cannot retain ORCA's post-cut P/S exponential bookkeeping.
    """

    return _orca_native_elastic_stack_rp_slay_reflections(
        layers, frequency, horizontal, verticals=verticals
    )


def _orca_native_airy_halfspace_reflection(
    horizontal: complex,
    compressional_vertical: complex,
    gradient_scale: complex,
) -> complex:
    """Return ORCA's Airy half-space P/P reflection in Pysaga convention.

    This is the non-isospeed ``h_space`` branch used by ORCA's internally
    continued elastic bottom.  The common Airy scaling cancels from the
    reflection ratio, leaving a direct analytic lower-plane expression.
    """

    reflection, _ = _orca_native_airy_halfspace_reflection_with_derivative(
        horizontal, compressional_vertical, gradient_scale
    )
    return reflection


def _orca_native_airy_halfspace_reflection_with_derivative(
    horizontal: complex,
    compressional_vertical: complex,
    gradient_scale: complex,
) -> tuple[complex, complex]:
    """Return Airy-halfspace reflection and its analytic ``dR/dk``.

    This is the ``h_space.f`` Airy branch for the lower-half-plane port.
    ``gami**2 = k**2 - k_medium**2`` gives ``dgami/dk = k/gami`` on every
    already selected Pekeris sheet.  The common Airy scaling used by
    :func:`scipy.special.airye` cancels from both the reflection and its
    derivative, so the returned derivative follows the original bounded
    ``airy_only`` representation without a finite-difference step.
    """

    if gradient_scale == 0.0j:
        raise ValueError("ORCA Airy half-space requires nonzero eta")
    xi = (compressional_vertical / gradient_scale) ** 2
    # ``airy_only`` factors out the common exponential before returning Ai
    # and Ai'.  SciPy's scaled pair has exactly that cancellation in their
    # ratio and remains finite for the S-wave continuation, whose xi can be
    # far outside the unscaled Airy range.
    ai, aip, _, _ = airye(xi)
    numerator = compressional_vertical * ai + gradient_scale * aip
    denominator = compressional_vertical * ai - gradient_scale * aip
    if abs(denominator) < 1.0e-20:
        raise ValueError("ORCA Airy half-space reflection is singular")
    reflection = complex(numerator / denominator)
    vertical_derivative = horizontal / compressional_vertical
    xi_derivative = 2.0 * horizontal / gradient_scale**2
    f_derivative = (
        vertical_derivative * ai
        + compressional_vertical * aip * xi_derivative
    )
    g_derivative = gradient_scale * xi * ai * xi_derivative
    derivative = 2.0 * (
        compressional_vertical * ai * g_derivative
        - gradient_scale * aip * f_derivative
    ) / denominator**2
    return reflection, complex(derivative)


def _orca_native_airy_halfspace_reflections(
    layer: OasesLayer,
    frequency: float,
    horizontal: complex,
    *,
    compressional_vertical: complex | None = None,
    shear_vertical: complex | None = None,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
) -> tuple[complex, complex, complex, complex, complex]:
    """Return the final-solid ``Rmat`` imposed by ORCA's Airy halfspace.

    The compatibility ORCA configuration selects ``iiAih(1)=90.005`` for every
    complex-plane search.  ``airy_hsp.f`` stores that value as a single
    precision control: direction 90 degrees and the fractional magnitude.
    Reproducing that quantisation is material here; using literal 0.005
    moves the artificial endpoint enough to perturb the leaky roots.

    The returned P/P and S/S values are in the lower-half-plane
    convention.  ORCA's Airy halfspace has no P/S conversion, so the three
    coupling entries are zero.
    """

    if layer.shear_speed <= 0.0:
        raise ValueError("ORCA Airy halfspace requires an elastic layer")
    if frequency <= 0.0:
        raise ValueError("ORCA Airy halfspace requires positive frequency")
    if compressional_sheet not in {-1, 1} or shear_sheet not in {-1, 1}:
        raise ValueError("ORCA Pekeris sheet signs must be -1 or 1")

    encoded_gradient = np.float32(90.005)
    magnitude = float(abs(encoded_gradient) - int(abs(encoded_gradient)))
    direction = float(int(abs(encoded_gradient)))
    radians = direction * np.pi / 180.0
    delta_speed = magnitude * np.cos(radians)
    delta_attenuation = magnitude * np.sin(radians)
    thickness = 3.0 * layer.compressional_speed / frequency

    def airy_scale(
        speed: float,
        attenuation: float,
        wavelength_ratio: float,
    ) -> complex:
        endpoint_speed = speed + wavelength_ratio * delta_speed * speed
        attenuation_per_m_khz = attenuation / (0.001 * speed)
        endpoint_attenuation_per_m_khz = (
            attenuation_per_m_khz
            + wavelength_ratio
            * delta_attenuation
            * 54.575
            / (0.001 * speed)
        )
        endpoint_attenuation = (
            endpoint_attenuation_per_m_khz * 0.001 * endpoint_speed
        )
        initial_squared = np.conj(_complex_acoustic_wavenumber(
            frequency, speed, attenuation
        )) ** 2
        endpoint_squared = np.conj(_complex_acoustic_wavenumber(
            frequency, endpoint_speed, endpoint_attenuation
        )) ** 2
        # ``eta_calc`` uses this particular cube-root sheet for either Airy
        # halfspace, independently of the physical wave type.
        return complex(-((- (endpoint_squared - initial_squared) / thickness) ** (1.0 / 3.0)))

    lower_horizontal = complex(horizontal)

    def lower_gami(speed: float, attenuation: float, sheet: int) -> complex:
        wavenumber = np.conj(_complex_acoustic_wavenumber(
            frequency, speed, attenuation
        ))
        vertical = np.sqrt(wavenumber**2 - lower_horizontal**2 + 0.0j)
        if lower_horizontal.real > wavenumber.real and vertical.imag > 0.0:
            vertical = -vertical
        return complex(-1j * sheet * vertical)

    gami_p = (
        lower_gami(
            layer.compressional_speed,
            layer.compressional_attenuation,
            compressional_sheet,
        )
        if compressional_vertical is None
        else complex(compressional_vertical)
    )
    gami_s = (
        lower_gami(
            layer.shear_speed,
            layer.shear_attenuation,
            shear_sheet,
        )
        if shear_vertical is None
        else complex(shear_vertical)
    )
    eta_p = airy_scale(
        layer.compressional_speed, layer.compressional_attenuation, 1.0
    )
    eta_s = airy_scale(
        layer.shear_speed,
        layer.shear_attenuation,
        layer.compressional_speed / layer.shear_speed,
    )
    return (
        _orca_native_airy_halfspace_reflection(
            lower_horizontal, gami_p, eta_p
        ),
        0.0j,
        _orca_native_airy_halfspace_reflection(
            lower_horizontal, gami_s, eta_s
        ),
        0.0j,
        0.0j,
    )


def _orca_native_airy_halfspace_reflections_with_derivative(
    layer: OasesLayer,
    frequency: float,
    horizontal: complex,
    *,
    compressional_vertical: complex | None = None,
    shear_vertical: complex | None = None,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
) -> tuple[
    tuple[complex, complex, complex, complex, complex],
    tuple[complex, complex, complex, complex, complex],
]:
    """Return final-halfspace ``Rmat`` and its selected-sheet derivative.

    ``h_space.f`` supplies only P/P and S/S Airy reflections for this
    halfspace, so the P/S conversion entries and their derivatives are zero.
    The individual derivatives use the exact selected-sheet relation
    ``dgami/dk = k/gami`` already exercised by the scalar h-space test.
    """

    reflections = _orca_native_airy_halfspace_reflections(
        layer,
        frequency,
        horizontal,
        compressional_vertical=compressional_vertical,
        shear_vertical=shear_vertical,
        compressional_sheet=compressional_sheet,
        shear_sheet=shear_sheet,
    )
    if layer.shear_speed <= 0.0:
        raise ValueError("ORCA Airy halfspace requires an elastic layer")
    encoded_gradient = np.float32(90.005)
    magnitude = float(abs(encoded_gradient) - int(abs(encoded_gradient)))
    radians = float(int(abs(encoded_gradient))) * np.pi / 180.0
    delta_speed = magnitude * np.cos(radians)
    delta_attenuation = magnitude * np.sin(radians)
    thickness = 3.0 * layer.compressional_speed / frequency

    def airy_scale(speed: float, attenuation: float, wavelength_ratio: float) -> complex:
        endpoint_speed = speed + wavelength_ratio * delta_speed * speed
        attenuation_per_m_khz = attenuation / (0.001 * speed)
        endpoint_attenuation = (
            attenuation_per_m_khz
            + wavelength_ratio * delta_attenuation * 54.575 / (0.001 * speed)
        ) * 0.001 * endpoint_speed
        initial_squared = np.conj(
            _complex_acoustic_wavenumber(frequency, speed, attenuation)
        ) ** 2
        endpoint_squared = np.conj(
            _complex_acoustic_wavenumber(
                frequency, endpoint_speed, endpoint_attenuation
            )
        ) ** 2
        return complex(
            -((-(endpoint_squared - initial_squared) / thickness) ** (1.0 / 3.0))
        )

    def selected_vertical(
        speed: float, attenuation: float, sheet: int, supplied: complex | None
    ) -> complex:
        if supplied is not None:
            return complex(supplied)
        wavenumber = np.conj(
            _complex_acoustic_wavenumber(frequency, speed, attenuation)
        )
        vertical = np.sqrt(wavenumber**2 - horizontal**2 + 0.0j)
        if horizontal.real > wavenumber.real and vertical.imag > 0.0:
            vertical = -vertical
        return complex(-1j * sheet * vertical)

    gami_p = selected_vertical(
        layer.compressional_speed,
        layer.compressional_attenuation,
        compressional_sheet,
        compressional_vertical,
    )
    gami_s = selected_vertical(
        layer.shear_speed,
        layer.shear_attenuation,
        shear_sheet,
        shear_vertical,
    )
    _, derivative_p = _orca_native_airy_halfspace_reflection_with_derivative(
        horizontal,
        gami_p,
        airy_scale(layer.compressional_speed, layer.compressional_attenuation, 1.0),
    )
    _, derivative_s = _orca_native_airy_halfspace_reflection_with_derivative(
        horizontal,
        gami_s,
        airy_scale(
            layer.shear_speed,
            layer.shear_attenuation,
            layer.compressional_speed / layer.shear_speed,
        ),
    )
    return reflections, (derivative_p, 0.0j, derivative_s, 0.0j, 0.0j)


def _orca_continued_elastic_halfspace_impedance(
    layer: OasesLayer,
    frequency: float,
    horizontal: complex,
    state: _OrcaElasticPekerisState,
    *,
    contour_orientation: int = 1,
) -> tuple[complex, _OrcaElasticPekerisState]:
    """Evaluate one continued half-space point and return its next state."""

    gami_p, gami_s, next_state = state.advance(
        horizontal, contour_orientation=contour_orientation
    )
    impedance = _orca_elastic_halfspace_impedance_from_verticals(
        layer,
        frequency,
        np.asarray([horizontal], dtype=np.complex128),
        np.asarray([-1j * gami_p], dtype=np.complex128),
        np.asarray([-1j * gami_s], dtype=np.complex128),
    )
    return complex(impedance[0]), next_state


@dataclass(frozen=True)
class _OrcaElasticModalContext:
    """Shared fluid-side state for private elastic ORCA diagnostics."""

    adapted: OastEnvironment
    acoustic: tuple[OasesLayer, ...]
    top_layer: OasesLayer | None
    elastic_layer: OasesLayer
    elastic_interface: float
    reference_depth: float
    reference_speed: float
    reference_density: float
    reference_attenuation: float
    angular_frequency: float
    source_density: float


@dataclass(frozen=True)
class _OrcaNativeElasticStackContext:
    """Wave-number-independent state for one finite-stack contour walk."""

    modal: _OrcaElasticModalContext
    fluid: OasesLayer
    solid: tuple[OasesLayer, ...]


def _orca_native_elastic_stack_context(
    environment: OrcaEnvironment, frequency: float, *, maximum_step: float
) -> _OrcaNativeElasticStackContext:
    """Build immutable medium state once for a native finite-stack walk."""

    modal = _orca_elastic_modal_context(
        environment, frequency, maximum_step=maximum_step
    )
    first_elastic = next(
        index for index, layer in enumerate(modal.adapted.layers[1:], start=1)
        if layer.shear_speed > 0.0
    )
    segments = _orca_native_fluid_segments(environment)
    if not segments:
        raise ValueError("ORCA finite elastic stack needs a fluid overburden")
    _, depth, _, speed, _, attenuation, _, density = segments[-1]
    return _OrcaNativeElasticStackContext(
        modal=modal,
        fluid=OasesLayer(depth, speed, 0.0, attenuation, 0.0, density),
        solid=_orca_compact_elastic_stack(modal.adapted.layers[first_elastic:]),
    )


def _orca_elastic_modal_context(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_step: float,
    exact_fluid_gradients: bool = False,
    reference_depth: float | None = None,
) -> _OrcaElasticModalContext:
    adapted = orca_to_oast(
        environment,
        frequency,
        maximum_step=maximum_step,
        _allow_elastic_diagnostic=True,
        _exact_fluid_gradients=exact_fluid_gradients,
    )
    acoustic, _, _ = _oast_validate_acoustic_layers(adapted)
    first_elastic = next(
        index
        for index, layer in enumerate(adapted.layers[1:], start=1)
        if layer.shear_speed > 0.0
    )
    elastic_interface = adapted.layers[first_elastic].top_depth
    reference_candidates: list[tuple[float, float, float, float]] = []
    for depth, speed in zip(environment.water_depths, environment.water_speeds):
        reference_candidates.append((float(speed), float(depth), 1.0, 1.0e-30))
    depth = float(environment.water_depths[-1])
    for layer in environment.bottom_layers:
        if np.all(layer.shear_speed == 0.0):
            endpoints = (
                (0,)
                if layer.compressional_speed[0]
                == layer.compressional_speed[1]
                else (0, 1)
            )
            for endpoint in endpoints:
                reference_candidates.append(
                    (
                        float(layer.compressional_speed[endpoint]),
                        depth + endpoint * layer.thickness,
                        float(layer.density[endpoint]),
                        float(layer.compressional_attenuation[endpoint]),
                    )
                )
        depth += layer.thickness
    if not reference_candidates:
        raise ValueError("ORCA modal diagnostics require a fluid sound-speed reference")
    if reference_depth is None:
        # ORCA90 visits equal-speed duct minima from the deeper duct upward.
        # Python's ordinary ``min`` would instead retain the first profile
        # node, silently starting a tied multi-duct case on the wrong branch.
        selected_reference = min(
            reference_candidates,
            key=lambda candidate: (candidate[0], -candidate[1]),
        )
    else:
        selected_reference = min(
            reference_candidates,
            key=lambda candidate: abs(candidate[1] - reference_depth),
        )
        if not np.isclose(
            selected_reference[1], reference_depth, rtol=0.0, atol=1.0e-9
        ):
            raise ValueError("ORCA reference depth is not a fluid profile node")
    (
        reference_speed,
        selected_reference_depth,
        reference_density,
        reference_attenuation,
    ) = selected_reference
    source_layer = _oast_layer_at_depth(
        adapted.layers[1:], adapted.source_depth
    )
    return _OrcaElasticModalContext(
        adapted=adapted,
        acoustic=tuple(acoustic),
        top_layer=_oast_top_fluid(adapted),
        elastic_layer=adapted.layers[first_elastic],
        elastic_interface=elastic_interface,
        reference_depth=selected_reference_depth,
        reference_speed=reference_speed,
        reference_density=reference_density,
        reference_attenuation=_orca_attenuation_db_per_wavelength(
            reference_attenuation, reference_speed
        ),
        angular_frequency=2.0 * np.pi * frequency,
        source_density=float(source_layer.density),
    )


def _orca_elastic_wronskian_trace(
    environment: OrcaEnvironment,
    frequency: float,
    horizontal_path: npt.ArrayLike,
    *,
    maximum_step: float = 1.0,
) -> tuple[npt.NDArray[np.complex128], _OrcaElasticPekerisState]:
    """Evaluate the elastic modal characteristic while continuing its sheet.

    This is deliberately a path operation rather than a callable root
    function: every successive point inherits the native P/S sheet state.
    It is the direct predecessor of ORCA's contour follower, not production
    mode enumeration.
    """

    context = _orca_elastic_modal_context(
        environment, frequency, maximum_step=maximum_step
    )
    path = np.asarray(horizontal_path, dtype=np.complex128)
    if path.ndim != 1:
        raise ValueError("ORCA elastic Wronskian trace must be one-dimensional")
    state = _OrcaElasticPekerisState.from_layer(
        context.elastic_layer, frequency
    )
    characteristic = np.empty(path.shape, dtype=np.complex128)
    for index, horizontal in enumerate(path):
        impedance, state = _orca_continued_elastic_halfspace_impedance(
            context.elastic_layer, frequency, complex(horizontal), state
        )
        values = np.asarray([horizontal], dtype=np.complex128)
        alphas = [
            np.sqrt(
                values**2 - _oast_acoustic_wavenumber(layer, frequency) ** 2
            )
            for layer in context.acoustic
        ]
        bottom_flux = 1j * context.angular_frequency / impedance
        upper = _oast_state_from_surface(
            context.acoustic,
            alphas,
            values,
            frequency,
            context.adapted.source_depth,
            context.top_layer,
            None,
        )
        lower = _oast_state_from_bottom(
            context.acoustic,
            alphas,
            values,
            frequency,
            context.adapted.source_depth,
            context.top_layer,
            None,
            np.asarray([bottom_flux]),
        )
        characteristic[index] = upper[0][0] * lower[1][0] - upper[1][0] * lower[0][0]
    return characteristic, state


def _orca_elastic_reflection_components_from_impedance(
    context: _OrcaElasticModalContext,
    frequency: float,
    horizontal: complex,
    impedance: complex,
) -> tuple[complex, complex, complex, complex]:
    """Return native ``R1``, ``R2`` and reference-wave amplitudes.

    The two returned amplitudes are the unnormalised up- and down-going
    components of the top-constrained state at ORCA's reference depth.  They
    are retained here because ``mode_fun`` normalises that *same* state with
    ``sqrt(-2*k/(rho*dW/dk))`` rather than with a Wronskian residue.
    """

    values = np.asarray([horizontal], dtype=np.complex128)
    alphas = [
        np.sqrt(values**2 - _oast_acoustic_wavenumber(layer, frequency) ** 2)
        for layer in context.acoustic
    ]
    reference_layer = OasesLayer(
        top_depth=context.reference_depth,
        compressional_speed=context.reference_speed,
        shear_speed=0.0,
        compressional_attenuation=context.reference_attenuation,
        shear_attenuation=0.0,
        density=context.reference_density,
    )
    reference_alpha = np.sqrt(
        values**2 - _oast_acoustic_wavenumber(reference_layer, frequency) ** 2
    )[0]
    impedance_value = complex(np.asarray(impedance, dtype=np.complex128).reshape(-1)[0])
    bottom_flux = np.asarray(
        [1j * context.angular_frequency / impedance_value],
        dtype=np.complex128,
    )
    upper = _oast_state_from_surface(
        context.acoustic,
        alphas,
        values,
        frequency,
        context.reference_depth,
        context.top_layer,
        None,
    )
    lower = _oast_state_from_bottom(
        context.acoustic,
        alphas,
        values,
        frequency,
        context.reference_depth,
        context.top_layer,
        None,
        bottom_flux,
    )
    alpha = reference_alpha
    density = context.reference_density
    if abs(alpha) < 1.0e-20:
        raise ValueError("ORCA reflection product is singular at a branch point")

    def reflection(state: tuple[npt.NDArray[np.complex128], npt.NDArray[np.complex128]]) -> complex:
        pressure = state[0][0]
        flux = state[1][0]
        downward = 0.5 * (pressure - density * flux / alpha)
        upward = 0.5 * (pressure + density * flux / alpha)
        if abs(downward) < 1.0e-20:
            raise ValueError("ORCA reflection product has zero downward wave")
        return complex(upward / downward)

    # ``upper`` is the state constrained at the top boundary.  Its upward
    # component is the incident wave, hence native R1 is down/up.  ``lower``
    # is constrained at the bottom boundary, where native R2 is up/down.
    upper_downward = 0.5 * (
        upper[0][0] - density * upper[1][0] / alpha
    )
    upper_upward = 0.5 * (
        upper[0][0] + density * upper[1][0] / alpha
    )
    lower_reflection = reflection(lower)
    if abs(upper_upward) < 1.0e-20:
        raise ValueError("ORCA reflection product has zero upper reflection")
    top_reflection = complex(upper_downward / upper_upward)
    return top_reflection, lower_reflection, complex(upper_upward), complex(alpha)


def _orca_native_fluid_segments(
    environment: "OrcaEnvironment",
) -> tuple[tuple[float, float, float, float, float, float, float, float], ...]:
    """Return the exact fluid profiles below ORCA's surface.

    Each tuple is ``(top, bottom, c_top, c_bottom, att_top, att_bottom,
    rho_top, rho_bottom)``. Unlike the OAST bridge, this retains ORCA's two
    endpoint complex wavenumbers and densities.  The former are required by
    ``ep_calc`` on the leaky side of the P branch point; the latter feed the
    source-style ``rhofac`` interfaces and density-aware mode normalisation.
    """

    segments: list[
        tuple[float, float, float, float, float, float, float, float]
    ] = []
    for index in range(environment.water_depths.size - 1):
        segments.append(
            (
                float(environment.water_depths[index]),
                float(environment.water_depths[index + 1]),
                float(environment.water_speeds[index]),
                float(environment.water_speeds[index + 1]),
                0.0,
                0.0,
                1.0,
                1.0,
            )
        )
    depth = float(environment.water_depths[-1])
    for layer in environment.bottom_layers:
        if np.any(layer.shear_speed != 0.0):
            break
        segments.append(
            (
                depth,
                depth + float(layer.thickness),
                float(layer.compressional_speed[0]),
                float(layer.compressional_speed[1]),
                _orca_attenuation_db_per_wavelength(
                    float(layer.compressional_attenuation[0]),
                    float(layer.compressional_speed[0]),
                ),
                _orca_attenuation_db_per_wavelength(
                    float(layer.compressional_attenuation[1]),
                    float(layer.compressional_speed[1]),
                ),
                float(layer.density[0]),
                float(layer.density[1]),
            )
        )
        depth += float(layer.thickness)
    if not segments:
        raise ValueError("ORCA native fluid state requires at least one fluid layer")
    return tuple(segments)


def _orca_has_fluid_density_gradient(environment: "OrcaEnvironment") -> bool:
    """Whether an elastic case needs the P--SV Green-function path.

    The native modal controller has an exact Airy propagator for sound-speed
    gradients at constant density, but variable density changes the fluid
    differential operator.  The shared OAST field engine already represents
    that profile through its controlled finite-layer discretisation, so use it
    as the production field path rather than entering a modal-only
    normalisation route.
    """

    return any(
        np.all(layer.shear_speed == 0.0)
        and not np.isclose(layer.density[0], layer.density[1])
        for layer in environment.bottom_layers
    )


def _orca_native_fluid_propagator(
    horizontal: complex,
    frequency: float,
    segment: tuple[float, float, float, float, float, float, float, float],
    start_depth: float,
    stop_depth: float,
) -> npt.NDArray[np.complex128]:
    """Return the exact ORCA pressure/derivative propagator for one slice."""

    (
        top,
        bottom,
        speed_top,
        speed_bottom,
        attenuation_top,
        attenuation_bottom,
        density_top,
        _,
    ) = segment
    thickness = bottom - top
    if not top <= start_depth <= bottom or not top <= stop_depth <= bottom:
        raise ValueError("ORCA fluid propagation endpoints lie outside their layer")
    first_squared = np.conj(_complex_acoustic_wavenumber(
        frequency, speed_top, attenuation_top
    )) ** 2
    second_squared = np.conj(_complex_acoustic_wavenumber(
        frequency, speed_bottom, attenuation_bottom
    )) ** 2
    if abs(second_squared - first_squared) < 1.0e-18:
        gami = np.sqrt(horizontal**2 - first_squared + 0.0j)
        distance = stop_depth - start_depth
        cosine = np.cosh(gami * distance)
        sine = np.sinh(gami * distance)
        return np.asarray(
            [
                [cosine, density_top * sine / gami],
                [gami * sine / density_top, cosine],
            ],
            dtype=np.complex128,
        )

    # This is the ndv=1 mathematical core of ``ep_calc``.  Its Airy scale
    # uses the exact complex endpoint k^2 values, whereas the OAST gradient
    # helper assumes a common attenuation ratio and therefore diverges on
    # ORCA's lossy P-to-S continuation.
    eta = complex(-((-(second_squared - first_squared) / thickness) ** (1.0 / 3.0)))
    eta_squared = eta**2

    def basis(depth: float) -> npt.NDArray[np.complex128]:
        fraction = (depth - top) / thickness
        local_squared = first_squared + fraction * (second_squared - first_squared)
        xi = (horizontal**2 - local_squared) / eta_squared
        ai, aip, bi, bip = airy(xi)
        return np.asarray(
            [
                [ai, bi],
                [-eta * aip / density_top, -eta * bip / density_top],
            ],
            dtype=np.complex128,
        )

    return np.asarray(
        basis(stop_depth) @ np.linalg.inv(basis(start_depth)),
        dtype=np.complex128,
    )


def _orca_native_fluid_state_from_surface(
    environment: "OrcaEnvironment",
    frequency: float,
    horizontal: complex,
    depth: float,
) -> tuple[complex, complex]:
    """Return ORCA's top-constrained fluid state at ``depth``.

    This is the direct counterpart of the fluid portion of ``mode_fun``.
    The state is the pressure-like mode value and its density-scaled vertical
    derivative, initialized by the pressure-release surface condition.  It
    deliberately uses the native Airy/isovelocity propagator instead of the
    midpoint OAST bridge: an ORCA density-gradient layer has a linearly
    sampled ``rho_sr`` but a single layer propagator and must not acquire
    artificial internal density interfaces while forming a modal residue.

    It is intentionally limited to the fluid overburden.  P--SV continuation
    below the first elastic interface remains owned by the finite-stack mode
    routine that calls this helper for its hand-off state.
    """

    if not np.isfinite(depth):
        raise ValueError("ORCA native fluid state depth must be finite")
    segments = _orca_native_fluid_segments(environment)
    surface = float(segments[0][0])
    fluid_bottom = float(segments[-1][1])
    if depth < surface - 1.0e-12 or depth > fluid_bottom + 1.0e-12:
        raise ValueError("ORCA native fluid state depth lies outside the fluid profile")

    # This is the same arbitrary surface normalization as
    # ``_oast_state_from_surface``.  The later ``dW/dk`` scale removes its
    # magnitude, while retaining the surface phase convention.
    state = np.asarray((0.0j, 1.0 + 0.0j), dtype=np.complex128)
    for segment in segments:
        top, bottom = float(segment[0]), float(segment[1])
        if depth <= top + 1.0e-12:
            break
        stop = min(depth, bottom)
        state = _orca_native_fluid_propagator(
            horizontal, frequency, segment, top, stop
        ) @ state
        if depth <= bottom + 1.0e-12:
            break
    return complex(state[0]), complex(state[1])


def _orca_native_scaled_fluid_state_from_surface(
    environment: "OrcaEnvironment",
    frequency: float,
    horizontal: complex,
    depth: float,
) -> tuple[complex, complex, float]:
    """Return a bounded native fluid state and its removed log amplitude.

    ``rx_ek_calc`` carries the modal state at each layer endpoint separately
    from ``Aplay``.  The physical ``phi`` is only reconstructed when
    ``rx_mode_fun`` samples a source or receiver.  Keeping the same split is
    essential once a continued root contains an evanescent water-column leg:
    multiplying every physical transfer matrix first can overflow even when
    the final *relative* mode value is well conditioned.

    The pressure/flux pair returned here has been divided by a positive real
    scale after every propagated segment.  ``log_amplitude`` records that
    scale, so two calls can form a physical state ratio without recreating
    the potentially enormous intermediate amplitude.  The older public
    helper above intentionally remains an exact physical-state convenience
    for small, non-continuation diagnostics.
    """

    if not np.isfinite(depth):
        raise ValueError("ORCA native fluid state depth must be finite")
    segments = _orca_native_fluid_segments(environment)
    surface = float(segments[0][0])
    fluid_bottom = float(segments[-1][1])
    if depth < surface - 1.0e-12 or depth > fluid_bottom + 1.0e-12:
        raise ValueError("ORCA native fluid state depth lies outside the fluid profile")

    state = np.asarray((0.0j, 1.0 + 0.0j), dtype=np.complex128)
    log_amplitude = 0.0
    for segment in segments:
        top, bottom = float(segment[0]), float(segment[1])
        if depth <= top + 1.0e-12:
            break
        stop = min(depth, bottom)
        state = _orca_native_fluid_propagator(
            horizontal, frequency, segment, top, stop
        ) @ state
        magnitude = float(np.max(np.abs(state)))
        if not np.isfinite(magnitude) or magnitude == 0.0:
            raise FloatingPointError("ORCA native fluid state lost its bounded scale")
        state /= magnitude
        log_amplitude += float(np.log(magnitude))
        if depth <= bottom + 1.0e-12:
            break
    return complex(state[0]), complex(state[1]), log_amplitude


def _orca_native_scairey3_mode_basis(
    argument: complex,
    *,
    solution: int,
) -> tuple[complex, complex, complex, complex, complex]:
    """Return ORCA ``scairy3``'s scaled Airy pair at one depth.

    ``mode_fun`` cannot use an ordinary Ai/Bi transfer matrix once a leaky
    root has a large positive Airy exponent: its two physical columns then
    cancel before the source or receiver is sampled.  ORCA's ``scairy3``
    instead retains Ai and a rotated-Ai companion with opposite exponential
    factors.  This is the ndv=1, real-depth part of that routine; complex
    source-point ``src_recalc`` remains a separate, explicitly unsupported
    branch.
    """

    if solution not in {-1, 1}:
        raise ValueError("ORCA scairy3 solution must be -1 or 1")
    value = complex(argument)
    zeta = complex((2.0 / 3.0) * value * np.sqrt(value + 0.0j))
    positive_rotation = np.exp(-2j * np.pi / 3.0)
    negative_rotation = np.exp(2j * np.pi / 3.0)
    initial_rotation = (
        positive_rotation if value.imag >= 0.0 else negative_rotation
    )
    ai, aip, _, _ = airye(value)
    rotated = value * initial_rotation
    rotated_zeta = complex((2.0 / 3.0) * rotated * np.sqrt(rotated + 0.0j))
    companion, companion_derivative, _, _ = airye(rotated)
    companion_scale = np.exp(-rotated_zeta - zeta)
    bi = complex(companion * companion_scale)
    bip = complex(initial_rotation * companion_derivative * companion_scale)
    ai, aip = complex(ai), complex(aip)

    # ``scairy3`` fixes the companion globally to the solution selected by
    # ``scairy2`` at the layer endpoints.  The frozen native mode path uses
    # solution +1; keep the complementary case because it is required by
    # the same source routine after an opposite-side endpoint selection.
    desired_rotation = positive_rotation if solution == 1 else negative_rotation
    if initial_rotation != desired_rotation:
        if zeta.real > 0.0:
            factor = np.exp(-2.0 * zeta)
            bi = -(initial_rotation * ai * factor + desired_rotation * bi)
            bip = -(initial_rotation * aip * factor + desired_rotation * bip)
        elif zeta.real < -50.0:
            raise ValueError("ORCA scairy3 companion needs layer splitting")
        else:
            factor = np.exp(-zeta)
            bi = -(
                initial_rotation * ai * factor + desired_rotation * bi / factor
            )
            bip = -(
                initial_rotation * aip * factor
                + desired_rotation * bip / factor
            )
            ai *= factor
            aip *= factor
            zeta = 0.0j
    return ai, aip, bi, bip, zeta


def _orca_native_airy_mode_state_from_reference(
    horizontal: complex,
    frequency: float,
    segment: tuple[float, float, float, float, float, float, float, float],
    reference_depth: float,
    reference_state: npt.NDArray[np.complex128],
    depth: float,
) -> npt.NDArray[np.complex128]:
    """Evaluate an Airy-layer modal state with ORCA's scaled basis.

    Coefficients are scaled at the reference depth, so only differences of
    Airy exponents enter the evaluation at ``depth``.  This is equivalent to
    ``mode_fun → em_calc`` for real source/receiver depths and avoids the
    unstable matrix inverse used by the generic physical propagator.
    """

    (
        top,
        bottom,
        speed_top,
        speed_bottom,
        attenuation_top,
        attenuation_bottom,
        density_top,
        _,
    ) = segment
    thickness = bottom - top
    if thickness <= 0.0:
        raise ValueError("ORCA reference Airy layer needs positive thickness")
    first_squared = np.conj(
        _complex_acoustic_wavenumber(frequency, speed_top, attenuation_top)
    ) ** 2
    second_squared = np.conj(
        _complex_acoustic_wavenumber(frequency, speed_bottom, attenuation_bottom)
    ) ** 2
    eta = complex(-((-(second_squared - first_squared) / thickness) ** (1.0 / 3.0)))
    if abs(eta) < 1.0e-20:
        raise ValueError("ORCA reference Airy layer needs nonzero eta")

    def argument_at(sample_depth: float) -> complex:
        fraction = (sample_depth - top) / thickness
        local_squared = first_squared + fraction * (second_squared - first_squared)
        return complex((horizontal**2 - local_squared) / eta**2)

    reference = np.asarray(reference_state, dtype=np.complex128)
    if reference.shape != (2,):
        raise ValueError("ORCA reference mode state must contain pressure and flux")
    ai_ref, aip_ref, bi_ref, bip_ref, zeta_ref = _orca_native_scairey3_mode_basis(
        argument_at(reference_depth), solution=1
    )
    coefficients = np.linalg.solve(
        np.asarray(
            (
                (ai_ref, bi_ref),
                (-eta * aip_ref / density_top, -eta * bip_ref / density_top),
            ),
            dtype=np.complex128,
        ),
        reference,
    )
    ai, aip, bi, bip, zeta = _orca_native_scairey3_mode_basis(
        argument_at(depth), solution=1
    )
    first = coefficients[0] * np.exp(zeta_ref - zeta)
    second = coefficients[1] * np.exp(-zeta_ref + zeta)
    return np.asarray(
        (
            first * ai + second * bi,
            -eta * (first * aip + second * bip) / density_top,
        ),
        dtype=np.complex128,
    )


def _orca_native_fluid_mode_from_reference(
    environment: "OrcaEnvironment",
    frequency: float,
    horizontal: complex,
    reference_depth: float,
    reference_state: npt.NDArray[np.complex128],
    depth: float,
) -> complex:
    """Propagate an ORCA ``mode_fun`` fluid state from its duct reference.

    ``mode_fun.f`` initialises ``phi`` and ``dphi`` from ``R1`` at the
    selected sound-speed reference, then propagates that *modal* state to
    source and receiver depths.  A surface-normalised state is equivalent
    only while no unstable Airy component has become relevant.  This helper
    provides the exact isovelocity/Airy transfer from the reference state
    when source and receiver lie in its same constant-density fluid segment.
    Density-interface exponent bookkeeping is intentionally left to the
    existing scaled surface path until the complete native ``rhofac`` ledger
    is carried alongside it.
    """

    if not np.isfinite(reference_depth) or not np.isfinite(depth):
        raise ValueError("ORCA reference mode depths must be finite")
    segments = _orca_native_fluid_segments(environment)
    if not segments:
        raise ValueError("ORCA reference mode needs a fluid profile")
    try:
        segment = next(
            segment
            for segment in segments
            if float(segment[0]) - 1.0e-12
            <= reference_depth
            <= float(segment[1]) + 1.0e-12
        )
    except StopIteration as error:
        raise ValueError("ORCA reference depth lies outside the fluid profile") from error
    top, bottom = float(segment[0]), float(segment[1])
    if not top - 1.0e-12 <= depth <= bottom + 1.0e-12:
        raise ValueError(
            "ORCA reference mode needs source and receiver in its reference layer"
        )
    if not np.isclose(segment[6], segment[7], rtol=0.0, atol=1.0e-12):
        raise ValueError("ORCA reference mode needs a constant-density reference layer")
    state = np.asarray(reference_state, dtype=np.complex128).copy()
    if state.shape != (2,):
        raise ValueError("ORCA reference mode state must contain pressure and flux")

    if not np.isclose(segment[2], segment[3]) or not np.isclose(
        segment[4], segment[5]
    ):
        state = _orca_native_airy_mode_state_from_reference(
            horizontal,
            frequency,
            segment,
            reference_depth,
            state,
            depth,
        )
    elif depth > reference_depth:
        state = _orca_native_fluid_propagator(
            horizontal, frequency, segment, reference_depth, depth
        ) @ state
    elif depth < reference_depth:
        propagator = _orca_native_fluid_propagator(
            horizontal, frequency, segment, depth, reference_depth
        )
        try:
            state = np.linalg.solve(propagator, state)
        except np.linalg.LinAlgError as error:
            raise ValueError("ORCA reference mode propagation is singular") from error
    return complex(_orca_local_density(environment, depth) * state[0])


def _orca_native_stable_airy_propagator(
    horizontal: complex,
    frequency: float,
    *,
    upper_speed: float,
    lower_speed: float,
    upper_attenuation: float,
    lower_attenuation: float,
    thickness: float,
    toward_surface: bool = False,
) -> tuple[npt.NDArray[np.complex128], complex]:
    """Port ORCA ``ep_calc``'s stable, ndv=1 Airy matrix.

    ORCA does not pass a physical transfer matrix to ``rp_flay``.  It
    factors the dominant exponential from the two Airy solutions, returning
    a bounded matrix and the removed exponent separately.  ``toward_surface``
    selects which endpoint ORCA supplies as ``xi1``.  Its two ``rp_calc``
    calls traverse their fluid stacks in opposite directions, so this order
    is part of the native recurrence.

    The returned four entries have the same ordering as the Fortran
    ``e11,e12,e21,e22`` arguments, followed by ``zzexp``.
    """

    if thickness <= 0.0:
        raise ValueError("ORCA Airy propagator requires positive thickness")
    if upper_speed <= 0.0 or lower_speed <= 0.0:
        raise ValueError("ORCA Airy propagator requires positive endpoint speeds")

    if toward_surface:
        first_speed, first_attenuation = upper_speed, upper_attenuation
        second_speed, second_attenuation = lower_speed, lower_attenuation
    else:
        first_speed, first_attenuation = lower_speed, lower_attenuation
        second_speed, second_attenuation = upper_speed, upper_attenuation
    first_squared = np.conj(_complex_acoustic_wavenumber(
        frequency, first_speed, first_attenuation
    )) ** 2
    second_squared = np.conj(_complex_acoustic_wavenumber(
        frequency, second_speed, second_attenuation
    )) ** 2
    eta = complex(-((-(second_squared - first_squared) / thickness) ** (1.0 / 3.0)))
    eta_squared = eta**2
    if abs(eta_squared) < 1.0e-20:
        raise ValueError("ORCA Airy propagator requires a nonzero sound-speed gradient")
    xi1 = (horizontal**2 - first_squared) / eta_squared
    xi2 = (horizontal**2 - second_squared) / eta_squared

    zeta1 = (2.0 / 3.0) * xi1 * np.sqrt(xi1 + 0.0j)
    zeta2 = (2.0 / 3.0) * xi2 * np.sqrt(xi2 + 0.0j)
    positive_rotation = np.exp(-2j * np.pi / 3.0)
    negative_rotation = np.exp(2j * np.pi / 3.0)

    def stable_pair(
        xi: complex,
        zeta: complex,
        rotation: complex,
    ) -> tuple[complex, complex, complex, complex]:
        ai, aip, _, _ = airye(xi)
        rotated = xi * rotation
        rotated_zeta = (2.0 / 3.0) * rotated * np.sqrt(rotated + 0.0j)
        bi, bip, _, _ = airye(rotated)
        # ``CLAIRY(...,IRET=1)`` stores Ai(xi) times exp(zeta) and its
        # rotated companion times exp(-zeta).  ``airye`` supplies the first
        # scaling; this factor supplies the latter without materialising the
        # exponentially large physical function.
        companion_scale = np.exp(-rotated_zeta - zeta)
        return (
            complex(ai),
            complex(aip),
            complex(bi * companion_scale),
            complex(rotation * bip * companion_scale),
        )

    # ``scairy2`` initially picks the rotated companion separately for each
    # endpoint.  A gradient layer can straddle the Airy real axis even when
    # the horizontal path has not crossed a Pekeris cut.  Applying one
    # preselected rotation to both endpoints looks harmless at isolated
    # roots, but introduces a false jump in the stable propagator while a
    # leaky contour crosses that axis.  Preserve the original per-endpoint
    # choice first, then reproduce ``ai_flip`` to express both endpoints in
    # the same independent-solution pair.
    rotation1 = positive_rotation if xi1.imag >= 0.0 else negative_rotation
    rotation2 = positive_rotation if xi2.imag >= 0.0 else negative_rotation
    ai1, aip1, bi1, bip1 = stable_pair(xi1, zeta1, rotation1)
    ai2, aip2, bi2, bip2 = stable_pair(xi2, zeta2, rotation2)

    def flip_companion(
        ai: complex,
        aip: complex,
        bi: complex,
        bip: complex,
        zeta: complex,
        from_rotation: complex,
        to_rotation: complex,
    ) -> tuple[complex, complex, complex, complex]:
        """Port the bounded branches of ORCA ``ai_flip``.

        The source routine changes a companion Ai rotation rather than
        changing the physical solution.  Its scaled form has two branches;
        both are required because the attenuation continuation can make the
        Airy exponent slightly negative before the P-to-S join.
        """

        if zeta.real > 0.0:
            factor = np.exp(-2.0 * zeta)
            return (
                ai,
                aip,
                -(from_rotation * ai * factor + to_rotation * bi),
                -(from_rotation * aip * factor + to_rotation * bip),
            )
        if zeta.real < -50.0:
            raise ValueError("ORCA Airy companion flip needs layer splitting")
        factor = np.exp(-zeta)
        flipped_bi = -(from_rotation * ai * factor + to_rotation * bi / factor)
        flipped_bip = -(from_rotation * aip * factor + to_rotation * bip / factor)
        return ai * factor, aip * factor, flipped_bi, flipped_bip

    if xi1.imag >= 0.0 and xi2.imag < 0.0:
        if zeta2.real > zeta1.real:
            ai2, aip2, bi2, bip2 = flip_companion(
                ai2,
                aip2,
                bi2,
                bip2,
                zeta2,
                negative_rotation,
                positive_rotation,
            )
        else:
            ai1, aip1, bi1, bip1 = flip_companion(
                ai1,
                aip1,
                bi1,
                bip1,
                zeta1,
                positive_rotation,
                negative_rotation,
            )
    elif xi2.imag >= 0.0 and xi1.imag < 0.0:
        if zeta1.real > zeta2.real:
            ai1, aip1, bi1, bip1 = flip_companion(
                ai1,
                aip1,
                bi1,
                bip1,
                zeta1,
                negative_rotation,
                positive_rotation,
            )
        else:
            ai2, aip2, bi2, bip2 = flip_companion(
                ai2,
                aip2,
                bi2,
                bip2,
                zeta2,
                positive_rotation,
                negative_rotation,
            )
    determinant = ai1 * bip1 - aip1 * bi1
    if abs(determinant) < 1.0e-20:
        raise ValueError("ORCA stable Airy basis is singular")
    difference = zeta1 - zeta2
    if difference.real > 0.0:
        exponent = difference
        factor = np.exp(-2.0 * difference)
        e11 = (ai2 * bip1 - factor * bi2 * aip1) / determinant
        e12 = (-ai2 * bi1 + factor * bi2 * ai1) / (-determinant * eta)
        e21 = -eta * (aip2 * bip1 - factor * bip2 * aip1) / determinant
        e22 = (-aip2 * bi1 + factor * bip2 * ai1) / determinant
    else:
        exponent = -difference
        factor = np.exp(2.0 * difference)
        e11 = (factor * ai2 * bip1 - bi2 * aip1) / determinant
        e12 = (-factor * ai2 * bi1 + bi2 * ai1) / (-determinant * eta)
        e21 = -eta * (factor * aip2 * bip1 - bip2 * aip1) / determinant
        e22 = (-factor * aip2 * bi1 + bip2 * ai1) / determinant
    return np.asarray(((e11, e12), (e21, e22)), dtype=np.complex128), complex(exponent)


def _orca_native_stable_airy_propagator_with_derivative(
    horizontal: complex,
    frequency: float,
    *,
    upper_speed: float,
    lower_speed: float,
    upper_attenuation: float,
    lower_attenuation: float,
    thickness: float,
    toward_surface: bool = False,
) -> tuple[
    npt.NDArray[np.complex128],
    complex,
    npt.NDArray[np.complex128],
]:
    """Return ``ep_calc``'s bounded Airy matrix and analytic ``dE/dk``.

    The stable Airy basis and its removed exponential are intentionally owned
    by :func:`_orca_native_stable_airy_propagator`.  The derivative identities
    below are the ``airy_prop.f`` ``ndv=2`` equations; critically, they
    differentiate the already-scaled matrix rather than reconstructing an
    unstable physical Airy transfer matrix.
    """

    matrix, exponent = _orca_native_stable_airy_propagator(
        horizontal,
        frequency,
        upper_speed=upper_speed,
        lower_speed=lower_speed,
        upper_attenuation=upper_attenuation,
        lower_attenuation=lower_attenuation,
        thickness=thickness,
        toward_surface=toward_surface,
    )
    if toward_surface:
        first_speed, first_attenuation = upper_speed, upper_attenuation
        second_speed, second_attenuation = lower_speed, lower_attenuation
    else:
        first_speed, first_attenuation = lower_speed, lower_attenuation
        second_speed, second_attenuation = upper_speed, upper_attenuation
    first_squared = np.conj(
        _complex_acoustic_wavenumber(frequency, first_speed, first_attenuation)
    ) ** 2
    second_squared = np.conj(
        _complex_acoustic_wavenumber(frequency, second_speed, second_attenuation)
    ) ** 2
    eta = complex(-((-(second_squared - first_squared) / thickness) ** (1.0 / 3.0)))
    eta_squared = eta**2
    if abs(eta_squared) < 1.0e-20:
        raise ValueError("ORCA Airy propagator requires a nonzero sound-speed gradient")
    xi_first = (horizontal**2 - first_squared) / eta_squared
    xi_second = (horizontal**2 - second_squared) / eta_squared
    e11, e12 = matrix[0]
    e21, e22 = matrix[1]
    dxi_dk = 2.0 * horizontal / eta_squared
    e21_over_eta = e21 / eta
    eta_e12 = eta * e12
    derivative = np.asarray(
        (
            (
                dxi_dk * (xi_first * eta_e12 - e21_over_eta),
                dxi_dk * (e11 - e22) / eta,
            ),
            (
                dxi_dk * (xi_first * e22 - xi_second * e11) * eta,
                dxi_dk * (e21_over_eta - xi_second * eta_e12),
            ),
        ),
        dtype=np.complex128,
    )
    return matrix, exponent, derivative


def _orca_native_isospeed_rp_flay_matrix_with_derivative(
    horizontal: complex,
    frequency: float,
    segment: tuple[float, float, float, float, float, float, float, float],
    start_depth: float,
    stop_depth: float,
) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.complex128]]:
    """Return the isospeed ``rp_flay`` matrix entries and analytic derivative."""

    _, _, speed, _, attenuation, _, density, _ = segment
    wavenumber = np.conj(_complex_acoustic_wavenumber(frequency, speed, attenuation))
    vertical = np.sqrt(horizontal**2 - wavenumber**2 + 0.0j)
    if abs(vertical) < 1.0e-20:
        raise ValueError("ORCA isospeed propagator derivative is singular")
    distance = stop_depth - start_depth
    cosine = np.cosh(vertical * distance)
    sine = np.sinh(vertical * distance)
    derivative_vertical = horizontal / vertical
    derivative_cosine = sine * distance * derivative_vertical
    derivative_sine_over_vertical = derivative_vertical * (
        distance * cosine * vertical - sine
    ) / vertical**2
    return (
        np.asarray(
            ((cosine, sine / vertical), (vertical * sine, cosine)),
            dtype=np.complex128,
        ),
        np.asarray(
            (
                (derivative_cosine, derivative_sine_over_vertical),
                (
                    derivative_vertical * (sine + vertical * distance * cosine),
                    derivative_cosine,
                ),
            ),
            dtype=np.complex128,
        ),
    )


def _orca_native_bottom_reflection_exact(
    environment: "OrcaEnvironment",
    context: _OrcaElasticModalContext,
    frequency: float,
    horizontal: complex,
    *,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
    compressional_vertical: complex | None = None,
    shear_vertical: complex | None = None,
) -> complex:
    """Evaluate one native bottom-side fluid reflection recurrence.

    This remains a private diagnostic while the matching native R1 and
    characteristic controller are migrated.  Its role is to provide a
    reproducible bridge from the migrated final-solid Rmat to the original
    fluid reference plane, without midpoint discretisation.
    """

    segments = _orca_native_fluid_segments(environment)
    interface = segments[-1]
    (
        _,
        interface_depth,
        _,
        interface_speed,
        _,
        interface_attenuation,
        _,
        density,
    ) = interface
    fluid = OasesLayer(
        top_depth=interface_depth,
        compressional_speed=interface_speed,
        shear_speed=0.0,
        compressional_attenuation=interface_attenuation,
        shear_attenuation=0.0,
        density=density,
    )
    interface_reflection = _orca_native_elastic_interface_reflection(
        fluid,
        context.elastic_layer,
        frequency,
        horizontal,
        compressional_sheet=compressional_sheet,
        shear_sheet=shear_sheet,
        solid_reflections=_orca_native_airy_halfspace_reflections(
            context.elastic_layer,
            frequency,
            horizontal,
            compressional_sheet=compressional_sheet,
            shear_sheet=shear_sheet,
            compressional_vertical=compressional_vertical,
            shear_vertical=shear_vertical,
        ),
        compressional_vertical=compressional_vertical,
        shear_vertical=shear_vertical,
    )
    if abs(1.0 + interface_reflection) < 1.0e-20:
        raise ValueError("ORCA fluid-solid reflection has singular interface state")
    reflection = interface_reflection
    target = context.reference_depth
    for index in range(len(segments) - 1, -1, -1):
        segment = segments[index]
        top, bottom = segment[:2]
        if target >= bottom:
            break
        start = max(target, top)
        (
            _,
            _,
            speed_top,
            speed_bottom,
            attenuation_top,
            attenuation_bottom,
            density_top,
            _,
        ) = segment
        if not np.isclose(start, top):
            raise ValueError(
                "native modal propagation requires complete fluid-layer segments"
            )
        if np.isclose(speed_top, speed_bottom) and np.isclose(
            attenuation_top, attenuation_bottom
        ):
            # The existing direct physical matrix is safe for a homogeneous
            # layer; it has no large Airy exponential to factor out.
            propagator = _orca_native_fluid_propagator(
                horizontal, frequency, segment, start, bottom
            )
            e11 = propagator[0, 0]
            e12 = propagator[0, 1] / density_top
            e21 = propagator[1, 0] * density_top
            e22 = propagator[1, 1]
        else:
            # ``rp_flay`` consumes the bounded ``ep_calc`` values directly;
            # converting them back to a physical transfer matrix would undo
            # the original exponential stabilization.
            stable, _ = _orca_native_stable_airy_propagator(
                horizontal,
                frequency,
                upper_speed=speed_top,
                lower_speed=speed_bottom,
                upper_attenuation=attenuation_top,
                lower_attenuation=attenuation_bottom,
                thickness=bottom - top,
                toward_surface=True,
            )
            e11, e12 = stable[0]
            e21, e22 = stable[1]
        fraction = (start - top) / (bottom - top)
        local_speed = speed_top + fraction * (speed_bottom - speed_top)
        local_attenuation = attenuation_top + fraction * (
            attenuation_bottom - attenuation_top
        )
        if start == top and index > 0:
            # At a material boundary the continued R1 recurrence receives
            # the vertical from the layer immediately above, while the
            # bounded Airy matrix belongs to the layer below.  This mirrors
            # the accepted bottom-to-reference trajectory for the guided
            # and open branches; the isolated deep-island entry still needs
            # its own saved fluid-sheet history.
            above = segments[index - 1]
            local_speed = above[3]
            local_attenuation = above[5]
        top_wavenumber = np.conj(_complex_acoustic_wavenumber(
            frequency, local_speed, local_attenuation
        ))
        bottom_wavenumber = np.conj(_complex_acoustic_wavenumber(
            frequency, speed_bottom, attenuation_bottom
        ))

        def native_gami(wavenumber: complex) -> complex:
            """Mirror ORCA ``gami_calc`` in the lower-half-plane convention."""

            gamma = np.sqrt(wavenumber**2 - horizontal**2 + 0.0j)
            # The original upper-half-plane test is ``imag(gamma) < 0``.
            # Conjugating its analytic convention reverses that inequality.
            if horizontal.real > wavenumber.real and gamma.imag > 0.0:
                gamma = -gamma
            return complex(-1j * gamma)

        # This is the lower-plane conjugate of ORCA's ``rp_flay`` convention:
        # gami1 belongs to the layer immediately above and gami2 to the
        # lower endpoint of the propagated layer.
        gami_top = native_gami(top_wavenumber)
        gami_bottom = native_gami(bottom_wavenumber)
        density_ratio = 1.0
        if start == top and index > 0:
            density_ratio = segments[index - 1][-1] / density_top
        e1_minus = gami_bottom * e11 - e21
        e1_plus = gami_bottom * e11 + e21
        e2_minus = gami_bottom * e12 - e22
        e2_plus = gami_bottom * e12 + e22
        first = gami_top * (e2_minus - reflection * e2_plus)
        second = density_ratio * (e1_minus - reflection * e1_plus)
        denominator = first - second
        if abs(denominator) < 1.0e-20:
            raise ValueError("ORCA native fluid reflection propagation is singular")
        reflection = complex((first + second) / denominator)
        if target >= top:
            break
    else:
        raise ValueError("ORCA reference depth lies above the native fluid profile")
    return reflection


def _orca_native_bottom_reflection_exact_with_derivative(
    environment: "OrcaEnvironment",
    context: _OrcaElasticModalContext,
    frequency: float,
    horizontal: complex,
    *,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
    compressional_vertical: complex | None = None,
    shear_vertical: complex | None = None,
) -> tuple[complex, complex]:
    """Return the selected-sheet native R1 recurrence and analytic ``dR1/dk``.

    This stitches the selected-sheet Airy-halfspace ``h_space`` derivative,
    the diagonal ``rp_sfint`` derivative, and each overlying ``rp_flay``
    fluid recurrence.  A stateful caller can supply its committed P/S values;
    their local tangents follow ``dk/gami`` on the selected sheet.
    """

    segments = _orca_native_fluid_segments(environment)
    interface = segments[-1]
    (
        _,
        interface_depth,
        _,
        interface_speed,
        _,
        interface_attenuation,
        _,
        density,
    ) = interface
    fluid = OasesLayer(
        top_depth=interface_depth,
        compressional_speed=interface_speed,
        shear_speed=0.0,
        compressional_attenuation=interface_attenuation,
        shear_attenuation=0.0,
        density=density,
    )
    solid_reflections, solid_derivatives = (
        _orca_native_airy_halfspace_reflections_with_derivative(
            context.elastic_layer,
            frequency,
            horizontal,
            compressional_sheet=compressional_sheet,
            shear_sheet=shear_sheet,
            compressional_vertical=compressional_vertical,
            shear_vertical=shear_vertical,
        )
    )
    reflection, derivative = _orca_native_elastic_interface_reflection_with_derivative(
        fluid,
        context.elastic_layer,
        frequency,
        horizontal,
        solid_reflections=solid_reflections,
        solid_reflection_derivatives=solid_derivatives,
        compressional_sheet=compressional_sheet,
        shear_sheet=shear_sheet,
        compressional_vertical=compressional_vertical,
        shear_vertical=shear_vertical,
    )
    target = context.reference_depth

    def native_gami(wavenumber: complex) -> complex:
        gamma = np.sqrt(wavenumber**2 - horizontal**2 + 0.0j)
        if horizontal.real > wavenumber.real and gamma.imag > 0.0:
            gamma = -gamma
        return complex(-1j * gamma)

    for index in range(len(segments) - 1, -1, -1):
        segment = segments[index]
        top, bottom = segment[:2]
        if target >= bottom:
            break
        start = max(target, top)
        (
            _,
            _,
            speed_top,
            speed_bottom,
            attenuation_top,
            attenuation_bottom,
            density_top,
            _,
        ) = segment
        if not np.isclose(start, top):
            raise ValueError(
                "ORCA analytic bottom derivative requires complete fluid layers"
            )
        if np.isclose(speed_top, speed_bottom) and np.isclose(
            attenuation_top, attenuation_bottom
        ):
            matrix, matrix_derivative = _orca_native_isospeed_rp_flay_matrix_with_derivative(
                horizontal, frequency, segment, start, bottom
            )
        else:
            matrix, _, matrix_derivative = (
                _orca_native_stable_airy_propagator_with_derivative(
                    horizontal,
                    frequency,
                    upper_speed=speed_top,
                    lower_speed=speed_bottom,
                    upper_attenuation=attenuation_top,
                    lower_attenuation=attenuation_bottom,
                    thickness=bottom - top,
                    toward_surface=True,
                )
            )
        local_speed, local_attenuation = speed_top, attenuation_top
        density_ratio = 1.0
        if start == top and index > 0:
            above = segments[index - 1]
            local_speed = above[3]
            local_attenuation = above[5]
            density_ratio = above[-1] / density_top
        top_wavenumber = np.conj(
            _complex_acoustic_wavenumber(
                frequency, local_speed, local_attenuation
            )
        )
        bottom_wavenumber = np.conj(
            _complex_acoustic_wavenumber(
                frequency, speed_bottom, attenuation_bottom
            )
        )
        gami_top = native_gami(top_wavenumber)
        gami_bottom = native_gami(bottom_wavenumber)
        if min(abs(gami_top), abs(gami_bottom)) < 1.0e-20:
            raise ValueError("ORCA native bottom derivative is singular")
        dgami_top = horizontal / gami_top
        dgami_bottom = horizontal / gami_bottom
        e11, e12 = matrix[0]
        e21, e22 = matrix[1]
        de11, de12 = matrix_derivative[0]
        de21, de22 = matrix_derivative[1]
        e1_minus = gami_bottom * e11 - e21
        e1_plus = gami_bottom * e11 + e21
        e2_minus = gami_bottom * e12 - e22
        e2_plus = gami_bottom * e12 + e22
        de1_minus = dgami_bottom * e11 + gami_bottom * de11 - de21
        de1_plus = dgami_bottom * e11 + gami_bottom * de11 + de21
        de2_minus = dgami_bottom * e12 + gami_bottom * de12 - de22
        de2_plus = dgami_bottom * e12 + gami_bottom * de12 + de22
        first_term = e2_minus - reflection * e2_plus
        second_term = e1_minus - reflection * e1_plus
        dfirst_term = de2_minus - derivative * e2_plus - reflection * de2_plus
        dsecond_term = de1_minus - derivative * e1_plus - reflection * de1_plus
        first = gami_top * first_term
        second = density_ratio * second_term
        dfirst = dgami_top * first_term + gami_top * dfirst_term
        dsecond = density_ratio * dsecond_term
        numerator = first + second
        denominator = first - second
        if abs(denominator) < 1.0e-20:
            raise ValueError("ORCA native fluid reflection propagation is singular")
        dnumerator = dfirst + dsecond
        ddenominator = dfirst - dsecond
        reflection = complex(numerator / denominator)
        derivative = complex(
            (dnumerator - ddenominator * reflection) / denominator
        )
        if target >= top:
            break
    else:
        raise ValueError("ORCA reference depth lies above the native fluid profile")
    return reflection, derivative


def _orca_native_surface_reflection(
    environment: "OrcaEnvironment",
    context: _OrcaElasticModalContext,
    frequency: float,
    horizontal: complex,
    *,
    reference_vertical: complex | None = None,
) -> complex:
    """Propagate ORCA's pressure-release surface reflection to its reference.

    ``r1r2_calc`` calls ``rp_calc`` once from the bottom and once from the
    surface.  The former is handled by
    :func:`_orca_native_bottom_reflection_exact`; this is the complementary
    upper-fluid recurrence.  The earlier controller reconstructed this leg
    through a subdivided OAST state.  This direct propagation is useful for
    validating the physical R2 coefficient on the initial guided sheet.  It
    deliberately does not replace the contour controller's R2 recurrence:
    leaky sheets need ORCA's accepted fluid-sheet history in addition to the
    P/S history carried by that controller.
    """

    segments = _orca_native_fluid_segments(environment)
    target = float(context.reference_depth)
    # The pressure-release halfspace is R=-1 in ``rp_flay``'s convention.
    # Propagate that scalar with the same bounded Möbius recurrence that
    # ORCA uses for its downward fluid stack.  A physical transfer matrix is
    # numerically equivalent near guided modes, but its growing Airy solution
    # loses every useful digit after the fluid Pekeris cut.
    reflection = -1.0 + 0.0j
    reached = False
    previous_density: float | None = None
    previous_speed: float | None = None
    previous_attenuation: float | None = None
    for index, (
        top,
        bottom,
        speed_top,
        speed_bottom,
        attenuation_top,
        attenuation_bottom,
        density_top,
        density_bottom,
    ) in enumerate(segments):
        if target < top - 1.0e-12:
            break
        stop = min(target, bottom)
        fraction = np.clip((stop - top) / (bottom - top), 0.0, 1.0)
        local_speed = speed_top + fraction * (speed_bottom - speed_top)
        local_attenuation = attenuation_top + fraction * (
            attenuation_bottom - attenuation_top
        )
        # ``rp_calc`` supplies ``rp_flay`` with ``RHORAT`` at every
        # fluid--fluid interface.  In the surface-to-reference traversal the
        # already accumulated reflection belongs to the layer above and the
        # current Airy matrix belongs to the layer below, so the native ratio
        # is rho_above/rho_below.  The earlier direct recurrence rejected
        # this ordinary ORCA topology even though ``rp_flay`` explicitly
        # supports it.  Keep the ratio local: a reference plane inside a
        # density-varying sediment stack must not retroactively rescale the
        # surface halfspace state.
        density_ratio = (
            1.0
            if previous_density is None
            else float(previous_density) / float(density_top)
        )
        interface_only = (
            previous_density is not None
            and np.isclose(stop, top, rtol=0.0, atol=1.0e-12)
        )
        if stop > top:
            if np.isclose(speed_top, local_speed) and np.isclose(
                attenuation_top, local_attenuation
            ):
                # This is the physical isospeed matrix written in the
                # ``rp_flay`` entry layout.  No Airy exponential exists in
                # this branch, so the direct form stays bounded.
                propagator = _orca_native_fluid_propagator(
                    horizontal,
                    frequency,
                    (
                        top,
                        stop,
                        speed_top,
                        local_speed,
                        attenuation_top,
                        local_attenuation,
                        density_top,
                        density_top,
                    ),
                    top,
                    stop,
                )
                e11 = propagator[0, 0]
                e12 = propagator[0, 1] / density_top
                e21 = propagator[1, 0] * density_top
                e22 = propagator[1, 1]
            else:
                stable, _ = _orca_native_stable_airy_propagator(
                    horizontal,
                    frequency,
                    upper_speed=speed_top,
                    lower_speed=local_speed,
                    upper_attenuation=attenuation_top,
                    lower_attenuation=local_attenuation,
                    thickness=stop - top,
                )
                e11, e12 = stable[0]
                e21, e22 = stable[1]
            surface_speed = speed_top
            surface_attenuation = attenuation_top
        elif interface_only:
            # If the reference minimum is exactly at a fluid interface, the
            # selected reference-side material is the next layer.  ORCA
            # still calls ``rp_flay`` once with H=0 to express the already
            # accumulated upper reflection in that layer's wave basis.
            # Skipping this zero-thickness operation leaves both the density
            # and vertical wave number on the wrong side of the reference.
            e11 = 1.0 + 0.0j
            e12 = 0.0 + 0.0j
            e21 = 0.0 + 0.0j
            e22 = 1.0 + 0.0j
            surface_speed = float(previous_speed)
            surface_attenuation = float(previous_attenuation)
        else:
            previous_density = density_bottom
            previous_speed = speed_bottom
            previous_attenuation = attenuation_bottom
            if target <= bottom + 1.0e-12:
                reached = True
                break
            continue

        if stop > top or interface_only:
            upper_wavenumber = np.conj(
                _complex_acoustic_wavenumber(
                    frequency, surface_speed, surface_attenuation
                )
            )
            lower_wavenumber = np.conj(
                _complex_acoustic_wavenumber(
                    frequency, local_speed, local_attenuation
                )
            )
            # For the surface-to-reference stack ``rp_flay`` receives the
            # reference-side ``gami1`` first and the surface-side ``gami2``
            # second.  This is the opposite endpoint ordering used by R1.
            gami_reference = (
                np.sqrt(horizontal**2 - lower_wavenumber**2 + 0.0j)
                if reference_vertical is None
                else reference_vertical
            )
            gami_surface = -np.sqrt(horizontal**2 - upper_wavenumber**2 + 0.0j)
            e1_minus = gami_surface * e11 - e21
            e1_plus = gami_surface * e11 + e21
            e2_minus = gami_surface * e12 - e22
            e2_plus = gami_surface * e12 + e22
            first = gami_reference * (e2_minus - reflection * e2_plus)
            second = density_ratio * (e1_minus - reflection * e1_plus)
            denominator = first - second
            if abs(denominator) < 1.0e-20:
                raise ValueError(
                    "ORCA native surface reflection propagation is singular"
                )
            reflection = complex((first + second) / denominator)
        previous_density = density_bottom
        previous_speed = speed_bottom
        previous_attenuation = attenuation_bottom
        # At an exact fluid--fluid interface the next segment owns ORCA's
        # reference-side state.  Let it run its H=0 ``rp_flay`` update before
        # reporting that the reference has been reached.
        next_owns_reference = (
            index + 1 < len(segments)
            and np.isclose(segments[index + 1][0], bottom, rtol=0.0, atol=1.0e-12)
            and np.isclose(
                segments[index + 1][2], context.reference_speed, rtol=0.0, atol=1.0e-12
            )
            and np.isclose(
                segments[index + 1][-2], context.reference_density, rtol=0.0, atol=1.0e-12
            )
            # Candidate selection is stable: when both sides have the same
            # speed, the earlier (upper) profile endpoint owns the reference.
            and not (
                np.isclose(speed_bottom, context.reference_speed, rtol=0.0, atol=1.0e-12)
                and np.isclose(density_bottom, context.reference_density, rtol=0.0, atol=1.0e-12)
            )
        )
        if target < bottom - 1.0e-12 or (
            target <= bottom + 1.0e-12 and not next_owns_reference
        ):
            reached = True
            break
    if not reached:
        raise ValueError("ORCA reference depth lies outside the native fluid profile")
    return reflection


def _orca_native_surface_reflection_with_derivative(
    environment: "OrcaEnvironment",
    context: _OrcaElasticModalContext,
    frequency: float,
    horizontal: complex,
    *,
    reference_vertical: complex | None = None,
) -> tuple[complex, complex]:
    """Return native surface-side ``rp_flay`` reflection and analytic ``dR/dk``.

    This is the ``ndv=2`` counterpart of
    :func:`_orca_native_surface_reflection`.  It carries the derivative of
    the accumulated surface reflection through every fluid-fluid interface;
    no finite differences are used for the fluid recurrence.  An explicitly
    A continued ``reference_vertical`` carries the selected reference-fluid
    sheet from the immutable contour state.  Away from its branch point the
    local derivative is still exactly ``dk/gami``; the caller must supply the
    selected value rather than reconstructing a principal square root.
    """

    segments = _orca_native_fluid_segments(environment)
    target = float(context.reference_depth)
    reflection = -1.0 + 0.0j
    derivative = 0.0j
    reached = False
    previous_density: float | None = None
    previous_speed: float | None = None
    previous_attenuation: float | None = None
    for index, segment in enumerate(segments):
        (
            top,
            bottom,
            speed_top,
            speed_bottom,
            attenuation_top,
            attenuation_bottom,
            density_top,
            density_bottom,
        ) = segment
        if target < top - 1.0e-12:
            break
        stop = min(target, bottom)
        fraction = np.clip((stop - top) / (bottom - top), 0.0, 1.0)
        local_speed = speed_top + fraction * (speed_bottom - speed_top)
        local_attenuation = attenuation_top + fraction * (
            attenuation_bottom - attenuation_top
        )
        density_ratio = (
            1.0
            if previous_density is None
            else float(previous_density) / float(density_top)
        )
        interface_only = (
            previous_density is not None
            and np.isclose(stop, top, rtol=0.0, atol=1.0e-12)
        )
        if stop > top:
            if np.isclose(speed_top, local_speed) and np.isclose(
                attenuation_top, local_attenuation
            ):
                matrix, matrix_derivative = (
                    _orca_native_isospeed_rp_flay_matrix_with_derivative(
                        horizontal,
                        frequency,
                        (
                            top,
                            stop,
                            speed_top,
                            local_speed,
                            attenuation_top,
                            local_attenuation,
                            density_top,
                            density_top,
                        ),
                        top,
                        stop,
                    )
                )
            else:
                _, _, matrix_derivative = (
                    _orca_native_stable_airy_propagator_with_derivative(
                        horizontal,
                        frequency,
                        upper_speed=speed_top,
                        lower_speed=local_speed,
                        upper_attenuation=attenuation_top,
                        lower_attenuation=local_attenuation,
                        thickness=stop - top,
                    )
                )
                matrix, _ = _orca_native_stable_airy_propagator(
                    horizontal,
                    frequency,
                    upper_speed=speed_top,
                    lower_speed=local_speed,
                    upper_attenuation=attenuation_top,
                    lower_attenuation=local_attenuation,
                    thickness=stop - top,
                )
            surface_speed = speed_top
            surface_attenuation = attenuation_top
        elif interface_only:
            matrix = np.eye(2, dtype=np.complex128)
            matrix_derivative = np.zeros((2, 2), dtype=np.complex128)
            surface_speed = float(previous_speed)
            surface_attenuation = float(previous_attenuation)
        else:
            previous_density = density_bottom
            previous_speed = speed_bottom
            previous_attenuation = attenuation_bottom
            if target <= bottom + 1.0e-12:
                reached = True
                break
            continue

        upper_wavenumber = np.conj(
            _complex_acoustic_wavenumber(
                frequency, surface_speed, surface_attenuation
            )
        )
        lower_wavenumber = np.conj(
            _complex_acoustic_wavenumber(
                frequency, local_speed, local_attenuation
            )
        )
        gami_reference = (
            np.sqrt(horizontal**2 - lower_wavenumber**2 + 0.0j)
            if reference_vertical is None
            else complex(reference_vertical)
        )
        gami_surface = -np.sqrt(horizontal**2 - upper_wavenumber**2 + 0.0j)
        if abs(gami_reference) < 1.0e-20 or abs(gami_surface) < 1.0e-20:
            raise ValueError("ORCA native surface reflection derivative is singular")
        dgami_reference = horizontal / gami_reference
        dgami_surface = horizontal / gami_surface
        e11, e12 = matrix[0]
        e21, e22 = matrix[1]
        de11, de12 = matrix_derivative[0]
        de21, de22 = matrix_derivative[1]
        e1_minus = gami_surface * e11 - e21
        e1_plus = gami_surface * e11 + e21
        e2_minus = gami_surface * e12 - e22
        e2_plus = gami_surface * e12 + e22
        de1_minus = dgami_surface * e11 + gami_surface * de11 - de21
        de1_plus = dgami_surface * e11 + gami_surface * de11 + de21
        de2_minus = dgami_surface * e12 + gami_surface * de12 - de22
        de2_plus = dgami_surface * e12 + gami_surface * de12 + de22
        first_term = e2_minus - reflection * e2_plus
        second_term = e1_minus - reflection * e1_plus
        dfirst_term = de2_minus - derivative * e2_plus - reflection * de2_plus
        dsecond_term = de1_minus - derivative * e1_plus - reflection * de1_plus
        first = gami_reference * first_term
        second = density_ratio * second_term
        dfirst = dgami_reference * first_term + gami_reference * dfirst_term
        dsecond = density_ratio * dsecond_term
        numerator = first + second
        denominator = first - second
        if abs(denominator) < 1.0e-20:
            raise ValueError("ORCA native surface reflection propagation is singular")
        dnumerator = dfirst + dsecond
        ddenominator = dfirst - dsecond
        reflection = complex(numerator / denominator)
        derivative = complex(
            (dnumerator - ddenominator * reflection) / denominator
        )
        previous_density = density_bottom
        previous_speed = speed_bottom
        previous_attenuation = attenuation_bottom
        next_owns_reference = (
            index + 1 < len(segments)
            and np.isclose(segments[index + 1][0], bottom, rtol=0.0, atol=1.0e-12)
            and np.isclose(
                segments[index + 1][2], context.reference_speed, rtol=0.0, atol=1.0e-12
            )
            and np.isclose(
                segments[index + 1][-2], context.reference_density, rtol=0.0, atol=1.0e-12
            )
            and not (
                np.isclose(speed_bottom, context.reference_speed, rtol=0.0, atol=1.0e-12)
                and np.isclose(density_bottom, context.reference_density, rtol=0.0, atol=1.0e-12)
            )
        )
        if target < bottom - 1.0e-12 or (
            target <= bottom + 1.0e-12 and not next_owns_reference
        ):
            reached = True
            break
    if not reached:
        raise ValueError("ORCA reference depth lies outside the native fluid profile")
    return reflection, derivative


def _orca_native_elastic_stack_reflection_product(
    environment: "OrcaEnvironment",
    frequency: float,
    horizontal: complex,
    *,
    maximum_step: float = 1.0,
    _continuation_state: _OrcaElasticStackPekerisState | None = None,
    _contour_orientation: int = 1,
    _return_state: bool = False,
    _stack_context: _OrcaNativeElasticStackContext | None = None,
) -> complex | tuple[complex, _OrcaElasticStackPekerisState]:
    """Evaluate ``R1*R2`` for a fluid-over-finite-elastic ORCA stack.

    This diagnostic port connects the finite-solid P/S ``Rmat`` state to the
    already migrated exact-fluid ``rp_sfint`` and surface ``rp_calc`` legs.
    It is intentionally separate from the single-half-space contour follower:
    finite-stack sheet ownership and residue normalisation still require their
    own native controller migration.
    """

    stack_context = (
        _orca_native_elastic_stack_context(
            environment, frequency, maximum_step=maximum_step
        )
        if _stack_context is None
        else _stack_context
    )
    context, fluid, solid = (
        stack_context.modal,
        stack_context.fluid,
        stack_context.solid,
    )
    verticals: tuple[tuple[complex, complex], ...] | None = None
    reference_vertical: complex | None = None
    next_state = _continuation_state
    if _continuation_state is not None:
        # The finite-solid controller originally carried only the SOLLAY
        # P/S sheets.  R2 has its own reference-fluid Pekeris branch, which
        # remains unchanged on the guided prefix but crosses immediately
        # beyond it.  Attach a fresh lower-plane reference state for callers
        # that supplied an older P/S-only stack state, then retain it through
        # every accepted continuation step.
        if next_state.reference is None:
            reference_branch = np.conj(_complex_acoustic_wavenumber(
                frequency, context.reference_speed, context.reference_attenuation
            ))
            next_state = _OrcaElasticStackPekerisState(
                next_state.layers,
                _OrcaPekerisSheet(reference_branch, lower_half_plane=True),
            )
        verticals, next_state = next_state.advance(
            horizontal, contour_orientation=_contour_orientation
        )
        if next_state.reference is not None:
            reference_vertical = next_state.reference.advance(
                horizontal, contour_orientation=_contour_orientation
            )[0]
    bottom = _orca_native_elastic_interface_reflection(
        fluid,
        solid[0],
        frequency,
        horizontal,
        solid_reflections=_orca_native_elastic_stack_reflections(
            solid, frequency, horizontal, verticals=verticals
        ),
        # ``rp_sfint`` names these values gami/beti, whose initial lower
        # sheet is the negative of the SOLLAY alpha/beta propagator state.
        compressional_vertical=None if verticals is None else -verticals[0][0],
        shear_vertical=None if verticals is None else -verticals[0][1],
    )
    top = _orca_native_surface_reflection(
        environment,
        context,
        frequency,
        horizontal,
        reference_vertical=reference_vertical,
    )
    product = complex(top * bottom)
    if _return_state:
        if next_state is None:
            raise RuntimeError("ORCA finite-stack continuation state is missing")
        return product, next_state
    return product


def _orca_native_elastic_stack_reflection_product_with_derivative(
    environment: "OrcaEnvironment",
    frequency: float,
    horizontal: complex,
    *,
    maximum_step: float = 1.0,
) -> tuple[complex, complex]:
    """Return static-sheet finite-stack ``R1R2`` and its analytic tangent.

    This is intentionally separate from the stateful contour product.  The
    derivative is valid while every P/S and reference-fluid branch remains on
    its initial sheet; a cut transition needs the corresponding continuation
    tangent ledger and must not silently reuse this expression.
    """

    stack_context = _orca_native_elastic_stack_context(
        environment, frequency, maximum_step=maximum_step
    )
    context, fluid, solid = (
        stack_context.modal,
        stack_context.fluid,
        stack_context.solid,
    )
    rmat, rmat_derivative = _orca_native_elastic_stack_rp_slay_reflections_with_derivative(
        solid, frequency, horizontal
    )
    bottom, bottom_derivative = _orca_native_elastic_interface_reflection_with_derivative(
        fluid,
        solid[0],
        frequency,
        horizontal,
        solid_reflections=rmat,
        solid_reflection_derivatives=rmat_derivative,
    )
    top, top_derivative = _orca_native_surface_reflection_with_derivative(
        environment, context, frequency, horizontal
    )
    return complex(top * bottom), complex(
        top_derivative * bottom + top * bottom_derivative
    )


def _orca_native_elastic_stack_continued_reflection_product(
    environment: "OrcaEnvironment",
    frequency: float,
    horizontal: complex,
    state: _OrcaElasticStackPekerisState,
    *,
    maximum_step: float = 1.0,
    contour_orientation: int = 1,
    _stack_context: _OrcaNativeElasticStackContext | None = None,
) -> tuple[complex, _OrcaElasticStackPekerisState]:
    """Evaluate one finite-stack R1R2 point with committed layer sheets."""

    result = _orca_native_elastic_stack_reflection_product(
        environment,
        frequency,
        horizontal,
        maximum_step=maximum_step,
        _continuation_state=state,
        _contour_orientation=contour_orientation,
        _return_state=True,
        _stack_context=_stack_context,
    )
    if not isinstance(result, tuple):  # Defensive invariant for this wrapper.
        raise RuntimeError("ORCA finite-stack continuation did not return state")
    return result


def _orca_native_elastic_stack_continued_reflection_product_with_derivative(
    environment: "OrcaEnvironment",
    frequency: float,
    horizontal: complex,
    state: _OrcaElasticStackPekerisState,
    *,
    maximum_step: float = 1.0,
    contour_orientation: int = 1,
    _stack_context: _OrcaNativeElasticStackContext | None = None,
) -> tuple[complex, complex, _OrcaElasticStackPekerisState]:
    """Advance committed P/S sheets and return local analytic ``d(R1R2)/dk``.

    A Pekeris crossing changes the selected square-root value but not its
    local relation ``dgami/dk = k/gami``.  The immutable ``state`` therefore
    supplies the only history required by this local derivative; rejected
    Newton trials can continue to use the prior state without contaminating
    sheet ownership.
    """

    stack_context = (
        _orca_native_elastic_stack_context(
            environment, frequency, maximum_step=maximum_step
        )
        if _stack_context is None
        else _stack_context
    )
    context, fluid, solid = (
        stack_context.modal,
        stack_context.fluid,
        stack_context.solid,
    )
    next_state = state
    if next_state.reference is None:
        reference_branch = np.conj(
            _complex_acoustic_wavenumber(
                frequency, context.reference_speed, context.reference_attenuation
            )
        )
        next_state = _OrcaElasticStackPekerisState(
            next_state.layers,
            _OrcaPekerisSheet(reference_branch, lower_half_plane=True),
        )
    verticals, next_state = next_state.advance(
        horizontal, contour_orientation=contour_orientation
    )
    if next_state.reference is None:  # Defensive invariant after attachment.
        raise RuntimeError("ORCA finite-stack reference sheet is missing")
    reference_vertical = next_state.reference.advance(
        horizontal, contour_orientation=contour_orientation
    )[0]
    rmat, rmat_derivative = _orca_native_elastic_stack_rp_slay_reflections_with_derivative(
        solid, frequency, horizontal, verticals=verticals
    )
    bottom, bottom_derivative = _orca_native_elastic_interface_reflection_with_derivative(
        fluid,
        solid[0],
        frequency,
        horizontal,
        solid_reflections=rmat,
        solid_reflection_derivatives=rmat_derivative,
        compressional_vertical=-verticals[0][0],
        shear_vertical=-verticals[0][1],
    )
    top, top_derivative = _orca_native_surface_reflection_with_derivative(
        environment,
        context,
        frequency,
        horizontal,
        reference_vertical=reference_vertical,
    )
    product = complex(top * bottom)
    if not np.isfinite(product.real) or not np.isfinite(product.imag):
        raise ValueError("ORCA finite-stack derivative trial left the finite Airy domain")
    return (
        product,
        complex(top_derivative * bottom + top * bottom_derivative),
        next_state,
    )


def _orca_native_elastic_stack_guided_modes(
    environment: "OrcaEnvironment",
    frequency: float,
    *,
    maximum_modes: int = 5,
    maximum_step: float = 1.0,
    tolerance: float = 1.0e-8,
) -> tuple[complex, ...]:
    """Enumerate low-loss finite-elastic-stack modes without root seeds.

    ORCA's reference contour begins with water-column standing-wave orders.
    For the staged finite-solid port, use quarter-order offsets of those
    physical seeds and refine the native ``R1*R2 == 1`` equation.  This
    recovers the guided branch without reading exported modes, while keeping
    leaky/island contour ownership separate until the full multi-solid sheet
    controller is available.
    """

    if maximum_modes <= 0:
        raise ValueError("ORCA finite elastic guided search needs a mode limit")
    if tolerance <= 0.0:
        raise ValueError("ORCA finite elastic guided search needs positive tolerance")
    reference_candidates: list[tuple[float, float]] = [
        (float(speed), float(depth))
        for depth, speed in zip(environment.water_depths, environment.water_speeds)
    ]
    depth = float(environment.water_depths[-1])
    for layer in environment.bottom_layers:
        if np.any(layer.shear_speed != 0.0):
            break
        for endpoint in range(2):
            reference_candidates.append(
                (
                    float(layer.compressional_speed[endpoint]),
                    depth + endpoint * float(layer.thickness),
                )
            )
        depth += float(layer.thickness)
    reference_speed, reference_depth = min(
        reference_candidates, key=lambda candidate: candidate[0]
    )
    if reference_depth <= 0.0:
        raise ValueError("ORCA finite elastic guided search needs positive reference depth")
    reference_wavenumber = 2.0 * np.pi * frequency / reference_speed
    physical_orders = int(np.floor(reference_wavenumber * reference_depth / np.pi))
    if physical_orders < 1:
        return ()
    # The first several orders own the low-loss reference branch.  Quarter
    # offsets cover the finite-solid reflection phase without relying on a
    # frozen root list; the bounded order cap keeps this diagnostic suitable
    # for agent-side inspection.
    highest_order = min(physical_orders, max(6, maximum_modes + 1))
    orders = np.arange(0.0, float(highest_order) + 0.25, 0.25)
    attenuation_seeds = (-1.0e-6, -1.0e-4, -1.0e-3, -3.0e-3, -1.0e-2, -2.0e-2)
    roots: list[complex] = []

    def characteristic(point: complex) -> complex:
        return _orca_native_elastic_stack_reflection_product(
            environment, frequency, point, maximum_step=maximum_step
        ) - 1.0

    for order in orders:
        horizontal_squared = reference_wavenumber**2 - (
            order * np.pi / reference_depth
        ) ** 2
        if horizontal_squared <= 0.0:
            continue
        for imaginary in attenuation_seeds:
            point = complex(np.sqrt(horizontal_squared), imaginary)
            try:
                for _ in range(18):
                    derivative_step = 1.0e-7
                    derivative = (
                        characteristic(point + derivative_step)
                        - characteristic(point - derivative_step)
                    ) / (2.0 * derivative_step)
                    if abs(derivative) < 1.0e-12:
                        break
                    updated = point - characteristic(point) / derivative
                    if (
                        not np.isfinite(updated.real + updated.imag)
                        or abs(updated - point) > 0.04
                    ):
                        break
                    point = updated
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
            if (
                abs(characteristic(point)) > 100.0 * tolerance
                or point.imag >= 0.0
                or point.real <= 0.0
            ):
                continue
            if all(abs(point - root) > 5.0e-5 for root in roots):
                roots.append(point)
    return tuple(sorted(roots, key=lambda root: (-root.real, -root.imag))[:maximum_modes])


def _orca_native_elastic_stack_contour_guided_modes(
    environment: "OrcaEnvironment",
    frequency: float,
    *,
    maximum_modes: int = 5,
    maximum_step: float = 1.0,
    tolerance: float = 1.0e-7,
) -> tuple[complex, ...]:
    """Walk the finite-stack guided contour from one physical entrance.

    The water-column seed finder supplies only the first entrance.  Every
    subsequent root is reached by one committed ``-2*pi`` phase circuit on
    the finite-stack ``|R1*R2|=1`` contour, carrying the individual SOLLAY
    P/S sheets across accepted steps.  This is the native controller path
    for the low-loss branch, unlike independent Newton trials that silently
    return to principal sheets.
    """

    if maximum_modes <= 0:
        raise ValueError("ORCA finite-stack contour search needs a mode limit")
    if tolerance <= 0.0:
        raise ValueError("ORCA finite-stack contour search needs positive tolerance")
    entrance = _orca_native_elastic_stack_guided_modes(
        environment,
        frequency,
        maximum_modes=1,
        maximum_step=maximum_step,
        tolerance=tolerance,
    )
    if not entrance:
        return ()
    point, _, state = _orca_elastic_project_to_unity_contour(
        environment,
        frequency,
        entrance[0],
        maximum_step=maximum_step,
        tolerance=tolerance,
        _native_stack=True,
    )
    if not isinstance(state, _OrcaElasticStackPekerisState):
        raise RuntimeError("ORCA finite-stack contour did not retain layer sheets")
    roots = [point]
    for _ in range(1, maximum_modes):
        try:
            points, _, state = _orca_elastic_follow_reflection_magnitude_continued(
                environment,
                frequency,
                point,
                -2.0 * np.pi,
                maximum_step=maximum_step,
                maximum_phase_step=0.3,
                tolerance=tolerance,
                _initial_stack_state=state,
                _native_stack=True,
            )
        except (FloatingPointError, RuntimeError, ValueError):
            # The first unclosed phase turn is the boundary between the
            # contiguous low-loss branch and the deeper leaky/island policy.
            # Return the validated prefix rather than replacing it with an
            # unowned Newton root on a principal sheet.
            break
        if not isinstance(state, _OrcaElasticStackPekerisState):
            raise RuntimeError("ORCA finite-stack contour lost layer sheets")
        point = complex(points[-1])
        if point.imag >= 0.0 or point.real <= 0.0:
            break
        roots.append(point)
    return tuple(roots)


def _orca_native_elastic_stack_spectrum_modes(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_modes: int,
    maximum_step: float = 1.0,
    tolerance: float = 1.0e-7,
) -> tuple[complex, ...]:
    """Merge the owned guided prefix and repaired P-cut stack branches.

    The initial contour owns the first eight finite-stack roots.  Native
    ``fix_path`` then revisits two of those roots while also recovering the
    later P-cut branch, so merge by complex-root proximity only after each
    controller has completed its own sheet-aware walk.
    """

    if maximum_modes <= 0:
        raise ValueError("ORCA finite-stack spectrum needs a mode limit")
    guided = _orca_native_elastic_stack_contour_guided_modes(
        environment, frequency, maximum_modes=min(maximum_modes, 8),
        maximum_step=maximum_step, tolerance=tolerance,
    )
    candidates = list(guided)
    if maximum_modes > len(candidates):
        candidates.extend(
            _orca_native_elastic_stack_cut_reentry_modes(
                environment, frequency, maximum_step=maximum_step,
                tolerance=tolerance,
            )
        )
    merged: list[complex] = []
    for root in sorted(candidates, key=lambda value: (-value.real, -value.imag)):
        if all(abs(root - existing) > max(100.0 * tolerance, 1.0e-5) for existing in merged):
            merged.append(root)
    return tuple(merged[:maximum_modes])


def _orca_native_bottom_reflection(
    context: _OrcaElasticModalContext,
    frequency: float,
    horizontal: complex,
    *,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
    compressional_vertical: complex | None = None,
    shear_vertical: complex | None = None,
) -> complex:
    """Propagate ORCA's native final-half-space reflection to its reference.

    The first part is the scalar ``rp_sfint`` base case; the second is the
    existing loss-aware fluid state propagator.  A zero-thickness continuation
    record pins that state at the actual elastic interface, rather than at
    the top of the final sampled fluid slice.  This is intentionally kept
    separate from the still-general OAST impedance bridge while the remaining
    multi-solid ``rp_calc`` cases are migrated.
    """

    if len(context.acoustic) < 2:
        raise ValueError("ORCA native bottom reflection requires a fluid base")
    fluid = context.acoustic[-2]
    interface_reflection = _orca_native_elastic_interface_reflection(
        fluid,
        context.elastic_layer,
        frequency,
        horizontal,
        compressional_sheet=compressional_sheet,
        shear_sheet=shear_sheet,
        solid_reflections=_orca_native_airy_halfspace_reflections(
            context.elastic_layer,
            frequency,
            horizontal,
            compressional_sheet=compressional_sheet,
            shear_sheet=shear_sheet,
            compressional_vertical=compressional_vertical,
            shear_vertical=shear_vertical,
        ),
        compressional_vertical=compressional_vertical,
        shear_vertical=shear_vertical,
    )
    if abs(1.0 + interface_reflection) < 1.0e-20:
        raise ValueError("ORCA fluid-solid reflection has singular interface state")

    values = np.asarray([horizontal], dtype=np.complex128)
    continuation = OasesLayer(
        top_depth=context.elastic_interface,
        compressional_speed=fluid.compressional_speed,
        shear_speed=fluid.shear_speed,
        compressional_attenuation=fluid.compressional_attenuation,
        shear_attenuation=fluid.shear_attenuation,
        density=fluid.density,
    )
    fluid_stack = (*context.acoustic[:-1], continuation)
    alphas = [
        np.sqrt(values**2 - _oast_acoustic_wavenumber(layer, frequency) ** 2)
        for layer in fluid_stack
    ]
    interface_alpha = alphas[-2][0]
    interface_flux = np.asarray(
        [
            interface_alpha
            / fluid.density
            * (interface_reflection - 1.0)
            / (interface_reflection + 1.0)
        ],
        dtype=np.complex128,
    )
    lower = _oast_state_from_bottom(
        fluid_stack,
        alphas,
        values,
        frequency,
        context.reference_depth,
        context.top_layer,
        None,
        interface_flux,
    )
    reference_layer = OasesLayer(
        top_depth=context.reference_depth,
        compressional_speed=context.reference_speed,
        shear_speed=0.0,
        compressional_attenuation=context.reference_attenuation,
        shear_attenuation=0.0,
        density=context.reference_density,
    )
    reference_alpha = np.sqrt(
        values**2 - _oast_acoustic_wavenumber(reference_layer, frequency) ** 2
    )[0]
    if abs(reference_alpha) < 1.0e-20:
        raise ValueError("ORCA reflection product is singular at a branch point")
    pressure = lower[0][0]
    flux = lower[1][0]
    downward = 0.5 * (
        pressure - context.reference_density * flux / reference_alpha
    )
    if abs(downward) < 1.0e-20:
        raise ValueError("ORCA reflection product has zero downward wave")
    return complex(
        0.5 * (pressure + context.reference_density * flux / reference_alpha)
        / downward
    )


def _orca_elastic_reflection_product_from_impedance(
    context: _OrcaElasticModalContext,
    frequency: float,
    horizontal: complex,
    impedance: complex,
) -> complex:
    """Return native ``R1*R2`` from a fluid-side state and bottom impedance."""

    top_reflection, bottom_reflection, _, _ = (
        _orca_elastic_reflection_components_from_impedance(
            context, frequency, horizontal, impedance
        )
    )
    return top_reflection * bottom_reflection


def _orca_elastic_native_bottom_reflection_product(
    environment: OrcaEnvironment,
    frequency: float,
    horizontal: complex,
    *,
    maximum_step: float = 1.0,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
) -> complex:
    """Return a native-R2 elastic reflection product on one fixed sheet.

    This is the numerical bridge used to validate the migrated ``rp_sfint``
    and fluid recurrence against native R2 records.  It is intentionally not
    the contour-controller product yet: callers that walk branch cuts must
    supply a continuously advanced P/S state rather than reconstructing a
    fixed sheet at each trial point.
    """

    context = _orca_elastic_modal_context(
        environment,
        frequency,
        maximum_step=maximum_step,
    )
    # R1 is determined solely by the surface-constrained fluid state.  Keep
    # the existing state decomposition for that term, but obtain R2 from the
    # migrated ORCA ``rp_sfint`` base plus its fluid recurrence.
    impedance = _orca_sheeted_elastic_halfspace_impedance(
        context.elastic_layer,
        frequency,
        np.asarray([horizontal], dtype=np.complex128),
        compressional_sheet=compressional_sheet,
        shear_sheet=shear_sheet,
    )
    top_reflection, _, _, _ = _orca_elastic_reflection_components_from_impedance(
        context, frequency, horizontal, complex(impedance[0])
    )
    bottom_reflection = _orca_native_bottom_reflection(
        context,
        frequency,
        horizontal,
        compressional_sheet=compressional_sheet,
        shear_sheet=shear_sheet,
    )
    return top_reflection * bottom_reflection


def _orca_elastic_native_reflection_product(
    environment: OrcaEnvironment,
    frequency: float,
    horizontal: complex,
    *,
    maximum_step: float = 1.0,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
) -> complex:
    """Return the literal two-sided native ``rp_calc`` product on one sheet.

    The two original calls to ``rp_calc`` traverse opposite fluid stacks.
    The stable Airy recurrences in
    :func:`_orca_native_bottom_reflection_exact` and
    :func:`_orca_native_surface_reflection` supply R1 and R2 respectively.
    Keeping this product separate from the impedance-controller product lets
    diagnostics verify the migrated branches across lossy sheets.  It is
    deliberately a fixed-sheet evaluator: a contour controller must still
    carry its accepted P/S state through cut crossings.
    """

    context = _orca_elastic_modal_context(
        environment,
        frequency,
        maximum_step=maximum_step,
    )
    first = _orca_native_bottom_reflection_exact(
        environment,
        context,
        frequency,
        horizontal,
        compressional_sheet=compressional_sheet,
        shear_sheet=shear_sheet,
    )
    second = _orca_native_surface_reflection(
        environment,
        context,
        frequency,
        horizontal,
    )
    return first * second


def _orca_elastic_reflection_product(
    environment: OrcaEnvironment,
    frequency: float,
    horizontal: complex,
    *,
    maximum_step: float = 1.0,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
) -> complex:
    """Return the fluid-side ``R1*R2`` product on one elastic sheet.

    ORCA follows contours of this quantity rather than contours of the
    Wronskian itself.  The pressure/flux states are decomposed into downward
    and upward waves at ORCA's fluid sound-speed reference.  The top
    reflection is down-going over up-going and the bottom reflection is
    up-going over down-going, matching ORCA's two calls to ``rp_calc``.

    The controller still uses the impedance bridge because this scalar entry
    point reconstructs its sheets independently for each Newton trial.  The
    native-R2 counterpart above is reserved for stateful continuation until
    that path has been connected end-to-end.
    """

    context = _orca_elastic_modal_context(
        environment,
        frequency,
        maximum_step=maximum_step,
    )
    impedance = _orca_sheeted_elastic_halfspace_impedance(
        context.elastic_layer,
        frequency,
        np.asarray([horizontal], dtype=np.complex128),
        compressional_sheet=compressional_sheet,
        shear_sheet=shear_sheet,
    )
    return _orca_elastic_reflection_product_from_impedance(
        context,
        frequency,
        horizontal,
        complex(impedance[0]),
    )


def _orca_elastic_continued_native_bottom_product(
    context: _OrcaElasticModalContext,
    frequency: float,
    horizontal: complex,
    state: _OrcaElasticPekerisState,
    *,
    contour_orientation: int = 1,
) -> tuple[complex, _OrcaElasticPekerisState]:
    """Advance P/S sheets and evaluate the matching native-R2 product.

    Unlike the fixed-sheet diagnostic, this primitive keeps the P and S
    vertical wavenumbers that produced the bottom reflection.  It is the
    required safe unit for wiring native ``rp_calc`` R2 into a contour
    follower: a rejected Newton sample can retain its old immutable state.
    """

    gami_p, gami_s, next_state = state.advance(
        horizontal,
        contour_orientation=contour_orientation,
    )
    impedance = _orca_elastic_halfspace_impedance_from_verticals(
        context.elastic_layer,
        frequency,
        np.asarray([horizontal], dtype=np.complex128),
        np.asarray([-1j * gami_p], dtype=np.complex128),
        np.asarray([-1j * gami_s], dtype=np.complex128),
    )[0]
    top_reflection, _, _, _ = _orca_elastic_reflection_components_from_impedance(
        context, frequency, horizontal, complex(impedance)
    )
    bottom_reflection = _orca_native_bottom_reflection(
        context,
        frequency,
        horizontal,
        compressional_sheet=next_state.compressional.sign,
        shear_sheet=next_state.shear.sign,
        compressional_vertical=gami_p,
        shear_vertical=gami_s,
    )
    return top_reflection * bottom_reflection, next_state


def _orca_elastic_continued_native_reflection_product(
    environment: OrcaEnvironment,
    context: _OrcaElasticModalContext,
    frequency: float,
    horizontal: complex,
    state: _OrcaElasticPekerisState,
    *,
    contour_orientation: int = 1,
) -> tuple[complex, _OrcaElasticPekerisState]:
    """Advance one P/S state through both native ORCA ``rp_calc`` legs.

    The contour equation is the product of the surface- and bottom-directed
    recurrences.  Replacing only R2 while retaining an impedance-derived R1
    shifts its unity contour, which in turn makes ``cut_cross`` repair the
    wrong curve.  This paired evaluator carries exactly the same accepted
    verticals through both recurrences, so an elastic contour follower stays
    on one physical P/S sheet after a branch-cut crossing.
    """

    gami_p, gami_s, next_state = state.advance(
        horizontal,
        contour_orientation=contour_orientation,
    )
    reference_vertical = (
        None
        if next_state.reference is None
        else next_state.reference.advance(
            horizontal,
            contour_orientation=contour_orientation,
        )[0]
    )
    kwargs = {
        "compressional_sheet": next_state.compressional.sign,
        "shear_sheet": next_state.shear.sign,
        "compressional_vertical": gami_p,
        "shear_vertical": gami_s,
    }
    # A rejected contour/Newton sample can enter a singular Airy scaling
    # region.  Treat that as an ordinary failed trial rather than allowing a
    # warning-generated NaN to contaminate phase unwrapping or sheet history.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        top_reflection = _orca_native_bottom_reflection_exact(
            environment,
            context,
            frequency,
            horizontal,
            **kwargs,
        )
        bottom_reflection = _orca_native_surface_reflection(
            environment,
            context,
            frequency,
            horizontal,
            reference_vertical=reference_vertical,
        )
    product = top_reflection * bottom_reflection
    if not np.isfinite(product.real) or not np.isfinite(product.imag):
        raise ValueError("ORCA native reflection trial left the finite Airy domain")
    return product, next_state


def _orca_elastic_continued_native_reflection_product_with_derivative(
    environment: OrcaEnvironment,
    context: _OrcaElasticModalContext,
    frequency: float,
    horizontal: complex,
    state: _OrcaElasticPekerisState,
    *,
    contour_orientation: int = 1,
) -> tuple[complex, complex, _OrcaElasticPekerisState]:
    """Advance a halfspace Pekeris state and return local analytic ``dR1R2/dk``."""

    gami_p, gami_s, next_state = state.advance(
        horizontal, contour_orientation=contour_orientation
    )
    reference_vertical = (
        None
        if next_state.reference is None
        else next_state.reference.advance(
            horizontal, contour_orientation=contour_orientation
        )[0]
    )
    bottom, bottom_derivative = _orca_native_bottom_reflection_exact_with_derivative(
        environment,
        context,
        frequency,
        horizontal,
        compressional_sheet=next_state.compressional.sign,
        shear_sheet=next_state.shear.sign,
        compressional_vertical=gami_p,
        shear_vertical=gami_s,
    )
    top, top_derivative = _orca_native_surface_reflection_with_derivative(
        environment,
        context,
        frequency,
        horizontal,
        reference_vertical=reference_vertical,
    )
    product = complex(bottom * top)
    if not np.isfinite(product.real) or not np.isfinite(product.imag):
        raise ValueError("ORCA native derivative trial left the finite Airy domain")
    return (
        product,
        complex(bottom_derivative * top + bottom * top_derivative),
        next_state,
    )


def _orca_elastic_native_bottom_log_trace(
    environment: OrcaEnvironment,
    frequency: float,
    horizontal_path: npt.ArrayLike,
    *,
    maximum_step: float = 1.0,
    contour_orientation: int = 1,
    _initial_state: _OrcaElasticPekerisState | None = None,
) -> tuple[npt.NDArray[np.complex128], _OrcaElasticPekerisState]:
    """Trace a continuous ``log(R1*R2)`` using ORCA's native elastic R2.

    This deliberately remains a separately named path while root-controller
    convergence is migrated.  It makes the stateful native reflection
    observable and regression-testable without changing the existing
    impedance-controller branch mid-search.
    """

    context = _orca_elastic_modal_context(
        environment, frequency, maximum_step=maximum_step
    )
    path = np.asarray(horizontal_path, dtype=np.complex128)
    if path.ndim != 1 or path.size == 0:
        raise ValueError("ORCA elastic reflection trace must be nonempty and one-dimensional")
    state = (
        _OrcaElasticPekerisState.from_layer(context.elastic_layer, frequency)
        if _initial_state is None
        else _initial_state
    )
    products = np.empty(path.shape, dtype=np.complex128)
    for index, horizontal in enumerate(path):
        products[index], state = _orca_elastic_continued_native_bottom_product(
            context,
            frequency,
            complex(horizontal),
            state,
            contour_orientation=contour_orientation,
        )
    if np.any(np.abs(products) < 1.0e-20):
        raise ValueError("ORCA reflection trace crosses a zero reflection product")
    return (
        np.log(np.abs(products)) + 1j * np.unwrap(np.angle(products)),
        state,
    )


def _orca_elastic_reflection_log_trace(
    environment: OrcaEnvironment,
    frequency: float,
    horizontal_path: npt.ArrayLike,
    *,
    maximum_step: float = 1.0,
    contour_orientation: int = 1,
    _initial_state: _OrcaElasticPekerisState | None = None,
    _initial_stack_state: _OrcaElasticStackPekerisState | None = None,
    _native_bottom: bool = False,
    _native_stack: bool = False,
) -> tuple[
    npt.NDArray[np.complex128],
    _OrcaElasticPekerisState | _OrcaElasticStackPekerisState,
]:
    """Trace ORCA's continuous ``log(R1*R2)`` on a supplied P/S path.

    The native contour follower advances P/S sheets first and then maintains
    a continuous logarithm of the two reflection coefficients.  This private
    primitive evaluates that path quantity; public field synthesis chooses
    the applicable contour or P--SV Green-function path.
    """

    stack_context = (
        _orca_native_elastic_stack_context(
            environment, frequency, maximum_step=maximum_step
        )
        if _native_stack
        else None
    )
    path = np.asarray(horizontal_path, dtype=np.complex128)
    if path.ndim != 1 or path.size == 0:
        raise ValueError("ORCA elastic reflection trace must be nonempty and one-dimensional")
    if _native_stack:
        if _initial_stack_state is None:
            adapted = orca_to_oast(
                environment,
                frequency,
                maximum_step=maximum_step,
                _allow_elastic_diagnostic=True,
            )
            first_elastic = next(
                index
                for index, layer in enumerate(adapted.layers[1:], start=1)
                if layer.shear_speed > 0.0
            )
            state: _OrcaElasticPekerisState | _OrcaElasticStackPekerisState = (
                _OrcaElasticStackPekerisState.from_layers(
                    adapted.layers[first_elastic:], frequency
                )
            )
        else:
            state = _initial_stack_state
        context = None
    else:
        context = _orca_elastic_modal_context(
            environment,
            frequency,
            maximum_step=maximum_step,
        )
        state = (
            _OrcaElasticPekerisState.from_layer(context.elastic_layer, frequency)
            if _initial_state is None
            else _initial_state
        )
    products = np.empty(path.shape, dtype=np.complex128)
    for index, horizontal in enumerate(path):
        if _native_stack:
            if not isinstance(state, _OrcaElasticStackPekerisState):
                raise RuntimeError("ORCA finite-stack trace state is invalid")
            products[index], state = _orca_native_elastic_stack_continued_reflection_product(
                environment,
                frequency,
                complex(horizontal),
                state,
                maximum_step=maximum_step,
                contour_orientation=contour_orientation,
                _stack_context=stack_context,
            )
        elif _native_bottom:
            assert context is not None
            products[index], state = _orca_elastic_continued_native_bottom_product(
                context,
                frequency,
                complex(horizontal),
                state,
                contour_orientation=contour_orientation,
            )
        else:
            assert context is not None
            impedance, state = _orca_continued_elastic_halfspace_impedance(
                context.elastic_layer,
                frequency,
                complex(horizontal),
                state,
                contour_orientation=contour_orientation,
            )
            products[index] = _orca_elastic_reflection_product_from_impedance(
                context,
                frequency,
                complex(horizontal),
                impedance,
            )
    if np.any(np.abs(products) < 1.0e-20):
        raise ValueError("ORCA reflection trace crosses a zero reflection product")
    return (
        np.log(np.abs(products)) + 1j * np.unwrap(np.angle(products)),
        state,
    )


def _orca_elastic_follow_reflection_magnitude(
    environment: OrcaEnvironment,
    frequency: float,
    start: complex,
    phase_advance: float,
    *,
    maximum_step: float = 1.0,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
    maximum_phase_step: float = 0.05,
    tolerance: float = 1.0e-8,
    maximum_iterations: int = 16,
) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.complex128]]:
    """Follow one static elastic ``|R1*R2|`` contour by phase.

    This is the numerical core of ORCA90's ``traj_mag`` routine for a single
    already-selected P/S sheet.  The complete native routine additionally
    chooses starting branches, backs up sheet state on rejected steps, and
    terminates/links multiple contours.  Those orchestration rules remain
    outside this private diagnostic primitive.
    """

    if maximum_phase_step <= 0.0:
        raise ValueError("ORCA reflection trajectory needs a positive phase step")
    if maximum_iterations <= 0:
        raise ValueError("ORCA reflection trajectory needs positive iterations")

    def log_value(point: complex, reference: complex | None = None) -> complex:
        value = np.log(
            _orca_elastic_reflection_product(
                environment,
                frequency,
                point,
                maximum_step=maximum_step,
                compressional_sheet=compressional_sheet,
                shear_sheet=shear_sheet,
            )
        )
        if reference is not None:
            value += 2j * np.pi * np.rint(
                (reference.imag - value.imag) / (2.0 * np.pi)
            )
        return complex(value)

    current = complex(start)
    current_log = log_value(current)
    points = [current]
    logs = [current_log]
    remaining = float(phase_advance)
    while abs(remaining) > tolerance:
        requested = np.copysign(
            min(abs(remaining), maximum_phase_step), remaining
        )
        target = complex(current_log.real, current_log.imag + requested)
        trial = current
        for _ in range(maximum_iterations):
            trial_log = log_value(trial, current_log)
            if abs(trial_log - target) <= tolerance:
                break
            derivative_step = 1.0e-7
            derivative = (
                log_value(trial + derivative_step, trial_log)
                - log_value(trial - derivative_step, trial_log)
            ) / (2.0 * derivative_step)
            if abs(derivative) < 1.0e-14:
                raise RuntimeError("ORCA reflection trajectory has a singular derivative")
            updated = trial + (target - trial_log) / derivative
            trial = updated
        next_log = log_value(trial, target)
        if abs(next_log - target) > 100.0 * tolerance:
            raise RuntimeError("ORCA reflection trajectory did not reach its phase target")
        current = trial
        current_log = next_log
        points.append(current)
        logs.append(current_log)
        remaining -= requested
    return (
        np.asarray(points, dtype=np.complex128),
        np.asarray(logs, dtype=np.complex128),
    )


def _orca_elastic_follow_reflection_magnitude_continued(
    environment: OrcaEnvironment,
    frequency: float,
    start: complex,
    phase_advance: float,
    *,
    maximum_step: float = 1.0,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
    maximum_phase_step: float = 0.05,
    tolerance: float = 1.0e-8,
    maximum_iterations: int = 16,
    _hold_magnitude: bool = True,
    contour_orientation: int = 1,
    _initial_state: _OrcaElasticPekerisState | None = None,
    _initial_stack_state: _OrcaElasticStackPekerisState | None = None,
    _native_bottom: bool = False,
    _native_full: bool = False,
    _native_stack: bool = False,
    _context: _OrcaElasticModalContext | None = None,
) -> tuple[
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
    _OrcaElasticPekerisState | _OrcaElasticStackPekerisState,
]:
    """Follow a constant-magnitude contour while committing P/S sheets.

    Each Newton trial starts from the last accepted P/S state.  A rejected
    trial therefore cannot cross a cut and corrupt the next evaluation,
    reproducing the backup rule in ORCA90's ``traj_mag``.  Contour starting
    and joining policy is intentionally separate from this local primitive.
    """

    if maximum_phase_step <= 0.0:
        raise ValueError("ORCA reflection trajectory needs a positive phase step")
    if maximum_iterations <= 0:
        raise ValueError("ORCA reflection trajectory needs positive iterations")
    if compressional_sheet not in {-1, 1} or shear_sheet not in {-1, 1}:
        raise ValueError("ORCA Pekeris sheet signs must be -1 or 1")
    if contour_orientation not in {-1, 1}:
        raise ValueError("ORCA contour orientation must be -1 or 1")

    context = (
        _orca_elastic_modal_context(
            environment, frequency, maximum_step=maximum_step
        )
        if _context is None
        else _context
    )
    stack_context = (
        _orca_native_elastic_stack_context(
            environment, frequency, maximum_step=maximum_step
        )
        if _native_stack
        else None
    )
    if _native_stack:
        if _initial_stack_state is None:
            adapted = orca_to_oast(
                environment,
                frequency,
                maximum_step=maximum_step,
                _allow_elastic_diagnostic=True,
            )
            first_elastic = next(
                index
                for index, layer in enumerate(adapted.layers[1:], start=1)
                if layer.shear_speed > 0.0
            )
            state: _OrcaElasticPekerisState | _OrcaElasticStackPekerisState = (
                _OrcaElasticStackPekerisState.from_layers(
                    adapted.layers[first_elastic:], frequency
                )
            )
        else:
            state = _initial_stack_state
    elif _initial_state is None:
        initial = (
            _OrcaElasticPekerisState.from_context(
                context, frequency, lower_half_plane=True
            )
            if _native_full
            else _OrcaElasticPekerisState.from_layer(
                context.elastic_layer, frequency
            )
        )
        state = _OrcaElasticPekerisState(
            compressional=_OrcaPekerisSheet(
                initial.compressional.branch_point,
                sign=compressional_sheet,
                lower_half_plane=initial.compressional.lower_half_plane,
            ),
            shear=_OrcaPekerisSheet(
                initial.shear.branch_point,
                sign=shear_sheet,
                lower_half_plane=initial.shear.lower_half_plane,
            ),
            reference=initial.reference,
        )
    else:
        state = _initial_state

    def log_value(
        point: complex,
        previous: _OrcaElasticPekerisState | _OrcaElasticStackPekerisState,
        reference: complex | None = None,
    ) -> tuple[complex, _OrcaElasticPekerisState | _OrcaElasticStackPekerisState]:
        if _native_stack:
            if not isinstance(previous, _OrcaElasticStackPekerisState):
                raise RuntimeError("ORCA finite-stack contour state is invalid")
            product, next_state = _orca_native_elastic_stack_continued_reflection_product(
                environment,
                frequency,
                point,
                previous,
                maximum_step=maximum_step,
                contour_orientation=contour_orientation,
                _stack_context=stack_context,
            )
        elif _native_full:
            product, next_state = _orca_elastic_continued_native_reflection_product(
                environment,
                context,
                frequency,
                point,
                previous,
                contour_orientation=contour_orientation,
            )
        elif _native_bottom:
            product, next_state = _orca_elastic_continued_native_bottom_product(
                context,
                frequency,
                point,
                previous,
                contour_orientation=contour_orientation,
            )
        else:
            impedance, next_state = _orca_continued_elastic_halfspace_impedance(
                context.elastic_layer,
                frequency,
                point,
                previous,
                contour_orientation=contour_orientation,
            )
            product = _orca_elastic_reflection_product_from_impedance(
                context,
                frequency,
                point,
                impedance,
            )
        if abs(product) < 1.0e-20:
            raise ValueError("ORCA reflection trajectory crosses a zero product")
        value = np.log(abs(product)) + 1j * np.angle(product)
        if reference is not None:
            value += 2j * np.pi * np.rint(
                (reference.imag - value.imag) / (2.0 * np.pi)
            )
        return complex(value), next_state

    current = complex(start)
    current_log, state = log_value(current, state)
    points = [current]
    logs = [current_log]
    remaining = float(phase_advance)
    while abs(remaining) > tolerance:
        requested_limit = np.copysign(
            min(abs(remaining), maximum_phase_step), remaining
        )
        # Native ``traj_mag`` retries an unsuccessful Newton advance from
        # the last accepted point with halved phase and magnitude increments
        # (and rolls back its sheet state).  Trial states here are immutable,
        # so the rollback is automatic; retain the same bounded shrinking
        # policy rather than treating one failed large step as a branch end.
        requested = requested_limit
        accepted = False
        last_error: Exception | None = None
        for _ in range(14):
            target = (
                complex(current_log.real, current_log.imag + requested)
                if _hold_magnitude
                else complex(current_log.real + requested, current_log.imag)
            )
            trial = current
            try:
                for _ in range(maximum_iterations):
                    trial_log, _ = log_value(trial, state, current_log)
                    if abs(trial_log - target) <= tolerance:
                        break
                    if _native_stack:
                        if not isinstance(state, _OrcaElasticStackPekerisState):
                            raise RuntimeError(
                                "ORCA finite-stack contour state is invalid"
                            )
                        product, product_derivative, _ = (
                            _orca_native_elastic_stack_continued_reflection_product_with_derivative(
                                environment,
                                frequency,
                                trial,
                                state,
                                maximum_step=maximum_step,
                                contour_orientation=contour_orientation,
                                _stack_context=stack_context,
                            )
                        )
                        derivative = product_derivative / product
                    else:
                        derivative_step = 1.0e-7
                        forward, _ = log_value(
                            trial + derivative_step, state, trial_log
                        )
                        backward, _ = log_value(
                            trial - derivative_step, state, trial_log
                        )
                        derivative = (forward - backward) / (2.0 * derivative_step)
                    if abs(derivative) < 1.0e-14:
                        raise RuntimeError(
                            "ORCA reflection trajectory has a singular derivative"
                        )
                    correction = (target - trial_log) / derivative
                    # The original ``traj_mag`` does not permit a Newton
                    # interpolation to leap over a contour island or an Airy
                    # work-table boundary.  Retain a small physical trust
                    # region in inverse-metres; failed phase advances are
                    # already retried with a smaller target below.  Without
                    # this cap, a finite-difference derivative can send a
                    # trial directly into a non-finite Airy scaling region.
                    maximum_wavenumber_step = 5.0e-3
                    if abs(correction) > maximum_wavenumber_step:
                        correction *= maximum_wavenumber_step / abs(correction)
                    trial += correction
                next_log, next_state = log_value(trial, state, target)
                if abs(next_log - target) > 100.0 * tolerance:
                    raise RuntimeError(
                        "ORCA reflection trajectory did not reach its phase target"
                    )
            except (FloatingPointError, RuntimeError, ValueError) as error:
                last_error = error
                requested *= 0.5
                if abs(requested) <= tolerance:
                    break
                continue
            accepted = True
            break
        if not accepted:
            raise RuntimeError(
                "ORCA reflection trajectory did not reach its phase target"
            ) from last_error
        current = trial
        current_log = next_log
        state = next_state
        points.append(current)
        logs.append(current_log)
        remaining -= requested
    return (
        np.asarray(points, dtype=np.complex128),
        np.asarray(logs, dtype=np.complex128),
        state,
    )


def _orca_elastic_follow_reflection_phase_continued(
    environment: OrcaEnvironment,
    frequency: float,
    start: complex,
    magnitude_advance: float,
    *,
    maximum_step: float = 1.0,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
    maximum_magnitude_step: float = 0.05,
    tolerance: float = 1.0e-8,
    maximum_iterations: int = 16,
    contour_orientation: int = 1,
    _initial_state: _OrcaElasticPekerisState | None = None,
    _initial_stack_state: _OrcaElasticStackPekerisState | None = None,
    _native_bottom: bool = False,
    _native_full: bool = False,
    _native_stack: bool = False,
    _context: _OrcaElasticModalContext | None = None,
) -> tuple[
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
    _OrcaElasticPekerisState | _OrcaElasticStackPekerisState,
]:
    """Follow a constant-phase ``R1*R2`` path with committed P/S sheets.

    This is the local complement to the constant-magnitude path: ORCA90 uses
    it to reach the unity-magnitude contour before stepping from mode to
    mode.  It shares the same immutable trial-state discipline, so failed
    Newton trials cannot leak a branch-cut crossing into an accepted path.
    """

    return _orca_elastic_follow_reflection_magnitude_continued(
        environment,
        frequency,
        start,
        magnitude_advance,
        maximum_step=maximum_step,
        compressional_sheet=compressional_sheet,
        shear_sheet=shear_sheet,
        maximum_phase_step=maximum_magnitude_step,
        tolerance=tolerance,
        maximum_iterations=maximum_iterations,
        contour_orientation=contour_orientation,
        _initial_state=_initial_state,
        _initial_stack_state=_initial_stack_state,
        _hold_magnitude=False,
        _native_bottom=_native_bottom,
        _native_full=_native_full,
        _native_stack=_native_stack,
        _context=_context,
    )


def _orca_elastic_project_to_unity_contour(
    environment: OrcaEnvironment,
    frequency: float,
    start: complex,
    *,
    maximum_step: float = 1.0,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
    maximum_magnitude_step: float = 0.05,
    tolerance: float = 1.0e-8,
    maximum_iterations: int = 16,
    contour_orientation: int = 1,
    _initial_state: _OrcaElasticPekerisState | None = None,
    _initial_stack_state: _OrcaElasticStackPekerisState | None = None,
    _native_bottom: bool = False,
    _native_full: bool = False,
    _native_stack: bool = False,
    _context: _OrcaElasticModalContext | None = None,
) -> tuple[
    complex,
    complex,
    _OrcaElasticPekerisState | _OrcaElasticStackPekerisState,
]:
    """Project a point onto ORCA's ``|R1*R2| == 1`` contour.

    The projection preserves the locally continued phase and moves the real
    part of ``log(R1*R2)`` to zero.  It is a deliberately local counterpart
    of the native ``fix_path`` routine: global path repairs and island joins
    remain responsibilities of the eventual contour controller.
    """

    _, initial_logs, state = _orca_elastic_follow_reflection_phase_continued(
        environment,
        frequency,
        start,
        0.0,
        maximum_step=maximum_step,
        compressional_sheet=compressional_sheet,
        shear_sheet=shear_sheet,
        maximum_magnitude_step=maximum_magnitude_step,
        tolerance=tolerance,
        maximum_iterations=maximum_iterations,
        contour_orientation=contour_orientation,
        _initial_state=_initial_state,
        _initial_stack_state=_initial_stack_state,
        _native_bottom=_native_bottom,
        _native_full=_native_full,
        _native_stack=_native_stack,
        _context=_context,
    )
    points, logs, state = _orca_elastic_follow_reflection_phase_continued(
        environment,
        frequency,
        start,
        -float(initial_logs[0].real),
        maximum_step=maximum_step,
        compressional_sheet=compressional_sheet,
        shear_sheet=shear_sheet,
        maximum_magnitude_step=maximum_magnitude_step,
        tolerance=tolerance,
        maximum_iterations=maximum_iterations,
        contour_orientation=contour_orientation,
        _initial_state=(state if isinstance(state, _OrcaElasticPekerisState) else None),
        _initial_stack_state=(
            state if isinstance(state, _OrcaElasticStackPekerisState) else None
        ),
        _native_bottom=_native_bottom,
        _native_full=_native_full,
        _native_stack=_native_stack,
        _context=_context,
    )
    return complex(points[-1]), complex(logs[-1]), state


def _orca_elastic_vertical_unity_crossing(
    environment: OrcaEnvironment,
    frequency: float,
    start: complex,
    imaginary_direction: int,
    maximum_distance: float,
    *,
    maximum_step: float = 1.0,
    samples: int = 48,
    tolerance: float = 1.0e-8,
    maximum_iterations: int = 32,
    seek_next_crossing: bool = False,
    contour_orientation: int = 1,
    _initial_state: _OrcaElasticPekerisState | None = None,
    _initial_stack_state: _OrcaElasticStackPekerisState | None = None,
    _native_bottom: bool = False,
    _native_stack: bool = False,
) -> tuple[
    complex,
    complex,
    _OrcaElasticPekerisState | _OrcaElasticStackPekerisState,
]:
    """Reconnect a sheeted path to ``|R1*R2|=1`` along a vertical cut.

    This is the bounded, stateful core of ORCA90's ``cut_cross`` repair: at
    fixed real wavenumber it traces the continued P/S sheets along the chosen
    imaginary direction, brackets a sign change in ``Re(log(R1*R2))``, then
    bisects the same traced path.  Island/saddle selection remains a higher
    level controller concern, but branch repairs can now rejoin a unity
    contour without reverting to static P/S sheets.
    """

    if imaginary_direction not in {-1, 1}:
        raise ValueError("ORCA vertical contour direction must be -1 or 1")
    if maximum_distance <= 0.0:
        raise ValueError("ORCA vertical contour distance must be positive")
    if samples < 4:
        raise ValueError("ORCA vertical contour needs at least four samples")
    if maximum_iterations <= 0:
        raise ValueError("ORCA vertical contour needs positive iterations")
    if contour_orientation not in {-1, 1}:
        raise ValueError("ORCA contour orientation must be -1 or 1")

    def trace_to(
        point: complex, count: int
    ) -> tuple[
        complex,
        complex,
        _OrcaElasticPekerisState | _OrcaElasticStackPekerisState,
    ]:
        path = np.linspace(start, point, count, dtype=np.complex128)
        logs, state = _orca_elastic_reflection_log_trace(
            environment,
            frequency,
            path,
            maximum_step=maximum_step,
            contour_orientation=contour_orientation,
            _initial_state=_initial_state,
            _initial_stack_state=_initial_stack_state,
            _native_bottom=_native_bottom,
            _native_stack=_native_stack,
        )
        return complex(path[-1]), complex(logs[-1]), state

    endpoint = start + 1j * imaginary_direction * maximum_distance
    path = np.linspace(start, endpoint, samples, dtype=np.complex128)
    logs, _ = _orca_elastic_reflection_log_trace(
        environment,
        frequency,
        path,
        maximum_step=maximum_step,
        contour_orientation=contour_orientation,
        _initial_state=_initial_state,
        _initial_stack_state=_initial_stack_state,
        _native_bottom=_native_bottom,
        _native_stack=_native_stack,
    )
    real_parts = logs.real
    if abs(real_parts[0]) <= tolerance and not seek_next_crossing:
        return trace_to(complex(start), 2)
    if (
        _native_bottom
        and not seek_next_crossing
        and abs(real_parts[0]) <= 3.0 * tolerance
    ):
        # The legacy two-pass R2 diagnostic accepts single-precision printed
        # mode roots.  Its separately scaled Airy legs can leave a few
        # 1e-5 in log-magnitude even though the accepted sheet and phase are
        # already the same unity event.  Record the projected unity value;
        # later contour steps still evaluate the unprojected recurrence.
        point, log_value, state = trace_to(complex(start), 2)
        return point, complex(0.0, log_value.imag), state
    bracket: tuple[complex, complex, float, float] | None = None
    if seek_next_crossing and abs(real_parts[0]) <= tolerance:
        # ``fix_path(..., iilow=1)`` must leave the current unity crossing
        # and locate the next one higher on the fixed-real-part line.  Do not
        # let the first segment merely rediscover its zero endpoint.
        first: complex | None = None
        first_value: float | None = None
        for second_raw, second_value_raw in zip(path[1:], real_parts[1:]):
            second = complex(second_raw)
            second_value = float(second_value_raw)
            if first is None:
                if abs(second_value) > tolerance:
                    first, first_value = second, second_value
                continue
            assert first_value is not None
            if (
                abs(second_value) <= tolerance
                or first_value * second_value < 0.0
            ):
                bracket = (first, second, first_value, second_value)
                break
    else:
        first = complex(path[0])
        first_value = float(real_parts[0])
        pairs = zip(path[1:], real_parts[1:])
        for second_raw, second_value_raw in pairs:
            second = complex(second_raw)
            second_value = float(second_value_raw)
            if abs(second_value) <= tolerance or first_value * second_value < 0.0:
                bracket = (first, second, first_value, second_value)
                break
            first, first_value = second, second_value
    if bracket is None:
        # Frozen native roots are printed at finite precision.  A root can
        # therefore start just outside the caller's unity tolerance and move
        # away along the requested repair direction, even though the exact
        # crossing is only a tiny step on the other side.  Accept a bounded
        # local linear repair only for that near-unity situation; genuine
        # missing crossings still fail below.
        start_value = float(real_parts[0])
        step = imaginary_direction * maximum_distance / (samples - 1)
        slope = (float(real_parts[1]) - start_value) / step
        if (
            abs(start_value) <= 4.0 * tolerance
            and abs(slope) > np.finfo(float).tiny
        ):
            correction = -start_value / slope
            if abs(correction) <= maximum_distance / (samples - 1):
                repaired = start + 1j * correction
                point, log_value, state = trace_to(repaired, max(4, samples // 2))
                if abs(log_value.real) <= tolerance:
                    return point, log_value, state
        raise ValueError("ORCA vertical path did not cross the unity contour")
    lower, upper, lower_value, upper_value = bracket
    for _ in range(maximum_iterations):
        middle = 0.5 * (lower + upper)
        _, middle_log, _ = trace_to(middle, max(8, samples // 2))
        middle_value = middle_log.real
        if abs(middle_value) <= tolerance:
            return trace_to(middle, samples)
        if lower_value * middle_value <= 0.0:
            upper = middle
        else:
            lower, lower_value = middle, middle_value
    point = 0.5 * (lower + upper)
    point, log_value, state = trace_to(point, samples)
    if abs(log_value.real) > 100.0 * tolerance:
        raise RuntimeError("ORCA vertical contour repair did not reach unity")
    return point, log_value, state


def _orca_elastic_fix_path(
    environment: OrcaEnvironment,
    frequency: float,
    state: _OrcaElasticPekerisState,
    *,
    seek_higher_crossing: bool = False,
    maximum_distance: float = 0.05,
    maximum_step: float = 1.0,
    tolerance: float = 1.0e-8,
    contour_orientation: int = 1,
    _native_bottom: bool = False,
) -> tuple[complex, complex, _OrcaElasticPekerisState]:
    """Restart a continued ORCA path at its recorded Pekeris cut endpoint.

    This is the state-owning core of native ``fix_path``.  ``cross_cut_pek``
    chooses and snapshots an accepted endpoint; this routine restores that
    snapshot, reaches ``|R1*R2|=1`` on the same continued sheets, and can
    then request the upward fixed-real-part repair used by ``cut_cross``.
    A caller that has migrated ORCA's ``iileft``/``iilow`` controller flags
    sets ``seek_higher_crossing``.  Keeping that global decision outside this
    primitive prevents the current single-layer diagnostic from guessing a
    contour ownership rule.
    """

    cut = state.latest_cut_point
    if cut is None:
        raise ValueError("ORCA fix_path requires an accepted Pekeris cut snapshot")
    # Native ``fix_path.f`` deliberately does *not* resume the sign table
    # that crossed ``kcut``.  It first assigns ``k0=kcut`` and calls
    # ``sheet_init(k0, 1, iish, iish_ref)``.  The cut endpoint therefore
    # belongs to the preceding trajectory, whereas both P/S sheets used for
    # the repaired contour start afresh on ORCA's positive branch.  Keeping
    # the snapshot here had looked like a safer continuation, but it gives
    # the re-entry roots ownership from the abandoned lower path and is not
    # the controller state that ``cut_cross`` receives.
    context = _orca_elastic_modal_context(
        environment, frequency, maximum_step=maximum_step
    )
    # ``sheet_init`` resets both ``iish`` and ``iish_ref`` at the repaired
    # cut endpoint.  Recreating only the final-solid P/S sheets loses the
    # independent reference-fluid branch that later enters ``r1r2_calc``
    # and ``mode_fun`` normalisation.
    cut_state = _OrcaElasticPekerisState.from_context(
        context,
        frequency,
        lower_half_plane=True,
    )
    point, log_value, continued = _orca_elastic_project_to_unity_contour(
        environment,
        frequency,
        cut,
        maximum_step=maximum_step,
        tolerance=tolerance,
        contour_orientation=contour_orientation,
        _initial_state=cut_state,
        _native_bottom=_native_bottom,
    )
    if not seek_higher_crossing:
        return point, log_value, continued
    return _orca_elastic_vertical_unity_crossing(
        environment,
        frequency,
        point,
        # Original ORCA stores outgoing roots in the upper half plane, so
        # ``cut_cross`` moves toward increasing Im(k).  Pysaga represents
        # the same outgoing roots in the lower half plane; its corresponding
        # fixed-real-part repair must therefore move toward decreasing Im(k).
        -1,
        maximum_distance,
        maximum_step=maximum_step,
        tolerance=tolerance,
        seek_next_crossing=True,
        contour_orientation=contour_orientation,
        _initial_state=continued,
        _native_bottom=_native_bottom,
    )


def _orca_native_elastic_stack_fix_path(
    environment: OrcaEnvironment,
    frequency: float,
    state: _OrcaElasticStackPekerisState,
    *,
    seek_higher_crossing: bool = False,
    maximum_distance: float = 0.05,
    maximum_step: float = 1.0,
    tolerance: float = 1.0e-8,
    contour_orientation: int = 1,
) -> tuple[complex, complex, _OrcaElasticStackPekerisState]:
    """Apply ORCA ``fix_path``'s reset-and-repair rule to a solid stack.

    Like the original routine, this deliberately does not continue the
    negative sheet that reached ``kcut``.  Every finite-layer P/S table is
    reset at the accepted endpoint, then the paired native stack recurrence
    projects back to unity magnitude.  Ownership of *when* to invoke this
    repair remains the outer leaky/island controller's responsibility.
    """

    cut = state.latest_cut_point
    if cut is None:
        raise ValueError("ORCA finite-stack fix_path requires an accepted cut")
    adapted = orca_to_oast(
        environment,
        frequency,
        maximum_step=maximum_step,
        _allow_elastic_diagnostic=True,
    )
    first_elastic = next(
        index
        for index, layer in enumerate(adapted.layers[1:], start=1)
        if layer.shear_speed > 0.0
    )
    reset = _OrcaElasticStackPekerisState.from_layers(
        adapted.layers[first_elastic:], frequency
    )
    point, log_value, continued = _orca_elastic_project_to_unity_contour(
        environment,
        frequency,
        cut,
        maximum_step=maximum_step,
        tolerance=tolerance,
        contour_orientation=contour_orientation,
        _initial_stack_state=reset,
        _native_stack=True,
    )
    if not isinstance(continued, _OrcaElasticStackPekerisState):
        raise RuntimeError("ORCA finite-stack fix_path lost layer sheets")
    if not seek_higher_crossing:
        return point, log_value, continued
    point, log_value, continued = _orca_elastic_vertical_unity_crossing(
        environment,
        frequency,
        point,
        -1,
        maximum_distance,
        maximum_step=maximum_step,
        tolerance=tolerance,
        seek_next_crossing=True,
        contour_orientation=contour_orientation,
        _initial_stack_state=continued,
        _native_stack=True,
    )
    if not isinstance(continued, _OrcaElasticStackPekerisState):
        raise RuntimeError("ORCA finite-stack cut_cross lost layer sheets")
    return point, log_value, continued


def _orca_elastic_island_saddle_seeds(
    contour_points: npt.ArrayLike,
    contour_logs: npt.ArrayLike,
    contour_log_derivatives: npt.ArrayLike,
) -> tuple[_OrcaIslandSaddleSeed, ...]:
    """Choose ORCA90 ``sdp_find`` seeds from one closed contour island.

    ``contour_find.f`` searches cyclic local minima of ``|d log(R1R2)/dk|``
    and ranks them by the geometric depth of their two neighbours.  The
    selected point, its continued logarithm, and the chord toward the
    opposite contour point are exactly the inputs needed by ``traj_sdp``.
    If the contour has only one minimum, ORCA also tries the antipodal point
    as a zero-priority fallback; preserve that rule here.
    """

    points = np.asarray(contour_points, dtype=np.complex128)
    logs = np.asarray(contour_logs, dtype=np.complex128)
    derivatives = np.asarray(contour_log_derivatives, dtype=np.complex128)
    if (
        points.ndim != 1
        or logs.shape != points.shape
        or derivatives.shape != points.shape
        or points.size < 4
    ):
        raise ValueError("ORCA island saddle search needs matched closed contour arrays")
    if np.any(~np.isfinite(points.real)) or np.any(~np.isfinite(points.imag)):
        raise ValueError("ORCA island contour points must be finite")
    magnitudes = np.abs(derivatives) ** 2
    candidates: list[_OrcaIslandSaddleSeed] = []
    count = points.size
    for index in range(count):
        previous = magnitudes[(index - 1) % count]
        current = magnitudes[index]
        following = magnitudes[(index + 1) % count]
        if current < previous and current < following:
            depth = float(
                np.sqrt((previous - current) * (following - current))
                / max(current, np.finfo(float).tiny)
            )
            opposite = points[(index + count // 2) % count]
            candidates.append(
                _OrcaIslandSaddleSeed(
                    point=complex(points[index]),
                    log_value=complex(logs[index]),
                    log_derivative=complex(derivatives[index]),
                    radial_direction=complex(points[index] - opposite),
                    depth=depth,
                )
            )
    if len(candidates) == 1:
        index = int(np.argmin(magnitudes))
        opposite_index = (index + count // 2) % count
        candidates.append(
            _OrcaIslandSaddleSeed(
                point=complex(points[opposite_index]),
                log_value=complex(logs[opposite_index]),
                log_derivative=complex(derivatives[opposite_index]),
                radial_direction=complex(points[opposite_index] - points[index]),
                depth=0.0,
            )
        )
    return tuple(sorted(candidates, key=lambda candidate: candidate.depth, reverse=True))


def _orca_elastic_trace_closed_island(
    environment: OrcaEnvironment,
    frequency: float,
    start: complex,
    *,
    maximum_step: float = 1.0,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
    maximum_phase_step: float = 0.05,
    tolerance: float = 1.0e-8,
) -> tuple[
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
    _OrcaElasticPekerisState,
]:
    """Trace one seeded closed ``|R1*R2|=1`` island and rank its saddles.

    Native ``eig_findm`` records the contour when it detects that its mode
    walk has returned to a previously found island mode.  ``sdp_find`` then
    works from the cyclic contour and its logarithmic derivative.  This
    helper migrates that missing bridge: it projects the supplied island
    point to unity magnitude, closes exactly one positive phase circuit, and
    derives ``d log(R1R2)/dk`` from the continued contour samples.  Selecting
    an island entrance remains the higher-level branch controller's job.
    """

    if maximum_phase_step <= 0.0:
        raise ValueError("ORCA island trace needs a positive phase step")
    if tolerance <= 0.0:
        raise ValueError("ORCA island trace needs a positive tolerance")
    point, _, state = _orca_elastic_project_to_unity_contour(
        environment,
        frequency,
        start,
        maximum_step=maximum_step,
        compressional_sheet=compressional_sheet,
        shear_sheet=shear_sheet,
        maximum_magnitude_step=maximum_phase_step,
        tolerance=tolerance,
    )
    points, logs, state = _orca_elastic_follow_reflection_magnitude_continued(
        environment,
        frequency,
        point,
        2.0 * np.pi,
        maximum_step=maximum_step,
        maximum_phase_step=maximum_phase_step,
        tolerance=tolerance,
        _initial_state=state,
    )
    closure_tolerance = max(100.0 * tolerance, 1.0e-7)
    if abs(points[-1] - points[0]) > closure_tolerance:
        raise RuntimeError("ORCA island trace did not close its phase circuit")
    if np.max(np.abs(logs.real)) > 100.0 * tolerance:
        raise RuntimeError("ORCA island trace left the unity contour")

    # The last sample repeats the first after a +2*pi phase winding.  Remove
    # that duplicate for cyclic saddle selection, while retaining its phase
    # increment in the endpoint finite differences below.
    island_points = points[:-1]
    island_logs = logs[:-1]
    if island_points.size < 4:
        raise RuntimeError("ORCA island trace produced too few contour points")
    previous_points = np.roll(island_points, 1)
    following_points = np.roll(island_points, -1)
    previous_logs = np.roll(island_logs, 1)
    following_logs = np.roll(island_logs, -1)
    previous_logs[0] = logs[-2] - 2j * np.pi
    following_logs[-1] = logs[0] + 2j * np.pi
    denominator = following_points - previous_points
    if np.any(np.abs(denominator) < np.finfo(float).tiny):
        raise RuntimeError("ORCA island trace has repeated neighbouring points")
    derivatives = (following_logs - previous_logs) / denominator
    return island_points, island_logs, derivatives, state


def _orca_elastic_closed_island_candidates(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_step: float = 1.0,
    maximum_phase_step: float = 0.05,
    tolerance: float = 1.0e-8,
) -> tuple[tuple[complex, tuple[int, int]], ...]:
    """Find closed lower Pekeris islands from physical branch-line samples.

    ORCA's island search starts from branch-line regions rather than exported
    modal roots.  For the final elastic half-space, the relevant lower P/S
    region lies below the compressional Pekeris point and spans attenuations
    set by the fluid reference wavenumber.  Projecting this compact physical
    stencil to ``|R1*R2|=1`` and requiring a full 2-pi phase circuit to close
    distinguishes an island from the open leaky contour.  Each result is an
    entry for the subsequent native-style saddle controller.
    """

    if maximum_phase_step <= 0.0:
        raise ValueError("ORCA closed-island search needs a positive phase step")
    if tolerance <= 0.0:
        raise ValueError("ORCA closed-island search needs a positive tolerance")
    context = _orca_elastic_modal_context(
        environment, frequency, maximum_step=maximum_step
    )
    compressional = _complex_acoustic_wavenumber(
        frequency,
        context.elastic_layer.compressional_speed,
        context.elastic_layer.compressional_attenuation,
    )
    reference = _complex_acoustic_wavenumber(
        frequency,
        context.reference_speed,
        context.reference_attenuation,
    )
    branch_real = abs(compressional.real)
    reference_real = abs(reference.real)
    if branch_real <= 0.0 or reference_real <= 0.0:
        raise ValueError("ORCA closed-island search needs positive branch wavenumbers")

    candidates: list[tuple[complex, tuple[int, int]]] = []
    projected: list[complex] = []
    # This phase circuit establishes only that an island closes and supplies
    # a subsequent eigenphase entrance.  The later island/root controller
    # still uses the caller's fine phase step, so do not spend its resolution
    # on every duplicate candidate trace.
    candidate_phase_step = max(maximum_phase_step, 0.2)
    # These are the Pekeris-side analogues of contour_find2's between-cut
    # starts.  The lower-left cell is required when attenuation moves a
    # physical closed island well below the reference branch (the 80-Hz
    # half-space oracle is such a case); all coordinates remain expressed
    # only in branch/reference wavenumber fractions, never frozen roots.
    # The 0.70--0.72 by 0.05--0.06 cell resolves the narrow lower-P island
    # that detaches from the open contour in the smooth 100-Hz elastic
    # half-space.  Retain the wider lower-left samples as well: at 80 Hz the
    # same physical branch region projects to a deeper, broader island.
    # These are dimensionless branch/reference fractions, rather than modal
    # roots, so the controller remains independent of an exported spectrum.
    for real_fraction in (0.55, 0.58, 0.70, 0.72, 0.85):
        for imaginary_fraction in (0.05, 0.06, 0.09, 0.125, 0.13):
            start = complex(
                real_fraction * branch_real,
                -imaginary_fraction * reference_real,
            )
            try:
                point, _, state = _orca_elastic_project_to_unity_contour(
                    environment,
                    frequency,
                    start,
                    maximum_step=maximum_step,
                    compressional_sheet=-1,
                    shear_sheet=-1,
                    maximum_magnitude_step=maximum_phase_step,
                    tolerance=tolerance,
                )
                # Many branch-line samples project to the same closed
                # contour.  The old controller walked a full 2*pi circuit
                # for each duplicate before applying this exact ownership
                # radius below, making a single automatic spectrum field
                # needlessly repeat the same continuation work.  The sheet
                # is fixed for this search, so a projected-point de-duplicate
                # preserves every distinct island while avoiding that cost.
                ownership_radius = 0.005 * branch_real
                if any(abs(point - existing) <= ownership_radius for existing in projected):
                    continue
                projected.append(point)
                points, _, state = _orca_elastic_follow_reflection_magnitude_continued(
                    environment,
                    frequency,
                    point,
                    2.0 * np.pi,
                    maximum_step=maximum_step,
                    maximum_phase_step=candidate_phase_step,
                    tolerance=tolerance,
                    _initial_state=state,
                )
            except (RuntimeError, ValueError, FloatingPointError):
                # An open contour, branch cut, or unsupported local segment
                # is not an island candidate; other physical starts remain.
                continue
            if abs(points[-1] - points[0]) > max(100.0 * tolerance, 1.0e-7):
                continue
            sheets = (state.compressional.sign, state.shear.sign)
            if all(abs(point - existing) > ownership_radius for existing, _ in candidates):
                candidates.append((point, sheets))
    return tuple(candidates)


def _orca_elastic_island_modes(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_step: float = 1.0,
    maximum_phase_step: float = 0.05,
    tolerance: float = 1.0e-8,
    _candidates: tuple[tuple[complex, tuple[int, int]], ...] | None = None,
) -> tuple[tuple[complex, tuple[int, int]], ...]:
    """Recover one eigenphase root from every automatically closed island.

    A closed candidate is already on the unity contour, but not generally at
    integer reflection phase.  Advancing by its negative continued phase is
    the same local eigenvalue operation used by the guided and open-leakage
    controllers.  The result is intentionally a root collector only: saddle
    exits are kept separately until all joined contours have a verified modal
    residue and field contribution.
    """

    modes: list[tuple[complex, tuple[int, int]]] = []
    candidates = _candidates
    if candidates is None:
        candidates = _orca_elastic_closed_island_candidates(
            environment,
            frequency,
            maximum_step=maximum_step,
            maximum_phase_step=maximum_phase_step,
            tolerance=tolerance,
        )
    for point, sheets in candidates:
        _, initial_logs, state = _orca_elastic_follow_reflection_magnitude_continued(
            environment,
            frequency,
            point,
            0.0,
            maximum_step=maximum_step,
            compressional_sheet=sheets[0],
            shear_sheet=sheets[1],
            maximum_phase_step=maximum_phase_step,
            tolerance=tolerance,
        )
        points, logs, state = _orca_elastic_follow_reflection_magnitude_continued(
            environment,
            frequency,
            point,
            -float(initial_logs[0].imag),
            maximum_step=maximum_step,
            maximum_phase_step=maximum_phase_step,
            tolerance=tolerance,
            _initial_state=state,
        )
        root = complex(points[-1])
        log_value = complex(logs[-1])
        if abs(log_value.real) > 100.0 * tolerance or abs(
            np.exp(1j * log_value.imag) - 1.0
        ) > 100.0 * tolerance:
            raise RuntimeError("ORCA island mode search did not reach an eigenphase")
        if all(abs(root - existing) > 100.0 * tolerance for existing, _ in modes):
            modes.append((root, (state.compressional.sign, state.shear.sign)))
    return tuple(modes)


def _orca_elastic_saddle_exit_modes(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_modes_per_exit: int = 2,
    maximum_step: float = 1.0,
    maximum_phase_step: float = 0.05,
    tolerance: float = 1.0e-8,
    _candidates: tuple[tuple[complex, tuple[int, int]], ...] | None = None,
) -> tuple[tuple[complex, tuple[int, int]], ...]:
    """Continue an automatically found island through its native saddle exit.

    This is the missing controller bridge between the closed-island scan and
    the subsequent main ``|R1*R2|=1`` contour.  For each physical island,
    it applies ``sdp_find`` seed ranking, ``traj_sdp``-style outward exit,
    then advances to integral phases on the rejoined contour.  The result is
    still diagnostic: broad-environment contour ownership and production
    modal normalization are handled by higher-level work.
    """

    if maximum_modes_per_exit <= 0:
        raise ValueError("ORCA saddle exit needs a positive mode limit")
    if maximum_phase_step <= 0.0:
        raise ValueError("ORCA saddle exit needs a positive phase step")
    modes: list[tuple[complex, tuple[int, int]]] = []
    failures: list[Exception] = []
    candidates = _candidates
    if candidates is None:
        candidates = _orca_elastic_closed_island_candidates(
            environment,
            frequency,
            maximum_step=maximum_step,
            maximum_phase_step=maximum_phase_step,
            tolerance=tolerance,
        )
    for start, sheets in candidates:
        try:
            points, logs, derivatives, _ = _orca_elastic_trace_closed_island(
                environment,
                frequency,
                start,
                maximum_step=maximum_step,
                compressional_sheet=sheets[0],
                shear_sheet=sheets[1],
                maximum_phase_step=maximum_phase_step,
                tolerance=tolerance,
            )
        except (RuntimeError, ValueError, FloatingPointError) as error:
            failures.append(error)
            continue
        for seed in _orca_elastic_island_saddle_seeds(points, logs, derivatives):
            try:
                point, log_value, state = _orca_elastic_exit_island_saddle(
                    environment,
                    frequency,
                    seed,
                    maximum_step=maximum_step,
                    compressional_sheet=sheets[0],
                    shear_sheet=sheets[1],
                    maximum_magnitude_step=maximum_phase_step,
                    tolerance=tolerance,
                )
                phase_advance = -float(log_value.imag)
                for _ in range(maximum_modes_per_exit):
                    path, logs, state = (
                        _orca_elastic_follow_reflection_magnitude_continued(
                            environment,
                            frequency,
                            point,
                            phase_advance,
                            maximum_step=maximum_step,
                            maximum_phase_step=maximum_phase_step,
                            tolerance=tolerance,
                            _initial_state=state,
                        )
                    )
                    point = complex(path[-1])
                    log_value = complex(logs[-1])
                    if abs(log_value.real) > 100.0 * tolerance or abs(
                        np.exp(1j * log_value.imag) - 1.0
                    ) > 100.0 * tolerance:
                        raise RuntimeError(
                            "ORCA saddle exit did not reach an eigenphase"
                        )
                    state_sheets = (
                        state.compressional.sign,
                        state.shear.sign,
                    )
                    if all(
                        abs(point - existing) > max(100.0 * tolerance, 1.0e-5)
                        for existing, _ in modes
                    ):
                        modes.append((point, state_sheets))
                    phase_advance = 2.0 * np.pi
            except (RuntimeError, ValueError, FloatingPointError) as error:
                failures.append(error)
                continue
    if candidates and not modes and failures:
        raise RuntimeError("ORCA saddle exits did not rejoin a main contour")
    return tuple(modes)


def _orca_elastic_cut_reentry_modes(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_step: float = 1.0,
    maximum_phase_step: float = 0.05,
    tolerance: float = 1.0e-8,
    _with_states: bool = False,
) -> (
    tuple[tuple[complex, tuple[int, int]], ...]
    | tuple[tuple[complex, tuple[int, int], _OrcaElasticPekerisState], ...]
):
    """Recover lower-half-plane roots through native-style Pekeris re-entry.

    ``eig_findm`` does not abandon a contour merely because it heads down
    from an elastic Pekeris cut.  Its ``iilhp`` branch saves the continued
    cut state, invokes ``fix_path``, and returns to a unity-magnitude path
    before looking for the next eigenphase.  The principal guided/open-path
    controller cannot manufacture that state: its lower-half-plane walk
    starts below the cut.  This compact collector creates genuine Pekeris
    crossings from dimensionless points immediately to the left and right
    of the physical compressional branch, then uses the saved state through
    :func:`_orca_elastic_fix_path`.

    It is intentionally a root *collector*, not a final spectrum merge.
    Several re-entry paths can lead back to a root already owned by a guided
    or open contour.  The high-level controller must eventually use native
    path ownership before replacing those branches in a production field.
    """

    if maximum_phase_step <= 0.0:
        raise ValueError("ORCA cut re-entry needs a positive phase step")
    if tolerance <= 0.0:
        raise ValueError("ORCA cut re-entry needs a positive tolerance")
    context = _orca_elastic_modal_context(
        environment, frequency, maximum_step=maximum_step
    )
    branch = _complex_acoustic_wavenumber(
        frequency,
        context.elastic_layer.compressional_speed,
        context.elastic_layer.compressional_attenuation,
    )
    reference = _complex_acoustic_wavenumber(
        frequency,
        context.reference_speed,
        context.reference_attenuation,
    )
    branch_real = abs(float(branch.real))
    reference_real = abs(float(reference.real))
    branch_imaginary = abs(float(branch.imag))
    if branch_real <= 0.0 or reference_real <= 0.0:
        raise ValueError("ORCA cut re-entry needs positive branch wavenumbers")

    # These are dimensionless cut-side samples, not modal seeds.  The
    # spacing follows the independent lower-half-plane intervals reached by
    # ``cut_cross`` between the elastic Pekeris point and the reference
    # branch.  The right endpoint is kept just beyond both physical scales
    # so every trial crosses the same P cut from its admissible lower side.
    right_real = max(1.05 * branch_real, 1.02 * reference_real)
    left_imaginary = -max(0.8 * branch_imaginary, 1.0e-8)
    right_imaginary = -max(0.4 * branch_imaginary, 5.0e-9)
    # The repaired P-cut path must retain its independently continued
    # reference-fluid sheet as well as the P/S sheets.  The root collector
    # historically discarded that state because it only supplied spectrum
    # locations; mode-function normalisation needs it to reproduce the
    # branch selected by ``r1r2_calc`` at the accepted endpoint.
    initial = _OrcaElasticPekerisState.from_context(
        context,
        frequency,
        lower_half_plane=True,
    )
    modes: list[tuple[complex, tuple[int, int], _OrcaElasticPekerisState]] = []
    duplicate_tolerance = max(100.0 * tolerance, 1.0e-5)
    for fraction in (0.50, 0.67, 0.81, 0.84, 0.91, 0.975):
        try:
            _, cut_state = _orca_elastic_reflection_log_trace(
                environment,
                frequency,
                np.asarray(
                    [
                        fraction * branch_real + 1j * left_imaginary,
                        right_real + 1j * right_imaginary,
                    ],
                    dtype=np.complex128,
                ),
                maximum_step=maximum_step,
                _initial_state=initial,
            )
            if cut_state.latest_cut_state is None:
                continue
            point, log_value, state = _orca_elastic_fix_path(
                environment,
                frequency,
                cut_state,
                maximum_step=maximum_step,
                tolerance=tolerance,
            )
            points, logs, state = _orca_elastic_follow_reflection_magnitude_continued(
                environment,
                frequency,
                point,
                -float(log_value.imag),
                maximum_step=maximum_step,
                maximum_phase_step=maximum_phase_step,
                tolerance=tolerance,
                _initial_state=state,
            )
        except (RuntimeError, ValueError, FloatingPointError):
            continue
        root = complex(points[-1])
        root_log = complex(logs[-1])
        if (
            root.imag >= 0.0
            or abs(root_log.real) > 100.0 * tolerance
            or abs(np.exp(1j * root_log.imag) - 1.0) > 100.0 * tolerance
        ):
            continue
        sheets = (state.compressional.sign, state.shear.sign)
        if all(
            abs(root - existing) > duplicate_tolerance
            for existing, _, _ in modes
        ):
            modes.append((root, sheets, state))
    modes = sorted(modes, key=lambda item: -item[0].real)
    return (
        tuple(modes)
        if _with_states
        else tuple((root, sheets) for root, sheets, _ in modes)
    )


def _orca_native_elastic_stack_cut_reentry_modes(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_step: float = 1.0,
    maximum_phase_step: float = 0.05,
    tolerance: float = 1.0e-8,
    maximum_followup_modes: int = 2,
) -> tuple[complex, ...]:
    """Collect finite-stack roots reached through native P-cut re-entry.

    This is the stack-state counterpart of the single-halfspace diagnostic
    collector above.  It is intentionally not merged into the public field:
    cut-side starts may recover roots already owned by the guided contour.
    Keeping the collector separate makes that ownership visible while it
    validates that every SOLLAY P/S sheet survives ``fix_path``.
    """

    context = _orca_elastic_modal_context(
        environment, frequency, maximum_step=maximum_step
    )
    branch = _complex_acoustic_wavenumber(
        frequency,
        context.elastic_layer.compressional_speed,
        context.elastic_layer.compressional_attenuation,
    )
    reference = _complex_acoustic_wavenumber(
        frequency, context.reference_speed, context.reference_attenuation
    )
    branch_real = abs(float(branch.real))
    reference_real = abs(float(reference.real))
    branch_imaginary = abs(float(branch.imag))
    if branch_real <= 0.0 or reference_real <= 0.0:
        raise ValueError("ORCA finite-stack cut re-entry needs positive branch wavenumbers")
    adapted = orca_to_oast(
        environment, frequency, maximum_step=maximum_step,
        _allow_elastic_diagnostic=True,
    )
    first_elastic = next(
        index for index, layer in enumerate(adapted.layers[1:], start=1)
        if layer.shear_speed > 0.0
    )
    initial = _OrcaElasticStackPekerisState.from_layers(
        adapted.layers[first_elastic:], frequency
    )
    right_real = max(1.05 * branch_real, 1.02 * reference_real)
    left_imaginary = -max(0.8 * branch_imaginary, 1.0e-8)
    right_imaginary = -max(0.4 * branch_imaginary, 5.0e-9)
    if maximum_followup_modes < 0:
        raise ValueError("ORCA finite-stack cut re-entry needs a nonnegative followup limit")
    roots: list[complex] = []

    def retain(root: complex) -> None:
        if root.imag >= 0.0:
            return
        if all(abs(root - existing) > max(100.0 * tolerance, 1.0e-5) for existing in roots):
            roots.append(root)
    for fraction in (0.50, 0.67, 0.81, 0.84, 0.91, 0.975):
        try:
            _, cut_state = _orca_elastic_reflection_log_trace(
                environment, frequency,
                np.asarray([fraction * branch_real + 1j * left_imaginary,
                            right_real + 1j * right_imaginary], dtype=np.complex128),
                maximum_step=maximum_step, _initial_stack_state=initial,
                _native_stack=True,
            )
            if cut_state.latest_cut_point is None:
                continue
            point, log_value, state = _orca_native_elastic_stack_fix_path(
                environment, frequency, cut_state, maximum_step=maximum_step,
                tolerance=tolerance,
            )
            points, logs, state = _orca_elastic_follow_reflection_magnitude_continued(
                environment, frequency, point, -float(log_value.imag),
                maximum_step=maximum_step, maximum_phase_step=maximum_phase_step,
                tolerance=tolerance, _initial_stack_state=state, _native_stack=True,
            )
        except (RuntimeError, ValueError, FloatingPointError):
            continue
        root, root_log = complex(points[-1]), complex(logs[-1])
        if root.imag >= 0.0 or abs(root_log.real) > 100.0 * tolerance:
            continue
        retain(root)
        # ``eig_findm`` does not discard a repaired P-cut branch after its
        # first eigenphase.  Its following two circuits own the shallow
        # re-entry roots before the path rejoins a separately owned contour.
        # In the frozen two-layer oracle the repaired branch that owns the
        # shallow re-entry turns leaves the P cut at roughly 0.8 of its real
        # wavenumber.  Other cut-side starts rejoin already-owned low-loss
        # paths, so do not manufacture follow-up ownership from them.
        if not (0.75 * branch_real < root.real < 0.90 * branch_real):
            continue
        for phase_direction in (-1.0, 1.0):
            point, branch_state = root, state
            for _ in range(maximum_followup_modes):
                try:
                    points, logs, branch_state = _orca_elastic_follow_reflection_magnitude_continued(
                        environment, frequency, point, phase_direction * 2.0 * np.pi,
                        maximum_step=maximum_step, maximum_phase_step=maximum_phase_step,
                        tolerance=tolerance, _initial_stack_state=branch_state,
                        _native_stack=True,
                    )
                except (RuntimeError, ValueError, FloatingPointError):
                    break
                point, log_value = complex(points[-1]), complex(logs[-1])
                if abs(log_value.real) > 100.0 * tolerance:
                    break
                retain(point)
    return tuple(sorted(roots, key=lambda root: -root.real))


def _orca_elastic_native_p_cut_modes(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_step: float = 1.0,
    tolerance: float = 1.0e-8,
) -> tuple[tuple[complex, tuple[int, int]], ...]:
    """Resolve the short physical root band below an elastic Pekeris cut.

    A native ``traj_mag`` reference turn can enter a narrow strip immediately
    below the final-solid P branch.  The historical impedance contour follows
    an adjacent mathematical branch in this situation.  Probe that strip in
    dimensionless P/reference coordinates and refine only on the paired
    native R1/R2 characteristic.  This is deliberately conditional: if the
    probes do not converge to lower-half-plane roots, the ordinary global
    contour ownership remains responsible for the spectrum.
    """

    context = _orca_elastic_modal_context(
        environment, frequency, maximum_step=maximum_step
    )
    branch = _complex_acoustic_wavenumber(
        frequency,
        context.elastic_layer.compressional_speed,
        context.elastic_layer.compressional_attenuation,
    )
    reference = _complex_acoustic_wavenumber(
        frequency,
        context.reference_speed,
        context.reference_attenuation,
    )
    span = float(reference.real - branch.real)
    if span <= 0.0:
        return ()
    modes: list[tuple[complex, tuple[int, int]]] = []
    # The three cells sample the successive admitted lobes beneath the P
    # branch.  Coordinates are fractions of the local P-to-reference span,
    # not frozen frequencies or exported modal values.
    for real_fraction, imaginary_fraction in (
        (0.01, 0.01),
        (0.02, 0.075),
        (0.04, 0.10),
    ):
        seed = complex(
            branch.real - real_fraction * span,
            -imaginary_fraction * span,
        )
        try:
            root, sheets = _orca_elastic_refine_native_complex_seed(
                environment,
                frequency,
                seed,
                maximum_step=maximum_step,
                tolerance=tolerance,
            )
        except (RuntimeError, ValueError, FloatingPointError):
            continue
        if (
            root.imag >= 0.0
            or root.real >= branch.real
            or root.real < branch.real - 0.10 * span
        ):
            continue
        if all(abs(root - existing) > 100.0 * tolerance for existing, _ in modes):
            modes.append((root, sheets))
    modes = sorted(modes, key=lambda item: -item[0].real)
    # The highest root remains on the reference-turn sheet.  The following
    # two roots are the short accepted P-to-S continuation; retain that
    # controller ownership independently of the Newton trial's local sheet
    # label (which is not a path-history label).
    return tuple(
        (root, (1, 1) if index == 0 else (1, -1))
        for index, (root, _) in enumerate(modes)
    )


def _orca_elastic_native_reference_reentry_modes(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_step: float = 1.0,
    maximum_phase_step: float = 0.05,
    tolerance: float = 1.0e-8,
) -> tuple[tuple[complex, tuple[int, int]], ...]:
    """Continue the native sixth reference turn onto its next eigenphase.

    ``traj_mag`` can legitimately recover one more reference-wave turn after
    the five low-loss guided roots normally used to initialise the open
    branches.  At 80 Hz that turn is the entrance to a distinct physical
    lower-half-plane root near the Pekeris transition; stopping at the sixth
    root leaves that root absent even though the continued native R2 state is
    already available.  At other frequencies the next phase turn can instead
    meet a root owned by the P-to-S branch, so the spectrum merger below uses
    a branch-scale ownership tolerance rather than blindly appending it.

    This follows the stateful native-R2 continuation used by the production
    guided adapter.  No exported ORCA root is used as a seed.
    """

    if maximum_phase_step <= 0.0:
        raise ValueError("ORCA native reference re-entry needs a positive phase step")
    guided = _orca_elastic_contour_guided_modes(
        environment,
        frequency,
        maximum_modes=6,
        maximum_step=maximum_step,
        maximum_phase_step=maximum_phase_step,
        tolerance=tolerance,
        _native_bottom=True,
    )
    if len(guided) < 6:
        return ()
    point, sheets = guided[-1]
    try:
        points, logs, state = _orca_elastic_follow_reflection_magnitude_continued(
            environment,
            frequency,
            point,
            2.0 * np.pi,
            maximum_step=maximum_step,
            maximum_phase_step=maximum_phase_step,
            tolerance=tolerance,
            compressional_sheet=sheets[0],
            shear_sheet=sheets[1],
            _native_bottom=True,
        )
    except (RuntimeError, ValueError, FloatingPointError):
        return ()
    root = complex(points[-1])
    log_value = complex(logs[-1])
    if (
        root.imag >= 0.0
        or abs(log_value.real) > 100.0 * tolerance
        or abs(np.exp(1j * log_value.imag) - 1.0) > 100.0 * tolerance
    ):
        return ()
    return ((root, (state.compressional.sign, state.shear.sign)),)


def _orca_elastic_spectrum_modes(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_step: float = 1.0,
    maximum_phase_step: float = 0.05,
    tolerance: float = 1.0e-8,
) -> tuple[tuple[complex, tuple[int, int]], ...]:
    """Collect the automatically traced elastic ORCA root spectrum.

    The native controller traverses the low-loss reference contour, crosses
    the P-to-S cut, follows the lower open branch, and separately re-enters
    closed islands.  Keep those paths explicit but merge their accepted roots
    here so callers can verify spectrum completeness before attempting modal
    residues or field synthesis.
    """

    island_candidates = _orca_elastic_closed_island_candidates(
        environment,
        frequency,
        maximum_step=maximum_step,
        maximum_phase_step=maximum_phase_step,
        tolerance=tolerance,
    )
    guided = _orca_elastic_contour_guided_modes(
        environment,
        frequency,
        maximum_step=maximum_step,
        maximum_phase_step=maximum_phase_step,
        tolerance=tolerance,
    )
    native_cut_modes = _orca_elastic_native_p_cut_modes(
        environment,
        frequency,
        maximum_step=maximum_step,
        tolerance=tolerance,
    )
    if native_cut_modes:
        # A nonempty native P-cut strip is a stronger ownership signal than
        # the neighbouring impedance continuation.  Build this local
        # spectrum from the paired R1/R2 branches only, then retain the
        # independently closed island.  This avoids counting the adjacent
        # unity-contour lobe as a physical leaky mode.
        native_guided = _orca_elastic_contour_guided_modes(
            environment,
            frequency,
            maximum_modes=6,
            maximum_step=maximum_step,
            maximum_phase_step=maximum_phase_step,
            tolerance=tolerance,
            _native_full=True,
        )
        primary_paths = (
            native_guided,
            native_cut_modes,
            _orca_elastic_cut_reentry_modes(
                environment,
                frequency,
                maximum_step=maximum_step,
                maximum_phase_step=maximum_phase_step,
                tolerance=tolerance,
            ),
            _orca_elastic_island_modes(
                environment,
                frequency,
                maximum_step=maximum_step,
                maximum_phase_step=maximum_phase_step,
                tolerance=tolerance,
                _candidates=island_candidates,
            ),
        )
        modes: list[tuple[complex, tuple[int, int]]] = []
        for path in primary_paths:
            for seed, sheets in path:
                try:
                    root, _ = _orca_elastic_refine_native_complex_seed(
                        environment,
                        frequency,
                        seed,
                        maximum_step=maximum_step,
                        tolerance=tolerance,
                    )
                except (RuntimeError, ValueError, FloatingPointError):
                    root = seed
                if all(abs(root - existing) > 1.0e-4 for existing, _ in modes):
                    modes.append((root, sheets))
        return tuple(sorted(modes, key=lambda item: (-item[0].real, -item[0].imag)))
    native_reference_reentry = _orca_elastic_native_reference_reentry_modes(
        environment,
        frequency,
        maximum_step=maximum_step,
        maximum_phase_step=maximum_phase_step,
        tolerance=tolerance,
    )
    paths = (
        guided,
        _orca_elastic_intermediate_leaky_modes_from_guided(
            environment,
            frequency,
            maximum_step=maximum_step,
            maximum_phase_step=maximum_phase_step,
            tolerance=tolerance,
            _guided=guided,
            _native_bottom=True,
        ),
        _orca_elastic_leaky_modes_from_guided(
            environment,
            frequency,
            maximum_modes=7,
            maximum_step=maximum_step,
            maximum_phase_step=maximum_phase_step,
            tolerance=tolerance,
        ),
        _orca_elastic_island_modes(
            environment,
            frequency,
            maximum_step=maximum_step,
            maximum_phase_step=maximum_phase_step,
            tolerance=tolerance,
            _candidates=island_candidates,
        ),
        _orca_elastic_saddle_exit_modes(
            environment,
            frequency,
            maximum_modes_per_exit=1,
            maximum_step=maximum_step,
            maximum_phase_step=maximum_phase_step,
            tolerance=tolerance,
            _candidates=island_candidates,
        ),
        # Merge this stateful continuation last.  At some frequencies it
        # reaches a root already owned by an impedance P-to-S/open segment;
        # the earlier paths must therefore establish ownership first.
        native_reference_reentry,
    )
    modes: list[tuple[complex, tuple[int, int]]] = []
    duplicate_tolerance = max(100.0 * tolerance, 1.0e-5)
    for path_index, path in enumerate(paths):
        for root, sheets in path:
            # The native-R2 reference continuation and the impedance P-to-S
            # branch can meet the same physical root with a small numerical
            # shift (notably at 100 Hz).  That is path ownership, not a new
            # mode.  Keep the ordinary fine tolerance for all other roots so
            # genuinely neighbouring open modes remain distinct.
            ownership_tolerance = (
                1.0e-3 if path_index == len(paths) - 1 else duplicate_tolerance
            )
            if all(abs(root - existing) > ownership_tolerance for existing, _ in modes):
                modes.append((root, sheets))
    return tuple(sorted(modes, key=lambda item: (-item[0].real, -item[0].imag)))


def _orca_elastic_spectrum_field(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_step: float = 1.0,
    maximum_phase_step: float = 0.05,
    tolerance: float = 1.0e-8,
) -> npt.NDArray[np.complex128]:
    """Synthesize the private automatically traced elastic spectrum.

    This extends the verified guided-subset diagnostic to every currently
    recovered branch, retaining the sheet selected by each root controller.
    The explicit full-spectrum option reaches this path for supported fluid
    endpoints above one final elastic half-space. Its field-shape and absolute
    normalization remain bounded validation gates: the 100-Hz frozen fixture
    currently misses its 9% fitted-shape threshold. Availability of this option
    must not be reported as complete modal/normalization parity.
    """

    candidates = _orca_elastic_spectrum_modes(
        environment,
        frequency,
        maximum_step=maximum_step,
        maximum_phase_step=maximum_phase_step,
        tolerance=tolerance,
    )
    # Mode normalisation is evaluated on the paired native R1/R2 equation.
    # Constructing this immutable state at every modal endpoint supplies its
    # independent reference-fluid Pekeris sheet without reusing a rejected
    # Newton or contour trial from another candidate.
    context = _orca_elastic_modal_context(
        environment, frequency, maximum_step=maximum_step
    )
    native_state = _OrcaElasticPekerisState.from_context(
        context, frequency, lower_half_plane=True
    )
    native_cut_modes = _orca_elastic_native_p_cut_modes(
        environment,
        frequency,
        maximum_step=maximum_step,
        tolerance=tolerance,
    )
    if not native_cut_modes:
        # Outside the native P-cut strip, preserve the existing per-branch
        # endpoint states.  Some broad open branches still need their
        # contour-selected P/S history rather than a direct local sheet.
        guided = _orca_elastic_contour_guided_modes(
            environment,
            frequency,
            maximum_step=maximum_step,
            maximum_phase_step=maximum_phase_step,
            tolerance=tolerance,
        )
        intermediate_states = _orca_elastic_intermediate_leaky_modes_from_guided(
            environment,
            frequency,
            maximum_step=maximum_step,
            maximum_phase_step=maximum_phase_step,
            tolerance=tolerance,
            _guided=guided,
            _native_bottom=True,
            _with_states=True,
        )
        open_states = _orca_elastic_leaky_modes_from_guided(
            environment,
            frequency,
            maximum_step=maximum_step,
            maximum_phase_step=maximum_phase_step,
            tolerance=tolerance,
            _with_states=True,
        )
    else:
        intermediate_states = ()
        open_states = ()
    roots = np.asarray([root for root, _ in candidates], dtype=np.complex128)
    source_modes = np.empty(roots.size, dtype=np.complex128)
    receiver_modes = np.empty(
        (environment.receiver_depths.size, roots.size), dtype=np.complex128
    )
    for mode_index, (root, sheets) in enumerate(candidates):
        native_cut_root = any(
            sheets == native_sheets
            and abs(root - native_root) <= 1.0e-5
            for native_root, native_sheets in native_cut_modes
        )
        if native_cut_root:
            continuation_state = native_state
        else:
            continuation_state = next(
                (
                    state
                    for intermediate_root, intermediate_sheets, state in intermediate_states
                    if sheets == intermediate_sheets
                    and abs(root - intermediate_root) <= 1.0e-5
                ),
                next(
                    (
                        state
                        for open_root, open_sheets, state in open_states
                        if sheets == open_sheets and abs(root - open_root) <= 1.0e-5
                    ),
                    None,
                ),
            )
        source, receivers = _orca_elastic_normalized_mode_functions(
            environment,
            frequency,
            root,
            maximum_step=maximum_step,
            compressional_sheet=sheets[0],
            shear_sheet=sheets[1],
            _continuation_state=continuation_state,
        )
        source_modes[mode_index] = source
        receiver_modes[:, mode_index] = receivers
    source_density = context.source_density
    return orca_modal_field(
        np.conjugate(roots),
        np.conjugate(source_modes),
        np.conjugate(receiver_modes),
        environment.receiver_ranges_km * 1000.0,
        source_density=source_density,
    )


def _orca_elastic_exit_island_saddle(
    environment: OrcaEnvironment,
    frequency: float,
    seed: _OrcaIslandSaddleSeed,
    *,
    maximum_step: float = 1.0,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
    maximum_magnitude_step: float = 0.05,
    tolerance: float = 1.0e-8,
    maximum_iterations: int = 16,
) -> tuple[complex, complex, _OrcaElasticPekerisState]:
    """Cross a seeded island saddle and reconnect to a unity contour.

    This is the local ``traj_sdp`` exit after ``sdp_find`` has chosen a
    contour point.  A complex Newton iteration brings the logarithmic
    reflection derivative to zero, then takes the native outward side of the
    saddle (from the island seed toward that saddle) and uses the existing
    constant-phase repair to reach ``|R1*R2|=1``.  The caller still decides
    which recovered contour is the main branch.
    """

    if maximum_magnitude_step <= 0.0:
        raise ValueError("ORCA island saddle exit needs a positive magnitude step")
    if tolerance <= 0.0:
        raise ValueError("ORCA island saddle exit needs a positive tolerance")
    if maximum_iterations <= 0:
        raise ValueError("ORCA island saddle exit needs positive iterations")

    def logarithm(point: complex) -> complex:
        product = _orca_elastic_reflection_product(
            environment,
            frequency,
            point,
            maximum_step=maximum_step,
            compressional_sheet=compressional_sheet,
            shear_sheet=shear_sheet,
        )
        if abs(product) < 1.0e-20:
            raise ValueError("ORCA island saddle exit crosses a zero reflection")
        return complex(np.log(product))

    derivative_step = 1.0e-7

    def derivative(point: complex) -> complex:
        return (logarithm(point + derivative_step) - logarithm(point - derivative_step)) / (
            2.0 * derivative_step
        )

    saddle = complex(seed.point)
    for _ in range(maximum_iterations):
        first = derivative(saddle)
        if abs(first) <= tolerance:
            break
        second = (derivative(saddle + derivative_step) - derivative(saddle - derivative_step)) / (
            2.0 * derivative_step
        )
        if abs(second) < 1.0e-14:
            raise RuntimeError("ORCA island saddle exit has a singular curvature")
        updated = saddle - first / second
        if not np.isfinite(updated.real) or not np.isfinite(updated.imag):
            raise RuntimeError("ORCA island saddle exit left the finite k plane")
        if abs(updated - saddle) <= tolerance:
            saddle = updated
            break
        saddle = updated
    if abs(derivative(saddle)) > 100.0 * tolerance:
        raise RuntimeError("ORCA island saddle exit did not reach a saddle")

    outward = saddle - seed.point
    if abs(outward) <= tolerance:
        outward = seed.radial_direction
    if abs(outward) <= tolerance:
        raise RuntimeError("ORCA island saddle exit has no outward direction")
    # ``traj_sdp`` first steps beyond the stationary point before invoking
    # its constant-phase repair.  A finite step avoids the singular Newton
    # geometry exactly at dlog(R1R2)/dk = 0.
    crossing = max(1.0e-4, 0.02 * abs(outward))
    start = saddle + crossing * outward / abs(outward)
    start_log = logarithm(start)
    points, logs, state = _orca_elastic_follow_reflection_phase_continued(
        environment,
        frequency,
        start,
        -float(start_log.real),
        maximum_step=maximum_step,
        compressional_sheet=compressional_sheet,
        shear_sheet=shear_sheet,
        maximum_magnitude_step=maximum_magnitude_step,
        tolerance=tolerance,
        maximum_iterations=maximum_iterations,
    )
    point = complex(points[-1])
    log_value = complex(logs[-1])
    if abs(log_value.real) > 100.0 * tolerance:
        raise RuntimeError("ORCA island saddle exit did not reach unity")
    return point, log_value, state


def _orca_elastic_contour_guided_modes(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_modes: int = 5,
    maximum_step: float = 1.0,
    maximum_phase_step: float = 0.05,
    tolerance: float = 1.0e-8,
    maximum_iterations: int = 32,
    _native_bottom: bool = False,
    _native_full: bool = False,
    _with_states: bool = False,
    _reference_depth: float | None = None,
) -> (
    tuple[tuple[complex, tuple[int, int]], ...]
    | tuple[tuple[complex, tuple[int, int], _OrcaElasticPekerisState], ...]
):
    """Find low-loss elastic modes from ORCA's reference-wave contour.

    The controller mirrors the initial ``mode_branch``/``eig_find0`` pattern:
    start immediately below the fluid sound-speed reference, project to
    ``|R1*R2| == 1``, then advance to successive integral phase turns while
    preserving accepted P/S sheet state.  It deliberately stops before the
    native contour's branch/island repair machinery needed for leaky modes.
    """

    if maximum_modes <= 0:
        raise ValueError("ORCA contour search needs a positive mode limit")
    if maximum_phase_step <= 0.0:
        raise ValueError("ORCA contour search needs a positive phase step")
    context = _orca_elastic_modal_context(
        environment,
        frequency,
        maximum_step=maximum_step,
        reference_depth=_reference_depth,
    )
    top_depth = float(context.acoustic[0].top_depth)
    finite_depth = context.elastic_interface - top_depth
    if finite_depth <= 0.0:
        raise ValueError("ORCA contour search requires a finite fluid guide")
    reference = _complex_acoustic_wavenumber(
        frequency, context.reference_speed, context.reference_attenuation
    )
    spacing = np.pi / (1000.0 * finite_depth)
    start = complex(
        reference.real - spacing,
        -abs(reference.imag) - max(1.0e-7, 1.0e-3 * spacing),
    )
    # The paired native product is represented in Pysaga's lower half plane.
    # Its contour orientation is therefore the conjugate of ORCA's stored
    # upper-plane trajectory: the first reference segment proceeds to the
    # next negative 2π representative, not toward phase zero on the wrong
    # side of the Pekeris point.  The historical impedance controller keeps
    # its established orientation unchanged.
    contour_orientation = -1 if _native_full else 1
    point, log_value, state = _orca_elastic_project_to_unity_contour(
        environment,
        frequency,
        start,
        maximum_step=maximum_step,
        maximum_magnitude_step=maximum_phase_step,
        tolerance=tolerance,
        maximum_iterations=maximum_iterations,
        _native_bottom=_native_bottom,
        _native_full=_native_full,
        contour_orientation=contour_orientation,
        _context=context,
    )
    modes: list[tuple[complex, tuple[int, int], _OrcaElasticPekerisState]] = []
    phase_advance = _orca_contour_phase_advance(
        complex(log_value.real, np.angle(np.exp(1j * log_value.imag))),
        contour_orientation,
        0,
    )
    for _ in range(maximum_modes):
        try:
            points, logs, state = _orca_elastic_follow_reflection_magnitude_continued(
                environment,
                frequency,
                point,
                phase_advance,
                maximum_step=maximum_step,
                maximum_phase_step=maximum_phase_step,
                tolerance=tolerance,
                maximum_iterations=maximum_iterations,
                _initial_state=state,
                _native_bottom=_native_bottom,
                _native_full=_native_full,
                contour_orientation=contour_orientation,
                _context=context,
            )
        except RuntimeError:
            # ``mode_branch`` retains the modes found on a contour when the
            # next phase turn terminates.  The explicitly native controllers
            # model that branch-level completion; the generic controller
            # keeps its strict diagnostic contract.
            if _native_bottom or _native_full:
                break
            raise
        point = complex(points[-1])
        log_value = complex(logs[-1])
        if abs(log_value.real) > 100.0 * tolerance or abs(
            np.exp(1j * log_value.imag) - 1.0
        ) > 100.0 * tolerance:
            raise RuntimeError("ORCA contour search did not reach an eigenphase")
        modes.append(
            (
                point,
                (state.compressional.sign, state.shear.sign),
                state,
            )
        )
        # ``dph_calc`` receives the principal log phase returned by a fresh
        # ``r1r2_calc`` at every eigenvalue, rather than the unwrapped phase
        # retained by this one numerical step.
        phase_advance = _orca_contour_phase_advance(
            0.0j, contour_orientation, 1
        )
    return (
        tuple(modes)
        if _with_states
        else tuple((root, sheets) for root, sheets, _ in modes)
    )


def _orca_sheeted_elastic_halfspace_impedance(
    layer: OasesLayer,
    frequency: float,
    horizontal: npt.NDArray[np.complex128],
    *,
    compressional_sheet: int,
    shear_sheet: int,
) -> npt.NDArray[np.complex128]:
    """Evaluate one P/S sheet of a final elastic half-space impedance."""

    if compressional_sheet not in {-1, 1} or shear_sheet not in {-1, 1}:
        raise ValueError("ORCA Pekeris sheet signs must be -1 or 1")
    compressional = _complex_acoustic_wavenumber(
        frequency, layer.compressional_speed, layer.compressional_attenuation
    )
    shear = _complex_acoustic_wavenumber(
        frequency, layer.shear_speed, layer.shear_attenuation
    )
    vertical_p = compressional_sheet * _oas_downward_vertical(
        compressional**2, horizontal
    )
    vertical_s = shear_sheet * _oas_downward_vertical(shear**2, horizontal)
    return _orca_elastic_halfspace_impedance_from_verticals(
        layer, frequency, horizontal, vertical_p, vertical_s
    )


def orca_contour_roots(
    characteristic: Callable[[complex], complex],
    center: complex,
    half_width: float,
    half_height: float,
    *,
    samples_per_edge: int = 64,
    tolerance: float = 1.0e-10,
    maximum_iterations: int = 32,
) -> npt.NDArray[np.complex128]:
    """Locate roots of an analytic characteristic inside a rectangle.

    This small generic utility is useful for simple, pole-free test
    characteristics.  It is not ORCA90's elastic complex-root algorithm:
    that algorithm follows a stateful ``log(R1*R2)`` contour and the elastic
    Wronskian is meromorphic, so its argument winding is not a zero count.
    The model-specific branch follower therefore remains separate.
    """

    if half_width <= 0.0 or half_height <= 0.0:
        raise ValueError("ORCA contour half-width and half-height must be positive")
    if samples_per_edge < 4:
        raise ValueError("ORCA contour requires at least four samples per edge")
    x0 = center.real - half_width
    x1 = center.real + half_width
    y0 = center.imag - half_height
    y1 = center.imag + half_height
    edge = np.linspace(0.0, 1.0, samples_per_edge, endpoint=False)
    contour = np.concatenate(
        (
            x0 + (x1 - x0) * edge + 1j * y0,
            x1 + 1j * (y0 + (y1 - y0) * edge),
            x1 - (x1 - x0) * edge + 1j * y1,
            x0 + 1j * (y1 - (y1 - y0) * edge),
        )
    )
    values = np.asarray([characteristic(point) for point in contour])
    if np.any(~np.isfinite(values.real)) or np.any(~np.isfinite(values.imag)):
        raise ValueError("ORCA characteristic is not finite on the contour")
    if np.any(np.abs(values) < tolerance):
        raise ValueError("ORCA contour passes through a characteristic root")
    winding = int(
        np.rint(
            np.sum(np.angle(np.roll(values, -1) / values)) / (2.0 * np.pi)
        )
    )
    if winding <= 0:
        return np.empty(0, dtype=np.complex128)

    roots: list[complex] = []
    grid = max(3, int(np.ceil(np.sqrt(winding))) + 2)
    scale = max(half_width, half_height, 1.0)
    derivative_step = np.sqrt(np.finfo(float).eps) * scale
    for real in np.linspace(x0, x1, grid + 2)[1:-1]:
        for imaginary in np.linspace(y0, y1, grid + 2)[1:-1]:
            point = complex(real, imaginary)
            for _ in range(maximum_iterations):
                value = complex(characteristic(point))
                derivative = (
                    complex(characteristic(point + derivative_step))
                    - complex(characteristic(point - derivative_step))
                ) / (2.0 * derivative_step)
                if abs(derivative) < tolerance:
                    break
                updated = point - value / derivative
                if abs(updated - point) < tolerance:
                    point = updated
                    break
                point = updated
            residual = abs(complex(characteristic(point)))
            inside = x0 - tolerance <= point.real <= x1 + tolerance and y0 - tolerance <= point.imag <= y1 + tolerance
            if residual <= tolerance * 100.0 and inside and all(
                abs(point - existing) > tolerance * 100.0 for existing in roots
            ):
                roots.append(point)
    if len(roots) != winding:
        raise RuntimeError(
            f"ORCA contour encloses {winding} roots but refined {len(roots)}"
        )
    return np.asarray(sorted(roots, key=lambda value: (value.real, value.imag)), dtype=np.complex128)


@dataclass(frozen=True)
class OrcaOptions:
    source: str
    vertical_array: bool
    horizontal_array: bool
    tilted_array: bool
    complex_roots: bool
    positive_gradients_only: bool
    elastic_guided_only: bool = False
    elastic_full_spectrum: bool = False


def parse_orca_options(text: str) -> OrcaOptions:
    source = text.split("!", 1)[0].strip()
    vertical = "V" in source
    horizontal = "H" in source
    if vertical == horizontal:
        raise LegacyInputError(
            "ORCA options require exactly one of V or H array geometry"
        )
    return OrcaOptions(
        source=source,
        vertical_array=vertical,
        horizontal_array=horizontal,
        tilted_array="t" in source,
        complex_roots="C" in source,
        positive_gradients_only="p" in source,
    )


@dataclass
class OrcaBottomLayer:
    thickness: float
    compressional_speed: npt.NDArray[np.float64]
    shear_speed: npt.NDArray[np.float64]
    density: npt.NDArray[np.float64]
    compressional_attenuation: npt.NDArray[np.float64]
    shear_attenuation: npt.NDArray[np.float64]


@dataclass
class OrcaHalfspace:
    compressional_speed: float
    shear_speed: float
    density: float
    compressional_attenuation: float
    shear_attenuation: float


@dataclass
class OrcaEnvironment:
    options: OrcaOptions
    frequencies: npt.NDArray[np.float64]
    water_depths: npt.NDArray[np.float64]
    water_speeds: npt.NDArray[np.float64]
    bottom_layers: list[OrcaBottomLayer]
    halfspace: OrcaHalfspace
    source_depth: float
    receiver_depths: npt.NDArray[np.float64]
    receiver_ranges_km: npt.NDArray[np.float64]
    array_tilt_degrees: float
    error_variance: float | None = None
    eof_coefficients: npt.NDArray[np.float64] | None = None
    eof_basis: EofBasis | None = None

    def with_eof_basis(
        self, basis: EofBasis, amplitudes: npt.ArrayLike | None = None
    ) -> "OrcaEnvironment":
        updated = deepcopy(self)
        values = (
            basis.starting_amplitudes
            if amplitudes is None
            else np.asarray(amplitudes, dtype=np.float64)
        )
        if values.shape != (basis.mode_count,):
            raise ValueError("ORCA EOF amplitude count does not match the basis")
        updated.eof_basis = basis
        updated.eof_coefficients = values.copy()
        updated._apply_eof()
        return updated

    def _assign_physical(
        self,
        physical: int,
        layer_index: int,
        third_index: int | None,
        value: float,
    ) -> None:
        layer = layer_index - 1
        endpoint = 0 if third_index is None else third_index
        if physical == 1:
            self.water_depths[-1] = value
        elif physical in {2, 3, 4, 5, 6}:
            if not 0 <= layer < len(self.bottom_layers) + 1:
                raise IndexError("ORCA bottom layer index is outside the model")
            if layer == len(self.bottom_layers):
                target = self.halfspace
                attributes = {
                    2: "compressional_speed",
                    3: "shear_speed",
                    4: "compressional_attenuation",
                    5: "shear_attenuation",
                    6: "density",
                }
                setattr(target, attributes[physical], value)
            else:
                target = self.bottom_layers[layer]
                arrays = {
                    2: target.compressional_speed,
                    3: target.shear_speed,
                    4: target.compressional_attenuation,
                    5: target.shear_attenuation,
                    6: target.density,
                }
                selected = arrays[physical]
                if endpoint == 0:
                    selected[:] = value
                elif endpoint in {1, 2}:
                    selected[endpoint - 1] = value
                else:
                    raise IndexError(
                        "ORCA layer endpoint must be 0, 1, or 2"
                    )
        elif physical == 7:
            self.bottom_layers[layer].thickness = value
        elif physical == 8:
            self.source_depth = value
        elif physical == 9:
            delta = value - self.receiver_ranges_km[0]
            if self.options.horizontal_array:
                self.receiver_ranges_km += delta
            else:
                self.receiver_ranges_km[0] = value
        elif physical == 15:
            self.receiver_depths[0] = value
        elif physical == 19:
            self.array_tilt_degrees = value
        elif physical == 20:
            if not 0 <= layer < self.water_speeds.size:
                raise IndexError("ORCA water SSP index is outside the model")
            self.water_speeds[layer] = value
        elif physical == 29:
            self.error_variance = value
        else:
            raise ValueError(f"unsupported ORCA physical parameter {physical}")

    def _apply_eof(self) -> None:
        if self.eof_basis is None or self.eof_coefficients is None:
            return
        generated = self.eof_basis.evaluate(self.eof_coefficients)
        for target, value in zip(self.eof_basis.targets, generated):
            self._assign_physical(
                target.physical_index,
                target.layer_index,
                target.third_index,
                float(value),
            )

    def with_parameters(
        self, space: ParameterSpace, values: Sequence[float]
    ) -> "OrcaEnvironment":
        if len(values) != len(space.parameters):
            raise ValueError("parameter vector has the wrong length")
        updated = deepcopy(self)
        for spec, raw_value in zip(space.parameters, values):
            value = float(raw_value)
            if spec.physical_index == 11:
                coefficient = spec.layer_index - 1
                if (
                    updated.eof_coefficients is None
                    or not 0 <= coefficient < updated.eof_coefficients.size
                ):
                    raise IndexError("ORCA EOF coefficient is outside the model")
                updated.eof_coefficients[coefficient] = value
            else:
                updated._assign_physical(
                    spec.physical_index,
                    spec.layer_index,
                    spec.third_index,
                    value,
                )
        updated._apply_eof()
        return updated


def write_orca_kraken_environment(
    environment: OrcaEnvironment,
    output_root: str | Path,
    *,
    title: str = "ORCA export",
    frequency: float | None = None,
    mesh_factor: int = 20,
    phase_speed_minimum: float | None = None,
    phase_speed_maximum: float | None = None,
) -> tuple[Path, Path]:
    """Write the ORCA ``krak_out.f`` Kraken ``.env``/``.flp`` products.

    The SAGA routine serializes the current, already parameterized ORCA
    environment.  This exporter keeps that useful data contract independent
    of Fortran units: ``output_root`` becomes ``*_kr.env`` and ``*_kr.flp``.
    It follows the source's layer ordering, mesh rule, attenuation conversion
    and range/depth records.  ORCA's source-only mode search may refine the
    phase-speed limits, so callers can pass those limits explicitly; otherwise
    conservative limits are derived from the exported material speeds.
    """

    root = Path(output_root).expanduser()
    if not title.strip():
        raise ValueError("Kraken export title must not be empty")
    if environment.frequencies.size < 1:
        raise ValueError("ORCA Kraken export requires at least one frequency")
    selected_frequency = (
        float(environment.frequencies[0])
        if frequency is None
        else float(frequency)
    )
    if selected_frequency == 0.0:
        selected_frequency = 50.0
    if selected_frequency < 0.0:
        raise ValueError("Kraken export frequency must be non-negative")
    if mesh_factor < 1:
        raise ValueError("Kraken mesh_factor must be positive")

    env_path = root.with_name(f"{root.name}_kr.env")
    flp_path = root.with_name(f"{root.name}_kr.flp")
    env_path.parent.mkdir(parents=True, exist_ok=True)

    water_depths = np.asarray(environment.water_depths, dtype=np.float64)
    water_speeds = np.asarray(environment.water_speeds, dtype=np.float64)
    if water_depths.size < 2 or water_speeds.shape != water_depths.shape:
        raise ValueError("ORCA Kraken export requires a valid water SSP")
    if np.any(np.diff(water_depths) < 0.0):
        raise ValueError("ORCA Kraken export requires increasing water depths")

    material_speeds = [*water_speeds.tolist(), environment.halfspace.compressional_speed]
    for layer in environment.bottom_layers:
        if layer.thickness < 0.0:
            raise ValueError("ORCA Kraken export does not support negative layer thickness")
        material_speeds.extend(layer.compressional_speed.tolist())
        material_speeds.extend(
            value for value in layer.shear_speed.tolist() if value > 0.0
        )
    if environment.halfspace.shear_speed > 0.0:
        material_speeds.append(environment.halfspace.shear_speed)
    if any(value <= 0.0 for value in material_speeds):
        raise ValueError("ORCA Kraken export requires positive compressional speeds")

    cphlo = (
        min(material_speeds)
        if phase_speed_minimum is None
        else float(phase_speed_minimum)
    )
    cphhigh = (
        max(material_speeds) + 10.0
        if phase_speed_maximum is None
        else float(phase_speed_maximum)
    )
    if cphlo <= 0.0 or cphhigh <= cphlo:
        raise ValueError("Kraken phase-speed limits must satisfy 0 < minimum < maximum")

    def mesh(thickness: float, cp: float, cs: float) -> int:
        wavelength_speed = min(
            value for value in (cp, cs) if value > 0.0
        )
        return max(1, int(np.floor(mesh_factor * thickness * selected_frequency / wavelength_speed + 0.5)))

    def material_line(
        depth: float,
        cp: float,
        cs: float,
        density: float,
        attenuation_p: float,
        attenuation_s: float,
    ) -> str:
        # ``krak_wr`` writes the native ORCA attenuation convention after
        # scaling from dB/wavelength to Kraken's dB/m convention.  ORCA keeps
        # its historical sign; do not silently replace it with ``abs`` here.
        alpha_p = 0.001 * cp * attenuation_p
        alpha_s = 0.001 * cs * attenuation_s
        return (
            f"{depth:8.2f}  {cp:7.2f}  {cs:7.2f}  {density:7.3f}"
            f"  {alpha_p:8.4f}  {alpha_s:8.4f}\n"
        )

    total_depth = float(water_depths[-1])
    medium_count = 1 + sum(layer.thickness > 0.0 for layer in environment.bottom_layers)
    lines = [
        f" ' {title.strip()} ' \n",
        f"{selected_frequency:9.2f}    ! FREQUENCY\n",
        f"{medium_count:9d}    ! NMEDIA\n",
        " 'NVW'       ! OPTIONS\n",
        f"{mesh(float(water_depths[-1] - water_depths[0]), float(np.min(water_speeds)), 0.0):5d}"
        f"  {0.0:5.2f}{total_depth:8.2f}    ! NMESH,SIGMA,LAST DEPTH\n",
    ]
    lines.append(
        material_line(float(water_depths[0]), float(water_speeds[0]), 0.0, 1.0, 0.0, 0.0)
    )
    for depth, speed in zip(water_depths[1:], water_speeds[1:]):
        lines.append(material_line(float(depth), float(speed), 0.0, 1.0, 0.0, 0.0))

    for layer in environment.bottom_layers:
        if layer.thickness == 0.0:
            continue
        next_depth = total_depth + float(layer.thickness)
        lines.append(
            f"{mesh(float(layer.thickness), float(np.min(layer.compressional_speed)), float(np.min(layer.shear_speed))):5d}"
            f"  {0.0:5.2f}{next_depth:8.2f}    ! NMESH,SIGMA,LAST DEPTH\n"
        )
        lines.append(
            material_line(
                total_depth,
                float(layer.compressional_speed[0]),
                float(layer.shear_speed[0]),
                float(layer.density[0]),
                float(layer.compressional_attenuation[0]),
                float(layer.shear_attenuation[0]),
            )
        )
        total_depth = next_depth
        lines.append(
            material_line(
                total_depth,
                float(layer.compressional_speed[1]),
                float(layer.shear_speed[1]),
                float(layer.density[1]),
                float(layer.compressional_attenuation[1]),
                float(layer.shear_attenuation[1]),
            )
        )

    lines.append(" 'A' 0.0    ! ACOUSTIC H-SPACE, NO ROUGHNESS\n")
    lines.append(
        material_line(
            total_depth,
            float(environment.halfspace.compressional_speed),
            float(environment.halfspace.shear_speed),
            float(environment.halfspace.density),
            float(environment.halfspace.compressional_attenuation),
            float(environment.halfspace.shear_attenuation),
        )
    )
    maximum_range = float(np.max(environment.receiver_ranges_km) * 1000.0)
    lines.extend(
        [
            f"{cphlo:9.2f}  {cphhigh:13.6g}    ! CPHMIN,CPHMAX\n",
            f"{maximum_range:7.1f}     ! RMAX (NZS,ZS; NZR,ZREC ON NEXT 2 LINES:)\n",
            f"{1:4d}  {environment.source_depth:8.2f}\n",
            f"{environment.receiver_depths.size:4d}  "
            + "  ".join(f"{value:8.2f}" for value in environment.receiver_depths)
            + "\n",
        ]
    )
    env_path.write_text("".join(lines), encoding="utf-8")

    ranges = np.asarray(environment.receiver_ranges_km, dtype=np.float64)
    flp_lines = [
        "/,              !TITLE\n",
        " 'RA'           ! OPT 'X/R' 'C/A'\n",
        "9999            ! M (number of modes to include)\n",
        "1  0.0          ! NPROF  RPROF(1:NPROF) (km)\n",
        f"{ranges.size:4d} " + " ".join(f"{value:8.3f}" for value in ranges) + "\n",
        f"{1:4d}  {environment.source_depth:8.2f}\n",
        f"{environment.receiver_depths.size:4d}  "
        + "  ".join(f"{value:8.2f}" for value in environment.receiver_depths)
        + "\n",
        f"{environment.receiver_depths.size:4d}  "
        + "  ".join("0" for _ in environment.receiver_depths)
        + "\n",
    ]
    flp_path.write_text("".join(flp_lines), encoding="utf-8")
    return env_path, flp_path


@dataclass(frozen=True)
class ParsedOrca:
    environment: OrcaEnvironment
    next_record: int


def _values(
    records: Sequence[str], cursor: int, label: str, minimum: int = 1
) -> tuple[list[float], int]:
    if cursor >= len(records):
        raise LegacyInputError(f"ORCA input ended before {label}")
    values = numeric_fields(records[cursor])
    if len(values) < minimum:
        raise LegacyInputError(f"ORCA {label} requires {minimum} values")
    return values, cursor + 1


def _consume(
    records: Sequence[str], cursor: int, count: int, label: str
) -> tuple[npt.NDArray[np.float64], int]:
    collected: list[float] = []
    while len(collected) < count:
        values, cursor = _values(records, cursor, label)
        collected.extend(values)
    return np.asarray(collected[:count], dtype=np.float64), cursor


def parse_orca_records(
    records: Sequence[str], common_options: LegacyOptions
) -> ParsedOrca:
    """Parse the ORCA section through its range block."""

    if not records:
        raise LegacyInputError("ORCA model section is empty")
    cursor = 0
    options = parse_orca_options(records[cursor])
    cursor += 1
    values, cursor = _values(records, cursor, "frequency count")
    signed_frequency_count = int(values[0])
    frequency_count = abs(signed_frequency_count)
    if signed_frequency_count > 0:
        frequencies, cursor = _consume(
            records, cursor, frequency_count, "frequencies"
        )
    else:
        values, cursor = _values(records, cursor, "frequency grid", 3)
        step, first, _ = values[:3]
        frequencies = first + step * np.arange(
            frequency_count, dtype=np.float64
        )

    values, cursor = _values(records, cursor, "water SSP count")
    water_count = int(values[0])
    if water_count < 2:
        raise LegacyInputError("ORCA requires at least two water SSP points")
    water_depths = np.empty(water_count, dtype=np.float64)
    water_speeds = np.empty(water_count, dtype=np.float64)
    for index in range(water_count):
        values, cursor = _values(records, cursor, "water SSP point", 2)
        water_depths[index], water_speeds[index] = values[:2]

    values, cursor = _values(records, cursor, "bottom layer count")
    bottom_count = int(values[0])
    bottom_layers: list[OrcaBottomLayer] = []
    for _ in range(bottom_count):
        values, cursor = _values(records, cursor, "bottom layer", 11)
        bottom_layers.append(
            OrcaBottomLayer(
                thickness=values[0],
                compressional_speed=np.asarray(values[1:3], dtype=np.float64),
                shear_speed=np.asarray(values[3:5], dtype=np.float64),
                density=np.asarray(values[5:7], dtype=np.float64),
                compressional_attenuation=np.asarray(
                    values[7:9], dtype=np.float64
                ),
                shear_attenuation=np.asarray(values[9:11], dtype=np.float64),
            )
        )
    values, cursor = _values(records, cursor, "lower half-space", 5)
    halfspace = OrcaHalfspace(*values[:5])
    values, cursor = _values(records, cursor, "source depth")
    source_depth = values[0]
    values, cursor = _values(records, cursor, "receiver grid", 3)
    upper_depth, lower_depth = values[:2]
    signed_receiver_count = int(values[2])
    receiver_count = abs(signed_receiver_count)
    array_tilt = (
        values[3] if options.tilted_array and len(values) >= 4 else 0.0
    )
    if signed_receiver_count > 0:
        receiver_depths = np.linspace(
            upper_depth, lower_depth, receiver_count, dtype=np.float64
        )
    else:
        receiver_depths, cursor = _consume(
            records, cursor, receiver_count, "individual receiver depths"
        )

    values, cursor = _values(records, cursor, "range count")
    signed_range_count = int(values[0])
    range_count = abs(signed_range_count)
    if signed_range_count > 0:
        receiver_ranges, cursor = _consume(
            records, cursor, range_count, "receiver ranges"
        )
    else:
        values, cursor = _values(records, cursor, "range bounds", 2)
        receiver_ranges = np.linspace(
            values[0], values[1], range_count, dtype=np.float64
        )
    return ParsedOrca(
        environment=OrcaEnvironment(
            options=options,
            frequencies=np.asarray(frequencies, dtype=np.float64),
            water_depths=water_depths,
            water_speeds=water_speeds,
            bottom_layers=bottom_layers,
            halfspace=halfspace,
            source_depth=source_depth,
            receiver_depths=receiver_depths,
            receiver_ranges_km=receiver_ranges,
            array_tilt_degrees=array_tilt,
        ),
        next_record=cursor,
    )


def _inverse_square_midpoint(first: float, last: float, fraction: float) -> float:
    return float(
        1.0
        / np.sqrt(
            (1.0 - fraction) / first**2 + fraction / last**2
        )
    )


def _orca_local_density(environment: OrcaEnvironment, depth: float) -> float:
    """Return ORCA's linearly interpolated ``rho_sr`` at one depth.

    ``rx_modes.f`` and ``zmx_init.f`` assign the sampled source/receiver
    density from the two endpoint values of its physical layer. This value is
    distinct from the interface-only ``rhorat`` used by ``rp_flay`` and must
    not be borrowed from a midpoint-discretised OAST layer when normalising
    native ORCA modes.
    """

    if not np.isfinite(depth):
        raise ValueError("ORCA source/receiver depth must be finite")
    water_bottom = float(environment.water_depths[-1])
    if depth < 0.0:
        raise ValueError("ORCA source/receiver depth lies above the surface")
    if depth <= water_bottom:
        # ORCA's ocean record has rho=1.0; its water SVP contains speeds
        # only, so there is no independent water-density profile to resolve.
        return 1.0
    top = water_bottom
    for layer in environment.bottom_layers:
        bottom = top + float(layer.thickness)
        if depth <= bottom:
            fraction = (depth - top) / float(layer.thickness)
            return float(
                layer.density[0]
                + fraction * (layer.density[1] - layer.density[0])
            )
        top = bottom
    return float(environment.halfspace.density)


def _orca_attenuation_db_per_wavelength(value: float, speed: float) -> float:
    if value < 0.0:
        return -value
    return value * speed / 1000.0


def orca_modal_field(
    wavenumbers: npt.ArrayLike,
    source_modes: npt.ArrayLike,
    receiver_modes: npt.ArrayLike,
    receiver_ranges: npt.ArrayLike,
    *,
    source_density: float = 1.0,
    receiver_shear_derivatives: npt.ArrayLike | None = None,
    receiver_shear_inverse_wavenumber_squared: npt.ArrayLike | None = None,
) -> npt.NDArray[np.complex128]:
    """Synthesize ORCA pressure from normalized complex modes.

    This is the pressure branch of native ``mode_field.f`` followed by the
    public ``-CONJG`` output convention. For ``abs(k*r)**2 > 25`` it
    uses ORCA's outgoing-Hankel asymptote; shorter arguments use
    ``i*pi*H0(1)(k*r)`` exactly.
    """

    roots = np.asarray(wavenumbers, dtype=np.complex128)
    source = np.asarray(source_modes, dtype=np.complex128)
    receivers = np.asarray(receiver_modes, dtype=np.complex128)
    ranges = np.asarray(receiver_ranges, dtype=np.float64)
    if roots.ndim != 1 or source.shape != roots.shape:
        raise ValueError("ORCA roots and source modes must be one-dimensional")
    if receivers.ndim == 1:
        receivers = receivers[np.newaxis, :]
    if receivers.ndim != 2 or receivers.shape[1] != roots.size:
        raise ValueError("ORCA receiver modes must have shape (depth, mode)")
    if ranges.ndim != 1 or np.any(ranges <= 0.0):
        raise ValueError("ORCA receiver ranges must be positive")
    if source_density <= 0.0:
        raise ValueError("ORCA source density must be positive")

    if (receiver_shear_derivatives is None) != (
        receiver_shear_inverse_wavenumber_squared is None
    ):
        raise ValueError(
            "ORCA solid-receiver synthesis requires both shear-mode arrays"
        )
    if receiver_shear_derivatives is not None:
        shear_derivatives = np.asarray(
            receiver_shear_derivatives, dtype=np.complex128
        )
        inverse_shear_wavenumber_squared = np.asarray(
            receiver_shear_inverse_wavenumber_squared, dtype=np.complex128
        )
        if (
            shear_derivatives.shape != receivers.shape
            or inverse_shear_wavenumber_squared.shape != receivers.shape
        ):
            raise ValueError(
                "ORCA solid-receiver mode arrays must match receiver modes"
            )
        # Native ``mode_field.f`` adds the shear-potential contribution at a
        # receiver inside a solid. ``mode_fun.f`` stores both ``phiz`` and
        # ``dpsiz`` with the local density already included, hence only the
        # source-side density appears in ``excitations`` below.
        receivers = receivers - 2.0 * inverse_shear_wavenumber_squared * (
            roots[np.newaxis, :] ** 2 * receivers
            + 1j * roots[np.newaxis, :] * shear_derivatives
        )

    arguments = roots[:, np.newaxis] * ranges[np.newaxis, :]
    kernels = np.empty(arguments.shape, dtype=np.complex128)
    asymptotic = np.abs(arguments) ** 2 > 25.0
    kernels[asymptotic] = (
        np.sqrt(2.0 * np.pi)
        * np.exp(0.25j * np.pi)
        * np.exp(1j * arguments[asymptotic])
        / np.sqrt(arguments[asymptotic])
    )
    kernels[~asymptotic] = (
        1j * np.pi * hankel1(0, arguments[~asymptotic])
    )
    excitations = (
        receivers
        * source[np.newaxis, :]
        / float(source_density)
    )
    native = np.einsum(
        "dm,mr->dr",
        excitations,
        kernels,
        optimize=True,
    )
    return np.asarray(-np.conjugate(native), dtype=np.complex128)


def orca_to_oast(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_step: float = 1.0,
    _allow_elastic_diagnostic: bool = False,
    _exact_fluid_gradients: bool = False,
) -> OastEnvironment:
    """Map an ORCA environment onto the shared OAST field representation.

    ``_exact_fluid_gradients`` is private support for the elastic modal
    diagnostics.  ORCA's fluid gradients use Airy propagation, whereas the
    public bridge intentionally retains its established midpoint-discretized
    behavior.  The exact representation is valid only for fluid segments
    with constant density and attenuation; elastic layers are preserved as
    P--SV layers in either representation.
    """

    if maximum_step <= 0.0:
        raise ValueError("ORCA discretization step must be positive")
    layers = [OasesLayer(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]

    def append_profile(
        top: float,
        thickness: float,
        compressional_speeds: npt.NDArray[np.float64],
        shear_speeds: npt.NDArray[np.float64],
        densities: npt.NDArray[np.float64],
        compressional_attenuations: npt.NDArray[np.float64],
        shear_attenuations: npt.NDArray[np.float64],
    ) -> None:
        fluid_gradient = (
            _exact_fluid_gradients
            and np.all(shear_speeds == 0.0)
            and not np.isclose(
                compressional_speeds[0], compressional_speeds[1]
            )
            and np.isclose(densities[0], densities[1])
            and np.isclose(
                compressional_attenuations[0],
                compressional_attenuations[1],
            )
        )
        if fluid_gradient:
            upper_speed = float(compressional_speeds[0])
            layers.append(
                OasesLayer(
                    top_depth=top,
                    compressional_speed=upper_speed,
                    # OASES encodes the lower P speed of a fluid-gradient
                    # layer in the normally-unused negative S-speed slot.
                    shear_speed=-float(compressional_speeds[1]),
                    compressional_attenuation=(
                        _orca_attenuation_db_per_wavelength(
                            float(compressional_attenuations[0]), upper_speed
                        )
                    ),
                    shear_attenuation=0.0,
                    density=float(densities[0]),
                )
            )
            return
        count = max(1, int(np.ceil(thickness / maximum_step)))
        for index in range(count):
            fraction = (index + 0.5) / count
            compressional_speed = _inverse_square_midpoint(
                float(compressional_speeds[0]),
                float(compressional_speeds[1]),
                fraction,
            )
            if np.all(shear_speeds > 0.0):
                shear_speed = _inverse_square_midpoint(
                    float(shear_speeds[0]),
                    float(shear_speeds[1]),
                    fraction,
                )
            elif np.all(shear_speeds == 0.0):
                shear_speed = 0.0
            else:
                shear_speed = float(
                    shear_speeds[0]
                    + fraction * (shear_speeds[1] - shear_speeds[0])
                )
            density = float(
                densities[0] + fraction * (densities[1] - densities[0])
            )
            compressional_attenuation = float(
                compressional_attenuations[0]
                + fraction
                * (
                    compressional_attenuations[1]
                    - compressional_attenuations[0]
                )
            )
            shear_attenuation = float(
                shear_attenuations[0]
                + fraction
                * (shear_attenuations[1] - shear_attenuations[0])
            )
            layers.append(
                OasesLayer(
                    top_depth=top + index * thickness / count,
                    compressional_speed=compressional_speed,
                    shear_speed=shear_speed,
                    compressional_attenuation=(
                        _orca_attenuation_db_per_wavelength(
                            compressional_attenuation,
                            compressional_speed,
                        )
                    ),
                    shear_attenuation=(
                        _orca_attenuation_db_per_wavelength(
                            shear_attenuation,
                            shear_speed,
                        )
                        if shear_speed > 0.0
                        else 0.0
                    ),
                    density=density,
                )
            )

    for index in range(environment.water_depths.size - 1):
        top = float(environment.water_depths[index])
        bottom = float(environment.water_depths[index + 1])
        append_profile(
            top,
            bottom - top,
            environment.water_speeds[index : index + 2],
            np.zeros(2, dtype=np.float64),
            np.ones(2, dtype=np.float64),
            np.full(2, 1.0e-30, dtype=np.float64),
            np.zeros(2, dtype=np.float64),
        )
    depth = float(environment.water_depths[-1])
    for layer in environment.bottom_layers:
        append_profile(
            depth,
            layer.thickness,
            layer.compressional_speed,
            layer.shear_speed,
            layer.density,
            layer.compressional_attenuation,
            layer.shear_attenuation,
        )
        depth += layer.thickness
    halfspace = environment.halfspace
    layers.append(
        OasesLayer(
            top_depth=depth,
            compressional_speed=halfspace.compressional_speed,
            shear_speed=halfspace.shear_speed,
            compressional_attenuation=_orca_attenuation_db_per_wavelength(
                halfspace.compressional_attenuation,
                halfspace.compressional_speed,
            ),
            shear_attenuation=(
                _orca_attenuation_db_per_wavelength(
                    halfspace.shear_attenuation,
                    halfspace.shear_speed,
                )
                if halfspace.shear_speed > 0.0
                else 0.0
            ),
            density=halfspace.density,
        )
    )
    ranges = environment.receiver_ranges_km * 1000.0
    if (
        environment.options.vertical_array
        and environment.options.tilted_array
        and environment.receiver_depths.size > 1
    ):
        length = environment.receiver_depths[-1] - environment.receiver_depths[0]
        offsets = (
            np.sin(np.deg2rad(environment.array_tilt_degrees))
            * length
            * np.arange(environment.receiver_depths.size)
            / (environment.receiver_depths.size - 1)
        )
        # OAST's scalar state has a common range grid. Tilt is applied after
        # synthesis by OrcaForwardModel, one receiver at a time.
        if np.any(offsets != 0.0):
            ranges = ranges.copy()
    minimum_speed = min(
        layer.compressional_speed
        for layer in layers[1:]
        if layer.compressional_speed > 0.0
    )
    return OastEnvironment(
        model_options="N I T J",
        frequencies=np.asarray([frequency], dtype=np.float64),
        layers=layers,
        source_depth=environment.source_depth,
        receiver_depths=environment.receiver_depths.copy(),
        array_tilt=0.0,
        minimum_phase_speed=0.8 * minimum_speed,
        maximum_phase_speed=1.0e8,
        integration_controls=np.asarray([-1, 1, 1], dtype=np.int64),
        receiver_ranges=ranges,
    )


def _orca_elastic_modal_states(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_step: float = 1.0,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
) -> tuple[
    Callable[[complex], complex],
    Callable[[complex, float, bool], complex],
    float,
    float,
]:
    """Build internal P--SV modal state functions for ORCA diagnostics.

    The fluid/elastic boundary condition is identical to the shared P--SV
    state problem.  This private helper captures the modal characteristic for
    diagnostic root and residue calculations; public field synthesis selects
    the appropriate modal or Green-function path automatically.
    """

    context = _orca_elastic_modal_context(
        environment, frequency, maximum_step=maximum_step
    )

    def substrate_impedance(
        horizontal: npt.NDArray[np.complex128],
    ) -> npt.NDArray[np.complex128]:
        return _orca_sheeted_elastic_halfspace_impedance(
            context.elastic_layer,
            frequency,
            horizontal,
            compressional_sheet=compressional_sheet,
            shear_sheet=shear_sheet,
        )

    def states(
        horizontal: complex,
        depth: float,
        from_surface: bool,
    ) -> complex:
        values = np.asarray([horizontal], dtype=np.complex128)
        alphas = [
            np.sqrt(
                values**2 - _oast_acoustic_wavenumber(layer, frequency) ** 2
            )
            for layer in context.acoustic
        ]
        impedance = substrate_impedance(values)
        bottom_flux = 1j * context.angular_frequency / impedance
        state_from_surface = _oast_state_from_surface(
            context.acoustic,
            alphas,
            values,
            frequency,
            depth,
            context.top_layer,
            None,
        )
        state_from_bottom = _oast_state_from_bottom(
            context.acoustic,
            alphas,
            values,
            frequency,
            depth,
            context.top_layer,
            None,
            bottom_flux,
        )
        return complex(
            (state_from_surface if from_surface else state_from_bottom)[0][0]
        )

    def characteristic(horizontal: complex) -> complex:
        values = np.asarray([horizontal], dtype=np.complex128)
        alphas = [
            np.sqrt(
                values**2 - _oast_acoustic_wavenumber(layer, frequency) ** 2
            )
            for layer in context.acoustic
        ]
        impedance = substrate_impedance(values)
        bottom_flux = 1j * context.angular_frequency / impedance
        source_upper = _oast_state_from_surface(
            context.acoustic,
            alphas,
            values,
            frequency,
            context.adapted.source_depth,
            context.top_layer,
            None,
        )
        source_lower = _oast_state_from_bottom(
            context.acoustic,
            alphas,
            values,
            frequency,
            context.adapted.source_depth,
            context.top_layer,
            None,
            bottom_flux,
        )
        return complex(
            source_upper[0][0] * source_lower[1][0]
            - source_upper[1][0] * source_lower[0][0]
        )

    return (
        characteristic,
        states,
        context.source_density,
        context.elastic_interface,
    )


def _orca_elastic_wronskian(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_step: float = 1.0,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
) -> Callable[[complex], complex]:
    """Return one internal P--SV sheet characteristic for diagnostics."""

    characteristic, _, _, _ = _orca_elastic_modal_states(
        environment,
        frequency,
        maximum_step=maximum_step,
        compressional_sheet=compressional_sheet,
        shear_sheet=shear_sheet,
    )
    return characteristic


def _orca_elastic_refine_complex_seed(
    environment: OrcaEnvironment,
    frequency: float,
    seed: complex,
    *,
    maximum_step: float = 1.0,
    iterations: int = 12,
    tolerance: float = 1.0e-8,
) -> tuple[complex, tuple[int, int]]:
    """Refine one exported elastic ORCA root on its closest P/S sheet.

    This diagnostic helper tries the four static P/S sheets and keeps the
    converged root closest to the supplied seed.  It makes native exported
    roots independently reproducible without encoding their sheet sequence
    in a regression.  It is deliberately *not* a replacement for ORCA90's
    stateful contour follower: callers must already have a seed inside the
    intended continuation basin.
    """

    if iterations <= 0:
        raise ValueError("ORCA elastic root refinement needs positive iterations")
    if tolerance <= 0.0:
        raise ValueError("ORCA elastic root refinement needs a positive tolerance")
    best: tuple[float, complex, tuple[int, int]] | None = None
    for compressional_sheet in (-1, 1):
        for shear_sheet in (-1, 1):
            characteristic = _orca_elastic_wronskian(
                environment,
                frequency,
                maximum_step=maximum_step,
                compressional_sheet=compressional_sheet,
                shear_sheet=shear_sheet,
            )
            root = complex(seed)
            for _ in range(iterations):
                derivative_step = 1.0e-7
                derivative = (
                    characteristic(root + derivative_step)
                    - characteristic(root - derivative_step)
                ) / (2.0 * derivative_step)
                if abs(derivative) < 1.0e-14:
                    break
                root -= characteristic(root) / derivative
            residual = abs(characteristic(root))
            if (
                not np.isfinite(root.real)
                or not np.isfinite(root.imag)
                or residual > tolerance
            ):
                continue
            # A sheet may converge perfectly to a different nearby mode.
            # The native contour supplies the basin; preserving that basin is
            # therefore the meaningful selection criterion here.
            candidate = (
                abs(root - seed) + residual,
                root,
                (compressional_sheet, shear_sheet),
            )
            if best is None or candidate[0] < best[0]:
                best = candidate
    if best is None:
        raise ValueError("ORCA elastic root seed did not converge on any P/S sheet")
    return best[1], best[2]


def _orca_elastic_refine_native_complex_seed(
    environment: OrcaEnvironment,
    frequency: float,
    seed: complex,
    *,
    maximum_step: float = 1.0,
    iterations: int = 18,
    tolerance: float = 1.0e-8,
) -> tuple[complex, tuple[int, int]]:
    """Refine a contour candidate against native two-sided ``R1*R2``.

    The static impedance Wronskian is not the equation that generated a
    Pekeris-cut candidate.  Solving the paired native ``rp_calc`` product
    keeps a local candidate in its original recurrence basin; global branch
    admission and fluid-sheet continuity remain the contour controller's
    responsibility.
    """

    if iterations <= 0:
        raise ValueError("ORCA native root refinement needs positive iterations")
    if tolerance <= 0.0:
        raise ValueError("ORCA native root refinement needs a positive tolerance")
    best: tuple[float, complex, tuple[int, int]] | None = None
    for compressional_sheet in (-1, 1):
        for shear_sheet in (-1, 1):
            def characteristic(point: complex) -> complex:
                return _orca_elastic_native_reflection_product(
                    environment,
                    frequency,
                    point,
                    maximum_step=maximum_step,
                    compressional_sheet=compressional_sheet,
                    shear_sheet=shear_sheet,
                ) - 1.0

            root = complex(seed)
            try:
                for _ in range(iterations):
                    derivative_step = 1.0e-7
                    derivative = (
                        characteristic(root + derivative_step)
                        - characteristic(root - derivative_step)
                    ) / (2.0 * derivative_step)
                    if abs(derivative) < 1.0e-14:
                        break
                    root -= characteristic(root) / derivative
                residual = abs(characteristic(root))
            except (FloatingPointError, OverflowError, ValueError, ZeroDivisionError):
                continue
            if (
                not np.isfinite(root.real)
                or not np.isfinite(root.imag)
                or residual > tolerance
            ):
                continue
            candidate = (
                abs(root - seed) + residual,
                root,
                (compressional_sheet, shear_sheet),
            )
            if best is None or candidate[0] < best[0]:
                best = candidate
    if best is None:
        raise ValueError("ORCA native root seed did not converge on any P/S sheet")
    return best[1], best[2]


def _orca_elastic_guided_modes(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_step: float = 1.0,
    iterations: int = 12,
    tolerance: float = 1.0e-8,
) -> tuple[tuple[complex, tuple[int, int]], ...]:
    """Enumerate low-loss elastic guided-mode candidates without root files.

    ORCA's real-axis, compressional-only solver supplies stable starting
    points for the guided part of an elastic spectrum.  Refining those points
    on the four P/S sheets is a useful automatic primitive, but it does not
    discover leaky modes below the real-axis branch structure.  Those still
    require the native stateful ``R1*R2`` contour follower.
    """

    fluid_modes = solve_snap_modes(orca_to_snap(environment), frequency)
    seeds = (
        fluid_modes.horizontal_wavenumbers - 1j * fluid_modes.attenuation
    )
    candidates: list[tuple[complex, tuple[int, int]]] = []
    for seed in seeds:
        try:
            root, sheets = _orca_elastic_refine_complex_seed(
                environment,
                frequency,
                complex(seed),
                maximum_step=maximum_step,
                iterations=iterations,
                tolerance=tolerance,
            )
        except ValueError:
            # A fluid approximation need not lie in every elastic root's
            # Newton basin; contour tracking handles that spectrum later.
            continue
        if all(abs(root - existing) > tolerance * 100.0 for existing, _ in candidates):
            candidates.append((root, sheets))
    return tuple(candidates)


def _orca_elastic_leaky_modes_from_guided(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_modes: int = 7,
    maximum_step: float = 1.0,
    maximum_phase_step: float = 0.05,
    tolerance: float = 1.0e-8,
    _with_states: bool = False,
) -> (
    tuple[tuple[complex, tuple[int, int]], ...]
    | tuple[tuple[complex, tuple[int, int], _OrcaElasticPekerisState], ...]
):
    """Continue an automatic guided seed onto the adjacent leakage sheet.

    For the elastic half-space path, the last real-axis-guided candidate
    provides a physical, file-free entrance to the deeper ``(-1,-1)`` P/S
    branch.  Projecting that point to unity magnitude and first advancing to
    phase zero reaches the first leakage root; later roots are one ``2*pi``
    turn apart.  This is a diagnostic open-branch controller, not yet the
    complete ORCA island/saddle policy required for every environment.
    """

    if maximum_modes <= 0:
        raise ValueError("ORCA leaky contour search needs a positive mode limit")
    if maximum_phase_step <= 0.0:
        raise ValueError("ORCA leaky contour search needs a positive phase step")
    guided = _orca_elastic_guided_modes(
        environment, frequency, maximum_step=maximum_step
    )
    if not guided:
        raise ValueError("ORCA leaky contour search needs an automatic guided seed")
    point, log_value, state = _orca_elastic_project_to_unity_contour(
        environment,
        frequency,
        guided[-1][0],
        maximum_step=maximum_step,
        compressional_sheet=-1,
        shear_sheet=-1,
        maximum_magnitude_step=maximum_phase_step,
        tolerance=tolerance,
    )
    modes: list[tuple[complex, tuple[int, int], _OrcaElasticPekerisState]] = []
    phase_advance = -log_value.imag
    for _ in range(maximum_modes):
        try:
            points, logs, state = _orca_elastic_follow_reflection_magnitude_continued(
                environment,
                frequency,
                point,
                float(phase_advance),
                maximum_step=maximum_step,
                maximum_phase_step=maximum_phase_step,
                tolerance=tolerance,
                _initial_state=state,
            )
        except RuntimeError as error:
            # A main contour can terminate at a Pekeris cut after returning
            # valid roots.  The full controller may still recover another
            # segment through its explicit cut-reentry path; do not make the
            # already accepted open branch invalidate the whole spectrum.
            if modes and "did not reach its phase target" in str(error):
                return (
                    tuple(modes)
                    if _with_states
                    else tuple((root, sheets) for root, sheets, _ in modes)
                )
            raise
        point = complex(points[-1])
        log_value = complex(logs[-1])
        if abs(log_value.real) > 100.0 * tolerance or abs(
            np.exp(1j * log_value.imag) - 1.0
        ) > 100.0 * tolerance:
            raise RuntimeError("ORCA leaky contour search did not reach an eigenphase")
        modes.append(
            (
                point,
                (state.compressional.sign, state.shear.sign),
                state,
            )
        )
        phase_advance = 2.0 * np.pi
    return (
        tuple(modes)
        if _with_states
        else tuple((root, sheets) for root, sheets, _ in modes)
    )


def _orca_elastic_intermediate_leaky_modes_from_guided(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_modes: int = 3,
    maximum_step: float = 1.0,
    maximum_phase_step: float = 0.05,
    tolerance: float = 1.0e-8,
    _guided: tuple[tuple[complex, tuple[int, int]], ...] | None = None,
    _native_bottom: bool = False,
    _with_states: bool = False,
) -> (
    tuple[tuple[complex, tuple[int, int]], ...]
    | tuple[tuple[complex, tuple[int, int], _OrcaElasticPekerisState], ...]
):
    """Trace the P-to-S cut segment immediately below the guided modes.

    The first change of sheet below ORCA's guided ``(+1,+1)`` contour is
    ``(+1,-1)``.  Its first unity/zero-phase crossing is the terminal guided
    mode seen on the new sheet, so it must be discarded before collecting the
    genuinely new roots.  This is the intermediate open branch between the
    reference-wave modes and the deeper ``(-1,-1)`` leakage branch.

    It deliberately remains an internal root-enumeration primitive: the
    later island controller is still needed before elastic ORCA can expose a
    complete field.  Keeping this distinct path lets the automatic search
    recover the physical P-to-S branch without relying on exported root files.
    """

    if maximum_modes <= 0:
        raise ValueError("ORCA intermediate leaky search needs a positive mode limit")
    if maximum_phase_step <= 0.0:
        raise ValueError("ORCA intermediate leaky search needs a positive phase step")

    guided = _guided
    if guided is None:
        guided = _orca_elastic_contour_guided_modes(
            environment,
            frequency,
            maximum_step=maximum_step,
            _native_bottom=_native_bottom,
        )
    if not guided:
        raise ValueError("ORCA intermediate leaky search needs a guided seed")
    context = _orca_elastic_modal_context(
        environment, frequency, maximum_step=maximum_step
    )
    compressional_branch = abs(
        float(
            _complex_acoustic_wavenumber(
                frequency,
                context.elastic_layer.compressional_speed,
                context.elastic_layer.compressional_attenuation,
            ).real
        )
    )

    point, log_value, state = _orca_elastic_project_to_unity_contour(
        environment,
        frequency,
        guided[-1][0],
        maximum_step=maximum_step,
        compressional_sheet=1,
        shear_sheet=-1,
        maximum_magnitude_step=maximum_phase_step,
        tolerance=tolerance,
        _native_bottom=_native_bottom,
    )
    # Entering a neighbouring sheet repeats the terminal guided root before
    # the first new P-to-S mode.  The scales here are in inverse metres, and
    # the separation to the next physical root is orders of magnitude larger
    # than this continuation tolerance for the native paths.
    duplicate_tolerance = max(100.0 * tolerance, 1.0e-4)
    phase_advance = -log_value.imag
    modes: list[tuple[complex, tuple[int, int], _OrcaElasticPekerisState]] = []
    for _ in range(maximum_modes + 1):
        try:
            points, logs, state = _orca_elastic_follow_reflection_magnitude_continued(
                environment,
                frequency,
                point,
                float(phase_advance),
                maximum_step=maximum_step,
                maximum_phase_step=maximum_phase_step,
                tolerance=tolerance,
                _initial_state=state,
                _native_bottom=_native_bottom,
            )
        except RuntimeError as error:
            # On a shallow P-to-S segment the open contour can end after
            # fewer roots than the broad 100-Hz reference environment.  At
            # least one non-duplicate root proves that we left the guided
            # branch; later controllers still enumerate the deeper and
            # island branches.  Treat this as the native branch endpoint,
            # rather than turning a valid local segment into a global
            # full-spectrum failure.  Do not hide unrelated continuation
            # defects behind that endpoint rule.
            if modes and "did not reach its phase target" in str(error):
                return (
                    tuple(modes)
                    if _with_states
                    else tuple((root, sheets) for root, sheets, _ in modes)
                )
            raise
        point = complex(points[-1])
        log_value = complex(logs[-1])
        if abs(log_value.real) > 100.0 * tolerance or abs(
            np.exp(1j * log_value.imag) - 1.0
        ) > 100.0 * tolerance:
            raise RuntimeError(
                "ORCA intermediate leaky search did not reach an eigenphase"
            )
        if _native_bottom and point.real <= compressional_branch:
            # The native P-to-S sheet ends at its compressional Pekeris
            # branch.  A later lower-real root is reached only after the
            # ``fix_path``/reference re-entry controller and must be owned
            # there rather than appended as a third intermediate mode.
            return (
                tuple(modes)
                if _with_states
                else tuple((root, sheets) for root, sheets, _ in modes)
            )
        if abs(point - guided[-1][0]) > duplicate_tolerance:
            modes.append(
                (
                    point,
                    (state.compressional.sign, state.shear.sign),
                    state,
                )
            )
            if len(modes) == maximum_modes:
                return (
                    tuple(modes)
                    if _with_states
                    else tuple((root, sheets) for root, sheets, _ in modes)
                )
        phase_advance = 2.0 * np.pi

    raise RuntimeError("ORCA intermediate leaky search did not leave the guided root")


def _orca_elastic_modal_residue(
    environment: OrcaEnvironment,
    frequency: float,
    root: complex,
    receiver_depth: float,
    *,
    maximum_step: float = 1.0,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
) -> complex:
    """Return the diagnostic fluid-side residue of one elastic ORCA mode.

    This is intentionally private: it checks the remaining normalization
    work against native ORCA eigenfunctions but does not enable elastic
    complex-root field synthesis.
    """

    (
        characteristic,
        state,
        source_density,
        elastic_interface,
    ) = _orca_elastic_modal_states(
        environment,
        frequency,
        maximum_step=maximum_step,
        compressional_sheet=compressional_sheet,
        shear_sheet=shear_sheet,
    )
    if receiver_depth >= elastic_interface:
        raise ValueError("ORCA modal residue diagnostics use fluid receivers")
    step = 1.0e-7
    derivative = (
        characteristic(root + step) - characteristic(root - step)
    ) / (2.0 * step)
    source_from_bottom = state(root, environment.source_depth, False)
    receiver_from_surface = state(root, receiver_depth, True)
    return 2.0 * receiver_from_surface * source_from_bottom / (
        source_density * derivative
    )


def _orca_elastic_normalized_mode_functions(
    environment: OrcaEnvironment,
    frequency: float,
    root: complex,
    *,
    maximum_step: float = 1.0,
    compressional_sheet: int = 1,
    shear_sheet: int = 1,
    _continuation_state: _OrcaElasticPekerisState | None = None,
) -> tuple[complex, npt.NDArray[np.complex128]]:
    """Return ORCA90 ``mode_fun``-normalised fluid mode values.

    ORCA does not normalise a complex mode by an arbitrary Wronskian state.
    At the sound-speed reference it instead forms ``R1*R2``, differentiates
    it with respect to horizontal wavenumber, and scales the top-constrained
    wave by ``sqrt(-2*k/(rho*dW/dk))``.  The returned values include the
    density factor stored by native ``mode_fun`` in ``phiz``.  This helper is
    still fluid-side only: solid receiver displacement/stress components are
    handled by the separate OAST P--SV field path.
    """

    context = _orca_elastic_modal_context(
        environment, frequency, maximum_step=maximum_step
    )
    if environment.source_depth >= context.elastic_interface or np.any(
        environment.receiver_depths >= context.elastic_interface
    ):
        raise ValueError("ORCA modal functions use fluid source and receiver depths")
    values = np.asarray([root], dtype=np.complex128)
    alphas = [
        np.sqrt(values**2 - _oast_acoustic_wavenumber(layer, frequency) ** 2)
        for layer in context.acoustic
    ]
    # ``mode_fun``'s fluid recurrence is independent of the selected solid
    # P/S sheet once that sheet has supplied its R1 value at the reference
    # plane.  A continuation state must therefore not by itself force this
    # otherwise native Airy path through OAST: on the frozen P-cut roots it
    # discarded the scaled ``scairy3`` source/receiver basis.
    native_segments = _orca_native_fluid_segments(environment)
    native_reference_segment = next(
        (
            segment
            for segment in native_segments
            if float(segment[0]) - 1.0e-12
            <= context.reference_depth
            <= float(segment[1]) + 1.0e-12
        ),
        None,
    )
    reference_endpoint_mode = (
        native_reference_segment is not None
        and np.isclose(
            native_reference_segment[6],
            native_reference_segment[7],
            rtol=0.0,
            atol=1.0e-12,
        )
        and all(
            float(native_reference_segment[0]) - 1.0e-12
            <= depth
            <= float(native_reference_segment[1]) + 1.0e-12
            for depth in (environment.source_depth, *environment.receiver_depths)
        )
    )
    # The continuation-safe native path is presently proven when every
    # sampled fluid endpoint belongs to the constant-density reference
    # segment.  Other stateful geometries still need the full cross-layer
    # ``rhofac``/Aplay ledger and deliberately retain the OAST bridge.
    native_fluid_mode = _continuation_state is None or reference_endpoint_mode
    native_reference_mode = native_fluid_mode and reference_endpoint_mode
    reference_log_amplitude = 0.0
    if native_fluid_mode:
        top_reflection = _orca_native_bottom_reflection_exact(
            environment,
            context,
            frequency,
            root,
            compressional_sheet=compressional_sheet,
            shear_sheet=shear_sheet,
        )
        reference_alpha = np.sqrt(
            root**2
            - _complex_acoustic_wavenumber(
                frequency,
                context.reference_speed,
                context.reference_attenuation,
            )
            ** 2
            + 0.0j
        )
        if native_reference_mode:
            # The reference-state branch applies ``mode_fun``'s modal
            # boundary condition after ``dW/dk`` is known, so it has no
            # surface-normalised wave amplitude to divide out.
            upward = 1.0 + 0.0j
        else:
            (
                upper_pressure,
                upper_flux,
                reference_log_amplitude,
            ) = _orca_native_scaled_fluid_state_from_surface(
                environment, frequency, root, context.reference_depth
            )
            upward = complex(
                0.5
                * (
                    upper_pressure
                    + context.reference_density * upper_flux / reference_alpha
                )
            )
    else:
        impedance = _orca_sheeted_elastic_halfspace_impedance(
            context.elastic_layer,
            frequency,
            values,
            compressional_sheet=compressional_sheet,
            shear_sheet=shear_sheet,
        )
        top_reflection, _, upward, reference_alpha = (
            _orca_elastic_reflection_components_from_impedance(
                context, frequency, root, complex(impedance[0])
            )
        )
    derivative_step = 1.0e-7
    product_derivative: complex | None = None

    if _continuation_state is not None:
        # Start both finite-difference samples from the accepted contour
        # endpoint.  The P/S state is immutable, so this preserves the
        # native sheet without allowing one derivative trial to contaminate
        # the other.
        vertical_p, vertical_s, state = _continuation_state.advance(root)
        top_reflection = _orca_native_bottom_reflection_exact(
            environment,
            context,
            frequency,
            root,
            compressional_sheet=state.compressional.sign,
            shear_sheet=state.shear.sign,
            compressional_vertical=vertical_p,
            shear_vertical=vertical_s,
        )
        if state.reference is not None:
            # ``gamiref`` is not an impedance-derived square root once the
            # accepted path has crossed its fluid Pekeris cut.  Re-evaluate
            # the immutable reference sheet at the endpoint so the native
            # dW/dk formula keeps the same sign as ``rp_calc``.
            reference_alpha = state.reference.advance(root)[0]

        _, product_derivative, _ = (
            _orca_elastic_continued_native_reflection_product_with_derivative(
                environment,
                context,
                frequency,
                root,
                _continuation_state,
            )
        )
        # The continued lower-plane product derivative carries the opposite
        # orientation only for the old OAST-compatible state path.  When the
        # real-depth native ``mode_fun`` path is active, retain the same
        # ``-2*i`` Wronskian convention as the direct native R1/R2 branch;
        # otherwise every P-cut modal product acquires a spurious minus sign.
        derivative_factor = -2j if native_fluid_mode else 2j
    elif native_fluid_mode:
        def product(point: complex) -> complex:
            return _orca_elastic_native_reflection_product(
                environment,
                frequency,
                point,
                maximum_step=maximum_step,
                compressional_sheet=compressional_sheet,
                shear_sheet=shear_sheet,
            )

        derivative_factor = -2j
        # ``r1r2_calc(ndv=2)`` differentiates the two reflection legs before
        # forming their product.  The down-looking solid-side leg is still a
        # bounded finite-difference bridge, but the surface-side ``rp_flay``
        # leg now carries its exact Airy/isovelocity recurrence derivative.
        # Keeping this split explicit avoids falsely treating a derivative of
        # the complete product as an analytic replacement for ``rp_sfint``.
        surface, surface_derivative = _orca_native_surface_reflection_with_derivative(
            environment, context, frequency, root
        )

        bottom_value, bottom_derivative = (
            _orca_native_bottom_reflection_exact_with_derivative(
                environment,
                context,
                frequency,
                root,
                compressional_sheet=compressional_sheet,
                shear_sheet=shear_sheet,
            )
        )
        # The source normalisation must use the same R1 value that supplied
        # its reference boundary condition.  A disagreement indicates an
        # accidental sheet mismatch, not a harmless floating-point detail.
        if abs(bottom_value - top_reflection) > 1.0e-8:
            raise RuntimeError("ORCA native R1 derivative changed its selected sheet")
        product_derivative = bottom_derivative * surface + top_reflection * surface_derivative
    else:
        def product(point: complex) -> complex:
            point_values = np.asarray([point], dtype=np.complex128)
            point_impedance = _orca_sheeted_elastic_halfspace_impedance(
                context.elastic_layer,
                frequency,
                point_values,
                compressional_sheet=compressional_sheet,
                shear_sheet=shear_sheet,
            )
            return _orca_elastic_reflection_product_from_impedance(
                context,
                frequency,
                point,
                complex(point_impedance[0]),
            )

        derivative_factor = -2j

    if product_derivative is None:
        product_derivative = (
            product(root + derivative_step) - product(root - derivative_step)
        ) / (2.0 * derivative_step)
    # Native ``eig_findm`` has ``dW/dk=-2*R1*i*gamiref*d(R1R2)/dk``.
    # ``reference_alpha`` is its signed Pekeris ``gamiref`` on the Python
    # state convention; the extra i is retained exactly from the Fortran.
    wronskian_derivative = (
        derivative_factor * top_reflection * reference_alpha * product_derivative
    )
    if abs(wronskian_derivative) < 1.0e-16:
        raise RuntimeError("ORCA elastic mode normalisation has zero dW/dk")
    normalisation = np.sqrt(
        -2.0 * root / (wronskian_derivative * context.reference_density)
    )
    # The OAST bridge and native ORCA propagation use opposite pressure/
    # vertical-derivative quarter-turn conventions.  Apply the phase once
    # to the normalisation, not independently at source and receiver.  The
    # direct native branch follows ``mode_fun``'s ``gamiref`` convention;
    # the stateful continuation retains the older OAST-compatible bridge
    # until its complete exponential ledger is migrated.
    normalisation *= np.exp(
        (0.25j if native_fluid_mode else -0.25j) * np.pi
    )
    if native_reference_mode:
        reference_state = np.asarray(
            (
                normalisation * (1.0 + top_reflection),
                reference_alpha
                * normalisation
                * (1.0 - top_reflection)
                / context.reference_density,
            ),
            dtype=np.complex128,
        )
        scale = 0.0j
    else:
        if abs(upward) < 1.0e-20:
            raise RuntimeError("ORCA elastic mode normalisation has zero reference wave")
        reference_state = None
        scale = normalisation / upward

    def mode_at(depth: float) -> complex:
        if native_reference_mode:
            assert reference_state is not None
            return _orca_native_fluid_mode_from_reference(
                environment,
                frequency,
                root,
                context.reference_depth,
                reference_state,
                depth,
            )
        if native_fluid_mode:
            pressure, _, log_amplitude = _orca_native_scaled_fluid_state_from_surface(
                environment, frequency, root, depth
            )
            # Form ``phi(depth) / upward(reference)`` before restoring a
            # physical amplitude.  This is the native ``Aplay`` cancellation:
            # source and receiver values retain their relative exponential
            # ledger while the arbitrary top-boundary scale cancels exactly.
            relative_scale = np.exp(log_amplitude - reference_log_amplitude)
            return complex(
                _orca_local_density(environment, depth)
                * pressure
                * relative_scale
                * scale
            )
        state = _oast_state_from_surface(
            context.acoustic,
            alphas,
            values,
            frequency,
            depth,
            context.top_layer,
            None,
        )
        layer = _oast_layer_at_depth(
            context.acoustic, depth, context.top_layer
        )
        return complex(layer.density * state[0][0] * scale)

    return mode_at(environment.source_depth), np.asarray(
        [mode_at(float(depth)) for depth in environment.receiver_depths],
        dtype=np.complex128,
    )


def _orca_native_elastic_stack_normalized_mode_functions(
    environment: OrcaEnvironment,
    frequency: float,
    root: complex,
    *,
    maximum_step: float = 1.0,
    include_shear_derivatives: bool = False,
) -> (
    tuple[complex, npt.NDArray[np.complex128]]
    | tuple[
        complex,
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
        npt.NDArray[np.complex128],
    ]
):
    """Normalise one finite-elastic-stack ORCA mode at fluid/solid endpoints.

    This is the multi-solid counterpart of
    :func:`_orca_elastic_normalized_mode_functions`.  It uses the native
    finite-stack ``R1*R2`` derivative and its separately scaled P/S state,
    then evaluates the same top-constrained fluid mode used by ORCA's
    ``mode_fun``.  Fluid endpoints use the direct acoustic state.  A solid
    receiver is continued from that normalised fluid/solid state through the
    radiating P--SV stack, which gives ORCA's stored ``phiz`` potential.
    The continuation is only sheet-verified for the first guided roots; the
    caller must not use it to silently claim parity for deeper leaky roots.
    """

    context = _orca_elastic_modal_context(
        environment, frequency, maximum_step=maximum_step
    )
    native_density_profile = _orca_has_fluid_density_gradient(environment)
    adapted = context.adapted
    first_elastic = next(
        index
        for index, layer in enumerate(adapted.layers[1:], start=1)
        if layer.shear_speed > 0.0
    )
    if first_elastic == len(adapted.layers) - 1:
        raise ValueError("ORCA finite elastic stack needs a finite solid layer")

    values = np.asarray([root], dtype=np.complex128)
    alphas = [
        np.sqrt(values**2 - _oast_acoustic_wavenumber(layer, frequency) ** 2)
        for layer in context.acoustic
    ]
    reference_layer = OasesLayer(
        top_depth=context.reference_depth,
        compressional_speed=context.reference_speed,
        shear_speed=0.0,
        compressional_attenuation=context.reference_attenuation,
        shear_attenuation=0.0,
        density=context.reference_density,
    )
    reference_alpha = complex(
        np.sqrt(
            values**2 - _oast_acoustic_wavenumber(reference_layer, frequency) ** 2
        )[0]
    )
    if abs(reference_alpha) < 1.0e-20:
        raise RuntimeError("ORCA finite-stack normalisation is at a reference branch point")
    if native_density_profile:
        upper_pressure, upper_flux = _orca_native_fluid_state_from_surface(
            environment, frequency, root, context.reference_depth
        )
    else:
        upper = _oast_state_from_surface(
            context.acoustic,
            alphas,
            values,
            frequency,
            context.reference_depth,
            context.top_layer,
            None,
        )
        upper_pressure, upper_flux = complex(upper[0][0]), complex(upper[1][0])
    upward = complex(
        0.5
        * (
            upper_pressure + context.reference_density * upper_flux / reference_alpha
        )
    )
    if abs(upward) < 1.0e-20:
        raise RuntimeError("ORCA finite-stack normalisation has zero reference wave")

    # ``dW/dk`` uses ORCA's down-looking R1 (the finite-solid reflection),
    # not the complementary surface R2 returned by
    # ``_orca_native_surface_reflection``.  The distinction is a pure
    # convention issue at a mode (R1*R2=1), but it changes the complex square
    # root used by ``mode_fun``.
    fluid_segments = _orca_native_fluid_segments(environment)
    _, interface_depth, _, interface_speed, _, interface_attenuation, _, density = (
        fluid_segments[-1]
    )
    fluid = OasesLayer(
        top_depth=interface_depth,
        compressional_speed=interface_speed,
        shear_speed=0.0,
        compressional_attenuation=interface_attenuation,
        shear_attenuation=0.0,
        density=density,
    )
    elastic_stack = tuple(adapted.layers[first_elastic:])
    solid = _orca_compact_elastic_stack(elastic_stack)
    bottom_reflection = _orca_native_elastic_interface_reflection(
        fluid,
        solid[0],
        frequency,
        root,
        solid_reflections=_orca_native_elastic_stack_reflections(
            solid, frequency, root
        ),
    )
    _, product_derivative = _orca_native_elastic_stack_reflection_product_with_derivative(
        environment, frequency, root, maximum_step=maximum_step
    )
    wronskian_derivative = -2j * bottom_reflection * reference_alpha * product_derivative
    if abs(wronskian_derivative) < 1.0e-16:
        raise RuntimeError("ORCA finite-stack normalisation has zero dW/dk")
    scale = (
        np.sqrt(-2.0 * root / (wronskian_derivative * context.reference_density))
        * np.exp(-0.25j * np.pi)
        / upward
    )

    def fluid_mode_at(depth: float) -> complex:
        if native_density_profile:
            pressure, _ = _orca_native_fluid_state_from_surface(
                environment, frequency, root, depth
            )
        else:
            state = _oast_state_from_surface(
                context.acoustic,
                alphas,
                values,
                frequency,
                depth,
                context.top_layer,
                None,
            )
            pressure = complex(state[0][0])
        return complex(_orca_local_density(environment, depth) * pressure * scale)

    if native_density_profile:
        interface_pressure, interface_flux = _orca_native_fluid_state_from_surface(
            environment, frequency, root, context.elastic_interface
        )
    else:
        interface_state = _oast_state_from_surface(
            context.acoustic,
            alphas,
            values,
            frequency,
            context.elastic_interface,
            context.top_layer,
            None,
        )
        interface_pressure = complex(interface_state[0][0])
        interface_flux = complex(interface_state[1][0])

    def mode_at(depth: float) -> tuple[complex, complex, complex]:
        if depth < context.elastic_interface:
            return complex(1j * np.conj(fluid_mode_at(depth))), 0.0j, 0.0j

        # ``_oast_elastic_stack_receiver_state`` owns the exact radiating
        # P--SV state basis.  ORCA's contour runs in the lower half plane,
        # so evaluate that basis at the conjugate root and convert the state
        # back once.  The normal-traction/vertical-displacement boundary
        # pair carries the fluid density convention already; unlike fluid
        # ``phiz`` no further receiver-density multiplication is applied to
        # the recovered P potential.
        # ``_orca_elastic_modal_context`` retains the first elastic record as
        # the terminating layer of its top-constrained state.  Its density is
        # therefore the normal-traction scale used by ORCA's ``mode_fun``
        # hand-off (rather than the water-side density used by ``rp_sfint``).
        interface_density = context.acoustic[-1].density
        upper_state = _oast_elastic_stack_receiver_state(
            elastic_stack,
            frequency,
            np.conj(root),
            np.conj(-interface_density * interface_flux * scale),
            np.conj(
                interface_density
                * (2.0 * np.pi * frequency) ** 2
                * interface_pressure
                * scale
            ),
            depth,
        )
        lower_state = np.conj(upper_state)
        receiver_layer = _oast_layer_at_depth(elastic_stack, depth)
        local_depth = depth - receiver_layer.top_depth
        lower_basis = np.conj(
            _oast_solid_basis(
                receiver_layer,
                frequency,
                np.conj(root),
                local_depth,
                pinitial_convention=False,
            )
        )
        amplitudes, _, _, _ = np.linalg.lstsq(
            lower_basis, lower_state, rcond=None
        )
        potential = amplitudes[0] + amplitudes[2]
        shear_wavenumber = np.conj(
            _complex_acoustic_wavenumber(
                frequency,
                receiver_layer.shear_speed,
                receiver_layer.shear_attenuation,
            )
        )
        beta = np.sqrt(np.conj(root) ** 2 - shear_wavenumber**2 + 0.0j)
        shear_derivative_lower = beta * (
            amplitudes[1] * np.exp(-beta * local_depth)
            - amplitudes[3] * np.exp(beta * local_depth)
        )
        # The lower-plane state has the opposite quarter-turn convention to
        # ORCA's ``dpsiz`` output.  This conversion is independently checked
        # against an instrumented, isolated original ``mode_fun`` run.
        return (
            complex(1j * np.conj(potential)),
            complex(-np.conj(shear_derivative_lower)),
            complex(1.0 / shear_wavenumber**2),
        )

    # The finite-stack characteristic is evaluated in Pysaga's lower-plane
    # convention.  ``mode_fun`` writes upper-plane phiz values; converting
    # each mode by +i*conj preserves its arbitrary single-mode sign while
    # making source/receiver products directly compatible with ORCA output.
    # ``mode_field.f`` excites every source, including one inside a solid,
    # through its stored P potential ``phiz(msrc) / rho_sr(msrc)``.  The
    # solid branch of ``mode_at`` reconstructs that same uncorrected P
    # potential; unlike a solid receiver it must not receive the additional
    # shear-potential pressure correction.
    source = mode_at(float(environment.source_depth))[0]
    receiver_terms = [
        mode_at(float(depth)) for depth in environment.receiver_depths
    ]
    receivers = np.asarray(
        [term[0] for term in receiver_terms], dtype=np.complex128
    )
    if not include_shear_derivatives:
        return complex(source), receivers
    return (
        complex(source),
        receivers,
        np.asarray([term[1] for term in receiver_terms], dtype=np.complex128),
        np.asarray([term[2] for term in receiver_terms], dtype=np.complex128),
    )


def _orca_elastic_contour_guided_field(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_modes: int = 5,
    maximum_step: float = 1.0,
    _native_bottom: bool = False,
) -> npt.NDArray[np.complex128]:
    """Synthesize a private low-loss elastic diagnostic field.

    This combines the automatic reference-wave contour roots with their
    fluid-side residues.  It intentionally represents only the recovered
    guided subset, so it must not be used as ``OrcaForwardModel``'s elastic
    production branch until leaky-mode enumeration is complete.
    """

    candidates = _orca_elastic_contour_guided_modes(
        environment,
        frequency,
        maximum_modes=maximum_modes,
        maximum_step=maximum_step,
        _native_bottom=_native_bottom,
    )
    roots = np.asarray([root for root, _ in candidates], dtype=np.complex128)
    if _native_bottom and _orca_has_fluid_density_gradient(environment):
        # The first native contour sheet is independently tied to ORCA90's
        # density-gradient roots. Its field must use the matching
        # ``rx_ek_calc``/``rx_mode_fun`` normalisation above, rather than the
        # OAST-state residue used by the historical diagnostic. This remains
        # a guided subset only: callers requiring a complete field continue
        # through ``_orca_elastic_psv_green_field`` until the leaky and
        # continuum branches have the same native normalisation.
        source_modes: list[complex] = []
        receiver_modes: list[npt.NDArray[np.complex128]] = []
        for root, sheets in candidates:
            source, receivers = _orca_elastic_normalized_mode_functions(
                environment,
                frequency,
                root,
                maximum_step=maximum_step,
                compressional_sheet=sheets[0],
                shear_sheet=sheets[1],
            )
            source_modes.append(source)
            receiver_modes.append(receivers)
        return orca_modal_field(
            np.conjugate(roots),
            np.conjugate(np.asarray(source_modes, dtype=np.complex128)),
            np.conjugate(np.asarray(receiver_modes, dtype=np.complex128).T),
            environment.receiver_ranges_km * 1000.0,
            source_density=_orca_local_density(environment, environment.source_depth),
        )
    products = np.empty(
        (environment.receiver_depths.size, roots.size), dtype=np.complex128
    )
    for receiver_index, receiver_depth in enumerate(environment.receiver_depths):
        for mode_index, (root, sheets) in enumerate(candidates):
            products[receiver_index, mode_index] = -root * _orca_elastic_modal_residue(
                environment,
                frequency,
                root,
                float(receiver_depth),
                maximum_step=maximum_step,
                compressional_sheet=sheets[0],
                shear_sheet=sheets[1],
            )
    # Residues are calculated on Pysaga's lower-half-plane convention;
    # ``orca_modal_field`` accepts ORCA's exported upper-half-plane roots.
    return orca_modal_field(
        np.conjugate(roots),
        np.ones(roots.size, dtype=np.complex128),
        np.conjugate(products),
        environment.receiver_ranges_km * 1000.0,
    )


def _orca_native_elastic_stack_guided_field(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_modes: int,
    maximum_step: float,
) -> npt.NDArray[np.complex128]:
    """Synthesize the recovered finite-elastic guided subset.

    Both the automatic roots and normalized mode functions are evaluated in
    the lower-plane diagnostic convention, then converted at the public
    modal-field boundary to the upper-plane values written by ORCA90.
    """

    roots = _orca_native_elastic_stack_spectrum_modes(
        environment,
        frequency,
        maximum_modes=maximum_modes,
        maximum_step=maximum_step,
    )
    source_modes: list[complex] = []
    receiver_modes: list[npt.NDArray[np.complex128]] = []
    receiver_shear_derivatives: list[npt.NDArray[np.complex128]] = []
    receiver_shear_inverse_wavenumber_squared: list[
        npt.NDArray[np.complex128]
    ] = []
    for root in roots:
        source, receivers, shear_derivatives, inverse_shear_wavenumber_squared = (
            _orca_native_elastic_stack_normalized_mode_functions(
                environment,
                frequency,
                root,
                maximum_step=maximum_step,
                include_shear_derivatives=True,
            )
        )
        source_modes.append(source)
        receiver_modes.append(receivers)
        receiver_shear_derivatives.append(shear_derivatives)
        receiver_shear_inverse_wavenumber_squared.append(
            inverse_shear_wavenumber_squared
        )
    # ``mode_field.f`` excites each mode as ``phiz(msrc)/rho_sr(msrc)``.
    # ``mode_fun`` stores the density in phiz itself, so pass the physical
    # source-layer density to the shared synthesis routine rather than relying
    # on its unit-density convenience default.
    source_density = _orca_local_density(environment, environment.source_depth)
    return orca_modal_field(
        np.conjugate(np.asarray(roots, dtype=np.complex128)),
        np.asarray(source_modes, dtype=np.complex128),
        np.asarray(receiver_modes, dtype=np.complex128).T,
        environment.receiver_ranges_km * 1000.0,
        source_density=source_density,
        receiver_shear_derivatives=np.asarray(receiver_shear_derivatives).T,
        receiver_shear_inverse_wavenumber_squared=np.asarray(
            receiver_shear_inverse_wavenumber_squared
        ).T,
    )


def _orca_elastic_psv_green_field(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_step: float,
) -> npt.NDArray[np.complex128]:
    """Return the shared P--SV Green-function field for an elastic ORCA case."""

    adapted = orca_to_oast(
        environment,
        frequency,
        maximum_step=maximum_step,
        _allow_elastic_diagnostic=True,
    )
    return np.asarray(oast_acoustic_field(adapted, frequency), dtype=np.complex128)


def _orca_estimated_fluid_modes(environment: OrcaEnvironment, frequency: float) -> int:
    water_min = float(np.min(environment.water_speeds))
    bottom_speed = float(environment.halfspace.compressional_speed)
    if water_min <= 0.0 or bottom_speed <= water_min:
        return 0
    water_depth = float(environment.water_depths[-1] - environment.water_depths[0])
    omega = 2.0 * np.pi * float(frequency)
    return int(np.ceil(np.sqrt(max((omega / water_min) ** 2 - (omega / bottom_speed) ** 2, 0.0)) * water_depth / np.pi))


def orca_elastic_guided_field(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_modes: int | None = None,
    maximum_step: float = 1.0,
) -> npt.NDArray[np.complex128]:
    """Return the elastic forward field for an ORCA environment.

    The verified native contour is used for its fluid-side guided subset and
    for the separately bounded finite-stack solid-endpoint cases implemented
    below. A variable-density profile uses its native initial guided subset
    only when ``elastic_guided_only`` explicitly requests that product and
    its requested mode count is within the verified eight roots. Mixed solid
    endpoint layouts, full-spectrum requests, and wider mode requests use
    the shared P--SV Green-function field, so every valid physical layout has
    a prediction without overstating native modal coverage.
    """

    if maximum_modes is not None and maximum_modes <= 0:
        raise ValueError("ORCA elastic guided field needs a positive mode limit")
    if _orca_has_fluid_density_gradient(environment):
        mode_limit = 8 if maximum_modes is None else maximum_modes
        if environment.options.elastic_guided_only and mode_limit <= 8:
            return _orca_elastic_contour_guided_field(
                environment,
                frequency,
                maximum_modes=mode_limit,
                maximum_step=maximum_step,
                _native_bottom=True,
            )
        return _orca_elastic_psv_green_field(
            environment, frequency, maximum_step=maximum_step
        )
    adapted = orca_to_oast(
        environment,
        frequency,
        maximum_step=maximum_step,
        _allow_elastic_diagnostic=True,
    )
    first_elastic = next(
        index
        for index, layer in enumerate(adapted.layers[1:], start=1)
        if layer.shear_speed > 0.0
    )
    if first_elastic != len(adapted.layers) - 1:
        # The native h_space → rp_slay controller and fluid-side mode_fun
        # normalisation both validate the complete 15-root finite-stack
        # branch.  A single final elastic half-space retains its separately
        # field-checked five-mode default below.
        solid_source = bool(
            environment.source_depth >= adapted.layers[first_elastic].top_depth
        )
        solid_receiver = bool(
            np.any(environment.receiver_depths >= adapted.layers[first_elastic].top_depth)
        )
        solid_endpoints = solid_source or solid_receiver
        final_halfspace_receivers = False
        if solid_endpoints:
            compact_stack = _orca_compact_elastic_stack(
                adapted.layers[first_elastic:]
            )
            halfspace_start = float(compact_stack[1].top_depth)
            final_halfspace_receivers = bool(
                np.all(environment.receiver_depths >= halfspace_start)
            )
            if (
                np.any(environment.receiver_depths >= halfspace_start)
                and not final_halfspace_receivers
            ):
                return _orca_elastic_psv_green_field(
                    environment, frequency, maximum_step=maximum_step
                )
        # The finite-stack source-potential continuation is field-checked
        # through ten roots for a source in the first solid layer and fluid
        # receivers.  The independently checked solid-receiver continuation
        # has six roots checked against the original shear-corrected field,
        # so do not let the broader source result widen
        # that distinct shear-corrected endpoint branch.
        solid_endpoint_limit = (
            10
            if solid_source and not solid_receiver
            else 10
            if final_halfspace_receivers and solid_receiver and not solid_source
            else 6
            if solid_receiver and not solid_source
            else 5
        )
        if maximum_modes is not None and maximum_modes > (
            solid_endpoint_limit if solid_endpoints else 15
        ):
            return _orca_elastic_psv_green_field(
                environment, frequency, maximum_step=maximum_step
            )
        native_cap = solid_endpoint_limit if solid_endpoints else 15
        if (
            maximum_modes is None
            and not environment.options.elastic_guided_only
            and _orca_estimated_fluid_modes(environment, frequency) > 15
        ):
            return _orca_elastic_psv_green_field(
                environment, frequency, maximum_step=maximum_step
            )
        mode_limit = native_cap if maximum_modes is None else maximum_modes
        return _orca_native_elastic_stack_guided_field(
            environment,
            frequency,
            maximum_modes=mode_limit,
            maximum_step=maximum_step,
        )
    # A single final elastic half-space uses the Pekeris contour/residue
    # controller.  Its residue and source/receiver products are fluid-side
    # only (unlike the separately implemented finite-stack normalisation
    # above); do not enter that contour for a solid endpoint.  OAST's P--SV
    # Green field supplies the complete, independently validated route for
    # this geometry.
    elastic_interface = float(adapted.layers[first_elastic].top_depth)
    if (
        environment.source_depth >= elastic_interface
        or np.any(environment.receiver_depths >= elastic_interface)
    ):
        return _orca_elastic_psv_green_field(
            environment, frequency, maximum_step=maximum_step
        )
    mode_limit = 5 if maximum_modes is None else maximum_modes
    return _orca_elastic_contour_guided_field(
        environment,
        frequency,
        maximum_modes=mode_limit,
        maximum_step=maximum_step,
        _native_bottom=True,
    )


def orca_elastic_spectrum_field(
    environment: OrcaEnvironment,
    frequency: float,
    *,
    maximum_step: float = 1.0,
) -> npt.NDArray[np.complex128]:
    """Return the full elastic forward field for an ORCA environment.

    Native complex-root products are retained for validated fluid-side
    geometries.  A finite elastic stack uses its separately verified
    15-root R-matrix/mode-function controller; solid endpoints and density
    gradients remain on the complete shared P--SV Green-function path.
    """

    if not _orca_automatic_elastic_spectrum_supports_endpoints(environment):
        return _orca_elastic_psv_green_field(
            environment, frequency, maximum_step=maximum_step
        )
    adapted = orca_to_oast(
        environment,
        frequency,
        maximum_step=maximum_step,
        _allow_elastic_diagnostic=True,
    )
    first_elastic = next(
        index
        for index, layer in enumerate(adapted.layers[1:], start=1)
        if layer.shear_speed > 0.0
    )
    if first_elastic != len(adapted.layers) - 1:
        if _orca_estimated_fluid_modes(environment, frequency) > 15:
            return _orca_elastic_psv_green_field(
                environment, frequency, maximum_step=maximum_step
            )
        return _orca_native_elastic_stack_guided_field(
            environment,
            frequency,
            maximum_modes=15,
            maximum_step=maximum_step,
        )
    return _orca_elastic_spectrum_field(
        environment, frequency, maximum_step=maximum_step
    )


def _orca_automatic_elastic_spectrum_supports_endpoints(
    environment: OrcaEnvironment,
) -> bool:
    """Whether the automatic modal products cover this field geometry.

    The continued-sheet controller constructs source and receiver products
    for fluid-side endpoints.  It uses a dedicated 15-root R-matrix branch
    for finite elastic stacks and the Pekeris continuation for one final
    elastic half-space.  OAST's P--SV Green function remains the complete
    fallback for solid endpoints, mixed local material records, and density
    gradients.  Keeping this predicate explicit avoids starting an expensive
    contour trace in a geometry outside either native controller.
    """

    if (
        environment.halfspace.shear_speed <= 0.0
        or _orca_has_fluid_density_gradient(environment)
    ):
        return False
    elastic_interface = float(environment.water_depths[-1])
    found_elastic = False
    for layer in environment.bottom_layers:
        if np.all(layer.shear_speed == 0.0):
            if found_elastic:
                return False
            elastic_interface += float(layer.thickness)
        elif np.all(layer.shear_speed > 0.0):
            found_elastic = True
        else:
            return False
    if not found_elastic:
        elastic_interface = float(environment.water_depths[-1]) + sum(
            float(layer.thickness) for layer in environment.bottom_layers
        )
    return bool(
        environment.source_depth < elastic_interface
        and np.all(environment.receiver_depths < elastic_interface)
    )


def orca_to_snap(environment: OrcaEnvironment) -> SnapEnvironment:
    """Map ORCA's real-axis, compressional-only approximation to SNAP.

    Native ORCA prints a warning and ignores every shear speed when the
    real-axis option is selected.  Preserve that historical behavior for
    both finite sediment layers and the lower half-space.
    """

    if not environment.bottom_layers:
        raise ValueError("ORCA real-root synthesis requires a sediment layer")
    sediment_depths = [0.0]
    sediment_speeds = [
        float(environment.bottom_layers[0].compressional_speed[0])
    ]
    sediment_densities = [float(environment.bottom_layers[0].density[0])]
    sediment_attenuations = [
        _orca_attenuation_db_per_wavelength(
            float(environment.bottom_layers[0].compressional_attenuation[0]),
            float(environment.bottom_layers[0].compressional_speed[0]),
        )
    ]
    depth = 0.0
    attenuation_sum = 0.0
    density_sum = 0.0
    total_thickness = 0.0
    for index, sediment in enumerate(environment.bottom_layers):
        if sediment.thickness <= 0.0:
            raise ValueError("ORCA sediment-layer thickness must be positive")
        depth += sediment.thickness
        sediment_depths.append(depth)
        sediment_speeds.append(float(sediment.compressional_speed[1]))
        sediment_densities.append(float(sediment.density[1]))
        sediment_attenuations.append(
            _orca_attenuation_db_per_wavelength(
                float(sediment.compressional_attenuation[1]),
                float(sediment.compressional_speed[1]),
            )
        )
        layer_attenuation = np.mean(
            [
                _orca_attenuation_db_per_wavelength(value, speed)
                for value, speed in zip(
                    sediment.compressional_attenuation,
                    sediment.compressional_speed,
                )
            ]
        )
        attenuation_sum += float(layer_attenuation) * sediment.thickness
        density_sum += float(np.mean(sediment.density)) * sediment.thickness
        total_thickness += sediment.thickness
        if index + 1 < len(environment.bottom_layers):
            following = environment.bottom_layers[index + 1]
            if not np.isclose(
                sediment.compressional_speed[1],
                following.compressional_speed[0],
            ):
                epsilon = min(1.0e-5, following.thickness * 1.0e-5)
                sediment_depths.append(depth + epsilon)
                sediment_speeds.append(
                    float(following.compressional_speed[0])
                )
                sediment_densities.append(float(following.density[0]))
                sediment_attenuations.append(
                    _orca_attenuation_db_per_wavelength(
                        float(following.compressional_attenuation[0]),
                        float(following.compressional_speed[0]),
                    )
                )
    sediment_attenuation = attenuation_sum / total_thickness
    sediment_density = density_sum / total_thickness
    bottom_attenuation = _orca_attenuation_db_per_wavelength(
        environment.halfspace.compressional_attenuation,
        environment.halfspace.compressional_speed,
    )
    tilted = (
        environment.options.vertical_array
        and environment.options.tilted_array
    )
    length = (
        float(environment.receiver_depths[-1] - environment.receiver_depths[0])
        if environment.receiver_depths.size > 1
        else 0.0
    )
    receiver_count = environment.receiver_depths.size
    return SnapEnvironment(
        options=SnapOptions(
            source="t" if tilted else "",
            tilted_array=tilted,
        ),
        frequencies=environment.frequencies.copy(),
        maximum_modes=500,
        water_depth=float(environment.water_depths[-1]),
        roughness=np.zeros(2, dtype=np.float64),
        # A tiny positive value preserves ORCA's explicitly lossless water;
        # SNAP interprets exactly zero as a request for volume absorption.
        attenuation=np.asarray(
            [
                1.0e-30,
                sediment_attenuation,
                bottom_attenuation,
                0.0,
            ],
            dtype=np.float64,
        ),
        water_heights=environment.water_depths.copy(),
        water_speeds=environment.water_speeds.copy(),
        sediment_thickness=total_thickness,
        sediment_density=sediment_density,
        sediment_heights=np.asarray(sediment_depths, dtype=np.float64),
        sediment_speeds=np.asarray(sediment_speeds, dtype=np.float64),
        sediment_profile_densities=np.asarray(
            sediment_densities, dtype=np.float64
        ),
        sediment_profile_attenuations=np.asarray(
            sediment_attenuations, dtype=np.float64
        ),
        bottom_density=environment.halfspace.density,
        bottom_compressional_speed=environment.halfspace.compressional_speed,
        bottom_shear_speed=0.0,
        source_depths=np.asarray([environment.source_depth], dtype=np.float64),
        receiver_depths=environment.receiver_depths.copy(),
        receiver_ranges=environment.receiver_ranges_km * 1000.0,
        array_tilt=(
            np.sin(np.deg2rad(environment.array_tilt_degrees)) * length
            if tilted
            else 0.0
        ),
        receiver_range_offsets=np.zeros(receiver_count, dtype=np.float64),
        receiver_time_offsets=np.zeros(receiver_count, dtype=np.float64),
        array_x=np.zeros(receiver_count, dtype=np.float64),
        array_y=np.zeros(receiver_count, dtype=np.float64),
        array_shape=np.zeros(5, dtype=np.float64),
        multiple_geometry=np.zeros(4, dtype=np.float64),
        grain_size=None,
        source_factors=np.zeros(
            environment.frequencies.size, dtype=np.float64
        ),
        source_spectrum=np.zeros((0, 0), dtype=np.complex128),
        time_delay=0.0,
        error_variance=environment.error_variance,
        eof_coefficients=np.zeros(0, dtype=np.float64),
    )


def orca_spectral_observation_field(environment: OastEnvironment, frequency: float):
    """Retain ORCA's existing shared spectral branch and observation convention.

    This calls OAST. It is not ORCA's independent complex-root controller.
    """
    return -np.conjugate(oast_acoustic_field(environment, frequency))


class OrcaForwardModel:
    """ORCA field using shared real-mode and spectral Green-function kernels."""

    name = "orca"

    def __init__(
        self, environment: OrcaEnvironment, parameters: ParameterSpace
    ) -> None:
        self.environment = environment
        self.parameters = parameters

    def initialize(self) -> None:
        if self.environment.frequencies.size < 1:
            raise ValueError("ORCA requires at least one frequency")

    def predict(
        self, parameters: Sequence[float]
    ) -> npt.NDArray[np.complex128]:
        try:
            environment = self.environment.with_parameters(
                self.parameters, parameters
            )
        except ValueError as error:
            raise ForwardModelRejected(str(error)) from error
        response = np.empty(
            (
                environment.frequencies.size,
                environment.receiver_depths.size,
                environment.receiver_ranges_km.size,
            ),
            dtype=np.complex128,
        )
        has_elastic_input = (
            any(np.any(layer.shear_speed != 0.0) for layer in environment.bottom_layers)
            or environment.halfspace.shear_speed != 0.0
        )
        if (
            environment.options.elastic_guided_only
            and not environment.options.complex_roots
        ):
            raise ValueError(
                "ORCA elastic_guided_only requires complex_roots enabled"
            )
        if environment.options.elastic_guided_only and not has_elastic_input:
            raise ValueError(
                "ORCA elastic_guided_only requires an elastic bottom input"
            )
        if (
            environment.options.elastic_full_spectrum
            and not environment.options.complex_roots
        ):
            raise ValueError(
                "ORCA elastic_full_spectrum requires complex_roots enabled"
            )
        if environment.options.elastic_full_spectrum and not has_elastic_input:
            raise ValueError(
                "ORCA elastic_full_spectrum requires an elastic bottom input"
            )
        if (
            environment.options.elastic_guided_only
            and environment.options.elastic_full_spectrum
        ):
            raise ValueError(
                "ORCA elastic_guided_only and elastic_full_spectrum are mutually exclusive"
            )
        try:
            for frequency_index, frequency in enumerate(environment.frequencies):
                if environment.options.complex_roots:
                    if (
                        has_elastic_input
                        and environment.options.elastic_full_spectrum
                        and _orca_automatic_elastic_spectrum_supports_endpoints(
                            environment
                        )
                    ):
                        if (
                            environment.options.vertical_array
                            and environment.options.tilted_array
                            and environment.receiver_depths.size > 1
                        ):
                            length = (
                                environment.receiver_depths[-1]
                                - environment.receiver_depths[0]
                            )
                            offsets_km = (
                                np.sin(np.deg2rad(environment.array_tilt_degrees))
                                * length
                                * np.arange(environment.receiver_depths.size)
                                / (environment.receiver_depths.size - 1)
                            ) / 1000.0
                            for range_index, reference in enumerate(environment.receiver_ranges_km):
                                for receiver_index, offset_km in enumerate(offsets_km):
                                    one = deepcopy(environment)
                                    one.receiver_depths = np.asarray(
                                        [environment.receiver_depths[receiver_index]]
                                    )
                                    one.receiver_ranges_km = np.asarray(
                                        [float(reference) + float(offset_km)]
                                    )
                                    response[frequency_index, receiver_index, range_index] = (
                                        orca_elastic_spectrum_field(
                                            one, float(frequency)
                                        )[0, 0]
                                    )
                        else:
                            response[frequency_index] = orca_elastic_spectrum_field(
                                environment, float(frequency)
                            )
                        continue
                    if has_elastic_input and environment.options.elastic_guided_only:
                        if (
                            environment.options.vertical_array
                            and environment.options.tilted_array
                            and environment.receiver_depths.size > 1
                        ):
                            length = (
                                environment.receiver_depths[-1]
                                - environment.receiver_depths[0]
                            )
                            offsets_km = (
                                np.sin(np.deg2rad(environment.array_tilt_degrees))
                                * length
                                * np.arange(environment.receiver_depths.size)
                                / (environment.receiver_depths.size - 1)
                            ) / 1000.0
                            for range_index, reference in enumerate(environment.receiver_ranges_km):
                                for receiver_index, offset_km in enumerate(offsets_km):
                                    one = deepcopy(environment)
                                    one.receiver_depths = np.asarray(
                                        [environment.receiver_depths[receiver_index]]
                                    )
                                    one.receiver_ranges_km = np.asarray(
                                        [float(reference) + float(offset_km)]
                                    )
                                    response[frequency_index, receiver_index, range_index] = (
                                        orca_elastic_guided_field(
                                            one, float(frequency)
                                        )[0, 0]
                                    )
                        else:
                            response[frequency_index] = orca_elastic_guided_field(
                                environment, float(frequency)
                            )
                        continue
                    adapted = orca_to_oast(
                        environment,
                        float(frequency),
                        _allow_elastic_diagnostic=has_elastic_input,
                    )
                    if (
                        environment.options.vertical_array
                        and environment.options.tilted_array
                        and environment.receiver_depths.size > 1
                    ):
                        length = (
                            environment.receiver_depths[-1]
                            - environment.receiver_depths[0]
                        )
                        offsets = (
                            np.sin(np.deg2rad(environment.array_tilt_degrees))
                            * length
                            * np.arange(environment.receiver_depths.size)
                            / (environment.receiver_depths.size - 1)
                        )
                        for range_index, reference in enumerate(adapted.receiver_ranges):
                            for receiver_index, offset in enumerate(offsets):
                                one = deepcopy(adapted)
                                one.receiver_depths = np.asarray(
                                    [environment.receiver_depths[receiver_index]]
                                )
                                one.receiver_ranges = np.asarray([float(reference) + float(offset)])
                                response[frequency_index, receiver_index, range_index] = (
                                    oast_acoustic_field(
                                        one, float(frequency)
                                    )[0, 0]
                                )
                    else:
                        response[frequency_index] = oast_acoustic_field(
                            adapted, float(frequency)
                        )
                else:
                    adapted = orca_to_snap(environment)
                    modes = solve_snap_modes(adapted, float(frequency))
                    if modes.count == 0:
                        raise ForwardModelRejected(f"ORCA real-axis found no modes at {frequency:g} Hz")
                    response[frequency_index] = snap_modal_field(adapted, modes)
        except (ValueError, RuntimeError) as error:
            raise ForwardModelRejected(str(error)) from error
        if not np.all(np.isfinite(response)):
            raise ForwardModelRejected("ORCA produced a non-finite field")
        return response
