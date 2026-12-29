"""GAMA/GAMARAY input state with a fluid normal-mode fallback kernel."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import product
from math import comb
from typing import Any, Sequence

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, minimize_scalar
from scipy.special import i0e

from .legacy.eof import EofBasis
from .legacy.legacy_io import LegacyInputError, numeric_fields
from .legacy.options import LegacyOptions
from .legacy.parameters import ParameterSpace
from .oases import OasesLayer, acoustic_reflection_coefficient
from .base import ForwardModelRejected
from .snap import SnapEnvironment, SnapOptions, solve_snap_modes
from .snaprd import (
    SnapRdEnvironment,
    SnapRdSector,
    snaprd_adiabatic_field,
    solve_snaprd_sector_modes,
)


@dataclass(frozen=True)
class GamaOptions:
    source: str
    positive_gradients_only: bool = False
    vertical_tilt: bool = False
    horizontal_tilt: bool = False
    hilbert_envelope: bool = False
    bottom_speed_constraint: bool = False


@dataclass(frozen=True)
class GamaBoundaryScattering:
    """One of GAMARAY ``sscalc``'s analytic boundary-loss models.

    ``wind_speed`` is in knots for the three wind-driven models. For the
    ``uniform`` model, ``loss_db`` is the positive loss per boundary bounce.
    The historical loss-table model is intentionally separate because it
    requires a companion two-dimensional amplitude/phase table.
    """

    model: str = "none"
    wind_speed: float = 0.0
    loss_db: float = 0.0
    loss_table: "GamaBoundaryLossTable | None" = None


@dataclass(frozen=True)
class GamaBoundaryLossTable:
    """GAMARAY loss-table samples indexed by grazing angle and frequency."""

    angles_degrees: npt.NDArray[np.float64]
    frequencies: npt.NDArray[np.float64]
    loss_db: npt.NDArray[np.float64]
    phases_degrees: npt.NDArray[np.float64]


def parse_gama_options(text: str) -> GamaOptions:
    source = text.split("!", 1)[0].strip()
    vertical = "t" in source
    horizontal = "T" in source
    if vertical and horizontal:
        raise LegacyInputError(
            "GAMA cannot combine vertical and horizontal array tilt"
        )
    return GamaOptions(
        source=source,
        positive_gradients_only="p" in source,
        vertical_tilt=vertical,
        horizontal_tilt=horizontal,
        hilbert_envelope="h" in source,
        bottom_speed_constraint="z" in source,
    )


@dataclass
class GamaSector:
    length: float
    water_depth: float
    water_depths: npt.NDArray[np.float64]
    water_speeds: npt.NDArray[np.float64]
    sediment_thickness: float
    sediment_depths: npt.NDArray[np.float64]
    sediment_speeds: npt.NDArray[np.float64]
    sediment_densities: npt.NDArray[np.float64]
    attenuation: npt.NDArray[np.float64]
    gradient_g: npt.NDArray[np.float64]
    curvature_beta: npt.NDArray[np.float64]
    bottom_density: float
    bottom_compressional_speed: float
    bottom_shear_speed: float
    # Native YAML may optionally model finite P--SV sediment layers for the
    # ray boundary stack.  Legacy GAMA records do not carry these values, so
    # retain an empty default to preserve their fluid-sediment semantics.
    sediment_shear_speeds: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )
    sediment_shear_attenuations: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )
    # The compatibility field convention initializes RHO2(0) to 1.05. Keep
    # that water density with the sector instead of silently using the
    # unit-density convention of isolated analytic helpers.
    water_density: float = 1.05


@dataclass(frozen=True)
class GamaEigenray:
    """One geometric ray in a range-invariant water column."""

    image_depth: float
    surface_bounces: int
    bottom_bounces: int
    path_length: float
    travel_time: float
    grazing_angle: float
    turning_depth: float | None = None
    # An explicit sequence is needed once a turning point can occur between
    # boundary visits.  Empty retains the compact legacy image metadata.
    reflection_boundaries: tuple[float, ...] = ()
    turn_boundary_index: int = 0
    # ``record.f`` retains the stationary-phase count accumulated while RAYS
    # traced this branch.  Non-turning image paths retain the zero default.
    phase_stationary_points: int = 0


@dataclass(frozen=True)
class GamaCaustic:
    """A stationary point of one GAMARAY turning-ray range branch."""

    turning_depth: float
    horizontal_range: float
    travel_time: float
    path_length: float
    grazing_angle: float
    is_minimum: bool
    image_depth: float | None = None
    surface_bounces: int = 0
    bottom_bounces: int = 0
    reflection_boundaries: tuple[float, ...] = ()
    turn_boundary_index: int = 0
    # PWL slope changes can form a cusp extremum exactly at an SVP node.
    # ``None`` retains the smooth interior-layer construction.
    interface_index: int | None = None


@dataclass(frozen=True)
class GamaRaySpreading:
    """GAMARAY geometrical-spreading factor for one regular eigenray."""

    slowness: float
    range_derivative: float | None
    magnitude: float
    signed_magnitude: float
    range_derivative_status: str = "regular"


@dataclass(frozen=True)
class GamaBeamDisplacement:
    """Frequency-dependent GAMARAY boundary beam-displacement correction.

    ``range_offset`` and ``range_derivative`` are the native ``DELTA``
    ``r`` and ``dr`` values, converted from GAMARAY's km/s--s/km units to
    metres and SI horizontal-slowness units.  ``range_curvature`` is present
    for a fluid-fluid boundary, where the original routine supplies its
    analytic second derivative, and for a fluid-solid boundary, where the
    original ``bd2calc`` controller supplies an adaptive finite difference.
    """

    range_offset: float
    range_derivative: float
    range_curvature: float | None


@dataclass(frozen=True)
class GamaDiscontinuityAxis:
    """Global Snell-invariant samples bracketing water-column events.

    ``directions`` records whether an event is reached from the shallower
    source/receiver side, the deeper side, or both.  It retains the key
    ``DISCPNTS`` distinction needed when a later path family may traverse
    only one side of an SVP discontinuity.
    """

    slownesses: npt.NDArray[np.float64]
    discontinuity_slownesses: npt.NDArray[np.float64]
    directions: tuple[str, ...]


@dataclass(frozen=True)
class GamaBottomPath:
    """One finite-bottom traversal state used by GAMARAY ``SETBP``.

    ``interactions`` contains the even interaction counters ``NTTOT(0:N)``:
    index zero is the water--sediment interface and each following index is
    a finite sediment layer. A count of two means one complete down--up
    traversal. ``deepest_layer`` is zero for the ocean-only path and is the
    finite layer adjoining the substrate for every other path.

    This is deliberately geometric state only. The range, travel-time, and
    reflection-factor contribution of each finite layer are evaluated later
    by the global RAYS controller, rather than being approximated by the
    existing water-column/OASR path code.
    """

    deepest_layer: int
    interactions: tuple[int, ...]
    basement_bounces: int
    has_multiple_bounces: bool
    has_no_reflection_at_deepest_interface: bool


@dataclass(frozen=True)
class GamaWeakBottomPath:
    """One original ``MWEAK`` entry for a finite-bottom traversal state.

    ``minimum_range_index`` is the earliest receiver-range index at which a
    later dominated path must still be considered.  It is the original
    ``MWEAK(*,2)`` / ``KRMW`` value, not a physical range in metres.
    """

    bottom_path: GamaBottomPath
    minimum_range_index: int
    water_bottom_bounces: int


@dataclass(frozen=True)
class GamaRayAdmission:
    """Original ``FOUND`` cutoff/window decision for one regular ray."""

    accepted: bool
    weak: bool
    outside_time_window: bool
    beam_displacement_invalid: bool
    near_cutoff: bool
    cutoff_amplitude: float


@dataclass(frozen=True)
class GamaBottomPathGeometry:
    """Finite-bottom contribution of one ``GamaBottomPath`` at fixed ``a``.

    The range and derivative are the quantities accumulated by GAMARAY's
    ``RDRSUM`` before it searches regular rays and caustics. They exclude the
    water-column path and the frequency-dependent ``DELTA`` correction at
    the deepest material interface; those are separate terms in the original
    controller and must be merged only after they share one Snell axis.
    """

    horizontal_range: float
    range_derivative: float
    travel_time: float
    path_length: float


@dataclass(frozen=True)
class GamaFiniteBottomEigenray:
    """A regular GAMARAY ray with explicit finite-bottom traversals.

    Unlike ``GamaEigenray``, this retains the shared Snell invariant and the
    finite-bottom counter state. It is the non-turning, regular-ray building
    block for the native global ``RAYS`` controller; caustic replacement and
    bottom-interface beam displacement are intentionally not hidden here.
    """

    reflection_boundaries: tuple[float, ...]
    bottom_path: GamaBottomPath
    slowness: float
    horizontal_range: float
    range_derivative: float
    travel_time: float
    path_length: float
    grazing_angle: float
    # Index of the open DISCPNTS interval containing the regular root.  It
    # is absent for compatibility constructors and for synthetic caustic
    # representatives, but native path scans populate it for controller
    # ordering/provenance.
    discontinuity_interval: int | None = None
    # Finite-bottom regular roots have no water-column turning point.  Keep
    # this explicit because their response shares the RAYCALC phase kernel
    # with ``GamaEigenray``.
    phase_stationary_points: int = 0


@dataclass(frozen=True)
class GamaFiniteBottomRegularContribution:
    """One regular finite-bottom ray retained by the native ``FOUND`` gate.

    This is diagnostic state rather than a new public propagation result.
    It records the regular roots that survive GAMARAY's amplitude/time
    admission controller before caustic pairing or refracting-water paths
    are combined into the returned transfer field.
    """

    frequency_index: int
    receiver_depth_index: int
    receiver_range_index: int
    ray: GamaFiniteBottomEigenray
    response: complex


@dataclass(frozen=True)
class GamaFiniteBottomControllerStatistics:
    """Read-only accounting for one native finite-bottom ``RAYS`` run.

    Counts are after expansion of ``PATHFIL`` ocean paths into ``SETBP``
    material states.  They make it possible to verify that the historical
    ``MRMIN`` and ``MWEAK`` gates prune later weak path families, rather than
    inferring controller behaviour from an unchanged summed field.
    """

    generated_path_states: int
    evaluated_path_states: int
    skipped_by_next_bounce_floor: int
    skipped_by_weak_path_floor: int
    evaluated_range_states: int
    maximum_evaluated_bottom_bounces: int


@dataclass(frozen=True)
class GamaFiniteBottomCaustic:
    """One stationary regular finite-bottom ``R(a)`` branch point."""

    reflection_boundaries: tuple[float, ...]
    bottom_path: GamaBottomPath
    slowness: float
    horizontal_range: float
    travel_time: float
    path_length: float
    is_minimum: bool
    # Native RDRSUM/LOMA provenance for later RAYS/MAXUP scheduling.
    discontinuity_interval: int | None = None


@dataclass(frozen=True)
class GamaFiniteBottomCausticPair:
    """Two regular rays bracketing one finite-bottom stationary branch."""

    caustic: GamaFiniteBottomCaustic
    horizontal_range: float
    first_ray: GamaFiniteBottomEigenray
    second_ray: GamaFiniteBottomEigenray
    first_spreading: GamaRaySpreading
    second_spreading: GamaRaySpreading


@dataclass(frozen=True)
class GamaGlobalCausticEvent:
    """One ordered RAYS caustic event, independent of its path family.

    Within one ``PATHFIL``/``SETBP`` state, GAMARAY orders a list by the
    common Snell-invariant scan interval and then its stationary range.  The
    environment-level controller additionally preserves the outer PATHFIL
    and SETBP loop indices.  Water-only and finite-bottom branches retain
    different geometric state, so this wrapper deliberately stores the
    source object instead of flattening it.
    """

    family: str
    discontinuity_interval: int | None
    slowness: float | None
    horizontal_range: float
    travel_time: float
    caustic: GamaCaustic | GamaFiniteBottomCaustic
    # ``RAYS`` visits one ``PATHFIL`` ocean path and then its ``SETBP``
    # material states.  These indices are absent from the generic merge API,
    # but environment discovery records them so a field controller can retain
    # original append order instead of globally grouping water and bottom
    # caustics by type.
    controller_path_index: int | None = None
    controller_state_index: int | None = None


def gama_global_caustic_events(
    water_caustics: Sequence[GamaCaustic] = (),
    finite_bottom_caustics: Sequence[GamaFiniteBottomCaustic] = (),
) -> tuple[GamaGlobalCausticEvent, ...]:
    """Merge native water and finite-bottom stationary events deterministically.

    The result is a scheduling primitive only: it does not replace the
    family-specific Airy/shadow evaluation.  A missing water interval sorts
    before explicit finite-bottom intervals, matching the historical scan's
    initial water-column pass; ties retain input order so PATHFIL discovery
    order is never lost.
    """

    events: list[GamaGlobalCausticEvent] = []
    for caustic in water_caustics:
        events.append(GamaGlobalCausticEvent(
            family="water",
            discontinuity_interval=None,
            slowness=None,
            horizontal_range=float(caustic.horizontal_range),
            travel_time=float(caustic.travel_time),
            caustic=caustic,
        ))
    for caustic in finite_bottom_caustics:
        events.append(GamaGlobalCausticEvent(
            family="finite_bottom",
            discontinuity_interval=caustic.discontinuity_interval,
            slowness=float(caustic.slowness),
            horizontal_range=float(caustic.horizontal_range),
            travel_time=float(caustic.travel_time),
            caustic=caustic,
        ))
    return tuple(sorted(
        events,
        key=lambda event: (
            -1 if event.discontinuity_interval is None else event.discontinuity_interval,
            event.horizontal_range,
            event.travel_time,
        ),
    ))


def gama_bottom_path_states(
    bottom_bounces: int,
    maximum_traversals: Sequence[int],
    mismatches: Sequence[int],
) -> tuple[GamaBottomPath, ...]:
    """Enumerate GAMARAY finite-bottom states with ``SETBP`` semantics.

    ``bottom_bounces`` is the number of water-bottom contacts of an already
    selected ocean path. ``maximum_traversals[j]`` is the historical user
    option for finite layer ``j + 1``: the maximum number of complete
    down--up traversals *per water-bottom contact*. ``mismatches`` has one
    entry for the water--sediment interface and one for each finite-layer
    lower interface. Its values are the original ``MISMCH`` flags: ``1``
    marks an impedance mismatch, ``0`` a material-continuous interface, and
    ``-1`` a material- and gradient-continuous interface.

    The returned order is the original controller's shallow-to-deep path
    enumeration. Weak-path pruning, which needs range-dependent amplitude
    history from ``RAYS``, intentionally stays outside this deterministic
    state generator.
    """

    if isinstance(bottom_bounces, bool) or bottom_bounces < 0:
        raise ValueError("GAMA bottom-bounce count must be a non-negative integer")
    if int(bottom_bounces) != bottom_bounces:
        raise ValueError("GAMA bottom-bounce count must be an integer")
    bounce_count = int(bottom_bounces)
    traversal_limits = tuple(maximum_traversals)
    mismatch_flags = tuple(mismatches)
    if len(mismatch_flags) != len(traversal_limits) + 1:
        raise ValueError(
            "GAMA bottom mismatch flags need the water interface plus one per layer"
        )
    for value in traversal_limits:
        if isinstance(value, bool) or int(value) != value or value <= 0:
            raise ValueError("GAMA maximum traversals must be positive integers")
    if any(flag not in (-1, 0, 1) for flag in mismatch_flags):
        raise ValueError("GAMA mismatch flags must be -1, 0, or 1")

    water_interactions = 2 * bounce_count
    paths = [
        GamaBottomPath(
            deepest_layer=0,
            interactions=(water_interactions,),
            basement_bounces=bounce_count,
            has_multiple_bounces=water_interactions > 2,
            has_no_reflection_at_deepest_interface=mismatch_flags[0] <= 0,
        )
    ]

    # ``SETBP`` increments the deepest counter first, then carries into the
    # next shallower layer. ``product`` with the shallowest layer first has
    # exactly that order. Counters are even because every finite-layer visit
    # is a complete down--up traversal.
    for deepest_layer in range(1, len(traversal_limits) + 1):
        if mismatch_flags[deepest_layer] == -1:
            # A fully continuous interface cannot be a deepest reflector;
            # rays reaching it are generated with the next eligible depth.
            continue
        values = tuple(
            range(2, 2 * bounce_count * traversal_limits[layer - 1] + 1, 2)
            for layer in range(1, deepest_layer + 1)
        )
        if any(not value for value in values):
            continue
        for finite_interactions in product(*values):
            interactions = (water_interactions, *finite_interactions)
            # At a no-mismatch interface, a reflection would be unphysical.
            # The two adjacent traversal counters must therefore match.
            if any(
                mismatch_flags[interface] <= 0
                and interactions[interface] != interactions[interface + 1]
                for interface in range(deepest_layer)
            ):
                continue
            paths.append(
                GamaBottomPath(
                    deepest_layer=deepest_layer,
                    interactions=interactions,
                    basement_bounces=interactions[-1] // 2,
                    has_multiple_bounces=any(count > 2 for count in interactions),
                    has_no_reflection_at_deepest_interface=(
                        mismatch_flags[deepest_layer] <= 0
                    ),
                )
            )
    return tuple(paths)


def gama_finite_bottom_ocean_paths(
    water_depth: float,
    source_depth: float,
    receiver_depth: float,
    maximum_bottom_bounces: int,
) -> tuple[tuple[float, ...], ...]:
    """Return ``PATHFIL``-ordered water-boundary paths for ``RAYS``.

    ``PATHFIL`` expands its ``KB`` control as the number of *bottom*
    contacts, not as the total number of surface and bottom visits.  For each
    positive bottom count it emits four alternating water paths.  The two
    middle paths exchange discovery order when the receiver lies above the
    source; this matters because ``SONIFY`` is append-order based rather
    than a global nearest-neighbour search.

    The direct and one-surface-reflection water paths precede the bottom
    families, matching the ``KB1=0`` branch in the original routine.
    """

    if not np.isfinite(water_depth) or water_depth <= 0.0:
        raise ValueError("GAMA finite-bottom paths need positive water depth")
    if not np.isfinite(source_depth) or not 0.0 <= source_depth <= water_depth:
        raise ValueError("GAMA finite-bottom source depth lies outside water")
    if not np.isfinite(receiver_depth) or not 0.0 <= receiver_depth <= water_depth:
        raise ValueError("GAMA finite-bottom receiver depth lies outside water")
    if isinstance(maximum_bottom_bounces, bool) or (
        int(maximum_bottom_bounces) != maximum_bottom_bounces
    ):
        raise ValueError("GAMA finite-bottom bounce limit must be an integer")
    if maximum_bottom_bounces < 0:
        raise ValueError("GAMA finite-bottom bounce limit must be non-negative")

    top = 0.0
    bottom = float(water_depth)
    paths: list[tuple[float, ...]] = [(), (top,)]
    source_is_shallower = source_depth < receiver_depth
    for bottom_bounces in range(1, int(maximum_bottom_bounces) + 1):
        # ``traduc('d', KB-1, KB)``, then the three equal-/one-extra-top
        # paths in ``pathfil.f``. Every path has exactly ``bottom_bounces``
        # bottom visits; the last one has one extra surface visit.
        bottom_first = tuple(
            bottom if index % 2 == 0 else top
            for index in range(2 * bottom_bounces - 1)
        )
        top_first = tuple(
            top if index % 2 == 0 else bottom
            for index in range(2 * bottom_bounces)
        )
        bottom_then_top = tuple(
            bottom if index % 2 == 0 else top
            for index in range(2 * bottom_bounces)
        )
        top_extra = tuple(
            top if index % 2 == 0 else bottom
            for index in range(2 * bottom_bounces + 1)
        )
        paths.append(bottom_first)
        if source_is_shallower:
            paths.extend((top_first, bottom_then_top))
        else:
            paths.extend((bottom_then_top, top_first))
        paths.append(top_extra)
    return tuple(paths)


def gama_newrdep_receiver_depth(
    source_depth: float,
    receiver_depth: float,
    surface_sound_speed: float,
    maximum_frequency: float,
) -> float:
    """Apply GAMARAY ``NEWRDEP``'s equal-depth caustic regularization.

    The original driver moves a receiver that exactly coincides with the
    source by one percent of the shortest surface-water wavelength before it
    rebuilds the layer/path state.  This prevents the symmetric geometry from
    hiding horizontal caustics.  The shifted coordinate is internal to ray
    tracing; callers should retain their requested receiver coordinate in
    output metadata.
    """

    values = (source_depth, receiver_depth, surface_sound_speed, maximum_frequency)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("GAMA NEWRDEP depth regularization inputs must be finite")
    if source_depth < 0.0 or receiver_depth < 0.0:
        raise ValueError("GAMA NEWRDEP depths cannot be negative")
    if surface_sound_speed <= 0.0 or maximum_frequency <= 0.0:
        raise ValueError("GAMA NEWRDEP needs positive sound speed and frequency")
    if source_depth != receiver_depth:
        return float(receiver_depth)
    tolerance = surface_sound_speed / maximum_frequency / 100.0
    return float(receiver_depth - tolerance if receiver_depth > tolerance else receiver_depth + tolerance)


def gama_weak_bottom_path_record(
    path: GamaBottomPath,
    *,
    strong_range_indices: Sequence[int] = (),
    weak_range_indices: Sequence[int] = (),
    current_minimum_range_index: int = 0,
) -> GamaWeakBottomPath | None:
    """Create the ``RAYS`` weak-path record from one traced path's outcomes.

    ``FOUND`` classifies individual receiver-range roots as strong or weak.
    This helper ports the subsequent ``KRMIN/KRWEAK -> KRMW`` reduction and
    the special ``SETBP`` exclusions before a record enters ``MWEAK``.  It
    deliberately accepts *indices* because GAMA's pruning is performed on
    its ordered receiver range list rather than on metric distance.
    """

    strong = tuple(int(value) for value in strong_range_indices)
    weak = tuple(int(value) for value in weak_range_indices)
    if current_minimum_range_index < 0:
        raise ValueError("GAMA weak-path current range index cannot be negative")
    if any(value < 0 for value in (*strong, *weak)):
        raise ValueError("GAMA weak-path range indices cannot be negative")
    if strong:
        minimum = min(min(strong), max(weak)) if weak else min(strong)
    elif weak:
        minimum = max(weak)
    else:
        return None
    if minimum <= current_minimum_range_index:
        return None
    # ``ndp=0`` never enters MWEAK.  Nor do exactly uniform counter vectors:
    # they have one multipath and can be unexpectedly weaker than their
    # neighbors (the original explicit `goto 144` exception).
    if path.deepest_layer == 0 or all(
        value == path.interactions[0] for value in path.interactions[1:]
    ):
        return None
    return GamaWeakBottomPath(
        bottom_path=path,
        minimum_range_index=minimum,
        water_bottom_bounces=path.interactions[0] // 2,
    )


def gama_found_ray_admission(
    amplitude: float,
    travel_time: float,
    *,
    maximum_amplitude: float,
    earliest_time: float = 0.0,
    cutoff_db: float = 60.0,
    time_window: float | None = None,
    beam_displacement_ratio: float = 0.0,
) -> GamaRayAdmission:
    """Port ``FOUND``'s amplitude/window retention decision.

    ``maximum_amplitude`` is GAMA's current per-receiver ``DBMAX`` (despite
    its historical name it stores linear amplitude).  A zero maximum admits
    the first ray unconditionally; subsequent rays are retained only above
    ``DBMAX * 10**(-CUTDB/20)``.  The ``near_cutoff`` flag implements the
    original six-dB safety margin, ``2 * RAYMAG > RAYCUT``, used when forming
    the later ``MWEAK`` range floor.
    """

    if (
        not np.isfinite(amplitude)
        or amplitude < 0.0
        or not np.isfinite(travel_time)
        or travel_time < 0.0
        or not np.isfinite(maximum_amplitude)
        or maximum_amplitude < 0.0
        or not np.isfinite(earliest_time)
        or earliest_time < 0.0
        or not np.isfinite(cutoff_db)
        or cutoff_db < 0.0
        or (time_window is not None and (
            not np.isfinite(time_window) or time_window < 0.0
        ))
        or not np.isfinite(beam_displacement_ratio)
    ):
        raise ValueError("GAMA FOUND cutoff inputs are invalid")
    cutoff = float(maximum_amplitude * 10.0 ** (-cutoff_db / 20.0))
    beam_displacement_invalid = beam_displacement_ratio < -0.5
    weak = (
        (maximum_amplitude > 0.0 and amplitude < cutoff)
        or beam_displacement_invalid
    )
    outside = time_window is not None and travel_time > earliest_time + time_window
    return GamaRayAdmission(
        accepted=not weak and not outside,
        weak=weak,
        outside_time_window=outside,
        beam_displacement_invalid=beam_displacement_invalid,
        near_cutoff=2.0 * amplitude > cutoff,
        cutoff_amplitude=cutoff,
    )


def gama_next_bottom_bounce_minimum_range_index(
    current_minimum_range_index: int | None,
    *,
    receiver_range_index: int,
    range_count: int,
    admission: GamaRayAdmission,
) -> int:
    """Update GAMARAY ``MRMIN(NBOT+1)`` after one evaluated ray.

    ``FOUND`` records the first strong receiver range for the next number of
    water-bottom bounces.  A rejected ray sets the original sentinel
    ``MMR2 + 1``; it only disables that next path family when no earlier
    strong arrival has superseded it.  Indices are zero-based here, therefore
    ``range_count`` is the sentinel rather than Fortran's ``MMR2 + 1``.
    """

    if receiver_range_index < 0 or receiver_range_index >= range_count:
        raise ValueError("GAMA MRMIN receiver range index is out of bounds")
    if current_minimum_range_index is not None and (
        current_minimum_range_index < 0
        or current_minimum_range_index > range_count
    ):
        raise ValueError("GAMA MRMIN range index is out of bounds")
    candidate = receiver_range_index if admission.accepted else range_count
    return candidate if current_minimum_range_index is None else min(
        current_minimum_range_index, candidate
    )


def gama_maxup_envelope(
    maximum_amplitude: float,
    earliest_time: float,
    characteristics: Sequence[tuple[float, float]],
) -> tuple[float, float]:
    """Return the ``MAXUP`` envelope after one completed ray batch.

    ``MAXUP`` considers every newly recorded, non-weak ray before the next
    ``RAYS`` interval is searched.  Its two state values are the maximum
    linear ray magnitude and the minimum travel time.  ``earliest_time`` may
    be infinity before the first accepted ray.
    """

    if not np.isfinite(maximum_amplitude) or maximum_amplitude < 0.0:
        raise ValueError("GAMA MAXUP maximum amplitude is invalid")
    if not (np.isfinite(earliest_time) or np.isposinf(earliest_time)):
        raise ValueError("GAMA MAXUP earliest time is invalid")
    maximum = float(maximum_amplitude)
    earliest = float(earliest_time)
    for travel_time, amplitude in characteristics:
        if (
            not np.isfinite(travel_time)
            or travel_time < 0.0
            or not np.isfinite(amplitude)
            or amplitude < 0.0
        ):
            raise ValueError("GAMA MAXUP ray characteristics are invalid")
        maximum = max(maximum, float(amplitude))
        earliest = min(earliest, float(travel_time))
    return maximum, earliest


def gama_weak_bottom_path_start_index(
    path: GamaBottomPath,
    weak_paths: Sequence[GamaWeakBottomPath],
    *,
    initial_minimum_range_index: int = 0,
) -> int:
    """Return the original ``SETBP`` lower range index for ``path``.

    This ports the dominance tests around lines 103--138 of ``setbp.f``.
    Each qualifying weak path raises ``MMR0`` to its saved ``KRMW`` value,
    allowing the caller to avoid tracing receiver ranges where the candidate
    path is already known to be weak.  The result is a conservative start
    index; it never drops below the caller's current ocean-path floor.
    """

    if initial_minimum_range_index < 0:
        raise ValueError("GAMA weak-path initial range index cannot be negative")
    floor = int(initial_minimum_range_index)
    for weak in reversed(tuple(weak_paths)):
        reference = weak.bottom_path
        if path.deepest_layer != reference.deepest_layer:
            continue
        if path.interactions[0] // 2 != weak.water_bottom_bounces:
            continue
        dominated = True
        # Original Fortran loops over the strictly interior counters first.
        for index in range(1, path.deepest_layer):
            current = path.interactions[index]
            prior = reference.interactions[index]
            if current < prior:
                dominated = False
                break
            if current > prior and (
                prior < reference.interactions[index - 1]
                or prior < reference.interactions[index + 1]
            ):
                dominated = False
                break
        if not dominated:
            continue
        last = path.deepest_layer
        if path.interactions[0] < reference.interactions[0]:
            continue
        if (
            path.interactions[0] > reference.interactions[0]
            and reference.interactions[0] < reference.interactions[1]
        ):
            continue
        if last:
            if path.interactions[last] < reference.interactions[last]:
                continue
            if (
                path.interactions[last] > reference.interactions[last]
                and reference.interactions[last] < reference.interactions[last - 1]
            ):
                continue
        floor = max(floor, weak.minimum_range_index)
    return floor


def gama_pwl_bottom_mismatch_flags(
    water_bottom_speed: float,
    water_density: float,
    sediment_depths: npt.ArrayLike,
    sediment_speeds: npt.ArrayLike,
    sediment_densities: npt.ArrayLike,
    substrate_speed: float,
    substrate_density: float,
    *,
    speed_tolerance: float = 5.0e-2,
    density_tolerance: float = 1.0e-8,
    gradient_tolerance: float = 5.0e-2,
) -> tuple[int, ...]:
    """Construct GAMARAY ``MISMCH`` flags for one native PWL bottom.

    PWL profile nodes share their P speed and density between neighbouring
    layers, so an interior interface has an impedance mismatch only when a
    native caller represents a material jump outside this node model. The
    remaining distinction is gradient continuity: a continuous PWL slope
    gives ``-1`` and otherwise gives ``0``. The water interface is never
    ``-1``, matching the reference profile-reader safeguard.
    """

    depths, speeds = _gama_validate_stratified_profile(
        sediment_depths, sediment_speeds
    )
    densities = np.asarray(sediment_densities, dtype=np.float64)
    scalars = (
        water_bottom_speed,
        water_density,
        substrate_speed,
        substrate_density,
        speed_tolerance,
        density_tolerance,
        gradient_tolerance,
    )
    if (
        densities.shape != depths.shape
        or np.any(densities <= 0.0)
        or not all(np.isfinite(value) for value in scalars)
        or water_bottom_speed <= 0.0
        or water_density <= 0.0
        or substrate_speed <= 0.0
        or substrate_density <= 0.0
        or speed_tolerance < 0.0
        or density_tolerance < 0.0
        or gradient_tolerance < 0.0
    ):
        raise ValueError("GAMA PWL bottom mismatch inputs must be finite and positive")
    if not np.isclose(depths[0], 0.0, rtol=0.0, atol=1.0e-12):
        raise ValueError("GAMA PWL bottom depths must start at zero")

    def material_matches(
        first_speed: float, first_density: float,
        second_speed: float, second_density: float,
    ) -> bool:
        return (
            abs(first_speed - second_speed) <= speed_tolerance
            and abs(first_density - second_density) <= density_tolerance
        )

    gradients = np.diff(speeds) / np.diff(depths)
    flags = [
        0
        if material_matches(
            water_bottom_speed, water_density, float(speeds[0]), float(densities[0])
        )
        else 1
    ]
    for interface in range(1, depths.size - 1):
        flags.append(
            -1
            if abs(gradients[interface - 1] - gradients[interface])
            < gradient_tolerance
            else 0
        )
    if material_matches(
        float(speeds[-1]), float(densities[-1]), substrate_speed, substrate_density
    ):
        flags.append(-1 if abs(gradients[-1]) < gradient_tolerance else 0)
    else:
        flags.append(1)
    return tuple(flags)


def gama_sector_pwl_bottom_mismatch_flags(
    sector: GamaSector,
    *,
    water_density: float | None = None,
) -> tuple[int, ...]:
    """Build native PWL ``MISMCH`` flags directly from a ``GamaSector``."""

    if sector.sediment_thickness <= 0.0:
        return ()
    depths = np.asarray(sector.sediment_depths, dtype=np.float64)
    if not np.isclose(depths[-1], sector.sediment_thickness):
        raise ValueError("GAMA sector sediment profile does not reach its thickness")
    density = sector.water_density if water_density is None else water_density
    return gama_pwl_bottom_mismatch_flags(
        float(sector.water_speeds[-1]),
        density,
        depths,
        sector.sediment_speeds,
        sector.sediment_densities,
        sector.bottom_compressional_speed,
        sector.bottom_density,
    )


def gama_bottom_path_geometry(
    path: GamaBottomPath,
    sediment_depths: npt.ArrayLike,
    sediment_speeds: npt.ArrayLike,
    slowness: float,
) -> GamaBottomPathGeometry:
    """Evaluate a finite-bottom PWL path's native ``RDRSUM`` geometry.

    ``sediment_depths`` begin at zero and hold every finite-layer interface;
    ``sediment_speeds`` specifies the P speed at those same nodes. The
    function mirrors the non-turning linear ``RDRLAY`` branch. A path whose
    Snell invariant turns in, or is reflected before entering, a selected
    finite layer is rejected because the global discontinuity controller must
    split that branch before this sum is formed.
    """

    depths, speeds = _gama_validate_stratified_profile(
        sediment_depths, sediment_speeds
    )
    if not np.isclose(depths[0], 0.0, rtol=0.0, atol=1.0e-12):
        raise ValueError("GAMA finite-bottom depths must start at zero")
    if not np.isfinite(slowness) or slowness < 0.0:
        raise ValueError("GAMA bottom-path slowness must be finite and non-negative")
    if path.deepest_layer < 0 or path.deepest_layer > depths.size - 1:
        raise ValueError("GAMA bottom path reaches outside the finite sediment")
    if len(path.interactions) != path.deepest_layer + 1:
        raise ValueError("GAMA bottom path interaction counters are inconsistent")
    if any(count < 0 or count % 2 for count in path.interactions):
        raise ValueError("GAMA bottom path interaction counters must be non-negative even integers")

    return _gama_bottom_path_geometry_validated(path, depths, speeds, slowness)


def _gama_bottom_path_geometry_validated(
    path: GamaBottomPath,
    depths: npt.NDArray[np.float64],
    speeds: npt.NDArray[np.float64],
    slowness: float,
) -> GamaBottomPathGeometry:
    """Accumulate a bottom path after its invariant inputs were validated.

    Root scans evaluate this function hundreds of times with the same path and
    PWL arrays. Keeping validation at their setup boundary avoids changing the
    geometry formula while removing repeated array-wide checks from ``RDRSUM``
    trial points.
    """

    horizontal = 0.0
    derivative = 0.0
    travel_time = 0.0
    path_length = 0.0
    for layer in range(1, path.deepest_layer + 1):
        thickness = float(depths[layer] - depths[layer - 1])
        entry_speed = float(speeds[layer - 1])
        exit_speed = float(speeds[layer])
        multiplicity = path.interactions[layer]
        try:
            layer_range, layer_derivative, layer_time, layer_length = (
                _gama_pwl_nonturning_layer_geometry(
                    thickness, entry_speed, exit_speed, slowness
                )
            )
        except ValueError as error:
            raise ValueError("GAMA bottom path turns before its deepest interface") from error
        horizontal += multiplicity * layer_range
        derivative += multiplicity * layer_derivative
        travel_time += multiplicity * layer_time
        path_length += multiplicity * layer_length
    return GamaBottomPathGeometry(
        horizontal_range=float(horizontal),
        range_derivative=float(derivative),
        travel_time=float(travel_time),
        path_length=float(path_length),
    )


def gama_bottom_path_geometry_with_beam_displacement(
    path: GamaBottomPath,
    sediment_depths: npt.ArrayLike,
    sediment_speeds: npt.ArrayLike,
    sediment_densities: npt.ArrayLike,
    slowness: float,
    frequency: float,
    *,
    substrate_speed: float,
    substrate_density: float,
    substrate_shear_speed: float = 0.0,
) -> GamaBottomPathGeometry:
    """Add GAMARAY ``DELTA`` to a traversed finite-bottom PWL path.

    ``RDRLAY`` contributes the geometric interior of every finite layer.
    When the deepest layer remains P-propagating but the substrate is
    evanescent, historical ``RDRCALC`` adds one ``DELTA`` displacement per
    complete down--up traversal of that layer. This evaluates the correction
    directly at ``frequency`` rather than relying on the legacy reference-
    frequency interpolation bookkeeping.
    """

    depths, speeds = _gama_validate_stratified_profile(
        sediment_depths, sediment_speeds
    )
    if not np.isclose(depths[0], 0.0, rtol=0.0, atol=1.0e-12):
        raise ValueError("GAMA finite-bottom depths must start at zero")
    if not np.isfinite(slowness) or slowness < 0.0:
        raise ValueError("GAMA bottom-path slowness must be finite and non-negative")
    if path.deepest_layer < 0 or path.deepest_layer > depths.size - 1:
        raise ValueError("GAMA bottom path reaches outside the finite sediment")
    if len(path.interactions) != path.deepest_layer + 1:
        raise ValueError("GAMA bottom path interaction counters are inconsistent")
    if any(count < 0 or count % 2 for count in path.interactions):
        raise ValueError("GAMA bottom path interaction counters must be non-negative even integers")
    geometry = _gama_bottom_path_geometry_validated(
        path, depths, speeds, slowness
    )
    densities = np.asarray(sediment_densities, dtype=np.float64)
    if densities.shape != depths.shape or np.any(densities <= 0.0):
        raise ValueError("GAMA bottom beam displacement needs positive layer densities")
    if (
        not np.isfinite(substrate_speed)
        or not np.isfinite(substrate_density)
        or not np.isfinite(substrate_shear_speed)
        or substrate_speed <= 0.0
        or substrate_density <= 0.0
        or substrate_shear_speed < 0.0
    ):
        raise ValueError("GAMA bottom beam displacement substrate is invalid")
    if path.deepest_layer == 0:
        return geometry
    upper_speed = float(speeds[path.deepest_layer])
    upper_density = float(densities[path.deepest_layer])
    # The public DELTA routine enforces exactly the original propagating-
    # upper/evanescent-lower branch guard. Outside it there is no correction.
    if not (slowness * upper_speed < 1.0 and slowness * substrate_speed > 1.0):
        return geometry
    displacement = gama_fluid_beam_displacement(
        slowness,
        frequency,
        upper_density=upper_density,
        upper_compressional_speed=upper_speed,
        lower_density=substrate_density,
        lower_compressional_speed=substrate_speed,
        lower_shear_speed=substrate_shear_speed,
    )
    traversals = path.interactions[path.deepest_layer] / 2.0
    return GamaBottomPathGeometry(
        horizontal_range=geometry.horizontal_range + traversals * displacement.range_offset,
        range_derivative=(
            geometry.range_derivative + traversals * displacement.range_derivative
        ),
        travel_time=geometry.travel_time,
        path_length=geometry.path_length,
    )


def _gama_lossless_pp_interface_coefficients(
    slowness: float,
    upper_compressional_speed: float,
    upper_shear_speed: float,
    upper_density: float,
    lower_compressional_speed: float,
    lower_shear_speed: float,
    lower_density: float,
    *,
    upper_compressional_attenuation: float = 0.0,
    upper_shear_attenuation: float = 0.0,
    lower_compressional_attenuation: float = 0.0,
    lower_shear_attenuation: float = 0.0,
) -> tuple[complex, complex]:
    """Port P-P ``RTC_CALC`` reflection/transmission at one interface."""

    values = (
        slowness,
        upper_compressional_speed,
        upper_shear_speed,
        upper_density,
        lower_compressional_speed,
        lower_shear_speed,
        lower_density,
        upper_compressional_attenuation,
        upper_shear_attenuation,
        lower_compressional_attenuation,
        lower_shear_attenuation,
    )
    if (
        not all(np.isfinite(value) for value in values)
        or slowness <= 0.0
        or upper_compressional_speed <= 0.0
        or lower_compressional_speed <= 0.0
        or upper_shear_speed < 0.0
        or lower_shear_speed < 0.0
        or upper_density <= 0.0
        or lower_density <= 0.0
    ):
        raise ValueError("GAMA interface materials need positive finite P/density values")

    def outgoing_root(value: complex) -> complex:
        root = np.sqrt(complex(value))
        return complex(float(root.real), abs(float(root.imag)))

    cp1 = float(upper_compressional_speed)
    cp2 = float(lower_compressional_speed)
    cs1 = float(upper_shear_speed)
    cs2 = float(lower_shear_speed)
    density_ratio = float(lower_density / upper_density)
    fax1 = -np.log(10.0) / (20000.0 * 2.0 * np.pi)
    upper_loss_factor = upper_compressional_attenuation * cp1
    p2_ratio = (
        (cp1 / cp2)
        * (1.0 + 1j * (upper_loss_factor - lower_compressional_attenuation * cp2) * fax1)
    ) ** 2
    s1_ratio = (
        (cp1 / max(1.0e-6, cs1))
        * (1.0 + 1j * (upper_loss_factor - upper_shear_attenuation * cs1) * fax1)
    ) ** 2
    s2_ratio = (
        (cp1 / max(1.0e-6, cs2))
        * (1.0 + 1j * (upper_loss_factor - lower_shear_attenuation * cs2) * fax1)
    ) ** 2
    costh1 = cp1 * slowness
    costh1sq = costh1**2
    qp1 = outgoing_root(1.0 - costh1sq)
    qp2 = outgoing_root(p2_ratio - costh1sq)
    psip1 = qp1 / costh1
    psip2 = qp2 / costh1
    if cs1 == 0.0 and cs2 == 0.0:
        first = density_ratio * psip1
        denominator = first + psip2
        reflection = (first - psip2) / denominator
        return complex(reflection), complex(1.0 + reflection)
    if cs1 == 0.0:
        cs2sq = cs2**2
        psis2 = outgoing_root(s2_ratio - costh1sq) / costh1
        first = slowness**2 * (psis2**2 - 1.0)
        left = psip1 * first**2
        middle = 4.0 * psip1 * psip2 * psis2 * slowness**4
        right = psip2 / (cs2sq**2 * density_ratio)
        denominator = left + middle + right
        return (
            complex((left + middle - right) / denominator),
            complex(2.0 * first * psip1 / (denominator * cs2sq)),
        )
    if cs2 == 0.0:
        cs1sq = cs1**2
        psis1 = outgoing_root(s1_ratio - costh1sq) / costh1
        first = 4.0 * psip1 * psip2 * psis1 * slowness**4
        middle = density_ratio * psip1 / cs1sq**2
        right_term = slowness**2 * (psis1**2 - 1.0)
        right = psip2 * right_term**2
        denominator = first + middle + right
        return (
            complex((first + middle - right) / denominator),
            complex(2.0 * cs1sq * middle * right_term / denominator),
        )
    cs1sq = cs1**2
    cs2sq = cs2**2
    psis1 = outgoing_root(s1_ratio - costh1sq) / costh1
    psis2 = outgoing_root(s2_ratio - costh1sq) / costh1
    q = 2.0 * (cs1sq - density_ratio * cs2sq) * slowness**2
    qpr2 = q + density_ratio
    r1mq = 1.0 - q
    left1 = qpr2 * psip1
    left2 = 1.0 - density_ratio - q
    left3 = r1mq * psip2
    left4 = -q * psip2 * psis1
    right1 = q * psis2 * psip1
    right2 = r1mq * psis2
    right3 = -left2
    right4 = qpr2 * psis1
    left24 = left2 + left4
    right24 = right2 + right4
    denominator = (left1 + left3) * right24 - left24 * (right1 + right3)
    return (
        complex(((left1 - left3) * right24 - left24 * (right1 - right3)) / denominator),
        complex(2.0 * density_ratio * psip1 * right24 / denominator),
    )


def gama_plane_wave_pp_interface_coefficients(
    slowness: float,
    *,
    upper_compressional_speed: float,
    upper_shear_speed: float,
    upper_density: float,
    lower_compressional_speed: float,
    lower_shear_speed: float,
    lower_density: float,
    upper_compressional_attenuation: float = 0.0,
    upper_shear_attenuation: float = 0.0,
    lower_compressional_attenuation: float = 0.0,
    lower_shear_attenuation: float = 0.0,
) -> tuple[complex, complex]:
    """Evaluate GAMARAY ``LAYPARM``/``RTC_CALC`` P-P interface factors."""

    return _gama_lossless_pp_interface_coefficients(
        slowness,
        upper_compressional_speed,
        upper_shear_speed,
        upper_density,
        lower_compressional_speed,
        lower_shear_speed,
        lower_density,
        upper_compressional_attenuation=upper_compressional_attenuation,
        upper_shear_attenuation=upper_shear_attenuation,
        lower_compressional_attenuation=lower_compressional_attenuation,
        lower_shear_attenuation=lower_shear_attenuation,
    )


def gama_finite_bottom_transmission(
    path: GamaBottomPath,
    slowness: float,
    *,
    surface_bounces: int,
    water_bottom_speed: float,
    water_density: float,
    sediment_speeds: npt.ArrayLike,
    sediment_densities: npt.ArrayLike,
    substrate_speed: float,
    substrate_density: float,
    sediment_shear_speeds: npt.ArrayLike | None = None,
    substrate_shear_speed: float = 0.0,
    water_compressional_attenuation: float = 0.0,
    sediment_compressional_attenuations: npt.ArrayLike | None = None,
    sediment_shear_attenuations: npt.ArrayLike | None = None,
    substrate_compressional_attenuation: float = 0.0,
    substrate_shear_attenuation: float = 0.0,
) -> complex:
    """Evaluate GAMARAY ``RTC_MULTI`` for one finite-bottom path.

    The routine ports the original P-P interface equations for fluid/fluid,
    fluid/solid, solid/fluid, and solid/solid contacts, followed by its
    Pascal-triangle multipath sum. Its attenuation parameters use the native
    ``LAYPARM`` complex-speed convention.
    """

    speeds = np.asarray(sediment_speeds, dtype=np.float64)
    densities = np.asarray(sediment_densities, dtype=np.float64)
    if speeds.ndim != 1 or speeds.size < 2 or densities.shape != speeds.shape:
        raise ValueError("GAMA finite-bottom transmission profile is invalid")
    if path.deepest_layer > speeds.size - 1:
        raise ValueError("GAMA finite-bottom transmission path exceeds sediment")
    if len(path.interactions) != path.deepest_layer + 1:
        raise ValueError("GAMA finite-bottom transmission counters are inconsistent")
    if surface_bounces < 0:
        raise ValueError("GAMA surface bounce count cannot be negative")
    shear = (
        np.zeros(speeds.shape, dtype=np.float64)
        if sediment_shear_speeds is None
        else np.asarray(sediment_shear_speeds, dtype=np.float64)
    )
    if shear.shape != speeds.shape:
        raise ValueError("GAMA finite-bottom shear profile is invalid")
    p_attenuation = (
        np.zeros(speeds.shape, dtype=np.float64)
        if sediment_compressional_attenuations is None
        else np.asarray(sediment_compressional_attenuations, dtype=np.float64)
    )
    s_attenuation = (
        np.zeros(speeds.shape, dtype=np.float64)
        if sediment_shear_attenuations is None
        else np.asarray(sediment_shear_attenuations, dtype=np.float64)
    )
    if (
        p_attenuation.shape != speeds.shape
        or s_attenuation.shape != speeds.shape
        or np.any(p_attenuation < 0.0)
        or np.any(s_attenuation < 0.0)
        or water_compressional_attenuation < 0.0
        or substrate_compressional_attenuation < 0.0
        or substrate_shear_attenuation < 0.0
    ):
        raise ValueError("GAMA finite-bottom attenuation profile is invalid")

    water = (
        float(water_bottom_speed),
        0.0,
        float(water_density),
        float(water_compressional_attenuation),
        0.0,
    )
    layers = [
        (
            float(speed),
            float(shear_speed),
            float(density),
            float(p_loss),
            float(s_loss),
        )
        for speed, shear_speed, density, p_loss, s_loss in zip(
            speeds, shear, densities, p_attenuation, s_attenuation, strict=True
        )
    ]
    substrate = (
        float(substrate_speed),
        float(substrate_shear_speed),
        float(substrate_density),
        float(substrate_compressional_attenuation),
        float(substrate_shear_attenuation),
    )

    def coefficients(upper: tuple[float, ...], lower: tuple[float, ...]) -> tuple[complex, complex, complex, complex]:
        forward_reflection, forward_transmission = _gama_lossless_pp_interface_coefficients(
            slowness,
            *upper[:3],
            *lower[:3],
            upper_compressional_attenuation=upper[3],
            upper_shear_attenuation=upper[4],
            lower_compressional_attenuation=lower[3],
            lower_shear_attenuation=lower[4],
        )
        reverse_reflection, reverse_transmission = _gama_lossless_pp_interface_coefficients(
            slowness,
            *lower[:3],
            *upper[:3],
            upper_compressional_attenuation=lower[3],
            upper_shear_attenuation=lower[4],
            lower_compressional_attenuation=upper[3],
            lower_shear_attenuation=upper[4],
        )
        return (
            forward_reflection,
            forward_transmission,
            reverse_reflection,
            reverse_transmission,
        )

    if path.deepest_layer == 0:
        reflection, _, _, _ = coefficients(water, layers[0])
        return complex((-1.0) ** surface_bounces * reflection ** (path.interactions[0] // 2))

    interface_terms = [coefficients(water, layers[0])]
    for layer in range(1, path.deepest_layer):
        interface_terms.append(coefficients(layers[layer], layers[layer]))
    lower = layers[path.deepest_layer] if path.deepest_layer < speeds.size - 1 else substrate
    interface_terms.append(coefficients(layers[path.deepest_layer], lower))

    result = complex((-1.0) ** surface_bounces)
    previous_bounces = path.interactions[0] // 2
    for interface_index, terms in enumerate(interface_terms[:-1], start=1):
        forward_reflection, forward_transmission, reverse_reflection, reverse_transmission = terms
        current_bounces = path.interactions[interface_index] // 2
        shared = min(previous_bounces, current_bounces)
        reflected_pair = forward_reflection * reverse_reflection
        transmitted_pair = forward_transmission * reverse_transmission
        sum_term = 0.0 + 0.0j
        for crossings in range(1, shared):
            sum_term += (
                comb(previous_bounces, crossings)
                * comb(current_bounces - 1, crossings - 1)
                * reflected_pair ** (shared - crossings)
                * transmitted_pair ** crossings
            )
        sum_term += (
            comb(previous_bounces, shared)
            * comb(current_bounces - 1, shared - 1)
            * transmitted_pair ** shared
        )
        if previous_bounces > current_bounces:
            sum_term *= forward_reflection ** (previous_bounces - current_bounces)
        elif current_bounces > previous_bounces:
            sum_term *= reverse_reflection ** (current_bounces - previous_bounces)
        result *= sum_term
        previous_bounces = current_bounces
    final_reflection, _, _, _ = interface_terms[-1]
    return complex(result * final_reflection ** previous_bounces)


def gama_lossless_finite_bottom_transmission(
    path: GamaBottomPath,
    slowness: float,
    *,
    surface_bounces: int,
    water_bottom_speed: float,
    water_density: float,
    sediment_speeds: npt.ArrayLike,
    sediment_densities: npt.ArrayLike,
    substrate_speed: float,
    substrate_density: float,
    sediment_shear_speeds: npt.ArrayLike | None = None,
    substrate_shear_speed: float = 0.0,
) -> complex:
    """Compatibility wrapper for zero-attenuation ``RTC_MULTI`` paths."""

    return gama_finite_bottom_transmission(
        path,
        slowness,
        surface_bounces=surface_bounces,
        water_bottom_speed=water_bottom_speed,
        water_density=water_density,
        sediment_speeds=sediment_speeds,
        sediment_densities=sediment_densities,
        sediment_shear_speeds=sediment_shear_speeds,
        substrate_speed=substrate_speed,
        substrate_density=substrate_density,
        substrate_shear_speed=substrate_shear_speed,
    )


def gama_stratified_discontinuity_axis(
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    *,
    samples_per_interval: int = 4,
    angular_epsilon: float = 1.0e-9,
) -> GamaDiscontinuityAxis:
    """Build the water-column part of GAMARAY's global ``DISCPNTS`` axis.

    A direct source-receiver path is limited by the greatest sound speed
    between the two depths.  Nodes above and below that interval can add a
    new critical Snell invariant for upward or downward turning families.
    Interior events are entered with samples on both sides, avoiding a root
    search that crosses a PWL critical point.  The direct-path endpoint is
    necessarily one-sided when it is critical at a source or receiver.
    Finite-bottom penetration events are handled by the dedicated
    finite-bottom path controller.
    """

    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    water_top = float(profile_depths[0])
    water_bottom = float(profile_depths[-1])
    if not water_top <= source_depth <= water_bottom:
        raise ValueError("GAMA source depth lies outside the water column")
    if not water_top <= receiver_depth <= water_bottom:
        raise ValueError("GAMA receiver depth lies outside the water column")
    if samples_per_interval < 0:
        raise ValueError("GAMA discontinuity samples cannot be negative")
    if not np.isfinite(angular_epsilon) or not 0.0 < angular_epsilon < 0.1:
        raise ValueError("GAMA discontinuity angular epsilon is invalid")

    # ``newrdep`` inserts source/receiver levels into the working SVP before
    # ``discpts`` scans it.  Do the same without mutating the input profile.
    knots = np.unique(
        np.concatenate((profile_depths, np.asarray([source_depth, receiver_depth])))
    )
    knot_speeds = np.interp(knots, profile_depths, profile_speeds)
    shallow = min(float(source_depth), float(receiver_depth))
    deep = max(float(source_depth), float(receiver_depth))
    middle = knot_speeds[(knots >= shallow) & (knots <= deep)]
    limiting_speed = float(np.max(middle))
    source_speed = float(np.interp(source_depth, profile_depths, profile_speeds))

    events: dict[float, set[str]] = {1.0 / limiting_speed: {"both"}}

    def register(speed: float, direction: str, largest: float) -> float:
        if speed > largest:
            value = 1.0 / float(speed)
            events.setdefault(value, set()).add(direction)
            return float(speed)
        return largest

    # This follows the two directional ``chdisc`` scans in ``discpts.f``.
    upward_largest = limiting_speed
    for speed in knot_speeds[knots < shallow][::-1]:
        upward_largest = register(float(speed), "upward", upward_largest)
    downward_largest = limiting_speed
    for speed in knot_speeds[knots > deep]:
        downward_largest = register(float(speed), "downward", downward_largest)

    event_values = np.asarray(sorted(events), dtype=np.float64)
    directions = tuple(
        "both"
        if labels == {"both"} or labels == {"upward", "downward"}
        else next(iter(labels))
        for _, labels in sorted(events.items())
    )
    samples: list[float] = [float(np.sin(angular_epsilon) / source_speed)]
    previous_theta = float(angular_epsilon)
    for event in event_values:
        theta = float(np.arcsin(np.clip(event * source_speed, 0.0, 1.0)))
        if theta <= previous_theta:
            # Source speed cannot exceed the direct-path maximum, but this
            # guard keeps the axis strictly monotone under round-off.
            theta = previous_theta + angular_epsilon
        if samples_per_interval:
            samples.extend(
                np.sin(
                    np.linspace(previous_theta, theta, samples_per_interval + 2)[1:-1]
                )
                / source_speed
            )
        local_epsilon = angular_epsilon
        left = float(np.sin(theta - local_epsilon) / source_speed)
        while abs(event - left) <= 1.0e-14:
            local_epsilon *= 10.0
            left = float(np.sin(theta - local_epsilon) / source_speed)
        right = float(np.sin(theta + local_epsilon) / source_speed)
        samples.extend((left, right))
        previous_theta = theta + local_epsilon
    axis = np.asarray(samples, dtype=np.float64)
    axis = axis[np.concatenate(([True], np.diff(axis) > 0.0))]
    return GamaDiscontinuityAxis(axis, event_values, directions)


def _gama_discontinuity_interval_fractions(
    samples_per_interval: int,
    *,
    beam_displacement: bool,
) -> npt.NDArray[np.float64]:
    """Return GAMARAY ``INTERP``'s theta positions within one interval.

    ``discpts.f`` uses four evenly spaced samples for ordinary PWL events.
    Its beam-displacement class uses the quadratically biased 13-point table;
    ``INTERP`` emits entries 1 through ``npt - 1`` before bracketing the next
    discontinuity, so the returned beam vector has twelve positions.
    """

    if beam_displacement:
        count = 13
        denominator = 0.5 * (count + 1) ** 2
        values = np.empty(count - 1, dtype=np.float64)
        midpoint = (count + 1) // 2
        for position in range(1, count):
            values[position - 1] = (
                position**2 / denominator
                if position <= midpoint
                else 1.0 - values[count - position]
            )
        return values
    if samples_per_interval <= 1:
        return np.empty(0, dtype=np.float64)
    return np.arange(1, samples_per_interval, dtype=np.float64) / float(
        samples_per_interval + 1
    )


def gama_stratified_finite_bottom_discontinuity_axis(
    water_depths: npt.ArrayLike,
    water_speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    sediment_depths: npt.ArrayLike,
    sediment_speeds: npt.ArrayLike,
    substrate_speed: float,
    bottom_path: GamaBottomPath,
    mismatches: Sequence[int],
    *,
    sediment_shear_speeds: npt.ArrayLike | None = None,
    substrate_shear_speed: float = 0.0,
    samples_per_interval: int | None = None,
    beam_displacement_samples: bool = False,
    angular_epsilon: float = 1.0e-9,
) -> GamaDiscontinuityAxis:
    """Merge finite-bottom P/S critical points into GAMARAY's Snell axis.

    This is the P-wave portion of ``DISCPNTS`` after its water-column scan.
    It adds only increasing critical speeds that the supplied ``SETBP`` state
    can reach. A ``MISMCH=-1`` interface is absorbed into the continuous
    profile, exactly as the original ``JPEN/JTRAV`` indexing does. Optional
    S speeds add the ``CS1`` events that original ``DISCPNTS`` inserts before
    each corresponding P event, bracketing P--SV ``RTC_CALC`` transitions.
    """

    water_z, water_c = _gama_validate_stratified_profile(water_depths, water_speeds)
    sediment_z, sediment_c = _gama_validate_stratified_profile(
        sediment_depths, sediment_speeds
    )
    if not np.isfinite(substrate_speed) or substrate_speed <= 0.0:
        raise ValueError("GAMA finite-bottom substrate speed must be positive")
    if not np.isclose(sediment_z[0], 0.0, rtol=0.0, atol=1.0e-12):
        raise ValueError("GAMA finite-bottom depths must start at zero")
    if bottom_path.deepest_layer > sediment_z.size - 1:
        raise ValueError("GAMA bottom path reaches outside the finite sediment")
    mismatch_flags = tuple(mismatches)
    if len(mismatch_flags) != sediment_z.size:
        raise ValueError("GAMA finite-bottom mismatch flags need one per interface")
    if any(value not in (-1, 0, 1) for value in mismatch_flags):
        raise ValueError("GAMA finite-bottom mismatch flags must be -1, 0, or 1")
    shear = (
        np.zeros(sediment_c.shape, dtype=np.float64)
        if sediment_shear_speeds is None
        else np.asarray(sediment_shear_speeds, dtype=np.float64)
    )
    if (
        shear.shape != sediment_c.shape
        or np.any(~np.isfinite(shear))
        or np.any(shear < 0.0)
        or not np.isfinite(substrate_shear_speed)
        or substrate_shear_speed < 0.0
    ):
        raise ValueError("GAMA finite-bottom shear profile is invalid")
    if samples_per_interval is None:
        samples_per_interval = 4

    water_axis = gama_stratified_discontinuity_axis(
        water_z,
        water_c,
        source_depth,
        receiver_depth,
        samples_per_interval=samples_per_interval,
        angular_epsilon=angular_epsilon,
    )
    event_labels: dict[float, set[str]] = {}
    for event, direction in zip(
        water_axis.discontinuity_slownesses, water_axis.directions, strict=True
    ):
        event_labels[float(event)] = {direction}
    # ``discpts`` resets ``cbig`` to the direct source--receiver maximum
    # before its downward scan. An upper-only critical speed therefore must
    # not hide a later, reachable bottom penetration threshold.
    downward_events = [
        float(event)
        for event, direction in zip(
            water_axis.discontinuity_slownesses, water_axis.directions, strict=True
        )
        if direction in {"downward", "both"}
    ]
    largest_speed = 1.0 / min(downward_events)

    def register_bottom(speed: float) -> None:
        nonlocal largest_speed
        if speed > largest_speed:
            event_labels.setdefault(1.0 / speed, set()).add("bottom")
            largest_speed = speed

    def register_shear(speed: float) -> None:
        if speed > 0.0:
            register_bottom(float(speed))

    # ``discpts`` carries only real discontinuities forward to the next
    # layer. The top of layer one is the water-bottom material event; every
    # later layer is considered only if its preceding interface remains real.
    # ``DISCPTS`` samples the water-bottom P/S contact even for the
    # zero-penetration path; it is a reflection/transmission branch point.
    if bottom_path.interactions[0] > 0:
        register_shear(float(shear[0]))
        register_bottom(float(sediment_c[0]))
    for layer in range(1, bottom_path.deepest_layer + 1):
        if layer == 1 or mismatch_flags[layer - 1] != -1:
            register_shear(float(shear[layer - 1]))
            register_bottom(float(sediment_c[layer - 1]))
        if mismatch_flags[layer] != -1:
            register_bottom(float(sediment_c[layer]))
            if layer < bottom_path.deepest_layer:
                register_shear(float(shear[layer]))
            else:
                register_shear(float(substrate_shear_speed))
                register_bottom(float(substrate_speed))

    source_speed = float(np.interp(source_depth, water_z, water_c))
    events = tuple(sorted(event_labels.items()))
    event_values = np.asarray([event for event, _ in events], dtype=np.float64)
    def event_direction(labels: set[str]) -> str:
        if "both" in labels or {"upward", "downward"} <= labels:
            return "both"
        if "downward" in labels:
            return "downward"
        if "upward" in labels:
            return "upward"
        return "bottom"

    directions = tuple(event_direction(labels) for _, labels in events)
    samples: list[float] = [float(np.sin(angular_epsilon) / source_speed)]
    previous_theta = float(angular_epsilon)
    previous_labels: set[str] | None = None
    for event, (_, labels) in zip(event_values, events, strict=True):
        theta = float(np.arcsin(np.clip(event * source_speed, 0.0, 1.0)))
        if theta <= previous_theta:
            theta = previous_theta + angular_epsilon
        fractions = _gama_discontinuity_interval_fractions(
            samples_per_interval,
            beam_displacement=(
                beam_displacement_samples
                and previous_labels is not None
                and "bottom" in previous_labels
            ),
        )
        if fractions.size:
            samples.extend(
                np.sin(
                    previous_theta + fractions * (theta - previous_theta)
                )
                / source_speed
            )
        local_epsilon = angular_epsilon
        left = float(np.sin(theta - local_epsilon) / source_speed)
        while abs(event - left) <= 1.0e-14:
            local_epsilon *= 10.0
            left = float(np.sin(theta - local_epsilon) / source_speed)
        samples.extend((left, float(np.sin(theta + local_epsilon) / source_speed)))
        previous_theta = theta + local_epsilon
        previous_labels = labels
    axis = np.asarray(samples, dtype=np.float64)
    axis = axis[np.concatenate(([True], np.diff(axis) > 0.0))]
    return GamaDiscontinuityAxis(axis, event_values, directions)


def gama_fluid_beam_displacement(
    slowness: float,
    frequency: float,
    *,
    upper_density: float,
    upper_compressional_speed: float,
    lower_density: float,
    lower_compressional_speed: float,
    lower_shear_speed: float = 0.0,
    _include_curvature: bool = True,
) -> GamaBeamDisplacement:
    """Evaluate GAMARAY ``delta.f`` at one fluid-bottom boundary.

    The correction is meaningful only when the incident fluid P wave is
    propagating above the interface and evanescent below it.  This is the
    same interval guarded by ``rdrcalc.f`` before it calls ``DELTA``.  The
    public ray kernels currently retain water-column geometry only, so this
    function exposes the exact local correction rather than silently adding
    it to a path whose global bottom-layer state is not represented locally.
    """

    inputs = np.asarray(
        (
            slowness,
            frequency,
            upper_density,
            upper_compressional_speed,
            lower_density,
            lower_compressional_speed,
            lower_shear_speed,
        ),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(inputs)):
        raise ValueError("GAMA beam-displacement inputs must be finite")
    if (
        slowness <= 0.0
        or frequency <= 0.0
        or upper_density <= 0.0
        or lower_density <= 0.0
        or upper_compressional_speed <= 0.0
        or lower_compressional_speed <= 0.0
        or lower_shear_speed < 0.0
    ):
        raise ValueError("GAMA beam-displacement inputs must be positive")

    # ``delta.f`` is expressed in km/s and s/km.  Work in those historical
    # units internally so its single-precision algebra maps term-for-term.
    a = float(slowness * 1000.0)
    cp1 = float(upper_compressional_speed / 1000.0)
    cp2 = float(lower_compressional_speed / 1000.0)
    cs2 = float(lower_shear_speed / 1000.0)
    omega = float(2.0 * np.pi * frequency)
    if a * cp1 >= 1.0 or a * cp2 <= 1.0:
        raise ValueError(
            "GAMA beam displacement requires a propagating upper and "
            "evanescent lower P wave"
        )
    if cs2 > 0.0 and np.isclose(a * cs2, 1.0, rtol=0.0, atol=1.0e-12):
        raise ValueError("GAMA beam displacement is singular at the S critical slowness")

    asq = a**2
    rh = float(lower_density / upper_density)
    rhsq = rh**2
    sp1 = (1.0 - (a * cp1) ** 2) / cp1**2
    sp2 = ((a * cp2) ** 2 - 1.0) / cp2**2
    phip1 = float(np.sqrt(sp1))
    phip2 = float(np.sqrt(sp2))
    pp12 = phip1 * phip2

    if cs2 == 0.0:
        # ``delta.f`` lines 33--45: fluid/fluid analytic r, dr and d2r.
        u = 2.0 * a * rh * (sp1 + sp2)
        v = pp12 * (sp2 + rhsq * sp1)
        offset = u / (omega * v)
        up = u / a
        vp = 2.0 * a * pp12 * (1.0 - rhsq) + a * v * (
            1.0 / sp2 - 1.0 / sp1
        )
        derivative = (v * up - u * vp) / (omega * v**2)
        vpp = (
            2.0
            * (1.0 - rhsq)
            * pp12
            * (asq * (1.0 / sp2 - 1.0 / sp1) + 1.0)
            - 2.0 * asq * v * (1.0 / sp2**2 + 1.0 / sp1**2)
            + (a * vp + v) * (1.0 / sp2 - 1.0 / sp1)
        )
        curvature = -(u * vpp / omega + 2.0 * derivative * v * vp) / v**2
    else:
        # ``delta.f`` lines 47--93: fluid/solid analytic r and dr.
        sg = float(np.copysign(1.0, 1.0 - a * cs2))
        cs2sq = cs2**2
        ss2 = sg * (1.0 - asq * cs2sq) / cs2sq
        phis2 = float(np.sqrt(ss2))
        m1 = (1.0 - 2.0 * asq * cs2sq) / cs2sq
        l1 = phip1 * m1**2
        l2 = sg * 4.0 * asq * pp12 * phis2
        l3 = phip2 / (cs2**4 * rh)
        l1p = -a * (8.0 * phip1 * m1 + l1 / sp1)
        l2p = a * l2 * (2.0 / asq - 1.0 / sp1 + 1.0 / sp2 - sg / ss2)
        l3p = a * l3 / sp2
        if sg == 1.0:
            u = 2.0 * l1 * l3
            v = l3**2 - l1**2 - l2**2
            up = 2.0 * (l1 * l3p + l3 * l1p)
            vp = 2.0 * (l3 * l3p - l1 * l1p - l2 * l2p)
        else:
            lsum = l1 + l2
            lpsum = l1p + l2p
            u = 2.0 * l3 * lsum
            v = l3**2 - lsum**2
            up = 2.0 * (l3 * lpsum + l3p * lsum)
            vp = 2.0 * (l3 * l3p - lsum * lpsum)
        uvsq = u**2 + v**2
        uvp = u * vp - v * up
        offset = uvp / (omega * uvsq)
        l1pp = a * (
            8.0 * a * (4.0 * phip1 + m1 / phip1)
            - (sp1 * l1p + 2.0 * a * l1) / sp1**2
        ) + l1p / a
        l2pp = -2.0 * asq * l2 * (
            2.0 / asq**2 + 1.0 / sp1**2 + 1.0 / sp2**2 + 1.0 / ss2**2
        ) + l2p * (l2p / l2 + 1.0 / a)
        l3pp = (sp2 * (a * l3p + l3) - 2.0 * asq * l3) / sp2**2
        if sg == 1.0:
            upp = 2.0 * (l1 * l3pp + 2.0 * l1p * l3p + l3 * l1pp)
            vpp = 2.0 * (
                l3 * l3pp + l3p**2 - l1 * l1pp - l1p**2 - l2 * l2pp - l2p**2
            )
        else:
            upp = 2.0 * (l3 * (l1pp + l2pp) + 2.0 * l3p * lpsum + lsum * l3pp)
            vpp = 2.0 * (
                l3 * l3pp + l3p**2 - lsum * (l1pp + l2pp) - lpsum**2
            )
        derivative = (
            uvsq * (u * vpp - v * upp) - 2.0 * uvp * (u * up + v * vp)
        ) / (omega * uvsq**2)
        curvature = None
        if _include_curvature:
            # ``bd2calc.f`` uses DELTA's analytic first derivative on a
            # specifically adapted interval.  Its interval grows only in a
            # smooth interior region and shrinks when the displacement jumps,
            # rather than using an arbitrary central-difference step.
            epsilon = min(5.0e-4 / cp1, a - 1.0 / cp2, 1.0 / cp1 - a)
            if epsilon <= 0.0:
                raise ValueError("GAMA beam-displacement curvature has no valid interval")
            shrunk = False
            enlarged = False
            discontinuity = epsilon != 5.0e-4 / cp1
            while True:
                def derivative_at(value: float) -> float:
                    local = gama_fluid_beam_displacement(
                        value / 1000.0,
                        frequency,
                        upper_density=upper_density,
                        upper_compressional_speed=upper_compressional_speed,
                        lower_density=lower_density,
                        lower_compressional_speed=lower_compressional_speed,
                        lower_shear_speed=lower_shear_speed,
                        _include_curvature=False,
                    )
                    # Convert SI dR/d(a_SI) back to DELTA's km^2/s units.
                    return local.range_derivative / 1.0e6

                derivative_low = derivative_at(a - epsilon / 2.0)
                derivative_high = derivative_at(a + epsilon / 2.0)
                offset_low = gama_fluid_beam_displacement(
                    (a - epsilon / 2.0) / 1000.0,
                    frequency,
                    upper_density=upper_density,
                    upper_compressional_speed=upper_compressional_speed,
                    lower_density=lower_density,
                    lower_compressional_speed=lower_compressional_speed,
                    lower_shear_speed=lower_shear_speed,
                    _include_curvature=False,
                ).range_offset / 1000.0
                offset_high = gama_fluid_beam_displacement(
                    (a + epsilon / 2.0) / 1000.0,
                    frequency,
                    upper_density=upper_density,
                    upper_compressional_speed=upper_compressional_speed,
                    lower_density=lower_density,
                    lower_compressional_speed=lower_compressional_speed,
                    lower_shear_speed=lower_shear_speed,
                    _include_curvature=False,
                ).range_offset / 1000.0
                ratio = abs(offset_high - offset_low) / max(
                    abs(offset_high), abs(offset_low)
                )
                if ratio > 0.1 and not enlarged:
                    shrunk = True
                    epsilon *= 0.2
                    continue
                if ratio < 5.0e-4 and not shrunk and not discontinuity:
                    enlarged = True
                    attempted = 5.0 * epsilon
                    epsilon = min(attempted, a - 1.0 / cp2, 1.0 / cp1 - a)
                    discontinuity = epsilon != attempted
                    continue
                curvature = (derivative_high - derivative_low) / epsilon
                break

    # r[km], dr[km^2/s], and d2r[km^3/s^2] become SI values below.
    return GamaBeamDisplacement(
        range_offset=float(offset * 1000.0),
        range_derivative=float(derivative * 1.0e6),
        range_curvature=None if curvature is None else float(curvature * 1.0e9),
    )


@dataclass(frozen=True)
class GamaShadowCoefficients:
    """Geometry-derived Airy coefficients for one direct turning caustic.

    ``range_curvature`` is GAMARAY's ``d2r/da2`` at the caustic, where
    ``a`` is horizontal Snell slowness.  The other three scalar coefficients
    are the frequency-independent ``xfac``, ``s1fac``, and ``s2fac`` values
    consumed by the native ``RAYCALC`` shadow branch.  ``phase_offset`` is
    the phase of the supplied, combined transmission factor; its magnitude
    is already included in ``first_coefficient`` and
    ``derivative_coefficient``.
    """

    caustic: GamaCaustic
    range_curvature: float
    xairy_factor: float
    first_coefficient: float
    derivative_coefficient: float
    phase_offset: float


@dataclass(frozen=True)
class GamaCausticPair:
    """Two local one-turn rays coupled by one GAMARAY caustic."""

    caustic: GamaCaustic
    horizontal_range: float
    first_ray: GamaEigenray
    second_ray: GamaEigenray
    first_spreading: GamaRaySpreading
    second_spreading: GamaRaySpreading


@dataclass(frozen=True)
class GamaCrossPathPair:
    """An insonified Airy pair formed from two distinct mixed path families."""

    first_ray: GamaEigenray
    second_ray: GamaEigenray
    first_spreading: GamaRaySpreading
    second_spreading: GamaRaySpreading
    reference_xairy: float


@dataclass(frozen=True)
class GamaTurningRegularTerm:
    """One surviving water-column regular ray before global ``SONIFY``.

    A :class:`GamaTurningField` used to retain only its geometric ray after
    local Airy/shadow replacement.  The native RAYS controller, however,
    needs the matching spreading, boundary transfer and coherent response
    when it subsequently compares that ray with a different path family.
    Keep those four inseparable quantities together so a higher-level
    controller never reconstructs a possibly different reflection factor.
    """

    ray: GamaEigenray
    spreading: GamaRaySpreading
    transmission: npt.NDArray[np.complex128]
    response: npt.NDArray[np.complex128]


@dataclass(frozen=True)
class GamaTurningUniformTerm:
    """One local Airy/shadow water-column term before ``FOUND`` admission.

    A regular turning root has a concrete eigenray and can participate in a
    later cross-path ``SONIFY`` replacement.  A local caustic pair or shadow
    continuation has already replaced its two roots, but ``RAYS`` still
    subjects its resulting contribution to the same amplitude/time envelope.
    Keeping its response and characteristic travel time explicit lets the
    finite-bottom controller retain that ordering instead of adding a whole
    water field after its ``SETBP`` pass has finished.
    """

    response: npt.NDArray[np.complex128]
    travel_time: float
    # ``RAYS`` submits an Airy/shadow replacement in the same DISCPNTS
    # interval as the two regular roots it replaces.  Retain the stationary
    # Snell invariant explicitly: a uniform term has no concrete ray object
    # from which the controller could reconstruct that provenance later.
    slowness: float
    discontinuity_interval: int


@dataclass(frozen=True)
class GamaTurningField:
    """Coherent direct-one-turn GAMA field and the ray terms used to form it."""

    response: npt.NDArray[np.complex128]
    regular_rays: tuple[GamaEigenray, ...]
    caustic_pairs: tuple[GamaCausticPair, ...]
    shadow_coefficients: tuple[GamaShadowCoefficients, ...]
    cross_path_pairs: tuple[GamaCrossPathPair, ...] = ()
    regular_terms: tuple[GamaTurningRegularTerm, ...] = ()
    uniform_terms: tuple[GamaTurningUniformTerm, ...] = ()


def _gama_validate_stratified_profile(
    depths: npt.ArrayLike, speeds: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return a validated piecewise-linear GAMARAY sound-speed profile."""

    profile_depths = np.asarray(depths, dtype=np.float64)
    profile_speeds = np.asarray(speeds, dtype=np.float64)
    if (
        profile_depths.ndim != 1
        or profile_speeds.shape != profile_depths.shape
        or profile_depths.size < 2
        or np.any(np.diff(profile_depths) <= 0.0)
        or np.any(profile_speeds <= 0.0)
    ):
        raise ValueError("GAMA stratified ray requires increasing positive SVP")
    return profile_depths, profile_speeds


def _gama_pwl_nonturning_layer_geometry(
    thickness: float,
    entry_speed: float,
    exit_speed: float,
    slowness: float,
) -> tuple[float, float, float, float]:
    """Return ``R, dR/da, T, L`` for one traversed linear PWL layer."""

    maximum_speed = max(entry_speed, exit_speed)
    if slowness * maximum_speed >= 1.0:
        raise ValueError("GAMA path turns before leaving a PWL layer")
    gradient = (exit_speed - entry_speed) / thickness
    if slowness == 0.0:
        travel_time = (
            thickness / entry_speed
            if gradient == 0.0
            else np.log(exit_speed / entry_speed) / gradient
        )
        return (
            0.0,
            0.5 * (entry_speed + exit_speed) * thickness,
            float(travel_time),
            thickness,
        )
    entry_value = slowness * entry_speed
    exit_value = slowness * exit_speed
    entry_root = np.sqrt(1.0 - entry_value**2)
    exit_root = np.sqrt(1.0 - exit_value**2)
    if gradient == 0.0:
        horizontal = entry_value * thickness / entry_root
        derivative = entry_speed * thickness / entry_root**3
        path_length = thickness / entry_root
        travel_time = thickness / (entry_speed * entry_root)
    else:
        horizontal = (entry_root - exit_root) / (slowness * gradient)
        derivative = horizontal / (entry_root * exit_root * slowness)
        path_length = (
            np.arcsin(exit_value) - np.arcsin(entry_value)
        ) / (slowness * gradient)
        time_entry = np.log(entry_value / (1.0 + entry_root))
        time_exit = np.log(exit_value / (1.0 + exit_root))
        travel_time = (time_exit - time_entry) / gradient
    return (
        float(horizontal),
        float(derivative),
        float(travel_time),
        float(path_length),
    )


def _gama_stratified_fixed_slowness_geometry(
    profile_depths: npt.NDArray[np.float64],
    profile_speeds: npt.NDArray[np.float64],
    legs: Sequence[tuple[float, float]],
    slowness: float,
) -> GamaBottomPathGeometry:
    """Accumulate regular PWL water legs at one common Snell invariant."""

    if not np.isfinite(slowness) or slowness < 0.0:
        raise ValueError("GAMA path slowness must be finite and non-negative")
    return _gama_stratified_fixed_slowness_segment_geometry(
        _gama_stratified_leg_segments(profile_depths, profile_speeds, legs),
        slowness,
    )


def _gama_stratified_leg_segments(
    profile_depths: npt.NDArray[np.float64],
    profile_speeds: npt.NDArray[np.float64],
    legs: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float, float], ...]:
    """Compile PWL water legs once for repeated finite-bottom root scans.

    The segmentation and endpoint interpolation are independent of the
    trial Snell invariant.  ``RDRSUM`` evaluates a residual many times on
    the same water/boundary sequence, so rebuilding these arrays inside each
    residual is pure overhead and risks no controller-order change.
    """

    segments: list[tuple[float, float, float]] = []
    for first, second in legs:
        lower, upper = sorted((float(first), float(second)))
        knots = np.concatenate(
            (
                np.asarray([lower]),
                profile_depths[(profile_depths > lower) & (profile_depths < upper)],
                np.asarray([upper]),
            )
        )
        for start, stop in zip(knots[:-1], knots[1:]):
            start, stop = float(start), float(stop)
            segments.append(
                (
                    stop - start,
                    float(np.interp(start, profile_depths, profile_speeds)),
                    float(np.interp(stop, profile_depths, profile_speeds)),
                )
            )
    return tuple(segments)


def _gama_stratified_compiled_leg_segments(
    segments: Sequence[tuple[float, float, float]],
) -> tuple[tuple[int, float, float, float], ...]:
    """Coalesce repeated PWL water legs while retaining first-use order.

    Alternating ``PATHFIL`` families revisit the same full-depth profile many
    times.  Every visit has the same analytic contribution at fixed Snell
    invariant, so only its multiplicity differs.  This compiled form is
    local to one path and never changes its root axis or controller order.
    """

    counts: dict[tuple[float, float, float], int] = {}
    ordered: list[tuple[float, float, float]] = []
    for segment in segments:
        key = tuple(float(value) for value in segment)
        if key not in counts:
            counts[key] = 0
            ordered.append(key)
        counts[key] += 1
    return tuple((counts[key], *key) for key in ordered)


def _gama_stratified_fixed_slowness_segment_geometry(
    segments: Sequence[tuple[float, float, float]],
    slowness: float,
) -> GamaBottomPathGeometry:
    """Evaluate already compiled water PWL segments at one slowness."""

    if not np.isfinite(slowness) or slowness < 0.0:
        raise ValueError("GAMA path slowness must be finite and non-negative")
    horizontal = derivative = travel_time = path_length = 0.0
    # A reflected water path contains many exact copies of the same full
    # PWL layer segment.  Reuse its analytic integral at this *one* trial
    # slowness, but retain the historical segment-by-segment accumulation
    # below.  This changes neither floating-point addition order nor the
    # RDRSUM axis; it only avoids repeatedly evaluating the same roots/logs.
    values_by_segment: dict[
        tuple[float, float, float], tuple[float, float, float, float]
    ] = {}
    for thickness, entry_speed, exit_speed in segments:
        key = (thickness, entry_speed, exit_speed)
        values = values_by_segment.get(key)
        if values is None:
            values = _gama_pwl_nonturning_layer_geometry(
                thickness, entry_speed, exit_speed, slowness
            )
            values_by_segment[key] = values
        horizontal += values[0]
        derivative += values[1]
        travel_time += values[2]
        path_length += values[3]
    return GamaBottomPathGeometry(
        horizontal_range=float(horizontal),
        range_derivative=float(derivative),
        travel_time=float(travel_time),
        path_length=float(path_length),
    )


def _gama_stratified_fixed_slowness_compiled_segment_geometry(
    segments: Sequence[tuple[int, float, float, float]],
    slowness: float,
) -> GamaBottomPathGeometry:
    """Evaluate multiplicity-compressed PWL water legs at one slowness."""

    if not np.isfinite(slowness) or slowness < 0.0:
        raise ValueError("GAMA path slowness must be finite and non-negative")
    horizontal = derivative = travel_time = path_length = 0.0
    for multiplicity, thickness, entry_speed, exit_speed in segments:
        values = _gama_pwl_nonturning_layer_geometry(
            thickness, entry_speed, exit_speed, slowness
        )
        horizontal += multiplicity * values[0]
        derivative += multiplicity * values[1]
        travel_time += multiplicity * values[2]
        path_length += multiplicity * values[3]
    return GamaBottomPathGeometry(
        horizontal_range=float(horizontal),
        range_derivative=float(derivative),
        travel_time=float(travel_time),
        path_length=float(path_length),
    )


def gama_stratified_finite_bottom_eigenray(
    water_depths: npt.ArrayLike,
    water_speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    reflection_boundaries: Sequence[float],
    bottom_path: GamaBottomPath,
    sediment_depths: npt.ArrayLike,
    sediment_speeds: npt.ArrayLike,
    *,
    frequency: float | None = None,
    sediment_densities: npt.ArrayLike | None = None,
    substrate_speed: float | None = None,
    substrate_density: float | None = None,
    substrate_shear_speed: float = 0.0,
) -> GamaFiniteBottomEigenray:
    """Solve one regular water/reflection/finite-bottom GAMARAY ray.

    The water reflection sequence and the bottom counter state meet at the
    same water-bottom contact count. This is the direct counterpart of the
    original ``RDRSUM`` accumulation and deliberately rejects a branch that
    turns in either medium; the global discontinuity/caustic controller owns
    those branch changes. Supplying ``frequency`` enables the native deepest
    interface ``DELTA`` correction; its material inputs are then required and
    the solved Snell invariant is frequency dependent.
    """

    depths, speeds = _gama_validate_stratified_profile(water_depths, water_speeds)
    sediment_z, sediment_c = _gama_validate_stratified_profile(
        sediment_depths, sediment_speeds
    )
    if frequency is not None and (
        sediment_densities is None
        or substrate_speed is None
        or substrate_density is None
    ):
        raise ValueError(
            "GAMA finite-bottom beam path needs densities and substrate material"
        )
    if frequency is not None and (not np.isfinite(frequency) or frequency <= 0.0):
        raise ValueError("GAMA finite-bottom beam frequency must be positive")
    if horizontal_range <= 0.0:
        raise ValueError("GAMA finite-bottom ray range must be positive")
    if not depths[0] <= source_depth <= depths[-1] or not depths[0] <= receiver_depth <= depths[-1]:
        raise ValueError("GAMA finite-bottom ray endpoints lie outside the water SVP")
    boundaries = tuple(float(value) for value in reflection_boundaries)
    if any(
        not (np.isclose(value, depths[0]) or np.isclose(value, depths[-1]))
        for value in boundaries
    ):
        raise ValueError("GAMA finite-bottom paths may reflect only at water boundaries")
    bottom_count = sum(np.isclose(value, depths[-1]) for value in boundaries)
    if bottom_path.interactions[0] != 2 * bottom_count:
        raise ValueError("GAMA bottom path does not match water-bottom reflection count")
    endpoints = (float(source_depth), *boundaries, float(receiver_depth))
    legs = tuple(
        (first, second)
        for first, second in zip(endpoints[:-1], endpoints[1:])
        if first != second
    )
    water_maximum = _gama_path_maximum_speed(depths, speeds, legs) if legs else 0.0
    sediment_maximum = (
        float(np.max(sediment_c[: bottom_path.deepest_layer + 1]))
        if bottom_path.deepest_layer
        else 0.0
    )
    maximum_speed = max(water_maximum, sediment_maximum)
    if maximum_speed <= 0.0:
        # Same-depth direct propagation is the horizontal limiting member of
        # the water path family. It has no vertical integral to invert.
        local_speed = float(np.interp(source_depth, depths, speeds))
        return GamaFiniteBottomEigenray(
            reflection_boundaries=boundaries,
            bottom_path=bottom_path,
            slowness=1.0 / local_speed,
            horizontal_range=float(horizontal_range),
            range_derivative=float("inf"),
            travel_time=float(horizontal_range / local_speed),
            path_length=float(horizontal_range),
            grazing_angle=0.0,
        )

    def geometry_at(slowness: float) -> tuple[GamaBottomPathGeometry, GamaBottomPathGeometry]:
        bottom_geometry = (
            gama_bottom_path_geometry(bottom_path, sediment_z, sediment_c, slowness)
            if frequency is None
            else gama_bottom_path_geometry_with_beam_displacement(
                bottom_path,
                sediment_z,
                sediment_c,
                sediment_densities,
                slowness,
                frequency,
                substrate_speed=float(substrate_speed),
                substrate_density=float(substrate_density),
                substrate_shear_speed=substrate_shear_speed,
            )
        )
        return (
            _gama_stratified_fixed_slowness_geometry(depths, speeds, legs, slowness),
            bottom_geometry,
        )

    limiting_slowness = (1.0 - 1.0e-10) / maximum_speed
    def residual(slowness: float) -> float:
        water, bottom = geometry_at(slowness)
        return water.horizontal_range + bottom.horizontal_range - horizontal_range

    if residual(limiting_slowness) < 0.0:
        raise ValueError("GAMA finite-bottom ray reaches a turning point before range")
    slowness = brentq(
        residual,
        0.0,
        limiting_slowness,
        xtol=np.finfo(np.float64).eps / maximum_speed,
    )
    water, bottom = geometry_at(slowness)
    source_speed = float(np.interp(source_depth, depths, speeds))
    return GamaFiniteBottomEigenray(
        reflection_boundaries=boundaries,
        bottom_path=bottom_path,
        slowness=float(slowness),
        horizontal_range=float(horizontal_range),
        range_derivative=water.range_derivative + bottom.range_derivative,
        travel_time=water.travel_time + bottom.travel_time,
        path_length=water.path_length + bottom.path_length,
        grazing_angle=float(np.arccos(slowness * source_speed)),
    )


def gama_stratified_finite_bottom_path_caustics(
    water_depths: npt.ArrayLike,
    water_speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    reflection_boundaries: Sequence[float],
    bottom_path: GamaBottomPath,
    sediment_depths: npt.ArrayLike,
    sediment_speeds: npt.ArrayLike,
    mismatches: Sequence[int],
    substrate_speed: float,
    *,
    frequency: float | None = None,
    sediment_densities: npt.ArrayLike | None = None,
    substrate_density: float | None = None,
    sediment_shear_speeds: npt.ArrayLike | None = None,
    substrate_shear_speed: float = 0.0,
) -> tuple[GamaFiniteBottomCaustic, ...]:
    """Locate stationary finite-bottom regular branches on a global axis.

    This is the ``RDRSUM`` derivative scan that precedes GAMARAY's ``LOMA``
    refinement. It intentionally returns only one-path extrema; pairing and
    shadow replacement across path families remains the next controller
    layer. With ``frequency`` supplied, the deepest-interface ``DELTA``
    term participates in both range and derivative.
    """

    depths, speeds = _gama_validate_stratified_profile(water_depths, water_speeds)
    sediment_z, sediment_c = _gama_validate_stratified_profile(
        sediment_depths, sediment_speeds
    )
    boundaries = tuple(float(value) for value in reflection_boundaries)
    if any(
        not (np.isclose(value, depths[0]) or np.isclose(value, depths[-1]))
        for value in boundaries
    ):
        raise ValueError("GAMA finite-bottom paths may reflect only at water boundaries")
    if bottom_path.interactions[0] != 2 * sum(
        np.isclose(value, depths[-1]) for value in boundaries
    ):
        raise ValueError("GAMA bottom path does not match water-bottom reflection count")
    if frequency is not None and (
        sediment_densities is None or substrate_density is None
    ):
        raise ValueError(
            "GAMA finite-bottom caustic beam path needs densities and substrate material"
        )
    if frequency is not None and (not np.isfinite(frequency) or frequency <= 0.0):
        raise ValueError("GAMA finite-bottom caustic beam frequency must be positive")
    endpoints = (float(source_depth), *boundaries, float(receiver_depth))
    legs = tuple(
        (first, second)
        for first, second in zip(endpoints[:-1], endpoints[1:])
        if first != second
    )
    water_segments = _gama_stratified_compiled_leg_segments(
        _gama_stratified_leg_segments(depths, speeds, legs)
    )

    def geometry_at(slowness: float) -> tuple[GamaBottomPathGeometry, GamaBottomPathGeometry]:
        water = _gama_stratified_fixed_slowness_compiled_segment_geometry(
            water_segments, slowness
        )
        bottom = (
            gama_bottom_path_geometry(bottom_path, sediment_z, sediment_c, slowness)
            if frequency is None
            else gama_bottom_path_geometry_with_beam_displacement(
                bottom_path,
                sediment_z,
                sediment_c,
                sediment_densities,
                slowness,
                frequency,
                substrate_speed=substrate_speed,
                substrate_density=float(substrate_density),
                substrate_shear_speed=substrate_shear_speed,
            )
        )
        return water, bottom

    axis = gama_stratified_finite_bottom_discontinuity_axis(
        depths,
        speeds,
        source_depth,
        receiver_depth,
        sediment_z,
        sediment_c,
        substrate_speed,
        bottom_path,
        mismatches,
        sediment_shear_speeds=sediment_shear_speeds,
        substrate_shear_speed=substrate_shear_speed,
    )

    def derivative_at(slowness: float) -> float:
        water, bottom = geometry_at(slowness)
        return water.range_derivative + bottom.range_derivative

    def range_at(slowness: float) -> float:
        water, bottom = geometry_at(slowness)
        return water.horizontal_range + bottom.horizontal_range

    def make_caustic(root: float, before_derivative: float, after_derivative: float) -> GamaFiniteBottomCaustic:
        water, bottom = geometry_at(root)
        return GamaFiniteBottomCaustic(
            reflection_boundaries=boundaries,
            bottom_path=bottom_path,
            slowness=float(root),
            horizontal_range=water.horizontal_range + bottom.horizontal_range,
            travel_time=water.travel_time + bottom.travel_time,
            path_length=water.path_length + bottom.path_length,
            is_minimum=before_derivative < 0.0 and after_derivative > 0.0,
            discontinuity_interval=int(
                np.searchsorted(
                    axis.discontinuity_slownesses, root, side="right"
                )
            ),
        )

    def double_extremum_switch(
        left: float, right: float, left_range: float, left_derivative: float
    ) -> float | None:
        """Port ``DRSWICH``'s bracket for two extrema with equal end signs."""

        lower, upper = left, right
        for _ in range(50):
            middle = 0.5 * (lower + upper)
            middle_range = range_at(middle)
            middle_derivative = derivative_at(middle)
            if left_derivative * middle_derivative <= 0.0:
                return middle
            if left_derivative > 0.0:
                if middle_range > left_range:
                    lower = middle
                else:
                    upper = middle
            elif middle_range < left_range:
                lower = middle
            else:
                upper = middle
        return None

    caustics: list[GamaFiniteBottomCaustic] = []
    previous_slowness: float | None = None
    previous_derivative: float | None = None
    previous_range: float | None = None
    discontinuities = axis.discontinuity_slownesses
    for slowness in axis.slownesses:
        try:
            derivative = derivative_at(float(slowness))
        except ValueError:
            previous_slowness = None
            previous_derivative = None
            previous_range = None
            continue
        current_range = range_at(float(slowness))
        crosses_discontinuity = previous_slowness is not None and np.any(
            (discontinuities > previous_slowness) & (discontinuities < slowness)
        )
        if (
            previous_derivative is not None
            and not crosses_discontinuity
            and previous_derivative * derivative < 0.0
        ):
            root = brentq(
                derivative_at,
                previous_slowness,
                float(slowness),
                xtol=np.finfo(np.float64).eps / max(np.max(speeds), np.max(sediment_c)),
            )
            caustics.append(make_caustic(root, previous_derivative, derivative))
        elif (
            previous_derivative is not None
            and previous_range is not None
            and not crosses_discontinuity
            and (current_range - previous_range) * derivative < 0.0
        ):
            # ``DUBLOMA``'s entry condition: both interval-end derivatives
            # can have the same sign while two stationary points sit between
            # them.  ``DRSWICH`` first finds an interior opposite-sign point,
            # then LOMA refines each side separately.
            switch = double_extremum_switch(
                previous_slowness, float(slowness), previous_range,
                previous_derivative,
            )
            if switch is not None:
                switch_derivative = derivative_at(switch)
                if previous_derivative * switch_derivative < 0.0:
                    first = brentq(
                        derivative_at, previous_slowness, switch,
                        xtol=np.finfo(np.float64).eps / max(np.max(speeds), np.max(sediment_c)),
                    )
                    caustics.append(make_caustic(
                        first, previous_derivative, switch_derivative
                    ))
                if switch_derivative * derivative < 0.0:
                    second = brentq(
                        derivative_at, switch, float(slowness),
                        xtol=np.finfo(np.float64).eps / max(np.max(speeds), np.max(sediment_c)),
                    )
                    caustics.append(make_caustic(
                        second, switch_derivative, derivative
                    ))
        previous_slowness = float(slowness)
        previous_derivative = derivative
        previous_range = current_range
    return tuple(sorted(caustics, key=lambda item: item.slowness))


def gama_stratified_finite_bottom_path_eigenrays(
    water_depths: npt.ArrayLike,
    water_speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    reflection_boundaries: Sequence[float],
    bottom_path: GamaBottomPath,
    sediment_depths: npt.ArrayLike,
    sediment_speeds: npt.ArrayLike,
    mismatches: Sequence[int],
    substrate_speed: float,
    *,
    frequency: float | None = None,
    sediment_densities: npt.ArrayLike | None = None,
    substrate_density: float | None = None,
    sediment_shear_speeds: npt.ArrayLike | None = None,
    substrate_shear_speed: float = 0.0,
    samples_per_interval: int | None = None,
) -> tuple[GamaFiniteBottomEigenray, ...]:
    """Find every regular finite-bottom root between ``DISCPNTS`` events.

    Unlike :func:`gama_stratified_finite_bottom_eigenray`, which is the
    historical single monotonic-branch convenience interface, this is the
    ``RDRSUM``/``RCHECK`` precursor used by the global controller.  It never
    brackets across a P/S or material discontinuity and therefore preserves
    both roots on either side of a local extremum for later Airy treatment.
    """

    if horizontal_range <= 0.0:
        raise ValueError("GAMA finite-bottom ray range must be positive")
    if samples_per_interval is None:
        samples_per_interval = 81 if frequency is not None else 4
    if samples_per_interval < 0:
        raise ValueError("GAMA finite-bottom root scan needs nonnegative samples")
    depths, speeds = _gama_validate_stratified_profile(water_depths, water_speeds)
    sediment_z, sediment_c = _gama_validate_stratified_profile(
        sediment_depths, sediment_speeds
    )
    boundaries = tuple(float(value) for value in reflection_boundaries)
    if any(
        not (np.isclose(value, depths[0]) or np.isclose(value, depths[-1]))
        for value in boundaries
    ):
        raise ValueError("GAMA finite-bottom paths may reflect only at water boundaries")
    if bottom_path.interactions[0] != 2 * sum(
        np.isclose(value, depths[-1]) for value in boundaries
    ):
        raise ValueError("GAMA bottom path does not match water-bottom reflection count")
    if frequency is not None and (
        sediment_densities is None or substrate_density is None
    ):
        raise ValueError(
            "GAMA finite-bottom root scan needs densities and substrate material"
        )
    endpoints = (float(source_depth), *boundaries, float(receiver_depth))
    legs = tuple(
        (first, second)
        for first, second in zip(endpoints[:-1], endpoints[1:])
        if first != second
    )
    # ``RCHECK`` evaluates this same path many times across one discontinuity
    # axis and then again while refining each bracket.  Compiling its PWL
    # water legs once preserves the analytic accumulation and root ordering,
    # while avoiding repeated profile interpolation for every trial Snell
    # invariant.  This is essential for the native KB2=40 controller, where
    # later ocean families contain dozens of repeated full-depth legs.
    water_segments = _gama_stratified_compiled_leg_segments(
        _gama_stratified_leg_segments(depths, speeds, legs)
    )

    # ``brentq`` begins every refinement by re-evaluating the scan endpoints.
    # Both the residual scan and final ray assembly use those exact same
    # slowness values, so retain the local geometry rather than re-running the
    # finite-bottom stack. This cache is deliberately scoped to one path,
    # receiver, and frequency: it does not share roots or `RAYS` admission
    # state across ranges.
    geometry_cache: dict[
        float, tuple[GamaBottomPathGeometry, GamaBottomPathGeometry]
    ] = {}

    def geometry_at(slowness: float) -> tuple[GamaBottomPathGeometry, GamaBottomPathGeometry]:
        cached = geometry_cache.get(slowness)
        if cached is not None:
            return cached
        water = _gama_stratified_fixed_slowness_compiled_segment_geometry(
            water_segments, slowness
        )
        bottom = (
            _gama_bottom_path_geometry_validated(
                bottom_path, sediment_z, sediment_c, slowness
            )
            if frequency is None
            else gama_bottom_path_geometry_with_beam_displacement(
                bottom_path, sediment_z, sediment_c, sediment_densities,
                slowness, frequency, substrate_speed=substrate_speed,
                substrate_density=float(substrate_density),
                substrate_shear_speed=substrate_shear_speed,
            )
        )
        geometry_cache[slowness] = (water, bottom)
        return water, bottom

    def residual(slowness: float) -> float:
        water, bottom = geometry_at(slowness)
        return water.horizontal_range + bottom.horizontal_range - horizontal_range

    axis = gama_stratified_finite_bottom_discontinuity_axis(
        depths, speeds, source_depth, receiver_depth, sediment_z, sediment_c,
        substrate_speed, bottom_path, mismatches,
        sediment_shear_speeds=sediment_shear_speeds,
        substrate_shear_speed=substrate_shear_speed,
        samples_per_interval=samples_per_interval,
        beam_displacement_samples=frequency is not None,
    )
    discontinuities = axis.discontinuity_slownesses
    roots: list[float] = []
    previous_slowness: float | None = None
    previous_residual: float | None = None
    for slowness in axis.slownesses:
        candidate = float(slowness)
        try:
            value = residual(candidate)
        except ValueError:
            previous_slowness = None
            previous_residual = None
            continue
        crosses_discontinuity = previous_slowness is not None and np.any(
            (discontinuities > previous_slowness) & (discontinuities < candidate)
        )
        if (
            previous_residual is not None
            and not crosses_discontinuity
            and previous_residual * value < 0.0
        ):
            roots.append(float(brentq(
                residual, previous_slowness, candidate,
                xtol=np.finfo(float).eps / max(np.max(speeds), np.max(sediment_c)),
            )))
        previous_slowness, previous_residual = candidate, value

    source_speed = float(np.interp(source_depth, depths, speeds))
    unique: list[GamaFiniteBottomEigenray] = []
    tolerance = np.finfo(float).eps / max(np.max(speeds), np.max(sediment_c))
    for slowness in sorted(roots):
        if unique and np.isclose(slowness, unique[-1].slowness, rtol=0.0, atol=tolerance):
            continue
        water, bottom = geometry_at(slowness)
        unique.append(GamaFiniteBottomEigenray(
            reflection_boundaries=boundaries,
            bottom_path=bottom_path,
            slowness=slowness,
            horizontal_range=float(horizontal_range),
            range_derivative=water.range_derivative + bottom.range_derivative,
            travel_time=water.travel_time + bottom.travel_time,
            path_length=water.path_length + bottom.path_length,
            grazing_angle=float(np.arccos(slowness * source_speed)),
            discontinuity_interval=int(
                np.searchsorted(discontinuities, slowness, side="right")
            ),
        ))
    return tuple(unique)


def gama_stratified_finite_bottom_path_eigenrays_for_ranges(
    water_depths: npt.ArrayLike,
    water_speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_ranges: npt.ArrayLike,
    reflection_boundaries: Sequence[float],
    bottom_path: GamaBottomPath,
    sediment_depths: npt.ArrayLike,
    sediment_speeds: npt.ArrayLike,
    mismatches: Sequence[int],
    substrate_speed: float,
    *,
    frequency: float | None = None,
    sediment_densities: npt.ArrayLike | None = None,
    substrate_density: float | None = None,
    sediment_shear_speeds: npt.ArrayLike | None = None,
    substrate_shear_speed: float = 0.0,
    samples_per_interval: int | None = None,
) -> tuple[tuple[GamaFiniteBottomEigenray, ...], ...]:
    """Find finite-bottom roots for a range group on one shared Snell axis.

    This is the range-invariant part of GAMARAY's ``RAYS`` schedule.  The
    water/bottom path geometry is a function of the Snell invariant alone;
    each receiver range merely selects its roots from that common curve.  It
    intentionally returns one independently ordered root ledger per input
    range, so callers retain the existing per-range ``FOUND``/``MAXUP``
    admission semantics.
    """

    targets = np.asarray(horizontal_ranges, dtype=np.float64).reshape(-1)
    if targets.size == 0 or np.any(~np.isfinite(targets)) or np.any(targets <= 0.0):
        raise ValueError("GAMA finite-bottom ray ranges must be positive")
    if samples_per_interval is None:
        samples_per_interval = 81 if frequency is not None else 4
    if samples_per_interval < 0:
        raise ValueError("GAMA finite-bottom root scan needs nonnegative samples")
    depths, speeds = _gama_validate_stratified_profile(water_depths, water_speeds)
    sediment_z, sediment_c = _gama_validate_stratified_profile(
        sediment_depths, sediment_speeds
    )
    boundaries = tuple(float(value) for value in reflection_boundaries)
    if any(
        not (np.isclose(value, depths[0]) or np.isclose(value, depths[-1]))
        for value in boundaries
    ):
        raise ValueError("GAMA finite-bottom paths may reflect only at water boundaries")
    if bottom_path.interactions[0] != 2 * sum(
        np.isclose(value, depths[-1]) for value in boundaries
    ):
        raise ValueError("GAMA bottom path does not match water-bottom reflection count")
    if frequency is not None and (
        sediment_densities is None or substrate_density is None
    ):
        raise ValueError(
            "GAMA finite-bottom root scan needs densities and substrate material"
        )
    endpoints = (float(source_depth), *boundaries, float(receiver_depth))
    legs = tuple(
        (first, second)
        for first, second in zip(endpoints[:-1], endpoints[1:])
        if first != second
    )
    water_segments = _gama_stratified_compiled_leg_segments(
        _gama_stratified_leg_segments(depths, speeds, legs)
    )
    geometry_cache: dict[
        float, tuple[GamaBottomPathGeometry, GamaBottomPathGeometry]
    ] = {}

    def geometry_at(
        slowness: float,
    ) -> tuple[GamaBottomPathGeometry, GamaBottomPathGeometry]:
        cached = geometry_cache.get(slowness)
        if cached is not None:
            return cached
        water = _gama_stratified_fixed_slowness_compiled_segment_geometry(
            water_segments, slowness
        )
        bottom = (
            _gama_bottom_path_geometry_validated(
                bottom_path, sediment_z, sediment_c, slowness
            )
            if frequency is None
            else gama_bottom_path_geometry_with_beam_displacement(
                bottom_path, sediment_z, sediment_c, sediment_densities,
                slowness, frequency, substrate_speed=substrate_speed,
                substrate_density=float(substrate_density),
                substrate_shear_speed=substrate_shear_speed,
            )
        )
        geometry_cache[slowness] = (water, bottom)
        return water, bottom

    def total_range_at(slowness: float) -> float:
        water, bottom = geometry_at(slowness)
        return water.horizontal_range + bottom.horizontal_range

    axis = gama_stratified_finite_bottom_discontinuity_axis(
        depths, speeds, source_depth, receiver_depth, sediment_z, sediment_c,
        substrate_speed, bottom_path, mismatches,
        sediment_shear_speeds=sediment_shear_speeds,
        substrate_shear_speed=substrate_shear_speed,
        samples_per_interval=samples_per_interval,
        beam_displacement_samples=frequency is not None,
    )
    discontinuities = axis.discontinuity_slownesses
    samples: list[tuple[float, float] | None] = []
    for value in axis.slownesses:
        slowness = float(value)
        try:
            samples.append((slowness, total_range_at(slowness)))
        except ValueError:
            samples.append(None)

    tolerance = np.finfo(float).eps / max(np.max(speeds), np.max(sediment_c))
    source_speed = float(np.interp(source_depth, depths, speeds))
    all_rays: list[tuple[GamaFiniteBottomEigenray, ...]] = []
    for target in targets:
        roots: list[float] = []
        previous_slowness: float | None = None
        previous_residual: float | None = None
        for sample in samples:
            if sample is None:
                previous_slowness = None
                previous_residual = None
                continue
            candidate, total_range = sample
            residual = total_range - float(target)
            crosses_discontinuity = previous_slowness is not None and np.any(
                (discontinuities > previous_slowness)
                & (discontinuities < candidate)
            )
            if (
                previous_residual is not None
                and not crosses_discontinuity
                and previous_residual * residual < 0.0
            ):
                roots.append(
                    float(
                        brentq(
                            lambda slowness: total_range_at(slowness) - float(target),
                            previous_slowness,
                            candidate,
                            xtol=tolerance,
                        )
                    )
                )
            previous_slowness, previous_residual = candidate, residual

        unique: list[GamaFiniteBottomEigenray] = []
        for slowness in sorted(roots):
            if unique and np.isclose(
                slowness, unique[-1].slowness, rtol=0.0, atol=tolerance
            ):
                continue
            water, bottom = geometry_at(slowness)
            unique.append(
                GamaFiniteBottomEigenray(
                    reflection_boundaries=boundaries,
                    bottom_path=bottom_path,
                    slowness=slowness,
                    horizontal_range=float(target),
                    range_derivative=water.range_derivative + bottom.range_derivative,
                    travel_time=water.travel_time + bottom.travel_time,
                    path_length=water.path_length + bottom.path_length,
                    grazing_angle=float(np.arccos(slowness * source_speed)),
                    discontinuity_interval=int(
                        np.searchsorted(discontinuities, slowness, side="right")
                    ),
                )
            )
        all_rays.append(tuple(unique))
    return tuple(all_rays)


def gama_stratified_finite_bottom_caustic_pair(
    water_depths: npt.ArrayLike,
    water_speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    caustic: GamaFiniteBottomCaustic,
    sediment_depths: npt.ArrayLike,
    sediment_speeds: npt.ArrayLike,
    mismatches: Sequence[int],
    substrate_speed: float,
    *,
    frequency: float | None = None,
    sediment_densities: npt.ArrayLike | None = None,
    substrate_density: float | None = None,
    sediment_shear_speeds: npt.ArrayLike | None = None,
    substrate_shear_speed: float = 0.0,
) -> GamaFiniteBottomCausticPair:
    """Solve the two local finite-bottom roots on an insonified caustic side."""

    depths, speeds = _gama_validate_stratified_profile(water_depths, water_speeds)
    sediment_z, sediment_c = _gama_validate_stratified_profile(
        sediment_depths, sediment_speeds
    )
    if horizontal_range <= 0.0:
        raise ValueError("GAMA finite-bottom caustic-pair range must be positive")
    offset = horizontal_range - caustic.horizontal_range
    tolerance = max(1.0e-8, 1.0e-10 * abs(caustic.horizontal_range))
    if abs(offset) <= tolerance:
        raise ValueError("GAMA finite-bottom caustic pair is singular at caustic")
    if (caustic.is_minimum and offset < 0.0) or (
        not caustic.is_minimum and offset > 0.0
    ):
        raise ValueError("GAMA finite-bottom caustic pair lies on shadow side")
    boundaries = caustic.reflection_boundaries
    endpoints = (float(source_depth), *boundaries, float(receiver_depth))
    legs = tuple(
        (first, second)
        for first, second in zip(endpoints[:-1], endpoints[1:])
        if first != second
    )

    def geometry_at(slowness: float) -> tuple[GamaBottomPathGeometry, GamaBottomPathGeometry]:
        water = _gama_stratified_fixed_slowness_geometry(depths, speeds, legs, slowness)
        bottom = (
            gama_bottom_path_geometry(caustic.bottom_path, sediment_z, sediment_c, slowness)
            if frequency is None
            else gama_bottom_path_geometry_with_beam_displacement(
                caustic.bottom_path, sediment_z, sediment_c, sediment_densities,
                slowness, frequency, substrate_speed=substrate_speed,
                substrate_density=float(substrate_density),
                substrate_shear_speed=substrate_shear_speed,
            )
        )
        return water, bottom

    def residual(slowness: float) -> float:
        water, bottom = geometry_at(slowness)
        return water.horizontal_range + bottom.horizontal_range - horizontal_range

    axis = gama_stratified_finite_bottom_discontinuity_axis(
        depths, speeds, source_depth, receiver_depth, sediment_z, sediment_c,
        substrate_speed, caustic.bottom_path, mismatches,
        sediment_shear_speeds=sediment_shear_speeds,
        substrate_shear_speed=substrate_shear_speed,
    )
    center = float(caustic.slowness)
    center_residual = residual(center)

    def root_on_side(values: npt.NDArray[np.float64]) -> float:
        previous = center
        previous_residual = center_residual
        for value in values:
            try:
                current_residual = residual(float(value))
            except ValueError:
                continue
            if previous_residual * current_residual < 0.0:
                return float(brentq(
                    residual, previous, float(value),
                    xtol=np.finfo(float).eps / max(np.max(speeds), np.max(sediment_c)),
                ))
            previous, previous_residual = float(value), current_residual
        raise ValueError("GAMA finite-bottom caustic pair left local branch")

    lower = axis.slownesses[axis.slownesses < center]
    upper = axis.slownesses[axis.slownesses > center]
    if lower.size == 0 or upper.size == 0:
        raise ValueError("GAMA finite-bottom caustic has no local axis interval")
    # Stay inside the immediately adjacent DISCPNTS intervals; a remote root
    # belongs to another path/critical family rather than this local Airy pair.
    left_grid = np.linspace(center, float(lower[-1]), 129)[1:]
    right_grid = np.linspace(center, float(upper[0]), 129)[1:]
    first_slowness = root_on_side(left_grid)
    second_slowness = root_on_side(right_grid)

    def make_ray(slowness: float) -> GamaFiniteBottomEigenray:
        water, bottom = geometry_at(slowness)
        source_speed = float(np.interp(source_depth, depths, speeds))
        return GamaFiniteBottomEigenray(
            reflection_boundaries=boundaries,
            bottom_path=caustic.bottom_path,
            slowness=slowness,
            horizontal_range=float(horizontal_range),
            range_derivative=water.range_derivative + bottom.range_derivative,
            travel_time=water.travel_time + bottom.travel_time,
            path_length=water.path_length + bottom.path_length,
            grazing_angle=float(np.arccos(slowness * source_speed)),
            discontinuity_interval=caustic.discontinuity_interval,
        )

    first_ray, second_ray = make_ray(first_slowness), make_ray(second_slowness)
    return GamaFiniteBottomCausticPair(
        caustic=caustic,
        horizontal_range=float(horizontal_range),
        first_ray=first_ray,
        second_ray=second_ray,
        first_spreading=gama_finite_bottom_ray_spreading(
            depths, speeds, source_depth, receiver_depth, first_ray
        ),
        second_spreading=gama_finite_bottom_ray_spreading(
            depths, speeds, source_depth, receiver_depth, second_ray
        ),
    )


def gama_stratified_finite_bottom_shadow_coefficients(
    water_depths: npt.ArrayLike,
    water_speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    caustic: GamaFiniteBottomCaustic,
    sediment_depths: npt.ArrayLike,
    sediment_speeds: npt.ArrayLike,
    mismatches: Sequence[int],
    substrate_speed: float,
    *,
    frequency: float | None = None,
    sediment_densities: npt.ArrayLike | None = None,
    substrate_density: float | None = None,
    sediment_shear_speeds: npt.ArrayLike | None = None,
    substrate_shear_speed: float = 0.0,
    transmission: complex = 1.0 + 0.0j,
) -> GamaShadowCoefficients:
    """Derive native Airy shadow coefficients for a finite-bottom caustic."""

    depths, speeds = _gama_validate_stratified_profile(water_depths, water_speeds)
    sediment_z, sediment_c = _gama_validate_stratified_profile(sediment_depths, sediment_speeds)
    transfer = complex(transmission)
    if not np.isfinite(transfer.real) or not np.isfinite(transfer.imag):
        raise ValueError("GAMA finite-bottom shadow transmission must be finite")
    endpoints = (float(source_depth), *caustic.reflection_boundaries, float(receiver_depth))
    legs = tuple((first, second) for first, second in zip(endpoints[:-1], endpoints[1:]) if first != second)

    def range_at(slowness: float) -> float:
        water = _gama_stratified_fixed_slowness_geometry(depths, speeds, legs, slowness)
        bottom = (
            gama_bottom_path_geometry(caustic.bottom_path, sediment_z, sediment_c, slowness)
            if frequency is None else gama_bottom_path_geometry_with_beam_displacement(
                caustic.bottom_path, sediment_z, sediment_c, sediment_densities,
                slowness, frequency, substrate_speed=substrate_speed,
                substrate_density=float(substrate_density), substrate_shear_speed=substrate_shear_speed,
            )
        )
        return water.horizontal_range + bottom.horizontal_range

    axis = gama_stratified_finite_bottom_discontinuity_axis(
        depths, speeds, source_depth, receiver_depth, sediment_z, sediment_c,
        substrate_speed, caustic.bottom_path, mismatches,
        sediment_shear_speeds=sediment_shear_speeds,
        substrate_shear_speed=substrate_shear_speed,
    )
    slowness = caustic.slowness
    lower, upper = axis.slownesses[axis.slownesses < slowness], axis.slownesses[axis.slownesses > slowness]
    if lower.size == 0 or upper.size == 0:
        raise ValueError("GAMA finite-bottom shadow has no local axis interval")
    step = min(slowness - float(lower[-1]), float(upper[0]) - slowness) * 1.0e-3
    if step <= 0.0:
        raise ValueError("GAMA finite-bottom shadow has zero slowness interval")
    center_range = range_at(slowness)
    if not np.isclose(center_range, caustic.horizontal_range, rtol=1.0e-6, atol=1.0e-5):
        raise ValueError("GAMA finite-bottom shadow caustic does not match geometry")
    curvature = (range_at(slowness + step) - 2.0 * center_range + range_at(slowness - step)) / step**2
    source_speed = float(np.interp(source_depth, depths, speeds))
    receiver_speed = float(np.interp(receiver_depth, depths, speeds))
    source_root, receiver_root = 1.0 - (slowness * source_speed) ** 2, 1.0 - (slowness * receiver_speed) ** 2
    if curvature == 0.0 or source_root <= 0.0 or receiver_root <= 0.0:
        raise ValueError("GAMA finite-bottom shadow geometry is singular")
    spreading = np.sqrt(slowness * source_speed * receiver_speed / (np.sqrt(source_root * receiver_root) * abs(center_range)))
    inverse_cubic = abs(curvature / 2.0) ** (-1.0 / 3.0)
    orientation = float(np.copysign(1.0, curvature))
    magnitude = abs(transfer)
    first = np.sqrt(2.0 * np.pi) * inverse_cubic * spreading * magnitude
    gg2 = (source_root + receiver_root - source_root * receiver_root) / (source_root * receiver_root * slowness)
    second = 0.5 * orientation * np.sqrt(2.0 * np.pi) * gg2 * inverse_cubic**2 * spreading * magnitude
    return GamaShadowCoefficients(
        caustic=caustic, range_curvature=float(curvature),
        xairy_factor=float(orientation * inverse_cubic),
        first_coefficient=float(first), derivative_coefficient=float(second),
        phase_offset=float(np.angle(transfer)),
    )


def _gama_path_maximum_speed(
    profile_depths: npt.NDArray[np.float64],
    profile_speeds: npt.NDArray[np.float64],
    legs: Sequence[tuple[float, float]],
) -> float:
    """Return the greatest speed visited by a sequence of vertical legs."""

    if not legs:
        return 0.0
    values: list[float] = []
    intervals: list[tuple[float, float]] = []
    for first, second in legs:
        lower, upper = sorted((first, second))
        values.extend(
            (
                float(np.interp(first, profile_depths, profile_speeds)),
                float(np.interp(second, profile_depths, profile_speeds)),
            )
        )
        intervals.append((lower, upper))

    # Ordered turning paths revisit the same water-column intervals at every
    # surface/bottom reflection.  The admissibility test only needs the union
    # of those vertical intervals, not a repeated scan for each traversed
    # leg.  Preserve the individual endpoint samples above (so non-monotonic
    # but piecewise-linear profiles retain their exact extrema), then merge
    # overlapping intervals before selecting interior profile knots.
    merged: list[list[float]] = []
    for lower, upper in sorted(intervals):
        if not merged or lower > merged[-1][1]:
            merged.append([lower, upper])
        else:
            merged[-1][1] = max(merged[-1][1], upper)
    for lower, upper in merged:
        values.extend(
            profile_speeds[(profile_depths > lower) & (profile_depths < upper)]
        )
    return max(values)


def _gama_stratified_path_integrals(
    profile_depths: npt.NDArray[np.float64],
    profile_speeds: npt.NDArray[np.float64],
    legs: Sequence[tuple[float, float]],
    slowness: float,
) -> tuple[float, float, float]:
    """Return range, time and geometric length for fixed Snell slowness.

    The profile is linear between its supplied nodes, so these are the closed
    form integrals used by GAMARAY's linear ``rdrlay``/``tmatlay`` branch.
    Keeping them analytic also makes the square-root endpoint at a turn
    well-defined without quadrature warnings.
    """

    def speed_at(depth: float) -> float:
        return float(np.interp(depth, profile_depths, profile_speeds))

    if slowness == 0.0:
        travel_time = 0.0
        path_length = 0.0
        for first, second in legs:
            lower, upper = sorted((first, second))
            knots = np.concatenate(
                (
                    np.asarray([lower]),
                    profile_depths[
                        (profile_depths > lower) & (profile_depths < upper)
                    ],
                    np.asarray([upper]),
                )
            )
            for start, stop in zip(knots[:-1], knots[1:]):
                start, stop = float(start), float(stop)
                speed_start, speed_stop = speed_at(start), speed_at(stop)
                gradient = (speed_stop - speed_start) / (stop - start)
                path_length += stop - start
                travel_time += (
                    (stop - start) / speed_start
                    if gradient == 0.0
                    else np.log(speed_stop / speed_start) / gradient
                )
        return 0.0, float(travel_time), float(path_length)

    def integrate_leg(first: float, second: float) -> tuple[float, float, float]:
        lower, upper = sorted((first, second))
        knots = np.concatenate(
            (
                np.asarray([lower]),
                profile_depths[
                    (profile_depths > lower) & (profile_depths < upper)
                ],
                np.asarray([upper]),
            )
        )

        horizontal = 0.0
        travel_time = 0.0
        path_length = 0.0
        for start, stop in zip(knots[:-1], knots[1:]):
            start = float(start)
            stop = float(stop)
            speed_start, speed_stop = speed_at(start), speed_at(stop)
            gradient = (speed_stop - speed_start) / (stop - start)
            start_value = float(np.clip(slowness * speed_start, 0.0, 1.0))
            stop_value = float(np.clip(slowness * speed_stop, 0.0, 1.0))
            start_root = np.sqrt(1.0 - start_value**2)
            stop_root = np.sqrt(1.0 - stop_value**2)
            if np.isclose(gradient, 0.0, rtol=0.0, atol=1.0e-14):
                if start_root == 0.0:
                    return float("inf"), float("inf"), float("inf")
                thickness = stop - start
                horizontal += start_value * thickness / start_root
                travel_time += thickness / (speed_start * start_root)
                path_length += thickness / start_root
            else:
                horizontal += (start_root - stop_root) / (slowness * gradient)
                path_length += (
                    np.arcsin(stop_value) - np.arcsin(start_value)
                ) / (slowness * gradient)
                time_start = np.log(start_value / (1.0 + start_root))
                time_stop = np.log(stop_value / (1.0 + stop_root))
                travel_time += (time_stop - time_start) / gradient
        return horizontal, travel_time, path_length

    parts = [integrate_leg(first, second) for first, second in legs]
    return tuple(float(sum(values)) for values in zip(*parts, strict=True))


def _gama_stratified_path_eigenray(
    profile_depths: npt.NDArray[np.float64],
    profile_speeds: npt.NDArray[np.float64],
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    boundaries: Sequence[float],
    *,
    image_depth: float,
    surface_bounces: int,
    bottom_bounces: int,
) -> GamaEigenray:
    """Solve one non-turning GAMARAY path from its ordered boundary visits.

    ``RAYS`` represents each ocean path as a sum of vertical legs and finds a
    common Snell invariant.  This is the fluid, piecewise-linear counterpart:
    it deliberately stops before the original program's turning-point and
    caustic search, but retains the same path geometry for direct and
    surface/bottom reflected rays.
    """

    if horizontal_range <= 0.0:
        raise ValueError("GAMA ray range must be positive")
    endpoints = np.asarray(
        (source_depth, *boundaries, receiver_depth), dtype=np.float64
    )
    if np.any(endpoints < profile_depths[0]) or np.any(
        endpoints > profile_depths[-1]
    ):
        raise ValueError("GAMA ray endpoints lie outside the SVP")

    legs = tuple(
        (float(first), float(second))
        for first, second in zip(endpoints[:-1], endpoints[1:])
        if first != second
    )

    def speed_at(depth: float) -> float:
        return float(np.interp(depth, profile_depths, profile_speeds))

    maximum_speed = (
        _gama_path_maximum_speed(profile_depths, profile_speeds, legs)
        if legs
        else speed_at(source_depth)
    )

    # A horizontal direct ray is the limiting (zero-grazing) member of the
    # same family.  The vertical-leg integral is empty, so solve it directly.
    if not legs:
        adjacent = (profile_depths[:-1] <= source_depth) & (source_depth <= profile_depths[1:])
        if np.any(np.diff(profile_speeds)[adjacent] != 0.0):
            raise ValueError("GAMA ray reaches a turning point before range")
        local_speed = speed_at(source_depth)
        return GamaEigenray(
            image_depth=image_depth,
            surface_bounces=surface_bounces,
            bottom_bounces=bottom_bounces,
            path_length=float(horizontal_range),
            travel_time=float(horizontal_range / local_speed),
            grazing_angle=0.0,
        )

    def horizontal_distance(slowness: float) -> float:
        return _gama_stratified_path_integrals(
            profile_depths, profile_speeds, legs, slowness
        )[0]

    limiting_slowness = (1.0 - 1.0e-10) / maximum_speed
    if horizontal_distance(limiting_slowness) < horizontal_range:
        raise ValueError("GAMA ray reaches a turning point before range")
    slowness = brentq(
        lambda value: horizontal_distance(value) - horizontal_range,
        0.0,
        limiting_slowness,
        xtol=np.finfo(np.float64).eps / maximum_speed,
    )
    _, travel_time, path_length = _gama_stratified_path_integrals(
        profile_depths, profile_speeds, legs, slowness
    )
    return GamaEigenray(
        image_depth=image_depth,
        surface_bounces=surface_bounces,
        bottom_bounces=bottom_bounces,
        path_length=path_length,
        travel_time=travel_time,
        grazing_angle=float(np.arccos(slowness * speed_at(source_depth))),
    )


def _gama_turning_path_candidate(
    profile_depths: npt.NDArray[np.float64],
    profile_speeds: npt.NDArray[np.float64],
    source_depth: float,
    receiver_depth: float,
    turning_depth: float,
    *,
    boundaries: Sequence[float] = (),
    post_boundaries: Sequence[float] = (),
    image_depth: float | None = None,
    surface_bounces: int = 0,
    bottom_bounces: int = 0,
) -> tuple[GamaEigenray, float] | None:
    """Return one turning path through ordered boundary visits, if valid."""

    turn_speed = float(np.interp(turning_depth, profile_depths, profile_speeds))
    before = tuple(float(boundary) for boundary in boundaries)
    after = tuple(float(boundary) for boundary in post_boundaries)
    endpoints = (source_depth, *before, turning_depth, *after, receiver_depth)
    legs = tuple(
        (float(first), float(second))
        for first, second in zip(endpoints[:-1], endpoints[1:])
        if first != second
    )
    if not legs or _gama_path_maximum_speed(
        profile_depths, profile_speeds, legs
    ) > turn_speed * (1.0 + 2.0e-14):
        return None
    horizontal, travel_time, path_length = _gama_stratified_path_integrals(
        profile_depths, profile_speeds, legs, 1.0 / turn_speed
    )
    if not np.isfinite(horizontal):
        return None
    return (
        GamaEigenray(
            image_depth=source_depth if image_depth is None else image_depth,
            surface_bounces=surface_bounces,
            bottom_bounces=bottom_bounces,
            path_length=path_length,
            travel_time=travel_time,
            grazing_angle=float(
                np.arccos(
                    np.interp(source_depth, profile_depths, profile_speeds)
                    / turn_speed
                )
            ),
            turning_depth=float(turning_depth),
            reflection_boundaries=before + after,
            turn_boundary_index=len(before),
            phase_stationary_points=1,
        ),
        horizontal,
    )


def _gama_reflection_boundaries(
    ray: GamaEigenray, water_depth: float, source_depth: float
) -> tuple[float, ...]:
    """Recover an alternating boundary sequence from GAMARAY image metadata."""

    bounce_count = ray.surface_bounces + ray.bottom_bounces
    if bounce_count == 0:
        return ()
    for first in ("surface", "bottom"):
        path = tuple(
            first if index % 2 == 0 else (
                "bottom" if first == "surface" else "surface"
            )
            for index in range(bounce_count)
        )
        if path.count("surface") != ray.surface_bounces:
            continue
        image_depth = source_depth
        for boundary in path:
            image_depth = -image_depth if boundary == "surface" else (
                2.0 * water_depth - image_depth
            )
        if np.isclose(image_depth, ray.image_depth, rtol=0.0, atol=1.0e-9):
            yield tuple(
                0.0 if item == "surface" else water_depth for item in path
            )


def _gama_ray_reflection_path(
    ray: GamaEigenray,
    water_depth: float,
    source_depth: float,
) -> tuple[tuple[float, ...], int]:
    """Return an unambiguous ordered boundary path and turn insertion point."""

    boundary_count = ray.surface_bounces + ray.bottom_bounces
    if ray.reflection_boundaries:
        sequence = tuple(float(value) for value in ray.reflection_boundaries)
        if (
            len(sequence) != boundary_count
            or any(value not in (0.0, water_depth) for value in sequence)
            or sequence.count(0.0) != ray.surface_bounces
            or sequence.count(water_depth) != ray.bottom_bounces
            or not 0 <= ray.turn_boundary_index <= len(sequence)
        ):
            raise ValueError("GAMA ray has inconsistent ordered reflection metadata")
        return sequence, ray.turn_boundary_index
    alternatives = (
        ((),)
        if boundary_count == 0
        else tuple(_gama_reflection_boundaries(ray, water_depth, source_depth))
    )
    if len(alternatives) != 1:
        raise ValueError("GAMA ray metadata does not identify an alternating path")
    sequence = alternatives[0]
    # Historical rays encode all reflections before the one retained turn.
    return sequence, len(sequence)


def gama_stratified_ray_spreading(
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    ray: GamaEigenray,
) -> GamaRaySpreading:
    """Evaluate GAMARAY's regular-ray geometrical spreading formula.

    This is the ``gsl`` term in ``FOUND``: it includes the native endpoint
    factors and signed derivative of the ray range with respect to Snell
    slowness, but deliberately excludes reflection/scattering and attenuation
    factors.  It is undefined at a caustic, where GAMARAY switches to Airy
    pair or shadow handling.
    """

    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    if not profile_depths[0] <= source_depth <= profile_depths[-1]:
        raise ValueError("GAMA source depth lies outside the SVP")
    if not profile_depths[0] <= receiver_depth <= profile_depths[-1]:
        raise ValueError("GAMA receiver depth lies outside the SVP")
    water_depth = float(profile_depths[-1])
    source_speed = float(np.interp(source_depth, profile_depths, profile_speeds))
    receiver_speed = float(np.interp(receiver_depth, profile_depths, profile_speeds))
    slowness = float(np.cos(ray.grazing_angle) / source_speed)
    if slowness <= 0.0:
        raise ValueError("GAMA geometrical spreading is undefined for a vertical ray")

    if ray.turning_depth is None:
        boundaries, _ = _gama_ray_reflection_path(
            ray, water_depth, source_depth
        )
        if not boundaries and source_depth == receiver_depth:
            adjacent = (profile_depths[:-1] <= source_depth) & (source_depth <= profile_depths[1:])
            if np.any(np.diff(profile_speeds)[adjacent] != 0.0):
                raise ValueError("GAMA horizontal spreading requires a locally constant speed")
            if ray.path_length <= 0.0 or not np.isfinite(ray.path_length):
                raise ValueError("GAMA horizontal path length must be positive and finite")
            magnitude = 1.0 / ray.path_length
            return GamaRaySpreading(
                slowness,
                None,
                magnitude,
                magnitude,
                "horizontal-limit; vertical-leg derivative unavailable",
            )
        legs = tuple(
            (first, second)
            for first, second in zip(
                (source_depth, *boundaries), (*boundaries, receiver_depth)
            )
            if first != second
        )

        def range_at(value: float) -> float:
            return _gama_stratified_path_integrals(
                profile_depths, profile_speeds, legs, value
            )[0]

    else:
        turning_depth = float(ray.turning_depth)
        index = int(np.searchsorted(profile_depths, turning_depth, side="right") - 1)
        index = min(max(index, 0), profile_depths.size - 2)
        first_depth, second_depth = profile_depths[index : index + 2]
        first_speed, second_speed = profile_speeds[index : index + 2]
        gradient = (second_speed - first_speed) / (second_depth - first_depth)
        if gradient == 0.0:
            raise ValueError("GAMA turning ray cannot lie in a constant-speed layer")
        boundaries, turn_boundary_index = _gama_ray_reflection_path(
            ray, water_depth, source_depth
        )
        before = boundaries[:turn_boundary_index]
        after = boundaries[turn_boundary_index:]

        def range_at(value: float) -> float:
            depth = float(first_depth + (1.0 / value - first_speed) / gradient)
            candidate = _gama_turning_path_candidate(
                profile_depths,
                profile_speeds,
                source_depth,
                receiver_depth,
                depth,
                boundaries=before,
                post_boundaries=after,
                image_depth=ray.image_depth,
                surface_bounces=ray.surface_bounces,
                bottom_bounces=ray.bottom_bounces,
            )
            if candidate is None:
                raise ValueError("GAMA perturbed turning ray left its valid branch")
            return candidate[1]

    ray_range = range_at(slowness)
    endpoint_turn = (
        ray.turning_depth is not None
        and min(
            abs(float(ray.turning_depth) - source_depth),
            abs(float(ray.turning_depth) - receiver_depth),
        ) <= 1.0e-3
    )
    # A turn within one millimetre of an endpoint has a sharply curved
    # range--Snell relation.  Its ordinary central probe straddles too much
    # of that curve even when both samples remain valid; use the fine limit
    # that agrees with GAMARAY's analytic RDRCALC derivative.
    step = max(
        1.0e-15,
        abs(slowness) * (1.0e-10 if endpoint_turn else 1.0e-8),
    )
    # A turning root can lie on either edge of its admissible continuation
    # interval.  ``RAYS`` still retains that root, so its spreading must use
    # the available interior side rather than assuming that the positive
    # perturbation is valid.  In particular, a horizontally tilted array
    # changes the endpoint enough for different elements to land on opposite
    # edges of the same branch.
    derivative: float | None = None
    valid_side: int | None = None
    for _ in range(12):
        try:
            positive_range = range_at(slowness + step)
        except ValueError:
            positive_range = None
        try:
            negative_range = range_at(slowness - step)
        except ValueError:
            negative_range = None
        if positive_range is not None and negative_range is not None:
            derivative = (positive_range - negative_range) / (2.0 * step)
            break
        if positive_range is not None:
            valid_side = 1
        elif negative_range is not None:
            valid_side = -1
        step *= 0.1
    if derivative is None and valid_side is not None:
        # The one-sided range function becomes particularly curved when the
        # turning point approaches a source or receiver endpoint.  The usual
        # 1e-8 relative step then overstates ``dR/da`` by orders of magnitude.
        # A fine, still well-resolved side probe mirrors GAMARAY's analytic
        # ``RDRCALC`` limit without crossing its branch boundary.
        edge_step = max(1.0e-15, abs(slowness) * 1.0e-12)
        try:
            edge_range = range_at(slowness + valid_side * edge_step)
        except ValueError:
            edge_range = None
        if edge_range is not None:
            derivative = (
                (edge_range - ray_range) / edge_step
                if valid_side > 0
                else (ray_range - edge_range) / edge_step
            )
    if derivative is None:
        raise ValueError(
            "GAMA turning-ray spreading has no valid perturbation on either side"
        )
    endpoint_source = 1.0 - (slowness * source_speed) ** 2
    endpoint_receiver = 1.0 - (slowness * receiver_speed) ** 2
    denominator = np.sqrt(endpoint_source * endpoint_receiver) * abs(
        ray_range * derivative
    )
    if denominator <= 0.0 or not np.isfinite(denominator):
        raise ValueError("GAMA geometrical spreading is singular at this ray")
    magnitude = float(np.sqrt(slowness * source_speed * receiver_speed / denominator))
    return GamaRaySpreading(
        slowness=slowness,
        range_derivative=float(derivative),
        magnitude=magnitude,
        signed_magnitude=float(np.copysign(magnitude, derivative)),
    )


def gama_finite_bottom_ray_spreading(
    water_depths: npt.ArrayLike,
    water_speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    ray: GamaFiniteBottomEigenray,
) -> GamaRaySpreading:
    """Evaluate ``FOUND`` geometrical spreading for a finite-bottom ray.

    ``ray.range_derivative`` already contains the water and finite-bottom
    ``RDRSUM`` contributions at the common Snell invariant, so the original
    endpoint form of ``gsl`` applies without approximation. The function is
    intentionally singular at a horizontal direct ray or caustic, where the
    native controller uses a separate limiting or Airy construction.
    """

    depths, speeds = _gama_validate_stratified_profile(water_depths, water_speeds)
    if not depths[0] <= source_depth <= depths[-1] or not depths[0] <= receiver_depth <= depths[-1]:
        raise ValueError("GAMA finite-bottom ray endpoints lie outside the water SVP")
    source_speed = float(np.interp(source_depth, depths, speeds))
    receiver_speed = float(np.interp(receiver_depth, depths, speeds))
    slowness = float(ray.slowness)
    if slowness <= 0.0 or not np.isfinite(slowness):
        raise ValueError("GAMA finite-bottom spreading needs positive finite slowness")
    source_factor = 1.0 - (slowness * source_speed) ** 2
    receiver_factor = 1.0 - (slowness * receiver_speed) ** 2
    denominator = np.sqrt(source_factor * receiver_factor) * abs(
        ray.horizontal_range * ray.range_derivative
    )
    if denominator <= 0.0 or not np.isfinite(denominator):
        raise ValueError("GAMA finite-bottom spreading is singular at this ray")
    magnitude = float(
        np.sqrt(slowness * source_speed * receiver_speed / denominator)
    )
    return GamaRaySpreading(
        slowness=slowness,
        range_derivative=float(ray.range_derivative),
        magnitude=magnitude,
        signed_magnitude=float(np.copysign(magnitude, ray.range_derivative)),
    )


def gama_regular_ray_response(
    frequencies: npt.ArrayLike,
    ray: GamaEigenray,
    spreading: GamaRaySpreading,
    *,
    attenuation_exponent: float = 0.0,
    transmission: complex = 1.0 + 0.0j,
    phase_offset: float = 0.0,
) -> npt.NDArray[np.complex128]:
    """Return GAMARAY's coherent regular-ray frequency response.

    This is the non-caustic ``RAYCALC`` path: ``abs(gsl) * trm`` times the
    frequency-linear ``EXPO`` attenuation and propagation/reflection phase.
    ``transmission`` represents the already-combined reflection/conversion
    factor (``trm * exp(i*trp)``).  A negative signed geometrical spreading
    receives ORCA/GAMARAY's ``+pi/2`` Maslov correction before summation.
    Shadow and caustic-pair Airy responses deliberately remain separate.
    """

    values = np.asarray(frequencies, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or np.any(values <= 0.0):
        raise ValueError("GAMA ray response requires positive frequencies")
    if attenuation_exponent < 0.0:
        raise ValueError("GAMA attenuation exponent cannot be negative")
    transfer = np.asarray(transmission, dtype=np.complex128)
    if transfer.ndim > 1 or (transfer.ndim == 1 and transfer.shape != values.shape):
        raise ValueError("GAMA ray transmission must be scalar or match frequencies")
    if np.any(~np.isfinite(transfer.real)) or np.any(~np.isfinite(transfer.imag)):
        raise ValueError("GAMA ray transmission must be finite")
    if not np.isfinite(ray.travel_time) or ray.travel_time < 0.0:
        raise ValueError("GAMA ray travel time must be finite and nonnegative")
    if spreading.magnitude < 0.0 or not np.isfinite(spreading.magnitude):
        raise ValueError("GAMA ray spreading magnitude must be finite and nonnegative")
    # ``fax2`` follows the native option-reader initialization.
    attenuation = np.exp(
        np.maximum(
            -656.0,
            -np.log(10.0) / 20000.0 * values * attenuation_exponent,
        )
    )
    if ray.phase_stationary_points < 0:
        raise ValueError("GAMA ray stationary-phase count cannot be negative")
    maslov = np.pi / 2.0 if spreading.signed_magnitude < 0.0 else 0.0
    # ``RAYCALC`` receives ``nps`` from ``record``.  A negative signed GSL
    # decrements it and supplies the local +pi/2 convention; one direct
    # turning point therefore cancels that local correction rather than
    # accumulating a spurious extra quarter cycle.
    maslov -= np.pi / 2.0 * ray.phase_stationary_points
    phase = 2.0 * np.pi * values * ray.travel_time + phase_offset + maslov
    return np.asarray(
        spreading.magnitude * transfer * attenuation * np.exp(1j * phase),
        dtype=np.complex128,
    )


def gama_fluid_boundary_reflection(
    frequencies: npt.ArrayLike,
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    ray: GamaEigenray,
    *,
    bottom_speed: float | None = None,
    bottom_density: float | None = None,
    bottom_layers: Sequence[OasesLayer] | None = None,
    water_density: float = 1.0,
) -> npt.NDArray[np.complex128]:
    """Return surface and fluid-bottom factors for one reflected GAMA ray.

    This is the interface-reflection subset of GAMARAY's ``rtc_multi``
    bookkeeping.
    Surface reflections contribute ``-1``; each bottom reflection uses the
    verified OASR plane-wave fluid-interface coefficient at the identical
    Snell invariant.  ``bottom_layers`` may additionally describe finite,
    finite fluid sediment layers followed by a fluid or elastic half-space;
    OASR applies their multiple-reflection/P--SV recursion.  Scattering
    remains outside this function.
    """

    values = np.asarray(frequencies, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or np.any(values <= 0.0):
        raise ValueError("GAMA boundary reflection requires positive frequencies")
    if ray.surface_bounces < 0 or ray.bottom_bounces < 0:
        raise ValueError("GAMA reflection counts cannot be negative")
    surface_factor = (-1.0 + 0.0j) ** ray.surface_bounces
    # A surface-only path does not encounter the fluid-bottom interface, so
    # do not demand a propagating bottom incidence or bottom material model.
    if ray.bottom_bounces == 0:
        return np.full(values.shape, surface_factor, dtype=np.complex128)
    if water_density <= 0.0:
        raise ValueError("GAMA fluid reflection water density must be positive")
    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    source_speed = float(np.interp(source_depth, profile_depths, profile_speeds))
    slowness = float(np.cos(ray.grazing_angle) / source_speed)
    bottom_water_speed = float(profile_speeds[-1])
    incidence = slowness * bottom_water_speed
    if incidence < 0.0 or incidence > 1.0 + 1.0e-12:
        raise ValueError("GAMA ray is not propagating at the fluid bottom")
    angle_degrees = float(np.rad2deg(np.arcsin(np.clip(incidence, 0.0, 1.0))))
    incident_layer = OasesLayer(
        0.0, bottom_water_speed, 0.0, 0.0, 0.0, water_density
    )
    if bottom_layers is None:
        if (
            bottom_speed is None
            or bottom_density is None
            or bottom_speed <= 0.0
            or bottom_density <= 0.0
        ):
            raise ValueError(
                "GAMA fluid reflection needs positive bottom speed and density"
            )
        layers = (
            incident_layer,
            OasesLayer(0.0, bottom_speed, 0.0, 0.0, 0.0, bottom_density),
        )
    else:
        if not bottom_layers:
            raise ValueError("GAMA fluid reflection stack cannot be empty")
        layers = (incident_layer, *bottom_layers)
    bottom = np.asarray(
        [
            acoustic_reflection_coefficient(layers, float(frequency), [angle_degrees])[0]
            for frequency in values
        ],
        dtype=np.complex128,
    )
    return np.asarray(surface_factor * bottom**ray.bottom_bounces, dtype=np.complex128)


def gama_boundary_scattering_factor(
    frequencies: npt.ArrayLike,
    *,
    bounce_count: int,
    slowness: float,
    interface_speed: float,
    limiting_slowness: float,
    scattering: GamaBoundaryScattering | None,
) -> npt.NDArray[np.complex128]:
    """Evaluate GAMARAY ``sscalc``'s analytic loss for one boundary.

    The return has one factor per bounce. It is real for GAMARAY's four
    analytic models and complex for its tabulated amplitude/phase model.
    """

    values = np.asarray(frequencies, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or np.any(values <= 0.0):
        raise ValueError("GAMA scattering frequencies must be positive")
    if bounce_count < 0:
        raise ValueError("GAMA scattering bounce count cannot be negative")
    if interface_speed <= 0.0 or limiting_slowness <= 0.0:
        raise ValueError("GAMA scattering speeds and limiting slowness must be positive")
    if scattering is None or scattering.model == "none" or bounce_count == 0:
        return np.ones(values.shape, dtype=np.complex128)
    if slowness > limiting_slowness:
        return np.ones(values.shape, dtype=np.complex128)
    model = scattering.model
    if model not in {
        "eckart",
        "modified_eckart",
        "beckmann_spizzichino",
        "uniform",
        "loss_table",
    }:
        raise ValueError(f"unsupported GAMA scattering model: {model}")
    cosine = float(np.clip(slowness * interface_speed, -1.0, 1.0))
    sine_squared = 1.0 - cosine**2
    if model == "loss_table":
        table = scattering.loss_table
        if table is None:
            raise ValueError("GAMA loss-table scattering needs a loss table")
        angles = np.asarray(table.angles_degrees, dtype=np.float64)
        table_frequencies = np.asarray(table.frequencies, dtype=np.float64)
        losses = np.asarray(table.loss_db, dtype=np.float64)
        phases = np.asarray(table.phases_degrees, dtype=np.float64)
        if (
            angles.ndim != 1
            or table_frequencies.ndim != 1
            or angles.size < 2
            or table_frequencies.size < 2
            or np.any(np.diff(angles) <= 0.0)
            or np.any(np.diff(table_frequencies) <= 0.0)
            or losses.shape != (angles.size, table_frequencies.size)
            or phases.shape != losses.shape
        ):
            raise ValueError("GAMA loss-table scattering has an invalid grid")
        angle = float(np.rad2deg(np.arccos(cosine)))
        phase_unwrapped = np.rad2deg(
            np.unwrap(np.unwrap(np.deg2rad(phases), axis=1), axis=0)
        )
        upper = int(np.clip(np.searchsorted(angles, angle, side="right"), 1, angles.size - 1))
        lower = upper - 1
        fraction = (np.clip(angle, angles[0], angles[-1]) - angles[lower]) / (
            angles[upper] - angles[lower]
        )
        low_loss = np.interp(values, table_frequencies, losses[lower])
        high_loss = np.interp(values, table_frequencies, losses[upper])
        low_phase = np.interp(values, table_frequencies, phase_unwrapped[lower])
        high_phase = np.interp(values, table_frequencies, phase_unwrapped[upper])
        magnitude = 10.0 ** (
            -bounce_count * ((1.0 - fraction) * low_loss + fraction * high_loss) / 20.0
        )
        phase = np.deg2rad(
            bounce_count * ((1.0 - fraction) * low_phase + fraction * high_phase)
        )
        return np.asarray(magnitude * np.exp(1j * phase), dtype=np.complex128)
    if model == "uniform":
        magnitude = np.full(
            values.shape,
            10.0 ** (-abs(scattering.loss_db) * bounce_count / 20.0),
            dtype=np.float64,
        )
    elif model == "eckart":
        sigma = 1.4102686e-3 * scattering.wind_speed**2
        magnitude = np.exp(
            -2.0
            * bounce_count
            * sine_squared
            * (2.0 * np.pi * sigma / interface_speed) ** 2
            * values**2
        )
    elif model == "modified_eckart":
        sigma = 1.4102686e-3 * scattering.wind_speed**2
        argument = (
            2.0
            * sine_squared
            * (2.0 * np.pi * sigma / interface_speed) ** 2
            * values**2
        )
        # ``BESL0(-arg2)*EXP(arg2)`` in ``sscalc`` is scaled I0.
        magnitude = np.maximum(i0e(argument) ** bounce_count, 0.2818383)
    else:
        grazing = float(np.arccos(cosine))
        sine = float(np.sin(grazing))
        mean_length = 500.0 / (3.0 + 2.6 * scattering.wind_speed)
        ratio = 1.0 if grazing == 0.0 else sine / grazing
        value = sine - ratio * np.exp(-mean_length * grazing**2 / 4.0) / np.sqrt(
            mean_length * np.pi
        )
        per_bounce = np.sqrt(1.0 - min(0.99, max(value, sine / 2.0)))
        frequency_wind = 1.16e-5 * scattering.wind_speed**2 * values
        magnitude = (
            0.3 + 0.7 / (1.0 + 0.01 * frequency_wind**2)
        ) * per_bounce**bounce_count
    return np.asarray(magnitude, dtype=np.complex128)


def _gama_stratified_reflected_field_with_count(
    frequencies: npt.ArrayLike,
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    *,
    bottom_speed: float | None = None,
    bottom_density: float | None = None,
    bottom_layers: Sequence[OasesLayer] | None = None,
    water_density: float = 1.0,
    maximum_bounces: int = 1,
    attenuation_exponent: float = 0.0,
    surface_scattering: GamaBoundaryScattering | None = None,
    bottom_scattering: GamaBoundaryScattering | None = None,
) -> tuple[npt.NDArray[np.complex128], int]:
    """Coherently sum non-turning direct and fluid-boundary-reflected rays."""

    values = np.asarray(frequencies, dtype=np.float64)
    rays = gama_stratified_eigenrays(
        depths,
        speeds,
        source_depth,
        receiver_depth,
        horizontal_range,
        maximum_bounces=maximum_bounces,
    )
    response = np.zeros(values.shape, dtype=np.complex128)
    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    limiting_slowness = 1.0 / float(np.max(profile_speeds))
    source_speed = float(np.interp(source_depth, profile_depths, profile_speeds))
    for ray in rays:
        spreading = gama_stratified_ray_spreading(
            depths, speeds, source_depth, receiver_depth, ray
        )
        slowness = float(np.cos(ray.grazing_angle) / source_speed)
        scattering = gama_boundary_scattering_factor(
            values,
            bounce_count=ray.surface_bounces,
            slowness=slowness,
            interface_speed=float(profile_speeds[0]),
            limiting_slowness=limiting_slowness,
            scattering=surface_scattering,
        ) * gama_boundary_scattering_factor(
            values,
            bounce_count=ray.bottom_bounces,
            slowness=slowness,
            interface_speed=float(profile_speeds[-1]),
            limiting_slowness=limiting_slowness,
            scattering=bottom_scattering,
        )
        response += gama_regular_ray_response(
            values,
            ray,
            spreading,
            attenuation_exponent=attenuation_exponent,
            transmission=scattering * gama_fluid_boundary_reflection(
                values,
                depths,
                speeds,
                source_depth,
                ray,
                bottom_speed=bottom_speed,
                bottom_density=bottom_density,
                bottom_layers=bottom_layers,
                water_density=water_density,
            ),
        )
    return np.asarray(response, dtype=np.complex128), len(rays)


def gama_stratified_reflected_field(
    frequencies: npt.ArrayLike,
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    *,
    bottom_speed: float | None = None,
    bottom_density: float | None = None,
    bottom_layers: Sequence[OasesLayer] | None = None,
    water_density: float = 1.0,
    maximum_bounces: int = 1,
    attenuation_exponent: float = 0.0,
    surface_scattering: GamaBoundaryScattering | None = None,
    bottom_scattering: GamaBoundaryScattering | None = None,
) -> npt.NDArray[np.complex128]:
    """Coherently sum non-turning direct and fluid-boundary-reflected rays."""
    response, _ = _gama_stratified_reflected_field_with_count(
        frequencies,
        depths,
        speeds,
        source_depth,
        receiver_depth,
        horizontal_range,
        bottom_speed=bottom_speed,
        bottom_density=bottom_density,
        bottom_layers=bottom_layers,
        water_density=water_density,
        maximum_bounces=maximum_bounces,
        attenuation_exponent=attenuation_exponent,
        surface_scattering=surface_scattering,
        bottom_scattering=bottom_scattering,
    )
    return response


def gama_isovelocity_reflected_grid(
    frequency_hz: float,
    water_depth: float,
    sound_speed: float,
    source_depth: float,
    receiver_depths: npt.ArrayLike,
    ranges: npt.ArrayLike,
    *,
    bottom_speed: float,
    bottom_density: float,
    bottom_attenuation_p: float = 0.0,
    water_density: float = 1.0,
    maximum_bounces: int = 80,
    cutoff_db: float | None = 60.0,
) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.int64], dict[str, Any]]:
    """Vectorized homogeneous-waveguide GAMA image summation with cutdb early stop.

    Mirrors GAMARAY's ``RAYS``/``FOUND`` bounce-order marching and ``cutmag``
    weak-ray pruning (default ``cutdb=60`` dB from ``saga_getdat1.f``) for a
    lossless constant-speed water column over a fluid halfspace.
    """
    freq = float(frequency_hz)
    depth = float(water_depth)
    c_water = float(sound_speed)
    z_src = float(source_depth)
    z_rec = np.asarray(receiver_depths, dtype=np.float64)
    r_grid = np.asarray(ranges, dtype=np.float64)
    if not np.isfinite(freq) or freq <= 0.0:
        raise ValueError("GAMA frequency must be positive and finite")
    if not np.isfinite(depth) or depth <= 0.0 or not np.isfinite(c_water) or c_water <= 0.0:
        raise ValueError("GAMA waveguide depth and sound speed must be positive")
    if not 0.0 <= z_src <= depth:
        raise ValueError("GAMA source depth lies outside the water column")
    if z_rec.ndim != 1 or z_rec.size == 0 or not np.all(np.isfinite(z_rec)) or np.any((z_rec < 0.0) | (z_rec > depth)):
        raise ValueError("GAMA receiver depths must lie within the water column")
    if r_grid.ndim != 1 or r_grid.size == 0 or not np.all(np.isfinite(r_grid)) or np.any(r_grid <= 0.0):
        raise ValueError("GAMA ranges must be positive and finite")
    if maximum_bounces < 0:
        raise ValueError("GAMA maximum bounce count cannot be negative")
    if bottom_speed <= 0.0 or bottom_density <= 0.0 or water_density <= 0.0 or bottom_attenuation_p < 0.0:
        raise ValueError("GAMA fluid interface properties must be valid")
    if cutoff_db is not None and (not np.isfinite(cutoff_db) or cutoff_db <= 0.0):
        raise ValueError("GAMA cutoff_db must be positive and finite")

    nz, nr = z_rec.size, r_grid.size
    pressure = np.zeros((nz, nr), dtype=np.complex128)
    ray_counts = np.zeros((nz, nr), dtype=np.int64)
    max_mag = np.zeros((nz, nr), dtype=np.float64)
    cutmag = 0.0 if cutoff_db is None else float(10.0 ** (-float(cutoff_db) / 20.0))

    omega = 2.0 * np.pi * freq
    k_w = omega / c_water
    # Match OasesLayer(implicit_absorption=False) dispersion used in gama_fluid_boundary_reflection.
    k_b = (omega / float(bottom_speed)) * (
        1.0 + 1j * float(bottom_attenuation_p) / (2.0 * np.pi * 8.685889638)
    )
    rho_ratio = float(bottom_density) / float(water_density)
    r_row = r_grid[None, :]
    z_col = z_rec[:, None]

    # Pre-generate alternating image sequences for k >= 1 (surface-first & bottom-first)
    # so we march strictly by increasing total bounce count k = surface + bottom.
    image_seq: dict[tuple[str, int], tuple[float, int, int]] = {}
    for first in ("surface", "bottom"):
        d_img = z_src
        s_cnt = 0
        b_cnt = 0
        for step in range(1, maximum_bounces + 1):
            is_surf = (step % 2 == 1) if first == "surface" else (step % 2 == 0)
            if is_surf:
                d_img = -d_img
                s_cnt += 1
            else:
                d_img = 2.0 * depth - d_img
                b_cnt += 1
            image_seq[(first, step)] = (d_img, s_cnt, b_cnt)

    bounces_evaluated = 0
    stopped_early = False
    inactive_streak = 0
    paths_evaluated = 0
    rays_kept = 0

    for k in range(maximum_bounces + 1):
        bounces_evaluated = k
        candidates = [(z_src, 0, 0)] if k == 0 else [
            image_seq[("surface", k)],
            image_seq[("bottom", k)],
        ]
        order_active = False
        for d_img, s_cnt, b_cnt in candidates:
            paths_evaluated += 1
            dz = z_col - d_img
            dist = np.hypot(r_row, dz)
            if b_cnt == 0:
                refl = np.full(dist.shape, (-1.0) ** s_cnt + 0.0j, dtype=np.complex128)
            else:
                k_h = k_w * (r_row / dist)
                k_zw = k_w * (np.abs(dz) / dist)
                k_zb = np.sqrt(k_b * k_b - k_h * k_h + 0.0j)
                k_zb = np.where(k_zb.imag < 0.0, -k_zb, k_zb)
                denom = rho_ratio * k_zw + k_zb
                refl_one = np.where(
                    denom == 0.0,
                    -1.0 + 0.0j,
                    (rho_ratio * k_zw - k_zb) / denom,
                )
                refl = ((-1.0) ** s_cnt) * (refl_one ** b_cnt)
            mag = np.abs(refl) / dist
            if k == 0:
                max_mag = np.maximum(max_mag, mag)
                keep = np.ones((nz, nr), dtype=bool)
            elif cutoff_db is None:
                keep = np.ones((nz, nr), dtype=bool)
            else:
                max_mag = np.maximum(max_mag, mag)
                keep = mag >= (max_mag * cutmag)
            if np.any(keep):
                order_active = True
                term = (refl / dist) * np.exp(1j * k_w * dist)
                pressure = np.where(keep, pressure + term, pressure)
                ray_counts += keep.astype(np.int64)
                rays_kept += int(np.count_nonzero(keep))
        if cutoff_db is not None and k >= 2:
            if not order_active:
                inactive_streak += 1
                if inactive_streak >= 2:
                    stopped_early = True
                    break
            else:
                inactive_streak = 0

    meta = {
        "isovelocity_fast_path": True,
        "bounces_cap": int(maximum_bounces),
        "bounces_evaluated": int(bounces_evaluated),
        "stopped_early": bool(stopped_early),
        "cutoff_db": cutoff_db,
        "paths_evaluated": int(paths_evaluated),
        "rays_kept_total": int(rays_kept),
    }
    return pressure, ray_counts, meta


def _insert_gama_depth(
    depths: npt.NDArray[np.float64],
    speeds: npt.NDArray[np.float64],
    depth: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Insert an interior source/receiver knot on a piecewise-linear SSP."""
    if np.any(np.isclose(depths, depth, atol=1.0e-12)):
        return depths, speeds
    idx = int(np.searchsorted(depths, depth))
    speed = float(np.interp(depth, depths, speeds))
    return np.insert(depths, idx, depth), np.insert(speeds, idx, speed)


def _eval_gama_linear_section(
    slowness: npt.NDArray[np.float64],
    z_sec: npt.NDArray[np.float64],
    c_sec: npt.NDArray[np.float64],
    *,
    upward: bool = False,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
]:
    """Vectorized GAMARAY r(a), dr/da(a), and t(a) leg integrals (rdrlay/tmatlay kprof=1)."""
    if upward:
        c0s = c_sec[1:][::-1]
        c1s = c_sec[:-1][::-1]
        dzs = np.diff(z_sec)[::-1]
    else:
        c0s = c_sec[:-1]
        c1s = c_sec[1:]
        dzs = np.diff(z_sec)

    r = np.zeros_like(slowness, dtype=np.float64)
    dr = np.zeros_like(slowness, dtype=np.float64)
    t = np.zeros_like(slowness, dtype=np.float64)
    turned = np.zeros(slowness.shape, dtype=np.bool_)
    active = np.ones(slowness.shape, dtype=np.bool_)

    for c0, c1, dz in zip(c0s, c1s, dzs):
        if dz <= 0.0 or not np.any(active):
            continue
        blocked = active & (slowness * float(c0) >= 1.0)
        turned |= blocked
        active &= ~blocked
        if not np.any(active):
            break

        g = (float(c1) - float(c0)) / float(dz)
        in_turn = active & (slowness * float(c1) >= 1.0)
        if np.any(in_turn):
            aa = slowness[in_turn]
            psi = np.sqrt(np.maximum(1.0 - (aa * float(c0)) ** 2, 1.0e-30))
            r[in_turn] += psi / (aa * g)
            dr[in_turn] += -1.0 / (g * psi * aa * aa)
            t[in_turn] += np.log((1.0 + psi) / (aa * float(c0))) / g
            turned |= in_turn
            active &= ~in_turn

        if np.any(active):
            aa = slowness[active]
            psi = np.sqrt(np.maximum(1.0 - (aa * float(c0)) ** 2, 1.0e-30))
            psip = np.sqrt(np.maximum(1.0 - (aa * float(c1)) ** 2, 1.0e-30))
            if abs(g) > 1.0e-14:
                rr = (psi - psip) / (aa * g)
                r[active] += rr
                dr[active] += rr / (aa * psi * psip)
                t[active] += np.log(float(c1) * (1.0 + psi) / (float(c0) * (1.0 + psip))) / g
            else:
                tmp = float(c0) * float(dz) / psi
                r[active] += aa * tmp
                dr[active] += tmp / (psi * psi)
                t[active] += float(dz) / (float(c0) * psi)

    return r, dr, t, turned


def gama_stratified_multicycle_grid(
    frequency_hz: float,
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depths: npt.ArrayLike,
    ranges: npt.ArrayLike,
    *,
    bottom_speed: float,
    bottom_density: float,
    bottom_attenuation_p: float = 0.0,
    water_density: float = 1.0,
    maximum_bounces: int = 40,
    cutoff_db: float | None = 60.0,
    samples_per_interval: int = 24,
) -> tuple[
    npt.NDArray[np.complex128],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    dict[str, Any],
]:
    """Vectorized stratified 3-leg GAMA eigenray solver across multi-cycle RR/RSR/SRBR paths.

    Mirrors SAGA GAMARAY ``traduc.f``, ``pathfil.f``, ``rdrcalc.f``, ``rdrlay.f``,
    ``tmatlay.f``, ``rays.f``, ``rcheck.f``, ``found.f``, and ``raycalc.f``: precomputes
    top/middle/bottom leg integrals on a discontinuity-aligned Snell-slowness ``a``-axis
    for each receiver depth, subdivides caustic extrema (``dR/da = 0``), refines all
    bracketed eigenray roots via safeguarded Newton-bisection, enforces physical
    ``maximum_bounces`` on actual boundary reflections (preserving refracted RR turning
    rays even at ``maximum_bounces=0``), and applies Fortran ``cutdb`` weak-ray pruning.
    """
    freq = float(frequency_hz)
    if not np.isfinite(freq) or freq <= 0.0:
        raise ValueError("GAMA frequency must be positive and finite")
    profile_depths, profile_speeds = _gama_validate_stratified_profile(depths, speeds)
    z_src = float(source_depth)
    if not profile_depths[0] <= z_src <= profile_depths[-1]:
        raise ValueError("GAMA source depth lies outside the water column")
    z_rec = np.asarray(receiver_depths, dtype=np.float64)
    r_grid = np.asarray(ranges, dtype=np.float64)
    if (
        z_rec.ndim != 1
        or z_rec.size == 0
        or not np.all(np.isfinite(z_rec))
        or np.any((z_rec < profile_depths[0]) | (z_rec > profile_depths[-1]))
    ):
        raise ValueError("GAMA receiver depths must lie within the water column")
    if r_grid.ndim != 1 or r_grid.size == 0 or not np.all(np.isfinite(r_grid)) or np.any(r_grid <= 0.0):
        raise ValueError("GAMA ranges must be positive and finite")
    if maximum_bounces < 0:
        raise ValueError("GAMA maximum bounce count cannot be negative")
    if bottom_speed <= 0.0 or bottom_density <= 0.0 or water_density <= 0.0 or bottom_attenuation_p < 0.0:
        raise ValueError("GAMA fluid interface properties must be valid")
    if cutoff_db is not None and (not np.isfinite(cutoff_db) or cutoff_db <= 0.0):
        raise ValueError("GAMA cutoff_db must be positive and finite")
    if samples_per_interval < 8:
        raise ValueError("GAMA samples_per_interval must be at least 8")

    nz, nr = z_rec.size, r_grid.size
    pressure = np.zeros((nz, nr), dtype=np.complex128)
    regular_counts = np.zeros((nz, nr), dtype=np.int64)
    direct_turn_counts = np.zeros((nz, nr), dtype=np.int64)
    mixed_turn_counts = np.zeros((nz, nr), dtype=np.int64)

    omega = 2.0 * np.pi * freq
    c_bottom_water = float(profile_speeds[-1])
    k_b = (omega / float(bottom_speed)) * (
        1.0 + 1j * float(bottom_attenuation_p) / (2.0 * np.pi * 8.685889638)
    )
    rho_ratio = float(bottom_density) / float(water_density)
    cutmag = 0.0 if cutoff_db is None else float(10.0 ** (-float(cutoff_db) / 20.0))
    r_min_target = float(np.min(r_grid))
    r_max_target = float(np.max(r_grid))

    # Cycle count cap: even when maximum_bounces=0, search enough RR/direct cycles to
    # span r_max_target via refracted water turning rays; cap kb similarly for large ranges.
    water_thickness = float(profile_depths[-1] - profile_depths[0])
    min_half_cycle = max(water_thickness * 0.25, 250.0)
    est_rr_cycles = int(np.ceil(r_max_target / min_half_cycle)) + 4
    max_kb = max(1, max(maximum_bounces, est_rr_cycles) // 2 + 2, 12)
    max_kb = min(max_kb, 160)

    kb_evaluated_max = 0
    stopped_early_all = True
    total_eigenrays = 0
    paths_evaluated = 0

    for zi, zr_val in enumerate(z_rec):
        zr = float(zr_val)
        same_depth = abs(z_src - zr) <= 1.0e-9
        z_m, c_m = _insert_gama_depth(profile_depths, profile_speeds, z_src)
        z_m, c_m = _insert_gama_depth(z_m, c_m, zr)
        z_lo, z_hi = min(z_src, zr), max(z_src, zr)
        i_lo = int(np.argmin(np.abs(z_m - z_lo)))
        i_hi = int(np.argmin(np.abs(z_m - z_hi)))
        cs = float(np.interp(z_src, z_m, c_m))
        cr = float(np.interp(zr, z_m, c_m))
        a_max = 1.0 / max(cs, cr)

        crit = np.unique(np.concatenate(([0.0, a_max], 1.0 / c_m, [1.0 / float(bottom_speed)])))
        crit = crit[(crit >= 0.0) & (crit <= a_max)]
        u = np.linspace(0.0, 1.0, int(samples_per_interval))
        u_clust = 0.5 * (1.0 - np.cos(np.pi * u))
        pts: list[npt.NDArray[np.float64]] = []
        for lo, hi in zip(crit[:-1], crit[1:]):
            if hi - lo < 1.0e-12:
                continue
            seg = float(lo) + float(hi - lo) * u_clust
            eps = min(1.0e-11, 1.0e-6 * float(hi - lo))
            seg[0] = float(lo) + eps
            seg[-1] = float(hi) - eps
            pts.append(seg)
        if not pts:
            continue
        a_grid = np.concatenate(pts)
        z1, c1_s = z_m[: i_lo + 1], c_m[: i_lo + 1]
        z2, c2_s = z_m[i_lo : i_hi + 1], c_m[i_lo : i_hi + 1]
        z3, c3_s = z_m[i_hi:], c_m[i_hi:]

        r1, dr1, _, turn1 = _eval_gama_linear_section(a_grid, z1, c1_s, upward=True)
        r2, dr2, _, turn2 = _eval_gama_linear_section(a_grid, z2, c2_s, upward=False)
        r3, dr3, _, turn3 = _eval_gama_linear_section(a_grid, z3, c3_s, upward=False)

        seg_bounds: list[tuple[int, int]] = []
        offset = 0
        for seg in pts:
            seg_bounds.append((offset, offset + len(seg)))
            offset += len(seg)

        max_mag = np.zeros(nr, dtype=np.float64)
        inactive_streak = 0
        zi_stopped_early = False

        for kb in range(max_kb + 1):
            kb_evaluated_max = max(kb_evaluated_max, kb)
            if kb == 0:
                if same_depth:
                    # Add the direct horizontal ray iff the layer containing z_src == zr is isovelocity.
                    has_iso_direct = False
                    for idx_seg in range(len(z_m) - 1):
                        if z_m[idx_seg] - 1.0e-12 <= z_src <= z_m[idx_seg + 1] + 1.0e-12:
                            dz_seg = z_m[idx_seg + 1] - z_m[idx_seg]
                            if dz_seg > 0.0 and abs(c_m[idx_seg + 1] - c_m[idx_seg]) <= 1.0e-12 * max(1.0, dz_seg):
                                has_iso_direct = True
                                break
                    if has_iso_direct:
                        direct_contrib = np.exp(1j * omega * r_grid / cs) / r_grid
                        pressure[zi] += direct_contrib
                        regular_counts[zi] += 1
                        np.maximum.at(max_mag, np.arange(nr, dtype=np.int64), np.abs(direct_contrib))
                        total_eigenrays += nr
                    family_list = [(2, 0, 0, 1)]
                else:
                    family_list = [(0, 1, 0, 1), (2, 1, 0, 1)]
            else:
                if same_depth:
                    family_list = [
                        (2 * (kb - 1), 0, 2 * kb, 1),
                        (2 * kb, 0, 2 * kb, 2),
                        (2 * (kb + 1), 0, 2 * kb, 1),
                    ]
                else:
                    family_list = [
                        (2 * (kb - 1), 2 * kb - 1, 2 * kb, 1),
                        (2 * kb, 2 * kb - 1, 2 * kb, 1),
                        (2 * kb, 2 * kb + 1, 2 * kb, 1),
                        (2 * (kb + 1), 2 * kb + 1, 2 * kb, 1),
                    ]

            kb_kept = 0
            kb_min_rr_exceeds = False

            for n1, n2, n3, mult in family_list:
                paths_evaluated += 1
                ntop = n1 // 2
                nbot = n3 // 2
                R_grid = n1 * r1 + n2 * r2 + n3 * r3
                dR_grid = n1 * dr1 + n2 * dr2 + n3 * dr3

                a_lo_chunks: list[npt.NDArray[np.float64]] = []
                a_hi_chunks: list[npt.NDArray[np.float64]] = []
                ri_chunks: list[npt.NDArray[np.int64]] = []

                any_refracted_in_range = False
                for s0, s1 in seg_bounds:
                    if n2 > 0 and bool(turn2[s0]):
                        continue
                    # Enforce maximum physical boundary bounces on this smooth segment early.
                    n_s_refl = 0 if (ntop == 0 or bool(turn1[s0])) else ntop
                    n_b_refl = 0 if (nbot == 0 or bool(turn3[s0])) else nbot
                    if n_s_refl + n_b_refl > maximum_bounces:
                        continue

                    R_s = R_grid[s0:s1]
                    if np.min(R_s) <= r_max_target:
                        if n_s_refl + n_b_refl == 0:
                            any_refracted_in_range = True
                    if np.max(R_s) < r_min_target or np.min(R_s) > r_max_target:
                        continue

                    a_s = a_grid[s0:s1]
                    dR_s = dR_grid[s0:s1]
                    # Subdivide any cell containing a caustic extremum (dR/da sign change)
                    # so R(a) non-monotonicity inside a grid cell never drops turning pairs.
                    caustic_idx = np.where(dR_s[:-1] * dR_s[1:] < 0.0)[0]
                    if caustic_idx.size > 0:
                        ca_lo = a_s[caustic_idx].copy()
                        ca_hi = a_s[caustic_idx + 1].copy()
                        d_lo = dR_s[caustic_idx]
                        for _ in range(8):
                            ca_mid = 0.5 * (ca_lo + ca_hi)
                            _, dd1, _, _ = _eval_gama_linear_section(ca_mid, z1, c1_s, upward=True)
                            _, dd2, _, _ = _eval_gama_linear_section(ca_mid, z2, c2_s, upward=False)
                            _, dd3, _, _ = _eval_gama_linear_section(ca_mid, z3, c3_s, upward=False)
                            d_mid = n1 * dd1 + n2 * dd2 + n3 * dd3
                            same_side = d_mid * d_lo > 0.0
                            ca_lo = np.where(same_side, ca_mid, ca_lo)
                            ca_hi = np.where(same_side, ca_hi, ca_mid)
                            d_lo = np.where(same_side, d_mid, d_lo)
                        a_c = 0.5 * (ca_lo + ca_hi)
                        rr1, _, _, _ = _eval_gama_linear_section(a_c, z1, c1_s, upward=True)
                        rr2, _, _, _ = _eval_gama_linear_section(a_c, z2, c2_s, upward=False)
                        rr3, _, _, _ = _eval_gama_linear_section(a_c, z3, c3_s, upward=False)
                        R_c = n1 * rr1 + n2 * rr2 + n3 * rr3
                        insert_pos = caustic_idx + 1
                        a_s = np.insert(a_s, insert_pos, a_c)
                        R_s = np.insert(R_s, insert_pos, R_c)

                    r_lo = np.minimum(R_s[:-1], R_s[1:])
                    r_hi = np.maximum(R_s[:-1], R_s[1:])
                    idx_lo = np.searchsorted(r_grid, r_lo, side="left")
                    idx_hi = np.searchsorted(r_grid, r_hi, side="right")
                    hits = np.where(idx_hi > idx_lo)[0]
                    for j in hits:
                        n_h = int(idx_hi[j] - idx_lo[j])
                        ris = np.arange(idx_lo[j], idx_hi[j], dtype=np.int64)
                        a0, a1 = float(a_s[j]), float(a_s[j + 1])
                        asc = R_s[j] <= R_s[j + 1]
                        a_lo_chunks.append(np.full(n_h, a0 if asc else a1, dtype=np.float64))
                        a_hi_chunks.append(np.full(n_h, a1 if asc else a0, dtype=np.float64))
                        ri_chunks.append(ris)

                if kb >= 4 and not any_refracted_in_range:
                    kb_min_rr_exceeds = True

                if not a_lo_chunks:
                    continue

                lo_a = np.concatenate(a_lo_chunks)
                hi_a = np.concatenate(a_hi_chunks)
                ris = np.concatenate(ri_chunks)
                rt = r_grid[ris]
                # Safeguarded Newton-bisection per eigenray root (freezing converged roots).
                af = 0.5 * (lo_a + hi_a)
                tol = np.maximum(1.0e-10, 1.0e-11 * rt)
                for it in range(28):
                    rr1, ddr1, tt1, tu1 = _eval_gama_linear_section(af, z1, c1_s, upward=True)
                    rr2, ddr2, tt2, tu2 = _eval_gama_linear_section(af, z2, c2_s, upward=False)
                    rr3, ddr3, tt3, tu3 = _eval_gama_linear_section(af, z3, c3_s, upward=False)
                    Ra = n1 * rr1 + n2 * rr2 + n3 * rr3
                    dRa = n1 * ddr1 + n2 * ddr2 + n3 * ddr3
                    diff = Ra - rt
                    need = np.abs(diff) > tol
                    if not np.any(need):
                        break
                    lo_a = np.where(need & (diff < 0.0), af, lo_a)
                    hi_a = np.where(need & (diff >= 0.0), af, hi_a)
                    if it < 16:
                        with np.errstate(divide="ignore", invalid="ignore"):
                            cand = af - diff / dRa
                        lo_b = np.minimum(lo_a, hi_a)
                        hi_b = np.maximum(lo_a, hi_a)
                        ok = need & np.isfinite(cand) & (cand > lo_b) & (cand < hi_b)
                        next_af = np.where(ok, cand, 0.5 * (lo_a + hi_a))
                    else:
                        next_af = 0.5 * (lo_a + hi_a)
                    af = np.where(need, next_af, af)

                rr1, ddr1, tt1, tu1 = _eval_gama_linear_section(af, z1, c1_s, upward=True)
                rr2, ddr2, tt2, tu2 = _eval_gama_linear_section(af, z2, c2_s, upward=False)
                rr3, ddr3, tt3, tu3 = _eval_gama_linear_section(af, z3, c3_s, upward=False)
                Ra = n1 * rr1 + n2 * rr2 + n3 * rr3
                dRa = n1 * ddr1 + n2 * ddr2 + n3 * ddr3
                Ta = n1 * tt1 + n2 * tt2 + n3 * tt3

                n_surf_refl = np.where(tu1 | (ntop == 0), 0, ntop)
                n_bot_refl = np.where(tu3 | (nbot == 0), 0, nbot)
                n_turn = np.where(tu1 & (ntop > 0), ntop, 0) + np.where(tu3 & (nbot > 0), nbot, 0)

                valid = (
                    np.isfinite(dRa)
                    & (np.abs(dRa) > 1.0e-12)
                    & np.isfinite(Ta)
                    & (np.abs(Ra - rt) <= np.maximum(1.0, 1.0e-3 * rt))
                    & ((n_surf_refl + n_bot_refl) <= maximum_bounces)
                    & (~(tu2 if n2 > 0 else np.zeros(af.shape, dtype=np.bool_)))
                )
                if not np.any(valid):
                    continue

                af = af[valid]
                dRa = dRa[valid]
                Ta = Ta[valid]
                rt = rt[valid]
                ris = ris[valid]
                n_surf_refl = n_surf_refl[valid]
                n_bot_refl = n_bot_refl[valid]
                n_turn = n_turn[valid]

                ps = np.maximum(1.0 - (af * cs) ** 2, 1.0e-15)
                pr = np.maximum(1.0 - (af * cr) ** 2, 1.0e-15)
                gsl = np.sqrt(af * cs * cr / (np.sqrt(ps * pr) * np.abs(rt * dRa)))

                amp_refl = np.where(n_surf_refl > 0, (-1.0) ** n_surf_refl, 1.0) + 0.0j
                if np.any(n_bot_refl > 0):
                    kh = omega * af
                    kzw = np.sqrt(np.maximum((omega / c_bottom_water) ** 2 - kh * kh, 0.0) + 0.0j)
                    kzb = np.sqrt(k_b * k_b - kh * kh + 0.0j)
                    kzb = np.where(kzb.imag < 0.0, -kzb, kzb)
                    denom = rho_ratio * kzw + kzb
                    r1b = np.where(denom == 0.0, -1.0 + 0.0j, (rho_ratio * kzw - kzb) / denom)
                    amp_refl = np.where(n_bot_refl > 0, amp_refl * (r1b ** n_bot_refl), amp_refl)

                phase = -0.5 * np.pi * n_turn + np.where(dRa < 0.0, 0.5 * np.pi, 0.0)
                contrib = float(mult) * gsl * amp_refl * np.exp(1j * (omega * Ta + phase))
                mag = np.abs(contrib)

                if cutoff_db is not None:
                    np.maximum.at(max_mag, ris, mag / float(mult))
                    keep = mag / float(mult) >= max_mag[ris] * cutmag
                    if not np.any(keep):
                        continue
                    ris = ris[keep]
                    contrib = contrib[keep]
                    n_turn = n_turn[keep]
                    n_surf_refl = n_surf_refl[keep]
                    n_bot_refl = n_bot_refl[keep]

                np.add.at(pressure[zi], ris, contrib)
                is_reg = (n_turn == 0).astype(np.int64) * int(mult)
                is_dir_turn = ((n_turn > 0) & ((n_surf_refl + n_bot_refl) == 0)).astype(np.int64) * int(mult)
                is_mix_turn = ((n_turn > 0) & ((n_surf_refl + n_bot_refl) > 0)).astype(np.int64) * int(mult)
                np.add.at(regular_counts[zi], ris, is_reg)
                np.add.at(direct_turn_counts[zi], ris, is_dir_turn)
                np.add.at(mixed_turn_counts[zi], ris, is_mix_turn)
                kept_here = int(ris.size) * int(mult)
                kb_kept += kept_here
                total_eigenrays += kept_here

            if cutoff_db is not None and kb >= 4 and (kb_kept == 0 and (kb_min_rr_exceeds or maximum_bounces > 0)):
                inactive_streak += 1
                if inactive_streak >= 2:
                    zi_stopped_early = True
                    break
            elif kb_kept > 0:
                inactive_streak = 0

        stopped_early_all = stopped_early_all and zi_stopped_early

    meta = {
        "isovelocity_fast_path": False,
        "stratified_multicycle_path": True,
        "bounces_cap": int(maximum_bounces),
        "bounces_evaluated": int(kb_evaluated_max * 2),
        "stopped_early": bool(stopped_early_all),
        "cutoff_db": cutoff_db,
        "paths_evaluated": int(paths_evaluated),
        "total_eigenrays": int(total_eigenrays),
    }
    return pressure, regular_counts, direct_turn_counts, mixed_turn_counts, meta


def gama_stratified_reflected_turning_field(
    frequencies: npt.ArrayLike,
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    *,
    bottom_speed: float | None = None,
    bottom_density: float | None = None,
    bottom_layers: Sequence[OasesLayer] | None = None,
    water_density: float = 1.0,
    attenuation_exponent: float = 0.0,
    surface_scattering: GamaBoundaryScattering | None = None,
    bottom_scattering: GamaBoundaryScattering | None = None,
    samples_per_layer: int = 81,
) -> npt.NDArray[np.complex128]:
    """Coherently sum one-boundary, one-turn GAMA paths.

    The returned response preserves GAMARAY's boundary reflection,
    analytic/table scattering, attenuation, signed spreading, and Maslov
    convention.  On the insonified side of a locally detected stationary
    branch, its two regular rays are replaced by the same-branch Airy pair.
    Cross-path-family pairing and the mixed-path shadow branch remain
    intentionally separate.
    """

    values = np.asarray(frequencies, dtype=np.float64)
    rays = gama_stratified_reflected_turning_eigenrays(
        depths,
        speeds,
        source_depth,
        receiver_depth,
        horizontal_range,
        samples_per_layer=samples_per_layer,
    )
    response = np.zeros(values.shape, dtype=np.complex128)
    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    limiting_slowness = 1.0 / float(np.max(profile_speeds))
    source_speed = float(np.interp(source_depth, profile_depths, profile_speeds))

    def transfer_for(ray: GamaEigenray) -> npt.NDArray[np.complex128]:
        slowness = float(np.cos(ray.grazing_angle) / source_speed)
        scattering = gama_boundary_scattering_factor(
            values,
            bounce_count=ray.surface_bounces,
            slowness=slowness,
            interface_speed=float(profile_speeds[0]),
            limiting_slowness=limiting_slowness,
            scattering=surface_scattering,
        ) * gama_boundary_scattering_factor(
            values,
            bounce_count=ray.bottom_bounces,
            slowness=slowness,
            interface_speed=float(profile_speeds[-1]),
            limiting_slowness=limiting_slowness,
            scattering=bottom_scattering,
        )
        return np.asarray(
            scattering
            * gama_fluid_boundary_reflection(
                values,
                depths,
                speeds,
                source_depth,
                ray,
                bottom_speed=bottom_speed,
                bottom_density=bottom_density,
                bottom_layers=bottom_layers,
                water_density=water_density,
            ),
            dtype=np.complex128,
        )

    paired_rays: list[GamaEigenray] = []
    range_tolerance = max(1.0e-8, 1.0e-10 * abs(horizontal_range))
    for caustic in gama_stratified_reflected_turning_caustics(
        profile_depths,
        profile_speeds,
        source_depth,
        receiver_depth,
    ):
        range_offset = horizontal_range - caustic.horizontal_range
        is_shadow = (caustic.is_minimum and range_offset <= range_tolerance) or (
            not caustic.is_minimum and range_offset >= -range_tolerance
        )
        if is_shadow:
            before_boundaries, after_boundaries = _gama_caustic_reflection_path(
                caustic, float(profile_depths[-1]), source_depth
            )
            center = _gama_turning_path_candidate(
                profile_depths,
                profile_speeds,
                source_depth,
                receiver_depth,
                caustic.turning_depth,
                boundaries=before_boundaries,
                post_boundaries=after_boundaries,
                image_depth=caustic.image_depth,
                surface_bounces=caustic.surface_bounces,
                bottom_bounces=caustic.bottom_bounces,
            )
            if center is None:
                raise RuntimeError("GAMA reflected shadow caustic left its branch")
            coefficients = gama_stratified_shadow_coefficients(
                profile_depths,
                profile_speeds,
                source_depth,
                receiver_depth,
                caustic,
            )
            response += gama_shadow_response_from_coefficients(
                values,
                coefficients,
                attenuation_exponent=attenuation_exponent,
                transmission=transfer_for(center[0]),
            )
            continue
        try:
            pair = gama_stratified_caustic_pair(
                profile_depths,
                profile_speeds,
                source_depth,
                receiver_depth,
                horizontal_range,
                caustic,
            )
        except ValueError as error:
            if "outside this" in str(error):
                continue
            raise
        # A PWL cusp can share one physical root with a nearby smooth-layer
        # extremum.  ``sonify`` consumes a ray only once; retain the first
        # (closest-turn-depth) local pairing and avoid double counting it.
        depth_tolerance = 1.0e-7 * max(
            1.0, float(profile_depths[-1] - profile_depths[0])
        )
        if any(
            candidate.reflection_boundaries == selected.reflection_boundaries
            and candidate.turn_boundary_index == selected.turn_boundary_index
            and candidate.turning_depth is not None
            and selected.turning_depth is not None
            and np.isclose(
                candidate.turning_depth,
                selected.turning_depth,
                rtol=0.0,
                atol=depth_tolerance,
            )
            for candidate in (pair.first_ray, pair.second_ray)
            for selected in paired_rays
        ):
            continue
        response += gama_caustic_pair_response(
            values,
            pair.first_ray,
            pair.second_ray,
            pair.first_spreading,
            pair.second_spreading,
            first_attenuation_exponent=attenuation_exponent,
            second_attenuation_exponent=attenuation_exponent,
            first_transmission=transfer_for(pair.first_ray),
            second_transmission=transfer_for(pair.second_ray),
        )
        paired_rays.extend((pair.first_ray, pair.second_ray))

    depth_tolerance = 1.0e-7 * max(
        1.0, float(profile_depths[-1] - profile_depths[0])
    )
    for ray in rays:
        if any(
            ray.surface_bounces == paired.surface_bounces
            and ray.bottom_bounces == paired.bottom_bounces
            and ray.turning_depth is not None
            and paired.turning_depth is not None
            and np.isclose(
                ray.turning_depth,
                paired.turning_depth,
                rtol=0.0,
                atol=depth_tolerance,
            )
            for paired in paired_rays
        ):
            continue
        spreading = gama_stratified_ray_spreading(
            profile_depths, profile_speeds, source_depth, receiver_depth, ray
        )
        response += gama_regular_ray_response(
            values,
            ray,
            spreading,
            attenuation_exponent=attenuation_exponent,
            transmission=transfer_for(ray),
        )
    return np.asarray(response, dtype=np.complex128)


def gama_stratified_ordered_turning_field(
    frequencies: npt.ArrayLike,
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    *,
    reflection_boundaries: Sequence[float],
    turn_boundary_index: int,
    bottom_speed: float | None = None,
    bottom_density: float | None = None,
    bottom_layers: Sequence[OasesLayer] | None = None,
    water_density: float = 1.0,
    attenuation_exponent: float = 0.0,
    surface_scattering: GamaBoundaryScattering | None = None,
    bottom_scattering: GamaBoundaryScattering | None = None,
    include_caustic_corrections: bool = True,
    samples_per_layer: int = 81,
) -> GamaTurningField:
    """Synthesize one explicit ordered GAMARAY reflection/turning path.

    This is the full regular/pair/shadow response for a single ocean path.
    It deliberately receives the boundary sequence explicitly: automatic
    multipath discovery must not erase whether a reflection was before or
    after the turn.
    """

    values = np.asarray(frequencies, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or np.any(values <= 0.0):
        raise ValueError("GAMA ordered turning field requires positive frequencies")
    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    discontinuity_axis = gama_stratified_discontinuity_axis(
        profile_depths, profile_speeds, source_depth, receiver_depth
    )

    def discontinuity_interval(slowness: float) -> int:
        return int(np.searchsorted(
            discontinuity_axis.discontinuity_slownesses,
            float(slowness),
            side="right",
        ))
    rays = gama_stratified_ordered_turning_eigenrays(
        profile_depths,
        profile_speeds,
        source_depth,
        receiver_depth,
        horizontal_range,
        reflection_boundaries=reflection_boundaries,
        turn_boundary_index=turn_boundary_index,
        samples_per_layer=samples_per_layer,
    )
    caustics = (
        gama_stratified_ordered_turning_caustics(
            profile_depths,
            profile_speeds,
            source_depth,
            receiver_depth,
            reflection_boundaries=reflection_boundaries,
            turn_boundary_index=turn_boundary_index,
        )
        if include_caustic_corrections
        else ()
    )
    limiting_slowness = 1.0 / float(np.max(profile_speeds))
    source_speed = float(np.interp(source_depth, profile_depths, profile_speeds))

    def transfer_for(ray: GamaEigenray) -> npt.NDArray[np.complex128]:
        slowness = float(np.cos(ray.grazing_angle) / source_speed)
        scattering = gama_boundary_scattering_factor(
            values,
            bounce_count=ray.surface_bounces,
            slowness=slowness,
            interface_speed=float(profile_speeds[0]),
            limiting_slowness=limiting_slowness,
            scattering=surface_scattering,
        ) * gama_boundary_scattering_factor(
            values,
            bounce_count=ray.bottom_bounces,
            slowness=slowness,
            interface_speed=float(profile_speeds[-1]),
            limiting_slowness=limiting_slowness,
            scattering=bottom_scattering,
        )
        return np.asarray(
            scattering
            * gama_fluid_boundary_reflection(
                values,
                profile_depths,
                profile_speeds,
                source_depth,
                ray,
                bottom_speed=bottom_speed,
                bottom_density=bottom_density,
                bottom_layers=bottom_layers,
                water_density=water_density,
            ),
            dtype=np.complex128,
        )

    response = np.zeros(values.shape, dtype=np.complex128)
    pairs: list[GamaCausticPair] = []
    shadows: list[GamaShadowCoefficients] = []
    uniform_terms: list[GamaTurningUniformTerm] = []
    paired: list[GamaEigenray] = []
    range_tolerance = max(1.0e-8, 1.0e-10 * abs(horizontal_range))
    for caustic in caustics:
        offset = horizontal_range - caustic.horizontal_range
        shadow_side = (caustic.is_minimum and offset <= range_tolerance) or (
            not caustic.is_minimum and offset >= -range_tolerance
        )
        if shadow_side:
            # The original shadow construction uses a smooth local curvature.
            # A PWL-node cusp has distinct one-sided curvatures, so retain the
            # verified cross-layer insonified pair without inventing a shadow
            # coefficient from either side alone.
            if caustic.interface_index is not None:
                continue
            before, after = _gama_caustic_reflection_path(
                caustic, float(profile_depths[-1]), source_depth
            )
            center = _gama_turning_path_candidate(
                profile_depths,
                profile_speeds,
                source_depth,
                receiver_depth,
                caustic.turning_depth,
                boundaries=before,
                post_boundaries=after,
                image_depth=caustic.image_depth,
                surface_bounces=caustic.surface_bounces,
                bottom_bounces=caustic.bottom_bounces,
            )
            if center is None:
                raise RuntimeError("GAMA ordered shadow caustic left its path")
            coefficients = gama_stratified_shadow_coefficients(
                profile_depths,
                profile_speeds,
                source_depth,
                receiver_depth,
                caustic,
            )
            shadow_response = gama_shadow_response_from_coefficients(
                values,
                coefficients,
                attenuation_exponent=attenuation_exponent,
                transmission=transfer_for(center[0]),
            )
            response += shadow_response
            shadows.append(coefficients)
            uniform_terms.append(
                GamaTurningUniformTerm(
                    response=np.asarray(shadow_response, dtype=np.complex128),
                    travel_time=float(caustic.travel_time),
                    slowness=1.0 / float(np.interp(
                        caustic.turning_depth, profile_depths, profile_speeds
                    )),
                    discontinuity_interval=discontinuity_interval(
                        1.0 / float(np.interp(
                            caustic.turning_depth, profile_depths, profile_speeds
                        ))
                    ),
                )
            )
            continue
        try:
            pair = (
                gama_stratified_cross_layer_caustic_pair(
                    profile_depths,
                    profile_speeds,
                    source_depth,
                    receiver_depth,
                    horizontal_range,
                    caustic,
                )
                if caustic.interface_index is not None
                else gama_stratified_caustic_pair(
                    profile_depths,
                    profile_speeds,
                    source_depth,
                    receiver_depth,
                    horizontal_range,
                    caustic,
                )
            )
        except ValueError as error:
            if "outside this" in str(error):
                continue
            raise
        depth_tolerance = 1.0e-7 * max(
            1.0, float(profile_depths[-1] - profile_depths[0])
        )
        if any(
            candidate.reflection_boundaries == selected.reflection_boundaries
            and candidate.turn_boundary_index == selected.turn_boundary_index
            and candidate.turning_depth is not None
            and selected.turning_depth is not None
            and np.isclose(
                candidate.turning_depth,
                selected.turning_depth,
                rtol=0.0,
                atol=depth_tolerance,
            )
            for candidate in (pair.first_ray, pair.second_ray)
            for selected in paired
        ):
            continue
        pair_response = gama_caustic_pair_response(
            values,
            pair.first_ray,
            pair.second_ray,
            pair.first_spreading,
            pair.second_spreading,
            first_attenuation_exponent=attenuation_exponent,
            second_attenuation_exponent=attenuation_exponent,
            first_transmission=transfer_for(pair.first_ray),
            second_transmission=transfer_for(pair.second_ray),
        )
        response += pair_response
        pairs.append(pair)
        uniform_terms.append(
            GamaTurningUniformTerm(
                response=np.asarray(pair_response, dtype=np.complex128),
                travel_time=float(pair.caustic.travel_time),
                slowness=1.0 / float(np.interp(
                    pair.caustic.turning_depth, profile_depths, profile_speeds
                )),
                discontinuity_interval=discontinuity_interval(
                    1.0 / float(np.interp(
                        pair.caustic.turning_depth, profile_depths, profile_speeds
                    ))
                ),
            )
        )
        paired.extend((pair.first_ray, pair.second_ray))
    depth_tolerance = 1.0e-7 * max(
        1.0, float(profile_depths[-1] - profile_depths[0])
    )
    regular_rays = tuple(
        ray
        for ray in rays
        if not any(
            ray.reflection_boundaries == item.reflection_boundaries
            and ray.turn_boundary_index == item.turn_boundary_index
            and ray.turning_depth is not None
            and item.turning_depth is not None
            and np.isclose(
                ray.turning_depth,
                item.turning_depth,
                rtol=0.0,
                atol=depth_tolerance,
            )
            for item in paired
        )
    )
    regular_terms: list[GamaTurningRegularTerm] = []
    for ray in regular_rays:
        spreading = gama_stratified_ray_spreading(
            profile_depths, profile_speeds, source_depth, receiver_depth, ray
        )
        transmission = transfer_for(ray)
        term_response = gama_regular_ray_response(
            values,
            ray,
            spreading,
            attenuation_exponent=attenuation_exponent,
            transmission=transmission,
        )
        response += term_response
        regular_terms.append(
            GamaTurningRegularTerm(
                ray=ray,
                spreading=spreading,
                transmission=transmission,
                response=np.asarray(term_response, dtype=np.complex128),
            )
        )
    return GamaTurningField(
        response=np.asarray(response, dtype=np.complex128),
        regular_rays=regular_rays,
        caustic_pairs=tuple(pairs),
        shadow_coefficients=tuple(shadows),
        regular_terms=tuple(regular_terms),
        uniform_terms=tuple(uniform_terms),
    )


def gama_stratified_mixed_turning_paths(
    water_depth: float, *, maximum_bounces: int
) -> tuple[tuple[float, ...], ...]:
    """Enumerate alternating one-or-more-boundary GAMARAY path families.

    A path is represented by the ordered boundary visits only.  The caller
    chooses where the single interior turn falls, because putting every visit
    on one side of that turn silently loses physical path families.
    """

    if not np.isfinite(water_depth) or water_depth <= 0.0:
        raise ValueError("GAMA mixed turning paths need a positive water depth")
    if maximum_bounces < 1:
        raise ValueError("GAMA mixed turning paths need at least one boundary visit")
    paths: list[tuple[float, ...]] = []
    for count in range(1, maximum_bounces + 1):
        for first in (0.0, float(water_depth)):
            paths.append(
                tuple(
                    first if index % 2 == 0 else water_depth - first
                    for index in range(count)
                )
            )
    return tuple(paths)


def _gama_sonify_adjacent_pair_indices(
    frequencies: npt.NDArray[np.float64],
    travel_times: Sequence[float],
    path_identities: Sequence[object],
    transmissions: Sequence[npt.NDArray[np.complex128]],
    *,
    maximum_xairy: float,
    checkpoints: Sequence[int] | None = None,
) -> tuple[tuple[int, int, float], ...]:
    """Port ``SONIFY``'s append-order, adjacent-ray replacement rule.

    The Fortran list is updated one ray at a time by ``RCHECK``.  ``SONIFY``
    only inspects that newly appended ray and its immediate predecessor; if
    the predecessor already belongs to a pair, it retains the closer of the
    two overlapping pairs.  This is intentionally *not* a global matching
    problem: a non-adjacent pair is not a native candidate.  ``checkpoints``
    supplies one-past-the-end list positions at which original ``SHADOW``
    invoked ``SONIFY``.  Omitting it retains the helper's historical
    all-appends behaviour for the water-only local controller.
    """

    if checkpoints is None:
        second_indices = range(1, len(travel_times))
    else:
        positions = tuple(int(value) for value in checkpoints)
        if any(value < 2 or value > len(travel_times) for value in positions):
            raise ValueError("GAMA SONIFY checkpoints are outside the ray list")
        if any(later <= earlier for earlier, later in zip(positions, positions[1:])):
            raise ValueError("GAMA SONIFY checkpoints must be strictly increasing")
        second_indices = (value - 1 for value in positions)
    angular = 2.0 * np.pi * frequencies
    selected: list[tuple[int, int, float]] = []
    partner: dict[int, int] = {}
    pair_xairy: dict[tuple[int, int], float] = {}
    for second_index in second_indices:
        first_index = second_index - 1
        if path_identities[first_index] == path_identities[second_index]:
            continue
        first_transfer = np.asarray(transmissions[first_index], dtype=np.complex128)
        second_transfer = np.asarray(transmissions[second_index], dtype=np.complex128)
        if (
            first_transfer.shape != frequencies.shape
            or second_transfer.shape != frequencies.shape
        ):
            raise ValueError("GAMA cross-path transfer shape does not match frequencies")
        # ``SONIFY`` uses the current ``KBDF`` only: its ``BDOM(KBDF)``
        # and the two scalar ``TRP`` values form one Airy-distance test.
        # Other output frequencies must not veto this list operation merely
        # because their reflection phases happen to cancel.
        first_selected = first_transfer[0]
        second_selected = second_transfer[0]
        if (
            not np.isfinite(first_selected.real)
            or not np.isfinite(first_selected.imag)
            or not np.isfinite(second_selected.real)
            or not np.isfinite(second_selected.imag)
            or abs(first_selected) == 0.0
            or abs(second_selected) == 0.0
        ):
            continue
        phase_argument = (
            angular[0] * 0.75
            * (float(travel_times[second_index]) - float(travel_times[first_index]))
            # ``RTC_MULTI`` stores each TRP as its own ``ATAN2`` principal
            # value.  SONIFY subtracts those stored values directly; taking
            # the angle of their complex ratio would wrap a near-opposite
            # pair through zero and invent a false near-caustic doublet.
            + 0.75 * (
                np.angle(second_selected) - np.angle(first_selected)
            )
        )
        if abs(phase_argument) < 1.0e-12:
            continue
        xairy = float(abs(phase_argument) ** (2.0 / 3.0))
        if xairy > maximum_xairy:
            continue
        if first_index in partner:
            former_index = partner[first_index]
            former_pair = (former_index, first_index)
            former_xairy = pair_xairy[former_pair]
            if xairy >= former_xairy:
                continue
            selected = [
                pair for pair in selected
                if pair[:2] != former_pair
            ]
            del partner[former_index]
            del partner[first_index]
            del pair_xairy[former_pair]
        partner[first_index] = second_index
        partner[second_index] = first_index
        pair_xairy[(first_index, second_index)] = xairy
        selected.append((first_index, second_index, xairy))
    return tuple(selected)


def _gama_cross_path_pair_indices(
    frequencies: npt.NDArray[np.float64],
    rays: Sequence[GamaEigenray],
    spreadings: Sequence[GamaRaySpreading],
    transmissions: Sequence[npt.NDArray[np.complex128]],
    *,
    maximum_xairy: float = 2.4,
) -> tuple[tuple[int, int, float], ...]:
    """Select non-overlapping cross-path pairs by GAMARAY's ``sonify`` rule.

    ``sonify`` evaluates the Airy distance from the final adjacent rays using
    three quarters of their travel-time and phase separation.  Local pairs
    have already been removed before this step.  The list is consumed in
    discovery order, so only adjacent distinct path families are candidates;
    an overlapping doublet retains the closer of its two adjacent pairs.
    """

    values = np.asarray(frequencies, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or np.any(values <= 0.0):
        raise ValueError("GAMA cross-path pairing requires positive frequencies")
    if not np.isfinite(maximum_xairy) or maximum_xairy <= 0.0:
        raise ValueError("GAMA cross-path pairing needs a positive Airy limit")
    if not (len(rays) == len(spreadings) == len(transmissions)):
        raise ValueError("GAMA cross-path pairing term counts must agree")
    return _gama_sonify_adjacent_pair_indices(
        values,
        [ray.travel_time for ray in rays],
        [
            (ray.reflection_boundaries, ray.turn_boundary_index)
            for ray in rays
        ],
        transmissions,
        maximum_xairy=maximum_xairy,
    )


def _gama_finite_bottom_cross_path_pair_indices(
    frequencies: npt.NDArray[np.float64],
    rays: Sequence[GamaFiniteBottomEigenray],
    spreadings: Sequence[GamaRaySpreading],
    transmissions: Sequence[npt.NDArray[np.complex128]],
    *,
    maximum_xairy: float = 2.4,
    sonify_checkpoints: Sequence[int] | None = None,
) -> tuple[tuple[int, int, float], ...]:
    """Apply ``sonify`` pairing across distinct finite-bottom path states.

    Unlike water-only paths, two finite-bottom rays can share every water
    boundary visit while differing in their ``SETBP`` counters.  Treat that
    bottom state as part of the path identity; otherwise the generic mixed
    path selector would silently discard exactly the family crossings that
    the original global ``RAYS`` list must compare.
    """

    values = np.asarray(frequencies, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or np.any(values <= 0.0):
        raise ValueError("GAMA finite-bottom pairing requires positive frequencies")
    if not np.isfinite(maximum_xairy) or maximum_xairy <= 0.0:
        raise ValueError("GAMA finite-bottom pairing needs a positive Airy limit")
    if not (len(rays) == len(spreadings) == len(transmissions)):
        raise ValueError("GAMA finite-bottom pairing term counts must agree")
    return _gama_sonify_adjacent_pair_indices(
        values,
        [ray.travel_time for ray in rays],
        [
            (ray.reflection_boundaries, ray.bottom_path)
            for ray in rays
        ],
        transmissions,
        maximum_xairy=maximum_xairy,
        checkpoints=sonify_checkpoints,
    )


def _gama_global_cross_path_pair_indices(
    frequencies: npt.NDArray[np.float64],
    rays: Sequence[GamaEigenray | GamaFiniteBottomEigenray],
    spreadings: Sequence[GamaRaySpreading],
    transmissions: Sequence[npt.NDArray[np.complex128]],
    *,
    maximum_xairy: float = 2.4,
    sonify_checkpoints: Sequence[int] | None = None,
) -> tuple[tuple[int, int, float], ...]:
    """Apply native ``SONIFY`` to one mixed water/finite-bottom ledger.

    ``RAYS`` appends water-column refracting candidates and ``SETBP``
    finite-bottom candidates into one list.  The Airy-distance test itself
    is agnostic to their geometry; only path identity differs.  Keeping that
    identity in this common helper is the prerequisite for replacing the
    former end-of-field addition of water terms with the controller's actual
    append order.

    The helper deliberately accepts pre-evaluated transfer vectors.
    Reconstructing a water reflection factor while pairing it with a
    finite-bottom RTC factor would change the phase that original ``SONIFY``
    compares.
    """

    values = np.asarray(frequencies, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or np.any(values <= 0.0):
        raise ValueError("GAMA global pairing requires positive frequencies")
    if not np.isfinite(maximum_xairy) or maximum_xairy <= 0.0:
        raise ValueError("GAMA global pairing needs a positive Airy limit")
    if not (len(rays) == len(spreadings) == len(transmissions)):
        raise ValueError("GAMA global pairing term counts must agree")

    identities: list[object] = []
    for ray in rays:
        if isinstance(ray, GamaFiniteBottomEigenray):
            identities.append(
                ("finite_bottom", ray.reflection_boundaries, ray.bottom_path)
            )
        else:
            identities.append(
                ("water", ray.reflection_boundaries, ray.turn_boundary_index)
            )
    return _gama_sonify_adjacent_pair_indices(
        values,
        [ray.travel_time for ray in rays],
        identities,
        transmissions,
        maximum_xairy=maximum_xairy,
        checkpoints=sonify_checkpoints,
    )


def gama_stratified_mixed_turning_field(
    frequencies: npt.ArrayLike,
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    *,
    maximum_bounces: int = 1,
    bottom_speed: float | None = None,
    bottom_density: float | None = None,
    bottom_layers: Sequence[OasesLayer] | None = None,
    water_density: float = 1.0,
    attenuation_exponent: float = 0.0,
    surface_scattering: GamaBoundaryScattering | None = None,
    bottom_scattering: GamaBoundaryScattering | None = None,
    samples_per_layer: int = 81,
    cross_path_pairing: bool = True,
    reflection_paths: Sequence[Sequence[float]] | None = None,
) -> GamaTurningField:
    """Coherently synthesize all local ordered mixed reflection/turn paths.

    Every alternating boundary sequence through ``maximum_bounces`` is tried
    with the turn inserted at every location, unless ``reflection_paths``
    supplies the native ``PATHFIL`` sequence explicitly. Each discovered
    path keeps its own regular, same-path Airy-pair, and shadow treatment.
    Remaining regular rays from distinct paths are then matched with
    GAMARAY's global ``sonify`` Airy criterion unless ``cross_path_pairing``
    is disabled.
    """

    if not isinstance(cross_path_pairing, bool):
        raise ValueError("GAMA cross-path pairing flag must be boolean")
    profile_depths, profile_speeds = _gama_validate_stratified_profile(depths, speeds)
    if reflection_paths is None:
        paths = gama_stratified_mixed_turning_paths(
            float(profile_depths[-1]), maximum_bounces=maximum_bounces
        )
    else:
        paths = tuple(
            tuple(float(boundary) for boundary in path)
            for path in reflection_paths
        )
        if not paths or any(not path for path in paths):
            raise ValueError("GAMA mixed turning paths must be nonempty")
    fields = [
        gama_stratified_ordered_turning_field(
            frequencies,
            profile_depths,
            speeds,
            source_depth,
            receiver_depth,
            horizontal_range,
            reflection_boundaries=path,
            turn_boundary_index=turn_index,
            bottom_speed=bottom_speed,
            bottom_density=bottom_density,
            bottom_layers=bottom_layers,
            water_density=water_density,
            attenuation_exponent=attenuation_exponent,
            surface_scattering=surface_scattering,
            bottom_scattering=bottom_scattering,
            samples_per_layer=samples_per_layer,
        )
        for path in paths
        for turn_index in range(len(path) + 1)
    ]
    values = np.asarray(frequencies, dtype=np.float64)
    response = np.asarray(
        sum(
            (field.response for field in fields),
            np.zeros(values.shape, dtype=np.complex128),
        ),
        dtype=np.complex128,
    )
    regular_terms = tuple(
        term for field in fields for term in field.regular_terms
    )
    regular_rays = tuple(term.ray for term in regular_terms)
    cross_pairs: list[GamaCrossPathPair] = []
    paired_indices: set[int] = set()
    # Original SONIFY is called from SHADOW after a local caustic has been
    # detected.  Do not replace unrelated regular paths in a caustic-free
    # mixed field merely because their phases happen to be nearby.
    has_local_caustic = any(
        field.caustic_pairs or field.shadow_coefficients for field in fields
    )
    if cross_path_pairing and has_local_caustic and len(regular_terms) > 1:
        spreadings = tuple(term.spreading for term in regular_terms)
        transmissions = tuple(term.transmission for term in regular_terms)
        for first_index, second_index, reference_xairy in _gama_cross_path_pair_indices(
            values, regular_rays, spreadings, transmissions
        ):
            first_ray = regular_rays[first_index]
            second_ray = regular_rays[second_index]
            first_spreading = spreadings[first_index]
            second_spreading = spreadings[second_index]
            response -= (
                regular_terms[first_index].response
                + regular_terms[second_index].response
            )
            response += gama_caustic_pair_response(
                values,
                first_ray,
                second_ray,
                first_spreading,
                second_spreading,
                first_attenuation_exponent=attenuation_exponent,
                second_attenuation_exponent=attenuation_exponent,
                first_transmission=transmissions[first_index],
                second_transmission=transmissions[second_index],
            )
            cross_pairs.append(
                GamaCrossPathPair(
                    first_ray=first_ray,
                    second_ray=second_ray,
                    first_spreading=first_spreading,
                    second_spreading=second_spreading,
                    reference_xairy=reference_xairy,
                )
            )
            paired_indices.update((first_index, second_index))
    return GamaTurningField(
        response=response,
        regular_rays=tuple(
            ray for index, ray in enumerate(regular_rays) if index not in paired_indices
        ),
        caustic_pairs=tuple(
            pair for field in fields for pair in field.caustic_pairs
        ),
        shadow_coefficients=tuple(
            coefficient
            for field in fields
            for coefficient in field.shadow_coefficients
        ),
        cross_path_pairs=tuple(cross_pairs),
        regular_terms=tuple(
            term
            for index, term in enumerate(regular_terms)
            if index not in paired_indices
        ),
        uniform_terms=tuple(
            term for field in fields for term in field.uniform_terms
        ),
    )


def gama_shadow_ray_response(
    frequencies: npt.ArrayLike,
    *,
    xairy_factor: float,
    first_coefficient: float,
    derivative_coefficient: float,
    travel_time: float,
    attenuation_exponent: float = 0.0,
    transmission: complex = 1.0 + 0.0j,
    phase_offset: float = 0.0,
) -> npt.NDArray[np.complex128]:
    """Return GAMARAY's coherent one-sided Airy shadow-ray response.

    This is the ``jcaus=1`` branch of native ``RAYCALC``.  The Airy argument
    scales as ``omega**(2/3)`` while its two coefficients scale as
    ``omega**(1/6)`` and ``omega**(-1/6)``.  ``transmission`` is the combined
    surface/bottom reflection or conversion factor.  The caustic-pair
    (insonified) formula is deliberately separate because it needs two rays.
    """

    values = np.asarray(frequencies, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or np.any(values <= 0.0):
        raise ValueError("GAMA shadow response requires positive frequencies")
    if not np.isfinite(xairy_factor):
        raise ValueError("GAMA shadow Airy factor must be finite")
    if attenuation_exponent < 0.0:
        raise ValueError("GAMA attenuation exponent cannot be negative")
    if not np.isfinite(travel_time) or travel_time < 0.0:
        raise ValueError("GAMA shadow travel time must be finite and nonnegative")
    transfer = complex(transmission)
    if not np.isfinite(transfer.real) or not np.isfinite(transfer.imag):
        raise ValueError("GAMA shadow transmission must be finite")
    angular = 2.0 * np.pi * values
    frequency_sixth = angular ** (1.0 / 6.0)
    xairy = angular ** (2.0 / 3.0) * xairy_factor
    ai, derivative = gama_airy(-xairy)
    attenuation = np.exp(
        np.maximum(
            -656.0,
            -np.log(10.0) / 20000.0 * values * attenuation_exponent,
        )
    )
    amplitude = attenuation * (
        first_coefficient * frequency_sixth * ai
        + 1j * derivative_coefficient / frequency_sixth * derivative
    )
    phase = angular * travel_time + phase_offset + np.pi / 4.0
    return np.asarray(
        amplitude * transfer * np.exp(1j * phase), dtype=np.complex128
    )


def gama_caustic_pair_response(
    frequencies: npt.ArrayLike,
    first_ray: GamaEigenray,
    second_ray: GamaEigenray,
    first_spreading: GamaRaySpreading,
    second_spreading: GamaRaySpreading,
    *,
    first_attenuation_exponent: float = 0.0,
    second_attenuation_exponent: float = 0.0,
    first_transmission: complex | npt.ArrayLike = 1.0 + 0.0j,
    second_transmission: complex | npt.ArrayLike = 1.0 + 0.0j,
) -> npt.NDArray[np.complex128]:
    """Combine an insonified GAMARAY caustic pair with the Airy uniform form.

    This is ``RAYCALC``'s ``jcaus=2`` branch.  Its inputs are two regular-ray
    geometries and their combined reflection/conversion factors.  The caller
    remains responsible for finding the physical pair around a caustic;
    normal rays and one-sided shadow rays use their dedicated response APIs.
    """

    values = np.asarray(frequencies, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or np.any(values <= 0.0):
        raise ValueError("GAMA caustic pair requires positive frequencies")
    if first_attenuation_exponent < 0.0 or second_attenuation_exponent < 0.0:
        raise ValueError("GAMA caustic attenuation exponents cannot be negative")
    if (
        first_spreading.magnitude < 0.0
        or second_spreading.magnitude < 0.0
        or not np.isfinite(first_spreading.magnitude)
        or not np.isfinite(second_spreading.magnitude)
    ):
        raise ValueError("GAMA caustic pair needs finite spreading magnitudes")
    first_transfer = np.asarray(first_transmission, dtype=np.complex128)
    second_transfer = np.asarray(second_transmission, dtype=np.complex128)
    if first_transfer.ndim > 1 or second_transfer.ndim > 1:
        raise ValueError("GAMA caustic transfer must be scalar or frequency-shaped")
    if first_transfer.ndim == 1 and first_transfer.shape != values.shape:
        raise ValueError("GAMA first caustic transfer does not match frequencies")
    if second_transfer.ndim == 1 and second_transfer.shape != values.shape:
        raise ValueError("GAMA second caustic transfer does not match frequencies")
    first_transfer = np.broadcast_to(first_transfer, values.shape)
    second_transfer = np.broadcast_to(second_transfer, values.shape)
    if (
        np.any(~np.isfinite(first_transfer.real))
        or np.any(~np.isfinite(first_transfer.imag))
        or np.any(~np.isfinite(second_transfer.real))
        or np.any(~np.isfinite(second_transfer.imag))
        or not np.isfinite(first_ray.travel_time)
        or not np.isfinite(second_ray.travel_time)
    ):
        raise ValueError("GAMA caustic pair inputs must be finite")
    angular = 2.0 * np.pi * values
    first_phase, second_phase = np.angle(first_transfer), np.angle(second_transfer)
    time_difference = 0.75 * (second_ray.travel_time - first_ray.travel_time)
    phase_difference = 0.75 * (second_phase - first_phase)
    phase_argument = angular * time_difference + phase_difference
    if np.any(np.abs(phase_argument) < np.finfo(float).tiny):
        raise ValueError("GAMA caustic pair needs distinct travel-time or phase branches")
    xairy = np.abs(phase_argument) ** (2.0 / 3.0)
    xairy_quarter = xairy**0.25
    ai, derivative = gama_airy(-xairy)
    first_strength = first_spreading.magnitude * abs(first_transfer)
    second_strength = second_spreading.magnitude * abs(second_transfer)
    first_term = np.sqrt(np.pi) * (second_strength + first_strength) * xairy_quarter
    sign = np.copysign(1.0, time_difference)
    second_term = (
        sign
        * np.sqrt(np.pi)
        * (second_strength - first_strength)
        / xairy_quarter
    )
    attenuation = np.exp(
        np.maximum(
            -656.0,
            -np.log(10.0)
            / 20000.0
            * values
            * (first_attenuation_exponent + second_attenuation_exponent)
            / 2.0,
        )
    )
    average_time = 0.5 * (first_ray.travel_time + second_ray.travel_time)
    average_phase = 0.5 * (first_phase + second_phase) + np.pi / 4.0
    return np.asarray(
        attenuation
        * (first_term * ai + 1j * second_term * derivative)
        * np.exp(1j * (angular * average_time + average_phase)),
        dtype=np.complex128,
    )


def gama_stratified_direct_eigenray(
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
) -> GamaEigenray:
    """Solve the monotone direct ray through a range-invariant SVP.

    The horizontal slowness is found from the GAMARAY ray invariant
    ``p = sin(theta) / c(z)``.  This covers the non-turning branch; turning
    rays and caustic pairs build on the same integrals with a turning depth.
    """

    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    return _gama_stratified_path_eigenray(
        profile_depths,
        profile_speeds,
        source_depth,
        receiver_depth,
        horizontal_range,
        (),
        image_depth=source_depth,
        surface_bounces=0,
        bottom_bounces=0,
    )


def gama_stratified_eigenrays(
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    *,
    maximum_bounces: int = 2,
) -> tuple[GamaEigenray, ...]:
    """Enumerate non-turning direct and boundary-reflected rays in an SVP.

    Each candidate follows GAMARAY's ocean-path bookkeeping and shares one
    horizontal Snell slowness over all of its legs.  Paths that encounter an
    internal turning point before reaching ``horizontal_range`` are omitted;
    their continuation and caustic pair are handled by the native ``RAYS``
    discontinuity scan and are handled by the global field controller.
    """

    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    water_depth = float(profile_depths[-1])
    if maximum_bounces < 0:
        raise ValueError("GAMA maximum bounce count cannot be negative")
    if horizontal_range <= 0.0:
        raise ValueError("GAMA eigenray range must be positive")
    if not 0.0 <= source_depth <= water_depth:
        raise ValueError("GAMA source depth lies outside the water column")
    if not 0.0 <= receiver_depth <= water_depth:
        raise ValueError("GAMA receiver depth lies outside the water column")
    if profile_depths[0] != 0.0:
        raise ValueError("GAMA reflected eigenrays require an SVP starting at 0 m")

    candidates: list[tuple[tuple[str, ...], float]] = [((), source_depth)]
    for bounce_count in range(1, maximum_bounces + 1):
        for first_boundary in ("surface", "bottom"):
            path = tuple(
                first_boundary if index % 2 == 0 else (
                    "bottom" if first_boundary == "surface" else "surface"
                )
                for index in range(bounce_count)
            )
            image_depth = source_depth
            for boundary in path:
                image_depth = -image_depth if boundary == "surface" else (
                    2.0 * water_depth - image_depth
                )
            candidates.append((path, image_depth))

    rays: list[GamaEigenray] = []
    for path, image_depth in candidates:
        boundaries = tuple(0.0 if item == "surface" else water_depth for item in path)
        try:
            ray = _gama_stratified_path_eigenray(
                profile_depths,
                profile_speeds,
                source_depth,
                receiver_depth,
                horizontal_range,
                boundaries,
                image_depth=image_depth,
                surface_bounces=path.count("surface"),
                bottom_bounces=path.count("bottom"),
            )
        except ValueError as error:
            if str(error) != "GAMA ray reaches a turning point before range":
                raise
            continue
        rays.append(ray)
    return tuple(sorted(rays, key=lambda ray: ray.path_length))


def gama_stratified_finite_bottom_eigenrays(
    water_depths: npt.ArrayLike,
    water_speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    sediment_depths: npt.ArrayLike,
    sediment_speeds: npt.ArrayLike,
    mismatches: Sequence[int],
    *,
    maximum_traversals: Sequence[int],
    maximum_bounces: int = 2,
    frequency: float | None = None,
    sediment_densities: npt.ArrayLike | None = None,
    substrate_speed: float | None = None,
    substrate_density: float | None = None,
    substrate_shear_speed: float = 0.0,
) -> tuple[GamaFiniteBottomEigenray, ...]:
    """Enumerate regular GAMARAY water and finite-bottom path families.

    This combines ocean-path reflection bookkeeping with ``SETBP`` finite
    traversal states. Each candidate uses one shared Snell invariant across
    water and sediment; branches that reach a turn are left to the global
    discontinuity/caustic controller rather than being misclassified as a
    regular ray.
    """

    depths, speeds = _gama_validate_stratified_profile(water_depths, water_speeds)
    sediment_z, sediment_c = _gama_validate_stratified_profile(
        sediment_depths, sediment_speeds
    )
    if maximum_bounces < 0:
        raise ValueError("GAMA maximum bounce count cannot be negative")
    if horizontal_range <= 0.0:
        raise ValueError("GAMA finite-bottom eigenray range must be positive")
    if not depths[0] <= source_depth <= depths[-1] or not depths[0] <= receiver_depth <= depths[-1]:
        raise ValueError("GAMA finite-bottom ray endpoints lie outside the water SVP")
    if not np.isclose(sediment_z[0], 0.0, rtol=0.0, atol=1.0e-12):
        raise ValueError("GAMA finite-bottom depths must start at zero")
    if len(maximum_traversals) != sediment_z.size - 1:
        raise ValueError("GAMA finite-bottom traversal limits must match sediment layers")
    if len(mismatches) != sediment_z.size:
        raise ValueError("GAMA finite-bottom mismatch flags must match interfaces")

    candidate_paths: list[tuple[str, ...]] = [()]
    for bounce_count in range(1, maximum_bounces + 1):
        for first_boundary in ("surface", "bottom"):
            candidate_paths.append(
                tuple(
                    first_boundary
                    if index % 2 == 0
                    else "bottom" if first_boundary == "surface" else "surface"
                    for index in range(bounce_count)
                )
            )
    rays: list[GamaFiniteBottomEigenray] = []
    for labels in candidate_paths:
        boundaries = tuple(0.0 if label == "surface" else float(depths[-1]) for label in labels)
        bottom_bounces = labels.count("bottom")
        for path in gama_bottom_path_states(
            bottom_bounces, maximum_traversals, mismatches
        ):
            try:
                rays.append(
                    gama_stratified_finite_bottom_eigenray(
                        depths,
                        speeds,
                        source_depth,
                        receiver_depth,
                        horizontal_range,
                        boundaries,
                        path,
                        sediment_z,
                        sediment_c,
                        frequency=frequency,
                        sediment_densities=sediment_densities,
                        substrate_speed=substrate_speed,
                        substrate_density=substrate_density,
                        substrate_shear_speed=substrate_shear_speed,
                    )
                )
            except ValueError as error:
                if str(error) not in {
                    "GAMA finite-bottom ray reaches a turning point before range",
                    "GAMA bottom path turns before its deepest interface",
                }:
                    raise
    return tuple(sorted(rays, key=lambda ray: ray.path_length))


def gama_sector_finite_bottom_eigenrays(
    sector: GamaSector,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    *,
    maximum_traversals: Sequence[int] | None = None,
    maximum_bounces: int = 2,
    frequency: float | None = None,
    water_density: float | None = None,
) -> tuple[GamaFiniteBottomEigenray, ...]:
    """Enumerate finite-bottom regular rays from one native ``GamaSector``.

    This adapter deliberately exposes geometry only: it follows the current
    parameterized sector arrays (including YAML/EOF updates), derives its
    native PWL ``MISMCH`` flags, and uses GAMARAY's historical default of two
    complete traversals per finite layer and bottom contact. Frequency enables
    the deepest-interface ``DELTA`` correction.
    """

    if sector.sediment_thickness <= 0.0:
        raise ValueError("GAMA finite-bottom sector needs positive sediment thickness")
    depths = np.asarray(sector.sediment_depths, dtype=np.float64)
    if depths.size < 2 or not np.isclose(depths[-1], sector.sediment_thickness):
        raise ValueError("GAMA finite-bottom sector sediment profile needs boundary nodes")
    layer_count = depths.size - 1
    traversals = (
        tuple(2 for _ in range(layer_count))
        if maximum_traversals is None
        else tuple(maximum_traversals)
    )
    density = sector.water_density if water_density is None else water_density
    return gama_stratified_finite_bottom_eigenrays(
        sector.water_depths,
        sector.water_speeds,
        source_depth,
        receiver_depth,
        horizontal_range,
        depths,
        sector.sediment_speeds,
        gama_sector_pwl_bottom_mismatch_flags(sector, water_density=density),
        maximum_traversals=traversals,
        maximum_bounces=maximum_bounces,
        frequency=frequency,
        sediment_densities=sector.sediment_densities,
        substrate_speed=sector.bottom_compressional_speed,
        substrate_density=sector.bottom_density,
        substrate_shear_speed=sector.bottom_shear_speed,
    )


def gama_sector_finite_bottom_path_caustics(
    sector: GamaSector,
    source_depth: float,
    receiver_depth: float,
    reflection_boundaries: Sequence[float],
    bottom_path: GamaBottomPath,
    *,
    frequency: float | None = None,
    water_density: float | None = None,
) -> tuple[GamaFiniteBottomCaustic, ...]:
    """Locate one native sector's stationary finite-bottom path branches.

    The adapter preserves native YAML/EOF material updates, including the
    optional finite-layer P--SV speeds that contribute `DISCPNTS` S events.
    It deliberately returns geometry only; the caller decides whether a
    resulting pair is insonified or must use the one-sided shadow form.
    """

    density = sector.water_density if water_density is None else water_density
    shear = np.asarray(sector.sediment_shear_speeds, dtype=np.float64)
    return gama_stratified_finite_bottom_path_caustics(
        sector.water_depths,
        sector.water_speeds,
        source_depth,
        receiver_depth,
        reflection_boundaries,
        bottom_path,
        sector.sediment_depths,
        sector.sediment_speeds,
        gama_sector_pwl_bottom_mismatch_flags(sector, water_density=density),
        sector.bottom_compressional_speed,
        frequency=frequency,
        sediment_densities=sector.sediment_densities,
        substrate_density=sector.bottom_density,
        sediment_shear_speeds=None if shear.size == 0 else shear,
        substrate_shear_speed=sector.bottom_shear_speed,
    )


def gama_sector_lossless_finite_bottom_transmission(
    sector: GamaSector,
    ray: GamaFiniteBottomEigenray,
    *,
    water_density: float | None = None,
) -> complex:
    """Return a native sector's lossless ``RTC_MULTI`` factor for ``ray``."""

    density = sector.water_density if water_density is None else water_density
    water_top = float(sector.water_depths[0])
    surface_bounces = sum(
        np.isclose(boundary, water_top) for boundary in ray.reflection_boundaries
    )
    return gama_lossless_finite_bottom_transmission(
        ray.bottom_path,
        ray.slowness,
        surface_bounces=surface_bounces,
        water_bottom_speed=float(sector.water_speeds[-1]),
        water_density=density,
        sediment_speeds=sector.sediment_speeds,
        sediment_densities=sector.sediment_densities,
        sediment_shear_speeds=(
            None
            if np.asarray(sector.sediment_shear_speeds).size == 0
            else sector.sediment_shear_speeds
        ),
        substrate_speed=sector.bottom_compressional_speed,
        substrate_shear_speed=sector.bottom_shear_speed,
        substrate_density=sector.bottom_density,
    )


def gama_sector_finite_bottom_transmission(
    sector: GamaSector,
    ray: GamaFiniteBottomEigenray,
    *,
    water_density: float | None = None,
) -> complex:
    """Return a native sector's attenuating ``RTC_MULTI`` factor for ``ray``."""

    density = sector.water_density if water_density is None else water_density
    node_count = np.asarray(sector.sediment_speeds).size
    attenuation = np.asarray(sector.attenuation, dtype=np.float64)
    if attenuation.size < node_count + 2:
        raise ValueError("GAMA finite-bottom sector attenuation profile needs all layer values")
    water_top = float(sector.water_depths[0])
    surface_bounces = sum(
        np.isclose(boundary, water_top) for boundary in ray.reflection_boundaries
    )
    shear_attenuation = np.asarray(
        sector.sediment_shear_attenuations, dtype=np.float64
    )
    return gama_finite_bottom_transmission(
        ray.bottom_path,
        ray.slowness,
        surface_bounces=surface_bounces,
        water_bottom_speed=float(sector.water_speeds[-1]),
        water_density=density,
        sediment_speeds=sector.sediment_speeds,
        sediment_densities=sector.sediment_densities,
        sediment_shear_speeds=(None if shear_attenuation.size == 0 else sector.sediment_shear_speeds),
        substrate_speed=sector.bottom_compressional_speed,
        substrate_shear_speed=sector.bottom_shear_speed,
        substrate_density=sector.bottom_density,
        sediment_compressional_attenuations=np.abs(attenuation[:node_count]),
        sediment_shear_attenuations=(
            None if shear_attenuation.size == 0 else np.abs(shear_attenuation)
        ),
        substrate_compressional_attenuation=abs(float(attenuation[-2])),
        substrate_shear_attenuation=abs(float(attenuation[-1])),
    )


def gama_sector_lossless_finite_bottom_regular_response(
    frequencies: npt.ArrayLike,
    sector: GamaSector,
    source_depth: float,
    receiver_depth: float,
    ray: GamaFiniteBottomEigenray,
    *,
    water_density: float | None = None,
    attenuation_exponent: float = 0.0,
) -> npt.NDArray[np.complex128]:
    """Evaluate one lossless finite-bottom GAMA regular-ray response."""

    spreading = gama_finite_bottom_ray_spreading(
        sector.water_depths,
        sector.water_speeds,
        source_depth,
        receiver_depth,
        ray,
    )
    return gama_regular_ray_response(
        frequencies,
        ray,
        spreading,
        attenuation_exponent=attenuation_exponent,
        transmission=gama_sector_lossless_finite_bottom_transmission(
            sector, ray, water_density=water_density
        ),
    )


def gama_sector_finite_bottom_regular_response(
    frequencies: npt.ArrayLike,
    sector: GamaSector,
    source_depth: float,
    receiver_depth: float,
    ray: GamaFiniteBottomEigenray,
    *,
    water_density: float | None = None,
    attenuation_exponent: float = 0.0,
) -> npt.NDArray[np.complex128]:
    """Evaluate one attenuating finite-bottom GAMA regular-ray response."""

    spreading = gama_finite_bottom_ray_spreading(
        sector.water_depths,
        sector.water_speeds,
        source_depth,
        receiver_depth,
        ray,
    )
    return gama_regular_ray_response(
        frequencies,
        ray,
        spreading,
        attenuation_exponent=attenuation_exponent,
        transmission=gama_sector_finite_bottom_transmission(
            sector, ray, water_density=water_density
        ),
    )


def gama_stratified_turning_eigenrays(
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    *,
    samples_per_layer: int = 81,
    global_discontinuity_axis: bool = True,
) -> tuple[GamaEigenray, ...]:
    """Find direct, single-turning rays in a piecewise-linear sound channel.

    The function scans the same ``r(a)`` relation used by GAMARAY's ``RAYS``
    routine, parameterized here by the interior depth where ``a*c(z)=1``.
    It returns each upper or lower turning root bracketed by the scan that
    reaches the requested range.  Boundary-reflected and turning paths are intentionally separate:
    combining them, then detecting their caustic pairs and amplitudes, is the
    remaining native ray-tracer work.
    """

    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    water_top = float(profile_depths[0])
    water_bottom = float(profile_depths[-1])
    if horizontal_range <= 0.0:
        raise ValueError("GAMA eigenray range must be positive")
    if not water_top <= source_depth <= water_bottom:
        raise ValueError("GAMA source depth lies outside the SVP")
    if not water_top <= receiver_depth <= water_bottom:
        raise ValueError("GAMA receiver depth lies outside the SVP")
    if samples_per_layer < 5:
        raise ValueError("GAMA turning-ray scan needs at least five samples per layer")

    def residual(turning_depth: float) -> float:
        result = _gama_turning_path_candidate(
            profile_depths,
            profile_speeds,
            source_depth,
            receiver_depth,
            turning_depth,
        )
        if result is None:
            raise ValueError("GAMA turning path left its valid Snell domain")
        return result[1] - horizontal_range

    roots: list[GamaEigenray] = []
    interior_regions = (
        (water_top, min(source_depth, receiver_depth)),
        (max(source_depth, receiver_depth), water_bottom),
    )
    depth_scale = max(1.0, water_bottom - water_top)
    axis = (
        gama_stratified_discontinuity_axis(
            profile_depths, profile_speeds, source_depth, receiver_depth
        )
        if global_discontinuity_axis
        else None
    )
    for region_number, (region_start, region_stop) in enumerate(interior_regions):
        for first, second in zip(profile_depths[:-1], profile_depths[1:]):
            lower = max(float(first), region_start)
            upper = min(float(second), region_stop)
            if upper - lower <= 1.0e-10 * depth_scale:
                continue
            margin = min(1.0e-8 * depth_scale, 0.25 * (upper - lower))
            grid = np.linspace(lower + margin, upper - margin, samples_per_layer)
            if axis is not None:
                direction = "upward" if region_number == 0 else "downward"
                event_speeds = 1.0 / axis.discontinuity_slownesses[
                    np.asarray(
                        [label in (direction, "both") for label in axis.directions],
                        dtype=bool,
                    )
                ]
                first_speed = float(np.interp(first, profile_depths, profile_speeds))
                second_speed = float(np.interp(second, profile_depths, profile_speeds))
                gradient = (second_speed - first_speed) / (second - first)
                # Insert (but never evaluate exactly at) a global critical
                # turning depth.  This mirrors DISCPNTS' bracketed events.
                if gradient != 0.0:
                    critical = first + (event_speeds - first_speed) / gradient
                    critical = critical[(critical > lower + margin) & (critical < upper - margin)]
                    if critical.size:
                        offset = min(margin, 1.0e-9 * depth_scale)
                        grid = np.unique(
                            np.concatenate((grid, critical - offset, critical + offset))
                        )
            previous_depth: float | None = None
            previous_value: float | None = None
            for depth in grid:
                result = _gama_turning_path_candidate(
                    profile_depths,
                    profile_speeds,
                    source_depth,
                    receiver_depth,
                    float(depth),
                )
                if result is None:
                    previous_depth = None
                    previous_value = None
                    continue
                value = result[1] - horizontal_range
                if previous_value is not None and previous_value * value < 0.0:
                    root = brentq(
                        residual,
                        previous_depth,
                        float(depth),
                        xtol=1.0e-10 * depth_scale,
                    )
                    solved = _gama_turning_path_candidate(
                        profile_depths,
                        profile_speeds,
                        source_depth,
                        receiver_depth,
                        root,
                    )
                    if solved is not None:
                        roots.append(solved[0])
                previous_depth = float(depth)
                previous_value = value

    unique: list[GamaEigenray] = []
    for ray in sorted(roots, key=lambda item: float(item.turning_depth or 0.0)):
        if not unique or not np.isclose(
            ray.turning_depth,
            unique[-1].turning_depth,
            rtol=0.0,
            atol=1.0e-7 * depth_scale,
        ):
            unique.append(ray)
    return tuple(sorted(unique, key=lambda ray: ray.travel_time))


def gama_stratified_reflected_turning_eigenrays(
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    *,
    samples_per_layer: int = 81,
) -> tuple[GamaEigenray, ...]:
    """Find one-boundary, one-turn GAMARAY paths in a PWL SVP.

    This is the regular-ray portion of the mixed reflection/turn family.
    Caustic pairing across these path families remains separate.
    """

    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    if horizontal_range <= 0.0 or samples_per_layer < 5:
        raise ValueError(
            "GAMA reflected turning scan needs positive range and five samples"
        )
    water_depth = float(profile_depths[-1])
    paths = ((0.0,), (water_depth,))
    rays: list[GamaEigenray] = []
    for boundaries in paths:
        image = (
            -source_depth
            if boundaries[0] == 0.0
            else 2.0 * water_depth - source_depth
        )
        surface = int(boundaries[0] == 0.0)
        bottom = 1 - surface
        for first, second in zip(profile_depths[:-1], profile_depths[1:]):
            margin = min(1.0e-7, 0.25 * float(second - first))
            grid = np.linspace(
                float(first + margin), float(second - margin), samples_per_layer
            )
            previous: tuple[float, float] | None = None
            for depth in grid:
                candidate = _gama_turning_path_candidate(
                    profile_depths,
                    profile_speeds,
                    source_depth,
                    receiver_depth,
                    float(depth),
                    boundaries=boundaries,
                    image_depth=image,
                    surface_bounces=surface,
                    bottom_bounces=bottom,
                )
                if candidate is None:
                    previous = None
                    continue
                residual = candidate[1] - horizontal_range
                if previous is not None and previous[1] * residual < 0.0:
                    def objective(value: float) -> float:
                        result = _gama_turning_path_candidate(
                            profile_depths,
                            profile_speeds,
                            source_depth,
                            receiver_depth,
                            value,
                            boundaries=boundaries,
                            image_depth=image,
                            surface_bounces=surface,
                            bottom_bounces=bottom,
                        )
                        if result is None:
                            raise ValueError("GAMA reflected turning path left Snell domain")
                        return result[1] - horizontal_range
                    root = brentq(objective, previous[0], float(depth), xtol=1.0e-9)
                    solved = _gama_turning_path_candidate(
                        profile_depths,
                        profile_speeds,
                        source_depth,
                        receiver_depth,
                        root,
                        boundaries=boundaries,
                        image_depth=image,
                        surface_bounces=surface,
                        bottom_bounces=bottom,
                    )
                    if solved is not None:
                        rays.append(solved[0])
                previous = (float(depth), residual)
    return tuple(sorted(rays, key=lambda ray: ray.travel_time))


def gama_stratified_ordered_turning_eigenrays(
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    *,
    reflection_boundaries: Sequence[float],
    turn_boundary_index: int,
    samples_per_layer: int = 81,
) -> tuple[GamaEigenray, ...]:
    """Find one-turn rays for an explicit ordered reflection sequence.

    ``turn_boundary_index`` separates visits before the interior turn from
    visits after it.  Unlike the historical one-boundary helper, this can
    represent paths such as surface--turn--bottom without pretending that
    every reflection occurred before the turn.  It is the geometry primitive
    required for GAMARAY's full mixed-path scanner.
    """

    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    if horizontal_range <= 0.0 or samples_per_layer < 5:
        raise ValueError("GAMA ordered turning scan needs positive range and five samples")
    water_depth = float(profile_depths[-1])
    path = tuple(float(boundary) for boundary in reflection_boundaries)
    if (
        not path
        or any(boundary not in (0.0, water_depth) for boundary in path)
        or any(first == second for first, second in zip(path[:-1], path[1:]))
        or not 0 <= turn_boundary_index <= len(path)
    ):
        raise ValueError("GAMA ordered turning path needs alternating valid boundaries")
    image_depth = source_depth
    for boundary in path:
        image_depth = (
            -image_depth if boundary == 0.0 else 2.0 * water_depth - image_depth
        )
    before = path[:turn_boundary_index]
    after = path[turn_boundary_index:]
    surface_bounces = path.count(0.0)
    bottom_bounces = path.count(water_depth)
    roots: list[GamaEigenray] = []
    for first, second in zip(profile_depths[:-1], profile_depths[1:]):
        margin = min(1.0e-7, 0.25 * float(second - first))
        grid = np.linspace(
            float(first + margin), float(second - margin), samples_per_layer
        )
        previous: tuple[float, float] | None = None
        for depth in grid:
            candidate = _gama_turning_path_candidate(
                profile_depths,
                profile_speeds,
                source_depth,
                receiver_depth,
                float(depth),
                boundaries=before,
                post_boundaries=after,
                image_depth=image_depth,
                surface_bounces=surface_bounces,
                bottom_bounces=bottom_bounces,
            )
            if candidate is None:
                previous = None
                continue
            residual = candidate[1] - horizontal_range
            if previous is not None and previous[1] * residual < 0.0:
                def objective(value: float) -> float:
                    result = _gama_turning_path_candidate(
                        profile_depths,
                        profile_speeds,
                        source_depth,
                        receiver_depth,
                        value,
                        boundaries=before,
                        post_boundaries=after,
                        image_depth=image_depth,
                        surface_bounces=surface_bounces,
                        bottom_bounces=bottom_bounces,
                    )
                    if result is None:
                        raise ValueError("GAMA ordered turning path left Snell domain")
                    return result[1] - horizontal_range

                root = brentq(objective, previous[0], float(depth), xtol=1.0e-9)
                solved = _gama_turning_path_candidate(
                    profile_depths,
                    profile_speeds,
                    source_depth,
                    receiver_depth,
                    root,
                    boundaries=before,
                    post_boundaries=after,
                    image_depth=image_depth,
                    surface_bounces=surface_bounces,
                    bottom_bounces=bottom_bounces,
                )
                if solved is not None:
                    roots.append(solved[0])
            previous = (float(depth), residual)
    depth_tolerance = 1.0e-7 * max(1.0, water_depth - float(profile_depths[0]))
    unique: list[GamaEigenray] = []
    for ray in sorted(roots, key=lambda value: float(value.turning_depth or 0.0)):
        if not unique or not np.isclose(
            ray.turning_depth, unique[-1].turning_depth, rtol=0.0, atol=depth_tolerance
        ):
            unique.append(ray)
    return tuple(sorted(unique, key=lambda ray: ray.travel_time))


def gama_stratified_ordered_turning_caustics(
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    *,
    reflection_boundaries: Sequence[float],
    turn_boundary_index: int,
    samples_per_layer: int = 161,
) -> tuple[GamaCaustic, ...]:
    """Locate stationary ranges for one explicit ordered turning path."""

    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    if samples_per_layer < 5:
        raise ValueError("GAMA ordered caustic scan needs five samples per layer")
    water_top = float(profile_depths[0])
    water_bottom = float(profile_depths[-1])
    path = tuple(float(boundary) for boundary in reflection_boundaries)
    if (
        not path
        or any(boundary not in (water_top, water_bottom) for boundary in path)
        or any(first == second for first, second in zip(path[:-1], path[1:]))
        or not 0 <= turn_boundary_index <= len(path)
    ):
        raise ValueError("GAMA ordered caustic path needs alternating valid boundaries")
    image_depth = source_depth
    for boundary in path:
        image_depth = (
            -image_depth
            if boundary == water_top
            else 2.0 * water_bottom - image_depth
        )
    before = path[:turn_boundary_index]
    after = path[turn_boundary_index:]
    surface_bounces = path.count(water_top)
    bottom_bounces = path.count(water_bottom)
    depth_scale = max(1.0, water_bottom - water_top)
    caustics: list[GamaCaustic] = []
    for first, second in zip(profile_depths[:-1], profile_depths[1:]):
        margin = min(1.0e-8 * depth_scale, 0.25 * float(second - first))
        if second - first <= 2.0 * margin:
            continue
        grid = np.linspace(
            float(first + margin), float(second - margin), samples_per_layer
        )
        samples = [
            _gama_turning_path_candidate(
                profile_depths,
                profile_speeds,
                source_depth,
                receiver_depth,
                float(depth),
                boundaries=before,
                post_boundaries=after,
                image_depth=image_depth,
                surface_bounces=surface_bounces,
                bottom_bounces=bottom_bounces,
            )
            for depth in grid
        ]
        for index in range(1, len(grid) - 1):
            prior, current, following = samples[index - 1 : index + 2]
            if prior is None or current is None or following is None:
                continue
            is_minimum = current[1] < prior[1] and current[1] < following[1]
            is_maximum = current[1] > prior[1] and current[1] > following[1]
            if not (is_minimum or is_maximum):
                continue
            orientation = 1.0 if is_minimum else -1.0

            def objective(turning_depth: float) -> float:
                candidate = _gama_turning_path_candidate(
                    profile_depths,
                    profile_speeds,
                    source_depth,
                    receiver_depth,
                    turning_depth,
                    boundaries=before,
                    post_boundaries=after,
                    image_depth=image_depth,
                    surface_bounces=surface_bounces,
                    bottom_bounces=bottom_bounces,
                )
                if candidate is None:
                    return float("inf")
                return orientation * candidate[1]

            optimized = minimize_scalar(
                objective,
                bounds=(float(grid[index - 1]), float(grid[index + 1])),
                method="bounded",
                options={"xatol": 1.0e-10 * depth_scale},
            )
            candidate = _gama_turning_path_candidate(
                profile_depths,
                profile_speeds,
                source_depth,
                receiver_depth,
                float(optimized.x),
                boundaries=before,
                post_boundaries=after,
                image_depth=image_depth,
                surface_bounces=surface_bounces,
                bottom_bounces=bottom_bounces,
            )
            if candidate is not None:
                ray, horizontal_range = candidate
                caustics.append(
                    GamaCaustic(
                        turning_depth=float(optimized.x),
                        horizontal_range=horizontal_range,
                        travel_time=ray.travel_time,
                        path_length=ray.path_length,
                        grazing_angle=ray.grazing_angle,
                        is_minimum=is_minimum,
                        image_depth=image_depth,
                        surface_bounces=surface_bounces,
                        bottom_bounces=bottom_bounces,
                        reflection_boundaries=path,
                        turn_boundary_index=turn_boundary_index,
                    )
                )
    # A change of PWL gradient can make ``R(turn_depth)`` stationary exactly
    # at a profile node.  No interior-layer three-point stencil can see this
    # cusp, so compare the one-sided ranges explicitly and retain the node
    # index for the cross-layer root solver below.
    for interface_index, boundary in enumerate(profile_depths[1:-1], start=1):
        left_width = float(boundary - profile_depths[interface_index - 1])
        right_width = float(profile_depths[interface_index + 1] - boundary)
        step = min(1.0e-6 * depth_scale, 0.25 * left_width, 0.25 * right_width)
        if step <= 0.0:
            continue
        center = _gama_turning_path_candidate(
            profile_depths,
            profile_speeds,
            source_depth,
            receiver_depth,
            float(boundary),
            boundaries=before,
            post_boundaries=after,
            image_depth=image_depth,
            surface_bounces=surface_bounces,
            bottom_bounces=bottom_bounces,
        )
        left = _gama_turning_path_candidate(
            profile_depths,
            profile_speeds,
            source_depth,
            receiver_depth,
            float(boundary - step),
            boundaries=before,
            post_boundaries=after,
            image_depth=image_depth,
            surface_bounces=surface_bounces,
            bottom_bounces=bottom_bounces,
        )
        right = _gama_turning_path_candidate(
            profile_depths,
            profile_speeds,
            source_depth,
            receiver_depth,
            float(boundary + step),
            boundaries=before,
            post_boundaries=after,
            image_depth=image_depth,
            surface_bounces=surface_bounces,
            bottom_bounces=bottom_bounces,
        )
        if center is None or left is None or right is None:
            continue
        center_ray, center_range = center
        left_slope = (center_range - left[1]) / step
        right_slope = (right[1] - center_range) / step
        slope_tolerance = 1.0e-10 * max(1.0, abs(center_range) / depth_scale)
        is_minimum = (
            left_slope < -slope_tolerance and right_slope > slope_tolerance
        )
        is_maximum = (
            left_slope > slope_tolerance and right_slope < -slope_tolerance
        )
        if is_minimum or is_maximum:
            caustics.append(
                GamaCaustic(
                    turning_depth=float(boundary),
                    horizontal_range=float(center_range),
                    travel_time=center_ray.travel_time,
                    path_length=center_ray.path_length,
                    grazing_angle=center_ray.grazing_angle,
                    is_minimum=is_minimum,
                    image_depth=image_depth,
                    surface_bounces=surface_bounces,
                    bottom_bounces=bottom_bounces,
                    reflection_boundaries=path,
                    turn_boundary_index=turn_boundary_index,
                    interface_index=interface_index,
                )
            )
    unique: list[GamaCaustic] = []
    for caustic in sorted(caustics, key=lambda value: value.turning_depth):
        if not unique or not np.isclose(
            caustic.turning_depth,
            unique[-1].turning_depth,
            rtol=0.0,
            atol=1.0e-7 * depth_scale,
        ):
            unique.append(caustic)
    return tuple(unique)


def gama_stratified_turning_caustics(
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    *,
    samples_per_layer: int = 161,
) -> tuple[GamaCaustic, ...]:
    """Locate stationary points of direct one-turn ``range(turn_depth)``.

    GAMARAY calls these ``r(a)`` extrema before invoking its Airy shadow
    machinery.  This geometry-only diagnostic identifies bracketed interior
    maxima and minima for the same direct upper/lower branches as
    :func:`gama_stratified_turning_eigenrays`; it does not yet assign the
    coupled caustic-pair amplitude.
    """

    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    water_top = float(profile_depths[0])
    water_bottom = float(profile_depths[-1])
    if not water_top <= source_depth <= water_bottom:
        raise ValueError("GAMA source depth lies outside the SVP")
    if not water_top <= receiver_depth <= water_bottom:
        raise ValueError("GAMA receiver depth lies outside the SVP")
    if samples_per_layer < 5:
        raise ValueError("GAMA caustic scan needs at least five samples per layer")

    caustics: list[GamaCaustic] = []
    depth_scale = max(1.0, water_bottom - water_top)
    interior_regions = (
        (water_top, min(source_depth, receiver_depth)),
        (max(source_depth, receiver_depth), water_bottom),
    )
    for region_start, region_stop in interior_regions:
        for first, second in zip(profile_depths[:-1], profile_depths[1:]):
            lower = max(float(first), region_start)
            upper = min(float(second), region_stop)
            if upper - lower <= 1.0e-10 * depth_scale:
                continue
            margin = min(1.0e-8 * depth_scale, 0.25 * (upper - lower))
            grid = np.linspace(
                lower + margin, upper - margin, samples_per_layer
            )
            samples = [
                _gama_turning_path_candidate(
                    profile_depths,
                    profile_speeds,
                    source_depth,
                    receiver_depth,
                    float(depth),
                )
                for depth in grid
            ]
            for index in range(1, len(grid) - 1):
                before, current, after = samples[index - 1 : index + 2]
                if before is None or current is None or after is None:
                    continue
                before_range, current_range, after_range = (
                    before[1], current[1], after[1]
                )
                is_minimum = (
                    current_range < before_range and current_range < after_range
                )
                is_maximum = (
                    current_range > before_range and current_range > after_range
                )
                if not (is_minimum or is_maximum):
                    continue
                orientation = 1.0 if is_minimum else -1.0

                def objective(turning_depth: float) -> float:
                    candidate = _gama_turning_path_candidate(
                        profile_depths,
                        profile_speeds,
                        source_depth,
                        receiver_depth,
                        turning_depth,
                    )
                    if candidate is None:
                        return float("inf")
                    return orientation * candidate[1]

                optimized = minimize_scalar(
                    objective,
                    bounds=(float(grid[index - 1]), float(grid[index + 1])),
                    method="bounded",
                    options={"xatol": 1.0e-10 * depth_scale},
                )
                candidate = _gama_turning_path_candidate(
                    profile_depths,
                    profile_speeds,
                    source_depth,
                    receiver_depth,
                    float(optimized.x),
                )
                if candidate is None:
                    continue
                ray, horizontal_range = candidate
                caustics.append(
                    GamaCaustic(
                        turning_depth=float(optimized.x),
                        horizontal_range=horizontal_range,
                        travel_time=ray.travel_time,
                        path_length=ray.path_length,
                        grazing_angle=ray.grazing_angle,
                        is_minimum=is_minimum,
                    )
                )

    unique: list[GamaCaustic] = []
    for item in sorted(caustics, key=lambda caustic: caustic.turning_depth):
        if not unique or not np.isclose(
            item.turning_depth,
            unique[-1].turning_depth,
            rtol=0.0,
            atol=1.0e-7 * depth_scale,
        ):
            unique.append(item)
    return tuple(unique)


def gama_stratified_reflected_turning_caustics(
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    *,
    samples_per_layer: int = 161,
) -> tuple[GamaCaustic, ...]:
    """Locate one-boundary/one-turn stationary range branches.

    Each returned caustic retains the ordered surface or bottom reflection
    metadata.  It may therefore be passed directly to the local caustic-pair
    and shadow-coefficient routines without accidentally substituting a
    direct turning branch.
    """

    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    water_top = float(profile_depths[0])
    water_bottom = float(profile_depths[-1])
    if not water_top <= source_depth <= water_bottom:
        raise ValueError("GAMA source depth lies outside the SVP")
    if not water_top <= receiver_depth <= water_bottom:
        raise ValueError("GAMA receiver depth lies outside the SVP")
    if samples_per_layer < 5:
        raise ValueError("GAMA caustic scan needs at least five samples per layer")

    depth_scale = max(1.0, water_bottom - water_top)
    caustics: list[GamaCaustic] = []
    path_specs = (
        ((0.0,), -source_depth, 1, 0),
        ((water_bottom,), 2.0 * water_bottom - source_depth, 0, 1),
    )
    for boundaries, image_depth, surface_bounces, bottom_bounces in path_specs:
        for first, second in zip(profile_depths[:-1], profile_depths[1:]):
            margin = min(1.0e-8 * depth_scale, 0.25 * float(second - first))
            if second - first <= 2.0 * margin:
                continue
            grid = np.linspace(
                float(first + margin),
                float(second - margin),
                samples_per_layer,
            )
            samples = [
                _gama_turning_path_candidate(
                    profile_depths,
                    profile_speeds,
                    source_depth,
                    receiver_depth,
                    float(depth),
                    boundaries=boundaries,
                    image_depth=image_depth,
                    surface_bounces=surface_bounces,
                    bottom_bounces=bottom_bounces,
                )
                for depth in grid
            ]
            for index in range(1, len(grid) - 1):
                before, current, after = samples[index - 1 : index + 2]
                if before is None or current is None or after is None:
                    continue
                before_range, current_range, after_range = (
                    before[1], current[1], after[1]
                )
                is_minimum = (
                    current_range < before_range and current_range < after_range
                )
                is_maximum = (
                    current_range > before_range and current_range > after_range
                )
                if not (is_minimum or is_maximum):
                    continue
                orientation = 1.0 if is_minimum else -1.0

                def objective(turning_depth: float) -> float:
                    candidate = _gama_turning_path_candidate(
                        profile_depths,
                        profile_speeds,
                        source_depth,
                        receiver_depth,
                        turning_depth,
                        boundaries=boundaries,
                        image_depth=image_depth,
                        surface_bounces=surface_bounces,
                        bottom_bounces=bottom_bounces,
                    )
                    if candidate is None:
                        return float("inf")
                    return orientation * candidate[1]

                optimized = minimize_scalar(
                    objective,
                    bounds=(float(grid[index - 1]), float(grid[index + 1])),
                    method="bounded",
                    options={"xatol": 1.0e-10 * depth_scale},
                )
                candidate = _gama_turning_path_candidate(
                    profile_depths,
                    profile_speeds,
                    source_depth,
                    receiver_depth,
                    float(optimized.x),
                    boundaries=boundaries,
                    image_depth=image_depth,
                    surface_bounces=surface_bounces,
                    bottom_bounces=bottom_bounces,
                )
                if candidate is None:
                    continue
                ray, horizontal_range = candidate
                caustics.append(
                    GamaCaustic(
                        turning_depth=float(optimized.x),
                        horizontal_range=horizontal_range,
                        travel_time=ray.travel_time,
                        path_length=ray.path_length,
                        grazing_angle=ray.grazing_angle,
                        is_minimum=is_minimum,
                        image_depth=ray.image_depth,
                        surface_bounces=ray.surface_bounces,
                        bottom_bounces=ray.bottom_bounces,
                    )
                )

    unique: list[GamaCaustic] = []
    for item in sorted(
        caustics,
        key=lambda caustic: (
            caustic.surface_bounces,
            caustic.bottom_bounces,
            caustic.turning_depth,
        ),
    ):
        if not unique or (
            item.surface_bounces,
            item.bottom_bounces,
        ) != (
            unique[-1].surface_bounces,
            unique[-1].bottom_bounces,
        ) or not np.isclose(
            item.turning_depth,
            unique[-1].turning_depth,
            rtol=0.0,
            atol=1.0e-7 * depth_scale,
        ):
            unique.append(item)
    return tuple(unique)


def _gama_caustic_reflection_boundaries(
    caustic: GamaCaustic,
    water_depth: float,
    source_depth: float,
) -> tuple[float, ...]:
    """Recover the unique reflected branch encoded by a caustic."""

    if caustic.surface_bounces + caustic.bottom_bounces == 0:
        return ()
    if caustic.image_depth is None:
        raise ValueError("GAMA reflected caustic is missing its image metadata")
    ray = GamaEigenray(
        image_depth=caustic.image_depth,
        surface_bounces=caustic.surface_bounces,
        bottom_bounces=caustic.bottom_bounces,
        path_length=caustic.path_length,
        travel_time=caustic.travel_time,
        grazing_angle=caustic.grazing_angle,
        turning_depth=caustic.turning_depth,
    )
    alternatives = tuple(_gama_reflection_boundaries(ray, water_depth, source_depth))
    if len(alternatives) != 1:
        raise ValueError("GAMA caustic metadata does not identify one path")
    return alternatives[0]


def _gama_caustic_reflection_path(
    caustic: GamaCaustic,
    water_depth: float,
    source_depth: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the ordered boundary visits before and after a caustic turn."""

    if caustic.reflection_boundaries:
        ray = GamaEigenray(
            image_depth=(
                source_depth if caustic.image_depth is None else caustic.image_depth
            ),
            surface_bounces=caustic.surface_bounces,
            bottom_bounces=caustic.bottom_bounces,
            path_length=caustic.path_length,
            travel_time=caustic.travel_time,
            grazing_angle=caustic.grazing_angle,
            turning_depth=caustic.turning_depth,
            reflection_boundaries=caustic.reflection_boundaries,
            turn_boundary_index=caustic.turn_boundary_index,
        )
        sequence, index = _gama_ray_reflection_path(
            ray, water_depth, source_depth
        )
        return sequence[:index], sequence[index:]
    sequence = _gama_caustic_reflection_boundaries(
        caustic, water_depth, source_depth
    )
    return sequence, ()


def gama_stratified_cross_layer_caustic_pair(
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    caustic: GamaCaustic,
) -> GamaCausticPair:
    """Pair the two PWL-layer branches adjoining an interface cusp.

    Unlike a smooth caustic, an interface cusp has no shared differentiable
    layer.  The two insonified roots are therefore bracketed independently on
    the adjacent PWL layers, while retaining the same ordered reflection path.
    """

    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    if caustic.interface_index is None:
        raise ValueError("GAMA cross-layer pair requires an interface caustic")
    interface = caustic.interface_index
    if not 0 < interface < profile_depths.size - 1:
        raise ValueError("GAMA interface caustic index lies outside the SVP")
    water_top = float(profile_depths[0])
    water_bottom = float(profile_depths[-1])
    if horizontal_range <= 0.0:
        raise ValueError("GAMA caustic-pair range must be positive")
    if not np.isclose(
        caustic.turning_depth, profile_depths[interface], rtol=0.0, atol=1.0e-8
    ):
        raise ValueError("GAMA interface caustic depth does not match the SVP")
    before_boundaries, after_boundaries = _gama_caustic_reflection_path(
        caustic, water_bottom, source_depth
    )

    def candidate_at(turning_depth: float) -> tuple[GamaEigenray, float] | None:
        return _gama_turning_path_candidate(
            profile_depths,
            profile_speeds,
            source_depth,
            receiver_depth,
            turning_depth,
            boundaries=before_boundaries,
            post_boundaries=after_boundaries,
            image_depth=caustic.image_depth,
            surface_bounces=caustic.surface_bounces,
            bottom_bounces=caustic.bottom_bounces,
        )

    center = candidate_at(caustic.turning_depth)
    if center is None or not np.isclose(
        center[1], caustic.horizontal_range, rtol=1.0e-6, atol=1.0e-5
    ):
        raise ValueError("GAMA interface caustic does not match the supplied SVP")
    center_range = center[1]
    range_offset = horizontal_range - center_range
    range_tolerance = max(1.0e-8, 1.0e-10 * abs(center_range))
    if abs(range_offset) <= range_tolerance:
        raise ValueError("GAMA caustic pair is singular at the exact caustic range")
    if (caustic.is_minimum and range_offset < 0.0) or (
        not caustic.is_minimum and range_offset > 0.0
    ):
        raise ValueError("GAMA caustic-pair range lies on the shadow side")

    depth_scale = max(1.0, water_bottom - water_top)
    boundary = float(profile_depths[interface])

    def root_on_side(lower: float, upper: float, *, descending: bool) -> GamaEigenray:
        margin = min(1.0e-8 * depth_scale, 0.25 * (upper - lower))
        if upper - lower <= 2.0 * margin:
            raise ValueError("GAMA interface caustic has no adjacent layer")
        near = boundary - margin if descending else boundary + margin
        far = lower + margin if descending else upper - margin
        grid = np.linspace(near, far, 161)
        previous_depth = boundary
        previous_residual = center_range - horizontal_range
        for depth in grid:
            candidate = candidate_at(float(depth))
            if candidate is None:
                continue
            residual = candidate[1] - horizontal_range
            if previous_residual * residual < 0.0:
                def objective(value: float) -> float:
                    result = candidate_at(value)
                    if result is None:
                        raise ValueError("GAMA interface branch left its Snell domain")
                    return result[1] - horizontal_range

                root = brentq(
                    objective,
                    previous_depth,
                    float(depth),
                    xtol=1.0e-10 * depth_scale,
                )
                solved = candidate_at(root)
                if solved is not None:
                    return solved[0]
            previous_depth = float(depth)
            previous_residual = residual
        raise ValueError("GAMA caustic-pair range is outside this cross-layer branch")

    first_ray = root_on_side(
        float(profile_depths[interface - 1]), boundary, descending=True
    )
    second_ray = root_on_side(
        boundary, float(profile_depths[interface + 1]), descending=False
    )
    return GamaCausticPair(
        caustic=caustic,
        horizontal_range=float(horizontal_range),
        first_ray=first_ray,
        second_ray=second_ray,
        first_spreading=gama_stratified_ray_spreading(
            profile_depths, profile_speeds, source_depth, receiver_depth, first_ray
        ),
        second_spreading=gama_stratified_ray_spreading(
            profile_depths, profile_speeds, source_depth, receiver_depth, second_ray
        ),
    )


def gama_stratified_caustic_pair(
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    caustic: GamaCaustic,
) -> GamaCausticPair:
    """Find the two local turning rays on an insonified side of one caustic.

    Native ``sonify`` promotes adjacent regular rays to ``jcaus=2`` only on
    the insonified side of a caustic.  This direct-one-turn equivalent solves
    the two roots of the same local ``R(a)`` branch on either side of the
    supplied stationary point and calculates their normal ``FOUND``
    spreading.  Both roots are deliberately constrained to the same
    piecewise-linear SVP layer as the caustic, so rays from a distinct turn,
    reflection sequence, or remote caustic cannot be silently paired.
    """

    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    water_top = float(profile_depths[0])
    water_bottom = float(profile_depths[-1])
    if horizontal_range <= 0.0:
        raise ValueError("GAMA caustic-pair range must be positive")
    if not water_top <= source_depth <= water_bottom:
        raise ValueError("GAMA source depth lies outside the SVP")
    if not water_top <= receiver_depth <= water_bottom:
        raise ValueError("GAMA receiver depth lies outside the SVP")
    if not water_top < caustic.turning_depth < water_bottom:
        raise ValueError("GAMA caustic pair must have an interior turning depth")

    layer = int(np.searchsorted(profile_depths, caustic.turning_depth, side="right")) - 1
    if layer < 0 or layer >= profile_depths.size - 1:
        raise ValueError("GAMA caustic pair does not lie in an SVP layer")
    before_boundaries, after_boundaries = _gama_caustic_reflection_path(
        caustic, water_bottom, source_depth
    )
    if not before_boundaries and not after_boundaries:
        lower_turn_region, upper_turn_region = (
            (water_top, min(source_depth, receiver_depth)),
            (max(source_depth, receiver_depth), water_bottom),
        )
        if caustic.turning_depth < lower_turn_region[1]:
            region_start, region_stop = lower_turn_region
        elif caustic.turning_depth > upper_turn_region[0]:
            region_start, region_stop = upper_turn_region
        else:
            raise ValueError("GAMA caustic is not on a direct one-turn branch")
    else:
        region_start, region_stop = water_top, water_bottom
    branch_lower = max(float(profile_depths[layer]), region_start)
    branch_upper = min(float(profile_depths[layer + 1]), region_stop)
    depth_scale = max(1.0, water_bottom - water_top)
    margin = min(1.0e-8 * depth_scale, 0.25 * (branch_upper - branch_lower))
    if (
        branch_upper - branch_lower <= 2.0 * margin
        or not branch_lower + margin < caustic.turning_depth < branch_upper - margin
    ):
        raise ValueError("GAMA caustic is too close to a local branch edge")

    def raw_candidate_at(
        turning_depth: float,
    ) -> tuple[GamaEigenray, float] | None:
        return _gama_turning_path_candidate(
            profile_depths,
            profile_speeds,
            source_depth,
            receiver_depth,
            turning_depth,
            boundaries=before_boundaries,
            post_boundaries=after_boundaries,
            image_depth=caustic.image_depth,
            surface_bounces=caustic.surface_bounces,
            bottom_bounces=caustic.bottom_bounces,
        )

    def candidate_at(turning_depth: float) -> tuple[GamaEigenray, float]:
        candidate = raw_candidate_at(turning_depth)
        if candidate is None:
            raise ValueError("GAMA caustic branch left its valid Snell domain")
        return candidate

    center_ray, center_range = candidate_at(caustic.turning_depth)
    if not np.isclose(
        center_range,
        caustic.horizontal_range,
        rtol=1.0e-6,
        atol=1.0e-5,
    ):
        raise ValueError("GAMA caustic does not match the supplied SVP")
    range_offset = horizontal_range - center_range
    range_tolerance = max(1.0e-8, 1.0e-10 * abs(center_range))
    if abs(range_offset) <= range_tolerance:
        raise ValueError("GAMA caustic pair is singular at the exact caustic range")
    if (caustic.is_minimum and range_offset < 0.0) or (
        not caustic.is_minimum and range_offset > 0.0
    ):
        raise ValueError("GAMA caustic-pair range lies on the shadow side")

    lower_bound = branch_lower + margin
    upper_bound = branch_upper - margin
    if before_boundaries or after_boundaries:
        def nearest_valid_bound(bound: float) -> float:
            if raw_candidate_at(bound) is not None:
                return bound
            valid = float(caustic.turning_depth)
            invalid = float(bound)
            for _ in range(80):
                midpoint = 0.5 * (valid + invalid)
                if raw_candidate_at(midpoint) is None:
                    invalid = midpoint
                else:
                    valid = midpoint
            return valid

        lower_bound = nearest_valid_bound(lower_bound)
        upper_bound = nearest_valid_bound(upper_bound)
    if not lower_bound < caustic.turning_depth < upper_bound:
        raise ValueError("GAMA caustic has no local valid turning interval")

    def residual(turning_depth: float) -> float:
        return candidate_at(turning_depth)[1] - horizontal_range

    center_residual = center_range - horizontal_range
    lower_residual = residual(lower_bound)
    upper_residual = residual(upper_bound)
    if lower_residual * center_residual >= 0.0 or upper_residual * center_residual >= 0.0:
        raise ValueError(
            "GAMA caustic-pair range is outside this local same-layer branch"
        )
    first_depth = brentq(
        residual,
        lower_bound,
        caustic.turning_depth,
        xtol=1.0e-10 * depth_scale,
    )
    second_depth = brentq(
        residual,
        caustic.turning_depth,
        upper_bound,
        xtol=1.0e-10 * depth_scale,
    )
    first_ray = candidate_at(first_depth)[0]
    second_ray = candidate_at(second_depth)[0]
    return GamaCausticPair(
        caustic=caustic,
        horizontal_range=float(horizontal_range),
        first_ray=first_ray,
        second_ray=second_ray,
        first_spreading=gama_stratified_ray_spreading(
            profile_depths, profile_speeds, source_depth, receiver_depth, first_ray
        ),
        second_spreading=gama_stratified_ray_spreading(
            profile_depths, profile_speeds, source_depth, receiver_depth, second_ray
        ),
    )


def gama_stratified_caustic_pair_response(
    frequencies: npt.ArrayLike,
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    caustic: GamaCaustic,
    *,
    first_attenuation_exponent: float = 0.0,
    second_attenuation_exponent: float = 0.0,
    first_transmission: complex = 1.0 + 0.0j,
    second_transmission: complex = 1.0 + 0.0j,
) -> npt.NDArray[np.complex128]:
    """Construct and evaluate one local GAMARAY insonified caustic pair."""

    pair = gama_stratified_caustic_pair(
        depths,
        speeds,
        source_depth,
        receiver_depth,
        horizontal_range,
        caustic,
    )
    return gama_caustic_pair_response(
        frequencies,
        pair.first_ray,
        pair.second_ray,
        pair.first_spreading,
        pair.second_spreading,
        first_attenuation_exponent=first_attenuation_exponent,
        second_attenuation_exponent=second_attenuation_exponent,
        first_transmission=first_transmission,
        second_transmission=second_transmission,
    )


def gama_stratified_turning_field(
    frequencies: npt.ArrayLike,
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    *,
    attenuation_exponent: float = 0.0,
    transmission: complex = 1.0 + 0.0j,
    include_caustic_corrections: bool = True,
    turning_samples_per_layer: int = 81,
    caustic_samples_per_layer: int = 161,
) -> GamaTurningField:
    """Sum the direct-one-turn, coherent GAMARAY ray field at one receiver.

    Regular turning roots use ``FOUND`` spreading, local same-layer pairs use
    the ``RAYCALC jcaus=2`` uniform Airy expression, and an absent local pair
    on a caustic's shadow side contributes the geometry-derived ``jcaus=1``
    term.  Paired roots are removed from the regular sum before accumulation,
    matching native ``sonify`` replacement rather than double counting them.

    ``include_caustic_corrections`` retains the standalone diagnostic's Airy
    and shadow extensions.  The compatibility integration configuration fixes
    ``IICAUS=0``; its finite-bottom controller therefore passes ``False`` and
    sums regular roots instead.

    This intentionally models only direct single-turn paths in a
    piecewise-linear water SVP.  Reflection/scattering, finite-bottom
    interaction, beam displacement, and cross-layer/path-family caustics
    are not inferred by this convenience field.
    """

    values = np.asarray(frequencies, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or np.any(values <= 0.0):
        raise ValueError("GAMA turning field requires positive frequencies")
    if attenuation_exponent < 0.0:
        raise ValueError("GAMA attenuation exponent cannot be negative")
    transfer = complex(transmission)
    if not np.isfinite(transfer.real) or not np.isfinite(transfer.imag):
        raise ValueError("GAMA ray transmission must be finite")

    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    discontinuity_axis = gama_stratified_discontinuity_axis(
        profile_depths, profile_speeds, source_depth, receiver_depth
    )

    def discontinuity_interval(slowness: float) -> int:
        return int(np.searchsorted(
            discontinuity_axis.discontinuity_slownesses,
            float(slowness),
            side="right",
        ))
    rays = list(
        gama_stratified_turning_eigenrays(
            profile_depths,
            profile_speeds,
            source_depth,
            receiver_depth,
            horizontal_range,
            samples_per_layer=turning_samples_per_layer,
        )
    )
    caustics = (
        gama_stratified_turning_caustics(
            profile_depths,
            profile_speeds,
            source_depth,
            receiver_depth,
            samples_per_layer=caustic_samples_per_layer,
        )
        if include_caustic_corrections
        else ()
    )
    response = np.zeros(values.shape, dtype=np.complex128)
    pairs: list[GamaCausticPair] = []
    shadows: list[GamaShadowCoefficients] = []
    uniform_terms: list[GamaTurningUniformTerm] = []
    used_turning_depths: list[float] = []
    range_tolerance = max(1.0e-8, 1.0e-10 * abs(horizontal_range))

    for caustic in caustics:
        offset = horizontal_range - caustic.horizontal_range
        shadow_side = (caustic.is_minimum and offset <= range_tolerance) or (
            not caustic.is_minimum and offset >= -range_tolerance
        )
        if shadow_side:
            coefficients = gama_stratified_shadow_coefficients(
                profile_depths,
                profile_speeds,
                source_depth,
                receiver_depth,
                caustic,
                transmission=transfer,
            )
            shadow_response = gama_shadow_response_from_coefficients(
                values,
                coefficients,
                attenuation_exponent=attenuation_exponent,
            )
            response += shadow_response
            shadows.append(coefficients)
            uniform_terms.append(
                GamaTurningUniformTerm(
                    response=np.asarray(shadow_response, dtype=np.complex128),
                    travel_time=float(caustic.travel_time),
                    slowness=1.0 / float(np.interp(
                        caustic.turning_depth, profile_depths, profile_speeds
                    )),
                    discontinuity_interval=discontinuity_interval(
                        1.0 / float(np.interp(
                            caustic.turning_depth, profile_depths, profile_speeds
                        ))
                    ),
                )
            )
            continue
        try:
            pair = gama_stratified_caustic_pair(
                profile_depths,
                profile_speeds,
                source_depth,
                receiver_depth,
                horizontal_range,
                caustic,
            )
        except ValueError as error:
            if "outside this local same-layer branch" not in str(error):
                raise
            continue
        pair_response = gama_caustic_pair_response(
            values,
            pair.first_ray,
            pair.second_ray,
            pair.first_spreading,
            pair.second_spreading,
            first_attenuation_exponent=attenuation_exponent,
            second_attenuation_exponent=attenuation_exponent,
            first_transmission=transfer,
            second_transmission=transfer,
        )
        response += pair_response
        pairs.append(pair)
        uniform_terms.append(
            GamaTurningUniformTerm(
                response=np.asarray(pair_response, dtype=np.complex128),
                travel_time=float(pair.caustic.travel_time),
                slowness=1.0 / float(np.interp(
                    pair.caustic.turning_depth, profile_depths, profile_speeds
                )),
                discontinuity_interval=discontinuity_interval(
                    1.0 / float(np.interp(
                        pair.caustic.turning_depth, profile_depths, profile_speeds
                    ))
                ),
            )
        )
        used_turning_depths.extend(
            [
                float(pair.first_ray.turning_depth),
                float(pair.second_ray.turning_depth),
            ]
        )

    regular_rays = tuple(
        ray
        for ray in rays
        if ray.turning_depth is not None
        and not any(
            np.isclose(
                ray.turning_depth,
                turning_depth,
                rtol=0.0,
                atol=1.0e-7
                * max(1.0, float(profile_depths[-1] - profile_depths[0])),
            )
            for turning_depth in used_turning_depths
        )
    )
    regular_terms: list[GamaTurningRegularTerm] = []
    for ray in regular_rays:
        spreading = gama_stratified_ray_spreading(
            profile_depths, profile_speeds, source_depth, receiver_depth, ray
        )
        term_response = gama_regular_ray_response(
            values,
            ray,
            spreading,
            attenuation_exponent=attenuation_exponent,
            transmission=transfer,
        )
        response += term_response
        regular_terms.append(
            GamaTurningRegularTerm(
                ray=ray,
                spreading=spreading,
                transmission=np.full(
                    values.shape, transfer, dtype=np.complex128
                ),
                response=np.asarray(term_response, dtype=np.complex128),
            )
        )
    return GamaTurningField(
        response=np.asarray(response, dtype=np.complex128),
        regular_rays=regular_rays,
        caustic_pairs=tuple(pairs),
        shadow_coefficients=tuple(shadows),
        regular_terms=tuple(regular_terms),
        uniform_terms=tuple(uniform_terms),
    )


def gama_stratified_shadow_coefficients(
    depths: npt.ArrayLike,
    speeds: npt.ArrayLike,
    source_depth: float,
    receiver_depth: float,
    caustic: GamaCaustic,
    *,
    transmission: complex = 1.0 + 0.0j,
    slowness_step_fraction: float = 1.0e-3,
) -> GamaShadowCoefficients:
    """Derive native GAMA Airy shadow coefficients from a turning caustic.

    This translates the geometry-dependent part of ``shadow.f`` for the
    direct one-turn caustics returned by
    :func:`gama_stratified_turning_caustics`.  It evaluates ``d2r/da2`` by a
    centered, same-SVP-layer slowness difference, then applies native
    ``xfac``, ``s1f`` and ``s2f`` equations.  ``transmission`` is the
    already-combined, frequency-independent reflection/conversion factor:
    its magnitude enters the two Airy amplitudes and its phase is retained
    as ``phase_offset`` for :func:`gama_shadow_response_from_coefficients`.

    Frequency-dependent scattering and attenuation remain explicit response
    inputs, just as they are separate factors in GAMARAY's ``RAYCALC``.
    """

    profile_depths, profile_speeds = _gama_validate_stratified_profile(
        depths, speeds
    )
    if not 0.0 < slowness_step_fraction <= 0.05:
        raise ValueError("GAMA shadow slowness step fraction must lie in (0, .05]")
    transfer = complex(transmission)
    if not np.isfinite(transfer.real) or not np.isfinite(transfer.imag):
        raise ValueError("GAMA shadow transmission must be finite")
    water_top = float(profile_depths[0])
    water_bottom = float(profile_depths[-1])
    if not water_top <= source_depth <= water_bottom:
        raise ValueError("GAMA source depth lies outside the SVP")
    if not water_top <= receiver_depth <= water_bottom:
        raise ValueError("GAMA receiver depth lies outside the SVP")
    if not water_top < caustic.turning_depth < water_bottom:
        raise ValueError("GAMA shadow caustic must have an interior turning depth")

    layer = int(np.searchsorted(profile_depths, caustic.turning_depth, side="right")) - 1
    if layer < 0 or layer >= profile_depths.size - 1:
        raise ValueError("GAMA shadow caustic does not lie in an SVP layer")
    depth_lower = float(profile_depths[layer])
    depth_upper = float(profile_depths[layer + 1])
    speed_lower = float(profile_speeds[layer])
    speed_upper = float(profile_speeds[layer + 1])
    speed_gradient = (speed_upper - speed_lower) / (depth_upper - depth_lower)
    if np.isclose(speed_gradient, 0.0, rtol=0.0, atol=1.0e-14):
        raise ValueError("GAMA shadow caustic cannot lie in a constant-speed layer")

    turn_speed = float(
        np.interp(caustic.turning_depth, profile_depths, profile_speeds)
    )
    slowness = 1.0 / turn_speed
    slowness_margin = min(
        abs(slowness - 1.0 / speed_lower),
        abs(slowness - 1.0 / speed_upper),
    )
    if not np.isfinite(slowness_margin) or slowness_margin <= 0.0:
        raise ValueError("GAMA shadow caustic is too close to an SVP-layer edge")
    slowness_step = slowness_margin * slowness_step_fraction
    before_boundaries, after_boundaries = _gama_caustic_reflection_path(
        caustic, water_bottom, source_depth
    )

    def range_at(candidate_slowness: float) -> float:
        candidate_speed = 1.0 / candidate_slowness
        candidate_depth = depth_lower + (candidate_speed - speed_lower) / speed_gradient
        candidate = _gama_turning_path_candidate(
            profile_depths,
            profile_speeds,
            source_depth,
            receiver_depth,
            float(candidate_depth),
            boundaries=before_boundaries,
            post_boundaries=after_boundaries,
            image_depth=caustic.image_depth,
            surface_bounces=caustic.surface_bounces,
            bottom_bounces=caustic.bottom_bounces,
        )
        if candidate is None:
            raise ValueError("GAMA shadow perturbation does not produce a valid ray")
        return candidate[1]

    center_range = range_at(slowness)
    if not np.isclose(
        center_range,
        caustic.horizontal_range,
        rtol=1.0e-6,
        atol=1.0e-5,
    ):
        raise ValueError("GAMA shadow caustic does not match the supplied SVP")
    range_curvature = (
        range_at(slowness + slowness_step)
        - 2.0 * center_range
        + range_at(slowness - slowness_step)
    ) / slowness_step**2
    if not np.isfinite(range_curvature) or np.isclose(
        range_curvature, 0.0, rtol=0.0, atol=1.0e-12
    ):
        raise ValueError("GAMA shadow caustic has zero or invalid range curvature")

    source_speed = float(np.interp(source_depth, profile_depths, profile_speeds))
    receiver_speed = float(np.interp(receiver_depth, profile_depths, profile_speeds))
    source_root = 1.0 - (slowness * source_speed) ** 2
    receiver_root = 1.0 - (slowness * receiver_speed) ** 2
    if source_root <= 0.0 or receiver_root <= 0.0 or center_range == 0.0:
        raise ValueError("GAMA shadow caustic has invalid endpoint geometry")
    spreading = np.sqrt(
        slowness * source_speed * receiver_speed
        / (np.sqrt(source_root * receiver_root) * abs(center_range))
    )
    inverse_cubic = abs(range_curvature / 2.0) ** (-1.0 / 3.0)
    orientation = float(np.copysign(1.0, range_curvature))
    transmission_magnitude = abs(transfer)
    first_coefficient = (
        np.sqrt(2.0 * np.pi)
        * inverse_cubic
        * spreading
        * transmission_magnitude
    )
    gg2 = (
        source_root + receiver_root - source_root * receiver_root
    ) / (source_root * receiver_root * slowness)
    derivative_coefficient = (
        0.5
        * orientation
        * np.sqrt(2.0 * np.pi)
        * gg2
        * inverse_cubic**2
        * spreading
        * transmission_magnitude
    )
    return GamaShadowCoefficients(
        caustic=caustic,
        range_curvature=float(range_curvature),
        xairy_factor=float(orientation * inverse_cubic),
        first_coefficient=float(first_coefficient),
        derivative_coefficient=float(derivative_coefficient),
        phase_offset=float(np.angle(transfer)),
    )


def gama_shadow_response_from_coefficients(
    frequencies: npt.ArrayLike,
    coefficients: GamaShadowCoefficients,
    *,
    attenuation_exponent: float = 0.0,
    transmission: complex | npt.ArrayLike = 1.0 + 0.0j,
) -> npt.NDArray[np.complex128]:
    """Evaluate a geometry-derived GAMA shadow response.

    ``coefficients`` retain any scalar transfer used while deriving their
    geometry.  ``transmission`` is an optional additional scalar or
    frequency-shaped factor, used by mixed reflected paths whose OASR
    boundary transfer varies across the requested frequencies.
    """

    values = np.asarray(frequencies, dtype=np.float64)
    transfer = np.asarray(transmission, dtype=np.complex128)
    if transfer.ndim > 1 or (transfer.ndim == 1 and transfer.shape != values.shape):
        raise ValueError("GAMA shadow transmission must be scalar or match frequencies")
    if np.any(~np.isfinite(transfer.real)) or np.any(~np.isfinite(transfer.imag)):
        raise ValueError("GAMA shadow transmission must be finite")
    response = gama_shadow_ray_response(
        values,
        xairy_factor=coefficients.xairy_factor,
        first_coefficient=coefficients.first_coefficient,
        derivative_coefficient=coefficients.derivative_coefficient,
        travel_time=coefficients.caustic.travel_time,
        attenuation_exponent=attenuation_exponent,
        phase_offset=coefficients.phase_offset,
    )
    return np.asarray(response * transfer, dtype=np.complex128)



@dataclass
class GamaEnvironment:
    options: GamaOptions
    frequencies: npt.NDArray[np.float64]
    time_delay: float
    minimum_mode: int
    maximum_modes: int
    mode_cutoff: int
    profile_type: int
    sectors: list[GamaSector]
    source_depth: float
    receiver_depths: npt.NDArray[np.float64]
    receiver_ranges: npt.NDArray[np.float64]
    vertical_tilt: float
    horizontal_tilt: float
    eof_coefficients: npt.NDArray[np.float64]
    eof_basis: EofBasis | None = None
    # GAMARAY's production driver enters PATHFIL/RAYS/RAYCALC; it does not
    # dispatch to the lightweight modal approximation.  Retain ``modal`` as
    # an explicit diagnostic kernel, but make newly constructed environments
    # source-compatible by default.
    propagation_kernel: str = "finite_bottom_ray"
    ray_maximum_bounces: int = 40
    ray_cross_path_pairing: bool = True
    ray_reflection_subdivisions: int = 1
    ray_cutoff_db: float = 60.0
    ray_time_window: float | None = None
    # The compatibility integration configuration fixes ``IIBD=0``. Keep
    # finite-bottom fields in that default regime; callers can explicitly
    # opt into DELTA beam-displacement physics.
    ray_include_beam_displacement: bool = False
    # The compatibility integration configuration fixes ``IICAUS=0``.
    # Airy/shadow terms remain available for controlled native diagnostics,
    # but must be explicit rather than silently changing the legacy field.
    ray_include_caustic_corrections: bool = False
    # The standard compatibility configuration assigns the `a` (all-path) type, which
    # includes refracting water-column roots alongside PATHFIL/SETBP paths.
    # The finite-bottom default therefore keeps this enabled; callers can
    # still isolate the bottom-contact ledger for controlled diagnostics.
    ray_include_refracting_water_paths: bool = True
    ray_reflection_boundaries: tuple[str, ...] = ()
    ray_turn_boundary_index: int = 0
    ray_surface_scattering: GamaBoundaryScattering | None = None
    ray_bottom_scattering: GamaBoundaryScattering | None = None

    def with_eof_basis(
        self, basis: EofBasis, amplitudes: npt.ArrayLike | None = None
    ) -> "GamaEnvironment":
        updated = deepcopy(self)
        values = (
            basis.starting_amplitudes
            if amplitudes is None
            else np.asarray(amplitudes, dtype=np.float64)
        )
        if values.shape != (basis.mode_count,):
            raise ValueError("GAMA EOF amplitude count does not match the basis")
        updated.eof_basis = basis
        updated.eof_coefficients = values.copy()
        updated._apply_eof()
        return updated

    def _assign_physical(
        self,
        physical: int,
        layer_index: int,
        sector_index: int,
        value: float,
    ) -> None:
        sector_number = 0 if sector_index == 0 else sector_index - 1
        if not 0 <= sector_number < len(self.sectors):
            raise IndexError("GAMA sector index is outside the model")
        sector = self.sectors[sector_number]
        layer = layer_index - 1
        if physical == 1:
            sector.water_depth = value
            sector.water_depths[-1] = value
        elif physical == 2:
            sector.water_speeds[layer] = value
        elif physical == 3:
            sector.sediment_speeds[layer] = value
        elif physical == 4:
            # The compatibility GAMARAY layout stores type-1 finite-bottom loss controls in
            # ``R_BETA`` by *material*, not by the duplicated top/bottom SVP
            # nodes used to represent its one PWL sediment layer.  Thus the
            # first control applies to both sediment nodes and the second is
            # the substrate P loss.  Treating ``layer=2`` as the second
            # sediment node leaves the substrate at the legacy template
            # value and changes RTC_MULTI near its critical point.
            if self.profile_type == 1:
                if layer_index == 1:
                    sector.attenuation[: sector.sediment_speeds.size] = value
                elif layer_index == 2:
                    sector.attenuation[-2] = value
                else:
                    raise IndexError("GAMA type-1 attenuation material is outside the model")
            else:
                sector.attenuation[layer] = value
        elif physical == 6:
            sector.sediment_densities[layer] = value
        elif physical == 8:
            self.source_depth = value
        elif physical == 9:
            self.receiver_ranges += value - self.receiver_ranges[0]
        elif physical == 12:
            sector.bottom_compressional_speed = value
        elif physical == 13:
            sector.bottom_shear_speed = value
        elif physical == 14:
            sector.bottom_density = value
        elif physical == 15:
            self.receiver_depths += value - self.receiver_depths[0]
        elif physical == 16:
            sector.water_depths[layer] = value
        elif physical == 17:
            sector.sediment_thickness = value
            if sector.sediment_depths.size:
                sector.sediment_depths[-1] = value
        elif physical == 18:
            sector.sediment_depths[layer] = value
        elif physical == 19:
            self.vertical_tilt = value
        elif physical == 20:
            self.time_delay = value
        elif physical == 21:
            self.horizontal_tilt = value
        elif physical == 22:
            sector.gradient_g[layer] = value
        elif physical == 23:
            sector.curvature_beta[layer] = value
        elif physical == 24:
            if self.receiver_ranges.size > 1:
                self.receiver_ranges = (
                    self.receiver_ranges[0]
                    + value * np.arange(self.receiver_ranges.size)
                )
        else:
            raise ValueError(f"unsupported GAMA physical parameter {physical}")

    def _apply_eof(self) -> None:
        if self.eof_basis is None:
            return
        generated = self.eof_basis.evaluate(self.eof_coefficients)
        for target, value in zip(self.eof_basis.targets, generated):
            self._assign_physical(
                target.physical_index,
                target.layer_index,
                target.third_index or 1,
                float(value),
            )

    def with_parameters(
        self, space: ParameterSpace, values: Sequence[float]
    ) -> "GamaEnvironment":
        if len(values) != len(space.parameters):
            raise ValueError("parameter vector has the wrong length")
        updated = deepcopy(self)
        for spec, raw_value in zip(space.parameters, values):
            if spec.physical_index == 11:
                coefficient = spec.layer_index - 1
                if not 0 <= coefficient < updated.eof_coefficients.size:
                    raise IndexError("GAMA EOF coefficient is outside the model")
                updated.eof_coefficients[coefficient] = float(raw_value)
            else:
                updated._assign_physical(
                    spec.physical_index,
                    spec.layer_index,
                    spec.third_index or 1,
                    float(raw_value),
                )
        updated._apply_eof()
        return updated

    def validate_legacy_constraints(self) -> None:
        """Apply GAMARAY's pre-forward ``p`` and ``z`` candidate filters."""

        # ``gama/forwinit.f`` fixes ``NSCTOR=1`` before running these
        # filters and before ``saga_getsvp`` materializes the ray profile.
        # Later records are accepted by the reader but do not take part in
        # the executable GAMARAY candidate check.
        active_sectors = self.sectors[:1]
        if self.options.positive_gradients_only:
            for sector in active_sectors:
                if sector.sediment_thickness == 0.0:
                    continue
                if (
                    sector.sediment_densities.size
                    and sector.sediment_densities[0] > sector.bottom_density
                ):
                    raise ForwardModelRejected(
                        "GAMA rejected model: sediment density exceeds "
                        "bottom density"
                    )
                if np.any(np.diff(sector.sediment_speeds) < 0.0):
                    raise ForwardModelRejected(
                        "GAMA rejected model: sediment sound speed has a "
                        "negative gradient"
                    )
                if (
                    sector.sediment_speeds.size
                    and sector.sediment_speeds[-1]
                    > sector.bottom_compressional_speed
                ):
                    raise ForwardModelRejected(
                        "GAMA rejected model: terminal sediment sound speed "
                        "exceeds bottom sound speed"
                    )
        if self.options.bottom_speed_constraint:
            if any(
                sector.bottom_compressional_speed < 1530.0
                for sector in active_sectors
            ):
                raise ForwardModelRejected(
                    "GAMA rejected model: bottom sound speed is below "
                    "1530 m/s"
                )

    def caustic_events(
        self,
        *,
        receiver_depth: float | None = None,
        maximum_bounces: int | None = None,
        frequency: float | None = None,
    ) -> tuple[GamaGlobalCausticEvent, ...]:
        """Discover this native environment's ordered one-sector RAYS events.

        This small environment facade keeps agent and YAML callers on the
        parsed model object.  It has the same single-sector and field-kernel
        scope as :func:`gama_environment_caustic_events`.
        """

        return gama_environment_caustic_events(
            self,
            receiver_depth=receiver_depth,
            maximum_bounces=maximum_bounces,
            frequency=frequency,
        )

    def _sector_as_snap(
        self,
        sector: GamaSector,
        frequency: float,
    ) -> SnapEnvironment:
        if sector.sediment_thickness > 0.0:
            sediment_density = float(sector.sediment_densities[0])
            sediment_loss = float(
                np.mean(
                    np.abs(
                        sector.attenuation[
                            : sector.sediment_speeds.size
                        ]
                    )
                )
            )
            sediment_depths = sector.sediment_depths.copy()
            sediment_speeds = sector.sediment_speeds.copy()
            sediment_densities = sector.sediment_densities.copy()
            sediment_attenuations = np.abs(
                sector.attenuation[: sector.sediment_speeds.size]
            )
        else:
            sediment_density = sector.bottom_density
            sediment_loss = 0.0
            sediment_depths = np.asarray([0.0, 1.0], dtype=np.float64)
            sediment_speeds = np.asarray(
                [
                    sector.bottom_compressional_speed,
                    sector.bottom_compressional_speed,
                ],
                dtype=np.float64,
            )
            sediment_densities = np.asarray(
                [sector.bottom_density, sector.bottom_density],
                dtype=np.float64,
            )
            sediment_attenuations = np.zeros(2, dtype=np.float64)
        return SnapEnvironment(
            options=SnapOptions(source=""),
            frequencies=np.asarray([frequency], dtype=np.float64),
            maximum_modes=self.maximum_modes,
            water_depth=sector.water_depth,
            roughness=np.zeros(2, dtype=np.float64),
            attenuation=np.asarray(
                [
                    1.0e-30,
                    sediment_loss,
                    abs(sector.attenuation[-2]),
                    abs(sector.attenuation[-1]),
                ],
                dtype=np.float64,
            ),
            water_heights=sector.water_depths.copy(),
            water_speeds=sector.water_speeds.copy(),
            sediment_thickness=sector.sediment_thickness,
            sediment_density=sediment_density,
            sediment_heights=sediment_depths,
            sediment_speeds=sediment_speeds,
            sediment_profile_densities=sediment_densities,
            sediment_profile_attenuations=sediment_attenuations,
            bottom_density=sector.bottom_density,
            bottom_compressional_speed=sector.bottom_compressional_speed,
            # GAMA's scalar branch has the same smooth half-space input
            # convention as SNAP.  SNAP keeps the compressional real modes
            # and applies the P--SV reflection-conversion loss to their
            # attenuation, which is the appropriate scalar approximation
            # until GAMA's native eigenray solver is available.
            bottom_shear_speed=sector.bottom_shear_speed,
            source_depths=np.asarray([self.source_depth], dtype=np.float64),
            receiver_depths=self.receiver_depths.copy(),
            receiver_ranges=self.receiver_ranges.copy(),
            array_tilt=0.0,
            receiver_range_offsets=np.zeros(
                self.receiver_depths.size, dtype=np.float64
            ),
            receiver_time_offsets=np.zeros(
                self.receiver_depths.size, dtype=np.float64
            ),
            array_x=np.zeros(self.receiver_depths.size, dtype=np.float64),
            array_y=np.zeros(self.receiver_depths.size, dtype=np.float64),
            array_shape=np.zeros(5, dtype=np.float64),
            multiple_geometry=np.zeros(0, dtype=np.float64),
            grain_size=None,
            source_factors=np.zeros(1, dtype=np.float64),
            source_spectrum=np.zeros((0, 0), dtype=np.complex128),
            time_delay=self.time_delay,
            error_variance=None,
            eof_coefficients=np.zeros(0, dtype=np.float64),
        )

    def as_snap(self, frequency: float) -> SnapEnvironment:
        if len(self.sectors) != 1:
            raise ValueError("single-sector SNAP conversion requires one sector")
        return self._sector_as_snap(self.sectors[0], frequency)

    def as_snaprd(self, frequency: float) -> SnapRdEnvironment:
        """Convert fluid GAMA sectors to the adiabatic solver."""

        sectors: list[SnapRdSector] = []
        for sector in self.sectors:
            snap = self._sector_as_snap(sector, frequency)
            sectors.append(
                SnapRdSector(
                    length=sector.length,
                    water_depth=snap.water_depth,
                    roughness=snap.roughness,
                    attenuation=snap.attenuation,
                    water_heights=snap.water_heights,
                    water_speeds=snap.water_speeds,
                    sediment_thickness=snap.sediment_thickness,
                    sediment_density=snap.sediment_density,
                    sediment_heights=snap.sediment_heights,
                    sediment_speeds=snap.sediment_speeds,
                    sediment_profile_densities=(
                        None
                        if snap.sediment_profile_densities is None
                        else snap.sediment_profile_densities.copy()
                    ),
                    sediment_profile_attenuations=(
                        None
                        if snap.sediment_profile_attenuations is None
                        else snap.sediment_profile_attenuations.copy()
                    ),
                    bottom_density=snap.bottom_density,
                    bottom_compressional_speed=(
                        snap.bottom_compressional_speed
                    ),
                    bottom_shear_speed=snap.bottom_shear_speed,
                )
            )
        receiver_count = self.receiver_depths.size
        return SnapRdEnvironment(
            options=SnapOptions(source=""),
            frequencies=np.asarray([frequency], dtype=np.float64),
            maximum_modes=self.maximum_modes,
            sectors=sectors,
            source_depth=self.source_depth,
            receiver_depths=self.receiver_depths.copy(),
            receiver_ranges=self.receiver_ranges.copy(),
            array_tilt=0.0,
            array_x=np.zeros(receiver_count, dtype=np.float64),
            array_y=np.zeros(receiver_count, dtype=np.float64),
            array_shape=np.zeros(5, dtype=np.float64),
            eof_coefficients=np.zeros(0, dtype=np.float64),
        )


@dataclass(frozen=True)
class ParsedGama:
    environment: GamaEnvironment
    next_record: int


def _record(
    records: Sequence[str], cursor: int, label: str, minimum: int = 1
) -> tuple[list[float], int]:
    if cursor >= len(records):
        raise LegacyInputError(f"GAMA input ended before {label}")
    values = numeric_fields(records[cursor])
    if len(values) < minimum:
        raise LegacyInputError(f"GAMA {label} requires {minimum} values")
    return values, cursor + 1


def _consume(
    records: Sequence[str], cursor: int, count: int, label: str
) -> tuple[npt.NDArray[np.float64], int]:
    values: list[float] = []
    while len(values) < count:
        record, cursor = _record(records, cursor, label)
        values.extend(record)
    return np.asarray(values[:count], dtype=np.float64), cursor


def parse_gama_records(
    records: Sequence[str], common_options: LegacyOptions
) -> ParsedGama:
    if not records:
        raise LegacyInputError("GAMA model section is empty")
    options = parse_gama_options(records[0])
    cursor = 1
    values, cursor = _record(records, cursor, "frequency count")
    signed_frequency_count = int(values[0])
    time_delay = values[1] if len(values) > 1 else 0.0
    if signed_frequency_count > 0:
        frequencies, cursor = _consume(
            records, cursor, signed_frequency_count, "frequencies"
        )
    else:
        values, cursor = _record(records, cursor, "frequency band", 3)
        step, minimum, maximum = values[:3]
        first = max(1, int(np.floor(minimum / step + 0.5))) + 1
        last = int(np.floor(maximum / step + 0.5)) + 1
        minimum = (first - 1) * step
        frequencies = minimum + np.arange(last - first + 1) * step

    values, cursor = _record(records, cursor, "sector controls", 2)
    sector_count, profile_type = map(int, values[:2])
    values, cursor = _record(records, cursor, "mode controls", 3)
    minimum_mode, requested_maximum, mode_cutoff = map(int, values[:3])
    maximum_modes = requested_maximum if requested_maximum > 0 else 500
    sectors: list[GamaSector] = []
    previous_end = 0.0
    for _ in range(sector_count):
        values, cursor = _record(records, cursor, "sector header", 4)
        water_depth = values[0]
        sector_end = values[3] * 1000.0
        length = sector_end - previous_end
        previous_end = sector_end
        water_depths: list[float] = []
        water_speeds: list[float] = []
        while True:
            values, cursor = _record(records, cursor, "water profile", 2)
            water_depths.append(values[0])
            water_speeds.append(values[1])
            if values[0] == water_depth:
                break
        values, cursor = _record(records, cursor, "sediment header")
        sediment_thickness = values[0]
        if profile_type == 1:
            if len(values) < 3:
                raise LegacyInputError(
                    "GAMA type-1 sediment header requires density and loss"
                )
            header_density, header_loss = values[1:3]
        else:
            header_density, header_loss = 1.5, 0.0
        sediment_depths: list[float] = []
        sediment_speeds: list[float] = []
        sediment_densities: list[float] = []
        sediment_losses: list[float] = []
        gradient_g: list[float] = []
        curvature_beta: list[float] = []
        if sediment_thickness > 0.0:
            while True:
                required = 6 if profile_type == 2 else 4 if profile_type == 10 else 2
                values, cursor = _record(
                    records, cursor, "sediment profile", required
                )
                sediment_depths.append(values[0])
                sediment_speeds.append(values[1])
                if profile_type == 2:
                    gradient_g.append(values[2])
                    sediment_densities.append(values[3])
                    sediment_losses.append(values[4])
                    curvature_beta.append(values[5])
                elif profile_type == 10:
                    sediment_densities.append(values[2])
                    sediment_losses.append(values[3])
                    gradient_g.append(0.0)
                    curvature_beta.append(0.0)
                else:
                    sediment_densities.append(header_density)
                    sediment_losses.append(header_loss)
                    gradient_g.append(0.0)
                    curvature_beta.append(0.0)
                if values[0] == sediment_thickness:
                    break
        values, cursor = _record(records, cursor, "bottom P properties", 3)
        bottom_density, bottom_loss, bottom_speed = values[:3]
        values, cursor = _record(records, cursor, "bottom S properties", 2)
        shear_loss, shear_speed = values[:2]
        attenuation = np.asarray(
            sediment_losses + [bottom_loss, shear_loss], dtype=np.float64
        )
        sectors.append(
            GamaSector(
                length=length,
                water_depth=water_depth,
                water_depths=np.asarray(water_depths, dtype=np.float64),
                water_speeds=np.asarray(water_speeds, dtype=np.float64),
                sediment_thickness=sediment_thickness,
                sediment_depths=np.asarray(
                    sediment_depths, dtype=np.float64
                ),
                sediment_speeds=np.asarray(
                    sediment_speeds, dtype=np.float64
                ),
                sediment_densities=np.asarray(
                    sediment_densities, dtype=np.float64
                ),
                attenuation=attenuation,
                gradient_g=np.asarray(gradient_g, dtype=np.float64),
                curvature_beta=np.asarray(
                    curvature_beta, dtype=np.float64
                ),
                bottom_density=bottom_density,
                bottom_compressional_speed=bottom_speed,
                bottom_shear_speed=shear_speed,
            )
        )

    values, cursor = _record(records, cursor, "source depth")
    source_depth = values[0]
    values, cursor = _record(records, cursor, "receiver geometry", 3)
    first_depth, last_depth, signed_depth_count = values[:3]
    depth_count = abs(int(signed_depth_count))
    if signed_depth_count == 0:
        raise LegacyInputError("GAMA receiver-depth count cannot be zero")
    if signed_depth_count > 0:
        receiver_depths = np.linspace(first_depth, last_depth, depth_count)
    else:
        receiver_depths, cursor = _consume(
            records, cursor, depth_count, "individual receiver depths"
        )
    declared_tilt = values[3] if len(values) > 3 else 0.0
    values, cursor = _record(records, cursor, "range count")
    range_count = int(values[0])
    if range_count > 0:
        receiver_ranges, cursor = _consume(
            records, cursor, range_count, "ranges"
        )
    else:
        range_count = abs(range_count)
        values, cursor = _record(records, cursor, "range limits", 2)
        receiver_ranges = np.linspace(values[0], values[1], range_count)

    environment = GamaEnvironment(
        options=options,
        frequencies=frequencies,
        time_delay=time_delay,
        minimum_mode=minimum_mode,
        maximum_modes=maximum_modes,
        mode_cutoff=mode_cutoff,
        profile_type=profile_type,
        sectors=sectors,
        source_depth=source_depth,
        receiver_depths=receiver_depths,
        receiver_ranges=receiver_ranges,
        vertical_tilt=declared_tilt if options.vertical_tilt else 0.0,
        horizontal_tilt=declared_tilt if options.horizontal_tilt else 0.0,
        eof_coefficients=np.zeros(0, dtype=np.float64),
        # The compatibility driver hard-codes its GAMARAY option records and
        # then calls PATHFIL/RAYS.  There is no legacy input switch selecting
        # the Python modal approximation.
        propagation_kernel="finite_bottom_ray",
        ray_maximum_bounces=40,
    )
    del common_options
    return ParsedGama(environment=environment, next_record=cursor)


def gama_vertical_array_geometry(
    environment: GamaEnvironment,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Return receiver depths and ranges for GAMA's vertical-tilt option.

    The legacy geometry treats ``vertical_tilt`` as the total horizontal
    displacement between the first and last receiver. It shortens the
    vertical component of each inter-element spacing so that the physical
    array spacing remains unchanged.
    """

    receiver_depths = environment.receiver_depths.astype(
        np.float64, copy=True
    )
    receiver_ranges = np.broadcast_to(
        environment.receiver_ranges,
        (
            receiver_depths.size,
            environment.receiver_ranges.size,
        ),
    ).astype(np.float64, copy=True)
    if (
        not environment.options.vertical_tilt
        or receiver_depths.size <= 1
        or environment.vertical_tilt == 0.0
    ):
        return receiver_depths, receiver_ranges

    depth_step = (
        receiver_depths[-1] - receiver_depths[0]
    ) / (receiver_depths.size - 1)
    range_step = environment.vertical_tilt / (
        receiver_depths.size - 1
    )
    vertical_step_squared = depth_step * depth_step - range_step * range_step
    tolerance = np.finfo(np.float64).eps * max(
        depth_step * depth_step,
        range_step * range_step,
        1.0,
    )
    if vertical_step_squared < -tolerance:
        raise ValueError(
            "GAMA vertical tilt exceeds the receiver-array span"
        )
    vertical_step = np.sqrt(max(0.0, vertical_step_squared))
    receiver_index = np.arange(receiver_depths.size, dtype=np.float64)
    receiver_depths = receiver_depths[0] + vertical_step * receiver_index
    receiver_ranges += range_step * receiver_index[:, None]
    return receiver_depths, receiver_ranges


def gama_horizontal_array_geometry(
    environment: GamaEnvironment,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return GAMARAY's receiver coordinates for a horizontal tilted array.

    ``gamainit.f``/``forwinit.f`` turn the input range list into one receiver
    per range when option ``T`` is active. The total tilt is divided between
    those elements and the along-range increment is shortened so each adjacent
    receiver separation retains its original magnitude. For a nonzero total
    tilt, ``RAYS`` then rebuilds its geometry separately for every resulting
    coordinate; a zero-total-tilt record is geometrically identical to the
    supplied array.
    """

    if not environment.options.horizontal_tilt:
        raise ValueError("GAMA horizontal-array geometry requires option T")
    if environment.receiver_depths.size != 1:
        raise ValueError("GAMA horizontal tilt requires one base receiver depth")
    ranges = np.asarray(environment.receiver_ranges, dtype=np.float64)
    if ranges.size == 0:
        raise ValueError("GAMA horizontal tilt requires a receiver range")
    if ranges.size == 1:
        # ``saga_getdat2.f`` divides the total tilt by ``nrangx - 1`` and
        # therefore has no meaningful one-element tilted geometry. Treat the
        # singleton as its continuous, zero-increment limit: retain the sole
        # physical receiver rather than manufacturing a displacement or
        # failing unrelated reduced-field workflows that inherit option ``T``.
        return (
            np.asarray(environment.receiver_depths, dtype=np.float64).copy(),
            ranges.copy(),
        )
    original_step = float(ranges[1] - ranges[0])
    if not np.allclose(
        np.diff(ranges), original_step, rtol=1.0e-10, atol=1.0e-12):
        raise ValueError("GAMA horizontal tilt requires uniformly spaced ranges")
    depth_step = float(environment.horizontal_tilt) / (ranges.size - 1)
    range_step_squared = original_step * original_step - depth_step * depth_step
    tolerance = np.finfo(np.float64).eps * max(
        original_step * original_step, depth_step * depth_step, 1.0
    )
    if range_step_squared < -tolerance:
        raise ValueError("GAMA horizontal tilt exceeds the receiver-range step")
    range_step = np.sqrt(max(0.0, range_step_squared))
    indices = np.arange(ranges.size, dtype=np.float64)
    return (
        np.asarray(environment.receiver_depths[0] + depth_step * indices),
        np.asarray(ranges[0] + range_step * indices),
    )


def _gama_horizontal_array_active(environment: GamaEnvironment) -> bool:
    """Whether ``gamainit.f`` expands a legacy ``T`` receiver record.

    GAMARAY only enters the ``T`` branch when the input contains one receiver
    depth.  With multiple depths, ``gamainit.f`` preserves the regular depth
    array and leaves ``T`` inactive; it does not reinterpret the first depth
    as a horizontal array or reject the record.  Keep that controller boundary
    shared by every Python ray entry point.
    """

    return bool(
        environment.options.horizontal_tilt
        and environment.receiver_depths.size == 1
    )


def _gama_modal_horizontal_geometry_active(environment: GamaEnvironment) -> bool:
    """Whether the diagnostic modal path has a source-style `T` grid to expand.

    The native ray controller always reconstructs a horizontal array.  The
    modal branch is explicitly diagnostic, however, and callers commonly
    slice arbitrary ranges or request multiple receiver depths while
    inspecting it.  Only a one-depth, uniformly sampled range grid represents
    the source's `nrangx` horizontal-array record; other modal inputs remain
    direct coordinates rather than being forced through `GEOMTILT`.
    """

    if not _gama_horizontal_array_active(environment):
        return False
    ranges = np.asarray(environment.receiver_ranges, dtype=np.float64)
    return ranges.size <= 2 or bool(
        np.allclose(
            np.diff(ranges),
            float(ranges[1] - ranges[0]),
            rtol=1.0e-10,
            atol=1.0e-12,
        )
    )


def gama_environment_caustic_events(
    environment: GamaEnvironment,
    *,
    receiver_depth: float | None = None,
    maximum_bounces: int | None = None,
    frequency: float | None = None,
) -> tuple[GamaGlobalCausticEvent, ...]:
    """Return the native RAYS stationary-event schedule for one environment.

    The returned list is an *environment-level discovery result*, not a
    synthetic merge supplied by a caller.  It retains every direct and
    ordered refracting-water turn, plus every reachable ``PATHFIL``/``SETBP``
    finite-bottom state.  Thus callers which need to inspect or schedule the
    complete caustic topology can use exactly the same sector materials,
    source/receiver geometry, bounce limit, and optional ``DELTA`` frequency
    as the ray controller.

    It intentionally does not evaluate an acoustic field.  Water and
    finite-bottom stationary branches still use their distinct Airy/shadow
    kernels; this routine supplies their shared, deterministic controller
    order.  One-sector scope mirrors the native finite-bottom ray kernel:
    cross-sector adiabatic hand-off has no single RAYS Snell axis.
    """

    if len(environment.sectors) != 1:
        raise ValueError(
            "GAMA environment caustic schedule requires exactly one water sector"
        )
    if maximum_bounces is None:
        bounce_limit = int(environment.ray_maximum_bounces)
    else:
        bounce_limit = int(maximum_bounces)
    if bounce_limit < 0:
        raise ValueError("GAMA environment caustic schedule needs nonnegative bounces")
    if frequency is not None and (
        not np.isfinite(frequency) or float(frequency) <= 0.0
    ):
        raise ValueError("GAMA environment caustic frequency must be positive")
    if receiver_depth is None:
        if environment.receiver_depths.size == 0:
            raise ValueError("GAMA environment caustic schedule needs a receiver depth")
        selected_receiver_depth = float(
            gama_vertical_array_geometry(environment)[0][0]
        )
    else:
        selected_receiver_depth = float(receiver_depth)

    sector = environment.sectors[0]
    water_depths = sector.water_depths
    water_speeds = sector.water_speeds
    water_bottom = float(water_depths[-1])
    if sector.sediment_thickness > 0.0 and sector.sediment_depths.size < 2:
        raise ValueError("GAMA finite-bottom sector sediment profile needs boundary nodes")
    mismatches = (
        gama_sector_pwl_bottom_mismatch_flags(
            sector, water_density=sector.water_density
        )
        if sector.sediment_thickness > 0.0
        else ()
    )
    traversal_limits = tuple(
        2 for _ in range(sector.sediment_depths.size - 1)
    )
    geometry_frequency = (
        float(frequency)
        if frequency is not None
        else (
            float(environment.frequencies[0])
            if environment.ray_include_beam_displacement
            else None
        )
    )

    # ``PATHFIL`` is the outer loop of original ``RAYS``.  A water-column
    # refracting branch and the finite-bottom SETBP states derived from the
    # same ordered boundary visits must therefore remain adjacent in the
    # schedule.  The previous discovery code constructed all water paths and
    # all bottom paths in separate lists; it preserved each local geometry,
    # but erased the controller order required by ``MAXUP`` and ``SONIFY``.
    events: list[GamaGlobalCausticEvent] = []
    ocean_paths = gama_finite_bottom_ocean_paths(
        water_bottom,
        environment.source_depth,
        selected_receiver_depth,
        bounce_limit,
    )
    for path_index, boundaries in enumerate(ocean_paths):
        # The first PATHFIL path is the unreflected direct branch.  Its
        # one-turn stationary points use the corresponding direct scanner;
        # the ordered scanner intentionally requires at least one reflection
        # boundary and handles every subsequent PATHFIL sequence.
        if not boundaries:
            water_caustics = gama_stratified_turning_caustics(
                water_depths,
                water_speeds,
                environment.source_depth,
                selected_receiver_depth,
            )
        else:
            water_caustics = tuple(
                caustic
                for turn_boundary_index in range(len(boundaries) + 1)
                for caustic in gama_stratified_ordered_turning_caustics(
                    water_depths,
                    water_speeds,
                    environment.source_depth,
                    selected_receiver_depth,
                    reflection_boundaries=boundaries,
                    turn_boundary_index=turn_boundary_index,
                )
            )
        for caustic in water_caustics:
            events.append(
                GamaGlobalCausticEvent(
                    family="water",
                    discontinuity_interval=None,
                    slowness=None,
                    horizontal_range=float(caustic.horizontal_range),
                    travel_time=float(caustic.travel_time),
                    caustic=caustic,
                    controller_path_index=path_index,
                    controller_state_index=-1,
                )
            )
        if sector.sediment_thickness <= 0.0:
            continue
        bottom_contacts = int(
            sum(np.isclose(boundary, water_bottom) for boundary in boundaries)
        )
        for state_index, bottom_path in enumerate(
            gama_bottom_path_states(bottom_contacts, traversal_limits, mismatches)
        ):
            for caustic in gama_sector_finite_bottom_path_caustics(
                sector,
                environment.source_depth,
                selected_receiver_depth,
                boundaries,
                bottom_path,
                frequency=geometry_frequency,
                water_density=sector.water_density,
            ):
                events.append(
                    GamaGlobalCausticEvent(
                        family="finite_bottom",
                        discontinuity_interval=caustic.discontinuity_interval,
                        slowness=caustic.slowness,
                        horizontal_range=float(caustic.horizontal_range),
                        travel_time=float(caustic.travel_time),
                        caustic=caustic,
                        controller_path_index=path_index,
                        controller_state_index=state_index,
                    )
                )
    return tuple(
        sorted(
            events,
            key=lambda event: (
                int(event.controller_path_index),
                int(event.controller_state_index),
                -1
                if event.discontinuity_interval is None
                else int(event.discontinuity_interval),
                event.horizontal_range,
                event.travel_time,
            ),
        )
    )


def gama_hilbert_envelope(
    response: npt.ArrayLike,
    frequencies: npt.ArrayLike,
) -> npt.NDArray[np.complex128]:
    """Apply ``bb_fft_out``'s legacy broadband envelope transform.

    ``response`` is the ordinary GAMA frequency response, with frequency on
    its first axis.  The original routine reconstructs the band-limited time
    signal with a 50-percent raised-cosine taper, removes the mean envelope,
    and transforms that envelope back to the first broadband bins.
    """

    values = np.asarray(response, dtype=np.complex128)
    frequency_values = np.asarray(frequencies, dtype=np.float64)
    if values.ndim < 1 or values.shape[0] != frequency_values.size:
        raise ValueError(
            "GAMA response and frequency dimensions do not agree"
        )
    if frequency_values.size < 4:
        raise ValueError(
            "GAMA Hilbert envelope requires at least four frequencies"
        )
    differences = np.diff(frequency_values)
    frequency_step = float(differences[0])
    if frequency_step <= 0.0 or not np.allclose(
        differences,
        frequency_step,
        rtol=1.0e-10,
        atol=1.0e-12,
    ):
        raise ValueError(
            "GAMA Hilbert envelope requires a positive uniform frequency grid"
        )

    first_bin = max(
        1,
        int(np.floor(frequency_values[0] / frequency_step + 0.5)),
    ) + 1
    last_bin = (
        int(np.floor(frequency_values[-1] / frequency_step + 0.5)) + 1
    )
    exponent = int(np.floor(np.log2(float(last_bin)) + 1.4))
    transform_size = 2 ** (exponent + 1)
    band_count = frequency_values.size
    if first_bin - 1 + band_count > transform_size:
        raise ValueError("GAMA frequency band exceeds its legacy FFT grid")

    taper_count = int(band_count * 0.5)
    if taper_count < 2:
        raise ValueError("GAMA Hilbert taper requires at least four frequencies")
    taper = np.ones(band_count, dtype=np.float64)
    taper_index = np.arange(taper_count, dtype=np.float64)
    edge = 0.5 * (
        1.0
        - np.cos(taper_index * np.pi / float(taper_count - 1))
    )
    taper[:taper_count] = edge
    taper[-taper_count:] = edge[::-1]

    spectrum = np.zeros(
        (transform_size,) + values.shape[1:],
        dtype=np.complex128,
    )
    spectrum[first_bin - 1 : first_bin - 1 + band_count] = (
        2.0
        * values
        * taper.reshape((band_count,) + (1,) * (values.ndim - 1))
    )
    envelope = np.abs(np.fft.fft(spectrum, axis=0)) / transform_size
    envelope -= np.mean(envelope, axis=0, keepdims=True)
    transformed = transform_size * np.fft.ifft(envelope, axis=0)
    return np.asarray(transformed[:band_count], dtype=np.complex128)


def gama_airy(
    argument: npt.ArrayLike,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Evaluate GAMARAY's real ``AIRY`` approximation and derivative.

    The ray solver deliberately uses its 1989 asymptotic/series split at
    ``abs(z) = 4`` rather than a library Airy implementation.  Keeping that
    convention is important at caustic boundaries, where the original code
    joins its shadow and doublet branches with these exact approximations.
    """

    # ``airy.f`` declares every working value as default Fortran REAL.
    # Retain that single-precision arithmetic rather than merely rounding the
    # final answer: the terminating term of the series depends on it.
    values = np.asarray(argument, dtype=np.float32)
    ai = np.empty_like(values)
    derivative = np.empty_like(values)
    large = np.abs(values) > 4.0
    positive = large & (values >= 0.0)
    negative = large & ~positive
    inverse_sqrt_pi = np.float32(1.0 / np.sqrt(np.pi))
    quarter_pi = np.float32(np.pi / 4.0)

    if np.any(negative):
        magnitude = -values[negative]
        root = magnitude**0.25
        zeta = np.float32(0.66667) * magnitude**np.float32(1.5)
        inverse_zeta = np.float32(1.0) / zeta
        phase = zeta + quarter_pi
        ai[negative] = inverse_sqrt_pi / root * (
            np.sin(phase)
            - np.cos(phase) * np.float32(0.069444444444) * inverse_zeta
        )
        derivative[negative] = -inverse_sqrt_pi * root * (
            np.cos(phase)
            + np.sin(phase) * np.float32(-0.097222222222) * inverse_zeta
        )
    if np.any(positive):
        magnitude = values[positive]
        root = magnitude**0.25
        zeta = np.float32(0.66667) * magnitude**np.float32(1.5)
        inverse_zeta = np.float32(1.0) / zeta
        decay = np.exp(-zeta)
        ai[positive] = (
            0.5
            * inverse_sqrt_pi
            * decay
            / root
            * (np.float32(1.0) - np.float32(0.069444444444) * inverse_zeta)
        )
        derivative[positive] = (
            -0.5
            * inverse_sqrt_pi
            * decay
            * root
            * (np.float32(1.0) - np.float32(-0.097222222222) * inverse_zeta)
        )

    small_indices = np.flatnonzero(~large)
    for index in small_indices:
        value = values.flat[index]
        value_squared = value**2
        value_cubed = value**3
        f, fp, delta = np.float32(1.0), np.float32(0.0), np.float32(1.0)
        for order in range(3, 101, 3):
            derivative_delta = delta * value_squared / np.float32(order - 1)
            delta = delta * value_cubed / np.float32(order * (order - 1))
            f += delta
            fp += derivative_delta
            if abs(delta) < 1.0e-6:
                break
        g, gp, delta = value, np.float32(1.0), value
        for order in range(4, 101, 3):
            derivative_delta = delta * value_squared / np.float32(order - 1)
            delta = delta * value_cubed / np.float32(order * (order - 1))
            g += delta
            gp += derivative_delta
            if abs(delta) < 1.0e-6:
                break
        ai.flat[index] = np.float32(0.35502805388782) * f - np.float32(
            0.258819403792807
        ) * g
        derivative.flat[index] = (
            np.float32(0.35502805388782) * fp
            - np.float32(0.258819403792807) * gp
        )
    return ai, derivative


def gama_shadow_amplitude(
    xairy: npt.ArrayLike,
    first_coefficient: npt.ArrayLike,
    derivative_coefficient: npt.ArrayLike,
) -> npt.NDArray[np.complex128]:
    """Return GAMARAY's unphased shadow-zone Airy contribution.

    This is the ``CMPLX(S1*AI,S2*AIP)`` term in ``RAYCALC``; propagation
    phase, spreading loss, and reflection/scattering terms are applied by the
    ray tracer that supplies these coefficients.
    """

    ai, derivative = gama_airy(-np.asarray(xairy, dtype=np.float64))
    return np.asarray(
        np.asarray(first_coefficient, dtype=np.float64) * ai
        + 1j * np.asarray(derivative_coefficient, dtype=np.float64) * derivative,
        dtype=np.complex128,
    )


def gama_isovelocity_eigenrays(
    water_depth: float,
    sound_speed: float,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    *,
    maximum_bounces: int = 2,
) -> tuple[GamaEigenray, ...]:
    """Enumerate image-method eigenrays for a homogeneous fluid waveguide.

    The paths are the range-independent starting point of GAMARAY's more
    general ``RAYS`` search.  Each image is labelled by its surface and bottom
    reflection count so later reflection-loss and caustic stages can attach
    their original path bookkeeping without changing the geometry.
    """

    if water_depth <= 0.0 or sound_speed <= 0.0:
        raise ValueError("GAMA waveguide depth and sound speed must be positive")
    if not 0.0 <= source_depth <= water_depth:
        raise ValueError("GAMA source depth lies outside the water column")
    if not 0.0 <= receiver_depth <= water_depth:
        raise ValueError("GAMA receiver depth lies outside the water column")
    if horizontal_range <= 0.0:
        raise ValueError("GAMA eigenray range must be positive")
    if maximum_bounces < 0:
        raise ValueError("GAMA maximum bounce count cannot be negative")

    rays: list[GamaEigenray] = []
    for image_index in range(-maximum_bounces - 1, maximum_bounces + 2):
        for reflected in (False, True):
            image_depth = 2.0 * image_index * water_depth + (
                -source_depth if reflected else source_depth
            )
            vertical_distance = receiver_depth - image_depth
            path_length = float(np.hypot(horizontal_range, vertical_distance))
            # Count boundary crossings of the unfolded line segment.  This
            # gives GAMARAY-compatible path metadata while keeping the image
            # geometry exact for a homogeneous sector.
            if reflected:
                # ``n=0`` is the surface image ``-zs``; ``n=1`` is
                # the bottom image ``2H-zs``.  Subsequent images alternate
                # between the two boundaries in the unfolded waveguide.
                if image_index >= 1:
                    surface_bounces = image_index - 1
                    bottom_bounces = image_index
                else:
                    surface_bounces = 1 - image_index
                    bottom_bounces = -image_index
            else:
                # Images ``2nH+zs`` have equal counts of surface and bottom
                # reflections, with their order determined by the sign.
                surface_bounces = abs(image_index)
                bottom_bounces = abs(image_index)
            if surface_bounces + bottom_bounces > maximum_bounces:
                continue
            rays.append(
                GamaEigenray(
                    image_depth=image_depth,
                    surface_bounces=surface_bounces,
                    bottom_bounces=bottom_bounces,
                    path_length=path_length,
                    travel_time=path_length / sound_speed,
                    grazing_angle=float(
                        np.arctan2(abs(vertical_distance), horizontal_range)
                    ),
                )
            )
    return tuple(sorted(rays, key=lambda ray: ray.path_length))


def gama_direct_turning_field(
    environment: GamaEnvironment,
) -> npt.NDArray[np.complex128]:
    """Evaluate the native-YAML direct-one-turn GAMA ray kernel.

    This is the environment-level adapter for
    :func:`gama_stratified_turning_field`.  It intentionally accepts one
    range-invariant water sector only: applying a local turning construction
    across sector boundaries would incorrectly claim the adiabatic,
    discontinuity, and mixed-path machinery of native GAMARAY.
    """

    if len(environment.sectors) != 1:
        raise ValueError(
            "GAMA direct-turning ray kernel requires exactly one water sector"
        )
    sector = environment.sectors[0]
    vertical_depths, vertical_ranges = gama_vertical_array_geometry(environment)
    frequency_count = environment.frequencies.size
    depth_count = environment.receiver_depths.size
    range_count = environment.receiver_ranges.size
    result = np.empty(
        (frequency_count, depth_count, range_count), dtype=np.complex128
    )
    receiver_depth_grid = np.broadcast_to(
        vertical_depths[:, None], (depth_count, range_count)
    ).copy()
    if _gama_horizontal_array_active(environment):
        receiver_depth_grid[0], vertical_ranges[0] = gama_horizontal_array_geometry(
            environment
        )
    for depth_index in range(depth_count):
        for range_index in range(range_count):
            field = gama_stratified_turning_field(
                environment.frequencies,
                sector.water_depths,
                sector.water_speeds,
                environment.source_depth,
                float(receiver_depth_grid[depth_index, range_index]),
                float(vertical_ranges[depth_index, range_index]),
            )
            result[:, depth_index, range_index] = field.response
    if environment.time_delay != 0.0:
        result *= np.exp(
            1j * 2.0 * np.pi * environment.frequencies * environment.time_delay
        )[:, None, None]
    return result


def _gama_fluid_reflection_stack(
    sector: GamaSector, *, subdivisions: int = 1
) -> tuple[OasesLayer, ...] | None:
    """Map GAMA's PWL fluid sediment profile to a piecewise-constant OASR stack.

    Each finite profile interval is represented by one or more midpoint
    material layers.  This preserves GAMA's native profile endpoints while
    making the finite-layer reflection calculation explicit and frequency
    dependent; increasing ``subdivisions`` converges the stack toward the
    continuous PWL sediment profile.
    The final half-space retains GAMA's P/S speeds and attenuation values.
    """

    if subdivisions < 1:
        raise ValueError("GAMA reflection subdivisions must be positive")
    if sector.sediment_thickness == 0.0:
        return None
    depths = np.asarray(sector.sediment_depths, dtype=np.float64)
    speeds = np.asarray(sector.sediment_speeds, dtype=np.float64)
    densities = np.asarray(sector.sediment_densities, dtype=np.float64)
    shear_speeds = np.asarray(sector.sediment_shear_speeds, dtype=np.float64)
    shear_attenuations = np.asarray(
        sector.sediment_shear_attenuations, dtype=np.float64
    )
    if (
        depths.size < 2
        or speeds.shape != depths.shape
        or densities.shape != depths.shape
        or np.any(np.diff(depths) <= 0.0)
        or not np.isclose(depths[0], 0.0)
        or not np.isclose(depths[-1], sector.sediment_thickness)
    ):
        raise ValueError(
            "GAMA fluid reflected sediment needs a complete increasing profile"
        )
    if sector.attenuation.size < depths.size + 2:
        raise ValueError("GAMA fluid reflected sediment attenuation profile needs all layer values")
    if shear_speeds.size == 0:
        shear_speeds = np.zeros(depths.shape, dtype=np.float64)
    if shear_attenuations.size == 0:
        shear_attenuations = np.zeros(depths.shape, dtype=np.float64)
    if (
        shear_speeds.shape != depths.shape
        or shear_attenuations.shape != depths.shape
        or np.any(shear_speeds < 0.0)
        or np.any(shear_attenuations < 0.0)
    ):
        raise ValueError(
            "GAMA elastic sediment needs nonnegative P/S values at every profile point"
        )
    layers: list[OasesLayer] = []
    for index, (top, bottom) in enumerate(zip(depths[:-1], depths[1:])):
        interval = (bottom - top) / subdivisions
        for local_index in range(subdivisions):
            fraction = (local_index + 0.5) / subdivisions
            layers.append(
                OasesLayer(
                    top_depth=float(sector.water_depth + top + local_index * interval),
                    compressional_speed=float(
                        speeds[index] + fraction * (speeds[index + 1] - speeds[index])
                    ),
                    shear_speed=float(
                        shear_speeds[index]
                        + fraction * (shear_speeds[index + 1] - shear_speeds[index])
                    ),
                    compressional_attenuation=float(
                        sector.attenuation[index]
                        + fraction
                        * (sector.attenuation[index + 1] - sector.attenuation[index])
                    ),
                    shear_attenuation=float(
                        shear_attenuations[index]
                        + fraction
                        * (
                            shear_attenuations[index + 1]
                            - shear_attenuations[index]
                        )
                    ),
                    density=float(
                        densities[index]
                        + fraction * (densities[index + 1] - densities[index])
                    ),
                )
            )
    layers.append(
        OasesLayer(
            top_depth=float(sector.water_depth + sector.sediment_thickness),
            compressional_speed=sector.bottom_compressional_speed,
            shear_speed=sector.bottom_shear_speed,
            compressional_attenuation=float(sector.attenuation[-2]),
            shear_attenuation=float(sector.attenuation[-1]),
            density=sector.bottom_density,
        )
    )
    return tuple(layers)


def gama_fluid_reflected_field(
    environment: GamaEnvironment,
) -> npt.NDArray[np.complex128]:
    """Evaluate the one-sector fluid-boundary-reflected GAMA ray kernel."""

    if len(environment.sectors) != 1:
        raise ValueError(
            "GAMA fluid-reflected ray kernel requires exactly one water sector"
        )
    if environment.ray_maximum_bounces < 0:
        raise ValueError("GAMA fluid-reflected ray kernel needs nonnegative bounces")
    sector = environment.sectors[0]
    vertical_depths, vertical_ranges = gama_vertical_array_geometry(environment)
    reflection_stack = _gama_fluid_reflection_stack(
        sector, subdivisions=environment.ray_reflection_subdivisions
    )
    if reflection_stack is None and sector.bottom_shear_speed != 0.0:
        if sector.attenuation.size < 2:
            raise ValueError("GAMA elastic bottom attenuation profile needs P/S values")
        reflection_stack = (
            OasesLayer(
                top_depth=sector.water_depth,
                compressional_speed=sector.bottom_compressional_speed,
                shear_speed=sector.bottom_shear_speed,
                compressional_attenuation=float(sector.attenuation[-2]),
                shear_attenuation=float(sector.attenuation[-1]),
                density=sector.bottom_density,
            ),
        )
    depth_count = environment.receiver_depths.size
    range_count = environment.receiver_ranges.size
    receiver_depth_grid = np.broadcast_to(
        vertical_depths[:, None], (depth_count, range_count)
    ).copy()
    if _gama_horizontal_array_active(environment):
        receiver_depth_grid[0], vertical_ranges[0] = gama_horizontal_array_geometry(
            environment
        )
    result = np.empty(
        (environment.frequencies.size, depth_count, range_count),
        dtype=np.complex128,
    )
    for depth_index in range(depth_count):
        for range_index in range(range_count):
            result[:, depth_index, range_index] = gama_stratified_reflected_field(
                environment.frequencies,
                sector.water_depths,
                sector.water_speeds,
                environment.source_depth,
                float(receiver_depth_grid[depth_index, range_index]),
                float(vertical_ranges[depth_index, range_index]),
                bottom_speed=(
                    sector.bottom_compressional_speed
                    if reflection_stack is None
                    else None
                ),
                bottom_density=sector.bottom_density if reflection_stack is None else None,
                bottom_layers=reflection_stack,
                maximum_bounces=environment.ray_maximum_bounces,
                surface_scattering=environment.ray_surface_scattering,
                bottom_scattering=environment.ray_bottom_scattering,
            )
    if environment.time_delay != 0.0:
        result *= np.exp(
            1j * 2.0 * np.pi * environment.frequencies * environment.time_delay
        )[:, None, None]
    return result


def gama_reflected_turning_field(
    environment: GamaEnvironment,
) -> npt.NDArray[np.complex128]:
    """Evaluate the native-YAML regular mixed reflection/turning ray kernel.

    This intentionally remains a one-sector regular-ray adapter.  It does
    not claim GAMARAY's discontinuity scan or cross-family Airy replacement.
    """

    if len(environment.sectors) != 1:
        raise ValueError(
            "GAMA reflected-turning ray kernel requires exactly one water sector"
        )
    sector = environment.sectors[0]
    vertical_depths, vertical_ranges = gama_vertical_array_geometry(environment)
    reflection_stack = _gama_fluid_reflection_stack(
        sector, subdivisions=environment.ray_reflection_subdivisions
    )
    if reflection_stack is None and sector.bottom_shear_speed != 0.0:
        if sector.attenuation.size < 2:
            raise ValueError("GAMA elastic bottom attenuation profile needs P/S values")
        reflection_stack = (
            OasesLayer(
                top_depth=sector.water_depth,
                compressional_speed=sector.bottom_compressional_speed,
                shear_speed=sector.bottom_shear_speed,
                compressional_attenuation=float(sector.attenuation[-2]),
                shear_attenuation=float(sector.attenuation[-1]),
                density=sector.bottom_density,
            ),
        )
    depth_count = environment.receiver_depths.size
    range_count = environment.receiver_ranges.size
    receiver_depth_grid = np.broadcast_to(
        vertical_depths[:, None], (depth_count, range_count)
    ).copy()
    if _gama_horizontal_array_active(environment):
        receiver_depth_grid[0], vertical_ranges[0] = gama_horizontal_array_geometry(
            environment
        )
    result = np.empty(
        (environment.frequencies.size, depth_count, range_count),
        dtype=np.complex128,
    )
    for depth_index in range(depth_count):
        for range_index in range(range_count):
            result[:, depth_index, range_index] = (
                gama_stratified_reflected_turning_field(
                    environment.frequencies,
                    sector.water_depths,
                    sector.water_speeds,
                    environment.source_depth,
                    float(receiver_depth_grid[depth_index, range_index]),
                    float(vertical_ranges[depth_index, range_index]),
                    bottom_speed=(
                        sector.bottom_compressional_speed
                        if reflection_stack is None
                        else None
                    ),
                    bottom_density=(
                        sector.bottom_density if reflection_stack is None else None
                    ),
                    bottom_layers=reflection_stack,
                    surface_scattering=environment.ray_surface_scattering,
                    bottom_scattering=environment.ray_bottom_scattering,
                )
            )
    if environment.time_delay != 0.0:
        result *= np.exp(
            1j * 2.0 * np.pi * environment.frequencies * environment.time_delay
        )[:, None, None]
    return result


def gama_ordered_turning_field(
    environment: GamaEnvironment,
) -> npt.NDArray[np.complex128]:
    """Evaluate one explicit ordered reflection/turning path from native YAML.

    Boundary labels are retained in :class:`GamaEnvironment` so a ``bottom``
    visit tracks an inverted water-depth parameter rather than a stale numeric
    depth.  As with the other ray adapters, this is intentionally limited to
    one range-invariant water sector.
    """

    if len(environment.sectors) != 1:
        raise ValueError(
            "GAMA ordered-turning ray kernel requires exactly one water sector"
        )
    sector = environment.sectors[0]
    labels = environment.ray_reflection_boundaries
    if (
        not labels
        or any(label not in {"surface", "bottom"} for label in labels)
        or any(first == second for first, second in zip(labels[:-1], labels[1:]))
        or not 0 <= environment.ray_turn_boundary_index <= len(labels)
    ):
        raise ValueError("GAMA ordered-turning ray path is invalid")
    boundaries = tuple(
        0.0 if label == "surface" else sector.water_depth for label in labels
    )
    vertical_depths, vertical_ranges = gama_vertical_array_geometry(environment)
    reflection_stack = _gama_fluid_reflection_stack(
        sector, subdivisions=environment.ray_reflection_subdivisions
    )
    if reflection_stack is None and sector.bottom_shear_speed != 0.0:
        if sector.attenuation.size < 2:
            raise ValueError("GAMA elastic bottom attenuation profile needs P/S values")
        reflection_stack = (
            OasesLayer(
                top_depth=sector.water_depth,
                compressional_speed=sector.bottom_compressional_speed,
                shear_speed=sector.bottom_shear_speed,
                compressional_attenuation=float(sector.attenuation[-2]),
                shear_attenuation=float(sector.attenuation[-1]),
                density=sector.bottom_density,
            ),
        )
    depth_count = environment.receiver_depths.size
    range_count = environment.receiver_ranges.size
    receiver_depth_grid = np.broadcast_to(
        vertical_depths[:, None], (depth_count, range_count)
    ).copy()
    if _gama_horizontal_array_active(environment):
        receiver_depth_grid[0], vertical_ranges[0] = gama_horizontal_array_geometry(
            environment
        )
    result = np.empty(
        (environment.frequencies.size, depth_count, range_count), dtype=np.complex128
    )
    for depth_index in range(depth_count):
        for range_index in range(range_count):
            result[:, depth_index, range_index] = gama_stratified_ordered_turning_field(
                environment.frequencies,
                sector.water_depths,
                sector.water_speeds,
                environment.source_depth,
                float(receiver_depth_grid[depth_index, range_index]),
                float(vertical_ranges[depth_index, range_index]),
                reflection_boundaries=boundaries,
                turn_boundary_index=environment.ray_turn_boundary_index,
                bottom_speed=(
                    sector.bottom_compressional_speed
                    if reflection_stack is None
                    else None
                ),
                bottom_density=(
                    sector.bottom_density if reflection_stack is None else None
                ),
                bottom_layers=reflection_stack,
                surface_scattering=environment.ray_surface_scattering,
                bottom_scattering=environment.ray_bottom_scattering,
            ).response
    if environment.time_delay != 0.0:
        result *= np.exp(
            1j * 2.0 * np.pi * environment.frequencies * environment.time_delay
        )[:, None, None]
    return result


def gama_mixed_turning_field(
    environment: GamaEnvironment,
) -> npt.NDArray[np.complex128]:
    """Evaluate all locally traced mixed reflection/turning path families.

    The native adapter intentionally covers one range-invariant water sector.
    It enumerates alternating paths up to ``ray_maximum_bounces`` and retains
    each path's local Airy response; it does not imply the original global
    cross-family caustic list has already been reconstructed.
    """

    if len(environment.sectors) != 1:
        raise ValueError(
            "GAMA mixed-turning ray kernel requires exactly one water sector"
        )
    if environment.ray_maximum_bounces < 1:
        raise ValueError("GAMA mixed-turning ray kernel needs at least one bounce")
    sector = environment.sectors[0]
    vertical_depths, vertical_ranges = gama_vertical_array_geometry(environment)
    reflection_stack = _gama_fluid_reflection_stack(
        sector, subdivisions=environment.ray_reflection_subdivisions
    )
    if reflection_stack is None and sector.bottom_shear_speed != 0.0:
        if sector.attenuation.size < 2:
            raise ValueError("GAMA elastic bottom attenuation profile needs P/S values")
        reflection_stack = (
            OasesLayer(
                top_depth=sector.water_depth,
                compressional_speed=sector.bottom_compressional_speed,
                shear_speed=sector.bottom_shear_speed,
                compressional_attenuation=float(sector.attenuation[-2]),
                shear_attenuation=float(sector.attenuation[-1]),
                density=sector.bottom_density,
            ),
        )
    depth_count = environment.receiver_depths.size
    range_count = environment.receiver_ranges.size
    receiver_depth_grid = np.broadcast_to(
        vertical_depths[:, None], (depth_count, range_count)
    ).copy()
    if _gama_horizontal_array_active(environment):
        receiver_depth_grid[0], vertical_ranges[0] = gama_horizontal_array_geometry(
            environment
        )
    result = np.empty(
        (environment.frequencies.size, depth_count, range_count), dtype=np.complex128
    )
    for depth_index in range(depth_count):
        for range_index in range(range_count):
            # ``PATHFIL`` emits the direct no-boundary path first.  Direct
            # interior turns are supplied by ``gama_direct_turning_field``;
            # this mixed helper owns every following reflected ocean path,
            # preserving the native four-path expansion per bottom contact.
            reflection_paths = gama_finite_bottom_ocean_paths(
                sector.water_depth,
                environment.source_depth,
                float(receiver_depth_grid[depth_index, range_index]),
                environment.ray_maximum_bounces,
            )[1:]
            result[:, depth_index, range_index] = gama_stratified_mixed_turning_field(
                environment.frequencies,
                sector.water_depths,
                sector.water_speeds,
                environment.source_depth,
                float(receiver_depth_grid[depth_index, range_index]),
                float(vertical_ranges[depth_index, range_index]),
                maximum_bounces=environment.ray_maximum_bounces,
                cross_path_pairing=environment.ray_cross_path_pairing,
                bottom_speed=(
                    sector.bottom_compressional_speed
                    if reflection_stack is None
                    else None
                ),
                bottom_density=(
                    sector.bottom_density if reflection_stack is None else None
                ),
                bottom_layers=reflection_stack,
                surface_scattering=environment.ray_surface_scattering,
                bottom_scattering=environment.ray_bottom_scattering,
                reflection_paths=reflection_paths,
            ).response
    if environment.time_delay != 0.0:
        result *= np.exp(
            1j * 2.0 * np.pi * environment.frequencies * environment.time_delay
        )[:, None, None]
    return result


def _gama_finite_bottom_path_regular_rays(
    sector: GamaSector,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    reflection_boundaries: tuple[float, ...],
    bottom_path: GamaBottomPath,
    *,
    include_beam_displacement: bool = True,
    water_density: float,
    frequency: float | None = None,
) -> tuple[GamaFiniteBottomEigenray, ...]:
    """Trace the regular roots of one finite-bottom path's shared axis."""

    if include_beam_displacement and frequency is None:
        raise ValueError("GAMA DELTA root tracing needs a positive frequency")

    try:
        return gama_stratified_finite_bottom_path_eigenrays(
            sector.water_depths,
            sector.water_speeds,
            source_depth,
            receiver_depth,
            horizontal_range,
            reflection_boundaries,
            bottom_path,
            sector.sediment_depths,
            sector.sediment_speeds,
            gama_sector_pwl_bottom_mismatch_flags(
                sector, water_density=water_density
            ),
            sector.bottom_compressional_speed,
            frequency=frequency if include_beam_displacement else None,
            sediment_densities=sector.sediment_densities,
            substrate_density=sector.bottom_density,
            substrate_shear_speed=sector.bottom_shear_speed,
        )
    except ValueError as error:
        if str(error) in {
            "GAMA finite-bottom ray reaches a turning point before range",
            "GAMA bottom path turns before its deepest interface",
            "GAMA finite-bottom spreading is singular at this ray",
        }:
            return ()
        raise


def _gama_finite_bottom_path_regular_rays_for_ranges(
    sector: GamaSector,
    source_depth: float,
    receiver_depth: float,
    horizontal_ranges: npt.ArrayLike,
    reflection_boundaries: tuple[float, ...],
    bottom_path: GamaBottomPath,
    *,
    water_density: float,
) -> tuple[tuple[GamaFiniteBottomEigenray, ...], ...]:
    """Return zero-DELTA regular roots for one shared receiver-range group."""

    try:
        return gama_stratified_finite_bottom_path_eigenrays_for_ranges(
            sector.water_depths,
            sector.water_speeds,
            source_depth,
            receiver_depth,
            horizontal_ranges,
            reflection_boundaries,
            bottom_path,
            sector.sediment_depths,
            sector.sediment_speeds,
            gama_sector_pwl_bottom_mismatch_flags(
                sector, water_density=water_density
            ),
            sector.bottom_compressional_speed,
            sediment_densities=sector.sediment_densities,
            substrate_density=sector.bottom_density,
            substrate_shear_speed=sector.bottom_shear_speed,
        )
    except ValueError as error:
        if str(error) in {
            "GAMA finite-bottom ray reaches a turning point before range",
            "GAMA bottom path turns before its deepest interface",
            "GAMA finite-bottom spreading is singular at this ray",
        }:
            return tuple(() for _ in np.asarray(horizontal_ranges).reshape(-1))
        raise


def _gama_finite_bottom_ray_terms(
    sector: GamaSector,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    reflection_boundaries: tuple[float, ...],
    bottom_path: GamaBottomPath,
    frequency: float,
    *,
    include_beam_displacement: bool = True,
    water_density: float,
    surface_scattering: GamaBoundaryScattering | None,
    bottom_scattering: GamaBoundaryScattering | None,
    precomputed_rays: Sequence[GamaFiniteBottomEigenray] | None = None,
) -> tuple[tuple[GamaFiniteBottomEigenray, GamaRaySpreading, npt.NDArray[np.complex128], complex], ...]:
    """Evaluate every regular root of one finite-bottom path at one frequency.

    With ``IIBD=0`` the shared Snell-axis roots are frequency-independent.
    ``precomputed_rays`` lets the broadband controller reuse that geometry
    while retaining frequency-specific transmission, scattering and phase.
    """

    rays = (
        tuple(precomputed_rays)
        if precomputed_rays is not None
        else _gama_finite_bottom_path_regular_rays(
            sector,
            source_depth,
            receiver_depth,
            horizontal_range,
            reflection_boundaries,
            bottom_path,
            include_beam_displacement=include_beam_displacement,
            water_density=water_density,
            frequency=frequency if include_beam_displacement else None,
        )
    )
    terms = []
    for ray in rays:
        try:
            terms.append(_gama_finite_bottom_response_for_ray(
                sector, source_depth, receiver_depth, ray, frequency,
                water_density=water_density,
                surface_scattering=surface_scattering,
                bottom_scattering=bottom_scattering,
            ))
        except ValueError as error:
            if str(error) != "GAMA finite-bottom spreading is singular at this ray":
                raise
    return tuple(terms)


def _gama_finite_bottom_beam_displacement_ratio(
    sector: GamaSector,
    source_depth: float,
    receiver_depth: float,
    reflection_boundaries: Sequence[float],
    bottom_path: GamaBottomPath,
    slowness: float,
    horizontal_range: float,
) -> float:
    """Return original ``FOUND``'s ``RBD/R`` guard for one regular ray.

    ``RBD`` is only the deepest-interface ``DELTA`` range correction.  The
    solved ray stores the corrected total range, so subtract the uncorrected
    PWL water and finite-bottom contributions at the same Snell invariant.
    A negative correction larger than half the requested range marks the
    branch invalid in original ``found.f`` before it can update ``DBMAX`` or
    ``MRMIN``.
    """

    if bottom_path.deepest_layer == 0:
        return 0.0
    if not np.isfinite(horizontal_range) or horizontal_range <= 0.0:
        raise ValueError("GAMA finite-bottom beam range must be positive")
    boundaries = tuple(float(value) for value in reflection_boundaries)
    endpoints = (float(source_depth), *boundaries, float(receiver_depth))
    legs = tuple(
        (first, second)
        for first, second in zip(endpoints[:-1], endpoints[1:])
        if first != second
    )
    water = _gama_stratified_fixed_slowness_geometry(
        sector.water_depths, sector.water_speeds, legs, slowness
    )
    bottom = gama_bottom_path_geometry(
        bottom_path, sector.sediment_depths, sector.sediment_speeds, slowness
    )
    correction = horizontal_range - water.horizontal_range - bottom.horizontal_range
    return float(correction / horizontal_range)


def _gama_finite_bottom_regular_terms_excluding_slownesses(
    terms: Sequence[tuple[GamaFiniteBottomEigenray, GamaRaySpreading, npt.NDArray[np.complex128], complex]],
    replaced_slownesses: Sequence[float],
) -> tuple[tuple[GamaFiniteBottomEigenray, GamaRaySpreading, npt.NDArray[np.complex128], complex], ...]:
    """Keep RAYS regular roots outside the local SHADOW/SONIFY pairs.

    ``DUBLOMA`` partitions one discontinuity interval into several monotonic
    pieces.  A uniform caustic replacement consumes its two adjacent roots,
    but must not discard roots in the other pieces.  The comparison is on the
    common Snell invariant, which is stable across independently refined
    local roots.
    """

    excluded = tuple(float(value) for value in replaced_slownesses)
    if not excluded:
        return tuple(terms)
    tolerance = 1.0e-9
    return tuple(
        term
        for term in terms
        if not any(
            np.isclose(
                term[0].slowness,
                slowness,
                rtol=tolerance,
                atol=tolerance * max(1.0, abs(slowness)),
            )
            for slowness in excluded
        )
    )


def _gama_finite_bottom_ray_term(
    sector: GamaSector,
    source_depth: float,
    receiver_depth: float,
    horizontal_range: float,
    reflection_boundaries: tuple[float, ...],
    bottom_path: GamaBottomPath,
    frequency: float,
    *,
    include_beam_displacement: bool = True,
    water_density: float,
    surface_scattering: GamaBoundaryScattering | None,
    bottom_scattering: GamaBoundaryScattering | None,
) -> tuple[GamaFiniteBottomEigenray, GamaRaySpreading, npt.NDArray[np.complex128], complex] | None:
    """Return the first regular root for the legacy single-ray helper."""

    terms = _gama_finite_bottom_ray_terms(
        sector, source_depth, receiver_depth, horizontal_range,
        reflection_boundaries, bottom_path, frequency,
        include_beam_displacement=include_beam_displacement,
        water_density=water_density, surface_scattering=surface_scattering,
        bottom_scattering=bottom_scattering,
    )
    return terms[0] if terms else None


def _gama_pwl_nonturning_layer_attenuation(
    thickness: float,
    entry_speed: float,
    exit_speed: float,
    entry_attenuation: float,
    exit_attenuation: float,
    slowness: float,
) -> float:
    """Integrate one PWL layer's ``TIMATT`` loss in dB/(kHz).

    ``tmatlay.f`` accumulates ``alpha(z) ds`` before ``RAYCALC`` applies
    ``EXPO(f, e)``.  The sound speed and compressional attenuation are both
    linear across a native sediment segment, so the integral has a stable
    closed form.  Keeping it analytic avoids a quadrature-dependent loss at
    the critical points which also delimit the finite-bottom ray axis.
    """

    values = (
        thickness,
        entry_speed,
        exit_speed,
        entry_attenuation,
        exit_attenuation,
        slowness,
    )
    if (
        not all(np.isfinite(value) for value in values)
        or thickness <= 0.0
        or entry_speed <= 0.0
        or exit_speed <= 0.0
        or entry_attenuation < 0.0
        or exit_attenuation < 0.0
        or slowness < 0.0
    ):
        raise ValueError("GAMA PWL attenuation layer is invalid")
    if slowness == 0.0:
        return float(0.5 * (entry_attenuation + exit_attenuation) * thickness)
    maximum_speed = max(entry_speed, exit_speed)
    if slowness * maximum_speed >= 1.0:
        raise ValueError("GAMA attenuation path turns before leaving a PWL layer")
    gradient = (exit_speed - entry_speed) / thickness
    if np.isclose(gradient, 0.0, rtol=0.0, atol=1.0e-14):
        root = np.sqrt(1.0 - (slowness * entry_speed) ** 2)
        return float(0.5 * (entry_attenuation + exit_attenuation) * thickness / root)

    attenuation_gradient = (exit_attenuation - entry_attenuation) / thickness
    coefficient_speed = attenuation_gradient / gradient
    coefficient_constant = entry_attenuation - coefficient_speed * entry_speed

    def primitives(speed: float) -> tuple[float, float]:
        value = slowness * speed
        root = np.sqrt(1.0 - value**2)
        return (
            np.arcsin(value) / slowness,
            -root / slowness**2,
        )

    entry_first, entry_second = primitives(entry_speed)
    exit_first, exit_second = primitives(exit_speed)
    return float(
        (
            coefficient_constant * (exit_first - entry_first)
            + coefficient_speed * (exit_second - entry_second)
        )
        / gradient
    )


def _gama_finite_bottom_propagation_attenuation_exponent(
    sector: GamaSector,
    ray: GamaFiniteBottomEigenray,
) -> float:
    """Return original ``TIMATT`` finite-sediment loss for one regular ray.

    The value is ``e`` in GAMARAY's ``EXPO(f, e)`` and has units of
    dB/kHz.  Water attenuation in the compatibility input layout is zero;
    finite PWL sediment traversal is therefore the only native contribution
    for the default ``IIBD=0`` finite-bottom branch.  ``DELTA``'s optional
    evanescent correction remains owned by the separately selected beam-
    displacement path.
    """

    path = ray.bottom_path
    if path.deepest_layer == 0:
        return 0.0
    depths, speeds = _gama_validate_stratified_profile(
        sector.sediment_depths, sector.sediment_speeds
    )
    attenuation = np.asarray(sector.attenuation, dtype=np.float64)
    if attenuation.size < speeds.size + 2:
        raise ValueError("GAMA finite-bottom sector attenuation profile needs all layer values")
    exponent = 0.0
    for layer in range(1, path.deepest_layer + 1):
        multiplicity = path.interactions[layer]
        if multiplicity == 0:
            continue
        exponent += multiplicity * _gama_pwl_nonturning_layer_attenuation(
            float(depths[layer] - depths[layer - 1]),
            float(speeds[layer - 1]),
            float(speeds[layer]),
            float(abs(attenuation[layer - 1])),
            float(abs(attenuation[layer])),
            ray.slowness,
        )
    return float(exponent)


def _gama_finite_bottom_response_for_ray(
    sector: GamaSector,
    source_depth: float,
    receiver_depth: float,
    ray: GamaFiniteBottomEigenray,
    frequency: float,
    *,
    water_density: float,
    surface_scattering: GamaBoundaryScattering | None,
    bottom_scattering: GamaBoundaryScattering | None,
) -> tuple[GamaFiniteBottomEigenray, GamaRaySpreading, npt.NDArray[np.complex128], complex]:
    """Evaluate one already-traced finite-bottom regular ray."""

    spreading = gama_finite_bottom_ray_spreading(
        sector.water_depths, sector.water_speeds, source_depth, receiver_depth, ray
    )
    transmission = _gama_finite_bottom_ray_transmission(
        sector, ray, frequency, water_density=water_density,
        surface_scattering=surface_scattering, bottom_scattering=bottom_scattering,
    )
    response = gama_regular_ray_response(
        np.asarray([frequency]),
        ray,
        spreading,
        attenuation_exponent=_gama_finite_bottom_propagation_attenuation_exponent(
            sector, ray
        ),
        transmission=transmission,
    )
    return ray, spreading, transmission, complex(response[0])


def _gama_finite_bottom_ray_transmission(
    sector: GamaSector,
    ray: GamaFiniteBottomEigenray,
    frequency: float,
    *,
    water_density: float,
    surface_scattering: GamaBoundaryScattering | None,
    bottom_scattering: GamaBoundaryScattering | None,
) -> npt.NDArray[np.complex128]:
    """Return one finite-bottom ray's combined RTC and rough-boundary factor."""

    water_top = float(sector.water_depths[0])
    water_bottom = float(sector.water_depths[-1])
    surface_bounces = sum(
        np.isclose(boundary, water_top) for boundary in ray.reflection_boundaries
    )
    bottom_bounces = sum(
        np.isclose(boundary, water_bottom) for boundary in ray.reflection_boundaries
    )
    limiting_slowness = 1.0 / float(np.max(sector.water_speeds))
    scattering = gama_boundary_scattering_factor(
        np.asarray([frequency]),
        bounce_count=surface_bounces,
        slowness=ray.slowness,
        interface_speed=float(sector.water_speeds[0]),
        limiting_slowness=limiting_slowness,
        scattering=surface_scattering,
    ) * gama_boundary_scattering_factor(
        np.asarray([frequency]),
        bounce_count=bottom_bounces,
        slowness=ray.slowness,
        interface_speed=float(sector.water_speeds[-1]),
        limiting_slowness=limiting_slowness,
        scattering=bottom_scattering,
    )
    transmission = np.asarray(
        [gama_sector_finite_bottom_transmission(sector, ray, water_density=water_density) * scattering[0]],
        dtype=np.complex128,
    )
    return transmission


def gama_finite_bottom_field(
    environment: GamaEnvironment,
    *,
    return_regular_contributions: bool = False,
    return_controller_statistics: bool = False,
) -> (
    npt.NDArray[np.complex128]
    | tuple[npt.NDArray[np.complex128], tuple[GamaFiniteBottomRegularContribution, ...]]
    | tuple[npt.NDArray[np.complex128], GamaFiniteBottomControllerStatistics]
    | tuple[
        npt.NDArray[np.complex128],
        tuple[GamaFiniteBottomRegularContribution, ...],
        GamaFiniteBottomControllerStatistics,
    ]
):
    """Evaluate regular finite-bottom GAMARAY rays from native sector data.

    This is the native ``RAYS`` regular-path branch for a range-invariant
    water sector above a finite PWL sediment stack.  It enumerates the
    original ``SETBP`` counter states, solves each path on its shared Snell
    axis at every requested frequency (so deepest-interface ``DELTA`` is
    retained), and applies the P/S ``RTC_MULTI`` transfer.  Stationary
    branches use local Airy pairing and the matching shadow continuation.

    The SAGA GAMARAY integration accepts several sectors in ``svp_read_gama``
    but its compatibility forward initializer sets ``NSCTOR=1`` before
    ``saga_getsvp`` builds the actual profile.  The executable path therefore
    uses sector one, rather than performing range-dependent propagation across
    the supplied sectors.  Preserve that observable source behavior here.
    """

    if not environment.sectors:
        raise ValueError("GAMA finite-bottom ray kernel requires a water sector")
    if environment.ray_maximum_bounces < 0:
        raise ValueError("GAMA finite-bottom ray kernel needs nonnegative bounces")
    sector = environment.sectors[0]
    if sector.sediment_thickness <= 0.0:
        raise ValueError("GAMA finite-bottom ray kernel requires finite sediment")
    vertical_depths, vertical_ranges = gama_vertical_array_geometry(environment)
    depth_count = environment.receiver_depths.size
    range_count = environment.receiver_ranges.size
    receiver_depth_grid = np.broadcast_to(
        vertical_depths[:, None], (depth_count, range_count)
    ).copy()
    # A legacy ``T`` record with zero total tilt leaves every receiver at its
    # supplied coordinate. It is therefore the same physical geometry as an
    # untilted array and must retain the shared range controller; rebuilding
    # 128 identical PATHFIL schedules is both needlessly expensive and can
    # suppress the ordinary zero-displacement caustic cache below. A nonzero
    # tilt, however, changes receiver depth/range at every element and still
    # requires the one-element controller used by ``forwinit.f``.
    horizontal_geometry_active = (
        _gama_horizontal_array_active(environment)
        and not np.isclose(float(environment.horizontal_tilt), 0.0)
    )
    if horizontal_geometry_active:
        receiver_depth_grid[0], vertical_ranges[0] = gama_horizontal_array_geometry(
            environment
        )

        # ``PATHFIL`` is rebuilt after each receiver geometry update.  A
        # horizontal array therefore cannot share the first element's
        # source/receiver ordering with later elements: it changes the
        # discovery order of the alternating ocean-path families, which in
        # turn affects RAYS' adjacent SONIFY and FOUND/MAXUP decisions.
        # Evaluate each tilted element through its own one-range controller
        # rather than incorrectly reusing a single path list for the array.
        result = np.empty(
            (environment.frequencies.size, 1, range_count), dtype=np.complex128
        )
        contributions: list[GamaFiniteBottomRegularContribution] = []
        statistics = GamaFiniteBottomControllerStatistics(0, 0, 0, 0, 0, 0)
        untilted_options = replace(environment.options, horizontal_tilt=False)
        for range_index in range(range_count):
            element_environment = replace(
                environment,
                options=untilted_options,
                receiver_depths=np.asarray(
                    [receiver_depth_grid[0, range_index]], dtype=np.float64
                ),
                receiver_ranges=np.asarray(
                    [vertical_ranges[0, range_index]], dtype=np.float64
                ),
                horizontal_tilt=0.0,
            )
            element_result = gama_finite_bottom_field(
                element_environment,
                return_regular_contributions=return_regular_contributions,
                return_controller_statistics=return_controller_statistics,
            )
            if return_regular_contributions and return_controller_statistics:
                element_field, element_contributions, element_statistics = element_result
                contributions.extend(
                    replace(
                        contribution,
                        receiver_range_index=range_index,
                    )
                    for contribution in element_contributions
                )
                statistics = GamaFiniteBottomControllerStatistics(
                    statistics.generated_path_states + element_statistics.generated_path_states,
                    statistics.evaluated_path_states + element_statistics.evaluated_path_states,
                    statistics.skipped_by_next_bounce_floor + element_statistics.skipped_by_next_bounce_floor,
                    statistics.skipped_by_weak_path_floor + element_statistics.skipped_by_weak_path_floor,
                    statistics.evaluated_range_states + element_statistics.evaluated_range_states,
                    max(
                        statistics.maximum_evaluated_bottom_bounces,
                        element_statistics.maximum_evaluated_bottom_bounces,
                    ),
                )
            elif return_regular_contributions:
                element_field, element_contributions = element_result
                contributions.extend(
                    replace(
                        contribution,
                        receiver_range_index=range_index,
                    )
                    for contribution in element_contributions
                )
            elif return_controller_statistics:
                element_field, element_statistics = element_result
                statistics = GamaFiniteBottomControllerStatistics(
                    statistics.generated_path_states + element_statistics.generated_path_states,
                    statistics.evaluated_path_states + element_statistics.evaluated_path_states,
                    statistics.skipped_by_next_bounce_floor + element_statistics.skipped_by_next_bounce_floor,
                    statistics.skipped_by_weak_path_floor + element_statistics.skipped_by_weak_path_floor,
                    statistics.evaluated_range_states + element_statistics.evaluated_range_states,
                    max(
                        statistics.maximum_evaluated_bottom_bounces,
                        element_statistics.maximum_evaluated_bottom_bounces,
                    ),
                )
            else:
                element_field = element_result
            result[:, 0, range_index] = element_field[:, 0, 0]
        if return_regular_contributions and return_controller_statistics:
            return result, tuple(contributions), statistics
        if return_regular_contributions:
            return result, tuple(contributions)
        if return_controller_statistics:
            return result, statistics
        return result

    # ``newrdep.f`` resolves exact source/receiver-depth symmetry before
    # building its path and discontinuity state.  Keep requested coordinates
    # for geometry/output, but trace at this internal regularized depth.
    surface_speed = float(sector.water_speeds[0])
    maximum_frequency = float(np.max(environment.frequencies))
    for depth_index in range(depth_count):
        for range_index in range(range_count):
            receiver_depth_grid[depth_index, range_index] = gama_newrdep_receiver_depth(
                environment.source_depth,
                float(receiver_depth_grid[depth_index, range_index]),
                surface_speed,
                maximum_frequency,
            )

    result = np.zeros((environment.frequencies.size, depth_count, range_count), dtype=np.complex128)
    contributions: list[GamaFiniteBottomRegularContribution] = []
    generated_path_states = 0
    evaluated_path_states = 0
    skipped_by_next_bounce_floor = 0
    skipped_by_weak_path_floor = 0
    evaluated_range_states = 0
    maximum_evaluated_bottom_bounces = 0
    water_bottom = float(sector.water_depths[-1])
    # FOUND admits an eigenray at GAMARAY's lowest requested frequency, then
    # RAYCALC evaluates that *same accepted ledger* over the whole band.  It
    # must not re-cut increasingly attenuated penetrative paths at every
    # higher frequency; doing so changes both the coherent sum and later
    # MRMIN/MAXUP path-family state.
    admission_reference_frequency = float(np.min(environment.frequencies))
    reference_regular_amplitudes: dict[
        tuple[float, float, tuple[float, ...], GamaBottomPath, float], float
    ] = {}
    mismatches = gama_sector_pwl_bottom_mismatch_flags(
        sector, water_density=sector.water_density
    )
    traversal_limits = tuple(2 for _ in range(sector.sediment_depths.size - 1))
    # Water-column turns that touch the ocean bottom use the same finite PWL
    # reflection stack as the standalone mixed-turning adapter.  More
    # importantly, their terms are admitted below while this controller still
    # owns the PATHFIL/SETBP ``FOUND`` and ``MAXUP`` state; they must not be
    # added as a post-processing field after that state has been finalised.
    water_reflection_stack = _gama_fluid_reflection_stack(
        sector, subdivisions=environment.ray_reflection_subdivisions
    )
    if water_reflection_stack is None and sector.bottom_shear_speed != 0.0:
        if sector.attenuation.size < 2:
            raise ValueError("GAMA elastic bottom attenuation profile needs P/S values")
        water_reflection_stack = (
            OasesLayer(
                top_depth=sector.water_depth,
                compressional_speed=sector.bottom_compressional_speed,
                shear_speed=sector.bottom_shear_speed,
                compressional_attenuation=float(sector.attenuation[-2]),
                shear_attenuation=float(sector.attenuation[-1]),
                density=sector.bottom_density,
            ),
        )

    def regular_admission_amplitude(
        ray: GamaFiniteBottomEigenray,
        response: complex,
        *,
        receiver_depth: float,
        horizontal_range: float,
        frequency: float,
    ) -> float:
        """Return FOUND's reference-frequency amplitude for a regular ray."""

        if (
            environment.ray_include_beam_displacement
            or np.isclose(frequency, admission_reference_frequency)
        ):
            return float(abs(response))
        key = (
            receiver_depth,
            horizontal_range,
            ray.reflection_boundaries,
            ray.bottom_path,
            ray.slowness,
        )
        amplitude = reference_regular_amplitudes.get(key)
        if amplitude is None:
            reference = _gama_finite_bottom_response_for_ray(
                sector,
                environment.source_depth,
                receiver_depth,
                ray,
                admission_reference_frequency,
                water_density=sector.water_density,
                surface_scattering=environment.ray_surface_scattering,
                bottom_scattering=environment.ray_bottom_scattering,
            )
            amplitude = float(abs(reference[3]))
            reference_regular_amplitudes[key] = amplitude
        return amplitude

    for depth_index in range(depth_count):
        range_order = np.argsort(vertical_ranges[depth_index])
        def path_states():
            """Yield PATHFIL/SETBP states without materialising a 40-bounce grid.

            The historical ``KB2=40`` request can generate a large number of
            candidate finite-bottom counters even when ``FOUND`` will reject
            their later families.  ``RAYS`` consumes those counters in
            PATHFIL order; retaining that order as a generator preserves the
            admission state while avoiding a proportional peak-memory cost.
            """

            for boundaries in gama_finite_bottom_ocean_paths(
                water_bottom,
                environment.source_depth,
                float(receiver_depth_grid[depth_index, 0]),
                environment.ray_maximum_bounces,
            ):
                bottom_count = int(sum(
                    np.isclose(value, water_bottom) for value in boundaries
                ))
                for bottom_path in gama_bottom_path_states(
                    bottom_count, traversal_limits, mismatches
                ):
                    yield bottom_count, boundaries, bottom_path
        # The ordinary compatibility integration configuration holds IIBD at zero. In that
        # path the stationary geometry is frequency-independent, whereas
        # its transfer/attenuation response is not.  Retain that distinction
        # so a native broadband field does not repeat the expensive RDRSUM
        # caustic scan once for every output frequency.
        zero_delta_caustics: dict[
            tuple[tuple[float, ...], GamaBottomPath],
            tuple[GamaFiniteBottomCaustic, ...],
        ] = {}
        zero_delta_regular_ray_groups: dict[
            tuple[float, tuple[float, ...], GamaBottomPath],
            list[tuple[GamaFiniteBottomEigenray, ...] | None],
        ] = {}
        for frequency_index, frequency in enumerate(environment.frequencies):
            geometry_frequency = (
                None
                if not environment.ray_include_beam_displacement
                else float(frequency)
            )
            # One append-order ledger holds both water-column and finite
            # bottom regular rays.  ``SONIFY`` compares adjacent entries in
            # this exact list, so keeping separate post-hoc water fields
            # would be physically and algorithmically wrong.
            terms: list[list[tuple[GamaEigenray | GamaFiniteBottomEigenray, GamaRaySpreading, npt.NDArray[np.complex128], complex]]] = [[] for _ in range(range_count)]
            uniform_responses: list[list[complex]] = [[] for _ in range(range_count)]
            sonify_checkpoints: list[list[int]] = [
                [] for _ in range(range_count)
            ]
            dbmax = np.zeros(range_count, dtype=np.float64)
            tmin = np.full(range_count, np.inf, dtype=np.float64)
            weak_paths: list[GamaWeakBottomPath] = []
            minimum_range_by_bottom_bounces: dict[int, int] = {}
            admitted_water_paths: set[tuple[float, ...]] = set()

            def admit_water_turning_path(
                reflection_boundaries: tuple[float, ...],
                path_bottom_bounces: int,
            ) -> None:
                """Append one PATHFIL water-turn family before its SETBP legs.

                ``RAYS`` discovers refracting water roots while the current
                ocean path still owns the shared ``tmin``/``dbmax`` envelope.
                The ordered field supplies local pair/shadow replacements and
                regular roots separately; admit both classes before entering
                the finite-bottom state generator for this same PATHFIL path.
                """

                values = np.asarray([frequency], dtype=np.float64)

                def water_fields(
                    evaluation_frequencies: npt.NDArray[np.float64],
                ) -> tuple[GamaTurningField, ...]:
                    """Evaluate this PATHFIL water family at one frequency set.

                    Geometry is frequency independent in the ordinary
                    ``IIBD=0`` driver, but response magnitude is not.  Keep
                    the two evaluations separate so ``FOUND`` can use its
                    lowest-frequency ledger while ``RAYCALC`` still adds the
                    requested-frequency complex response.
                    """

                    if not reflection_boundaries:
                        return (
                            gama_stratified_turning_field(
                                evaluation_frequencies,
                                sector.water_depths,
                                sector.water_speeds,
                                environment.source_depth,
                                receiver_depth,
                                horizontal_range,
                                include_caustic_corrections=(
                                    environment.ray_include_caustic_corrections
                                ),
                            ),
                        )
                    return tuple(
                        gama_stratified_ordered_turning_field(
                            evaluation_frequencies,
                            sector.water_depths,
                            sector.water_speeds,
                            environment.source_depth,
                            receiver_depth,
                            horizontal_range,
                            reflection_boundaries=reflection_boundaries,
                            turn_boundary_index=turn_boundary_index,
                            bottom_speed=(
                                sector.bottom_compressional_speed
                                if water_reflection_stack is None
                                else None
                            ),
                            bottom_density=(
                                sector.bottom_density
                                if water_reflection_stack is None
                                else None
                            ),
                            bottom_layers=water_reflection_stack,
                            water_density=sector.water_density,
                            surface_scattering=environment.ray_surface_scattering,
                            bottom_scattering=environment.ray_bottom_scattering,
                            include_caustic_corrections=(
                                environment.ray_include_caustic_corrections
                            ),
                        )
                        for turn_boundary_index in range(
                            len(reflection_boundaries) + 1
                        )
                    )

                for ordered_index, range_index in enumerate(range_order):
                    receiver_depth = float(
                        receiver_depth_grid[depth_index, range_index]
                    )
                    horizontal_range = float(
                        vertical_ranges[depth_index, range_index]
                    )
                    fields = water_fields(values)
                    if (
                        environment.ray_include_beam_displacement
                        or np.isclose(frequency, admission_reference_frequency)
                    ):
                        reference_fields = fields
                    else:
                        reference_fields = water_fields(
                            np.asarray(
                                [admission_reference_frequency],
                                dtype=np.float64,
                            )
                        )
                    water_axis = gama_stratified_discontinuity_axis(
                        sector.water_depths,
                        sector.water_speeds,
                        environment.source_depth,
                        receiver_depth,
                    )
                    # One RAYS interval can receive roots from several
                    # turn positions of this PATHFIL ocean path.  Collect
                    # every regular and already-uniform replacement by the
                    # common DISCPNTS index before FOUND/MAXUP sees any of
                    # them.  The previous field-by-field loop committed the
                    # envelope too early and made the result depend on the
                    # convenience-field enumeration rather than Snell order.
                    water_terms_by_interval: dict[
                        int,
                        list[
                            tuple[
                                GamaEigenray,
                                GamaRaySpreading,
                                npt.NDArray[np.complex128],
                                complex,
                                float,
                            ]
                        ],
                    ] = {}
                    water_uniform_by_interval: dict[
                        int, list[tuple[complex, float, float]]
                    ] = {}
                    water_caustic_intervals: set[int] = set()
                    for candidate_field, reference_field in zip(
                        fields, reference_fields
                    ):
                        if (
                            len(candidate_field.uniform_terms)
                            != len(reference_field.uniform_terms)
                            or len(candidate_field.regular_terms)
                            != len(reference_field.regular_terms)
                        ):
                            raise RuntimeError(
                                "GAMA water-path geometry changed across a "
                                "zero-displacement frequency ledger"
                            )
                        for uniform_term, reference_term in zip(
                            candidate_field.uniform_terms,
                            reference_field.uniform_terms,
                        ):
                            interval = int(uniform_term.discontinuity_interval)
                            water_uniform_by_interval.setdefault(interval, []).append(
                                (
                                    complex(uniform_term.response[0]),
                                    uniform_term.travel_time,
                                    float(abs(reference_term.response[0])),
                                )
                            )
                            water_caustic_intervals.add(interval)
                        for regular_term, reference_term in zip(
                            candidate_field.regular_terms,
                            reference_field.regular_terms,
                        ):
                            interval = int(np.searchsorted(
                                water_axis.discontinuity_slownesses,
                                regular_term.spreading.slowness,
                                side="right",
                            ))
                            water_terms_by_interval.setdefault(interval, []).append(
                                (
                                    regular_term.ray,
                                    regular_term.spreading,
                                    regular_term.transmission,
                                    complex(regular_term.response[0]),
                                    float(abs(reference_term.response[0])),
                                )
                            )
                    for interval in sorted(
                        set(water_terms_by_interval) | set(water_uniform_by_interval)
                    ):
                        interval_characteristics: list[tuple[float, float]] = []
                        for response, travel_time, admission_amplitude in water_uniform_by_interval.get(
                            interval, ()
                        ):
                            admission = gama_found_ray_admission(
                                admission_amplitude, travel_time,
                                maximum_amplitude=float(dbmax[range_index]),
                                earliest_time=(
                                    0.0
                                    if not np.isfinite(tmin[range_index])
                                    else float(tmin[range_index])
                                ),
                                cutoff_db=environment.ray_cutoff_db,
                                time_window=environment.ray_time_window,
                            )
                            minimum_range_by_bottom_bounces[
                                path_bottom_bounces + 1
                            ] = gama_next_bottom_bounce_minimum_range_index(
                                minimum_range_by_bottom_bounces.get(
                                    path_bottom_bounces + 1
                                ),
                                receiver_range_index=ordered_index,
                                range_count=range_count,
                                admission=admission,
                            )
                            if admission.accepted:
                                uniform_responses[range_index].append(response)
                                interval_characteristics.append(
                                    (travel_time, admission_amplitude)
                                )
                        for term in water_terms_by_interval.get(interval, ()):
                            ray, spreading, transmission, response, admission_amplitude = term
                            admission = gama_found_ray_admission(
                                admission_amplitude, ray.travel_time,
                                maximum_amplitude=float(dbmax[range_index]),
                                earliest_time=(
                                    0.0
                                    if not np.isfinite(tmin[range_index])
                                    else float(tmin[range_index])
                                ),
                                cutoff_db=environment.ray_cutoff_db,
                                time_window=environment.ray_time_window,
                            )
                            minimum_range_by_bottom_bounces[
                                path_bottom_bounces + 1
                            ] = gama_next_bottom_bounce_minimum_range_index(
                                minimum_range_by_bottom_bounces.get(
                                    path_bottom_bounces + 1
                                ),
                                receiver_range_index=ordered_index,
                                range_count=range_count,
                                admission=admission,
                            )
                            if admission.accepted:
                                terms[range_index].append(term[:4])
                                interval_characteristics.append(
                                    (ray.travel_time, admission_amplitude)
                                )
                        dbmax[range_index], tmin[range_index] = gama_maxup_envelope(
                            float(dbmax[range_index]),
                            float(tmin[range_index]),
                            interval_characteristics,
                        )
                        if (
                            interval in water_caustic_intervals
                            and len(terms[range_index]) >= 2
                            and (
                                not sonify_checkpoints[range_index]
                                or sonify_checkpoints[range_index][-1]
                                != len(terms[range_index])
                            )
                        ):
                            sonify_checkpoints[range_index].append(
                                len(terms[range_index])
                            )

            for bottom_bounces, boundaries, bottom_path in path_states():
                generated_path_states += 1
                # ``RAYS`` calls ``MAXUP`` only after it has finished the
                # current root interval.  The scheduler below retains that
                # boundary for regular roots, local Airy pairs, and shadows
                # before committing their shared envelope.
                ocean_floor = minimum_range_by_bottom_bounces.get(
                    bottom_bounces, 0
                )
                # ``RAYS`` skips the whole ocean-path family when FOUND has
                # established that its next bottom-bounce count is weak at
                # every receiver range.
                if ocean_floor >= range_count:
                    skipped_by_next_bounce_floor += 1
                    continue
                if (
                    environment.ray_include_refracting_water_paths
                    and boundaries not in admitted_water_paths
                ):
                    admitted_water_paths.add(boundaries)
                    admit_water_turning_path(boundaries, bottom_bounces)
                floor = gama_weak_bottom_path_start_index(
                    bottom_path,
                    weak_paths,
                    initial_minimum_range_index=ocean_floor,
                )
                if floor >= range_count:
                    skipped_by_weak_path_floor += 1
                    continue
                evaluated_path_states += 1
                maximum_evaluated_bottom_bounces = max(
                    maximum_evaluated_bottom_bounces, bottom_bounces
                )
                strong_indices: list[int] = []
                weak_indices: list[int] = []
                if not environment.ray_include_caustic_corrections:
                    caustics = ()
                elif horizontal_geometry_active:
                    caustics = None
                elif environment.ray_include_beam_displacement:
                    caustics = gama_sector_finite_bottom_path_caustics(
                        sector,
                        environment.source_depth,
                        float(receiver_depth_grid[depth_index, 0]),
                        boundaries,
                        bottom_path,
                        frequency=geometry_frequency,
                        water_density=sector.water_density,
                    )
                else:
                    cache_key = (boundaries, bottom_path)
                    caustics = zero_delta_caustics.get(cache_key)
                    if caustics is None:
                        caustics = gama_sector_finite_bottom_path_caustics(
                            sector,
                            environment.source_depth,
                            float(receiver_depth_grid[depth_index, 0]),
                            boundaries,
                            bottom_path,
                            frequency=None,
                            water_density=sector.water_density,
                        )
                        zero_delta_caustics[cache_key] = caustics
                zero_delta_rays_for_range: list[
                    tuple[GamaFiniteBottomEigenray, ...] | None
                ] | None = None
                if not environment.ray_include_beam_displacement:
                    group_cache_key = (
                        float(receiver_depth_grid[depth_index, 0]),
                        boundaries,
                        bottom_path,
                    )
                    zero_delta_rays_for_range = zero_delta_regular_ray_groups.get(
                        group_cache_key
                    )
                    if zero_delta_rays_for_range is None:
                        zero_delta_rays_for_range = [None] * range_count
                        zero_delta_regular_ray_groups[group_cache_key] = (
                            zero_delta_rays_for_range
                        )
                    needed_range_indices = [
                        range_index
                        for ordered_index, range_index in enumerate(range_order)
                        if ordered_index >= floor
                        and zero_delta_rays_for_range[range_index] is None
                    ]
                    if needed_range_indices:
                        # `RAYS` scans one path geometry for its whole range
                        # group. Respect RCHECK's current weak-path floor:
                        # solve only the ranges this PATHFIL/SETBP state can
                        # still admit, and lazily fill newly needed entries
                        # if a later frequency expands the floor. Each batch
                        # retains its shared zero-DELTA Snell sweep.
                        roots_by_range = _gama_finite_bottom_path_regular_rays_for_ranges(
                            sector,
                            environment.source_depth,
                            float(receiver_depth_grid[depth_index, 0]),
                            vertical_ranges[depth_index][needed_range_indices],
                            boundaries,
                            bottom_path,
                            water_density=sector.water_density,
                        )
                        for range_index, roots in zip(
                            needed_range_indices, roots_by_range, strict=True
                        ):
                            zero_delta_rays_for_range[range_index] = roots
                for ordered_index, range_index in enumerate(range_order):
                    if ordered_index < floor:
                        continue
                    evaluated_range_states += 1
                    receiver_depth = float(receiver_depth_grid[depth_index, range_index])
                    horizontal_range = float(vertical_ranges[depth_index, range_index])
                    local_pairs: list[GamaFiniteBottomCausticPair] = []
                    local_shadows: list[
                        tuple[GamaFiniteBottomCaustic, GamaFiniteBottomCausticPair | None]
                    ] = []
                    local_caustics = (
                        caustics
                        if caustics is not None
                        else gama_sector_finite_bottom_path_caustics(
                            sector,
                            environment.source_depth,
                            receiver_depth,
                            boundaries,
                            bottom_path,
                            frequency=geometry_frequency,
                            water_density=sector.water_density,
                        )
                    )
                    caustic_intervals = {
                        -1
                        if caustic.discontinuity_interval is None
                        else int(caustic.discontinuity_interval)
                        for caustic in local_caustics
                    }
                    # In the original controller SONIFY is entered by
                    # SHADOW, never by an arbitrary regular-ray list.  Keep
                    # the exact list position as a later checkpoint rather
                    # than enabling a blanket end-of-field pairing pass.
                    for caustic in local_caustics:
                        offset = horizontal_range - caustic.horizontal_range
                        shadow_side = (caustic.is_minimum and offset <= 0.0) or (
                            not caustic.is_minimum and offset >= 0.0
                        )
                        # ``shadow.f`` also retains the one-sided Airy
                        # continuation just inside the illuminated zone,
                        # through XAIRY=.07; only beyond that transition is
                        # the two-regular-ray SONIFY form used.
                        try:
                            provisional_shadow = (
                                gama_stratified_finite_bottom_shadow_coefficients(
                                    sector.water_depths, sector.water_speeds,
                                    environment.source_depth, receiver_depth,
                                    caustic, sector.sediment_depths,
                                    sector.sediment_speeds, mismatches,
                                    sector.bottom_compressional_speed,
                                    frequency=geometry_frequency,
                                    sediment_densities=sector.sediment_densities,
                                    substrate_density=sector.bottom_density,
                                    sediment_shear_speeds=(
                                        None if np.asarray(sector.sediment_shear_speeds).size == 0
                                        else sector.sediment_shear_speeds
                                    ),
                                    substrate_shear_speed=sector.bottom_shear_speed,
                                )
                            )
                        except ValueError:
                            continue
                        xairy = (
                            (2.0 * np.pi * float(frequency)) ** (2.0 / 3.0)
                            * provisional_shadow.xairy_factor * offset
                        )
                        use_shadow = shadow_side or 0.0 < xairy <= 0.07
                        try:
                            local_pair = gama_stratified_finite_bottom_caustic_pair(
                                sector.water_depths, sector.water_speeds,
                                environment.source_depth, receiver_depth,
                                horizontal_range, caustic,
                                sector.sediment_depths, sector.sediment_speeds,
                                mismatches, sector.bottom_compressional_speed,
                                frequency=geometry_frequency,
                                sediment_densities=sector.sediment_densities,
                                substrate_density=sector.bottom_density,
                                sediment_shear_speeds=(
                                    None if np.asarray(sector.sediment_shear_speeds).size == 0
                                    else sector.sediment_shear_speeds
                                ),
                                substrate_shear_speed=sector.bottom_shear_speed,
                            )
                        except ValueError:
                            if use_shadow:
                                # A shadow-side caustic has no regular pair;
                                # keep it, while a near-illuminated caustic
                                # may still later provide pair roots to
                                # replace if a local solve is available.
                                local_shadows.append((caustic, None))
                            continue
                        if use_shadow:
                            local_shadows.append((caustic, local_pair))
                        else:
                            local_pairs.append(local_pair)
                    # RAYS records shadow and local Airy-pair results in the
                    # same discontinuity interval ledger as regular roots.
                    # Defer their FOUND admission until all candidates have
                    # been grouped below, so neither class can update MAXUP
                    # ahead of a sibling in that interval.
                    uniform_by_interval: dict[int, list[tuple[complex, float]]] = {}
                    replaced_slownesses: list[float] = []
                    for local_shadow, shadow_pair in local_shadows:
                        source_speed = float(np.interp(
                            environment.source_depth,
                            sector.water_depths,
                            sector.water_speeds,
                        ))
                        caustic_ray = GamaFiniteBottomEigenray(
                            reflection_boundaries=local_shadow.reflection_boundaries,
                            bottom_path=local_shadow.bottom_path,
                            slowness=local_shadow.slowness,
                            horizontal_range=local_shadow.horizontal_range,
                            range_derivative=0.0,
                            travel_time=local_shadow.travel_time,
                            path_length=local_shadow.path_length,
                            grazing_angle=float(np.arccos(
                                local_shadow.slowness * source_speed
                            )),
                            discontinuity_interval=(
                                local_shadow.discontinuity_interval
                            ),
                        )
                        try:
                            transmission = _gama_finite_bottom_ray_transmission(
                                sector, caustic_ray, float(frequency),
                                water_density=sector.water_density,
                                surface_scattering=environment.ray_surface_scattering,
                                bottom_scattering=environment.ray_bottom_scattering,
                            )
                            coefficients = gama_stratified_finite_bottom_shadow_coefficients(
                                sector.water_depths, sector.water_speeds,
                                environment.source_depth, receiver_depth, local_shadow,
                                sector.sediment_depths, sector.sediment_speeds,
                                mismatches, sector.bottom_compressional_speed,
                                frequency=geometry_frequency,
                                sediment_densities=sector.sediment_densities,
                                substrate_density=sector.bottom_density,
                                sediment_shear_speeds=(
                                    None if np.asarray(sector.sediment_shear_speeds).size == 0
                                    else sector.sediment_shear_speeds
                                ),
                                substrate_shear_speed=sector.bottom_shear_speed,
                                transmission=complex(transmission[0]),
                            )
                            response = complex(gama_shadow_response_from_coefficients(
                                np.asarray([frequency]), coefficients
                            )[0])
                        except ValueError:
                            # A critical endpoint may have no finite local
                            # Airy interval; leave it to the regular solver.
                            continue
                        if shadow_pair is not None:
                            replaced_slownesses.extend((
                                shadow_pair.first_ray.slowness,
                                shadow_pair.second_ray.slowness,
                            ))
                        interval = (
                            -1
                            if local_shadow.discontinuity_interval is None
                            else int(local_shadow.discontinuity_interval)
                        )
                        uniform_by_interval.setdefault(interval, []).append(
                            (response, local_shadow.travel_time)
                        )
                    for local_pair in local_pairs:
                        first = _gama_finite_bottom_response_for_ray(
                            sector, environment.source_depth, receiver_depth,
                            local_pair.first_ray, float(frequency),
                            water_density=sector.water_density,
                            surface_scattering=environment.ray_surface_scattering,
                            bottom_scattering=environment.ray_bottom_scattering,
                        )
                        second = _gama_finite_bottom_response_for_ray(
                            sector, environment.source_depth, receiver_depth,
                            local_pair.second_ray, float(frequency),
                            water_density=sector.water_density,
                            surface_scattering=environment.ray_surface_scattering,
                            bottom_scattering=environment.ray_bottom_scattering,
                        )
                        response = complex(gama_caustic_pair_response(
                            np.asarray([frequency]), first[0], second[0], first[1], second[1],
                            first_transmission=first[2], second_transmission=second[2],
                        )[0])
                        replaced_slownesses.extend((
                            local_pair.first_ray.slowness,
                            local_pair.second_ray.slowness,
                        ))
                        interval = (
                            -1
                            if local_pair.caustic.discontinuity_interval is None
                            else int(local_pair.caustic.discontinuity_interval)
                        )
                        uniform_by_interval.setdefault(interval, []).append(
                            (
                                response,
                                min(first[0].travel_time, second[0].travel_time),
                            )
                        )
                    if environment.ray_include_beam_displacement:
                        path_terms = _gama_finite_bottom_ray_terms(
                            sector,
                            environment.source_depth,
                            receiver_depth,
                            horizontal_range,
                            boundaries,
                            bottom_path,
                            float(frequency),
                            include_beam_displacement=True,
                            water_density=sector.water_density,
                            surface_scattering=environment.ray_surface_scattering,
                            bottom_scattering=environment.ray_bottom_scattering,
                        )
                    else:
                        if zero_delta_rays_for_range is None:
                            raise RuntimeError(
                                "GAMA zero-DELTA range group was not prepared"
                            )
                        regular_rays = zero_delta_rays_for_range[range_index]
                        if regular_rays is None:
                            raise RuntimeError(
                                "GAMA zero-DELTA range ledger missed an admitted range"
                            )
                        path_terms = _gama_finite_bottom_ray_terms(
                            sector,
                            environment.source_depth,
                            receiver_depth,
                            horizontal_range,
                            boundaries,
                            bottom_path,
                            float(frequency),
                            include_beam_displacement=False,
                            water_density=sector.water_density,
                            surface_scattering=environment.ray_surface_scattering,
                            bottom_scattering=environment.ray_bottom_scattering,
                            precomputed_rays=regular_rays,
                        )
                    path_terms = _gama_finite_bottom_regular_terms_excluding_slownesses(
                        path_terms, replaced_slownesses
                    )
                    # ``rays.f`` calls ``MAXUP`` after every RDRSUM
                    # discontinuity interval, not once after every SETBP
                    # counter state.  Preserve the root scanner's interval
                    # provenance so siblings in an interval see the same
                    # previous envelope, while later intervals immediately
                    # inherit that interval's accepted rays.
                    terms_by_interval: dict[
                        int,
                        list[
                            tuple[
                                GamaFiniteBottomEigenray,
                                GamaRaySpreading,
                                npt.NDArray[np.complex128],
                                complex,
                            ]
                        ],
                    ] = {}
                    for term in path_terms:
                        interval = (
                            -1
                            if term[0].discontinuity_interval is None
                            else int(term[0].discontinuity_interval)
                        )
                        terms_by_interval.setdefault(interval, []).append(term)
                    for interval in sorted(
                        set(terms_by_interval) | set(uniform_by_interval)
                    ):
                        interval_characteristics: list[tuple[float, float]] = []
                        for response, travel_time in uniform_by_interval.get(
                            interval, ()
                        ):
                            admission = gama_found_ray_admission(
                                abs(response), travel_time,
                                maximum_amplitude=float(dbmax[range_index]),
                                earliest_time=(
                                    0.0
                                    if not np.isfinite(tmin[range_index])
                                    else float(tmin[range_index])
                                ),
                                cutoff_db=environment.ray_cutoff_db,
                                time_window=environment.ray_time_window,
                            )
                            minimum_range_by_bottom_bounces[
                                bottom_bounces + 1
                            ] = gama_next_bottom_bounce_minimum_range_index(
                                minimum_range_by_bottom_bounces.get(
                                    bottom_bounces + 1
                                ),
                                receiver_range_index=ordered_index,
                                range_count=range_count,
                                admission=admission,
                            )
                            if admission.accepted:
                                uniform_responses[range_index].append(response)
                                interval_characteristics.append(
                                    (travel_time, abs(response))
                                )
                                strong_indices.append(ordered_index)
                            else:
                                weak_indices.append(ordered_index)
                                if admission.near_cutoff:
                                    strong_indices.append(ordered_index)
                        for term in terms_by_interval.get(interval, ()):
                            ray, spreading, transmission, response = term
                            admission_amplitude = regular_admission_amplitude(
                                ray,
                                response,
                                receiver_depth=receiver_depth,
                                horizontal_range=horizontal_range,
                                frequency=float(frequency),
                            )
                            admission = gama_found_ray_admission(
                                admission_amplitude,
                                ray.travel_time,
                                maximum_amplitude=float(dbmax[range_index]),
                                earliest_time=(
                                    0.0
                                    if not np.isfinite(tmin[range_index])
                                    else float(tmin[range_index])
                                ),
                                cutoff_db=environment.ray_cutoff_db,
                                time_window=environment.ray_time_window,
                                beam_displacement_ratio=(
                                    _gama_finite_bottom_beam_displacement_ratio(
                                        sector,
                                        environment.source_depth,
                                        receiver_depth,
                                        ray.reflection_boundaries,
                                        ray.bottom_path,
                                        ray.slowness,
                                        ray.horizontal_range,
                                    )
                                    if environment.ray_include_beam_displacement
                                    else 0.0
                                ),
                            )
                            minimum_range_by_bottom_bounces[
                                bottom_bounces + 1
                            ] = gama_next_bottom_bounce_minimum_range_index(
                                minimum_range_by_bottom_bounces.get(
                                    bottom_bounces + 1
                                ),
                                receiver_range_index=ordered_index,
                                range_count=range_count,
                                admission=admission,
                            )
                            if admission.accepted:
                                terms[range_index].append(term)
                                contributions.append(
                                    GamaFiniteBottomRegularContribution(
                                        frequency_index=frequency_index,
                                        receiver_depth_index=depth_index,
                                        receiver_range_index=range_index,
                                        ray=ray,
                                        response=response,
                                    )
                                )
                                interval_characteristics.append(
                                    (ray.travel_time, admission_amplitude)
                                )
                                strong_indices.append(ordered_index)
                            else:
                                weak_indices.append(ordered_index)
                                if admission.near_cutoff:
                                    strong_indices.append(ordered_index)
                        dbmax[range_index], tmin[range_index] = gama_maxup_envelope(
                            float(dbmax[range_index]),
                            float(tmin[range_index]),
                            interval_characteristics,
                        )
                        # ``shadow.f`` invokes ``SONIFY`` immediately after
                        # the interval's local caustic handling.  Preserve
                        # that list position rather than waiting until later
                        # SETBP intervals have appended more regular rays.
                        if (
                            interval in caustic_intervals
                            and len(terms[range_index]) >= 2
                            and (
                                not sonify_checkpoints[range_index]
                                or sonify_checkpoints[range_index][-1]
                                != len(terms[range_index])
                            )
                        ):
                            sonify_checkpoints[range_index].append(
                                len(terms[range_index])
                            )
                record = gama_weak_bottom_path_record(
                    bottom_path,
                    strong_range_indices=strong_indices,
                    weak_range_indices=weak_indices,
                    current_minimum_range_index=floor,
                )
                if record is not None:
                    weak_paths.append(record)
            for range_index, ray_terms in enumerate(terms):
                rays = [term[0] for term in ray_terms]
                spreadings = [term[1] for term in ray_terms]
                transmissions = [term[2] for term in ray_terms]
                responses = [term[3] for term in ray_terms]
                value = sum(uniform_responses[range_index], 0.0 + 0.0j) + sum(responses, 0.0 + 0.0j)
                if (
                    environment.ray_include_caustic_corrections
                    and environment.ray_cross_path_pairing
                    and sonify_checkpoints[range_index]
                ):
                    for first_index, second_index, _ in _gama_global_cross_path_pair_indices(
                        np.asarray([frequency]),
                        rays,
                        spreadings,
                        transmissions,
                        sonify_checkpoints=sonify_checkpoints[range_index],
                    ):
                        value -= responses[first_index] + responses[second_index]
                        value += complex(gama_caustic_pair_response(
                            np.asarray([frequency]), rays[first_index], rays[second_index],
                            spreadings[first_index], spreadings[second_index],
                            first_transmission=transmissions[first_index],
                            second_transmission=transmissions[second_index],
                        )[0])
                result[frequency_index, depth_index, range_index] = value
    if environment.time_delay != 0.0:
        result *= np.exp(
            1j * 2.0 * np.pi * environment.frequencies * environment.time_delay
        )[:, None, None]
    statistics = GamaFiniteBottomControllerStatistics(
        generated_path_states=generated_path_states,
        evaluated_path_states=evaluated_path_states,
        skipped_by_next_bounce_floor=skipped_by_next_bounce_floor,
        skipped_by_weak_path_floor=skipped_by_weak_path_floor,
        evaluated_range_states=evaluated_range_states,
        maximum_evaluated_bottom_bounces=maximum_evaluated_bottom_bounces,
    )
    if return_regular_contributions and return_controller_statistics:
        return result, tuple(contributions), statistics
    if return_regular_contributions:
        return result, tuple(contributions)
    if return_controller_statistics:
        return result, statistics
    return result


def _gama_output_convention(
    internal_field: npt.NDArray[np.complex128],
    frequencies: npt.NDArray[np.float64],
    time_delay: float,
) -> npt.NDArray[np.complex128]:
    """Translate GAMARAY's internal ``TF`` to the public observation convention.

    ``raycalc.f`` accumulates the physical transfer function with positive
    propagation phase.  The output convention then stores ``-CONJG(TF)`` in
    the response vector and applies the optional delay
    afterwards.  The native ray helpers intentionally expose their internal
    field (and historically apply their local delay before return), so move
    that delay back across conjugation before restoring the wrapper result.
    """

    result = -np.conjugate(np.asarray(internal_field, dtype=np.complex128))
    if time_delay != 0.0:
        result *= np.exp(
            2j * 2.0 * np.pi * np.asarray(frequencies, dtype=np.float64)
            * time_delay
        )[:, None, None]
    return np.asarray(result, dtype=np.complex128)


def gama_fluid_field(
    environment: GamaEnvironment,
) -> npt.NDArray[np.complex128]:
    """Evaluate a selected native GAMARAY kernel or explicit modal diagnostic."""

    ray_field: npt.NDArray[np.complex128] | None = None
    if environment.propagation_kernel == "direct_turning_ray":
        ray_field = gama_direct_turning_field(environment)
    elif environment.propagation_kernel == "fluid_reflected_ray":
        ray_field = gama_fluid_reflected_field(environment)
    elif environment.propagation_kernel == "reflected_turning_ray":
        ray_field = gama_reflected_turning_field(environment)
    elif environment.propagation_kernel == "ordered_turning_ray":
        ray_field = gama_ordered_turning_field(environment)
    elif environment.propagation_kernel == "mixed_turning_ray":
        ray_field = gama_mixed_turning_field(environment)
    elif environment.propagation_kernel == "finite_bottom_ray":
        ray_field = gama_finite_bottom_field(environment)
    if ray_field is not None:
        if environment.options.hilbert_envelope:
            ray_field = gama_hilbert_envelope(
                ray_field,
                environment.frequencies,
            )
        return _gama_output_convention(
            ray_field, environment.frequencies, environment.time_delay
        )
    if environment.propagation_kernel != "modal":
        raise ValueError(
            "GAMA propagation kernel must be 'modal', 'direct_turning_ray', "
            "'fluid_reflected_ray', 'reflected_turning_ray', or "
            "'ordered_turning_ray', 'mixed_turning_ray', or 'finite_bottom_ray'"
        )

    frequency_count = environment.frequencies.size
    depth_count = environment.receiver_depths.size
    range_count = environment.receiver_ranges.size
    result = np.empty(
        (frequency_count, depth_count, range_count), dtype=np.complex128
    )
    vertical_depths, vertical_ranges = gama_vertical_array_geometry(
        environment
    )
    for frequency_index, frequency in enumerate(environment.frequencies):
        if len(environment.sectors) > 1:
            snaprd = environment.as_snaprd(float(frequency))
            sector_modes = solve_snaprd_sector_modes(
                snaprd,
                float(frequency),
                maximum_step=0.75,
            )
            if _gama_modal_horizontal_geometry_active(environment):
                paired_depths, paired_ranges = gama_horizontal_array_geometry(
                    environment
                )
                for range_index, paired_depth in enumerate(paired_depths):
                    local = deepcopy(snaprd)
                    local.receiver_depths = np.asarray([paired_depth])
                    local.receiver_ranges = np.asarray(
                        [paired_ranges[range_index]]
                    )
                    local.array_x = np.zeros(1, dtype=np.float64)
                    local.array_y = np.zeros(1, dtype=np.float64)
                    result[frequency_index, 0, range_index] = (
                        snaprd_adiabatic_field(
                            local,
                            float(frequency),
                            sector_modes,
                        )[0, 0]
                    )
            elif environment.options.vertical_tilt:
                for depth_index, receiver_depth in enumerate(
                    vertical_depths
                ):
                    local = deepcopy(snaprd)
                    local.receiver_depths = np.asarray([receiver_depth])
                    local.receiver_ranges = vertical_ranges[
                        depth_index
                    ].copy()
                    local.array_x = np.zeros(1, dtype=np.float64)
                    local.array_y = np.zeros(1, dtype=np.float64)
                    result[frequency_index, depth_index] = (
                        snaprd_adiabatic_field(
                            local,
                            float(frequency),
                            sector_modes,
                        )[0]
                    )
            else:
                result[frequency_index] = snaprd_adiabatic_field(
                    snaprd,
                    float(frequency),
                    sector_modes,
                )
            continue
        snap = environment.as_snap(float(frequency))
        modes = solve_snap_modes(snap, float(frequency), maximum_step=0.75)
        if modes.count == 0:
            raise RuntimeError(f"GAMA found no fluid modes at {frequency:g} Hz")
        source_modes = modes.amplitudes(
            np.asarray([environment.source_depth])
        )[:, 0]
        if _gama_modal_horizontal_geometry_active(environment):
            paired_depths, paired_ranges = gama_horizontal_array_geometry(
                environment
            )
        elif environment.options.vertical_tilt:
            paired_depths = vertical_depths
        else:
            paired_depths = environment.receiver_depths
        receiver_modes = modes.amplitudes(paired_depths)
        wavenumber = modes.horizontal_wavenumbers
        offset = np.pi / 4.0
        if _gama_modal_horizontal_geometry_active(environment):
            for range_index, receiver_range in enumerate(
                paired_ranges
            ):
                modal = (
                    source_modes
                    * receiver_modes[:, range_index]
                    / np.sqrt(wavenumber)
                )
                summed = np.sum(
                    modal
                    * np.exp(
                        1j * (wavenumber * receiver_range - offset)
                        - modes.attenuation * receiver_range
                    )
                )
                pressure = (
                    -1j
                    * summed
                    * np.sqrt(2.0 * np.pi / receiver_range)
                )
                result[frequency_index, 0, range_index] = np.conjugate(
                    pressure
                )
        else:
            for depth_index in range(depth_count):
                modal = (
                    source_modes
                    * receiver_modes[:, depth_index]
                    / np.sqrt(wavenumber)
                )
                ranges = (
                    vertical_ranges[depth_index]
                    if environment.options.vertical_tilt
                    else environment.receiver_ranges
                )
                summed = np.sum(
                    modal[:, None]
                    * np.exp(
                        1j
                        * (
                            wavenumber[:, None] * ranges[None, :]
                            - offset
                        )
                        - modes.attenuation[:, None] * ranges[None, :]
                    ),
                    axis=0,
                )
                result[frequency_index, depth_index] = np.conjugate(
                    -1j * summed * np.sqrt(2.0 * np.pi / ranges)
                )
    if environment.options.hilbert_envelope:
        result = gama_hilbert_envelope(
            result,
            environment.frequencies,
        )
    if environment.time_delay != 0.0:
        phase = np.exp(
            1j
            * 2.0
            * np.pi
            * environment.frequencies
            * environment.time_delay
        )
        result *= phase[:, None, None]
    return result


class GamaForwardModel:
    def __init__(
        self, environment: GamaEnvironment, parameters: ParameterSpace
    ) -> None:
        self.environment = environment
        self.parameters = parameters

    def initialize(self) -> None:
        if np.any(self.environment.frequencies <= 0.0):
            raise ValueError("GAMA frequencies must be positive")
        if np.any(self.environment.receiver_ranges <= 0.0):
            raise ValueError("GAMA ranges must be positive")
        receiver_depths, receiver_ranges = gama_vertical_array_geometry(
            self.environment
        )
        if (
            _gama_horizontal_array_active(self.environment)
            and (
                self.environment.propagation_kernel != "modal"
                or _gama_modal_horizontal_geometry_active(self.environment)
            )
        ):
            receiver_depths, receiver_ranges = gama_horizontal_array_geometry(
                self.environment
            )
        if np.any(receiver_depths < 0.0):
            raise ValueError("GAMA receiver depths must be nonnegative")
        if np.any(receiver_ranges <= 0.0):
            raise ValueError("GAMA tilted receiver ranges must be positive")

    def predict(
        self, parameter_values: Sequence[float]
    ) -> npt.NDArray[np.complex128]:
        updated = self.environment.with_parameters(
            self.parameters, parameter_values
        )
        updated.validate_legacy_constraints()
        return gama_fluid_field(updated)
