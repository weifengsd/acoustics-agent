"""Model-neutral acoustic forward-model contracts and native adapters.

The types in this module are intentionally independent of Acoustics Toolbox
and SAGA file formats.  Format conversion belongs in adapter layers; current
application configuration models are reused as the physical scene vocabulary.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from time import perf_counter
from typing import Any, Iterable, Mapping, TYPE_CHECKING

import numpy as np

from pyacoustics.schema import (
    BellhopConfig,
    Bellhop3DConfig,
    EnvironmentModel,
    GeometryModel,
    ReceiverModel,
    SimulationConfig,
    SourceModel,
)


if TYPE_CHECKING:
    from .forward_modes import ModeGrid

# Canonical scene names reuse the project-owned physical schema rather than
# duplicating a second, only superficially different environment hierarchy.
Environment = EnvironmentModel
Source = SourceModel
ReceiverArray = ReceiverModel


class ForwardOutput(str, Enum):
    """Canonical forward-model output families."""

    PRESSURE = "pressure"
    TRANSFER_FUNCTION = "transfer_function"
    TL = "transmission_loss"
    ARRIVALS = "arrivals"
    MODES = "modes"
    RAYS = "rays"
    INTENSITY = "intensity"
    JACOBIAN = "jacobian"
    SENSITIVITY = "sensitivity"


class ForwardCapabilityError(ValueError):
    """Raised when a model is asked for an output it does not provide."""


def field_addition(value: str) -> str:
    """Validate an explicit field-summation policy without changing defaults."""
    if not isinstance(value, str) or value not in {"coherent", "incoherent", "semicoherent"}:
        raise ValueError("mode_addition must be coherent, incoherent or semicoherent")
    return value


def bellhop_field_capabilities(mode_addition: str) -> frozenset[ForwardOutput]:
    outputs = {ForwardOutput.TL, ForwardOutput.INTENSITY}
    if field_addition(mode_addition) == "coherent":
        outputs.update({ForwardOutput.PRESSURE, ForwardOutput.TRANSFER_FUNCTION})
    return frozenset(outputs)


@dataclass(frozen=True)
class RunGrid:
    """Receiver sampling grid for gridded forward outputs, in SI units."""

    ranges_m: tuple[float, ...]
    depths_m: tuple[float, ...]
    bearings_deg: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.ranges_m or not self.depths_m:
            raise ValueError("RunGrid requires at least one range and one depth")
        if any(not np.isfinite(value) or float(value) < 0.0 for value in self.ranges_m):
            raise ValueError("RunGrid ranges must be non-negative")
        if any(not np.isfinite(value) or float(value) < 0.0 for value in self.depths_m):
            raise ValueError("RunGrid depths must be non-negative")
        if self.bearings_deg is not None:
            values = np.asarray(self.bearings_deg, dtype=float)
            if values.ndim != 1 or not values.size or not np.isfinite(values).all():
                raise ValueError("RunGrid bearings_deg must be a nonempty finite 1D axis")

    @classmethod
    def from_sequences(
        cls,
        ranges_m: Iterable[float],
        depths_m: Iterable[float],
        bearings_deg: Iterable[float] | None = None,
    ) -> "RunGrid":
        return cls(
            ranges_m=tuple(float(value) for value in ranges_m),
            depths_m=tuple(float(value) for value in depths_m),
            bearings_deg=None if bearings_deg is None else tuple(float(value) for value in bearings_deg),
        )

@dataclass(frozen=True)
class ForwardScenario:
    """Canonical physical scenario independent of legacy solver file formats."""

    environment: Environment
    source: Source
    receivers: ReceiverArray
    frequency_hz: float
    run_grid: RunGrid
    name: str = "forward-scenario"
    frequencies_hz: tuple[float, ...] | None = None
    # Opaque adapter-owned acknowledgement of a frozen, externally owned input.
    # Scene-driven solvers must reject it instead of reinterpreting a replay.
    input_binding: str | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.frequency_hz) or self.frequency_hz <= 0.0:
            raise ValueError("ForwardScenario frequency_hz must be positive")
        if np.asarray(self.source.depths).size == 0:
            raise ValueError("ForwardScenario requires at least one source depth")
        if self.frequencies_hz is not None:
            values = tuple(float(value) for value in self.frequencies_hz)
            if not values or any(not np.isfinite(value) or value <= 0.0 for value in values):
                raise ValueError("ForwardScenario frequencies_hz must be positive")
            object.__setattr__(self, "frequencies_hz", values)

    def validate_coordinates(self) -> None:
        """Check duplicated coordinates again at execution, after nested edits."""

        if self.frequency_hz != self.frequency_grid_hz[0]:
            raise ValueError("frequency_hz must equal the first frequency-grid entry")
        for label, values in (
            ("source depths", self.source.depths),
            ("receiver ranges", self.receivers.ranges),
            ("receiver depths", self.receivers.depths),
        ):
            array = np.asarray(values, dtype=np.float64)
            if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
                raise ValueError(f"{label} must be a non-empty finite one-dimensional array")
        if not np.array_equal(self.receivers.ranges, self.run_grid.ranges_m) or not np.array_equal(
            self.receivers.depths, self.run_grid.depths_m
        ):
            raise ValueError("ReceiverArray and RunGrid must describe identical coordinates")
        bearings = self.receivers.bearings_deg
        if (bearings is None) != (self.run_grid.bearings_deg is None):
            raise ValueError("ReceiverArray and RunGrid must describe identical bearings")
        if bearings is not None:
            array = np.asarray(bearings, dtype=float)
            if array.ndim != 1 or not array.size or not np.isfinite(array).all() or not np.array_equal(array, self.run_grid.bearings_deg):
                raise ValueError("ReceiverArray and RunGrid must describe identical finite bearings")

    @property
    def frequency_grid_hz(self) -> tuple[float, ...]:
        """Return the requested frequency grid, preserving single-frequency APIs."""

        return self.frequencies_hz or (float(self.frequency_hz),)

    @classmethod
    def from_simulation_config(cls, config: SimulationConfig) -> "ForwardScenario":
        """Map the current application config into the canonical scene contract."""

        receivers = config.geometry.receivers
        if isinstance(config.solver, Bellhop3DConfig):
            legacy_bearings = config.solver.receiver_bearings
            if receivers.bearings_deg is not None and legacy_bearings is not None and not np.array_equal(receivers.bearings_deg, legacy_bearings):
                raise ValueError("Receiver bearings and Bellhop3D receiver_bearings disagree")
            bearings = receivers.bearings_deg if receivers.bearings_deg is not None else legacy_bearings
            receivers = replace(receivers, bearings_deg=list(bearings) if bearings is not None else [0.])
        return cls(
            environment=config.environment,
            source=config.geometry.source,
            receivers=receivers,
            frequency_hz=float(config.frequency),
            run_grid=RunGrid.from_sequences(
                receivers.ranges,
                receivers.depths,
                receivers.bearings_deg,
            ),
            name=config.project,
            frequencies_hz=None if getattr(config.solver, "frequencies_hz", None) is None
            else tuple(float(value) for value in config.solver.frequencies_hz),
        )


@dataclass(frozen=True)
class ForwardRequest:
    """Requested canonical outputs. Unsupported requests must fail explicitly."""

    outputs: frozenset[ForwardOutput] = field(
        default_factory=lambda: frozenset({ForwardOutput.PRESSURE})
    )

    def __post_init__(self) -> None:
        normalized = frozenset(ForwardOutput(value) for value in self.outputs)
        if not normalized:
            raise ValueError("ForwardRequest requires at least one output")
        object.__setattr__(self, "outputs", normalized)

    @classmethod
    def coherent_field(cls) -> "ForwardRequest":
        """Request the standard unit-source complex field and derived TL."""

        return cls(
            outputs=frozenset(
                {
                    ForwardOutput.PRESSURE,
                    ForwardOutput.TRANSFER_FUNCTION,
                    ForwardOutput.TL,
                }
            )
        )


@dataclass(frozen=True)
class ForwardResult:
    """Canonical model result with explicit field axes.

    ``pressure`` and ``transfer_function`` are complex pressure responses for a
    unit-amplitude continuous-wave source. ``transmission_loss_db`` is derived
    using the model's documented pressure floor; adapters report that floor in
    ``diagnostics`` when it affects the field. Existing native single-frequency
    adapters retain their historical ``(source_depth, receiver_depth, range)``
    arrays. Multi-frequency adapters expose
    ``(frequency, source_depth, receiver_depth, range)`` and declare that
    convention through ``field_axes``.
    """

    model_id: str
    frequency_hz: float
    source_depths_m: np.ndarray
    receiver_depths_m: np.ndarray
    ranges_m: np.ndarray
    pressure: np.ndarray | None = None
    transfer_function: np.ndarray | None = None
    transmission_loss_db: np.ndarray | None = None
    arrivals: Any | None = None
    modes: ModeGrid | None = None
    rays: Any | None = None
    frequencies_hz: np.ndarray | None = None
    field_axes: tuple[str, ...] = (
        "source_depth",
        "receiver_depth",
        "range",
    )
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    source_x_m: np.ndarray | None = None
    source_y_m: np.ndarray | None = None
    bearings_deg: np.ndarray | None = None
    intensity: np.ndarray | None = None
    jacobian: np.ndarray | None = None
    sensitivity: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self, request: ForwardRequest | None = None) -> "ForwardResult":
        """Check field structure and, at delivery, the requested output families.

        Validation does not transpose, coerce real data into complex pressure,
        fit reference levels, deduplicate coordinates, or freeze caller arrays.
        Call it again when consuming a result after mutable nested edits.
        """
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ValueError("ForwardResult requires a non-empty model_id")
        if not np.isfinite(self.frequency_hz) or self.frequency_hz <= 0:
            raise ValueError("ForwardResult frequency_hz must be finite and positive")
        if not isinstance(self.diagnostics, Mapping) or not isinstance(self.provenance, Mapping):
            raise TypeError("ForwardResult diagnostics and provenance must be mappings")
        coordinates = {"source_depth": self.source_depths_m, "receiver_depth": self.receiver_depths_m,
                       "range": self.ranges_m, "source_x": self.source_x_m,
                       "source_y": self.source_y_m, "bearing": self.bearings_deg}
        counts = {}
        for name, values in coordinates.items():
            if values is None:
                if name in {"source_depth", "receiver_depth", "range"}:
                    raise ValueError(f"ForwardResult requires {name} coordinates")
                continue
            array = np.asarray(values)
            if (array.ndim != 1 or array.size == 0 or not np.issubdtype(array.dtype, np.number)
                    or np.iscomplexobj(array) or not np.isfinite(array).all()):
                raise ValueError(f"ForwardResult {name} coordinates must be non-empty finite real vectors")
            counts[name] = len(array)
        frequencies = np.asarray([self.frequency_hz] if self.frequencies_hz is None else self.frequencies_hz)
        if (frequencies.ndim != 1 or not len(frequencies) or not np.issubdtype(frequencies.dtype, np.number)
                or np.iscomplexobj(frequencies) or not np.isfinite(frequencies).all() or np.any(frequencies <= 0)):
            raise ValueError("ForwardResult frequency coordinates must be finite and positive")
        if frequencies[0] != self.frequency_hz:
            raise ValueError("ForwardResult frequency_hz must identify the first frequency entry")
        counts["frequency"] = len(frequencies)
        axes = tuple(self.field_axes)
        known = {"frequency", "source_depth", "receiver_depth", "range", "source_x", "source_y", "bearing"}
        if not axes or len(set(axes)) != len(axes) or not set(axes).issubset(known):
            raise ValueError("ForwardResult field_axes must be unique supported axis names")
        fields = {"pressure": self.pressure, "transfer_function": self.transfer_function,
                  "transmission_loss": self.transmission_loss_db, "intensity": self.intensity}
        if any(values is not None for values in fields.values()):
            if not {"source_depth", "receiver_depth", "range"}.issubset(axes):
                raise ValueError("ForwardResult field axes must retain source, receiver depth and range")
            if len(frequencies) > 1 and "frequency" not in axes:
                raise ValueError("ForwardResult multi-frequency fields require an explicit frequency axis")
            if any(name in counts and name not in axes for name in ("source_x", "source_y", "bearing")):
                raise ValueError("ForwardResult cannot discard declared spatial coordinate axes")
        if any(name not in counts for name in axes):
            raise ValueError("ForwardResult field axes require matching coordinate vectors")
        expected = tuple(counts[name] for name in axes)
        for name, values in fields.items():
            if values is None:
                continue
            array = np.asarray(values)
            if array.shape != expected:
                raise ValueError(f"ForwardResult {name} shape {array.shape} does not match axes {axes}: {expected}")
            if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
                raise ValueError(f"ForwardResult {name} must contain finite numeric values")
            if name in {"pressure", "transfer_function"} and not np.iscomplexobj(array):
                raise TypeError(f"ForwardResult {name} requires explicit complex data, not inferred phase")
            if name in {"intensity", "transmission_loss"} and np.iscomplexobj(array):
                raise TypeError(f"ForwardResult {name} must be real data")
            if name == "intensity" and np.any(array < 0):
                raise ValueError("ForwardResult intensity must be non-negative")
        if self.intensity is not None and (self.pressure is not None or self.transfer_function is not None):
            if self.diagnostics.get("intensity_definition") != "coherent-magnitude-squared":
                raise ValueError("ForwardResult simultaneous coherent field/intensity requires an explicit coherent-magnitude-squared definition")
        if self.modes is not None:
            from .forward_modes import ModeGrid
            if not isinstance(self.modes, ModeGrid):
                raise TypeError("ForwardResult modes require a typed canonical ModeGrid")
            self.modes.validate()
            if not np.array_equal(self.modes.frequencies_hz, frequencies):
                raise ValueError("ForwardResult modal frequency coordinates differ from result coordinates")
        if self.arrivals is not None:
            from .forward_arrivals import ArrivalGrid
            if not isinstance(self.arrivals, ArrivalGrid):
                raise TypeError("ForwardResult arrivals require a typed canonical ArrivalGrid")
            self.arrivals.validate()
            arrival_axes = axes if "frequency" in axes else ("frequency",) + axes
            if self.arrivals.axes != arrival_axes:
                raise ValueError("ForwardResult arrival axes disagree with field axes")
            for name in arrival_axes:
                expected_coordinate = frequencies if name == "frequency" else coordinates[name]
                if not np.array_equal(self.arrivals.coordinates[name], expected_coordinate):
                    raise ValueError(f"ForwardResult arrival {name} coordinates differ from result coordinates")
        if self.rays is not None:
            from .forward_rays import RayGrid,SOURCE_AXES
            from .forward_ray_geometry import RayGeometryGrid
            from .forward_ray_geometry2d import RayGeometryGrid2D,SOURCE_AXES_2D
            if isinstance(self.rays,(RayGrid,RayGeometryGrid,RayGeometryGrid2D)):
                self.rays.validate()
                if isinstance(self.rays,RayGeometryGrid2D) and any(name in axes for name in ("source_x","source_y","bearing")):
                    raise ValueError("2D ray geometry cannot describe 3D source or bearing axes")
                ray_axes=SOURCE_AXES_2D if isinstance(self.rays,RayGeometryGrid2D) else SOURCE_AXES
                for name in ray_axes:
                    expected_coordinate=frequencies if name=="frequency" else coordinates[name]
                    if expected_coordinate is None or not np.array_equal(self.rays.coordinates[name],expected_coordinate):
                        raise ValueError(f"ForwardResult ray {name} coordinates differ from result coordinates")
            elif self.model_id in {"native-bellhop3d","at-bellhop3d","at-bellhop-2d"}:
                raise TypeError("Canonical AT and native 3D rays require a typed ray grid")
        for deriv_name, deriv_values in (("jacobian", self.jacobian), ("sensitivity", self.sensitivity)):
            if deriv_values is None:
                continue
            deriv_array = np.asarray(deriv_values)
            if deriv_array.ndim < 1 or not np.issubdtype(deriv_array.dtype, np.number) or not np.isfinite(deriv_array).all():
                raise ValueError(f"ForwardResult {deriv_name} must be a non-empty finite numeric array")
        if request is not None:
            outputs = {ForwardOutput.PRESSURE: self.pressure, ForwardOutput.TRANSFER_FUNCTION: self.transfer_function,
                       ForwardOutput.TL: self.transmission_loss_db, ForwardOutput.INTENSITY: self.intensity,
                       ForwardOutput.ARRIVALS: self.arrivals, ForwardOutput.MODES: self.modes, ForwardOutput.RAYS: self.rays,
                       ForwardOutput.JACOBIAN: self.jacobian, ForwardOutput.SENSITIVITY: self.sensitivity}
            missing = [name.value for name in request.outputs if outputs[name] is None]
            if missing:
                raise ForwardCapabilityError(f"{self.model_id} did not deliver requested outputs: {', '.join(sorted(missing))}")
        return self


class ForwardModel(ABC):
    """Model-neutral interface for native and legacy-backed forward models."""

    model_id: str

    @property
    def field_output_controls(self):
        from .field_resources import DEFAULT_FIELD_OUTPUT_CONTROLS
        return getattr(self,"_field_output_controls",DEFAULT_FIELD_OUTPUT_CONTROLS)

    def set_field_output_controls(self,controls):
        """Configure reversible delivery limits without copying solver state."""
        from .field_resources import FieldOutputControls
        if not isinstance(controls,FieldOutputControls):raise TypeError("field_output_controls requires FieldOutputControls")
        self._field_output_controls=controls
        return self

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        run = cls.__dict__.get("run")
        if run is not None and not getattr(run, "__isabstractmethod__", False):
            from .execution import record_execution
            cls.run = record_execution(run)

    @property
    @abstractmethod
    def capabilities(self) -> frozenset[ForwardOutput]:
        """Output families this model can satisfy through the canonical API."""

    def supports(self, request: ForwardRequest) -> bool:
        return request.outputs.issubset(self.capabilities)

    @abstractmethod
    def run(self, scenario: ForwardScenario, request: ForwardRequest) -> ForwardResult:
        """Run a validated canonical scenario and return canonical outputs."""

    def prepare(
        self,
        scenario: ForwardScenario,
        request: ForwardRequest,
        *,
        parameter_paths: Iterable[str] = (),
    ) -> "PreparedForwardSession":
        """Bind a canonical scenario, request, and optional parameter paths for repeated evaluation."""

        return PreparedForwardSession(
            model=self,
            scenario=scenario,
            request=request,
            parameter_paths=tuple(str(path) for path in parameter_paths),
        )


def _split_scenario_path(path: str) -> tuple[tuple[str, int | None], ...]:
    import re

    part_re = re.compile(r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?:\[(?P<index>\d+)\])?")
    if not path:
        raise ValueError("parameter paths must not be empty")
    normalized = path
    if normalized.startswith("geometry.source."):
        normalized = normalized[len("geometry."):]
    elif normalized.startswith("geometry.receivers."):
        normalized = normalized[len("geometry."):]
    elif normalized == "frequency":
        normalized = "frequency_hz"
    segments: list[tuple[str, int | None]] = []
    for piece in normalized.split("."):
        match = part_re.fullmatch(piece)
        if match is None:
            raise ValueError(f"invalid scenario parameter path {path!r}")
        index = match.group("index")
        segments.append((match.group("name"), None if index is None else int(index)))
    return tuple(segments)


def _resolve_scenario_path(target: Any, segments: tuple[tuple[str, int | None], ...]) -> Any:
    current = target
    for name, index in segments:
        current = current[name] if isinstance(current, Mapping) else getattr(current, name)
        if index is not None:
            current = current[index]
    return current


def _assign_scenario_path(target: Any, segments: tuple[tuple[str, int | None], ...], value: float) -> Any:
    current = target
    for name, index in segments[:-1]:
        current = current[name] if isinstance(current, Mapping) else getattr(current, name)
        if index is not None:
            current = current[index]
    name, index = segments[-1]
    if index is None:
        if isinstance(current, dict):
            current[name] = value
        elif isinstance(current, ForwardScenario) and name == "frequency_hz":
            return replace(current, frequency_hz=value)
        else:
            setattr(current, name, value)
        return target
    container = current[name] if isinstance(current, Mapping) else getattr(current, name)
    if isinstance(container, tuple):
        items = list(container)
        items[index] = value
        updated_tuple = tuple(items)
        if isinstance(current, ForwardScenario):
            return replace(current, **{name: updated_tuple})
        setattr(current, name, updated_tuple)
    else:
        container[index] = value
    return target


class PreparedForwardSession:
    """Reusable bound forward-evaluation session avoiding repeated scenario/provider reconstruction."""

    def __init__(
        self,
        model: ForwardModel,
        scenario: ForwardScenario,
        request: ForwardRequest,
        *,
        parameter_paths: Iterable[str] = (),
    ) -> None:
        scenario.validate_coordinates()
        self.model = model
        self.base_scenario = deepcopy(scenario)
        self.request = request
        paths = tuple(str(path) for path in parameter_paths)
        if len(set(paths)) != len(paths):
            raise ValueError("PreparedForwardSession parameter_paths must be unique")
        self.parameter_paths = paths
        self._compiled_segments = tuple(_split_scenario_path(path) for path in paths)
        for segments in self._compiled_segments:
            _resolve_scenario_path(self.base_scenario, segments)

    def evaluate(
        self, values: Iterable[float] | Mapping[str, float] = ()
    ) -> ForwardResult:
        """Evaluate the bound forward model with optional scalar parameter updates."""

        if isinstance(values, Mapping):
            ordered = [float(values[path]) for path in self.parameter_paths]
            if set(values.keys()) != set(self.parameter_paths):
                raise ValueError("parameter mapping keys must match prepared parameter_paths")
        else:
            ordered = [float(v) for v in values]
            if len(ordered) != len(self.parameter_paths):
                raise ValueError("parameter vector length does not match prepared parameter_paths")
        if ordered and not np.all(np.isfinite(ordered)):
            raise ValueError("prepared parameter values must be finite scalars")

        scenario = deepcopy(self.base_scenario)
        for segments, value in zip(self._compiled_segments, ordered):
            scenario = _assign_scenario_path(scenario, segments, value)
        # Keep RunGrid synchronized if receiver coordinates were mutated.
        scenario = replace(
            scenario,
            run_grid=RunGrid.from_sequences(
                scenario.receivers.ranges,
                scenario.receivers.depths,
                scenario.receivers.bearings_deg,
            ),
        )
        return self.model.run(scenario, self.request)


class NativeBellhopForwardModel(ForwardModel):
    """Canonical C/I/S adapter over the existing native Bellhop field paths."""

    model_id = "native-bellhop-2d"
    def __init__(self, solver: BellhopConfig, *, mode_addition: str = "coherent", arrival_controls=None):
        from .solvers.bellhop.resources import beam_batch_size
        from .forward_arrivals import ArrivalControls
        if not isinstance(solver, BellhopConfig) or solver.type != "bellhop":
            raise ValueError("NativeBellhopForwardModel requires a BellhopConfig for 2D Bellhop")
        batch_size = beam_batch_size(solver.beam_batch_size)
        self._solver = deepcopy(solver)
        self._solver.beam_batch_size = batch_size
        self._mode_addition = field_addition(mode_addition)
        self._arrival_controls = arrival_controls if arrival_controls is not None else ArrivalControls()
        if not isinstance(self._arrival_controls, ArrivalControls):
            raise TypeError("arrival_controls requires ArrivalControls")
        if solver.beam_type == "geometric_gaussian_ray_centered":
            raise ForwardCapabilityError("Geometric Gaussian ray-centered fields are not implemented; no Cartesian fallback")
        if self._mode_addition != "coherent" and solver.beam_type == "simple_gaussian":
            raise ForwardCapabilityError("Simple Gaussian beams have no I/S field implementation; no Gaussian Cartesian fallback")

    @property
    def capabilities(self) -> frozenset[ForwardOutput]:
        arrivals = {ForwardOutput.ARRIVALS} if (self._solver.beam_type in {"default", "geometric_hat", "geometric_gaussian"}
            and self._solver.source_type == "point" and self._solver.receiver_grid == "rectilinear"
            and self._solver.beam_batch_size == 0) else set()
        return bellhop_field_capabilities(self._mode_addition) | {ForwardOutput.RAYS} | arrivals

    @classmethod
    def from_simulation_config(cls, config: SimulationConfig, *, mode_addition: str = "coherent", arrival_controls=None) -> "NativeBellhopForwardModel":
        if not isinstance(config.solver, BellhopConfig) or config.solver.type != "bellhop":
            raise ValueError("NativeBellhopForwardModel requires a Bellhop SimulationConfig")
        return cls(config.solver, mode_addition=mode_addition, arrival_controls=arrival_controls)

    @staticmethod
    def _ssp_representation(ssp):
        kinds = {"c-linear", "spline", "pchip", "n2-linear", "quad-2d", "analytic"}
        if ssp.type not in kinds:
            raise ForwardCapabilityError(f"Native 2D does not consume SSP type {ssp.type!r}")
        for key in ("x", "y", "z", "c"):
            if getattr(ssp, key) is not None:
                raise ForwardCapabilityError(f"Native 2D does not consume SSP.{key}")
        if ssp.type != "quad-2d":
            for key in ("ranges", "c_matrix"):
                if getattr(ssp, key) is not None:
                    raise ForwardCapabilityError(f"Native {ssp.type} does not consume SSP.{key}")
        if ssp.type == "analytic":
            if len(ssp.data):
                raise ForwardCapabilityError("Canonical analytic SSP requires data=[]; fixed Munk must not silently replace a sampled table. Raw legacy inputs remain available.")
            return {"kind":"analytic", "semantics":"fixed-analytic-munk",
                    "c0_mps":1500., "epsilon":.00737, "axis_depth_m":1300., "depth_scale_m":1300.}
        depths = np.asarray([p.depth for p in ssp.data])
        speeds = np.asarray([p.c for p in ssp.data])
        for label, values in (("depths", depths), ("speeds", speeds)):
            if values.ndim != 1 or len(values)<2 or not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values) or not np.isfinite(values).all():
                raise ValueError(f"Native SSP {label} require finite real node vectors")
        if np.any(np.diff(depths)<=0) or np.any(speeds<=0):
            raise ValueError("Native SSP depths must increase; speeds must be positive")
        if ssp.type != "quad-2d":
            return {"kind":ssp.type, "semantics":"depth-table", "depth_node_count":len(depths)}
        if ssp.ranges is None or ssp.c_matrix is None:
            raise ValueError("quad-2d requires ranges and c_matrix")
        ranges = np.asarray(ssp.ranges)
        matrix = np.asarray(ssp.c_matrix)
        if (ranges.ndim != 1 or ranges.size < 2 or not np.issubdtype(ranges.dtype, np.number)
                or np.iscomplexobj(ranges) or not np.isfinite(ranges).all() or np.any(np.diff(ranges)<=0)):
            raise ValueError("quad-2d ranges must be finite real strictly increasing coordinates")
        if (matrix.shape != (len(depths),len(ranges)) or not np.issubdtype(matrix.dtype, np.number)
                or np.iscomplexobj(matrix) or not np.isfinite(matrix).all() or np.any(matrix<=0)):
            raise ValueError("quad-2d c_matrix must be finite positive real depth-by-range values")
        if not np.array_equal(speeds, matrix[:,0]):
            raise ForwardCapabilityError("quad-2d sampled speeds must match the reference first c_matrix column")
        return {"kind":"quad-2d", "semantics":"depth-range-matrix", "matrix_shape":list(matrix.shape),
                "reference_range_m":float(ranges[0]), "reference_column":0}

    def run(self, scenario: ForwardScenario, request: ForwardRequest) -> ForwardResult:
        scenario.validate_coordinates()
        scenario = deepcopy(scenario)
        started = perf_counter()
        if scenario.run_grid.bearings_deg is not None:
            raise ForwardCapabilityError("Native Bellhop 2D does not consume 3D receiver bearings")
        if scenario.input_binding is not None:
            raise ForwardCapabilityError("Native Bellhop requires a scene-driven input, not a frozen replay binding")
        if scenario.source.x is not None or scenario.source.y is not None:
            raise ForwardCapabilityError("Native Bellhop 2D requires sources on the range origin; x/y are not consumed")
        environment = scenario.environment
        if any(point.density != 1.0 for point in environment.ssp.data):
            raise ForwardCapabilityError("Native Bellhop adapter does not consume non-unit water density")
        if (environment.absorption_model is not None or any(point.attenuation != 0 for point in environment.ssp.data)) and environment.ssp.type not in {"c-linear", "spline", "pchip", "n2-linear"}:
            raise ForwardCapabilityError("Native Bellhop path-integrated water loss requires a 1D C/S/P/N profile")
        ssp_representation = self._ssp_representation(environment.ssp)
        for boundary in (environment.surface, environment.bottom):
            if boundary.rms_roughness_m not in (None, 0.0):
                raise ForwardCapabilityError("Native Bellhop adapter does not consume boundary roughness")
            if boundary.bathymetry_3d is not None or boundary.altimetry_3d is not None:
                raise ForwardCapabilityError("Native Bellhop 2D does not consume 3D boundary grids")
        field_outputs = {ForwardOutput.PRESSURE, ForwardOutput.TRANSFER_FUNCTION, ForwardOutput.TL, ForwardOutput.INTENSITY}
        if self._solver.beam_batch_size and request.outputs == frozenset({ForwardOutput.RAYS}):
            raise ForwardCapabilityError("beam_batch_size applies to native 2D field synthesis, not rays-only requests")
        if request.outputs.intersection(field_outputs):
            if self._solver.receiver_grid != "rectilinear":
                raise ForwardCapabilityError("Native Bellhop canonical fields require a rectilinear receiver grid")
            if self._solver.beam_type.startswith("cerveny_") and self._solver.cerveny_component != "P":
                raise ForwardCapabilityError("Native Bellhop canonical pressure cannot represent Cerveny V/H components")
        if len(scenario.frequency_grid_hz) != 1:
            raise ForwardCapabilityError(
                "NativeBellhopForwardModel accepts one frequency; use create_forward_model('bellhop') for a frequency grid."
            )
        unsupported = request.outputs.difference(self.capabilities)
        if unsupported:
            requested = ", ".join(sorted(output.value for output in unsupported))
            raise ForwardCapabilityError(
                f"{self.model_id} does not provide requested outputs: {requested}"
            )

        config = SimulationConfig(
            project=scenario.name,
            frequency=float(scenario.frequency_hz),
            environment=deepcopy(scenario.environment),
            geometry=GeometryModel(
                source=deepcopy(scenario.source),
                receivers=ReceiverModel(
                    ranges=list(scenario.run_grid.ranges_m),
                    depths=list(scenario.run_grid.depths_m),
                ),
            ),
            solver=deepcopy(self._solver),
        )

        pressure = transfer_function = tl = rays = intensity = arrivals = None
        arrival_plan = None
        execution_receiver_grid = None
        if ForwardOutput.ARRIVALS in request.outputs:
            from .forward_arrivals import arrival_budget_plan
            if np.any(np.asarray(scenario.run_grid.ranges_m) <= 0):
                raise ForwardCapabilityError("Canonical point-source arrivals require strictly positive receiver ranges")
            arrival_plan = arrival_budget_plan((1, len(scenario.source.depths), len(scenario.run_grid.depths_m),
                len(scenario.run_grid.ranges_m)), self._arrival_controls, is_3d=False)
        beam_state_plans = []
        ray_source_groups = []
        if request.outputs.intersection(field_outputs):
            from pyacoustics.simulation import Simulation

            simulation = Simulation(config, mode="native")
            compute = {"coherent": simulation.compute_coherent_tl,
                       "incoherent": simulation.compute_incoherent_tl,
                       "semicoherent": simulation.compute_semicoherent_tl}[self._mode_addition]
            # Numerical kernels require increasing axes. Preserve canonical
            # order and repeated requests by restoring the exact index map.
            execution_ranges, range_indices = np.unique(scenario.run_grid.ranges_m, return_inverse=True)
            execution_depths, depth_indices = np.unique(scenario.run_grid.depths_m, return_inverse=True)
            execution_receiver_grid = {"ranges_m": execution_ranges.tolist(), "depths_m": execution_depths.tolist(),
                                       "range_indices": range_indices.tolist(), "depth_indices": depth_indices.tolist()}
            compute(r_grid=execution_ranges, z_grid=execution_depths)
            if self._mode_addition == "coherent":
                raw, _, _ = simulation._coherent_pressure_cache
                beam_state_plans = simulation._coherent_ray_state_plan_cache
            else:
                raw, _, _ = getattr(simulation, f"_{self._mode_addition}_intensity_cache")
                beam_state_plans = simulation._intensity_ray_state_plan_cache
            values = np.asarray(raw)
            if not np.isfinite(values).all():
                raise FloatingPointError("Native Bellhop returned nonfinite field values")
            if self._mode_addition == "coherent" and not np.iscomplexobj(values):
                raise TypeError("Native Bellhop coherent field requires complex pressure")
            if self._mode_addition != "coherent" and (np.iscomplexobj(values) or np.any(values < 0)):
                raise FloatingPointError("Native Bellhop intensity must be real and nonnegative")
            if values.ndim == 2:
                values = values[np.newaxis, :, :]
            # Simulation is (source, range, depth); canonical fields retain
            # (source, depth, range), including single-source results.
            values = values.transpose(0, 2, 1)
            values = values[:, depth_indices, :][:, :, range_indices]
            if self._mode_addition == "coherent":
                pressure = values
                tl = -20.0 * np.log10(np.maximum(np.abs(pressure), 1e-15))
                transfer_function = pressure.copy()
                if ForwardOutput.INTENSITY in request.outputs:
                    intensity = np.abs(pressure)**2
            else:
                intensity = values
                tl = -10.0 * np.log10(np.maximum(intensity, 1e-30))

        if ForwardOutput.RAYS in request.outputs:
            from pyacoustics.simulation import Simulation

            ray_simulation = Simulation(config, mode="native")
            rays = ray_simulation.run()
            ray_source_groups = ray_simulation._ray_source_groups

        if ForwardOutput.ARRIVALS in request.outputs:
            from .forward_arrivals import ArrivalGrid, AXES_2D, compute_arrival_slice
            arrivals = ArrivalGrid(compute_arrival_slice(config, self._arrival_controls)[None, ...], AXES_2D,
                {"frequency": np.asarray([scenario.frequency_hz]), "source_depth": np.asarray(scenario.source.depths),
                 "receiver_depth": np.asarray(scenario.run_grid.depths_m), "range": np.asarray(scenario.run_grid.ranges_m)},
                "native Bellhop AT point-source arrival coefficient; includes 1/sqrt(receiver range) geometric scaling",
                "complex reflection/caustic phase; carrier and volume loss retained in complex delay_s",
                self._arrival_controls.max_arrivals)

        from .models import scenario_fingerprint

        return ForwardResult(
            model_id=self.model_id,
            frequency_hz=float(scenario.frequency_hz),
            source_depths_m=np.asarray(scenario.source.depths, dtype=np.float64),
            receiver_depths_m=np.asarray(scenario.run_grid.depths_m, dtype=np.float64),
            ranges_m=np.asarray(scenario.run_grid.ranges_m, dtype=np.float64),
            pressure=pressure if ForwardOutput.PRESSURE in request.outputs else None,
            transfer_function=(
                transfer_function
                if ForwardOutput.TRANSFER_FUNCTION in request.outputs
                else None
            ),
            transmission_loss_db=tl if ForwardOutput.TL in request.outputs else None,
            intensity=intensity if ForwardOutput.INTENSITY in request.outputs else None,
            rays=rays,
            arrivals=arrivals,
            frequencies_hz=np.asarray([scenario.frequency_hz], dtype=np.float64),
            diagnostics={
                "pressure_reference": "unit-amplitude continuous-wave source",
                "legacy_format": None,
                "native_solver": "PyBellhop",
                "source_coordinate_precision": "native float64; no implicit AT float32 quantization",
                "ssp_representation": ssp_representation,
                "ray_source_groups": ray_source_groups,
                "arrival_budget_plan": arrival_plan,
                "field_execution_receiver_grid": execution_receiver_grid,
                "arrival_possibly_truncated_cells": arrivals.possibly_truncated_cells if arrivals is not None else [],
                "arrival_grouping": "backend phase/delay grouping and strongest-path cap; no field reconstructed from arrivals",
                "mode_addition": self._mode_addition,
                "phase_convention": "model-native" if self._mode_addition == "coherent" else "not-defined-for-intensity",
                "intensity_definition": "coherent-magnitude-squared" if self._mode_addition == "coherent"
                else f"{self._mode_addition}-beam-sum",
                "intensity_reference": "unit-source squared response; not W/m^2 power flux",
                "beam_state_plans": beam_state_plans,
                "beam_batch_size": self._solver.beam_batch_size,
                "resource_budget_scope": "native 2D field beam arrays; excludes raw rays and process RSS",
                "transmission_loss_floor_db": 300.0,
                "transmission_loss_pressure_floor": 1.0e-15,
                "transmission_loss_intensity_floor": 1.0e-30,
                "floor_count": (int(np.count_nonzero(np.abs(pressure) < 1e-15)) if pressure is not None
                                else int(np.count_nonzero(intensity < 1e-30)) if intensity is not None else 0),
            },
            provenance={
                "adapter": "NativeBellhopForwardModel",
                "execution_mode": "native",
                "solver": "PyBellhop",
                "controls": asdict(self._solver),
                "mode_addition": self._mode_addition,
                "scenario_sha256": scenario_fingerprint(scenario),
                "arrival_controls": asdict(self._arrival_controls) if arrivals is not None else None,
                "runtime_s": perf_counter() - started,
            },
        ).validate(request)
