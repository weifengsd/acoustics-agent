"""Canonical output adapters for the native SAGA solver ports.

SAGA records encode solver-specific environmental detail that cannot yet be
losslessly reconstructed from the public :mod:`pyacoustics.forward` scene.
This module therefore treats an initialized legacy model as the compatibility
input boundary and normalizes its response into the public result contract.
The adapter never relabels reflection, reverberation, or EM fields as acoustic
pressure.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from hashlib import sha256
import json
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from pyacoustics.forward import (
    ForwardCapabilityError,
    ForwardModel,
    ForwardOutput,
    ForwardRequest,
    ForwardResult,
    ForwardScenario,
    RunGrid,
)
from pyacoustics.schema import EnvironmentModel, ReceiverModel, SourceModel


def _content_sha256(value: Any) -> str:
    """Hash dataclass/NumPy input state without reading external references."""

    def encode(item):
        if is_dataclass(item):
            return asdict(item)
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, complex):
            return {"real": item.real, "imag": item.imag}
        raise TypeError(f"Cannot fingerprint input type {type(item).__name__}")

    return sha256(json.dumps(value, default=encode, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


class _LegacyPredictor(Protocol):
    """Small common surface shared by the migrated SAGA model classes."""

    def initialize(self) -> None: ...

    def predict(self, parameters: Sequence[float]) -> np.ndarray: ...


class SAGAResponseKind(str, Enum):
    """Physical meaning retained from the SAGA model family."""

    COMPLEX_PRESSURE = "complex_pressure"
    REFLECTION_COEFFICIENT = "reflection_coefficient"
    REFLECTION_LOSS_DB = "reflection_loss_db"
    REVERBERATION = "reverberation"
    ELECTROMAGNETIC_FIELD = "electromagnetic_field"
    ELECTROMAGNETIC_GAIN_DB = "electromagnetic_negative_path_loss_db"
    CLUTTER_POWER_DB = "clutter_power_db"


@dataclass(frozen=True)
class SAGAExecutionSpec:
    """Coordinates and provenance of an already-parsed SAGA execution."""

    model_id: str
    response_kind: SAGAResponseKind
    frequencies_hz: np.ndarray
    source_depths_m: np.ndarray
    receiver_depths_m: np.ndarray
    ranges_m: np.ndarray
    legacy_format: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "frequencies_hz",
            "source_depths_m",
            "receiver_depths_m",
            "ranges_m",
        ):
            values = np.asarray(getattr(self, name), dtype=np.float64)
            if values.ndim != 1 or values.size == 0:
                raise ValueError(f"{name} must be a non-empty one-dimensional array")
            if not np.isfinite(values).all():
                raise ValueError(f"{name} must contain finite coordinates")
            snapshot = values.copy()
            snapshot.setflags(write=False)
            object.__setattr__(self, name, snapshot)
        if np.any(self.frequencies_hz <= 0):
            raise ValueError("frequencies_hz must be positive")
        if self.response_kind is SAGAResponseKind.COMPLEX_PRESSURE and self.source_depths_m.size != 1:
            raise ValueError("SAGA legacy fields contain one selected source per execution")

    def bind_scenario(
        self, environment: EnvironmentModel, *, parameter_values: Sequence[float], name: str = "legacy-replay"
    ) -> ForwardScenario:
        """Bind descriptive metadata without constructing a numerical solver."""

        parameters = tuple(float(value) for value in parameter_values)
        if not np.isfinite(parameters).all():
            raise ValueError("Legacy parameter values must be finite")
        description = deepcopy(environment)
        execution_digest = _content_sha256({"execution": self, "parameters": parameters})
        return ForwardScenario(
            environment=description,
            source=SourceModel(depths=self.source_depths_m.tolist()),
            receivers=ReceiverModel(ranges=self.ranges_m.tolist(), depths=self.receiver_depths_m.tolist()),
            frequency_hz=float(self.frequencies_hz[0]),
            frequencies_hz=tuple(self.frequencies_hz.tolist()),
            run_grid=RunGrid.from_sequences(self.ranges_m, self.receiver_depths_m),
            name=name,
            input_binding=_content_sha256({"execution_sha256": execution_digest,
                                            "environment_description_sha256": _content_sha256(description)}),
        )


class SAGALegacyForwardModel(ForwardModel):
    """Expose a frozen legacy SAGA pressure run via :class:`ForwardModel`.

    ``bind_scenario`` explicitly acknowledges that the public environment is a
    description, not a solver input. A changed description or a different
    execution is rejected before initialization. This is a replay boundary,
    not a lossless canonical-to-legacy scene compiler.
    """

    _capabilities = frozenset(
        {
            ForwardOutput.PRESSURE,
            ForwardOutput.TRANSFER_FUNCTION,
            ForwardOutput.TL,
        }
    )

    def __init__(
        self,
        legacy_model: _LegacyPredictor,
        parameter_values: Sequence[float],
        execution: SAGAExecutionSpec,
    ) -> None:
        self._legacy_model = legacy_model
        self._parameter_values = tuple(float(value) for value in parameter_values)
        if not np.isfinite(self._parameter_values).all():
            raise ValueError("Legacy parameter values must be finite")
        self._execution = deepcopy(execution)
        for name in ("frequencies_hz", "source_depths_m", "receiver_depths_m", "ranges_m"):
            getattr(self._execution, name).setflags(write=False)
        self._execution_sha256 = _content_sha256({
            "execution": self._execution, "parameters": self._parameter_values,
        })
        self.model_id = execution.model_id
        self._initialized = False

    @property
    def execution(self) -> SAGAExecutionSpec:
        """Return an isolated coordinate/provenance snapshot."""

        return deepcopy(self._execution)

    def _binding(self, environment: EnvironmentModel) -> str:
        return _content_sha256({"execution_sha256": self._execution_sha256,
                                "environment_description_sha256": _content_sha256(environment)})

    def bind_scenario(self, environment: EnvironmentModel, *, name: str = "legacy-replay") -> ForwardScenario:
        """Acknowledge a descriptive environment and return a sealed replay."""

        return self._execution.bind_scenario(environment, parameter_values=self._parameter_values, name=name)

    @property
    def capabilities(self) -> frozenset[ForwardOutput]:
        if self._execution.response_kind is SAGAResponseKind.COMPLEX_PRESSURE:
            return self._capabilities
        return frozenset()

    def _validate_scenario(self, scenario: ForwardScenario) -> None:
        expected_frequency = self._execution.frequencies_hz
        actual_frequency = np.asarray(scenario.frequency_grid_hz, dtype=np.float64)
        if not np.array_equal(actual_frequency, expected_frequency):
            raise ValueError(
                "SAGA legacy adapter requires a scenario whose frequency grid "
                "matches the parsed legacy case"
            )
        for label, actual, expected in (
            ("source depths", scenario.source.depths, self._execution.source_depths_m),
            ("receiver depths", scenario.run_grid.depths_m, self._execution.receiver_depths_m),
            ("receiver ranges", scenario.run_grid.ranges_m, self._execution.ranges_m),
        ):
            actual = np.asarray(actual, dtype=np.float64)
            if actual.shape != expected.shape or not np.array_equal(actual, expected):
                raise ValueError(
                    f"SAGA legacy adapter requires matching {label}; "
                    "construct a new legacy case to change the physical scene"
                )
        scenario.validate_coordinates()
        if scenario.run_grid.bearings_deg is not None:
            raise ForwardCapabilityError("Legacy 2D replay does not consume receiver bearings")
        if any(getattr(scenario.source, key) is not None for key in ("x", "y", "beam_pattern")):
            raise ForwardCapabilityError("Legacy replay does not consume public source x/y/beam_pattern")
        if scenario.input_binding != self._binding(scenario.environment):
            raise ForwardCapabilityError(
                "Legacy replay requires an unchanged bound description; call bind_scenario() "
                "to acknowledge descriptive metadata, or create a scene-driven model to change physics"
            )

    def run(self, scenario: ForwardScenario, request: ForwardRequest) -> ForwardResult:
        spec = self._execution
        unsupported = request.outputs.difference(self.capabilities)
        if unsupported:
            requested = ", ".join(sorted(output.value for output in unsupported))
            if spec.response_kind is not SAGAResponseKind.COMPLEX_PRESSURE:
                raise ForwardCapabilityError(
                    f"{self.model_id} produces {spec.response_kind.value}; "
                    f"it cannot provide canonical acoustic outputs: {requested}"
                )
            raise ForwardCapabilityError(
                f"{self.model_id} does not provide requested outputs: {requested}"
            )
        self._validate_scenario(scenario)
        if not self._initialized:
            self._legacy_model.initialize()
            self._initialized = True
        raw = np.asarray(
            self._legacy_model.predict(self._parameter_values), dtype=np.complex128
        )
        expected_shape = (
            spec.frequencies_hz.size,
            spec.receiver_depths_m.size,
            spec.ranges_m.size,
        )
        if raw.shape != expected_shape:
            raise ValueError(
                f"{self.model_id} returned {raw.shape}, expected legacy field "
                f"shape {expected_shape} (frequency, receiver_depth, range)"
            )
        if not np.isfinite(raw).all():
            raise ValueError(f"{self.model_id} returned nonfinite complex pressure")
        # SAGA stores one selected source per field. Insert that source axis so
        # downstream consumers always know exactly which dimensions they hold.
        field = raw[:, np.newaxis, :, :]
        pressure_floor = 1.0e-15
        tl = -20.0 * np.log10(np.maximum(np.abs(field), pressure_floor))
        return ForwardResult(
            model_id=self.model_id,
            frequency_hz=float(spec.frequencies_hz[0]),
            frequencies_hz=spec.frequencies_hz.copy(),
            source_depths_m=spec.source_depths_m.copy(),
            receiver_depths_m=spec.receiver_depths_m.copy(),
            ranges_m=spec.ranges_m.copy(),
            pressure=field if ForwardOutput.PRESSURE in request.outputs else None,
            transfer_function=(
                field.copy()
                if ForwardOutput.TRANSFER_FUNCTION in request.outputs
                else None
            ),
            transmission_loss_db=(
                tl if ForwardOutput.TL in request.outputs else None
            ),
            field_axes=("frequency", "source_depth", "receiver_depth", "range"),
            diagnostics={
                **deepcopy(dict(spec.metadata)),
                "pressure_reference": "SAGA model-specific source normalization",
                "transmission_loss_floor_db": 300.0,
                "transmission_loss_pressure_floor": pressure_floor,
                "floor_count": int(np.count_nonzero(np.abs(field) < pressure_floor)),
                "response_kind": spec.response_kind.value,
                "public_environment_role": "frozen description, not solver input",
            },
            provenance={
                "adapter": "SAGALegacyForwardModel",
                "adapter_version": "legacy-replay-1",
                "parameter_values": list(self._parameter_values),
                "legacy_format": spec.legacy_format,
                "input_boundary": "parsed SAGA legacy case",
                "output_boundary": "pyacoustics.forward.ForwardResult",
                "execution_sha256": self._execution_sha256,
                "environment_description_sha256": _content_sha256(scenario.environment),
                "input_binding": scenario.input_binding,
            },
        ).validate(request)
