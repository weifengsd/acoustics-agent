"""Load SAGA compatibility inputs without depending on ``inversion-agent``.

The module deliberately preserves the legacy record parser as an adapter
boundary. It does not claim that every SAGA physical feature is representable
by the current public scene schema yet.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from pyacoustics.forward import ForwardScenario
from pyacoustics.schema import EnvironmentModel

from .adapters import SAGAExecutionSpec, SAGALegacyForwardModel, SAGAResponseKind, _content_sha256
from .eof import EofBasis, parse_eof_text
from ..gama import GamaForwardModel, parse_gama_records
from .legacy_io import LegacyInput, parse_legacy_input, parse_parameter_block
from ..oases import (
    OasrForwardModel,
    OastForwardModel,
    parse_oasr_records,
    parse_oast_records,
)
from ..orca import OrcaForwardModel, parse_orca_records
from .parameters import ParameterSpace
from ..popp import PoppForwardModel, parse_popp_records
from ..prosim import ProsimForwardModel, parse_prosim_records
from ..ramgeo import RamGeoForwardModel, parse_ramgeo_records
from ..snap import SnapForwardModel, parse_snap_records
from ..snaprd import SnapRdForwardModel, parse_snaprd_records
from ..tpem import TpemForwardModel, parse_tpem_records


@dataclass(frozen=True)
class SAGACase:
    """Parsed model-specific SAGA input and its deterministic run state."""

    model_id: str
    source: Path
    legacy: LegacyInput
    environment: Any
    parameters: ParameterSpace
    model_factory: Callable[[Any, ParameterSpace], Any]
    response_kind: SAGAResponseKind
    eof_basis: EofBasis | None = None

    def midpoint_values(self) -> np.ndarray:
        """Return the historical deterministic midpoint/EOF start vector."""

        values = np.empty(len(self.parameters.parameters), dtype=np.float64)
        for index, spec in enumerate(self.parameters.parameters):
            if spec.physical_index == 11 and self.eof_basis is not None:
                values[index] = self.eof_basis.starting_amplitudes[spec.layer_index - 1]
            else:
                values[index] = (spec.minimum + spec.maximum) / 2.0
        return values

    def predict(self, values: Sequence[float] | None = None) -> np.ndarray:
        """Evaluate in original SAGA response coordinates and units."""

        model = self.model_factory(self.environment, self.parameters)
        model.initialize()
        selected = self.midpoint_values() if values is None else values
        return np.asarray(model.predict(selected))

    def execution_spec(self, *, values: Sequence[float] | None = None) -> SAGAExecutionSpec:
        """Describe output coordinates for canonical pressure adaptation."""

        environment = self.environment if values is None else self.environment.with_parameters(self.parameters, values)
        frequencies = np.asarray(environment.frequencies, dtype=np.float64)
        kind = _response_kind(self.model_id, environment, self.response_kind)
        if self.model_id == "saga-tpem":
            frequencies = frequencies * 1e6
        if hasattr(environment, "source_depths"):
            sources = np.asarray(environment.source_depths, dtype=np.float64)
        elif hasattr(environment, "source_depth"):
            sources = np.asarray([environment.source_depth], dtype=np.float64)
        else:
            # Non-pressure models do not use source depth as a field coordinate.
            sources = np.asarray([0.0], dtype=np.float64)
        if hasattr(environment, "receiver_depths"):
            depths = np.asarray(environment.receiver_depths, dtype=np.float64)
        elif hasattr(environment, "receiver_heights"):
            depths = np.asarray(environment.receiver_heights, dtype=np.float64)
        else:
            depths = np.asarray([0.0], dtype=np.float64)
        if self.model_id == "saga-ramgeo":
            # Original SAGA labels u(INT(z/dz)) without adding the surface node.
            # Preserve predict() arrays, but canonical coordinates describe the
            # physical samples instead of retaining the one-cell label shift.
            depths = depths - environment.depth_step
        if hasattr(environment, "receiver_ranges_km"):
            ranges = np.asarray(environment.receiver_ranges_km, dtype=np.float64) * 1000.0
        elif hasattr(environment, "receiver_ranges"):
            ranges = np.asarray(environment.receiver_ranges, dtype=np.float64)
        elif hasattr(environment, "times"):
            ranges = np.asarray(environment.times, dtype=np.float64)
        else:
            ranges = np.asarray([0.0], dtype=np.float64)
        return SAGAExecutionSpec(
            model_id=self.model_id,
            response_kind=kind,
            frequencies_hz=frequencies,
            source_depths_m=sources,
            receiver_depths_m=depths,
            ranges_m=ranges,
            legacy_format="SAGA list-directed .dat",
            metadata={
                "legacy_input": str(self.source),
                "legacy_input_sha256": sha256(self.source.read_bytes()).hexdigest(),
                "legacy_environment_sha256": _content_sha256(environment),
                "response_representation": kind.value,
                "response_units": "dB" if kind in {
                    SAGAResponseKind.REFLECTION_LOSS_DB, SAGAResponseKind.REVERBERATION,
                    SAGAResponseKind.ELECTROMAGNETIC_GAIN_DB, SAGAResponseKind.CLUTTER_POWER_DB,
                } else "model-native normalization",
                "legacy_frequency_unit": "MHz" if self.model_id == "saga-tpem" else "Hz",
                **({"legacy_receiver_depth_labels_m":environment.receiver_depths.tolist(),
                    "receiver_depth_label_offset_m":-environment.depth_step,
                    "receiver_sampling":"SAGA labels mapped to physical depth nodes"}
                   if self.model_id == "saga-ramgeo" else {}),
            },
        )

    def to_forward_model(
        self, values: Sequence[float] | None = None
    ) -> SAGALegacyForwardModel:
        """Return a canonical-output adapter bound to this immutable case."""

        selected = self.midpoint_values() if values is None else values
        return SAGALegacyForwardModel(
            self.model_factory(deepcopy(self.environment), deepcopy(self.parameters)),
            selected,
            self.execution_spec(values=selected),
        )

    def bind_scenario(
        self, environment: EnvironmentModel, *, name: str | None = None,
        values: Sequence[float] | None = None,
    ) -> ForwardScenario:
        """Bind public scene metadata to this case's legacy-owned coordinates.

        ``environment`` is copied and sealed as descriptive metadata, not
        translated. Edits after binding are rejected by ``run``; explicitly
        rebinding changes only the description. Use a scene-driven model or a
        new legacy case/parameter vector to change the numerical environment.
        """

        selected = self.midpoint_values() if values is None else values
        return self.execution_spec(values=selected).bind_scenario(
            environment, parameter_values=selected, name=name or self.source.stem,
        )


@dataclass(frozen=True)
class _LoaderSpec:
    model_id: str
    parse_records: Callable[..., Any]
    model_factory: Callable[[Any, ParameterSpace], Any]
    response_kind: SAGAResponseKind
    three_indices: bool
    options_argument: bool = False
    complex_plane: bool = False


_LOADERS: dict[str, _LoaderSpec] = {
    "snap": _LoaderSpec("saga-snap", parse_snap_records, SnapForwardModel, SAGAResponseKind.COMPLEX_PRESSURE, False, True),
    "snaprd": _LoaderSpec("saga-snaprd", parse_snaprd_records, SnapRdForwardModel, SAGAResponseKind.COMPLEX_PRESSURE, True, True),
    "oast": _LoaderSpec("saga-oast", parse_oast_records, OastForwardModel, SAGAResponseKind.COMPLEX_PRESSURE, False, True),
    "oasr": _LoaderSpec("saga-oasr", parse_oasr_records, OasrForwardModel, SAGAResponseKind.REFLECTION_LOSS_DB, False),
    "orca": _LoaderSpec("saga-orca", parse_orca_records, OrcaForwardModel, SAGAResponseKind.COMPLEX_PRESSURE, True, True),
    "prosim": _LoaderSpec("saga-prosim", parse_prosim_records, ProsimForwardModel, SAGAResponseKind.COMPLEX_PRESSURE, True, True),
    "popp": _LoaderSpec("saga-popp", parse_popp_records, PoppForwardModel, SAGAResponseKind.REVERBERATION, False, True),
    "gama": _LoaderSpec("saga-gama", parse_gama_records, GamaForwardModel, SAGAResponseKind.COMPLEX_PRESSURE, True, True),
    "ramgeo": _LoaderSpec(
        "saga-ramgeo",
        parse_ramgeo_records,
        lambda env, params: RamGeoForwardModel(env, params, legacy_depth_offset=True),
        SAGAResponseKind.COMPLEX_PRESSURE,
        True,
    ),
    "tpem": _LoaderSpec("saga-tpem", parse_tpem_records, TpemForwardModel, SAGAResponseKind.ELECTROMAGNETIC_FIELD, True),
}


def _response_kind(model_id, environment, default):
    if model_id == "saga-tpem":
        if environment.options.clutter_power:
            return SAGAResponseKind.CLUTTER_POWER_DB
        if environment.field_type == 0:
            return SAGAResponseKind.ELECTROMAGNETIC_GAIN_DB
        return SAGAResponseKind.ELECTROMAGNETIC_FIELD
    return default


def load_saga_case(
    model: str,
    path: str | Path,
    *,
    eof_path: str | Path | None = None,
    complex_plane: bool | None = None,
) -> SAGACase:
    """Load a SAGA input for one of SNAP/OASES/ORCA/GAMA/RAMGeo families."""

    key = model.lower()
    if key not in _LOADERS:
        available = ", ".join(sorted(_LOADERS))
        raise ValueError(f"unknown SAGA model {model!r}; choose one of {available}")
    spec = _LOADERS[key]
    source = Path(path).expanduser().resolve()
    legacy = parse_legacy_input(source.read_text(encoding="utf-8", errors="ignore"))
    if key == "prosim":
        parsed = spec.parse_records(
            legacy.model_records,
            legacy.header.options,
            complex_plane=(source.parent.name.lower() == "cprosim" if complex_plane is None else complex_plane),
        )
    elif spec.options_argument:
        parsed = spec.parse_records(legacy.model_records, legacy.header.options)
    else:
        parsed = spec.parse_records(legacy.model_records)
    parameters, _ = parse_parameter_block(
        legacy.model_records,
        parsed.next_record,
        three_indices=spec.three_indices,
        priors=legacy.header.options.iopt[23] == 1,
    )
    environment = parsed.environment
    basis = None
    if legacy.header.options.iopt[17] == 1 or eof_path is not None:
        basis_source = Path(eof_path).expanduser().resolve() if eof_path else source.with_suffix(".eof")
        if not basis_source.is_file():
            raise FileNotFoundError(f"SAGA EOF file not found: {basis_source}")
        basis = parse_eof_text(
            basis_source.read_text(encoding="utf-8", errors="ignore"),
            three_indices=spec.three_indices,
        )
        environment = environment.with_eof_basis(basis)
    return SAGACase(
        model_id=spec.model_id,
        source=source,
        legacy=legacy,
        environment=environment,
        parameters=parameters,
        model_factory=spec.model_factory,
        response_kind=_response_kind(spec.model_id, environment, spec.response_kind),
        eof_basis=basis,
    )


def load_snap_case(path: str | Path, **kwargs: Any) -> SAGACase:
    return load_saga_case("snap", path, **kwargs)


def load_snaprd_case(path: str | Path, **kwargs: Any) -> SAGACase:
    return load_saga_case("snaprd", path, **kwargs)


def load_oast_case(path: str | Path, **kwargs: Any) -> SAGACase:
    return load_saga_case("oast", path, **kwargs)


def load_orca_case(path: str | Path, **kwargs: Any) -> SAGACase:
    return load_saga_case("orca", path, **kwargs)


def load_gama_case(path: str | Path, **kwargs: Any) -> SAGACase:
    return load_saga_case("gama", path, **kwargs)


def load_ramgeo_case(path: str | Path, **kwargs: Any) -> SAGACase:
    return load_saga_case("ramgeo", path, **kwargs)


def load_prosim_case(path: str | Path, **kwargs: Any) -> SAGACase:
    return load_saga_case("prosim", path, **kwargs)


def load_popp_case(path: str | Path, **kwargs: Any) -> SAGACase:
    return load_saga_case("popp", path, **kwargs)


def load_tpem_case(path: str | Path, **kwargs: Any) -> SAGACase:
    return load_saga_case("tpem", path, **kwargs)
