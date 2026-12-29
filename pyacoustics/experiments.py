"""Reproducible, caller-driven forward experiments for external Python scripts.

This module intentionally runs deterministic samples only. Sampling,
uncertainty aggregation, optimisation, and communication/BER calculations are
application responsibilities and do not belong in numerical solver kernels.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from hashlib import sha256
import json
from typing import Any, Iterable, Mapping

import numpy as np

from pyacoustics import __version__
from pyacoustics.forward import (
    ForwardRequest,
    ForwardResult,
    ForwardScenario,
    NativeBellhopForwardModel,
    RunGrid,
)
from pyacoustics.schema import (
    BellhopConfig,
    BoundaryCondition,
    EnvironmentModel,
    ReceiverModel,
    SourceModel,
    SSPLayer,
    SSPModel,
)


EXPERIMENT_CONTRACT_VERSION = "acoustics-agent-experiment/v1"


def _json_value(value: Any) -> Any:
    if is_dataclass(value):
        return _json_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _default_bellhop_config() -> BellhopConfig:
    return BellhopConfig(
        angles=(-20.0, 20.0),
        num_beams=121,
        step_size=0.0,
        beam_type="default",
    )


@dataclass(frozen=True)
class ForwardExperimentSample:
    """One deterministic environment realization for a forward experiment.

    A summer profile and thermocline are represented by the supplied
    ``environment.ssp`` data. Bottom density, speeds, attenuation, and boundary
    type remain in ``environment.bottom``. The caller chooses all sample values.
    """

    sample_id: str
    environment: EnvironmentModel
    frequency_hz: float
    source_depths_m: tuple[float, ...]
    receiver_depths_m: tuple[float, ...]
    ranges_m: tuple[float, ...]
    bellhop: BellhopConfig = field(default_factory=_default_bellhop_config)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.sample_id:
            raise ValueError("ForwardExperimentSample sample_id must not be empty")
        if self.frequency_hz <= 0.0:
            raise ValueError("ForwardExperimentSample frequency_hz must be positive")
        if not self.source_depths_m:
            raise ValueError("ForwardExperimentSample requires at least one source depth")
        if not self.environment.ssp.data:
            raise ValueError("ForwardExperimentSample requires at least one SSP layer")
        if any(float(value) < 0.0 for value in self.source_depths_m):
            raise ValueError("ForwardExperimentSample source depths must be non-negative")
        RunGrid.from_sequences(self.ranges_m, self.receiver_depths_m)
        if not isinstance(self.bellhop, BellhopConfig) or self.bellhop.type != "bellhop":
            raise ValueError("ForwardExperimentSample bellhop must be a BellhopConfig")

    @classmethod
    def from_profile(
        cls,
        *,
        sample_id: str,
        ssp_layers: Iterable[SSPLayer],
        bottom: BoundaryCondition,
        frequency_hz: float,
        source_depths_m: Iterable[float],
        receiver_depths_m: Iterable[float],
        ranges_m: Iterable[float],
        ssp_type: str = "spline",
        surface: BoundaryCondition | None = None,
        absorption_model: str | None = None,
        bellhop: BellhopConfig | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "ForwardExperimentSample":
        """Build a 1D profile sample without requiring a YAML configuration.

        The profile points should include the thermocline structure directly;
        callers retain responsibility for generating seasonal or uncertain draws.
        """

        return cls(
            sample_id=sample_id,
            environment=EnvironmentModel(
                ssp=SSPModel(data=list(ssp_layers), type=ssp_type),
                bottom=deepcopy(bottom),
                surface=(
                    deepcopy(surface)
                    if surface is not None
                    else BoundaryCondition(type="vacuum", depth=0.0)
                ),
                absorption_model=absorption_model,
            ),
            frequency_hz=float(frequency_hz),
            source_depths_m=tuple(float(value) for value in source_depths_m),
            receiver_depths_m=tuple(float(value) for value in receiver_depths_m),
            ranges_m=tuple(float(value) for value in ranges_m),
            bellhop=deepcopy(bellhop) if bellhop is not None else _default_bellhop_config(),
            metadata=dict(metadata or {}),
        )

    def to_scenario(self) -> ForwardScenario:
        """Create the canonical scene used by the unified ForwardModel API."""

        return ForwardScenario(
            environment=deepcopy(self.environment),
            source=SourceModel(depths=list(self.source_depths_m)),
            receivers=ReceiverModel(
                ranges=list(self.ranges_m),
                depths=list(self.receiver_depths_m),
            ),
            frequency_hz=float(self.frequency_hz),
            run_grid=RunGrid.from_sequences(self.ranges_m, self.receiver_depths_m),
            name=self.sample_id,
        )

    def reproducible_input(self) -> dict[str, Any]:
        """Return a JSON-serializable representation suitable for experiment logs."""

        return _json_value(
            {
                "contract_version": EXPERIMENT_CONTRACT_VERSION,
                "sample_id": self.sample_id,
                "environment": self.environment,
                "frequency_hz": self.frequency_hz,
                "source_depths_m": self.source_depths_m,
                "receiver_depths_m": self.receiver_depths_m,
                "ranges_m": self.ranges_m,
                "bellhop": self.bellhop,
                "metadata": self.metadata,
            }
        )

    def fingerprint(self) -> str:
        payload = json.dumps(
            self.reproducible_input(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return sha256(payload.encode("utf-8")).hexdigest()


def run_native_bellhop_sample(
    sample: ForwardExperimentSample,
    request: ForwardRequest | None = None,
) -> ForwardResult:
    """Run one deterministic sample through the native Bellhop adapter.

    The default request returns complex pressure, unit-source transfer function,
    and TL. The result includes the full serializable input and a stable hash.
    """

    requested = request if request is not None else ForwardRequest.coherent_field()
    model = NativeBellhopForwardModel(sample.bellhop)
    result = model.run(sample.to_scenario(), requested)
    provenance = dict(result.provenance)
    provenance.update(
        {
            "experiment_contract": EXPERIMENT_CONTRACT_VERSION,
            "sample_id": sample.sample_id,
            "sample_sha256": sample.fingerprint(),
            "package_version": __version__,
            "requested_outputs": sorted(output.value for output in requested.outputs),
            "input": sample.reproducible_input(),
        }
    )
    return replace(result, provenance=provenance)


def run_native_bellhop_batch(
    samples: Iterable[ForwardExperimentSample],
    request: ForwardRequest | None = None,
) -> dict[str, ForwardResult]:
    """Run caller-provided deterministic samples in input order.

    This function deliberately does not create samples, aggregate uncertainty,
    parallelize stateful kernels, or calculate communication metrics.
    """

    results: dict[str, ForwardResult] = {}
    for sample in samples:
        if sample.sample_id in results:
            raise ValueError(f"Duplicate forward experiment sample_id: {sample.sample_id}")
        results[sample.sample_id] = run_native_bellhop_sample(sample, request=request)
    return results
