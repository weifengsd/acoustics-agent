import numpy as np
import pytest

from pyacoustics import experiments
from pyacoustics.forward import ForwardRequest, ForwardResult
from pyacoustics.schema import BellhopConfig, BoundaryCondition, SSPLayer


def _sample(sample_id="summer-001"):
    return experiments.ForwardExperimentSample.from_profile(
        sample_id=sample_id,
        ssp_layers=[
            SSPLayer(depth=0.0, c=1522.0),
            SSPLayer(depth=40.0, c=1518.0),
            SSPLayer(depth=120.0, c=1488.0),
            SSPLayer(depth=300.0, c=1502.0),
        ],
        bottom=BoundaryCondition(
            type="acousto-elastic",
            depth=300.0,
            c_p=1650.0,
            density=1.7,
            attenuation_p=0.4,
        ),
        frequency_hz=1000.0,
        source_depths_m=[50.0],
        receiver_depths_m=[30.0, 100.0],
        ranges_m=[1000.0, 5000.0],
        bellhop=BellhopConfig(angles=(-15.0, 15.0), num_beams=31, step_size=10.0),
        metadata={"season": "summer", "profile_id": "summer-thermocline-a"},
    )


def test_experiment_sample_serializes_profile_bottom_and_fingerprint():
    sample = _sample()

    payload = sample.reproducible_input()

    assert payload["environment"]["ssp"]["data"][2]["c"] == 1488.0
    assert payload["environment"]["bottom"]["c_p"] == 1650.0
    assert payload["metadata"]["season"] == "summer"
    assert len(sample.fingerprint()) == 64
    assert sample.fingerprint() == sample.fingerprint()


def test_batch_entry_attaches_reproducible_metadata_without_sampling(monkeypatch):
    calls = []

    class FakeBellhopModel:
        def __init__(self, bellhop):
            self.bellhop = bellhop

        def run(self, scenario, request):
            calls.append((scenario, request))
            return ForwardResult(
                model_id="native-bellhop-2d",
                frequency_hz=scenario.frequency_hz,
                source_depths_m=np.asarray(scenario.source.depths),
                receiver_depths_m=np.asarray(scenario.run_grid.depths_m),
                ranges_m=np.asarray(scenario.run_grid.ranges_m),
                pressure=np.ones((1, 2, 2), dtype=np.complex128),
                transmission_loss_db=np.zeros((1, 2, 2)),
                provenance={"adapter": "fake"},
            )

    monkeypatch.setattr(experiments, "NativeBellhopForwardModel", FakeBellhopModel)
    request = ForwardRequest.coherent_field()
    results = experiments.run_native_bellhop_batch([_sample("a"), _sample("b")], request)

    assert list(results) == ["a", "b"]
    assert len(calls) == 2
    assert results["a"].provenance["sample_id"] == "a"
    assert results["a"].provenance["requested_outputs"] == [
        "pressure",
        "transfer_function",
        "transmission_loss",
    ]
    assert results["a"].provenance["input"]["metadata"]["profile_id"] == "summer-thermocline-a"


def test_batch_entry_rejects_duplicate_sample_ids():
    with pytest.raises(ValueError, match="Duplicate"):
        experiments.run_native_bellhop_batch([_sample("same"), _sample("same")])


def test_single_sample_entry_runs_native_bellhop_and_returns_observables():
    sample = experiments.ForwardExperimentSample.from_profile(
        sample_id="native-integration",
        ssp_layers=[SSPLayer(depth=0.0, c=1500.0), SSPLayer(depth=100.0, c=1500.0)],
        bottom=BoundaryCondition(type="rigid", depth=100.0),
        frequency_hz=100.0,
        source_depths_m=[50.0],
        receiver_depths_m=[50.0],
        ranges_m=[500.0],
        bellhop=BellhopConfig(angles=(-10.0, 10.0), num_beams=11, step_size=5.0),
    )

    result = experiments.run_native_bellhop_sample(sample)

    assert result.pressure.shape == (1, 1, 1)
    assert result.transfer_function.shape == (1, 1, 1)
    assert result.transmission_loss_db.shape == (1, 1, 1)
    assert result.provenance["sample_sha256"] == sample.fingerprint()
    assert result.provenance["package_version"]
