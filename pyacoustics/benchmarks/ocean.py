"""Shared physical scenes and reproducible controls for cross-model studies."""
from dataclasses import asdict
import numpy as np

from pyacoustics.forward import ForwardScenario, RunGrid
from pyacoustics.schema import (BoundaryCondition, EnvironmentModel, ReceiverModel,
                               SourceModel, SSPLayer, SSPModel)


def ocean_case(name: str) -> ForwardScenario:
    if name == "munk50":
        depth, frequency, source = 4000., 50., 100.
        z = np.linspace(0., depth, 81)
        eta = 2 * (z - 1300.) / 1300.
        c = 1500. * (1 + 0.00737 * (eta - 1 + np.exp(-eta)))
        ranges = np.arange(1000., 100001., 500.)
        receivers = [100., 1000., 1300.]
    elif name == "pekeris100":
        depth, frequency, source = 200., 100., 50.
        z, c = np.array([0., depth]), np.array([1500., 1500.])
        ranges = np.arange(500., 20001., 100.)
        receivers = [50., 100., 150.]
    else:
        raise ValueError(f"Unknown benchmark case {name}")
    return ForwardScenario(
        environment=EnvironmentModel(SSPModel([SSPLayer(float(a), float(b)) for a, b in zip(z, c)], type="c-linear"),
            BoundaryCondition(type="acousto-elastic", depth=depth, c_p=1800., c_s=0.,
                              density=1.8, attenuation_p=0.5)),
        source=SourceModel([source]), receivers=ReceiverModel(ranges.tolist(), receivers),
        frequency_hz=frequency, run_grid=RunGrid.from_sequences(ranges, receivers), name=name)


def benchmark_controls(model: str, level: str, case: str) -> dict:
    fine = level == "fine"
    if model == "bellhop":
        return dict(beams=2001 if fine else 1001, step_m=25. if fine else 50.)
    if model in {"snap", "snaprd", "prosim", "kraken"}:
        base = 10. if case == "munk50" else 1.
        if model == "kraken":
            base = 1. if case == "munk50" else .5
            return dict(depth_step_m=base / (2 if fine else 1), max_modes=1000)
        return dict(depth_step_m=base / (2 if fine else 1), max_modes=1000,
                    scan_points=4000 if fine else 2000)
    if model == "ramgeo":
        return dict(depth_step_m=.625 if fine else 1.25, range_step_m=50.,
                    pade_terms=28 if fine else 20, bottom_padding_m=4000. if fine else 2000.,
                    interface_scheme="nodal-fluid",pade_precision="extended",
                    startup_range_step_m=1.5625 if fine else 3.125,startup_range_m=10000.)
    if model in {"oast","orca"}:
        return dict(samples=131072 if fine else 65536,depth_step_m=2.5 if fine else 5.,
                    minimum_phase_speed_mps=600. if fine else 1000.,taper_fraction=.1,radial_transform="bessel")
    return {}


def scene_record(name: str) -> dict:
    return asdict(ocean_case(name))
