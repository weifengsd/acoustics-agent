"""Reflected-only 2D pressure fixtures for the AT 2026 grain-size law."""
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from pyacoustics.schema import (BellhopConfig, BoundaryCondition, EnvironmentModel,
    GeometryModel, ReceiverModel, SimulationConfig, SourceModel, SSPLayer, SSPModel)


def grain_reflection_config(side="bottom", phi=3.0, water="1600", displacement="none"):
    if side not in {"bottom", "surface"} or water not in {"1500", "1600", "gradient"}:
        raise ValueError("Unknown grain reflection benchmark side or water profile")
    c0, c1 = (1500., 1600.) if water == "gradient" else (float(water), float(water))
    grain = BoundaryCondition(type="grain-size", depth=250. if side == "bottom" else 0., grain_size_phi=phi)
    return SimulationConfig(project=f"grain-{side}-{phi}-{water}-{displacement}", frequency=100.,
        environment=EnvironmentModel(ssp=SSPModel(type="c-linear", data=[SSPLayer(0.,c0),SSPLayer(250.,c1)]),
            surface=grain if side == "surface" else BoundaryCondition(type="vacuum",depth=0.),
            bottom=grain if side == "bottom" else BoundaryCondition(type="rigid",depth=250.)),
        geometry=GeometryModel(SourceModel([100.]),ReceiverModel([400.,600.,800.,1000.],[50.,100.,150.])),
        solver=BellhopConfig(angles=(20.,40.) if side == "bottom" else (-40.,-20.),
            num_beams=201,step_size=.5,beam_type="geometric_gaussian",beam_displacement=displacement))


def grain_pressure_pair(config, at_bin_path):
    """Return raw pressures in (range, depth) order, with no fitting."""
    from pyacoustics.simulation import Simulation
    from pyacoustics.solvers.external_io import generate_at_bellhop_env, read_at_shd_full
    from pyacoustics.solvers.bellhop.tl_parity import _raise_for_at_prt_errors
    binary = Path(at_bin_path).resolve()/"bellhop"
    if not binary.exists():
        binary = binary.with_suffix(".exe")
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        generate_at_bellhop_env(config,work/"grain.env",run_type="C")
        subprocess.run([str(binary),"grain"],cwd=work,check=True,capture_output=True)
        _raise_for_at_prt_errors(work/"grain.prt")
        reference = read_at_shd_full(work/"grain.shd").pressure[0,0].T
    simulation = Simulation(config)
    simulation.compute_coherent_tl(r_grid=np.asarray(config.geometry.receivers.ranges),
                                   z_grid=np.asarray(config.geometry.receivers.depths))
    native = simulation._coherent_pressure_cache[0]
    if native.shape != reference.shape or not np.isfinite(native).all() or not np.isfinite(reference).all() or np.linalg.norm(reference)==0:
        raise ValueError("Grain pressure comparison requires equal-shaped finite nonzero fields")
    return native, reference
