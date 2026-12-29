"""Small, unmodified AT H-field fixtures for integration regression."""

from pathlib import Path
from copy import deepcopy
from dataclasses import replace
import subprocess
import tempfile

import numpy as np

from pyacoustics.environment import evaluate_hexahedral_ssp_3d
from pyacoustics.schema import (
    Bathymetry3DModel, Bellhop3DConfig, BoundaryCondition, EnvironmentModel,
    GeometryModel, ReceiverModel, SimulationConfig, SourceModel, SSPLayer, SSPModel,
)
from pyacoustics.solvers.external_io import read_at_bathymetry_3d, read_at_ssp3d


def reference_h_config(at_root: str | Path, *, case="Taiwan", step_m=100.0):
    """Crop original AT nodes around one source, without resampling or filling.

    Taiwan reproduces the digital-twin audit geometry: original source
    (300, 400) km, translated to (0, 0), 100 m deep, 250 Hz, 50 km range.
    The 1D records are source-column placeholders for the AT H-file exporter;
    native and AT propagation both consume the original three-dimensional H grid.
    """
    origin = {"Taiwan": (300000.0, 400000.0), "KoreanSeas": (950000.0, 900000.0)}[case]
    stem = "Taiwan" if case == "Taiwan" else "KoreanSea"
    directory = Path(at_root) / "tests" / "Bellhop3DTests" / case
    bathy = read_at_bathymetry_3d(directory / f"{stem}.bty")
    sx, sy, sz, c = read_at_ssp3d(directory / f"{stem}.ssp")

    def window(axis, low, high):
        if low < axis[0] or high > axis[-1]:
            raise ValueError("reference window exceeds AT source coverage")
        return slice(max(0, np.searchsorted(axis, low, side="right") - 1),
                     min(len(axis), np.searchsorted(axis, high, side="left") + 1))

    ox, oy = origin
    bxw = window(bathy.x_m, ox - 54000, ox + 54000)
    byw = window(bathy.y_m, oy - 54000, oy + 54000)
    bx, by, bz = bathy.x_m[bxw], bathy.y_m[byw], bathy.z_m[byw, bxw]
    xw, yw = window(sx, bx[0], bx[-1]), window(sy, by[0], by[-1])
    x, y, c = sx[xw] - ox, sy[yw] - oy, c[xw, yw, :].copy()
    placeholder_depths = np.r_[sz[sz < bz.max()], bz.max()]
    profile = [SSPLayer(float(z), float(evaluate_hexahedral_ssp_3d(0., 0., z, x, y, sz, c)[0]))
               for z in placeholder_depths]
    return SimulationConfig(
        project=f"{case} H integration audit", frequency=250.0,
        environment=EnvironmentModel(
            ssp=SSPModel(data=profile, type="hexahedral-3d", x=x.tolist(), y=y.tolist(), z=sz.tolist(), c=c.tolist()),
            bottom=BoundaryCondition(type="acousto-elastic", depth=float(bz.max()), c_p=1600., c_s=0.,
                                     density=1.8, attenuation_p=0.8,
                                     bathymetry_3d=Bathymetry3DModel((bx-ox).tolist(), (by-oy).tolist(), bz.tolist())),
        ),
        geometry=GeometryModel(SourceModel([100.]), ReceiverModel([50000.], [100.])),
        solver=Bellhop3DConfig((-20., 20.), (0., 0.), num_elevation_beams=13, num_azimuth_beams=1,
                              step_size=step_m, box_x=54000., box_y=54000., box_z=float(bz.max())*1.05),
    )


def compare_eastward_ray(native, reference, *, max_range_m=50000.0):
    """Compare paths on a common x domain; reject reversals and empty overlap."""
    x, y, z = (np.asarray(v) for v in native[:3])
    ax, ay, az = reference.ranges_m, reference.y_m, reference.depths_m
    if np.any(np.diff(x) < 0) or np.any(np.diff(ax) < 0):
        raise ValueError("eastward audit requires monotone x coordinates")
    low, high = max(x[0], ax[0]), min(x[-1], ax[-1], max_range_m)
    if high <= low:
        raise ValueError("ray domains do not overlap")
    grid = np.linspace(low, high, 2000)
    dz = np.abs(np.interp(grid, x, z) - np.interp(grid, ax, az))
    dy = np.abs(np.interp(grid, x, y) - np.interp(grid, ax, ay))
    return {"depth_mae_m": float(dz.mean()), "depth_max_m": float(dz.max()),
            "y_max_m": float(dy.max()), "common_x_end_m": float(high)}


def coherent_pressure_metrics(case, at_bin_path):
    """Compare unaligned complex pressure, preserving both amplitude and phase."""
    from pyacoustics.simulation import Simulation
    from pyacoustics.solvers.external_io import generate_at_bellhop3d_env, read_at_shd_full
    config = deepcopy(case.config)
    config.geometry.receivers.ranges = case.r_grid.tolist()
    config.geometry.receivers.depths = case.z_grid.tolist()
    config.solver.receiver_bearings = case.theta_grid_deg.tolist()
    binary = Path(at_bin_path).resolve() / "bellhop3d.exe"
    if not binary.exists():
        binary = binary.with_suffix("")
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        generate_at_bellhop3d_env(config, work / "pressure.env", run_type="C")
        subprocess.run([str(binary), "pressure"], cwd=work, check=True, capture_output=True)
        reference = read_at_shd_full(work / "pressure.shd").pressure[:, 0]
    sim = Simulation(config)
    sim.compute_coherent_tl_3d_receiver_grid(case.theta_grid_deg, case.r_grid, case.z_grid)
    native = sim._coherent_pressure_receiver_grid_3d[0]
    if not np.isfinite(reference).all() or not np.isfinite(native).all() or np.linalg.norm(reference) == 0:
        raise ValueError("coherent-pressure comparison requires nonzero finite reference")
    return {"case": case.name, "sample_count": int(reference.size),
            "complex_pressure_relative_l2": float(np.linalg.norm(native-reference)/np.linalg.norm(reference)),
            "complex_pressure_max_abs": float(np.max(abs(native-reference)))}


def water_benchmark_case(kind="c-linear", *, unit="M", loss=.001, absorption=None):
    """A common direct-field case for water-profile/volume absorption validation."""
    from pyacoustics.benchmarks.at_presets import canonical_bellhop3d_benchmark_cases
    base = canonical_bellhop3d_benchmark_cases()[0]
    config = deepcopy(base.config)
    config.environment.attenuation_units = unit
    config.environment.absorption_model = absorption
    config.environment.ssp.type = kind
    for layer in config.environment.ssp.data:
        layer.attenuation = loss
    if kind == "hexahedral-3d":
        ssp = config.environment.ssp
        ssp.x = [-2000., 2000.]
        ssp.y = [-2000., 2000.]
        ssp.z = [p.depth for p in ssp.data]
        ssp.c = np.broadcast_to([p.c for p in ssp.data], (2, 2, len(ssp.z))).tolist()
    return replace(base, config=config, name=f"water-{kind}-{unit}-{absorption or 'explicit'}")
