import os
import numpy as np
import matplotlib.pyplot as plt

from copy import deepcopy
from typing import Union, Optional, Literal
from pathlib import Path
from pyacoustics.config import ConfigLoader
from pyacoustics.schema import SimulationConfig
from pyacoustics.solvers.bellhop.core import PyBellhop
from pyacoustics.solvers.external import ExternalSolver, BellhopExternal, KrakenExternal
from pyacoustics.plot import plot_rays


def _mask_bellhop3d_pressure_below_bathymetry(
    pressure_by_source: np.ndarray,
    *,
    source_x: np.ndarray,
    source_y: np.ndarray,
    theta_grid_deg: np.ndarray,
    r_grid: np.ndarray,
    z_grid: np.ndarray,
    bathymetry_3d,
) -> None:
    """Zero Bellhop3D receiver-grid pressure at receivers below the local bottom."""

    if bathymetry_3d is None:
        return

    from pyacoustics.solvers.bellhop3d.boundary import get_bathymetry_3d_z

    bty_x = np.asarray(bathymetry_3d.x, dtype=np.float64)
    bty_y = np.asarray(bathymetry_3d.y, dtype=np.float64)
    bty_z = np.asarray(bathymetry_3d.z, dtype=np.float64)
    if bty_x.size < 2 or bty_y.size < 2 or bty_z.size == 0:
        return

    for isx, source_x_value in enumerate(source_x):
        for isy, source_y_value in enumerate(source_y):
            for itheta, theta_deg in enumerate(theta_grid_deg):
                theta_rad = np.radians(theta_deg)
                cos_theta = np.cos(theta_rad)
                sin_theta = np.sin(theta_rad)
                for ir, receiver_range in enumerate(r_grid):
                    receiver_x = float(source_x_value + receiver_range * cos_theta)
                    receiver_y = float(source_y_value + receiver_range * sin_theta)
                    bottom_z, _, _ = get_bathymetry_3d_z(receiver_x, receiver_y, bty_x, bty_y, bty_z)
                    below_bottom = z_grid > float(bottom_z) + 1.0e-9
                    if np.any(below_bottom):
                        pressure_by_source[isx, isy, itheta, :, below_bottom, ir] = 0.0


class Simulation:
    """Top level interface for the pyacoustics engine."""
    
    def __init__(self, config: Union[str, Path, dict, SimulationConfig], 
                 external_bin_path: Optional[str] = None,
                 mode: Literal["native", "legacy"] = "native"):
        self.mode = mode
        if isinstance(config, (str, Path)):
            from pyacoustics.config import ConfigLoader
            self.config = ConfigLoader.load_yaml(str(config))
        elif isinstance(config, dict):
            from pyacoustics.config import ConfigLoader
            self.config = ConfigLoader.from_dict(config)

        else:
            self.config = config
            
        from pyacoustics.solvers.external import ExternalSolver
        self.external_solver = ExternalSolver(self.config, bin_path=external_bin_path)
        self.ray_paths = None
        self._tl_cache = None
        self._coherent_tl_cache = None

    def run(self, mode: Optional[Literal["native", "legacy"]] = None, save_ray_path: str = None):
        """
        Runs the simulation based on the loaded configuration.
        """
        run_mode = mode if mode is not None else self.mode
        if self.config.solver.type == "bellhop3d":
            self.ray_paths_3d=None
            self._ray_source_groups_3d=[]
        if run_mode == "legacy":
            if self.config.solver.type == "bellhop":
                solver = BellhopExternal(self.config, bin_path=self.external_solver.bin_path)
                return solver.run()
            elif self.config.solver.type == "normal_modes":
                solver = KrakenExternal(self.config, bin_path=self.external_solver.bin_path)
                res = solver.run()
                self._tl_cache = (res['tl_grid'], res['r_bins'], res['z_bins'])
                self._coherent_tl_cache = self._tl_cache
                return res
            else:
                raise NotImplementedError(f"Legacy solver for {self.config.solver.type} not yet implemented.")

        if self.config.solver.type == "bellhop":
            self.ray_paths = None
            self._ray_source_groups = []
            solver = PyBellhop(self.config)
            self.ray_paths = solver.run_ray_tracing()
            self._ray_source_groups = deepcopy(solver.ray_source_groups)
            if save_ray_path is not None:
                self._write_2d_ray_file(save_ray_path, self.ray_paths)
            return self.ray_paths
        elif self.config.solver.type == "bellhop3d":
            from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
            solver = PyBellhop3D(self.config)
            self.ray_paths_3d = solver.run_ray_tracing()
            self._ray_source_groups_3d = deepcopy(solver.ray_source_groups)
            if save_ray_path is not None:
                self._write_3d_ray_file(save_ray_path, self.ray_paths_3d)
            return self.ray_paths_3d
        elif self.config.solver.type == "normal_modes":
            from pyacoustics.solvers.kraken import PyKraken
            solver = PyKraken(self.config)
            res = solver.run_normal_modes()
            self._coherent_tl_cache = (res['tl_grid'], res['r_bins'], res['z_bins'])
            # Since normal modes directly computes TL, we can alias it to the standard tl cache
            self._tl_cache = self._coherent_tl_cache
            return res
        else:
            raise NotImplementedError(f"Solver type {self.config.solver.type} not implemented.")

    def _write_2d_ray_file(self, save_ray_path: str, ray_paths) -> None:
        from pyacoustics.solvers.external_io import ATRayRecord, write_at_ray_records

        records = []
        groups = self._ray_source_groups
        if not groups or groups[-1]["stop"] != len(ray_paths):
            raise RuntimeError("Native ray source layout does not match saved paths")
        for group in groups:
            one = deepcopy(self.config)
            one.geometry.source.depths = [group["source_depth_m"]]
            # Ray files describe the raw R domain, not the larger C/I/S box.
            beam = PyBellhop(one).run_beam_tracing(trace_range_m=max(one.geometry.receivers.ranges))
            angles = group["launch_angles_deg"]
            if beam["num_beams"] != group["ray_count"]:
                raise RuntimeError("Ray export fan differs from the executed source fan")
            for beam_idx, (ranges, depths, amplitudes) in enumerate(ray_paths[group["start"]:group["stop"]]):
                npts = max(int(beam["ray_npts"][beam_idx]), 1)
                records.append(ATRayRecord(launch_angle_deg=float(angles[beam_idx]),
                    ranges_m=np.asarray(ranges, dtype=np.float64), depths_m=np.asarray(depths, dtype=np.float64),
                    amplitudes=np.asarray(amplitudes, dtype=np.complex128),
                    num_top_bounces=int(beam["ray_top_bnc"][beam_idx, npts-1]),
                    num_bottom_bounces=int(beam["ray_bot_bnc"][beam_idx, npts-1])))
            del beam
        write_at_ray_records(
            save_ray_path,
            records,
            title=self.config.project,
            frequency=self.config.frequency,
            top_depth=self.config.environment.surface.depth or 0.0,
            bottom_depth=self.config.environment.bottom.depth or 0.0,
        )

    def _write_3d_ray_file(self, save_ray_path: str, ray_paths_3d) -> None:
        from pyacoustics.solvers.external_io import ATRayRecord, write_at_ray_records

        azimuths = np.linspace(
            self.config.solver.azimuth_angles[0],
            self.config.solver.azimuth_angles[1],
            max(self.config.solver.num_azimuth_beams, 1),
        )
        num_elev = max(self.config.solver.num_elevation_beams, 1)
        records = []
        for idx, ray in enumerate(ray_paths_3d):
            x_path, y_path, z_path = ray[0], ray[1], ray[2]
            launch_angle = float(ray[-1])
            azimuth_idx = (idx // num_elev) % len(azimuths)
            records.append(
                ATRayRecord(
                    launch_angle_deg=launch_angle,
                    launch_azimuth_deg=float(azimuths[azimuth_idx]),
                    coordinate_system="xyz",
                    ranges_m=np.asarray(x_path, dtype=np.float64),
                    y_m=np.asarray(y_path, dtype=np.float64),
                    depths_m=np.asarray(z_path, dtype=np.float64),
                    amplitudes=np.ones(len(x_path), dtype=np.complex128),
                    num_top_bounces=int(ray[-3]),
                    num_bottom_bounces=int(ray[-2]),
                )
            )
        write_at_ray_records(
            save_ray_path,
            records,
            title=self.config.project,
            frequency=self.config.frequency,
            top_depth=self.config.environment.surface.depth or 0.0,
            bottom_depth=self.config.environment.bottom.depth or 0.0,
        )
            
    def plot_rays(self, save_path: str = None):
        """Generates and optionally saves the ray plot."""
        if getattr(self, 'ray_paths', None) is None:
            raise RuntimeError("Simulation has not been run yet. Call .run() first.")
        from pyacoustics.plot import plot_rays
        return plot_rays(self.config, self.ray_paths, save_path)
        
    def plot_tl(self, save_path: str = None, **kwargs):
        """Generates and optionally saves the Transmission Loss heatmap."""
        if self.config.solver.type == "normal_modes":
            # For normal modes, _tl_cache is already populated during run()
            if not hasattr(self, '_tl_cache'):
                raise RuntimeError("Simulation has not been run yet. Call .run() first.")
            import matplotlib.pyplot as plt
            tl_grid, r_bins, z_bins = self._tl_cache
            fig, ax = plt.subplots(figsize=(12, 6))
            from pyacoustics.plot import get_auto_clim
            auto_vmin, auto_vmax = get_auto_clim(tl_grid)
            vmin = kwargs.get('vmin', auto_vmin)
            vmax = kwargs.get('vmax', auto_vmax)
            im = ax.imshow(
                tl_grid, extent=[r_bins[0] / 1000.0, r_bins[-1] / 1000.0, z_bins[-1], z_bins[0]],
                aspect='auto', cmap='jet_r',
                vmin=vmin, vmax=vmax
            )
            plt.colorbar(im, label='Transmission Loss (dB)')
            ax.set_xlabel('Range (km)')
            ax.set_ylabel('Depth (m)')
            ax.set_title(f'Transmission Loss (Normal Modes) - {self.config.project}')
            plt.tight_layout()
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
            return fig
        else:
            if not hasattr(self, 'ray_paths'):
                raise RuntimeError("Simulation has not been run yet. Call .run() first.")
            from pyacoustics.plot import plot_tl
            return plot_tl(self.config, self.ray_paths, save_path, **kwargs)

    def get_tl(self, range_m: float, depth_m: float) -> float:
        """
        Returns the approximate Transmission Loss (dB) at a specific range and depth.
        Uses nearest-neighbor lookup on the computed TL grid.
        """
        if not hasattr(self, '_tl_cache'):
            if not hasattr(self, 'ray_paths'):
                raise RuntimeError("Simulation has not been run yet. Call .run() first.")
            from pyacoustics.plot import compute_tl_field
            self._tl_cache = compute_tl_field(self.config, self.ray_paths)
            
        tl_grid, r_bins, z_bins = self._tl_cache
        
        # Find nearest indices
        import numpy as np
        r_idx = np.abs(r_bins - range_m).argmin()
        z_idx = np.abs(z_bins - depth_m).argmin()
        
        nr = len(r_bins)
        nz = len(z_bins)
        if tl_grid.shape == (nz, nr):
            # (depth, range) layout, e.g. normal modes
            z_idx = min(z_idx, nz - 1)
            r_idx = min(r_idx, nr - 1)
            return float(tl_grid[z_idx, r_idx])
        else:
            # (range, depth) layout, e.g. ray/beam solvers
            r_idx = min(r_idx, nr - 1)
            z_idx = min(z_idx, nz - 1)
            return float(tl_grid[r_idx, z_idx])

    @staticmethod
    def _bellhop_receiver_axis(values, name):
        if np.iscomplexobj(values):
            raise ValueError(f"Bellhop {name} must contain real coordinates")
        try:
            axis = np.array(values, dtype=np.float64, copy=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Bellhop {name} must contain real coordinates") from exc
        if axis.ndim != 1 or axis.size == 0 or not np.isfinite(axis).all() or not np.all(np.diff(axis) > 0):
            raise ValueError(f"Bellhop {name} must be a nonempty finite strictly increasing 1D axis")
        if name == "r_grid" and (axis[0] < 0 or axis[-1] <= 0):
            raise ValueError("Bellhop r_grid must be nonnegative with at least one positive range")
        return axis

    def _bellhop_tl_axes(self, num_r, num_z, r_grid, z_grid):
        if self.config.geometry.receivers.bearings_deg is not None:
            raise NotImplementedError("Native 2D TL does not consume receiver bearings")
        for name, count, values in (("num_r", num_r, r_grid), ("num_z", num_z, z_grid)):
            if values is None and (isinstance(count, (bool, np.bool_)) or
                                   not isinstance(count, (int, np.integer)) or count < 1):
                raise ValueError(f"Bellhop {name} must be a positive integer")
        if r_grid is None:
            configured = self._bellhop_receiver_axis(self.config.geometry.receivers.ranges, "r_grid")
            r_max = configured[-1]
            start = 100. if r_max > 100. else r_max / num_r
            r_grid = np.linspace(start, r_max, num_r)
        if z_grid is None:
            z_grid = np.linspace(0., self.config.environment.bottom.depth, num_z)
        return (self._bellhop_receiver_axis(r_grid, "r_grid"),
                self._bellhop_receiver_axis(z_grid, "z_grid"))

    def _bellhop_batch_size(self, override):
        from pyacoustics.solvers.bellhop.resources import beam_batch_size
        value = getattr(self.config.solver, "beam_batch_size", 0) if override is None else override
        return beam_batch_size(value)

    def compute_coherent_tl(
        self,
        num_r: int = 200,
        num_z: int = 100,
        save_path: str = None,
        save_shd_path: str = None,
        r_grid: np.ndarray = None,
        z_grid: np.ndarray = None,
        *,
        beam_batch_size: int | None = None,
    ):
        """
        Computes the coherent Transmission Loss field using Gaussian Beam Summation.
        """
        self._coherent_tl_cache = None
        self._coherent_pressure_cache = None
        self._coherent_ray_state_plan_cache = []
        beam_batch_size = self._bellhop_batch_size(beam_batch_size)
        if self.config.solver.type != "bellhop":
            raise NotImplementedError("Coherent 2D TL is currently only supported for Bellhop.")
        r_grid, z_grid = self._bellhop_tl_axes(num_r, num_z, r_grid, z_grid)

        if self.mode == "legacy":
            if beam_batch_size:
                raise NotImplementedError("beam_batch_size only applies to native coherent 2D TL")
            if self.config.solver.type != "bellhop":
                raise NotImplementedError("Legacy coherent TL only implemented for Bellhop.")
            
            import tempfile
            import subprocess
            from pyacoustics.solvers.external_io import generate_at_bellhop_env, read_at_shd
            
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                env_file = tmp_path / "legacy_run.env"
                
                orig_rr = self.config.geometry.receivers.ranges
                orig_rd = self.config.geometry.receivers.depths
                
                try:
                    self.config.geometry.receivers.ranges = r_grid.tolist()
                    self.config.geometry.receivers.depths = z_grid.tolist()
                    
                    generate_at_bellhop_env(self.config, env_file, run_type="C")

                    exe_path = self.external_solver.bin_path / "bellhop"
                    if not exe_path.exists():
                        exe_path = self.external_solver.bin_path / "bellhop.exe"
                    
                    subprocess.run([str(exe_path), "legacy_run"], cwd=str(tmp_path), capture_output=True, check=True)
                    
                    shd_file = tmp_path / "legacy_run.shd"
                    if not shd_file.exists():
                        raise RuntimeError("Legacy bellhop failed to produce .shd file.")
                    
                    P, rz_shd, rr_shd = read_at_shd(shd_file)
                    TL = -20 * np.log10(np.abs(P) + 1e-20)
                    TL = TL.T # To match (r, z)
                    
                    self._coherent_tl_cache = (TL, r_grid, z_grid)
                    if save_shd_path is not None:
                        self._write_tl_shd(save_shd_path, TL, r_grid, z_grid)
                    return TL
                finally:
                    self.config.geometry.receivers.ranges = orig_rr
                    self.config.geometry.receivers.depths = orig_rd


        freq = self.config.frequency

        from pyacoustics.solvers.bellhop.beam import (
            compute_hat_pressure_field_coherent,
            compute_pressure_field_coherent,
            compute_pressure_field_cerveny_ray_centered,
            compute_pressure_field_cerveny_cartesian,
            compute_geometric_hat_ray_centered_field,
            compute_pressure_field_simple_gaussian_coherent,
        )

        # PyBellhop integrates volume and explicit SSP loss in complex tau.
        volume_attenuation = 0.0
        use_thorp = False
        line_source = getattr(self.config.solver, "source_type", "point") == "line"
        beam_type = getattr(self.config.solver, "beam_type", "default")
        if beam_type == "geometric_gaussian_ray_centered":
            raise NotImplementedError("Geometric Gaussian ray-centered fields are not implemented; no Cartesian fallback")
        pressure_kernel = (
            compute_hat_pressure_field_coherent
            if beam_type in {"default", "geometric_hat"}
            else compute_pressure_field_coherent
        )
        source_depths = np.asarray(self.config.geometry.source.depths, dtype=np.float64)
        pressure_by_source = []
        ray_state_plans = []
        for source_depth in source_depths:
            source_config = deepcopy(self.config)
            source_config.geometry.source.depths = [float(source_depth)]
            source_config.geometry.receivers.ranges = r_grid.tolist()
            source_config.geometry.receivers.depths = z_grid.tolist()
            solver = PyBellhop(source_config)
            batches = (solver.iter_beam_batches(beam_batch_size) if beam_batch_size else
                       (solver.run_beam_tracing() for _ in range(1)))
            pressure_total = None
            for beam_data in batches:
                d_alpha = beam_data["d_alpha"]
                if beam_type == "cerveny_ray_centered":
                    pressure = compute_pressure_field_cerveny_ray_centered(
                        r_grid, z_grid,
                        beam_data["ray_r"], beam_data["ray_z"], beam_data["ray_c"], beam_data["ray_tau"],
                        beam_data["ray_p"], beam_data["ray_q"],
                        beam_data["ray_p_secondary"], beam_data["ray_q_secondary"],
                        beam_data["ray_amp"], beam_data["ray_phase"], beam_data["ray_npts"], beam_data["ray_alphas"],
                        freq, beam_data["c_src"], d_alpha,
                        width=getattr(source_config.solver, "cerveny_width", "M"),
                        epsilon_multiplier=float(getattr(source_config.solver, "cerveny_epsilon_multiplier", 1.0)),
                        loop_range_km=float(getattr(source_config.solver, "cerveny_loop_range_km", 25.0)),
                        beam_window=int(getattr(source_config.solver, "cerveny_beam_window", 5)),
                        num_images=int(getattr(source_config.solver, "cerveny_num_images", 1)),
                        component=getattr(source_config.solver, "cerveny_component", "P"),
                        source_dc_dz=beam_data["source_dc_dz"],
                        ray_xi=beam_data["ray_xi"], ray_zeta=beam_data["ray_zeta"],
                        ray_top_bnc=beam_data["ray_top_bnc"], ray_bot_bnc=beam_data["ray_bot_bnc"],
                        reflection_phase_in_amplitude=True,
                        surface_depth=float(source_config.environment.surface.depth or 0.0),
                        bottom_depth=float(source_config.environment.bottom.depth or 0.0),
                        line_source=line_source,
                        volume_attenuation_db_per_km=volume_attenuation,
                    )
                elif beam_type == "cerveny_cartesian":
                    pressure = compute_pressure_field_cerveny_cartesian(
                        r_grid, z_grid,
                        beam_data["ray_r"], beam_data["ray_z"], beam_data["ray_c"], beam_data["ray_tau"],
                        beam_data["ray_xi"], beam_data["ray_zeta"],
                        beam_data["ray_p"], beam_data["ray_q"],
                        beam_data["ray_p_secondary"], beam_data["ray_q_secondary"],
                        beam_data["ray_dc_dr"], beam_data["ray_dc_dz"],
                        beam_data["ray_amp"], beam_data["ray_phase"], beam_data["ray_npts"], beam_data["ray_alphas"],
                        freq, beam_data["c_src"], d_alpha,
                        ray_top_bnc=beam_data["ray_top_bnc"], ray_bot_bnc=beam_data["ray_bot_bnc"],
                        reflection_phase_in_amplitude=True,
                        width=getattr(source_config.solver, "cerveny_width", "M"),
                        epsilon_multiplier=float(getattr(source_config.solver, "cerveny_epsilon_multiplier", 1.0)),
                        loop_range_km=float(getattr(source_config.solver, "cerveny_loop_range_km", 25.0)),
                        beam_window=int(getattr(source_config.solver, "cerveny_beam_window", 5)),
                        num_images=int(getattr(source_config.solver, "cerveny_num_images", 1)),
                        component=getattr(source_config.solver, "cerveny_component", "P"),
                        source_dc_dz=beam_data["source_dc_dz"],
                        surface_depth=float(source_config.environment.surface.depth or 0.0),
                        bottom_depth=float(source_config.environment.bottom.depth or 0.0),
                        line_source=line_source,
                        volume_attenuation_db_per_km=volume_attenuation,
                    )
                elif beam_type == "simple_gaussian":
                    pressure = compute_pressure_field_simple_gaussian_coherent(
                        r_grid, z_grid, beam_data["ray_r"], beam_data["ray_z"], beam_data["ray_tau"],
                        beam_data["ray_amp"], beam_data["ray_phase"], beam_data["ray_q"], beam_data["ray_npts"],
                        beam_data["ray_alphas"], freq, beam_data["c_src"], d_alpha, solver.h,
                        line_source=line_source, reflection_phase_in_amplitude=True)
                elif beam_type == "geometric_hat_ray_centered":
                    pressure = compute_geometric_hat_ray_centered_field(
                        r_grid, z_grid, beam_data["ray_r"], beam_data["ray_z"], beam_data["ray_c"], beam_data["ray_tau"],
                        beam_data["ray_q"], beam_data["ray_amp"], beam_data["ray_npts"], beam_data["ray_alphas"],
                        freq, beam_data["c_src"], d_alpha, beam_data["ray_xi"], beam_data["ray_zeta"], line_source=line_source)
                else:
                    pressure = pressure_kernel(
                        r_grid, z_grid,
                        beam_data['ray_r'], beam_data['ray_z'],
                        beam_data['ray_c'], beam_data['ray_tau'],
                        beam_data['ray_q'], beam_data['ray_amp'],
                        beam_data['ray_npts'],
                        beam_data['ray_alphas'],
                        freq, beam_data['c_src'],
                        d_alpha,
                        use_thorp=use_thorp,
                        line_source=line_source,
                        volume_attenuation_db_per_km=volume_attenuation,
                    )
                if pressure_total is None:
                    pressure_total = pressure
                else:
                    pressure_total += pressure
                ray_state_plans.append({"source_depth_m":float(source_depth),**beam_data["beam_state_plan"]})
                del beam_data, pressure
            pressure_by_source.append(pressure_total)
        pressure_stack = np.stack(pressure_by_source, axis=0)
        pressure_abs = np.abs(pressure_stack)
        tl_stack = -20.0 * np.log10(np.maximum(pressure_abs, 1.0e-15))
        tl_stack[pressure_abs < 1.0e-15] = 120.0
        TL = tl_stack[0] if source_depths.size == 1 else tl_stack
        pressure_grid = pressure_stack[0] if source_depths.size == 1 else pressure_stack

        self._coherent_tl_cache = (TL, r_grid, z_grid)
        self._coherent_pressure_cache = (pressure_grid, r_grid, z_grid)
        self._coherent_ray_state_plan_cache = ray_state_plans
        if save_shd_path is not None:
            from pyacoustics.solvers.external_io import write_at_shd

            write_at_shd(
                save_shd_path,
                pressure_stack.transpose(0, 2, 1)[np.newaxis, :, :, :],
                z_grid,
                r_grid,
                title=self.config.project,
                frequency=self.config.frequency,
                source_depths_m=source_depths,
            )

        # Plot if requested
        if save_path:
            fig, ax = plt.subplots(figsize=(12, 6))
            from pyacoustics.plot import get_auto_clim
            plot_tl = TL if TL.ndim == 2 else TL[0]
            vmin, vmax = get_auto_clim(plot_tl)
            im = ax.pcolormesh(
                r_grid / 1000., z_grid, plot_tl.T, shading="nearest", cmap='jet_r',
                vmin=vmin, vmax=vmax
            )
            ax.invert_yaxis()
            plt.colorbar(im, label='Transmission Loss (dB)')
            ax.set_xlabel('Range (km)')
            ax.set_ylabel('Depth (m)')
            ax.set_title(f'Coherent TL (Gaussian Beam) - {self.config.project}')
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close(fig)

        return TL

    def _write_tl_shd(self, save_shd_path: str, TL: np.ndarray, r_grid: np.ndarray, z_grid: np.ndarray) -> None:
        """Write a 2D TL grid as an AT-compatible ``.shd`` pressure-magnitude file."""
        from pyacoustics.solvers.external_io import write_at_shd

        source_depths = np.asarray(self.config.geometry.source.depths, dtype=np.float32)
        tl_array = np.asarray(TL, dtype=np.float64)
        if tl_array.ndim == 2:
            if source_depths.size != 1:
                raise ValueError("2D TL output requires one TL grid per source depth")
            pressure = np.power(10.0, -tl_array.T / 20.0).astype(np.complex128)
        elif tl_array.ndim == 3:
            if tl_array.shape[0] != source_depths.size:
                raise ValueError("TL source-depth axis must match configured source depths")
            pressure = np.power(10.0, -tl_array.transpose(0, 2, 1) / 20.0).astype(np.complex128)
            pressure = pressure[np.newaxis, :, :, :]
        else:
            raise ValueError("TL must be shaped (range, depth) or (source_depth, range, depth)")
        write_at_shd(
            save_shd_path,
            pressure,
            z_grid,
            r_grid,
            title=self.config.project,
            frequency=self.config.frequency,
            source_depths_m=source_depths,
        )

    def get_coherent_tl(self, range_m: float, depth_m: float, *, source_index: int | None = None) -> float:
        """
        Returns the coherent Transmission Loss (dB) at a specific range and depth.
        Must call compute_coherent_tl() first.
        """
        cache = getattr(self, '_coherent_tl_cache', None)
        if cache is None:
            raise RuntimeError("Coherent TL has not been computed. Call .compute_coherent_tl() first.")
        
        import numpy as np
        tl_grid, r_grid, z_grid = cache
        source_count = 1 if tl_grid.ndim == 2 else tl_grid.shape[0]
        if source_index is None:
            if source_count != 1:
                raise ValueError("Multi-source coherent TL requires an explicit source_index")
            source_index = 0
        if (isinstance(source_index, (bool, np.bool_)) or not isinstance(source_index, (int, np.integer)) or
                not 0 <= source_index < source_count):
            raise ValueError("source_index must select a computed source")
        if tl_grid.ndim == 3:
            tl_grid = tl_grid[source_index]
        if np.iscomplexobj(range_m) or np.iscomplexobj(depth_m):
            raise ValueError("Coherent TL query coordinates must be finite real values")
        try:
            range_m, depth_m = float(range_m), float(depth_m)
        except (TypeError, ValueError) as exc:
            raise ValueError("Coherent TL query coordinates must be finite real values") from exc
        if not np.isfinite(range_m) or not np.isfinite(depth_m):
            raise ValueError("Coherent TL query coordinates must be finite real values")
        
        r_idx = np.abs(r_grid - range_m).argmin()
        z_idx = np.abs(z_grid - depth_m).argmin()
        
        r_idx = min(r_idx, tl_grid.shape[0] - 1)
        z_idx = min(z_idx, tl_grid.shape[1] - 1)
        
        return float(tl_grid[r_idx, z_idx])

    def compute_incoherent_tl(
        self,
        num_r: int = 200,
        num_z: int = 100,
        r_grid: np.ndarray = None,
        z_grid: np.ndarray = None,
        *,
        beam_batch_size: int | None = None,
    ):
        """Computes native Bellhop incoherent TL (AT RunType ``I``)."""
        return self._compute_intensity_tl(
            num_r=num_r,
            num_z=num_z,
            r_grid=r_grid,
            z_grid=z_grid,
            cache_name="_incoherent_tl_cache",
            semicoherent=False,
            beam_batch_size=beam_batch_size,
        )

    def compute_semicoherent_tl(
        self,
        num_r: int = 200,
        num_z: int = 100,
        r_grid: np.ndarray = None,
        z_grid: np.ndarray = None,
        *,
        beam_batch_size: int | None = None,
    ):
        """Computes native Bellhop semi-coherent TL (AT RunType ``S``)."""
        return self._compute_intensity_tl(
            num_r=num_r,
            num_z=num_z,
            r_grid=r_grid,
            z_grid=z_grid,
            cache_name="_semicoherent_tl_cache",
            semicoherent=True,
            beam_batch_size=beam_batch_size,
        )

    def _compute_intensity_tl(
        self,
        *,
        num_r: int,
        num_z: int,
        r_grid: np.ndarray,
        z_grid: np.ndarray,
        cache_name: str,
        semicoherent: bool,
        beam_batch_size: int | None,
    ):
        setattr(self, cache_name, None)
        power_cache_name = cache_name.replace("_tl_cache", "_intensity_cache")
        setattr(self, power_cache_name, None)
        self._intensity_ray_state_plan_cache = []
        beam_batch_size = self._bellhop_batch_size(beam_batch_size)
        if self.mode != "native" and beam_batch_size:
            raise NotImplementedError("beam_batch_size only applies to native 2D TL")
        if self.config.solver.type != "bellhop":
            raise NotImplementedError("Incoherent and semi-coherent TL are currently only supported for Bellhop.")

        r_grid, z_grid = self._bellhop_tl_axes(num_r, num_z, r_grid, z_grid)

        from pyacoustics.solvers.bellhop.beam import (
            compute_hat_intensity_field, compute_gaussian_fields, scale_intensity_field, power_to_tl,
            compute_pressure_field_cerveny_ray_centered, compute_pressure_field_cerveny_cartesian,
            compute_geometric_hat_ray_centered_field,
        )

        beam_type = getattr(self.config.solver, "beam_type", "default")
        if beam_type in {"simple_gaussian", "geometric_gaussian_ray_centered"}:
            raise NotImplementedError(f"{beam_type} has no native I/S field implementation; no Gaussian Cartesian fallback")
        line_source = getattr(self.config.solver, "source_type", "point") == "line"
        use_hat = beam_type in {"default", "geometric_hat"}
        source_depths = np.asarray(self.config.geometry.source.depths, dtype=np.float64)
        run_config = deepcopy(self.config)
        run_config.geometry.receivers.ranges = r_grid.tolist()
        run_config.geometry.receivers.depths = z_grid.tolist()
        solver = PyBellhop(run_config)
        power_by_source = []
        ray_state_plans = []
        for source_depth in source_depths:
            batches = (solver.iter_beam_batches(beam_batch_size, source_depth=float(source_depth)) if beam_batch_size else
                       (solver.run_beam_tracing(source_depth=float(source_depth)) for _ in range(1)))
            power_total = None
            for beam_data in batches:
                common = (r_grid, z_grid, beam_data["ray_r"], beam_data["ray_z"], beam_data["ray_c"], beam_data["ray_tau"])
                if beam_type in {"cerveny_cartesian", "cerveny_ray_centered"}:
                    dynamics = (beam_data["ray_p"], beam_data["ray_q"],
                                beam_data["ray_p_secondary"], beam_data["ray_q_secondary"])
                    tail = (beam_data["ray_amp"], beam_data["ray_phase"], beam_data["ray_npts"],
                            beam_data["ray_alphas"], run_config.frequency, beam_data["c_src"], beam_data["d_alpha"])
                    if beam_type == "cerveny_cartesian":
                        args = common + (beam_data["ray_xi"], beam_data["ray_zeta"]) + dynamics + (
                            beam_data["ray_dc_dr"], beam_data["ray_dc_dz"]) + tail
                        kernel = compute_pressure_field_cerveny_cartesian
                    else:
                        args = common + dynamics + tail
                        kernel = compute_pressure_field_cerveny_ray_centered
                    direction_args = ({"ray_xi":beam_data["ray_xi"], "ray_zeta":beam_data["ray_zeta"]}
                                      if beam_type == "cerveny_ray_centered" else {})
                    power = kernel(*args,
                        ray_top_bnc=beam_data["ray_top_bnc"], ray_bot_bnc=beam_data["ray_bot_bnc"],
                        reflection_phase_in_amplitude=True,
                        width=run_config.solver.cerveny_width,
                        epsilon_multiplier=float(run_config.solver.cerveny_epsilon_multiplier),
                        loop_range_km=float(run_config.solver.cerveny_loop_range_km),
                        beam_window=int(run_config.solver.cerveny_beam_window),
                        num_images=int(run_config.solver.cerveny_num_images),
                        component=run_config.solver.cerveny_component,
                        source_dc_dz=beam_data["source_dc_dz"],
                        surface_depth=float(run_config.environment.surface.depth or 0.),
                        bottom_depth=float(run_config.environment.bottom.depth or 0.),
                        line_source=line_source, coherent=False, semicoherent=semicoherent,
                        source_depth=float(source_depth), return_intensity=True, **direction_args)
                    del dynamics, tail, direction_args
                elif beam_type == "geometric_hat_ray_centered":
                    args = common + (beam_data["ray_q"], beam_data["ray_amp"], beam_data["ray_npts"],
                                     beam_data["ray_alphas"], run_config.frequency, beam_data["c_src"], beam_data["d_alpha"],
                                     beam_data["ray_xi"], beam_data["ray_zeta"])
                    power = compute_geometric_hat_ray_centered_field(*args, coherent=False,
                        semicoherent=semicoherent, source_depth=float(source_depth), line_source=line_source).real
                else:
                    args = common + (beam_data["ray_q"], beam_data["ray_amp"], beam_data["ray_npts"],
                                     beam_data["ray_alphas"], run_config.frequency, beam_data["c_src"], beam_data["d_alpha"])
                    if use_hat:
                        raw = compute_hat_intensity_field(*args, semicoherent=semicoherent,
                                                          source_depth=float(source_depth), line_source=line_source)
                    else:
                        _, _, raw = compute_gaussian_fields(*args, coherent=False, semicoherent=semicoherent,
                                                            source_depth=float(source_depth), line_source=line_source)
                    power = scale_intensity_field(r_grid, raw, line_source)
                    del raw
                if power_total is None:
                    power_total = power
                else:
                    power_total += power
                ray_state_plans.append({"source_depth_m":float(source_depth), **beam_data["beam_state_plan"]})
                del args, common, beam_data, power
            power_by_source.append(power_total)
        power_stack = np.stack(power_by_source, axis=0)
        tl_stack = power_to_tl(power_stack)
        TL = tl_stack[0] if source_depths.size == 1 else tl_stack
        power_grid = power_stack[0] if source_depths.size == 1 else power_stack
        setattr(self, cache_name, (TL, r_grid, z_grid))
        setattr(self, power_cache_name, (power_grid, r_grid, z_grid))
        self._intensity_ray_state_plan_cache = ray_state_plans
        return TL
    def run_arrivals(self, range_m: float, depth_m: float):
        """
        Extracts multi-path arrival information at a specific receiver location.
        """
        if self.mode == "legacy":
            if self.config.solver.type != "bellhop":
                raise NotImplementedError("Legacy arrivals analysis is currently only supported for Bellhop.")
            
            import tempfile
            import subprocess
            from pyacoustics.solvers.external_io import generate_at_bellhop_env, read_at_arr
            
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                env_file = tmp_path / "legacy_run.env"
                
                # 1. Update config geometry to match the single receiver requested
                # (Bellhop .arr output depends on the .env receiver grid)
                orig_rd = self.config.geometry.receivers.depths
                orig_rr = self.config.geometry.receivers.ranges
                self.config.geometry.receivers.depths = [depth_m]
                self.config.geometry.receivers.ranges = [range_m]
                
                try:
                    generate_at_bellhop_env(self.config, env_file, run_type="A")

                    # 2. Run Bellhop
                    exe_path = self.external_solver.bin_path / "bellhop"
                    if not exe_path.exists():
                        exe_path = self.external_solver.bin_path / "bellhop.exe"
                    
                    subprocess.run([str(exe_path), "legacy_run"], cwd=str(tmp_path), capture_output=True, check=True)
                    
                    # 3. Read .arr
                    arr_file = tmp_path / "legacy_run.arr"
                    if not arr_file.exists():
                        raise RuntimeError("Legacy bellhop failed to produce .arr file.")
                    
                    return read_at_arr(arr_file)
                finally:
                    # Restore original config
                    self.config.geometry.receivers.depths = orig_rd
                    self.config.geometry.receivers.ranges = orig_rr

        if self.config.solver.type != "bellhop":
            raise NotImplementedError("Arrivals analysis is currently only supported for Bellhop.")
        
        from pyacoustics.solvers.bellhop.arrivals import compute_arrivals
        return compute_arrivals(self.config, range_m, depth_m)

    def synthesize_arrivals(
        self,
        arrivals,
        source_waveform,
        *,
        sample_rate: float,
        output_mat_path: str = None,
        **kwargs,
    ):
        """Run delay-and-sum post-processing for an ``ArrivalData`` object."""
        from pyacoustics.postprocessing.delay_and_sum import delay_and_sum, save_matlab_timeseries

        result = delay_and_sum(arrivals, source_waveform, sample_rate=sample_rate, **kwargs)
        if output_mat_path is not None:
            save_matlab_timeseries(result, output_mat_path, plot_title=self.config.project)
        return result

    def synthesize_arrivals_file(
        self,
        arrivals_path: str,
        source_waveform,
        *,
        sample_rate: float,
        output_mat_path: str = None,
        **kwargs,
    ):
        """Run delay-and-sum post-processing for an AT ASCII ``.arr`` file."""
        from pyacoustics.postprocessing.delay_and_sum import synthesize_from_arrivals_file

        return synthesize_from_arrivals_file(
            arrivals_path,
            source_waveform,
            sample_rate=sample_rate,
            output_mat_path=output_mat_path,
            **kwargs,
        )

    def matched_filter_timeseries(self, result, replica_waveform, output_mat_path: str = None, **kwargs):
        """Apply matched filtering to a delay-and-sum result."""
        from pyacoustics.postprocessing.delay_and_sum import matched_filter_timeseries, save_matched_filter_matlab

        matched = matched_filter_timeseries(result, replica_waveform, **kwargs)
        if output_mat_path is not None:
            save_matched_filter_matlab(matched, output_mat_path, plot_title=self.config.project)
        return matched

    def run_eigenrays(
        self,
        range_m: float,
        depth_m: float,
        *,
        angle_samples: int = None,
        tolerance_m: float = 0.25,
        max_iterations: int = 40,
        save_path: str = None,
    ):
        """
        Find native 2D geometric eigenrays to a receiver location.

        If save_path is provided, writes an AT-compatible ASCII .ray file.
        """
        if self.config.solver.type != "bellhop":
            raise NotImplementedError("Eigenray search is currently only supported for Bellhop.")

        from pyacoustics.solvers.bellhop.eigenrays import compute_eigenrays, write_eigenrays_ray_ascii

        eigenrays = compute_eigenrays(
            self.config,
            range_m,
            depth_m,
            angle_samples=angle_samples,
            tolerance_m=tolerance_m,
            max_iterations=max_iterations,
        )
        if save_path is not None:
            write_eigenrays_ray_ascii(save_path, self.config, eigenrays)
        return eigenrays

    def compute_arrival_grid(
        self,
        save_path: str = None,
        max_arrivals: int = 200,
        beam_shape: Literal["hat", "gaussian"] = "hat",
        method: Literal["beam", "eigenray"] = "beam",
        eigenray_tolerance_m: float = 0.25,
        eigenray_angle_samples: int = None,
        receiver_bearings: np.ndarray = None,
        tolerance_m: float = None,
    ):
        """
        Computes native Bellhop/Bellhop3D arrivals on the configured receiver grid.

        If save_path is provided, writes an AT-compatible ASCII .arr file.
        """
        if self.config.solver.type == "bellhop3d":
            from pyacoustics.solvers.bellhop3d.arrivals import compute_arrival_grid_3d, write_arrival_grid_3d

            grid = compute_arrival_grid_3d(
                self.config,
                max_arrivals=max_arrivals,
                receiver_bearings=receiver_bearings,
                tolerance_m=tolerance_m,
            )
            if save_path is not None:
                write_arrival_grid_3d(save_path, grid)
            return grid

        if self.config.solver.type != "bellhop":
            raise NotImplementedError("Arrival grids are currently only supported for Bellhop and Bellhop3D.")

        from pyacoustics.solvers.bellhop.arrivals import compute_arrival_grid, write_arrivals_ascii

        grid = compute_arrival_grid(
            self.config,
            max_arrivals=max_arrivals,
            beam_shape=beam_shape,
            method=method,
            eigenray_tolerance_m=eigenray_tolerance_m,
            eigenray_angle_samples=eigenray_angle_samples,
        )
        if save_path is not None:
            source_type = "X" if getattr(self.config.solver, "source_type", "point") == "line" else "P"
            write_arrivals_ascii(save_path, grid, source_type=source_type)
        return grid

    def compare_arrivals_with_at(
        self,
        *,
        max_arrivals: int = 200,
        delay_tolerance: float = 0.02,
        at_bin_path: str = None,
        run_type: str = "A",
        beam_shape: Literal["hat", "gaussian"] = "hat",
        method: Literal["beam", "eigenray"] = "beam",
        eigenray_tolerance_m: float = 0.25,
        eigenray_angle_samples: int = None,
    ):
        """
        Compare native Bellhop arrivals against AT Bellhop .arr output.
        """
        if self.config.solver.type != "bellhop":
            raise NotImplementedError("Arrival parity comparison is currently only supported for Bellhop.")

        from pyacoustics.solvers.bellhop.arrival_parity import (
            compare_arrival_data,
            compute_native_arrival_data,
            run_at_arrival_data,
        )

        at_data = run_at_arrival_data(self.config, at_bin_path=at_bin_path, run_type=run_type)
        native_data = compute_native_arrival_data(
            self.config,
            max_arrivals=max_arrivals,
            beam_shape=beam_shape,
            method=method,
            eigenray_tolerance_m=eigenray_tolerance_m,
            eigenray_angle_samples=eigenray_angle_samples,
        )
        return compare_arrival_data(at_data, native_data, delay_tolerance=delay_tolerance)

    def compare_bellhop3d_arrivals_with_at(
        self,
        *,
        max_arrivals: int = 200,
        delay_tolerance: float = 0.02,
        angle_tolerance: float = None,
        tolerance_m: float = None,
        at_bin_path: str = None,
        run_type: str = "A",
    ):
        """
        Compare native Bellhop3D arrivals against AT Bellhop3D .arr output.
        """
        if self.config.solver.type != "bellhop3d":
            raise NotImplementedError("Bellhop3D arrival parity comparison is only supported for Bellhop3D.")

        from pyacoustics.solvers.bellhop3d.arrival_parity import run_bellhop3d_arrival_parity

        return run_bellhop3d_arrival_parity(
            self.config,
            at_bin_path=at_bin_path,
            run_type=run_type,
            delay_tolerance_s=delay_tolerance,
            angle_tolerance_deg=angle_tolerance,
            tolerance_m=tolerance_m,
            max_arrivals=max_arrivals,
        )

    def compare_rays_with_at(
        self,
        *,
        max_range_m: float = None,
        sample_count: int = 101,
        at_bin_path: str = None,
    ):
        """
        Compare native Bellhop ray paths against AT Bellhop .ray output.
        """
        if self.config.solver.type != "bellhop":
            raise NotImplementedError("Ray parity comparison is currently only supported for Bellhop.")

        from pyacoustics.solvers.bellhop.ray_parity import (
            compare_ray_records,
            compute_native_ray_records,
            run_at_ray_records,
        )

        at_records = run_at_ray_records(self.config, at_bin_path=at_bin_path)
        native_records = compute_native_ray_records(self.config)
        return compare_ray_records(
            at_records,
            native_records,
            max_range_m=max_range_m,
            sample_count=sample_count,
        )

    def compare_bellhop3d_rays_with_at(
        self,
        *,
        max_range_m: float = None,
        at_bin_path: str = None,
        run_type: str = "R",
    ):
        """
        Compare native Bellhop3D ray paths against AT Bellhop3D .ray output.
        """
        if self.config.solver.type != "bellhop3d":
            raise NotImplementedError("Bellhop3D ray parity comparison is only supported for Bellhop3D.")

        from pyacoustics.solvers.bellhop3d.ray_parity import run_bellhop3d_ray_parity

        return run_bellhop3d_ray_parity(
            self.config,
            at_bin_path=at_bin_path,
            run_type=run_type,
            max_range_m=max_range_m,
        )

    def compare_tl_with_at(
        self,
        *,
        r_grid: np.ndarray = None,
        z_grid: np.ndarray = None,
        run_type: Literal["C", "I", "S"] = "C",
        at_bin_path: str = None,
    ):
        """
        Compare native Bellhop TL against AT Bellhop .shd output.
        """
        if self.config.solver.type != "bellhop":
            raise NotImplementedError("Bellhop TL parity comparison is currently only supported for Bellhop.")

        from pyacoustics.solvers.bellhop.tl_parity import (
            compare_tl_grids,
            compute_native_tl_grid,
            run_at_tl_grid,
        )

        if r_grid is None:
            r_grid = np.asarray(self.config.geometry.receivers.ranges, dtype=np.float64)
        if z_grid is None:
            z_grid = np.asarray(self.config.geometry.receivers.depths, dtype=np.float64)

        at_tl = run_at_tl_grid(self.config, r_grid, z_grid, run_type=run_type, at_bin_path=at_bin_path)
        native_tl = compute_native_tl_grid(self.config, r_grid, z_grid, run_type=run_type)
        return compare_tl_grids(at_tl, native_tl)

    def compare_kraken_tl_with_at(
        self,
        *,
        r_grid: np.ndarray = None,
        z_grid: np.ndarray = None,
        at_bin_path: str = None,
        return_report: bool = False,
        case_name: str = "kraken-tl-parity",
    ):
        """
        Compare native Kraken TL against AT Kraken/KRAKENC + Field output.
        """
        if self.config.solver.type != "normal_modes":
            raise NotImplementedError("Kraken TL parity comparison is currently only supported for normal_modes.")

        from pyacoustics.solvers.kraken.tl_parity import (
            run_kraken_tl_parity,
        )

        if r_grid is None:
            r_grid = np.asarray(self.config.geometry.receivers.ranges, dtype=np.float64)
        if z_grid is None:
            z_grid = np.asarray(self.config.geometry.receivers.depths, dtype=np.float64)

        report = run_kraken_tl_parity(
            self.config,
            r_grid,
            z_grid,
            at_bin_path=at_bin_path,
            case_name=case_name,
        )
        return report if return_report else report.tl_metrics

    def compare_bellhop3d_tl_with_at(
        self,
        *,
        theta_grid_deg: np.ndarray = None,
        r_grid: np.ndarray = None,
        z_grid: np.ndarray = None,
        at_bin_path: str = None,
        run_type: Literal["C", "I", "S"] = "C",
        min_range_m: float = None,
        active_tl_max_db: float = 190.0,
    ):
        """
        Compare native Bellhop3D receiver-grid TL against AT Bellhop3D .shd output.
        """
        if self.config.solver.type != "bellhop3d":
            raise NotImplementedError("Bellhop3D TL parity comparison is only supported for Bellhop3D.")

        from pyacoustics.solvers.bellhop3d.tl_parity import (
            compare_tl_grids_3d,
            compute_native_tl_grid_3d,
            run_at_tl_grid_3d,
        )

        if theta_grid_deg is None:
            theta_grid_deg = np.asarray(getattr(self.config.solver, "receiver_bearings", [0.0]), dtype=np.float64)
        if r_grid is None:
            r_grid = np.asarray(self.config.geometry.receivers.ranges, dtype=np.float64)
        if z_grid is None:
            z_grid = np.asarray(self.config.geometry.receivers.depths, dtype=np.float64)

        at_tl = run_at_tl_grid_3d(
            self.config,
            theta_grid_deg,
            r_grid,
            z_grid,
            at_bin_path=at_bin_path,
            run_type=run_type,
        )
        native_tl = compute_native_tl_grid_3d(
            self.config, theta_grid_deg, r_grid, z_grid, run_type=run_type
        )
        return compare_tl_grids_3d(
            at_tl,
            native_tl,
            r_grid=r_grid,
            min_range_m=min_range_m,
            active_tl_max_db=active_tl_max_db,
        )

    def compute_coherent_tl_3d(
        self,
        num_x: int = 50,
        num_y: int = 50,
        num_z: int = 50,
        save_path: str = None,
        save_shd_path: str = None,
        grid_mode: Literal["voxel", "receiver"] = "voxel",
    ):
        """
        Computes coherent 3D Transmission Loss using 3D Gaussian beams.

        ``grid_mode="voxel"`` returns a Cartesian visualization grid with
        shape ``(x, y, z)``. ``grid_mode="receiver"`` returns the AT-style
        receiver grid with shape ``(bearing, depth, range)`` and stores it in
        ``_coherent_tl_receiver_grid_3d``.
        """
        if self.config.solver.type != "bellhop3d":
            raise RuntimeError("Must use Bellhop3D solver for 3D TL computation.")

        grid_mode_normalized = grid_mode.lower()
        if grid_mode_normalized not in {"voxel", "receiver"}:
            raise ValueError("grid_mode must be either 'voxel' or 'receiver'")
        if grid_mode_normalized == "receiver":
            theta_grid_deg = np.array([0.0], dtype=np.float64)
            r_grid = np.linspace(0.0, max(self.config.geometry.receivers.ranges), num_x)
            z_grid = np.linspace(0.0, self.config.environment.bottom.depth or 5000.0, num_z)
            return self.compute_coherent_tl_3d_receiver_grid(
                theta_grid_deg=theta_grid_deg,
                r_grid=r_grid,
                z_grid=z_grid,
                save_shd_path=save_shd_path,
            )
            
        from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
        solver = PyBellhop3D(self.config)
        
        beam_data = solver.run_beam_tracing()
        
        r_max = max(self.config.geometry.receivers.ranges)
        z_max = self.config.environment.bottom.depth or 5000.0
        
        # Symmetric 3D spatial voxel grid centered at the source
        x_grid = np.linspace(-r_max, r_max, num_x)
        y_grid = np.linspace(-r_max, r_max, num_y)
        z_grid = np.linspace(0.0, z_max, num_z)
        
        from pyacoustics.solvers.bellhop3d.beam import compute_tl_field_coherent_3d
        
        TL = compute_tl_field_coherent_3d(
            x_grid, y_grid, z_grid,
            beam_data["rays_x"], beam_data["rays_y"], beam_data["rays_z"],
            beam_data["rays_q11"], beam_data["rays_q12"], beam_data["rays_q21"], beam_data["rays_q22"],
            beam_data["rays_amp"], beam_data["rays_tau"], beam_data["rays_kmah"], beam_data["rays_cpath"], beam_data["rays_phi"], beam_data["rays_elev"],
            beam_data["freq"], beam_data["c_src"],
            beam_data["d_azim"], beam_data["d_elev"]
        )
        
        self._coherent_tl_cache_3d = (TL, x_grid, y_grid, z_grid)
        
        # Output slice plots if requested
        if save_path:
            import matplotlib.pyplot as plt
            # Create a 2x2 plot showing different slices
            fig, axs = plt.subplots(2, 2, figsize=(14, 10))
            
            from pyacoustics.plot import get_auto_clim
            vmin, vmax = get_auto_clim(TL)
            
            # Slice 1: XY plane at mid depth
            mid_z_idx = num_z // 2
            im0 = axs[0, 0].imshow(
                TL[:, :, mid_z_idx].T, 
                extent=[x_grid[0]/1000, x_grid[-1]/1000, y_grid[0]/1000, y_grid[-1]/1000],
                aspect='auto', cmap='jet_r', vmin=vmin, vmax=vmax, origin='lower'
            )
            axs[0, 0].set_title(f"XY Plane (Depth={z_grid[mid_z_idx]:.0f}m)")
            axs[0, 0].set_xlabel("X (km)"); axs[0, 0].set_ylabel("Y (km)")
            
            # Slice 2: XZ plane at Y=0
            zero_y_idx = np.argmin(np.abs(y_grid))
            axs[0, 1].imshow(
                TL[:, zero_y_idx, :].T, 
                extent=[x_grid[0]/1000, x_grid[-1]/1000, z_max, 0],
                aspect='auto', cmap='jet_r', vmin=vmin, vmax=vmax
            )
            axs[0, 1].set_title(f"XZ Plane (Y={y_grid[zero_y_idx]:.0f}m)")
            axs[0, 1].set_xlabel("X (km)"); axs[0, 1].set_ylabel("Depth (m)")
            
            # Slice 3: YZ plane at X=0
            zero_x_idx = np.argmin(np.abs(x_grid))
            axs[1, 0].imshow(
                TL[zero_x_idx, :, :].T, 
                extent=[y_grid[0]/1000, y_grid[-1]/1000, z_max, 0],
                aspect='auto', cmap='jet_r', vmin=vmin, vmax=vmax
            )
            axs[1, 0].set_title(f"YZ Plane (X={x_grid[zero_x_idx]:.0f}m)")
            axs[1, 0].set_xlabel("Y (km)"); axs[1, 0].set_ylabel("Depth (m)")
            
            axs[1, 1].axis('off')
            plt.colorbar(im0, ax=axs[1,1], fraction=0.5, label='Transmission Loss (dB)')
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            
        return TL

    def compute_coherent_tl_3d_receiver_grid(
        self,
        theta_grid_deg: np.ndarray = None,
        r_grid: np.ndarray = None,
        z_grid: np.ndarray = None,
        save_shd_path: str = None,
        mask_below_bathymetry: bool = False,
        mode_addition: str = "coherent",
    ):
        """
        Computes 3D TL directly on the Bellhop3D receiver grid.

        The returned TL has shape (theta, depth, range), matching AT .shd
        ordering before singleton bearing dimensions are squeezed by readers.
        """
        if self.config.solver.type != "bellhop3d":
            raise RuntimeError("Must use Bellhop3D solver for 3D TL computation.")
        if mode_addition not in {"coherent", "incoherent", "semicoherent"}:
            raise ValueError("Bellhop3D mode_addition must be 'coherent', 'incoherent', or 'semicoherent'")
        incoherent = mode_addition != "coherent"
        semicoherent = mode_addition == "semicoherent"

        cache_prefix = {"coherent":"_coherent", "incoherent":"_incoherent", "semicoherent":"_semicoherent"}[mode_addition]
        for suffix in ("tl_receiver_grid_3d", "pressure_receiver_grid_3d", "pressure_receiver_grid_3d_full"):
            setattr(self, f"{cache_prefix}_{suffix}", None)

        if theta_grid_deg is None:
            configured = self.config.geometry.receivers.bearings_deg
            if configured is None:
                configured = self.config.solver.receiver_bearings
            theta_grid_deg = np.array([0.] if configured is None else configured, dtype=np.float64)
        else:
            theta_grid_deg = np.asarray(theta_grid_deg, dtype=np.float64)

        if r_grid is None:
            r_max = max(self.config.geometry.receivers.ranges)
            r_grid = np.linspace(0.0, r_max, 100)
        else:
            r_grid = np.asarray(r_grid, dtype=np.float64)

        if z_grid is None:
            z_max = self.config.environment.bottom.depth or 5000.0
            z_grid = np.linspace(0.0, z_max, 100)
        else:
            z_grid = np.asarray(z_grid, dtype=np.float64)

        for name, values in (("theta_grid_deg", theta_grid_deg), ("r_grid", r_grid), ("z_grid", z_grid)):
            if values.ndim != 1 or not values.size or not np.isfinite(values).all():
                raise ValueError(f"Bellhop3D {name} must be a nonempty finite 1D axis")
        if np.any(r_grid < 0) or np.max(r_grid) <= 0:
            raise ValueError("Bellhop3D ranges must be nonnegative and include a positive value")
        theta_grid_deg, r_grid, z_grid = theta_grid_deg.copy(), r_grid.copy(), z_grid.copy()
        ordered_ranges, range_inverse = np.unique(r_grid, return_inverse=True)

        from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
        from pyacoustics.solvers.bellhop3d.beam import compute_pressure_field_receiver_grid_3d

        source_depths = np.asarray(self.config.geometry.source.depths, dtype=np.float64)
        source_x = np.asarray([0.] if self.config.geometry.source.x is None else self.config.geometry.source.x, dtype=np.float64)
        source_y = np.asarray([0.] if self.config.geometry.source.y is None else self.config.geometry.source.y, dtype=np.float64)
        for name, values in (("source depths",source_depths),("source x",source_x),("source y",source_y)):
            if values.ndim != 1 or not values.size or not np.isfinite(values).all():
                raise ValueError(f"Bellhop3D {name} must be a nonempty finite 1D axis")
        from pyacoustics.solvers.bellhop3d.resources import output_budget_mib
        output_budget = output_budget_mib(self.config.solver.max_output_mib)
        cells = int(source_x.size)*int(source_y.size)*int(theta_grid_deg.size)*int(source_depths.size)*int(z_grid.size)*int(r_grid.size)
        if cells*48 > output_budget*2**20:
            raise MemoryError("Bellhop3D receiver-grid output exceeds max_output_mib; no tensor allocated")
        pressure_by_source = np.empty(
            (source_x.size, source_y.size, theta_grid_deg.size, source_depths.size, z_grid.size, r_grid.size),
            dtype=np.complex128,
        )
        for isx, source_x_value in enumerate(source_x):
            for isy, source_y_value in enumerate(source_y):
                for isd, source_depth in enumerate(source_depths):
                    source_config = deepcopy(self.config)
                    source_config.geometry.source.depths = [float(source_depth)]
                    source_config.geometry.source.x = [float(source_x_value)]
                    source_config.geometry.source.y = [float(source_y_value)]
                    source_config.geometry.receivers.ranges = r_grid.tolist()
                    source_config.geometry.receivers.depths = z_grid.tolist()
                    source_config.geometry.receivers.bearings_deg = theta_grid_deg.tolist()
                    source_config.solver.receiver_bearings = theta_grid_deg.tolist()
                    solver = PyBellhop3D(source_config)
                    use_parallel = os.environ.get("PYACOUSTICS_BELLHOP3D_PARALLEL", "1") != "0"
                    if use_parallel:
                        pressure_by_source[isx, isy, :, isd, :, :] = solver.compute_receiver_grid_pressure(
                            theta_grid_deg,
                            ordered_ranges,
                            z_grid,
                            incoherent=incoherent,
                            semicoherent=semicoherent,
                            parallel=True,
                        )[..., range_inverse]
                    else:
                        beam_data = solver.run_beam_tracing(semicoherent=semicoherent)
                        pressure_by_source[isx, isy, :, isd, :, :] = compute_pressure_field_receiver_grid_3d(
                            theta_grid_deg, ordered_ranges, z_grid,
                            beam_data["rays_x"], beam_data["rays_y"], beam_data["rays_z"],
                            beam_data["rays_q11"], beam_data["rays_q12"], beam_data["rays_q21"], beam_data["rays_q22"],
                            beam_data["rays_amp"], beam_data["rays_tau"], beam_data["rays_kmah"], beam_data["rays_cpath"], beam_data["rays_phi"], beam_data["rays_elev"],
                            beam_data["freq"], beam_data["c_src"],
                            float(source_x_value), float(source_y_value),
                            beam_data["d_azim"], beam_data["d_elev"],
                            incoherent,
                            rays_terminal_derivatives=beam_data["rays_terminal_derivatives"],
                        )[..., range_inverse]
                        del beam_data

        if mask_below_bathymetry:
            _mask_bellhop3d_pressure_below_bathymetry(
                pressure_by_source,
                source_x=source_x,
                source_y=source_y,
                theta_grid_deg=theta_grid_deg,
                r_grid=r_grid,
                z_grid=z_grid,
                bathymetry_3d=getattr(self.config.environment.bottom, "bathymetry_3d", None),
            )

        pressure_4d = pressure_by_source[0, 0]
        pressure_grid = pressure_4d[:, 0] if source_depths.size == 1 else pressure_4d
        if source_x.size * source_y.size > 1:
            pressure_grid = pressure_by_source
        if incoherent:
            pressure_abs = np.sqrt(np.maximum(np.real(pressure_grid), 0.0))
        else:
            pressure_abs = np.abs(pressure_grid)
        TL = -20.0 * np.log10(np.maximum(pressure_abs, 1.0e-20))
        TL[pressure_abs < 1.0e-20] = 200.0
        cache_prefix = {
            "coherent": "_coherent",
            "incoherent": "_incoherent",
            "semicoherent": "_semicoherent",
        }[mode_addition]
        setattr(self, f"{cache_prefix}_tl_receiver_grid_3d", (TL, theta_grid_deg, r_grid, z_grid))
        setattr(self, f"{cache_prefix}_pressure_receiver_grid_3d", (pressure_grid, theta_grid_deg, r_grid, z_grid))
        setattr(self, f"{cache_prefix}_pressure_receiver_grid_3d_full", (pressure_by_source, theta_grid_deg, r_grid, z_grid))
        if save_shd_path is not None:
            from pyacoustics.solvers.external_io import write_at_shd

            pressure_for_shd = pressure_by_source if source_x.size * source_y.size > 1 else pressure_4d
            write_at_shd(
                save_shd_path,
                pressure_for_shd,
                z_grid,
                r_grid,
                title=self.config.project,
                frequency=self.config.frequency,
                source_depths_m=source_depths,
                source_x_m=source_x,
                source_y_m=source_y,
                bearings_deg=theta_grid_deg,
            )
        return TL

    def compute_incoherent_tl_3d_receiver_grid(self, **kwargs):
        """Compute Bellhop3D receiver-grid TL by summing beam intensities."""
        kwargs["mode_addition"] = "incoherent"
        return self.compute_coherent_tl_3d_receiver_grid(**kwargs)

    def compute_semicoherent_tl_3d_receiver_grid(self, **kwargs):
        """Compute Bellhop3D receiver-grid TL with AT's Lloyd-mirror source factor."""
        kwargs["mode_addition"] = "semicoherent"
        return self.compute_coherent_tl_3d_receiver_grid(**kwargs)
