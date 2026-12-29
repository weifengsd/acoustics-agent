import numpy as np
from typing import List, Tuple, Optional
from pyacoustics.schema import SimulationConfig
from pyacoustics.environment import SSPInterpolator
from pyacoustics.solvers.bellhop3d.water import prepare_water_profile
from pyacoustics.solvers.bellhop.step import evaluate_step_ssp, sample_step_gradients
from pyacoustics.solvers.bellhop.resources import beam_state_plan, require_beam_state_budget, returned_beam_state_bytes
from pyacoustics.solvers.bellhop.tracer import trace_single_ray, trace_beam_ray, MAX_STEPS
from pyacoustics.solvers.source_pattern import source_beam_pattern_amplitudes
from pyacoustics.solvers.attenuation import (
    attenuation_array_to_db_per_wavelength,
    attenuation_to_db_per_wavelength,
    grain_size_to_geoacoustic,
)

class PyBellhop:
    """Core orchestrator for the Bellhop ray tracing solver."""
    
    def __init__(self, config: SimulationConfig):
        self.config = config
        self._refresh_configuration()

    def _refresh_configuration(self):
        config = self.config
        if config.environment.ssp.type != "analytic":
            depths=np.asarray([p.depth for p in config.environment.ssp.data],dtype=float)
            speeds=np.asarray([p.c for p in config.environment.ssp.data],dtype=float)
            if len(depths)<2 or not np.isfinite(depths).all() or not np.all(np.diff(depths)>0) or not np.all(np.isfinite(speeds)&(speeds>0)):
                raise ValueError("Bellhop 2D SSP requires increasing finite depths and positive finite speeds")
        if any(point.density != 1.0 for point in config.environment.ssp.data):
            raise NotImplementedError("Native Bellhop 2D currently requires water density 1 g/cm^3")
        if any(boundary.rms_roughness_m not in (None,0.) for boundary in (config.environment.surface,config.environment.bottom)):
            raise NotImplementedError("Native Bellhop 2D does not implement boundary roughness/scattering")
        if config.environment.absorption_model is None and not any(p.attenuation != 0 for p in config.environment.ssp.data):
            self.water_z = np.zeros(0)
            self.water_c = np.zeros(0,dtype=np.complex128)
            self.water_coefficients = np.zeros((4,1),dtype=np.complex128)
        else:
            self.water_z, self.water_c, self.water_coefficients = prepare_water_profile(config.environment, config.frequency)
        self.has_water_loss = len(self.water_z) > 0
        if self.has_water_loss and config.environment.ssp.type not in {"c-linear", "spline", "pchip", "n2-linear"}:
            raise NotImplementedError("Bellhop 2D path-integrated water loss currently requires a 1D C/S/P/N profile")
        self.ssp_interp = SSPInterpolator(config.environment.ssp)
        
        # Determine boundaries
        self.z_surface = config.environment.surface.depth if config.environment.surface.depth is not None else 0.0
        self.z_bottom = config.environment.bottom.depth

        # Parse surface altimetry. Values are z coordinates in meters
        # with positive depth downward, matching the internal ray state.
        if config.environment.surface.altimetry:
            ati_data = np.array(config.environment.surface.altimetry, dtype=np.float64)
            self.ati_r = ati_data[:, 0]
            self.ati_z = ati_data[:, 1]
        else:
            self.ati_r = np.array([0.0, 1e9], dtype=np.float64)
            self.ati_z = np.array([self.z_surface, self.z_surface], dtype=np.float64)
        self.ati_curvilinear = 1 if getattr(config.environment.surface, "altimetry_interpolation", None) == "C" else 0

        if config.environment.surface.altimetry_geoacoustics:
            ati_geo = np.array(config.environment.surface.altimetry_geoacoustics, dtype=np.float64)
            self.ati_geo_cp = ati_geo[:, 0]
            self.ati_geo_cs = ati_geo[:, 1]
            self.ati_geo_rho = ati_geo[:, 2]
            self.ati_geo_alpha = ati_geo[:, 3]
            self.ati_geo_alpha_s = ati_geo[:, 4]
        else:
            self.ati_geo_cp = np.zeros(0, dtype=np.float64)
            self.ati_geo_cs = np.zeros(0, dtype=np.float64)
            self.ati_geo_rho = np.zeros(0, dtype=np.float64)
            self.ati_geo_alpha = np.zeros(0, dtype=np.float64)
            self.ati_geo_alpha_s = np.zeros(0, dtype=np.float64)
        
        # Parse Bathymetry
        if config.environment.bottom.bathymetry:
            bty_data = np.array(config.environment.bottom.bathymetry, dtype=np.float64)
            self.bty_r = bty_data[:, 0]
            self.bty_z = bty_data[:, 1]
        else:
            self.bty_r = np.array([0.0, 1e9], dtype=np.float64)
            self.bty_z = np.array([self.z_bottom, self.z_bottom], dtype=np.float64)
        self.bty_curvilinear = 1 if getattr(config.environment.bottom, "bathymetry_interpolation", None) == "C" else 0

        if config.environment.bottom.bathymetry_geoacoustics:
            bty_geo = np.array(config.environment.bottom.bathymetry_geoacoustics, dtype=np.float64)
            self.bty_geo_cp = bty_geo[:, 0]
            self.bty_geo_cs = bty_geo[:, 1]
            self.bty_geo_rho = bty_geo[:, 2]
            self.bty_geo_alpha = bty_geo[:, 3]
            self.bty_geo_alpha_s = bty_geo[:, 4]
        else:
            self.bty_geo_cp = np.zeros(0, dtype=np.float64)
            self.bty_geo_cs = np.zeros(0, dtype=np.float64)
            self.bty_geo_rho = np.zeros(0, dtype=np.float64)
            self.bty_geo_alpha = np.zeros(0, dtype=np.float64)
            self.bty_geo_alpha_s = np.zeros(0, dtype=np.float64)

        self.surface_refl_angles, self.surface_refl_amp, self.surface_refl_phase = self._reflection_arrays(
            config.environment.surface.reflection_table
        )
        self.bottom_refl_angles, self.bottom_refl_amp, self.bottom_refl_phase = self._reflection_arrays(
            config.environment.bottom.reflection_table
        )

        surface_type = getattr(config.environment.surface, "type", "vacuum")
        self.surf_rho = config.environment.surface.density if getattr(config.environment.surface, "density", None) else 1.0
        self.surf_c_s = config.environment.surface.c_s if getattr(config.environment.surface, "c_s", None) else 0.0
        self.surf_grain_speed_ratio = 0.0
        self.surf_grain_loss_parameter = 0.0
        if surface_type == "grain-size":
            if config.environment.surface.grain_size_phi is None:
                raise ValueError("Bellhop 2D grain-size surface requires grain_size_phi")
            if len(self.ati_geo_cp) > 0:
                raise ValueError("Bellhop 2D grain-size surface cannot mix five-column altimetry geoacoustics")
            self.surf_grain_speed_ratio, self.surf_rho, self.surf_grain_loss_parameter = grain_size_to_geoacoustic(config.environment.surface.grain_size_phi)
            self.surf_c_s = 0.0
        if surface_type == "rigid":
            self.surf_c = -1.0
        elif surface_type == "acousto-elastic":
            self.surf_c = config.environment.surface.c_p if getattr(config.environment.surface, "c_p", None) else 1600.0
        else:
            self.surf_c = 0.0
        attenuation_unit = config.environment.attenuation_units
        self.ati_geo_alpha = attenuation_array_to_db_per_wavelength(
            self.ati_geo_alpha, self.ati_geo_cp, config.frequency, attenuation_unit
        )
        self.ati_geo_alpha_s = attenuation_array_to_db_per_wavelength(
            self.ati_geo_alpha_s, self.ati_geo_cs, config.frequency, attenuation_unit
        )
        self.bty_geo_alpha = attenuation_array_to_db_per_wavelength(
            self.bty_geo_alpha, self.bty_geo_cp, config.frequency, attenuation_unit
        )
        self.bty_geo_alpha_s = attenuation_array_to_db_per_wavelength(
            self.bty_geo_alpha_s, self.bty_geo_cs, config.frequency, attenuation_unit
        )
        self.surf_alpha = attenuation_to_db_per_wavelength(
            getattr(config.environment.surface, "attenuation_p", 0.0) or 0.0, self.surf_c, config.frequency, attenuation_unit
        )
        self.surf_alpha_s = attenuation_to_db_per_wavelength(
            getattr(config.environment.surface, "attenuation_s", 0.0) or 0.0,
            self.surf_c_s,
            config.frequency,
            attenuation_unit,
        )
        if surface_type == "grain-size":
            self.surf_alpha = self.surf_alpha_s = 0.0

        # Bottom properties for reflection coefficients
        bottom_type = getattr(config.environment.bottom, "type", "acousto-elastic")
        self.bot_rho = config.environment.bottom.density if hasattr(config.environment.bottom, 'density') and config.environment.bottom.density else 1.8
        self.bot_c_s = config.environment.bottom.c_s if hasattr(config.environment.bottom, 'c_s') and config.environment.bottom.c_s else 0.0
        self.bot_alpha = config.environment.bottom.attenuation_p if hasattr(config.environment.bottom, 'attenuation_p') and config.environment.bottom.attenuation_p else 0.0
        self.bot_alpha_s = config.environment.bottom.attenuation_s if hasattr(config.environment.bottom, 'attenuation_s') and config.environment.bottom.attenuation_s else 0.0
        self.bot_grain_speed_ratio = 0.0
        self.bot_grain_loss_parameter = 0.0
        if bottom_type == "grain-size":
            if config.environment.bottom.grain_size_phi is None:
                raise ValueError("Bellhop 2D grain-size bottom requires grain_size_phi")
            if len(self.bty_geo_cp) > 0:
                raise ValueError("Bellhop 2D grain-size bottom cannot mix five-column bathymetry geoacoustics")
            self.bot_grain_speed_ratio, self.bot_rho, self.bot_grain_loss_parameter = grain_size_to_geoacoustic(config.environment.bottom.grain_size_phi)
            self.bot_c_s = self.bot_alpha = self.bot_alpha_s = 0.0
        if bottom_type in ("vacuum", "rigid"):
            self.bot_c = 0.0 if bottom_type == "vacuum" else -1.0
            self.bot_c_s = 0.0
            self.bot_alpha = 0.0
            self.bot_alpha_s = 0.0
        elif bottom_type == "grain-size":
            self.bot_c = 0.0
        else:
            self.bot_c = config.environment.bottom.c_p if hasattr(config.environment.bottom, 'c_p') and config.environment.bottom.c_p else 1600.0
        self.bot_alpha = attenuation_to_db_per_wavelength(self.bot_alpha, self.bot_c, config.frequency, attenuation_unit)
        self.bot_alpha_s = attenuation_to_db_per_wavelength(self.bot_alpha_s, self.bot_c_s, config.frequency, attenuation_unit)
        
        # Max trace range is the max receiver range
        self.r_max = max(config.geometry.receivers.ranges)

        # Determine step size
        self.h = config.solver.step_size
        if self.h <= 0.0:
            # Adaptive step size: Try to use a step size that resolves the path
            # within a safe margin of MAX_STEPS (100,000). We aim for max 50,000 steps.
            self.h = max(self.r_max / 50000.0, 1.0)
        self.ssp_r_arr = self.ssp_interp.r_arr

    @staticmethod
    def _reflection_arrays(table):
        if not table:
            empty = np.zeros(0, dtype=np.float64)
            return empty, empty, empty
        arr = np.array(table, dtype=np.float64)
        order = np.argsort(arr[:, 0])
        arr = arr[order]
        return arr[:, 0], arr[:, 1], arr[:, 2]

    def _prepare_ssp_arrays(self):
        """Prepare SSP arrays for Numba-compiled functions."""
        if self.ssp_interp.type == "c-linear":
            ssp_type_int = 0
        elif self.ssp_interp.type in {"spline", "pchip"}:
            ssp_type_int = 1
        elif self.ssp_interp.type == "n2-linear":
            ssp_type_int = 2
        elif self.ssp_interp.type == "quad-2d":
            ssp_type_int = 3
        elif self.ssp_interp.type == "analytic":
            ssp_type_int = 4
        else:
            raise NotImplementedError(f"SSP type {self.ssp_interp.type} not implemented yet.")
            
        z_arr = self.ssp_interp.z_arr
        c_arr = self.ssp_interp.c_arr
        if ssp_type_int == 3:
            if self.ssp_interp.c_matrix is None:
                raise ValueError("quad-2d SSP requires c_matrix")
            c_coeffs = self.ssp_interp.c_matrix
        else:
            c_coeffs = self.ssp_interp.c_coeffs if self.ssp_interp.c_coeffs is not None else np.zeros((4, 1))
        return ssp_type_int, z_arr, c_arr, c_coeffs

    def _beam_count(self, source_depth=None):
        """Resolve the full fan without allocating its angle vector."""
        alpha_start, alpha_end = self.config.solver.angles
        num_beams = self.config.solver.num_beams
        
        if num_beams == 0:
            # Auto-calculate optimal number of beams (Bellhop logic)
            z_src = self.config.geometry.source.depths[0] if source_depth is None else float(source_depth)
            ssp_type_int, z_arr, c_arr, c_coeffs = self._prepare_ssp_arrays()
            from pyacoustics.environment import (
                evaluate_analytic_munk_ssp,
                evaluate_linear_ssp,
                evaluate_spline_ssp,
                evaluate_n2linear_ssp,
            )
            if ssp_type_int == 3:
                c_src, _, _, _ = self.ssp_interp.evaluate_range_depth(0.0, z_src)
            elif ssp_type_int == 0:
                c_src, _, _ = evaluate_linear_ssp(z_src, z_arr, c_arr)
            elif ssp_type_int == 1:
                c_src, _, _ = evaluate_spline_ssp(z_src, z_arr, c_coeffs)
            elif ssp_type_int == 4:
                c_src, _, _ = evaluate_analytic_munk_ssp(z_src)
            else:
                c_src, _, _ = evaluate_n2linear_ssp(z_src, z_arr, c_arr)
            
            freq = self.config.frequency
            r_max = self.r_max if self.r_max > 0 else 1000.0
            
            # Optimal angular spacing in radians
            d_alpha_opt = np.sqrt(c_src / (6.0 * freq * r_max))
            d_alpha_opt_deg = np.degrees(d_alpha_opt)
            
            span_deg = abs(alpha_end - alpha_start)
            num_beams = 2 + int(span_deg / d_alpha_opt_deg)

        if not np.isfinite(num_beams) or int(num_beams)!=num_beams or num_beams<1:
            raise ValueError("Bellhop num_beams must be a positive integer or zero for automatic selection")
        num_beams=int(num_beams)
        return num_beams

    def _generate_angles(self, *, minimum_beam_points=None, source_depth=None, allocation_beams=None):
        """Resolve the current launch fan without replacing automatic input."""
        alpha_start, alpha_end = self.config.solver.angles
        num_beams = self._beam_count(source_depth)
        if minimum_beam_points is not None:
            lower_bound=beam_state_plan(num_beams if allocation_beams is None else allocation_beams,minimum_beam_points,self.has_water_loss,
                self.config.solver.beam_type in {"cerveny_cartesian","cerveny_ray_centered"},
                self.config.solver.max_beam_state_mib)
            if allocation_beams is not None:
                self._include_fan_storage(lower_bound, num_beams)
            require_beam_state_budget(lower_bound)
        if num_beams <= 1:
            return np.array([alpha_start])
        return np.linspace(alpha_start, alpha_end, num_beams)

    @staticmethod
    def _include_fan_storage(plan, total_beams):
        plan["fan_working_bytes"] = total_beams * 16
        plan["working_array_bytes"] += plan["fan_working_bytes"]
        plan["estimated_bytes"] += plan["fan_working_bytes"]
        plan["estimated_mib"] = plan["estimated_bytes"] / 2**20

    def iter_beam_batches(self, batch_size, source_depth=None):
        """Yield contiguous full-fan slices; consumers must release each state."""
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("beam_batch_size must be a positive integer")
        self._refresh_configuration()
        total = self._beam_count(source_depth)
        for start in range(0, total, batch_size):
            state = self.run_beam_tracing(source_depth, beam_slice=slice(start, min(start + batch_size, total)))
            yield state
            del state

    def run_ray_tracing(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Executes ray tracing for a fan of rays.
        Returns a list of (r_path, z_path, amp_path) arrays for each traced ray.
        """
        results = []
        groups = []
        self.ray_source_groups = []
        self._refresh_configuration()
        ssp_type_int, z_arr, c_arr, c_coeffs = self._prepare_ssp_arrays()
        # Loop over sources and angles
        for source_index, z_src in enumerate(self.config.geometry.source.depths):
            angles = self._generate_angles(source_depth=float(z_src))
            launch_amplitudes = source_beam_pattern_amplitudes(self.config.geometry.source.beam_pattern, angles)
            start = len(results)
            for alpha_deg, launch_amplitude in zip(angles, launch_amplitudes):
                r_path, z_path, amp_path, n_pts, _ = trace_single_ray(
                    r_0=0.0,
                    z_0=z_src,
                    alpha_deg=alpha_deg,
                    h=self.h,
                    ati_r=self.ati_r,
                    ati_z=self.ati_z,
                    ati_curvilinear=self.ati_curvilinear,
                    bty_r=self.bty_r,
                    bty_z=self.bty_z,
                    bty_curvilinear=self.bty_curvilinear,
                    bty_geo_cp=self.bty_geo_cp,
                    bty_geo_cs=self.bty_geo_cs,
                    bty_geo_rho=self.bty_geo_rho,
                    bty_geo_alpha=self.bty_geo_alpha,
                    bty_geo_alpha_s=self.bty_geo_alpha_s,
                    ati_geo_cp=self.ati_geo_cp,
                    ati_geo_cs=self.ati_geo_cs,
                    ati_geo_rho=self.ati_geo_rho,
                    ati_geo_alpha=self.ati_geo_alpha,
                    ati_geo_alpha_s=self.ati_geo_alpha_s,
                    surface_refl_angles=self.surface_refl_angles,
                    surface_refl_amp=self.surface_refl_amp,
                    surface_refl_phase=self.surface_refl_phase,
                    bottom_refl_angles=self.bottom_refl_angles,
                    bottom_refl_amp=self.bottom_refl_amp,
                    bottom_refl_phase=self.bottom_refl_phase,
                    surf_rho=self.surf_rho,
                    surf_c=self.surf_c,
                    surf_c_s=self.surf_c_s,
                    surf_alpha=self.surf_alpha,
                    surf_alpha_s=self.surf_alpha_s,
                    surf_grain_speed_ratio=self.surf_grain_speed_ratio,
                    surf_grain_loss_parameter=self.surf_grain_loss_parameter,
                    amplitude_stop=0.005 / max(abs(launch_amplitude),np.finfo(float).tiny),
                    bot_rho=self.bot_rho,
                    bot_c=self.bot_c,
                    bot_c_s=self.bot_c_s,
                    bot_alpha=self.bot_alpha,
                    bot_alpha_s=self.bot_alpha_s,
                    bot_grain_speed_ratio=self.bot_grain_speed_ratio,
                    bot_grain_loss_parameter=self.bot_grain_loss_parameter,
                    r_max=self.r_max,
                    ssp_type=ssp_type_int,
                    z_arr=z_arr,
                    c_arr=c_arr,
                    c_coeffs=c_coeffs,
                    ssp_r_arr=self.ssp_r_arr,
                    max_steps=MAX_STEPS,
                    water_z=self.water_z if self.has_water_loss else None,
                    water_c=self.water_c if self.has_water_loss else None,
                    water_coefficients=self.water_coefficients if self.has_water_loss else None,
                )
                
                # Slice to valid points
                results.append((r_path[:n_pts], z_path[:n_pts], amp_path[:n_pts] * launch_amplitude))
            groups.append({"source_index":source_index, "source_depth_m":float(z_src), "start":start,
                           "stop":len(results), "ray_count":len(angles), "launch_angles_deg":angles.tolist()})
        self.ray_source_groups = groups
        return results

    def run_beam_tracing(self, source_depth: float | None = None, *, trace_range_m: float | None = None, beam_slice: slice | None = None) -> dict:
        """
        Executes beam tracing for a fan of rays.
        Returns structured beam data needed for Gaussian Beam Summation.
        """
        self._refresh_configuration()
        ssp_type_int, z_arr, c_arr, c_coeffs = self._prepare_ssp_arrays()
        is_cerveny = self.config.solver.beam_type in {"cerveny_cartesian", "cerveny_ray_centered"}
        trace_range = 1.1*self.r_max if trace_range_m is None else float(trace_range_m)
        if not np.isfinite(trace_range) or trace_range <= 0 or not np.isfinite(self.h) or self.h<=0:
            raise ValueError("Bellhop trace range and step must be finite and positive")
        minimum_points=int(min(MAX_STEPS,trace_range/self.h+1000))
        z_src = self.config.geometry.source.depths[0] if source_depth is None else float(source_depth)
        total_beams = self._beam_count(z_src)
        start, stop = 0, total_beams
        if beam_slice is not None:
            if not isinstance(beam_slice, slice) or beam_slice.step not in (None, 1):
                raise ValueError("beam_slice must be a contiguous forward slice")
            start = 0 if beam_slice.start is None else beam_slice.start
            stop = total_beams if beam_slice.stop is None else beam_slice.stop
            if (any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in (start, stop)) or
                    not 0 <= start < stop <= total_beams):
                raise ValueError("beam_slice must select a nonempty full-fan interval")
        full_angles = self._generate_angles(minimum_beam_points=minimum_points, source_depth=z_src,
                                           allocation_beams=None if beam_slice is None else stop-start)
        minimum_horizontal = max(float(np.min(np.abs(np.cos(np.radians(full_angles))))), 1.0e-4)
        angles = full_angles[start:stop]
        launch_amplitudes = source_beam_pattern_amplitudes(
            self.config.geometry.source.beam_pattern, angles
        )

        # Get source sound speed
        from pyacoustics.environment import (
            evaluate_analytic_munk_ssp,
            evaluate_linear_ssp,
            evaluate_spline_ssp,
            evaluate_n2linear_ssp,
        )
        if ssp_type_int == 3:
            c_src, _, _, _ = self.ssp_interp.evaluate_range_depth(0.0, z_src)
        elif ssp_type_int == 0:
            c_src, _, _ = evaluate_linear_ssp(z_src, z_arr, c_arr)
        elif ssp_type_int == 1:
            c_src, _, _ = evaluate_spline_ssp(z_src, z_arr, c_coeffs)
        elif ssp_type_int == 4:
            c_src, _, _ = evaluate_analytic_munk_ssp(z_src)
        else:
            c_src, _, _ = evaluate_n2linear_ssp(z_src, z_arr, c_arr)
        _, source_dc_dr, source_dc_dz, _ = self.ssp_interp.evaluate_range_depth(0.0, z_src)
        if self.has_water_loss:
            c_src, source_dc_dr, source_dc_dz, _ = evaluate_step_ssp(
                ssp_type_int, 0., z_src, z_arr, c_arr, c_coeffs, self.ssp_r_arr,
                self.water_z, self.water_c, self.water_coefficients)

        num_beams = len(angles)

        # Arc length, not horizontal range, determines the required ray state.
        speed_values = c_coeffs if ssp_type_int == 3 else c_arr
        speed_ratio = max(float(np.min(speed_values)/np.max(speed_values)), 1.0e-4) if speed_values.size and ssp_type_int != 4 else 1.0
        point_step=self.h*minimum_horizontal*speed_ratio
        max_pts = int(min(MAX_STEPS,trace_range/point_step+1000)) if point_step>0 else MAX_STEPS
        resource_plan=beam_state_plan(num_beams,max_pts,self.has_water_loss,is_cerveny,self.config.solver.max_beam_state_mib)
        if beam_slice is not None:
            self._include_fan_storage(resource_plan, total_beams)
        resource_plan.update(total_beams=total_beams, beam_start=int(start), beam_stop=int(stop),
                             effective_step_m=float(self.h))
        require_beam_state_budget(resource_plan)

        # Pre-allocate 2D arrays for all rays
        all_r = np.zeros((num_beams, max_pts))
        all_z = np.zeros((num_beams, max_pts))
        all_c = np.zeros((num_beams, max_pts))
        all_tau = np.zeros((num_beams, max_pts), dtype=np.complex128 if self.has_water_loss else np.float64)
        all_p = np.zeros((num_beams, max_pts))
        all_q = np.zeros((num_beams, max_pts))
        all_p_secondary = np.zeros((num_beams, max_pts))
        all_q_secondary = np.zeros((num_beams, max_pts))
        all_dc_dr = np.zeros((num_beams, max_pts))
        all_dc_dz = np.zeros((num_beams, max_pts))
        all_amp = np.zeros((num_beams, max_pts), dtype=np.complex128)
        all_phase = np.zeros((num_beams, max_pts))
        all_xi = np.zeros((num_beams, max_pts))
        all_zeta = np.zeros((num_beams, max_pts))
        all_top_bnc = np.zeros((num_beams, max_pts), dtype=np.int64)
        all_bot_bnc = np.zeros((num_beams, max_pts), dtype=np.int64)
        all_npts = np.zeros(num_beams, dtype=np.int64)
        all_alphas = np.zeros(num_beams)

        land_on_ssp_nodes = getattr(self.config.solver, "beam_type", "default") == "cerveny_cartesian"
        curvature_option = str(getattr(self.config.solver, "cerveny_curvature", "S")).upper()
        curvature_multiplier = 2.0 if is_cerveny and curvature_option == "D" else 0.0 if is_cerveny and curvature_option == "Z" else 1.0
        for i, alpha_deg in enumerate(angles):
            displacement_mode = 1 if getattr(self.config.solver, "beam_displacement", "none") == "seongil" else 0
            (
                r_path, z_path, c_path, tau_path, p_path, q_path,
                amp_path, phase_path, top_bnc_path, bot_bnc_path,
                n_pts, _, xi_path, zeta_path,
            ) = trace_beam_ray(
                r_0=0.0,
                z_0=z_src,
                alpha_deg=alpha_deg,
                h=self.h,
                ati_r=self.ati_r,
                ati_z=self.ati_z,
                ati_curvilinear=self.ati_curvilinear,
                bty_r=self.bty_r,
                bty_z=self.bty_z,
                bty_curvilinear=self.bty_curvilinear,
                bty_geo_cp=self.bty_geo_cp,
                bty_geo_cs=self.bty_geo_cs,
                bty_geo_rho=self.bty_geo_rho,
                bty_geo_alpha=self.bty_geo_alpha,
                bty_geo_alpha_s=self.bty_geo_alpha_s,
                ati_geo_cp=self.ati_geo_cp,
                ati_geo_cs=self.ati_geo_cs,
                ati_geo_rho=self.ati_geo_rho,
                ati_geo_alpha=self.ati_geo_alpha,
                ati_geo_alpha_s=self.ati_geo_alpha_s,
                surface_refl_angles=self.surface_refl_angles,
                surface_refl_amp=self.surface_refl_amp,
                surface_refl_phase=self.surface_refl_phase,
                bottom_refl_angles=self.bottom_refl_angles,
                bottom_refl_amp=self.bottom_refl_amp,
                bottom_refl_phase=self.bottom_refl_phase,
                surf_rho=self.surf_rho,
                surf_c=self.surf_c,
                surf_c_s=self.surf_c_s,
                surf_alpha=self.surf_alpha,
                surf_alpha_s=self.surf_alpha_s,
                surf_grain_speed_ratio=self.surf_grain_speed_ratio,
                surf_grain_loss_parameter=self.surf_grain_loss_parameter,
                amplitude_stop=0.005 / max(abs(launch_amplitudes[i]),np.finfo(float).tiny),
                bot_rho=self.bot_rho,
                bot_c=self.bot_c,
                bot_c_s=self.bot_c_s,
                bot_alpha=self.bot_alpha,
                bot_alpha_s=self.bot_alpha_s,
                bot_grain_speed_ratio=self.bot_grain_speed_ratio,
                bot_grain_loss_parameter=self.bot_grain_loss_parameter,
                frequency=self.config.frequency,
                beam_displacement=displacement_mode,
                r_max=trace_range,
                ssp_type=ssp_type_int,
                z_arr=z_arr,
                c_arr=c_arr,
                c_coeffs=c_coeffs,
                ssp_r_arr=self.ssp_r_arr,
                max_steps=max_pts - 1,
                curvature_multiplier=curvature_multiplier,
                land_on_ssp_nodes=land_on_ssp_nodes,
                water_z=self.water_z if self.has_water_loss else None,
                water_c=self.water_c if self.has_water_loss else None,
                water_coefficients=self.water_coefficients if self.has_water_loss else None,
                event_weighting=not is_cerveny,
                record_reflection_sides=is_cerveny or self.config.solver.beam_type == "geometric_hat_ray_centered",
            )
            n = min(n_pts, max_pts)
            if n >= max_pts-1 and r_path[n-1] <= trace_range and abs(amp_path[n-1]*launch_amplitudes[i]) >= .005:
                raise RuntimeError(f"Bellhop trace step budget exhausted at angle {alpha_deg} deg, range {r_path[n-1]} m")
            all_r[i, :n] = r_path[:n]
            all_z[i, :n] = z_path[:n]
            all_c[i, :n] = c_path[:n]
            all_tau[i, :n] = tau_path[:n] if self.has_water_loss else tau_path[:n].real
            all_p[i, :n] = p_path[:n]
            all_q[i, :n] = q_path[:n]
            dr_samples,dz_samples=sample_step_gradients(r_path,z_path,n,ssp_type_int,z_arr,c_arr,c_coeffs,self.ssp_r_arr,
                self.water_z if self.has_water_loss else None,self.water_c if self.has_water_loss else None,
                self.water_coefficients if self.has_water_loss else None)
            all_dc_dr[i,:n]=dr_samples
            all_dc_dz[i,:n]=dz_samples
            all_amp[i, :n] = amp_path[:n] * launch_amplitudes[i]
            all_phase[i, :n] = phase_path[:n]
            all_xi[i, :n] = xi_path[:n]
            all_zeta[i, :n] = zeta_path[:n]
            all_top_bnc[i, :n] = top_bnc_path[:n]
            all_bot_bnc[i, :n] = bot_bnc_path[:n]
            all_npts[i] = n
            all_alphas[i] = np.radians(alpha_deg)
            if is_cerveny:
                secondary = trace_beam_ray(
                    r_0=0.0,
                    z_0=z_src,
                    alpha_deg=alpha_deg,
                    h=self.h,
                    ati_r=self.ati_r,
                    ati_z=self.ati_z,
                    ati_curvilinear=self.ati_curvilinear,
                    bty_r=self.bty_r,
                    bty_z=self.bty_z,
                    bty_curvilinear=self.bty_curvilinear,
                    bty_geo_cp=self.bty_geo_cp,
                    bty_geo_cs=self.bty_geo_cs,
                    bty_geo_rho=self.bty_geo_rho,
                    bty_geo_alpha=self.bty_geo_alpha,
                    bty_geo_alpha_s=self.bty_geo_alpha_s,
                    ati_geo_cp=self.ati_geo_cp,
                    ati_geo_cs=self.ati_geo_cs,
                    ati_geo_rho=self.ati_geo_rho,
                    ati_geo_alpha=self.ati_geo_alpha,
                    ati_geo_alpha_s=self.ati_geo_alpha_s,
                    surface_refl_angles=self.surface_refl_angles,
                    surface_refl_amp=self.surface_refl_amp,
                    surface_refl_phase=self.surface_refl_phase,
                    bottom_refl_angles=self.bottom_refl_angles,
                    bottom_refl_amp=self.bottom_refl_amp,
                    bottom_refl_phase=self.bottom_refl_phase,
                    surf_rho=self.surf_rho,
                    surf_c=self.surf_c,
                    surf_c_s=self.surf_c_s,
                    surf_alpha=self.surf_alpha,
                    surf_alpha_s=self.surf_alpha_s,
                    surf_grain_speed_ratio=self.surf_grain_speed_ratio,
                    surf_grain_loss_parameter=self.surf_grain_loss_parameter,
                    amplitude_stop=0.005 / max(abs(launch_amplitudes[i]),np.finfo(float).tiny),
                    bot_rho=self.bot_rho,
                    bot_c=self.bot_c,
                    bot_c_s=self.bot_c_s,
                    bot_alpha=self.bot_alpha,
                    bot_alpha_s=self.bot_alpha_s,
                    bot_grain_speed_ratio=self.bot_grain_speed_ratio,
                    bot_grain_loss_parameter=self.bot_grain_loss_parameter,
                    frequency=self.config.frequency,
                    beam_displacement=displacement_mode,
                    r_max=trace_range,
                    ssp_type=ssp_type_int,
                    z_arr=z_arr,
                    c_arr=c_arr,
                    c_coeffs=c_coeffs,
                    ssp_r_arr=self.ssp_r_arr,
                    max_steps=max_pts - 1,
                    initial_p=0.0,
                    initial_q=1.0,
                    curvature_multiplier=curvature_multiplier,
                    land_on_ssp_nodes=land_on_ssp_nodes,
                    water_z=self.water_z if self.has_water_loss else None,
                    water_c=self.water_c if self.has_water_loss else None,
                    water_coefficients=self.water_coefficients if self.has_water_loss else None,
                    event_weighting=False,
                    record_reflection_sides=True,
                )
                secondary_n = min(secondary[10], max_pts)
                if secondary_n != n:
                    raise RuntimeError("Cerveny dynamic ray trace diverged from its geometric path")
                all_p_secondary[i, :n] = secondary[4][:n]
                all_q_secondary[i, :n] = secondary[5][:n]

        result = {
            'ray_r': all_r,
            'ray_z': all_z,
            'ray_c': all_c,
            'ray_tau': all_tau,
            'water_loss_integrated': self.has_water_loss,
            'amplitude_has_reflection_phase': True,
            'beam_state_plan': resource_plan,
            'ray_p': all_p,
            'ray_q': all_q,
            'ray_p_secondary': all_p_secondary,
            'ray_q_secondary': all_q_secondary,
            'ray_dc_dr': all_dc_dr,
            'ray_dc_dz': all_dc_dz,
            'ray_amp': all_amp,
            'ray_phase': all_phase,
            'ray_xi': all_xi,
            'ray_zeta': all_zeta,
            'ray_top_bnc': all_top_bnc,
            'ray_bot_bnc': all_bot_bnc,
            'ray_npts': all_npts,
            'ray_alphas': all_alphas,
            'c_src': float(c_src),
            'source_dc_dr': float(source_dc_dr),
            'source_dc_dz': float(source_dc_dz),
            'num_beams': num_beams,
            'd_alpha': float(np.radians(self.config.solver.angles[1] - self.config.solver.angles[0]) / max(total_beams - 1, 1)),
        }
        resource_plan['actual_retained_array_bytes']=returned_beam_state_bytes(result)
        return result
