from copy import deepcopy

import numpy as np
from pyacoustics.schema import SimulationConfig
from pyacoustics.environment import SSPInterpolator
from .core import build_acoustic_matrix, build_acoustic_matrix_complex, bottom_impedance, complex_sound_speed
from .roots import (
    bisection_search_roots_media,
    neville_extrapolation,
    secant_search_roots_media,
    secant_search_roots_media_complex,
)
from .modes import compute_mode_shapes_complex, compute_modes
from .mesh import acoustic_mesh
from .material import KrakenWaterProfile, boundary_losses, DB_WAVE_TO_BETA
from .group_velocity import group_velocity_diagnostics
from .field import align_adiabatic_mode_phases, compute_adiabatic_field, compute_coupled_field, compute_field
from pyacoustics.solvers.source_pattern import (
    enable_source_beam_pattern_option,
    source_beam_pattern_amplitudes,
)


def _field_axis_values(values, *, start_floor=None, interpolated_count=1001):
    axis = np.asarray(values, dtype=np.float64)
    if axis.size == 0:
        raise ValueError("Kraken Field axis requires at least one value")
    if axis.size == 1:
        return axis.copy()
    if axis.size == 2:
        start = float(axis[0])
        stop = float(axis[1])
        if start_floor is not None and start <= 0.0:
            start = float(start_floor)
        return np.linspace(start, stop, interpolated_count)
    out = axis.copy()
    if start_floor is not None and out[0] <= 0.0:
        out[0] = float(start_floor)
    return out


def _validate_native_field_config(solver) -> None:
    if solver.mode_interpolation not in {"linear","ode-cubic"}:
        raise ValueError("mode_interpolation must be linear or ode-cubic")
    if solver.mode_interpolation!="linear" and not solver.closed_depth_modes:
        raise NotImplementedError("ODE cubic mode interpolation requires closed fluid depth modes")
    count = getattr(solver, "closed_depth_modes", 0)
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 0:
        raise ValueError("closed_depth_modes must be a non-negative integer")
    for key in ("closed_complex_steps", "closed_complex_max_iterations"):
        value=getattr(solver,key)
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<1:
            raise ValueError(f"{key} must be a positive integer")
    value=solver.closed_eigen_tolerance
    if isinstance(value,(bool,np.bool_)) or not np.isfinite(value) or not 0<value<1e-3:
        raise ValueError("closed_eigen_tolerance must be positive and smaller than 1e-3")
    value=solver.closed_complex_detour
    if isinstance(value,(bool,np.bool_)) or not np.isfinite(value) or not 0<=value<=1:
        raise ValueError("closed_complex_detour must be finite and within [0, 1]")
    if not count and (solver.closed_complex_steps!=8 or solver.closed_complex_max_iterations!=20 or solver.closed_eigen_tolerance!=1e-10 or solver.closed_complex_detour!=0.):
        raise NotImplementedError("Complex closed-depth controls require closed_depth_modes > 0")
    radial = getattr(solver, "radial_transform", "asymptotic")
    if radial not in {"asymptotic", "hankel"}:
        raise ValueError("Kraken radial_transform must be asymptotic or hankel")
    if getattr(solver, "single_mesh_accuracy", "auto") not in {"auto", "finite-difference", "defect-corrected"}:
        raise ValueError("Kraken single_mesh_accuracy must be auto, finite-difference or defect-corrected")
    option = str(getattr(solver, "field_option", "RA") or "RA").strip().strip("'\"").upper().ljust(4)
    if option[1] not in {" ", "A", "C"}:
        raise ValueError("Kraken field_option character 2 must be blank, 'A', or 'C'")

    profile_ranges = getattr(solver, "field_profile_ranges_km", None) or []
    profile_environments = getattr(solver, "field_profile_environments", None) or []
    if radial == "hankel" and (option[0] != "R" or option[1] not in {" ", "A"} or len(profile_ranges) > 1):
        raise NotImplementedError("Exact Hankel synthesis requires a single RI cylindrical point-source profile")
    if len(profile_ranges) > 1:
        if option[1] not in {"A", "C"}:
            raise ValueError("Range-dependent Field profiles require field_option character 2 'A' or 'C'")
        if len(profile_environments) != len(profile_ranges):
            raise ValueError(
                "Range-dependent Field profiles require field_profile_environments to match field_profile_ranges_km"
            )
        profile_values = np.asarray(profile_ranges, dtype=np.float64)
        if not np.isfinite(profile_values).all() or profile_values[0] != 0.0 or np.any(np.diff(profile_values) <= 0.0):
            raise ValueError("Range-dependent Field profile ranges must start at 0 km and be strictly increasing")
        offsets = getattr(solver, "field_receiver_range_offsets_m", None)
        if offsets is not None and np.any(np.asarray(offsets, dtype=np.float64) != 0.0):
            raise NotImplementedError("AT Field range-dependent mode addition does not apply receiver range offsets")
    elif profile_environments:
        raise ValueError("field_profile_environments requires at least two field_profile_ranges_km values")

    field3d_values = (
        getattr(solver, "field_node_x_km", None),
        getattr(solver, "field_node_y_km", None),
        getattr(solver, "field_node_env_files", None),
        getattr(solver, "field_elements", None),
    )
    if any(value for value in field3d_values):
        raise NotImplementedError("Field3D mesh configuration is supported only by the external AT adapter")


class PyKraken:
    """
    Main interface for the PyKraken Normal Modes solver.
    """
    def __init__(self, config: SimulationConfig):
        self.config = config
        self._refresh_medium()

    def _refresh_medium(self):
        self.ssp = SSPInterpolator(self.config.environment.ssp)
        self.water = KrakenWaterProfile(self.config.environment,self.config.frequency)
        self.omega = 2.0 * np.pi * self.config.frequency

    @staticmethod
    def write_modes(result, filename, title="PyAcoustics native Kraken", *, phase_convention="at"):
        """Write AT phasors and every profile/frequency without changing native results."""
        from .mod_export import write_native_mod
        write_native_mod(result, filename, title, phase_convention=phase_convention)

    def run_normal_modes_broadband(self, frequencies_hz=None):
        """Compute independent native mode sets for every requested frequency.

        AT stores broadband normal modes as independent frequency-specific mode
        sets in one ``.mod`` file. This method follows that contract and keeps
        each frequency's modal arrays separate because mode counts may differ.
        """

        if frequencies_hz is None:
            frequencies_hz = getattr(self.config.solver, "frequencies_hz", None)
        frequencies = np.asarray(
            [self.config.frequency] if frequencies_hz is None else frequencies_hz,
            dtype=np.float64,
        )
        if frequencies.ndim != 1 or frequencies.size == 0:
            raise ValueError("Kraken broadband frequencies must be a non-empty one-dimensional sequence")
        if not np.isfinite(frequencies).all() or np.any(frequencies <= 0.0):
            raise ValueError("Kraken broadband frequencies must contain only finite positive values")
        if np.unique(frequencies).size != frequencies.size:
            raise ValueError("Kraken broadband frequencies must not contain duplicates")

        results = []
        for frequency in frequencies:
            frequency_config = deepcopy(self.config)
            frequency_config.frequency = float(frequency)
            frequency_config.solver.frequencies_hz = None
            results.append(PyKraken(frequency_config).run_normal_modes())
        first = results[0]
        try:
            tl_grid = np.stack([item["tl_grid"] for item in results], axis=0)
        except ValueError as exc:
            raise RuntimeError("Kraken broadband frequencies produced incompatible TL grids") from exc
        return {
            "frequencies_hz": frequencies,
            "frequency_results": tuple(results),
            "tl_grid": tl_grid,
            "r_bins": first["r_bins"],
            "z_bins": first["z_bins"],
        }

    def run_adiabatic_normal_modes(self):
        """Run independent profile modes and synthesize an adiabatic Field.

        This is intentionally limited to ordered 2-D range profiles and AT
        Field's ``A`` option.  Coupled modes and Field3D follow different
        physical contracts and remain explicitly unsupported by the native
        solver.
        """

        if self.config.solver.radial_transform != "asymptotic":
            raise NotImplementedError("Exact Hankel synthesis is not implemented for adiabatic profiles")
        solver_config = self.config.solver
        profile_ranges_m = 1000.0 * np.asarray(solver_config.field_profile_ranges_km, dtype=np.float64)
        environments = list(solver_config.field_profile_environments or [])
        option = str(getattr(solver_config, "field_option", "RA") or "RA").strip().strip("'\"").upper().ljust(4)

        profile_results = []
        for profile_index, environment in enumerate(environments):
            profile_config = deepcopy(self.config)
            profile_config.project = f"{self.config.project} adiabatic profile {profile_index + 1}"
            profile_config.environment = deepcopy(environment)
            profile_config.solver.field_profile_ranges_km = None
            profile_config.solver.field_profile_environments = None
            # Independent profile solves only provide modes for the final
            # adiabatic synthesis.  Keep this intermediate Field evaluation
            # on a universally supported option; the requested R/X/S
            # coordinate and adiabatic contract are applied below.
            profile_config.solver.field_option = "RA"
            profile_config.geometry.source.beam_pattern = None
            profile_results.append(PyKraken(profile_config).run_normal_modes())

        field_max_modes = max(0, int(getattr(solver_config, "max_modes", 9999)))
        mode_count = min(field_max_modes, *(result["modes"].shape[0] for result in profile_results))
        first = profile_results[0]
        r_arr = np.asarray(first["r_bins"], dtype=np.float64)
        z_r_arr = np.asarray(first["z_bins"], dtype=np.float64)

        if mode_count == 0:
            tl_grid = np.full((z_r_arr.size, r_arr.size), 100.0, dtype=np.float64)
            tl_by_source = [tl_grid for _ in self.config.geometry.source.depths]
        else:
            wavenumbers = np.stack(
                [np.asarray(result["wavenumbers"][:mode_count], dtype=np.complex128) for result in profile_results],
                axis=0,
            )
            aligned_modes, phase_factors = align_adiabatic_mode_phases(
                [result["modes"][:mode_count] for result in profile_results],
                [result["z_bins_mod"] for result in profile_results],
                bilinear_normalized=True,
            )
            receiver_modes = np.stack(
                [
                    np.asarray(
                        [
                            np.interp(z_r_arr, result["z_bins_mod"], modes[mode_index])
                            for mode_index in range(mode_count)
                        ],
                        dtype=np.complex128,
                    )
                    for result, modes in zip(profile_results, aligned_modes)
                ],
                axis=0,
            )
            first_modes = aligned_modes[0]
            tl_by_source = []
            for source_depth in self.config.geometry.source.depths:
                source_modes = np.asarray(
                    [np.interp(float(source_depth), first["z_bins_mod"], mode) for mode in first_modes],
                    dtype=np.complex128,
                )
                source_pattern = self.config.geometry.source.beam_pattern
                if source_pattern is not None:
                    omega = 2.0 * np.pi * float(self.config.frequency)
                    c_source = float(KrakenWaterProfile(environments[0],self.config.frequency).sample(float(source_depth)).real)
                    real_k = np.maximum(np.real(wavenumbers[0]), 1.0e-12)
                    vertical_k = np.sqrt(np.maximum((omega / c_source) ** 2 - real_k ** 2, 0.0))
                    grazing_angles = np.degrees(np.arctan2(vertical_k, real_k))
                    source_modes *= source_beam_pattern_amplitudes(source_pattern, grazing_angles)
                tl_by_source.append(
                    compute_adiabatic_field(
                        wavenumbers,
                        source_modes,
                        receiver_modes,
                        profile_ranges_m,
                        r_arr,
                        field_option=option,
                    )
                )

        tl_grid = tl_by_source[0] if len(tl_by_source) == 1 else np.stack(tl_by_source, axis=0)
        return {
            **first,
            "tl_grid": tl_grid,
            "r_bins": r_arr,
            "z_bins": z_r_arr,
            "adiabatic_profile_ranges_m": profile_ranges_m,
            "adiabatic_profile_results": tuple(profile_results),
            "adiabatic_profile_phase_factors": phase_factors if mode_count else np.empty((len(profile_results), 0)),
        }

    def run_coupled_normal_modes(self):
        """Run sequential profile modes and synthesize AT-style coupled Field."""

        if self.config.solver.radial_transform != "asymptotic":
            raise NotImplementedError("Exact Hankel synthesis is not implemented for coupled profiles")
        solver_config = self.config.solver
        profile_ranges_m = 1000.0 * np.asarray(solver_config.field_profile_ranges_km, dtype=np.float64)
        environments = list(solver_config.field_profile_environments or [])
        option = str(getattr(solver_config, "field_option", "RC") or "RC").strip().strip("'\"").upper().ljust(4)
        option = enable_source_beam_pattern_option(option, self.config.geometry.source.beam_pattern)

        profile_results = []
        for profile_index, environment in enumerate(environments):
            profile_config = deepcopy(self.config)
            profile_config.project = f"{self.config.project} coupled profile {profile_index + 1}"
            profile_config.environment = deepcopy(environment)
            profile_config.solver.field_profile_ranges_km = None
            profile_config.solver.field_profile_environments = None
            profile_config.solver.field_option = "RA"
            profile_config.geometry.source.beam_pattern = None
            profile_results.append(PyKraken(profile_config).run_normal_modes())

        first = profile_results[0]
        r_arr = np.asarray(first["r_bins"], dtype=np.float64)
        z_r_arr = np.asarray(first["z_bins"], dtype=np.float64)
        source_mode_count = min(
            max(0, int(getattr(solver_config, "max_modes", 9999))),
            profile_results[0]["modes"].shape[0],
        )
        if source_mode_count == 0:
            tl_grid = np.full((z_r_arr.size, r_arr.size), 100.0, dtype=np.float64)
            tl_by_source = [tl_grid for _ in self.config.geometry.source.depths]
        else:
            profile_wavenumbers = tuple(
                np.asarray(result["wavenumbers"], dtype=np.complex128) for result in profile_results
            )
            # Field reads the sequential .mod tables rather than KRAKEN's
            # internal mesh.  Use the same 401-point full-water-column
            # tabulation that the AT exporter writes before coupled transfer.
            profile_depths = tuple(
                np.linspace(
                    float(result["z_bins_mod"][0]),
                    float(result["z_bins_mod"][-1]),
                    401,
                )
                for result in profile_results
            )
            profile_modes = tuple(
                np.asarray(
                    [
                        np.interp(depths, result["z_bins_mod"], mode)
                        for mode in np.asarray(result["modes"], dtype=np.complex128)
                    ],
                    dtype=np.complex128,
                )
                for result, depths in zip(profile_results, profile_depths)
            )
            profile_densities = tuple(
                np.asarray(
                    [SSPInterpolator(environment.ssp).evaluate_density(depth) for depth in depths],
                    dtype=np.float64,
                )
                for environment, depths in zip(environments, profile_depths)
            )
            first_modes = profile_modes[0]
            tl_by_source = []
            for source_depth in self.config.geometry.source.depths:
                source_modes = np.asarray(
                    [np.interp(float(source_depth), profile_depths[0], mode) for mode in first_modes[:source_mode_count]],
                    dtype=np.complex128,
                )
                source_pattern = self.config.geometry.source.beam_pattern
                if source_pattern is not None:
                    omega = 2.0 * np.pi * float(self.config.frequency)
                    c_source = float(KrakenWaterProfile(environments[0],self.config.frequency).sample(float(source_depth)).real)
                    real_k = np.maximum(np.real(profile_wavenumbers[0][:source_mode_count]), 1.0e-12)
                    vertical_k = np.sqrt(np.maximum((omega / c_source) ** 2 - real_k ** 2, 0.0))
                    grazing_angles = np.degrees(np.arctan2(vertical_k, real_k))
                    source_modes *= source_beam_pattern_amplitudes(source_pattern, grazing_angles)
                tl_by_source.append(
                    compute_coupled_field(
                        profile_wavenumbers,
                        profile_modes,
                        profile_depths,
                        profile_densities,
                        source_modes,
                        profile_ranges_m,
                        r_arr,
                        z_r_arr,
                        field_option=option,
                        profile_boundaries=tuple(result["mode_metadata"] for result in profile_results),
                        angular_frequency_rad_s=self.omega,
                    )
                )

        tl_grid = tl_by_source[0] if len(tl_by_source) == 1 else np.stack(tl_by_source, axis=0)
        return {
            **first,
            "tl_grid": tl_grid,
            "r_bins": r_arr,
            "z_bins": z_r_arr,
            "coupled_profile_ranges_m": profile_ranges_m,
            "coupled_profile_results": tuple(profile_results),
            "coupled_source_mode_count": source_mode_count,
        }

    def _mode_diagnostics(self, roots):
        roots = np.asarray(roots, dtype=np.complex128)
        wavenumbers = np.sqrt(roots)
        phase_speeds = np.full(roots.shape, np.nan, dtype=np.float64)
        propagating = np.real(wavenumbers) > 0.0
        phase_speeds[propagating] = self.omega / np.real(wavenumbers[propagating])
        return {
            "complex_roots": roots,
            "wavenumbers": wavenumbers,
            "phase_speeds": phase_speeds,
            "modal_attenuation": np.imag(wavenumbers),
        }

    def _acoustic_media(self, z_arr):
        depths = self.ssp.z_arr
        densities = self.ssp.density_arr
        if getattr(self.config.solver, "acoustic_media_model", "auto") == "single":
            return (
                np.array([0], dtype=np.int64),
                np.array([len(z_arr) - 1], dtype=np.int64),
                np.array([float(densities[0]) if len(densities) else 1.0], dtype=np.float64),
            )
        starts = []
        ends = []
        rhos = []

        for i in range(len(depths) - 1):
            start = int(np.searchsorted(z_arr, depths[i], side="left"))
            end = int(np.searchsorted(z_arr, depths[i + 1], side="left"))
            if i == len(depths) - 2:
                end = len(z_arr) - 1
            start = max(0, min(start, len(z_arr) - 1))
            end = max(start + 1, min(end, len(z_arr) - 1))
            rho = float(densities[i])

            if starts and start <= ends[-1] and np.isclose(rhos[-1], rho):
                ends[-1] = end
            else:
                starts.append(start)
                ends.append(end)
                rhos.append(rho)

        if not starts:
            starts = [0]
            ends = [len(z_arr) - 1]
            rhos = [float(densities[0]) if len(densities) else 1.0]

        return (
            np.array(starts, dtype=np.int64),
            np.array(ends, dtype=np.int64),
            np.array(rhos, dtype=np.float64),
        )

    def _mesh(self, multiplier=1):
        depth=self.config.environment.bottom.depth or self.ssp.z_arr[-1]
        return acoustic_mesh(self.ssp.z_arr,self.ssp.density_arr,float(depth),
            self.config.solver.n_mesh_points,multiplier,
            single=self.config.solver.acoustic_media_model=="single")

    def _sample_attenuation(self, depths, speeds):
        return -self.water.sample(depths).imag/speeds*DB_WAVE_TO_BETA

    def _mode_metadata(
        self,
        z_arr,
        media_start,
        media_end,
        media_rho,
        bot_bc_type,
        bot_c_p,
        bot_c_s,
        bot_rho,
        bot_attenuation_p=0.0,
        bot_attenuation_s=0.0,
    ):
        media = []
        for start, end, rho in zip(media_start, media_end, media_rho):
            media.append(
                {
                    "n": int(end - start),
                    "material": "ACOUSTIC",
                    "depth": float(z_arr[int(start)]),
                    "rho": float(rho),
                }
            )

        surface = self.config.environment.surface
        top_bc = "F" if self._reflection_table(surface) is not None else (
            "V" if surface.type == "vacuum" else ("A" if surface.type == "acousto-elastic" else "R")
        )
        top_c_p = float(getattr(surface, "c_p", None) or 0.0)
        top_c_s = float(getattr(surface, "c_s", None) or 0.0)
        top_rho = float(getattr(surface, "density", None) or 0.0)
        top_losses=boundary_losses(self.config.environment,surface,self.config.frequency)
        if top_rho > 10.0:
            top_rho /= 1000.0
        if bot_bc_type == 4:
            bottom_bc = "F"
        elif bot_bc_type == 0:
            bottom_bc = "V"
        elif bot_bc_type == 1:
            bottom_bc = "R"
        else:
            bottom_bc = "A"

        return {
            "frequency": float(self.config.frequency),
            "freq_vec": [float(self.config.frequency)],
            "media": media,
            "top": {
                "bc": top_bc,
                "c_p": complex_sound_speed(top_c_p, top_losses[0]) if top_c_p else 0.0 + 0.0j,
                "c_s": complex_sound_speed(top_c_s, top_losses[1]) if top_c_s else 0.0 + 0.0j,
                "rho": top_rho,
                "depth": float(z_arr[0]) if len(z_arr) else 0.0,
            },
            "bottom": {
                "bc": bottom_bc,
                "c_p": complex_sound_speed(bot_c_p, bot_attenuation_p),
                "c_s": complex_sound_speed(bot_c_s, bot_attenuation_s) if bot_c_s else 0.0 + 0.0j,
                "rho": float(bot_rho),
                "depth": float(self.config.environment.bottom.depth or (z_arr[-1] if len(z_arr) else 0.0)),
            },
        }

    def _needs_complex_root_refinement(
        self,
        attenuation_arr,
        bot_attenuation_p,
        bot_attenuation_s,
        bot_bc_type,
        top_attenuation_p=0.0,
        top_attenuation_s=0.0,
        top_bc_type=0,
    ):
        if np.any(np.asarray(attenuation_arr) > 0.0):
            return True
        if bot_attenuation_p > 0.0 or bot_attenuation_s > 0.0:
            return True
        if top_attenuation_p > 0.0 or top_attenuation_s > 0.0:
            return True
        return bot_bc_type in {3, 4} or top_bc_type in {3, 4}

    @staticmethod
    def _reflection_table(boundary):
        table = getattr(boundary, "reflection_table", None)
        if table is None:
            return None
        return np.asarray(table, dtype=np.float64)

    def _refine_complex_roots(
        self,
        initial_roots,
        h,
        c_arr,
        attenuation_arr,
        bot_bc_type,
        bot_c_p,
        bot_rho,
        top_bc_type,
        media_start,
        media_end,
        media_rho,
        bot_c_s,
        bot_attenuation_p,
        bot_attenuation_s,
        top_reflection_table=None,
        bot_reflection_table=None,
        top_c_p=0.0,
        top_rho=1.0,
        top_c_s=0.0,
        top_attenuation_p=0.0,
        top_attenuation_s=0.0,
        media_h=None,
    ):
        if len(initial_roots) == 0:
            return np.asarray(initial_roots, dtype=np.complex128)

        B1_complex = build_acoustic_matrix_complex(h, self.omega, c_arr, attenuation_arr)
        roots = secant_search_roots_media_complex(
            initial_roots,
            h,
            B1_complex,
            self.omega,
            bot_bc_type,
            bot_c_p,
            bot_rho,
            top_bc_type,
            media_start,
            media_end,
            media_rho,
            bot_c_s,
            bot_attenuation_p,
            bot_attenuation_s,
            float(c_arr[0]),
            float(media_rho[0]),
            float(c_arr[-1]),
            float(media_rho[-1]),
            top_reflection_table,
            bot_reflection_table,
            top_c_p,
            top_rho,
            top_c_s,
            top_attenuation_p,
            top_attenuation_s,
            media_h=media_h,
        )

        growth = roots.imag < 0.0
        roundoff = 64.0 * np.finfo(np.float64).eps * np.abs(roots)
        negligible = growth & (np.abs(roots.imag) <= roundoff)
        # Remove only machine-scale noise, never conjugate a physical root.
        roots[negligible] = roots[negligible].real
        growth &= ~negligible
        if np.any(growth):
            raise RuntimeError(
                "Kraken complex refinement produced growing modes at indices "
                f"{np.flatnonzero(growth).tolist()}; check branch selection and root convergence"
            )
        return roots

    def _compute_complex_modes(
        self,
        complex_roots,
        h,
        c_arr,
        attenuation_arr,
        bot_bc_type,
        bot_c_p,
        bot_rho,
        top_bc_type,
        media_start,
        media_end,
        media_rho,
        bot_c_s,
        bot_attenuation_p,
        bot_attenuation_s,
        top_reflection_table=None,
        bot_reflection_table=None,
        top_c_p=0.0,
        top_rho=1.0,
        top_c_s=0.0,
        top_attenuation_p=0.0,
        top_attenuation_s=0.0,
        media_h=None,
    ):
        B1_complex = build_acoustic_matrix_complex(h, self.omega, c_arr, attenuation_arr)
        return compute_mode_shapes_complex(
            complex_roots,
            h,
            B1_complex,
            self.omega,
            bot_bc_type,
            bot_c_p,
            bot_rho,
            top_bc_type,
            media_start,
            media_end,
            media_rho,
            bot_c_s=bot_c_s,
            bot_attenuation_p=bot_attenuation_p,
            bot_attenuation_s=bot_attenuation_s,
            c_top_inside=float(c_arr[0]),
            rho_top_inside=float(media_rho[0]),
            c_bot_inside=float(c_arr[-1]),
            rho_bot_inside=float(media_rho[-1]),
            top_reflection_table=top_reflection_table,
            bot_reflection_table=bot_reflection_table,
            top_c_p=top_c_p,
            top_rho=top_rho,
            top_c_s=top_c_s,
            top_attenuation_p=top_attenuation_p,
            top_attenuation_s=top_attenuation_s,
            media_h=media_h,
        )
        
    def _run_closed_normal_modes(self, *, include_field):
        """Rank-selected finite closed depth spectrum, not a halfspace solver."""
        from .closed_spectrum import closed_depth_modes
        solver = self.config.solver
        env = self.config.environment
        count = solver.closed_depth_modes
        if solver.type != "normal_modes":
            raise ValueError("Closed depth spectra require normal_modes controls")
        if isinstance(solver.max_modes,(bool,np.bool_)) or not isinstance(solver.max_modes,(int,np.integer)) or solver.max_modes<1:
            raise ValueError("Closed max_modes must be a positive integer")
        if tuple(solver.phase_speed_limits) != (0., 1e6):
            raise ValueError("Closed depth-rank selection requires default phase_speed_limits; it does not apply a phase-speed band")
        if solver.single_mesh_accuracy != "auto":
            raise NotImplementedError("Closed depth spectra do not consume the open-controller single_mesh_accuracy override")
        if env.surface.type not in {"vacuum", "rigid"} or env.bottom.type not in {"vacuum", "rigid"}:
            raise NotImplementedError("Closed depth spectra require vacuum/rigid endpoints, without halfspaces")
        for side in (env.surface, env.bottom):
            if side.reflection_table is not None or side.reflection_file is not None:
                raise NotImplementedError("Closed depth spectra do not consume reflection tables")
            for key in ("c_p", "c_s", "density", "grain_size_phi", "bathymetry", "bathymetry_file", "bathymetry_interpolation", "bathymetry_geoacoustics", "bathymetry_3d", "altimetry", "altimetry_file", "altimetry_interpolation", "altimetry_geoacoustics", "altimetry_3d"):
                if getattr(side,key) is not None:
                    raise ValueError(f"Closed endpoint does not consume {key}")
            if side.attenuation_p or side.attenuation_s or side.rms_roughness_m:
                raise ValueError("Closed endpoints do not consume boundary loss or roughness")
        if env.ssp.type not in {"c-linear", "n2-linear", "spline", "pchip"} or any(getattr(env.ssp,key) is not None for key in ("ranges", "c_matrix", "x", "y", "z", "c")):
            raise NotImplementedError("Closed depth spectra require a one-dimensional water SSP")
        if len(solver.field_profile_ranges_km or []) > 1 or solver.field_profile_environments:
            raise NotImplementedError("Closed depth spectra require one RI environment")
        for key in ("field_receiver_thetas_deg","field_alpha_scan","field_step","field_epmult"):
            if getattr(solver,key) is not None:
                raise NotImplementedError(f"Closed RI depth spectra do not consume {key}")
        if self.config.geometry.source.beam_pattern is not None:
            raise NotImplementedError("Closed spectra with evanescent modes require an explicitly defined spectral source directivity; real-angle tables are insufficient")
        if self.config.geometry.source.x is not None or self.config.geometry.source.y is not None:
            raise ValueError("Closed RI depth spectra do not consume source x/y")
        depth = env.bottom.depth
        if depth is None or not np.isfinite(depth) or depth <= 0 or self.ssp.z_arr[0] != 0 or self.ssp.z_arr[-1] != depth:
            raise ValueError("Closed water SSP must span a positive declared depth from zero")
        if env.surface.depth not in (None, 0.):
            raise ValueError("Closed surface must lie at zero depth")
        if solver.acoustic_media_model not in {"auto", "single"}:
            raise ValueError("Invalid closed acoustic_media_model")
        if not isinstance(solver.n_mesh_points, (int, np.integer)) or isinstance(solver.n_mesh_points, (bool,np.bool_)) or solver.n_mesh_points < 2:
            raise ValueError("Closed n_mesh_points must be an integer >= 2")
        mults = solver.mesh_multiplier
        if not mults or any(isinstance(m,(bool,np.bool_)) or not isinstance(m,(int,np.integer)) or m < 1 for m in mults) or np.any(np.diff(mults) <= 0):
            raise ValueError("Closed mesh multipliers must be positive increasing integers")
        rank = solver.n_mesh_points + 1 - (env.surface.type == "vacuum") - (env.bottom.type == "vacuum")
        if count > rank:
            raise ValueError("closed_depth_modes exceeds the base depth-space dimension; refine the mesh")
        sequences=[]
        analytic_cutoff=[]
        mesh_diagnostics=[]
        for multiplier in mults:
            z, starts, ends, rhos, steps = self._mesh(int(multiplier))
            potential = self.omega**2 / self.water.sample(z)**2
            roots, modes, mass, diagnostics = closed_depth_modes(z,potential,starts,ends,rhos,count,
                top_rigid=env.surface.type == "rigid",bottom_rigid=env.bottom.type == "rigid",
                complex_steps=solver.closed_complex_steps,eigen_tolerance=solver.closed_eigen_tolerance,
                max_iterations=solver.closed_complex_max_iterations,complex_detour=solver.closed_complex_detour)
            sequences.append(roots)
            mesh_diagnostics.append({"multiplier":int(multiplier),"complex_continuation":diagnostics["complex_continuation"]})
            if multiplier==mults[0] and np.all(rhos==rhos[0]) and np.max(abs(potential-potential[0]))<=64*np.finfo(float).eps*max(abs(potential[0]),np.finfo(float).tiny) and potential.imag[0]==0:
                offset=0. if env.surface.type==env.bottom.type=="rigid" else 1. if env.surface.type==env.bottom.type=="vacuum" else .5
                exact=potential.real[0]-(np.pi*(np.arange(count)+offset)/depth)**2
                tolerance=64*np.finfo(float).eps*np.maximum(abs(potential[0]),(np.pi*(np.arange(count)+offset)/depth)**2)
                analytic_cutoff=np.flatnonzero(abs(exact)<=tolerance).tolist()
        spatial_roots = roots.copy()
        roots = neville_extrapolation(sequences,mults) if len(mults)>1 else roots
        if np.any(roots.imag < -64*np.finfo(float).eps*np.maximum(abs(roots),1.)):
            raise FloatingPointError("Closed depth extrapolation produced gain; refine the meshes")
        roots = roots.real + 1j*np.maximum(roots.imag,0.)
        # Vectors belong to the finest spatial eigenproblem, not to an
        # extrapolated eigenvalue inserted into a different FD matrix.
        metadata=self._mode_metadata(z,starts,ends,rhos,0 if env.bottom.type=="vacuum" else 1,0.,0.,0.)
        metadata["model_family"]="KRAKENC" if np.any(roots.imag) else "KRAKEN"
        sampling_context=None
        if solver.mode_interpolation=="ode-cubic":
            from .modal_sampling import ClosedModeSampling
            sampling_context=ClosedModeSampling.from_water(z,spatial_roots,self.water,self.config.frequency)
        r = _field_axis_values(self.config.geometry.receivers.ranges,start_floor=1.)
        rz = _field_axis_values(self.config.geometry.receivers.depths)
        tl = None
        if include_field and analytic_cutoff:
            raise ValueError("Uniform lossless closed waveguide has a singular analytic cutoff pole; request modes only or change the physical frequency/loss")
        if include_field:
            used = min(count,solver.max_modes)
            values = [compute_field(modes[:used],roots[:used],z,r,float(source),rz,
                field_option=solver.field_option,receiver_range_offsets_m=solver.field_receiver_range_offsets_m,
                frequency_hz=self.config.frequency,mode_metadata=metadata,radial_transform=solver.radial_transform,
                mode_interpolation=solver.mode_interpolation,sampling_context=sampling_context)
                for source in self.config.geometry.source.depths]
            tl=values[0] if len(values)==1 else np.stack(values)
        diagnostics.update({"controller":"closed-weighted-depth-eigenproblem",
            "mesh_multiplier":list(mults),"rank_tracking":"real-seed depth branches continued per mesh" if diagnostics["complex_continuation"] is not None else "independent eigenvalue rank on every mesh",
            "eigenfunctions":"finest spatial eigenproblem; propagation roots may be Richardson extrapolated",
            "propagating_mode_count":int(np.sum(roots.real>0)),"evanescent_mode_count":int(np.sum(roots.real<0)),
            "analytic_cutoff_mode_indices":analytic_cutoff,
            "infinite_tail_certified":False,"mesh_diagnostics":mesh_diagnostics})
        return {"tl_grid":tl,"field_computed":bool(include_field),"r_bins":r,"z_bins":rz,
            "z_bins_mod":z,"modes":modes,"roots":roots.real.copy(),"spatial_roots":spatial_roots,
            "root_defects":spatial_roots-roots,"spatial_accuracy_method":"closed-richardson" if len(mults)>1 else "closed-finite-volume",
            "root_defect_unavailable_reason":None,"mesh_steps_m":steps.copy(),"mesh_interval_counts":(ends-starts).copy(),
            "mesh_interfaces_m":np.concatenate((z[starts],[z[-1]])),"mode_metadata":metadata,
            "closed_spectrum":diagnostics,"depth_mass_weights":mass,"radial_transform":solver.radial_transform,
            "field_sampling_context":sampling_context,"mode_interpolation":solver.mode_interpolation,
            **group_velocity_diagnostics(env,self.config.frequency,roots,modes,z,starts,ends,rhos),
            **self._mode_diagnostics(roots)}

    def run_normal_modes(self, *, include_field=True):
        """
        Solve RI modes; optionally skip the diagnostic field without fake TL.
        include_field=False retains modal/group data and returns tl_grid=None.
        RD field workflows require include_field=True.
        """
        if not isinstance(include_field, (bool, np.bool_)):
            raise TypeError("include_field must be a boolean")
        _validate_native_field_config(self.config.solver)
        if not include_field and len(self.config.solver.field_profile_ranges_km or []) > 1:
            raise NotImplementedError("Modes-only raw solves require a single RI environment")
        if include_field and self.config.solver.radial_transform == "hankel":
            ranges = np.asarray(self.config.geometry.receivers.ranges, dtype=float)
            if not np.isfinite(ranges).all() or np.any(ranges <= 0):
                raise ValueError("Exact Hankel synthesis requires positive requested ranges; no origin floor is applied")
        self._refresh_medium()
        if self.config.solver.closed_depth_modes:
            return self._run_closed_normal_modes(include_field=include_field)
        if len(getattr(self.config.solver, "field_profile_ranges_km", None) or []) > 1:
            option = str(getattr(self.config.solver, "field_option", "RA") or "RA").strip().strip("'\"").upper().ljust(4)
            if option[1] == "C":
                return self.run_coupled_normal_modes()
            return self.run_adiabatic_normal_modes()

        depth_max = self.config.environment.bottom.depth
        if depth_max is None:
            depth_max = self.ssp.z_arr[-1]

        # Parse phase speed limits
        c_min, c_max = self.config.solver.phase_speed_limits
        k2_max = (self.omega / max(c_min, 1.0))**2 if c_min > 0 else (self.omega / 1400.0)**2
        k2_min = (self.omega / c_max)**2
        
        # We need a robust maximum c for k2_max if c_min is 0. 
        # Typically c_min is around 1400 in water. Let's find min sound speed in profile.
        if c_min <= 0:
            c_min = np.min(self.ssp.c_arr)
            k2_max = (self.omega / max(c_min - 100, 1000.0))**2
            
        N = self.config.solver.n_mesh_points
        z_arr,media_start,media_end,media_rho,media_h = self._mesh()
        h = depth_max / N
        
        # Build environment arrays on the fine grid
        c_arr,attenuation_arr = self.water.effective_arrays(z_arr)
            
        density_arr = np.interp(z_arr, self.ssp.z_arr, self.ssp.density_arr)
        medium_rho = float(density_arr[0])
        
        B1 = build_acoustic_matrix(h, self.omega, c_arr)
        
        # Parse boundaries
        surface = self.config.environment.surface
        top_bc = surface.type
        top_reflection_table = self._reflection_table(surface)
        bot_reflection_table = self._reflection_table(self.config.environment.bottom)
        top_c_p = float(getattr(surface, "c_p", None) or 1600.0)
        top_c_s = float(getattr(surface, "c_s", None) or 0.0)
        top_rho = float(getattr(surface, "density", None) or 1.0)
        if top_rho > 10.0:
            top_rho /= 1000.0
        top_attenuation_p,top_attenuation_s = boundary_losses(self.config.environment,surface,self.config.frequency)
        if top_reflection_table is not None:
            top_bc_type = 4
        elif top_bc == "vacuum":
            top_bc_type = 0
        elif top_bc == "rigid":
            top_bc_type = 1
        elif top_c_s > 0.0:
            raise NotImplementedError(
                "Native Kraken top elastic halfspaces require elastic/interface mode roots; "
                "use the external AT krakenc adapter"
            )
        else:
            top_bc_type = 2
        if top_bc_type == 2:
            c_min = min(c_min, top_c_p)
            k2_max = (self.omega / max(c_min, 1.0))**2
        
        bot_bc = self.config.environment.bottom.type
        bot_c_p = self.config.environment.bottom.c_p or 1600.0
        bot_c_s = self.config.environment.bottom.c_s or 0.0
        bot_rho = self.config.environment.bottom.density or 1.8 
        if bot_rho > 10.0:
            bot_rho /= 1000.0 
            
        if bot_reflection_table is not None:
            bot_bc_type = 4
        elif bot_bc == "vacuum":
            bot_bc_type = 0
        elif bot_bc == "rigid":
            bot_bc_type = 1
        elif bot_c_s > 0.0:
            bot_bc_type = 3
        else: # acousto-elastic acoustic halfspace
            bot_bc_type = 2
        bot_attenuation_p,bot_attenuation_s = boundary_losses(self.config.environment,self.config.environment.bottom,self.config.frequency)

        # 1. Bisection search on the base grid
        roots_base = bisection_search_roots_media(
            k2_min,
            k2_max,
            h,
            B1,
            self.omega,
            bot_bc_type,
            bot_c_p,
            bot_rho,
            top_bc_type,
            media_start,
            media_end,
            media_rho,
            bot_c_s,
            top_c_p,
            top_rho,
            top_c_s,
            media_h=media_h,
        )
        
        if len(roots_base) == 0:
            # Return empty results if no modes
            r_max = max(self.config.geometry.receivers.ranges)
            r_arr = np.linspace(100.0, r_max, 200)
            z_r_arr = np.linspace(0, depth_max, 100)
            return {
                'tl_grid': np.full((100, 200), 120.0) if include_field else None,
                'field_computed': bool(include_field),
                'r_bins': r_arr,
                'z_bins': z_r_arr,
                'modes': np.zeros((0, len(z_arr))),
                'z_bins_mod': z_arr,
                'roots': np.array([]),
                'spatial_roots': np.array([], dtype=np.complex128),
                'root_defects': np.array([], dtype=np.complex128),
                'spatial_accuracy_method': 'empty',
                'root_defect_unavailable_reason': None,
                **group_velocity_diagnostics(self.config.environment,self.config.frequency,
                    np.asarray([],complex),np.zeros((0,len(z_arr))),z_arr,media_start,media_end,media_rho),
                'mesh_steps_m': media_h.copy(),
                'mesh_interval_counts': (media_end-media_start).copy(),
                'mesh_interfaces_m': np.concatenate((z_arr[media_start],[z_arr[-1]])),
                'water_material': {'ssp_type':self.water.kind,'input_attenuation_units':self.water.unit,
                    'binding':'complex-material-before-interpolation','absorption_model':self.water.absorption_model,
                    'volume_db_per_km':self.water.volume_rate,'volume_scope':'AT-global-water-and-halfspaces'},
                'mode_metadata': self._mode_metadata(
                    z_arr,
                    media_start,
                    media_end,
                    media_rho,
                    bot_bc_type,
                    bot_c_p,
                    bot_c_s,
                    bot_rho,
                    bot_attenuation_p,
                    bot_attenuation_s,
                ),
                **self._mode_diagnostics(np.array([], dtype=np.complex128)),
            }
            
        # 2. Richardson Extrapolation
        mults = self.config.solver.mesh_multiplier
        if len(mults) > 1:
            seqs = []
            for m in mults:
                # We need to refine the root around roots_base using secant on finer grids
                h_m = h / m
                N_m = N * m
                z_arr_m,media_start_m,media_end_m,media_rho_m,media_h_m = self._mesh(m)
                c_arr_m,_ = self.water.effective_arrays(z_arr_m)
                B1_m = build_acoustic_matrix(h_m, self.omega, c_arr_m)
                
                # Secant requires initial guesses. We use roots_base.
                roots_m = secant_search_roots_media(
                    roots_base,
                    h_m,
                    B1_m,
                    self.omega,
                    bot_bc_type,
                    bot_c_p,
                    bot_rho,
                    top_bc_type,
                    media_start_m,
                    media_end_m,
                    media_rho_m,
                    bot_c_s,
                    top_c_p,
                    top_rho,
                    top_c_s,
                    media_h=media_h_m,
                )
                seqs.append(roots_m)
                
            final_roots = neville_extrapolation(seqs, mults)
            mode_mesh_multiplier = max(int(m) for m in mults)
            if mode_mesh_multiplier > 1:
                N = self.config.solver.n_mesh_points * mode_mesh_multiplier
                h = depth_max / N
                z_arr,media_start,media_end,media_rho,media_h = self._mesh(mode_mesh_multiplier)
                c_arr,attenuation_arr = self.water.effective_arrays(z_arr)
                density_arr = np.interp(z_arr, self.ssp.z_arr, self.ssp.density_arr)
                medium_rho = float(density_arr[0])
                B1 = build_acoustic_matrix(h, self.omega, c_arr)
        else:
            final_roots = roots_base
            if self.config.solver.single_mesh_accuracy != "finite-difference":
                final_roots = secant_search_roots_media(
                    final_roots, h, B1, self.omega, bot_bc_type, bot_c_p, bot_rho, top_bc_type,
                    media_start, media_end, media_rho, bot_c_s, top_c_p, top_rho, top_c_s, tol=1e-12,
                    media_h=media_h,
                )
            
        # 3. Modes computation and modal attenuation perturbation
        modes, complex_roots = compute_modes(
            final_roots, h, B1, self.omega, bot_bc_type, bot_c_p, bot_rho, top_bc_type, density_arr,
            bot_attenuation_p=bot_attenuation_p,
            bot_c_s=bot_c_s,
            bot_attenuation_s=bot_attenuation_s,
            attenuation_arr=attenuation_arr,
            medium_rho=medium_rho,
            media_start=media_start,
            media_end=media_end,
            media_rho=media_rho,
            top_c_p=top_c_p,
            top_rho=top_rho,
            top_c_s=top_c_s,
            media_h=media_h,
        )

        if (
            self._needs_complex_root_refinement(
                attenuation_arr,
                bot_attenuation_p,
                bot_attenuation_s,
                bot_bc_type,
                top_attenuation_p,
                top_attenuation_s,
                top_bc_type,
            )
        ):
            complex_roots = self._refine_complex_roots(
                complex_roots,
                h,
                c_arr,
                attenuation_arr,
                bot_bc_type,
                bot_c_p,
                bot_rho,
                top_bc_type,
                media_start,
                media_end,
                media_rho,
                bot_c_s,
                bot_attenuation_p,
                bot_attenuation_s,
                top_reflection_table,
                bot_reflection_table,
                top_c_p,
                top_rho,
                top_c_s,
                top_attenuation_p,
                top_attenuation_s,
                media_h=media_h,
            )
            if len(mults) > 1:
                complex_sequences = []
                for multiplier in mults:
                    if int(multiplier) == mode_mesh_multiplier:
                        complex_sequences.append(complex_roots.copy())
                        continue
                    points = self.config.solver.n_mesh_points * int(multiplier)
                    step = depth_max / points
                    depths,starts,ends,densities,steps = self._mesh(multiplier)
                    speeds,losses = self.water.effective_arrays(depths)
                    refined = self._refine_complex_roots(
                        complex_roots, step, speeds, losses,
                        bot_bc_type, bot_c_p, bot_rho, top_bc_type,
                        starts, ends, densities, bot_c_s, bot_attenuation_p, bot_attenuation_s,
                        top_reflection_table, bot_reflection_table, top_c_p, top_rho, top_c_s,
                        top_attenuation_p, top_attenuation_s,
                        media_h=steps,
                    )
                    complex_sequences.append(refined)
                complex_roots = neville_extrapolation(complex_sequences, mults)
            modes = self._compute_complex_modes(
                complex_roots,
                h,
                c_arr,
                attenuation_arr,
                bot_bc_type,
                bot_c_p,
                bot_rho,
                top_bc_type,
                media_start,
                media_end,
                media_rho,
                bot_c_s,
                bot_attenuation_p,
                bot_attenuation_s,
                top_reflection_table,
                bot_reflection_table,
                top_c_p,
                top_rho,
                top_c_s,
                top_attenuation_p,
                top_attenuation_s,
                media_h=media_h,
            )
        
        spatial_roots = complex_roots.copy()
        root_defects = np.zeros_like(complex_roots, dtype=np.complex128)
        spatial_method = "richardson" if len(mults)>1 else "finite-difference"
        defect_reason = None
        if len(mults)==1 and self.config.solver.single_mesh_accuracy != "finite-difference":
            from .defect import estimate_root_defects
            from .core import bottom_impedance_complex_with_table, top_impedance_complex
            if top_reflection_table is not None or bot_reflection_table is not None:
                defect_reason = "reflection-table derivatives are not certified for defect correction"
            elif np.any(media_end-media_start < 2):
                defect_reason = "each acoustic medium requires at least two intervals"
            elif not np.iscomplexobj(modes) and np.any(np.imag(complex_roots)!=0):
                defect_reason = "perturbative radiating modes require a full complex eigenvector"
            potential = (self.omega/(c_arr*(1-1j*attenuation_arr/(40*np.pi*np.log10(np.e)))))**2
            if max(float(np.max(abs(np.max(media_h)**2*(potential-root)))) for root in complex_roots) > .25:
                defect_reason = "vertical phase step exceeds 0.5 radians; leading defect is not controlled"
            if defect_reason is not None:
                if self.config.solver.single_mesh_accuracy == "defect-corrected":
                    raise ValueError(f"Kraken root defect unavailable: {defect_reason}")
            else:
                def bottom_admittance(k2):
                    return bottom_impedance_complex_with_table(
                        k2,self.omega,bot_bc_type,bot_c_p,bot_rho,bot_c_s,bot_attenuation_p,
                        bot_attenuation_s,float(c_arr[-1]),float(media_rho[-1]),None)
                def top_admittance(k2):
                    return top_impedance_complex(
                        k2,self.omega,top_bc_type,float(c_arr[0]),float(media_rho[0]),None,
                        top_c_p,top_rho,top_c_s,top_attenuation_p,top_attenuation_s)
                root_defects = estimate_root_defects(
                    complex_roots,modes,h,potential,media_start,media_end,media_rho,
                    bottom_admittance,top_admittance,media_h=media_h)
                complex_roots = complex_roots-root_defects
                if np.any(complex_roots.imag < -64*np.finfo(float).eps*abs(complex_roots)):
                    raise RuntimeError("Kraken root defect produced physical growth; refine the mesh")
                complex_roots = complex_roots.real+1j*np.maximum(complex_roots.imag,0.)
                final_roots = complex_roots.real.copy()
                modes = self._compute_complex_modes(
                    complex_roots,h,c_arr,attenuation_arr,bot_bc_type,bot_c_p,bot_rho,top_bc_type,
                    media_start,media_end,media_rho,bot_c_s,bot_attenuation_p,bot_attenuation_s,
                    top_reflection_table,bot_reflection_table,top_c_p,top_rho,top_c_s,
                    top_attenuation_p,top_attenuation_s,media_h=media_h)
                spatial_method = "central-difference-defect"

        # 4. Field synthesis
        ranges = self.config.geometry.receivers.ranges
        r_arr = _field_axis_values(ranges, start_floor=1.0)

        depths = self.config.geometry.receivers.depths
        z_r_arr = _field_axis_values(depths)
            
        field_max_modes = max(0, int(getattr(self.config.solver, "max_modes", 9999)))
        field_mode_count = min(field_max_modes, modes.shape[0])
        field_modes = modes[:field_mode_count, :]
        field_roots = complex_roots[:field_mode_count]
        mode_metadata = self._mode_metadata(z_arr, media_start, media_end, media_rho,
                                           bot_bc_type, bot_c_p, bot_c_s, bot_rho,
                                           bot_attenuation_p, bot_attenuation_s)
        mode_metadata["model_family"] = "KRAKENC" if np.iscomplexobj(modes) else "KRAKEN"
        tl_by_source = []
        TL = None
        if include_field:
            for z_s in self.config.geometry.source.depths:
                rho_s = self.ssp.evaluate_density(z_s)
                tl_by_source.append(
                    compute_field(
                        field_modes,
                        field_roots,
                        z_arr,
                        r_arr,
                        float(z_s),
                        z_r_arr,
                        rho_s=rho_s,
                        field_option=enable_source_beam_pattern_option(
                            getattr(self.config.solver, "field_option", "RA"),
                            self.config.geometry.source.beam_pattern,
                        ),
                        receiver_range_offsets_m=getattr(self.config.solver, "field_receiver_range_offsets_m", None),
                        source_beam_pattern=self.config.geometry.source.beam_pattern,
                        frequency_hz=self.config.frequency,
                        source_sound_speed_mps=float(self.water.sample(float(z_s)).real),
                        mode_metadata=mode_metadata,
                        radial_transform=self.config.solver.radial_transform,
                    )
                )
            TL = tl_by_source[0] if len(tl_by_source) == 1 else np.stack(tl_by_source, axis=0)

        return {
            'tl_grid': TL,
            'field_computed': bool(include_field),
            'radial_transform': self.config.solver.radial_transform,
            'r_bins': r_arr,
            'z_bins': z_r_arr,
            'z_bins_mod': z_arr,
            'modes': modes,
            'roots': final_roots,
            'spatial_roots': spatial_roots,
            'root_defects': root_defects,
            'spatial_accuracy_method': spatial_method,
            'root_defect_unavailable_reason': defect_reason,
            'mesh_steps_m': media_h.copy(),
            'mesh_interval_counts': (media_end-media_start).copy(),
            'mesh_interfaces_m': np.concatenate((z_arr[media_start],[z_arr[-1]])),
            'water_material': {'ssp_type':self.water.kind,'input_attenuation_units':self.water.unit,
                'binding':'complex-material-before-interpolation','absorption_model':self.water.absorption_model,
                'volume_db_per_km':self.water.volume_rate,'volume_scope':'AT-global-water-and-halfspaces'},
            **group_velocity_diagnostics(self.config.environment,self.config.frequency,complex_roots,
                modes,z_arr,media_start,media_end,media_rho),
            'mode_metadata': mode_metadata,
            **self._mode_diagnostics(complex_roots),
        }
