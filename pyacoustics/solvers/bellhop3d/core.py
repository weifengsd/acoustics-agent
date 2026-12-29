import numpy as np
from pyacoustics.schema import SimulationConfig
from pyacoustics.solvers.bellhop3d.tracer import trace_single_ray_3d
from pyacoustics.solvers.bellhop3d.water import prepare_water_profile
from pyacoustics.solvers.bellhop3d.material import halfspace_material, province_materials, constant_water_density
from pyacoustics.solvers.bellhop3d.domain import finite_domain_limits
from pyacoustics.environment import (
    SSPInterpolator,
    evaluate_hexahedral_ssp_3d,
    evaluate_linear_ssp,
    evaluate_n2linear_ssp,
    evaluate_spline_ssp,
)
from pyacoustics.solvers.source_pattern import source_beam_pattern_amplitudes
from pyacoustics.solvers.attenuation import (
    attenuation_array_to_db_per_wavelength,
    attenuation_to_db_per_wavelength,
    grain_size_to_geoacoustic,
    grain_size_array_to_geoacoustic,
    volume_attenuation_db_per_km,
)

class PyBellhop3D:
    def __init__(self, config: SimulationConfig):
        self.config = config
        self._refresh_configuration()

    def _refresh_configuration(self):
        """Use the current scenario, including changes made between repeated solves."""
        config = self.config
        environment = self.config.environment
        self.water_density = constant_water_density(environment)
        self.water_z, self.water_c, self.water_coefficients = prepare_water_profile(environment, self.config.frequency)
        self.has_water_loss = len(self.water_z) > 0
        self.volume_loss = volume_attenuation_db_per_km(environment, self.config.frequency)
        if any((boundary.rms_roughness_m or 0.0) != 0.0 for boundary in (environment.surface, environment.bottom)):
            raise NotImplementedError("Native Bellhop3D does not implement boundary roughness/scattering.")
        if environment.surface.type not in {"vacuum", "rigid", "acousto-elastic"}:
            raise NotImplementedError("Native Bellhop3D does not implement this surface boundary type.")
        self.z_surface = config.environment.surface.depth or 0.0
        self.z_bottom = config.environment.bottom.depth or 5000.0
        receiver_range_max = max(config.geometry.receivers.ranges)
        self.r_max = 1.1 * receiver_range_max

        if not hasattr(self.config.solver, "azimuth_angles"):
            raise ValueError("Solver config must be Bellhop3DConfig with azimuth_angles specified.")

        self.h = self.config.solver.step_size or 10.0
        self.box_x = self.config.solver.box_x if self.config.solver.box_x is not None else self.r_max
        self.box_y = self.config.solver.box_y if self.config.solver.box_y is not None else self.r_max
        self.box_z = self.config.solver.box_z if self.config.solver.box_z is not None else 1.0e30

        # 2D Beam fan array: elevation x azimuth
        self.elevations = np.linspace(
            config.solver.elevation_angles[0],
            config.solver.elevation_angles[1],
            max(config.solver.num_elevation_beams, 1)
        )
        self.azimuths = np.linspace(
            config.solver.azimuth_angles[0],
            config.solver.azimuth_angles[1],
            max(config.solver.num_azimuth_beams, 1)
        )

    def _prepare_ssp_arrays(self):
        """Prepare 1D SSP arrays for Numba-compiled functions."""
        ssp = self.config.environment.ssp
        ssp_type_map = {"c-linear": 0, "spline": 1, "pchip": 1, "n2-linear": 2}
        if ssp.type not in ssp_type_map:
            raise ValueError(f"Unsupported Bellhop3D 1D SSP type: {ssp.type}")
        ssp_type_int = ssp_type_map[ssp.type]

        interp = SSPInterpolator(ssp)
        c_coeffs = interp.c_coeffs if interp.c_coeffs is not None else np.zeros((4, 1), dtype=np.float64)
        return ssp_type_int, interp.z_arr, interp.c_arr, c_coeffs

    def _prepare_trace_inputs(self) -> dict:
        """Prepare SSP, boundary, province, and reflection arrays for 3D tracing."""
        self._refresh_configuration()
        ssp = self.config.environment.ssp

        if ssp.type == "hexahedral-3d":
            if ssp.x is None or ssp.y is None or ssp.z is None or ssp.c is None:
                raise ValueError("hexahedral-3d SSP requires x, y, z, and c grids")
            ssp_type_int = 3
            z_arr = np.zeros(2, dtype=np.float64)
            c_arr = np.zeros(2, dtype=np.float64)
            c_coeffs = np.zeros((4, 1), dtype=np.float64)
            ssp3d_x = np.array(ssp.x, dtype=np.float64)
            ssp3d_y = np.array(ssp.y, dtype=np.float64)
            ssp3d_z = np.array(ssp.z, dtype=np.float64)
            ssp3d_c = np.array(ssp.c, dtype=np.float64)
            for axis in (ssp3d_x,ssp3d_y,ssp3d_z):
                if axis.ndim != 1 or len(axis)<2 or not np.isfinite(axis).all() or np.any(np.diff(axis)<=0):
                    raise ValueError("Bellhop3D H axes must be finite and strictly increasing")
            if ssp3d_c.shape!=(len(ssp3d_x),len(ssp3d_y),len(ssp3d_z)) or not np.isfinite(ssp3d_c).all() or np.any(ssp3d_c<=0):
                raise ValueError("Bellhop3D H sound-speed tensor must match axes and contain finite positive speeds")
            for values,axis in ((self.config.geometry.source.x or [0.],ssp3d_x),
                               (self.config.geometry.source.y or [0.],ssp3d_y)):
                if not np.isfinite(values).all() or np.any(np.asarray(values)<axis[0]) or np.any(np.asarray(values)>axis[-1]):
                    raise ValueError("Bellhop3D source is outside H horizontal coverage")
        else:
            ssp_type_int, z_arr, c_arr, c_coeffs = self._prepare_ssp_arrays()
            ssp3d_x = np.zeros(2, dtype=np.float64)
            ssp3d_y = np.zeros(2, dtype=np.float64)
            ssp3d_z = np.zeros(2, dtype=np.float64)
            ssp3d_c = np.zeros((2, 2, 2), dtype=np.float64)

        bot = self.config.environment.bottom
        bot_rho = bot.density if bot.density is not None else 1.0
        bot_c_s = bot.c_s if bot.c_s is not None else 0.0
        bot_alpha = bot.attenuation_p if bot.attenuation_p is not None else 0.0
        bot_alpha_s = bot.attenuation_s if bot.attenuation_s is not None else 0.0
        bottom_material = halfspace_material(bot, "bottom") if bot.type == "acousto-elastic" else None
        if bottom_material is not None:
            bot_rho, bot_c_s = bottom_material["density"], bottom_material["c_s"]
            bot_alpha, bot_alpha_s = bottom_material["attenuation_p"], bottom_material["attenuation_s"]
        bot_grain_speed_ratio = 0.0
        bot_grain_loss_parameter = 0.0
        if bot.type == "grain-size":
            if bot.grain_size_phi is None:
                raise ValueError("Bellhop3D grain-size bottom requires grain_size_phi")
            bot_grain_speed_ratio, bot_rho, bot_grain_loss_parameter = grain_size_to_geoacoustic(bot.grain_size_phi)
            bot_c = 0.0
            bot_c_s = 0.0
            bot_alpha = 0.0
            bot_alpha_s = 0.0
        elif bot.type in ("vacuum", "rigid"):
            bot_c = 0.0 if bot.type == "vacuum" else -1.0
            bot_c_s = 0.0
            bot_alpha = 0.0
            bot_alpha_s = 0.0
        else:
            bot_c = bottom_material["c_p"] if bottom_material is not None else (bot.c_p if bot.c_p is not None else 1500.0)
        attenuation_unit = self.config.environment.attenuation_units
        bot_alpha = attenuation_to_db_per_wavelength(bot_alpha, bot_c, self.config.frequency, attenuation_unit)
        bot_alpha_s = attenuation_to_db_per_wavelength(bot_alpha_s, bot_c_s, self.config.frequency, attenuation_unit)
        bot_alpha += self.volume_loss * max(bot_c, 0.) / (1000.*self.config.frequency)
        bot_alpha_s += self.volume_loss * max(bot_c_s, 0.) / (1000.*self.config.frequency)
        if bot.bathymetry and bot.bathymetry_geoacoustics:
            bty_media_r = np.array([point[0] for point in bot.bathymetry], dtype=np.float64)
            bty_geo = np.array(bot.bathymetry_geoacoustics, dtype=np.float64)
            bty_geo_cp = bty_geo[:, 0]
            bty_geo_cs = bty_geo[:, 1]
            bty_geo_rho = bty_geo[:, 2]
            bty_geo_alpha = bty_geo[:, 3]
            bty_geo_alpha_s = bty_geo[:, 4]
            bty_geo_alpha = attenuation_array_to_db_per_wavelength(
                bty_geo_alpha, bty_geo_cp, self.config.frequency, attenuation_unit
            )
            bty_geo_alpha_s = attenuation_array_to_db_per_wavelength(
                bty_geo_alpha_s, bty_geo_cs, self.config.frequency, attenuation_unit
            )
            bty_geo_alpha += self.volume_loss * bty_geo_cp / (1000.*self.config.frequency)
            bty_geo_alpha_s += self.volume_loss * bty_geo_cs / (1000.*self.config.frequency)
        else:
            bty_media_r = np.zeros(0, dtype=np.float64)
            bty_geo_cp = np.zeros(0, dtype=np.float64)
            bty_geo_cs = np.zeros(0, dtype=np.float64)
            bty_geo_rho = np.zeros(0, dtype=np.float64)
            bty_geo_alpha = np.zeros(0, dtype=np.float64)
            bty_geo_alpha_s = np.zeros(0, dtype=np.float64)

        surface = self.config.environment.surface
        surf_rho = surface.density if surface.density is not None else 1.0
        surf_c_s = surface.c_s if surface.c_s is not None else 0.0
        surf_alpha = surface.attenuation_p if surface.attenuation_p is not None else 0.0
        surf_alpha_s = surface.attenuation_s if surface.attenuation_s is not None else 0.0
        surface_material = halfspace_material(surface, "surface") if surface.type == "acousto-elastic" else None
        if surface_material is not None:
            surf_rho, surf_c_s = surface_material["density"], surface_material["c_s"]
            surf_alpha, surf_alpha_s = surface_material["attenuation_p"], surface_material["attenuation_s"]
        if surface.type == "rigid":
            surf_c = -1.0
        elif surface.type == "acousto-elastic":
            surf_c = surface_material["c_p"]
        else:
            surf_c = 0.0
        surf_alpha = attenuation_to_db_per_wavelength(surf_alpha, surf_c, self.config.frequency, attenuation_unit)
        surf_alpha_s = attenuation_to_db_per_wavelength(surf_alpha_s, surf_c_s, self.config.frequency, attenuation_unit)
        surf_alpha += self.volume_loss * max(surf_c, 0.) / (1000.*self.config.frequency)
        surf_alpha_s += self.volume_loss * max(surf_c_s, 0.) / (1000.*self.config.frequency)
        if surface.altimetry and surface.altimetry_geoacoustics:
            ati_media_r = np.array([point[0] for point in surface.altimetry], dtype=np.float64)
            ati_geo = np.array(surface.altimetry_geoacoustics, dtype=np.float64)
            ati_geo_cp = ati_geo[:, 0]
            ati_geo_cs = ati_geo[:, 1]
            ati_geo_rho = ati_geo[:, 2]
            ati_geo_alpha = ati_geo[:, 3]
            ati_geo_alpha_s = ati_geo[:, 4]
            ati_geo_alpha = attenuation_array_to_db_per_wavelength(
                ati_geo_alpha, ati_geo_cp, self.config.frequency, attenuation_unit
            )
            ati_geo_alpha_s = attenuation_array_to_db_per_wavelength(
                ati_geo_alpha_s, ati_geo_cs, self.config.frequency, attenuation_unit
            )
            ati_geo_alpha += self.volume_loss * ati_geo_cp / (1000.*self.config.frequency)
            ati_geo_alpha_s += self.volume_loss * ati_geo_cs / (1000.*self.config.frequency)
        else:
            ati_media_r = np.zeros(0, dtype=np.float64)
            ati_geo_cp = np.zeros(0, dtype=np.float64)
            ati_geo_cs = np.zeros(0, dtype=np.float64)
            ati_geo_rho = np.zeros(0, dtype=np.float64)
            ati_geo_alpha = np.zeros(0, dtype=np.float64)
            ati_geo_alpha_s = np.zeros(0, dtype=np.float64)

        surface_refl_angles, surface_refl_amp, surface_refl_phase = self._reflection_arrays(
            self.config.environment.surface.reflection_table
        )
        bottom_refl_angles, bottom_refl_amp, bottom_refl_phase = self._reflection_arrays(
            self.config.environment.bottom.reflection_table
        )

        if bot.bathymetry_3d:
            bty3d_x = np.array(bot.bathymetry_3d.x, dtype=np.float64)
            bty3d_y = np.array(bot.bathymetry_3d.y, dtype=np.float64)
            bty3d_z = np.array(bot.bathymetry_3d.z, dtype=np.float64)
            bty3d_curvilinear = bot.bathymetry_3d.interpolation == "C"
            checked_provinces = province_materials(bot.bathymetry_3d, bot.type)
            province_indices = None if checked_provinces is None else checked_provinces["indices"]
            province_properties = None if checked_provinces is None else checked_provinces["geoacoustics"]
            province_grain_sizes = None if checked_provinces is None else checked_provinces["grain_sizes"]
            if province_properties is not None and province_grain_sizes is not None:
                raise ValueError("Bellhop3D province bathymetry cannot mix geoacoustic and grain-size properties")
            if province_indices is not None or province_properties is not None or province_grain_sizes is not None:
                if province_indices is None or (province_properties is None and province_grain_sizes is None):
                    raise ValueError("Bellhop3D province bathymetry requires indices and material properties")
                bty3d_province_indices = np.asarray(province_indices, dtype=np.int64)
                if bty3d_province_indices.shape != bty3d_z.shape:
                    raise ValueError("Bellhop3D province index matrix must match bathymetry_3d z shape")
                if province_properties is not None:
                    if bot.type != "acousto-elastic":
                        raise ValueError("Bellhop3D geoacoustic provinces require an acousto-elastic bottom")
                    bty3d_province_properties = np.asarray(province_properties, dtype=np.float64)
                    if bty3d_province_properties.ndim != 2 or bty3d_province_properties.shape[1] != 5:
                        raise ValueError("Bellhop3D province properties must have five geoacoustic values per province")
                    province_count = bty3d_province_properties.shape[0]
                    bty3d_province_cp = bty3d_province_properties[:, 0]
                    bty3d_province_cs = bty3d_province_properties[:, 1]
                    bty3d_province_rho = bty3d_province_properties[:, 2]
                    bty3d_province_alpha = attenuation_array_to_db_per_wavelength(
                        bty3d_province_properties[:, 3], bty3d_province_cp, self.config.frequency, attenuation_unit
                    )
                    bty3d_province_alpha_s = attenuation_array_to_db_per_wavelength(
                        bty3d_province_properties[:, 4], bty3d_province_cs, self.config.frequency, attenuation_unit
                    )
                    bty3d_province_alpha += self.volume_loss * bty3d_province_cp / (1000.*self.config.frequency)
                    bty3d_province_alpha_s += self.volume_loss * bty3d_province_cs / (1000.*self.config.frequency)
                    bty3d_province_grain_speed_ratio = np.zeros(0, dtype=np.float64)
                    bty3d_province_grain_density = np.zeros(0, dtype=np.float64)
                    bty3d_province_grain_loss_parameter = np.zeros(0, dtype=np.float64)
                else:
                    if bot.type != "grain-size":
                        raise ValueError("Bellhop3D grain-size provinces require a grain-size bottom")
                    grain_sizes = np.asarray(province_grain_sizes, dtype=np.float64)
                    if grain_sizes.ndim != 1 or grain_sizes.size == 0:
                        raise ValueError("Bellhop3D grain-size province values must be a non-empty vector")
                    province_count = grain_sizes.size
                    (
                        bty3d_province_grain_speed_ratio,
                        bty3d_province_grain_density,
                        bty3d_province_grain_loss_parameter,
                    ) = grain_size_array_to_geoacoustic(grain_sizes)
                    bty3d_province_cp = np.zeros(0, dtype=np.float64)
                    bty3d_province_cs = np.zeros(0, dtype=np.float64)
                    bty3d_province_rho = np.zeros(0, dtype=np.float64)
                    bty3d_province_alpha = np.zeros(0, dtype=np.float64)
                    bty3d_province_alpha_s = np.zeros(0, dtype=np.float64)
                if np.any(bty3d_province_indices < 1) or np.any(bty3d_province_indices > province_count):
                    raise ValueError("Bellhop3D province indices must refer to defined province properties")
            else:
                bty3d_province_indices = np.zeros((0, 0), dtype=np.int64)
                bty3d_province_cp = np.zeros(0, dtype=np.float64)
                bty3d_province_cs = np.zeros(0, dtype=np.float64)
                bty3d_province_rho = np.zeros(0, dtype=np.float64)
                bty3d_province_alpha = np.zeros(0, dtype=np.float64)
                bty3d_province_alpha_s = np.zeros(0, dtype=np.float64)
                bty3d_province_grain_speed_ratio = np.zeros(0, dtype=np.float64)
                bty3d_province_grain_density = np.zeros(0, dtype=np.float64)
                bty3d_province_grain_loss_parameter = np.zeros(0, dtype=np.float64)
        else:
            bty3d_x = np.zeros(0, dtype=np.float64)
            bty3d_y = np.zeros(0, dtype=np.float64)
            bty3d_z = np.zeros((0,0), dtype=np.float64)
            bty3d_curvilinear = False
            bty3d_province_indices = np.zeros((0, 0), dtype=np.int64)
            bty3d_province_cp = np.zeros(0, dtype=np.float64)
            bty3d_province_cs = np.zeros(0, dtype=np.float64)
            bty3d_province_rho = np.zeros(0, dtype=np.float64)
            bty3d_province_alpha = np.zeros(0, dtype=np.float64)
            bty3d_province_alpha_s = np.zeros(0, dtype=np.float64)
            bty3d_province_grain_speed_ratio = np.zeros(0, dtype=np.float64)
            bty3d_province_grain_density = np.zeros(0, dtype=np.float64)
            bty3d_province_grain_loss_parameter = np.zeros(0, dtype=np.float64)

        if surface.altimetry_3d:
            ati3d_x = np.array(surface.altimetry_3d.x, dtype=np.float64)
            ati3d_y = np.array(surface.altimetry_3d.y, dtype=np.float64)
            ati3d_z = np.array(surface.altimetry_3d.z, dtype=np.float64)
            ati3d_curvilinear = surface.altimetry_3d.interpolation == "C"
        elif surface.altimetry:
            # Legacy 2D altimetry represents an x-z profile. Extrude it in y
            # so existing Bellhop3D configurations acquire a real surface.
            profile = np.array(surface.altimetry, dtype=np.float64)
            if profile.ndim != 2 or profile.shape[0] < 2 or profile.shape[1] != 2:
                raise ValueError("Bellhop3D surface altimetry requires at least two (x, z) samples")
            order = np.argsort(profile[:, 0])
            ati3d_x = profile[order, 0]
            y_extent = max(float(self.box_y), 1.0)
            ati3d_y = np.array([-y_extent, y_extent], dtype=np.float64)
            ati3d_z = np.tile(profile[order, 1], (2, 1))
            ati3d_curvilinear = False
        else:
            ati3d_x = np.zeros(0, dtype=np.float64)
            ati3d_y = np.zeros(0, dtype=np.float64)
            ati3d_z = np.zeros((0, 0), dtype=np.float64)
            ati3d_curvilinear = False

        return {
            "ssp_type_int": ssp_type_int,
            "z_arr": z_arr,
            "c_arr": c_arr,
            "c_coeffs": c_coeffs,
            "ssp3d_x": ssp3d_x,
            "ssp3d_y": ssp3d_y,
            "ssp3d_z": ssp3d_z,
            "ssp3d_c": ssp3d_c,
            "ati3d_x": ati3d_x,
            "ati3d_y": ati3d_y,
            "ati3d_z": ati3d_z,
            "ati3d_curvilinear": ati3d_curvilinear,
            "bty3d_x": bty3d_x,
            "bty3d_y": bty3d_y,
            "bty3d_z": bty3d_z,
            "bty3d_curvilinear": bty3d_curvilinear,
            "bty3d_province_indices": bty3d_province_indices,
            "bty3d_province_cp": bty3d_province_cp,
            "bty3d_province_cs": bty3d_province_cs,
            "bty3d_province_rho": bty3d_province_rho,
            "bty3d_province_alpha": bty3d_province_alpha,
            "bty3d_province_alpha_s": bty3d_province_alpha_s,
            "bty3d_province_grain_speed_ratio": bty3d_province_grain_speed_ratio,
            "bty3d_province_grain_density": bty3d_province_grain_density,
            "bty3d_province_grain_loss_parameter": bty3d_province_grain_loss_parameter,
            "surf_rho": surf_rho,
            "surf_c": surf_c,
            "surf_c_s": surf_c_s,
            "surf_alpha": surf_alpha,
            "surf_alpha_s": surf_alpha_s,
            "bot_rho": bot_rho,
            "bot_c": bot_c,
            "bot_c_s": bot_c_s,
            "bot_alpha": bot_alpha,
            "bot_alpha_s": bot_alpha_s,
            "bot_grain_speed_ratio": bot_grain_speed_ratio,
            "bot_grain_loss_parameter": bot_grain_loss_parameter,
            "ati_media_r": ati_media_r,
            "ati_geo_cp": ati_geo_cp,
            "ati_geo_cs": ati_geo_cs,
            "ati_geo_rho": ati_geo_rho,
            "ati_geo_alpha": ati_geo_alpha,
            "ati_geo_alpha_s": ati_geo_alpha_s,
            "bty_media_r": bty_media_r,
            "bty_geo_cp": bty_geo_cp,
            "bty_geo_cs": bty_geo_cs,
            "bty_geo_rho": bty_geo_rho,
            "bty_geo_alpha": bty_geo_alpha,
            "bty_geo_alpha_s": bty_geo_alpha_s,
            "surface_refl_angles": surface_refl_angles,
            "surface_refl_amp": surface_refl_amp,
            "surface_refl_phase": surface_refl_phase,
            "bottom_refl_angles": bottom_refl_angles,
            "bottom_refl_amp": bottom_refl_amp,
            "bottom_refl_phase": bottom_refl_phase,
        }

    def run_ray_tracing(self, include_phi: bool = False, semicoherent: bool = False, record_terminal_derivatives: bool = False,
                        max_retained_points=None):
        """Executes 3D ray tracing loop across the azimuth-elevation mesh."""
        self.ray_terminal_derivatives=[]
        self.ray_source_groups=[]
        if max_retained_points is not None:
            if isinstance(max_retained_points,(bool,np.bool_)) or not isinstance(max_retained_points,(int,np.integer)) or max_retained_points<1:
                raise ValueError("max_retained_points must be a positive integer")
        t = self._prepare_trace_inputs()
        ssp_type_int = t["ssp_type_int"]
        z_arr, c_arr, c_coeffs = t["z_arr"], t["c_arr"], t["c_coeffs"]
        ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c = t["ssp3d_x"], t["ssp3d_y"], t["ssp3d_z"], t["ssp3d_c"]
        ati3d_x, ati3d_y, ati3d_z, ati3d_curvilinear = t["ati3d_x"], t["ati3d_y"], t["ati3d_z"], t["ati3d_curvilinear"]
        bty3d_x, bty3d_y, bty3d_z, bty3d_curvilinear = t["bty3d_x"], t["bty3d_y"], t["bty3d_z"], t["bty3d_curvilinear"]
        bty3d_province_indices = t["bty3d_province_indices"]
        bty3d_province_cp, bty3d_province_cs = t["bty3d_province_cp"], t["bty3d_province_cs"]
        bty3d_province_rho = t["bty3d_province_rho"]
        bty3d_province_alpha, bty3d_province_alpha_s = t["bty3d_province_alpha"], t["bty3d_province_alpha_s"]
        bty3d_province_grain_speed_ratio = t["bty3d_province_grain_speed_ratio"]
        bty3d_province_grain_density = t["bty3d_province_grain_density"]
        bty3d_province_grain_loss_parameter = t["bty3d_province_grain_loss_parameter"]
        surf_rho, surf_c, surf_c_s = t["surf_rho"], t["surf_c"], t["surf_c_s"]
        surf_alpha, surf_alpha_s = t["surf_alpha"], t["surf_alpha_s"]
        bot_rho, bot_c, bot_c_s = t["bot_rho"], t["bot_c"], t["bot_c_s"]
        bot_alpha, bot_alpha_s = t["bot_alpha"], t["bot_alpha_s"]
        bot_grain_speed_ratio = t["bot_grain_speed_ratio"]
        bot_grain_loss_parameter = t["bot_grain_loss_parameter"]
        ati_media_r, ati_geo_cp, ati_geo_cs = t["ati_media_r"], t["ati_geo_cp"], t["ati_geo_cs"]
        ati_geo_rho, ati_geo_alpha, ati_geo_alpha_s = t["ati_geo_rho"], t["ati_geo_alpha"], t["ati_geo_alpha_s"]
        bty_media_r, bty_geo_cp, bty_geo_cs = t["bty_media_r"], t["bty_geo_cp"], t["bty_geo_cs"]
        bty_geo_rho, bty_geo_alpha, bty_geo_alpha_s = t["bty_geo_rho"], t["bty_geo_alpha"], t["bty_geo_alpha_s"]
        surface_refl_angles, surface_refl_amp, surface_refl_phase = (
            t["surface_refl_angles"], t["surface_refl_amp"], t["surface_refl_phase"]
        )
        bottom_refl_angles, bottom_refl_amp, bottom_refl_phase = (
            t["bottom_refl_angles"], t["bottom_refl_amp"], t["bottom_refl_phase"]
        )

        rays_3d = []
        retained_points=0
        elevation_amplitudes = source_beam_pattern_amplitudes(
            self.config.geometry.source.beam_pattern, self.elevations
        )
        source_x = self.config.geometry.source.x or [0.0]
        source_y = self.config.geometry.source.y or [0.0]
        max_steps = 100000
        ray_workspace = (
            np.empty(max_steps + 1, dtype=np.float64),
            np.empty(max_steps + 1, dtype=np.float64),
            np.empty(max_steps + 1, dtype=np.float64),
            np.empty(max_steps + 1, dtype=np.complex128),
            np.empty(max_steps + 1, dtype=np.complex128),
            np.empty(max_steps + 1, dtype=np.complex128),
            np.empty(max_steps + 1, dtype=np.complex128),
            np.empty(max_steps + 1, dtype=np.complex128),
            np.empty(max_steps + 1, dtype=np.float64),
            np.empty(max_steps + 1, dtype=np.complex128),
            np.empty(max_steps + 1, dtype=np.float64),
            np.empty(max_steps + 1, dtype=np.float64),
            np.empty(max_steps + 1, dtype=np.float64),
            np.empty(max_steps + 1, dtype=np.int64),
            np.empty(max_steps + 1, dtype=np.int64),
        )
        for z_src in self.config.geometry.source.depths:
            for x_src in source_x:
                for y_src in source_y:
                    group_start=len(rays_3d)
                    try:
                        limits=finite_domain_limits(float(x_src),float(y_src),self.box_x,self.box_y,self.box_z,
                            bty3d_x,bty3d_y,ati3d_x,ati3d_y,ssp3d_x,ssp3d_y,ssp_type_int==3)
                    except ValueError:
                        self.ray_source_groups=[];self.ray_terminal_derivatives=[]
                        raise
                    for azim in self.azimuths:
                        for elevation_index, elev in enumerate(self.elevations):
                            terminal=np.zeros((2,9),dtype=np.complex128) if record_terminal_derivatives else None
                            try:
                                (
                                    x_p, y_p, z_p,
                                    q11_p, q12_p, q21_p, q22_p,
                                    amp_p, phase_p, tau_p, kmah_p, c_p, phi_p,
                                    top_bounce_p, bottom_bounce_p,
                                    n_pts, n_top_bounces, n_bottom_bounces,
                                ) = trace_single_ray_3d(
                                    x_0=float(x_src), y_0=float(y_src), z_0=z_src,
                                    alpha_elev_deg=elev, alpha_azim_deg=azim,
                                    h=self.h,
                                    z_surface=self.z_surface,
                                    ati_x=ati3d_x, ati_y=ati3d_y, ati_z=ati3d_z,
                                    bty_x=bty3d_x, bty_y=bty3d_y, bty_z=bty3d_z, z_bottom_flat=self.z_bottom,
                                    ati_curvilinear=ati3d_curvilinear,
                                    bty_curvilinear=bty3d_curvilinear,
                                    bty_province_indices=bty3d_province_indices,
                                    bty_province_cp=bty3d_province_cp,
                                    bty_province_cs=bty3d_province_cs,
                                    bty_province_rho=bty3d_province_rho,
                                    bty_province_alpha=bty3d_province_alpha,
                                    bty_province_alpha_s=bty3d_province_alpha_s,
                                    bty_province_grain_speed_ratio=bty3d_province_grain_speed_ratio,
                                    bty_province_grain_density=bty3d_province_grain_density,
                                    bty_province_grain_loss_parameter=bty3d_province_grain_loss_parameter,
                                    surf_rho=surf_rho, surf_c=surf_c, surf_c_s=surf_c_s,
                                    surf_alpha=surf_alpha, surf_alpha_s=surf_alpha_s,
                                    bot_rho=bot_rho, bot_c=bot_c, bot_c_s=bot_c_s,
                                    bot_alpha=bot_alpha, bot_alpha_s=bot_alpha_s,
                                    bot_grain_speed_ratio=bot_grain_speed_ratio,
                                    bot_grain_loss_parameter=bot_grain_loss_parameter,
                                    ati_media_r=ati_media_r,
                                    ati_geo_cp=ati_geo_cp,
                                    ati_geo_cs=ati_geo_cs,
                                    ati_geo_rho=ati_geo_rho,
                                    ati_geo_alpha=ati_geo_alpha,
                                    ati_geo_alpha_s=ati_geo_alpha_s,
                                    bty_media_r=bty_media_r,
                                    bty_geo_cp=bty_geo_cp,
                                    bty_geo_cs=bty_geo_cs,
                                    bty_geo_rho=bty_geo_rho,
                                    bty_geo_alpha=bty_geo_alpha,
                                    bty_geo_alpha_s=bty_geo_alpha_s,
                                    surface_refl_angles=surface_refl_angles,
                                    surface_refl_amp=surface_refl_amp,
                                    surface_refl_phase=surface_refl_phase,
                                    bottom_refl_angles=bottom_refl_angles,
                                    bottom_refl_amp=bottom_refl_amp,
                                    bottom_refl_phase=bottom_refl_phase,
                                    r_max=self.r_max,
                                    box_x=self.box_x, box_y=self.box_y, box_z=self.box_z,
                                    ssp_type=ssp_type_int,
                                    z_arr=z_arr, c_arr=c_arr, c_coeffs=c_coeffs,
                                    ssp3d_x=ssp3d_x, ssp3d_y=ssp3d_y, ssp3d_z=ssp3d_z, ssp3d_c=ssp3d_c,
                                    water_z=self.water_z, water_c=self.water_c, water_coefficients=self.water_coefficients,
                                    terminal_derivatives=terminal,
                                    water_density=self.water_density,
                                    max_steps=max_steps,
                                    workspace=ray_workspace,
                                )
                            except FloatingPointError as error:
                                self.ray_source_groups=[];self.ray_terminal_derivatives=[]
                                message = (f"{error.args[0]} (source={float(x_src):g}/{float(y_src):g}/{z_src:g} m, "
                                           f"elevation={elev:g}, azimuth={azim:g} deg)")
                                raise FloatingPointError(message, *error.args[1:]) from error
                            except (ValueError,MemoryError):
                                self.ray_source_groups=[];self.ray_terminal_derivatives=[]
                                raise
                            if max_retained_points is not None and retained_points+int(n_pts)>max_retained_points:
                                self.ray_source_groups=[];self.ray_terminal_derivatives=[]
                                raise MemoryError("Native 3D ray retained-point budget exceeded; no truncated result returned")
                            retained_points+=int(n_pts)
                            determinant_limit = np.sqrt(np.finfo(np.float64).max / 2.0)
                            for matrix_component in (q11_p, q12_p, q21_p, q22_p):
                                values = matrix_component[:n_pts]
                                if not np.isfinite(values).all() or np.max(np.abs(values)) > determinant_limit:
                                    raise FloatingPointError(
                                        "Bellhop3D dynamic matrix diverged; inspect grazing rays at "
                                        "SSP gradient discontinuities and boundary events "
                                        f"(elevation={elev:g}, azimuth={azim:g})."
                                    )
                            if not self.has_water_loss:
                                tau_p = tau_p.real
                            if record_terminal_derivatives:
                                self.ray_terminal_derivatives.append(terminal[:,[0,1,3,2,4,5,6,7,8]].copy())
                            launch_amplitude = elevation_amplitudes[elevation_index]
                            if semicoherent:
                                c_source = c_p[0]
                                lloyd_factor = np.sqrt(2.0) * abs(
                                    np.sin(2.0 * np.pi * self.config.frequency / c_source * z_src * np.sin(np.radians(elev)))
                                )
                                launch_amplitude *= lloyd_factor
                            amp_p[:n_pts] *= launch_amplitude
                            if include_phi:
                                rays_3d.append((
                                    x_p[:n_pts].copy(), y_p[:n_pts].copy(), z_p[:n_pts].copy(),
                                    q11_p[:n_pts].copy(), q12_p[:n_pts].copy(), q21_p[:n_pts].copy(), q22_p[:n_pts].copy(),
                                    amp_p[:n_pts].copy(), phase_p[:n_pts].copy(), tau_p[:n_pts].copy(), kmah_p[:n_pts].copy(), c_p[:n_pts].copy(), phi_p[:n_pts].copy(),
                                    top_bounce_p[:n_pts].copy(), bottom_bounce_p[:n_pts].copy(),
                                    int(n_top_bounces), int(n_bottom_bounces), elev
                                ))
                            else:
                                rays_3d.append((
                                    x_p[:n_pts].copy(), y_p[:n_pts].copy(), z_p[:n_pts].copy(),
                                    q11_p[:n_pts].copy(), q12_p[:n_pts].copy(), q21_p[:n_pts].copy(), q22_p[:n_pts].copy(),
                                    amp_p[:n_pts].copy(), tau_p[:n_pts].copy(), kmah_p[:n_pts].copy(), c_p[:n_pts].copy(),
                                    int(n_top_bounces), int(n_bottom_bounces), elev
                                ))
                    self.ray_source_groups.append({"source_position_m":[float(x_src),float(y_src),float(z_src)],
                        "start":group_start,"count":len(rays_3d)-group_start,"domain_limits_m":limits.tolist(),
                        "elevations_deg":self.elevations.tolist(),"azimuths_deg":self.azimuths.tolist(),
                        "coordinate_frame":"global x/y/depth, depth positive down; box centered on source x/y"})
        return rays_3d

    @staticmethod
    def _reflection_arrays(table):
        if not table:
            empty = np.zeros(0, dtype=np.float64)
            return empty, empty, empty
        arr = np.array(table, dtype=np.float64)
        order = np.argsort(arr[:, 0])
        arr = arr[order]
        return arr[:, 0], arr[:, 1], arr[:, 2]

    def run_beam_tracing(self, semicoherent: bool = False):
        """Runs the 3D rays and packages them into Numba typed lists for fast Voxel Grid processing."""
        rays_3d = self.run_ray_tracing(include_phi=True, semicoherent=semicoherent, record_terminal_derivatives=True)

        from numba.typed import List
        rx = List()
        ry = List()
        rz = List()
        rq11 = List()
        rq12 = List()
        rq21 = List()
        rq22 = List()
        ramp = List()
        rtau = List()
        rkmah = List()
        rcpath = List()
        rphi = List()
        relev = List()
        rterminal=List()

        for (
            x, y, z, q11, q12, q21, q22, amp, _phase, tau, kmah, cpath, phi,
            _top_path, _bottom_path, _top_bounces, _bottom_bounces, elev,
        ) in rays_3d:
            rx.append(x)
            ry.append(y)
            rz.append(z)
            rq11.append(q11)
            # Raw ray tuples store each launch family's normal components in
            # a row: tilde=(q11,q12), hat=(q21,q22). Influence kernels use
            # normal-component rows and launch-family columns, as AT does.
            rq12.append(q21)
            rq21.append(q12)
            rq22.append(q22)
            ramp.append(amp)
            rtau.append(tau)
            rkmah.append(kmah)
            rcpath.append(cpath)
            rphi.append(phi)
            relev.append(elev)

        if not rays_3d:
            raise ValueError("Bellhop3D beam tracing requires a non-empty source/angle grid")
        for tail in self.ray_terminal_derivatives:rterminal.append(tail)
        c_src = float(rays_3d[0][11][0])
        num_azim = max(self.config.solver.num_azimuth_beams, 1)
        num_elev = max(self.config.solver.num_elevation_beams, 1)

        # Correct for N-1 intervals in linspace to match physical angular density
        div_azim = (num_azim - 1) if num_azim > 1 else 1
        div_elev = (num_elev - 1) if num_elev > 1 else 1

        d_azim = np.radians(abs(self.config.solver.azimuth_angles[1] - self.config.solver.azimuth_angles[0])) / div_azim
        d_elev = np.radians(abs(self.config.solver.elevation_angles[1] - self.config.solver.elevation_angles[0])) / div_elev

        if d_azim == 0: d_azim = 0.001 # Small default for single ray
        if d_elev == 0: d_elev = 0.001

        return {
            "rays_x": rx,
            "rays_y": ry,
            "rays_z": rz,
            "rays_q11": rq11,
            "rays_q12": rq12,
            "rays_q21": rq21,
            "rays_q22": rq22,
            "rays_amp": ramp,
            "rays_tau": rtau,
            "rays_kmah": rkmah,
            "rays_cpath": rcpath,
            "rays_phi": rphi,
            "rays_elev": relev,
            "freq": self.config.frequency,
            "c_src": c_src,
            "d_azim": d_azim,
            "d_elev": d_elev,
            "dynamic_matrix_layout": "normal-component rows, launch-family columns; raw ray tuples retain family rows",
            "rays_terminal_derivatives":rterminal,
            "finite_domain_policy":"modified-midpoint root; no minimum-step escape; differential terminal projection",
        }

    def compute_receiver_grid_pressure(
        self,
        theta_grid_deg: np.ndarray,
        r_grid: np.ndarray,
        z_grid: np.ndarray,
        *,
        incoherent: bool = False,
        semicoherent: bool = False,
        parallel: bool = True,
        num_threads: int | None = None,
    ) -> np.ndarray:
        """Compute polar receiver-grid pressure/intensity via fused multi-core Bellhop3D.

        Runs ray tracing and Gaussian beam accumulation in a single cross-platform
        Numba ``prange`` kernel (macOS / Windows / Linux, full FP64) with
        thread-private ray workspaces and deterministic chunk reduction.
        """
        import numba
        from pyacoustics.solvers.bellhop3d.parallel import (
            trace_and_accumulate_receiver_grid_3d_parallel,
        )

        t = self._prepare_trace_inputs()
        theta_arr = np.ascontiguousarray(theta_grid_deg, dtype=np.float64)
        r_arr = np.ascontiguousarray(r_grid, dtype=np.float64)
        z_arr_rx = np.ascontiguousarray(z_grid, dtype=np.float64)

        elevation_amplitudes = np.ascontiguousarray(
            source_beam_pattern_amplitudes(
                self.config.geometry.source.beam_pattern, self.elevations
            ),
            dtype=np.float64,
        )
        azimuths = np.ascontiguousarray(self.azimuths, dtype=np.float64)
        elevations = np.ascontiguousarray(self.elevations, dtype=np.float64)
        if len(azimuths) == 0 or len(elevations) == 0:
            raise ValueError("Bellhop3D beam tracing requires a non-empty source/angle grid")

        source_depths = list(self.config.geometry.source.depths)
        source_x_list = list(self.config.geometry.source.x or [0.0])
        source_y_list = list(self.config.geometry.source.y or [0.0])
        if len(source_depths) != 1 or len(source_x_list) != 1 or len(source_y_list) != 1:
            raise ValueError(
                "compute_receiver_grid_pressure expects a single-source Bellhop3D configuration"
            )
        x_src = float(source_x_list[0])
        y_src = float(source_y_list[0])
        z_src = float(source_depths[0])

        limits = finite_domain_limits(
            x_src, y_src, self.box_x, self.box_y, self.box_z,
            t["bty3d_x"], t["bty3d_y"], t["ati3d_x"], t["ati3d_y"],
            t["ssp3d_x"], t["ssp3d_y"], t["ssp_type_int"] == 3,
        )
        if (
            x_src < limits[0, 0] or x_src > limits[0, 1]
            or y_src < limits[1, 0] or y_src > limits[1, 1]
            or z_src < limits[2, 0] or z_src > limits[2, 1]
        ):
            raise ValueError("Bellhop3D source is outside finite support")

        num_azim = max(self.config.solver.num_azimuth_beams, 1)
        num_elev = max(self.config.solver.num_elevation_beams, 1)
        div_azim = (num_azim - 1) if num_azim > 1 else 1
        div_elev = (num_elev - 1) if num_elev > 1 else 1
        d_azim = np.radians(abs(self.config.solver.azimuth_angles[1] - self.config.solver.azimuth_angles[0])) / div_azim
        d_elev = np.radians(abs(self.config.solver.elevation_angles[1] - self.config.solver.elevation_angles[0])) / div_elev
        if d_azim == 0.0:
            d_azim = 0.001
        if d_elev == 0.0:
            d_elev = 0.001

        prev_threads = numba.get_num_threads()
        if num_threads is not None:
            if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 1:
                raise ValueError("num_threads must be a positive integer")
            target_threads = min(num_threads, numba.config.NUMBA_NUM_THREADS)
            numba.set_num_threads(target_threads)
        else:
            target_threads = prev_threads

        n_chunks = target_threads if parallel else 1
        try:
            p_field, err_ray_idx = trace_and_accumulate_receiver_grid_3d_parallel(
                x_src, y_src, z_src,
                azimuths, elevations, elevation_amplitudes,
                float(self.h),
                float(self.z_surface),
                t["ati3d_x"], t["ati3d_y"], t["ati3d_z"],
                t["bty3d_x"], t["bty3d_y"], t["bty3d_z"], float(self.z_bottom),
                bool(t["ati3d_curvilinear"]), bool(t["bty3d_curvilinear"]),
                t["bty3d_province_indices"],
                t["bty3d_province_cp"], t["bty3d_province_cs"], t["bty3d_province_rho"],
                t["bty3d_province_alpha"], t["bty3d_province_alpha_s"],
                t["bty3d_province_grain_speed_ratio"],
                t["bty3d_province_grain_density"],
                t["bty3d_province_grain_loss_parameter"],
                float(t["surf_rho"]), float(t["surf_c"]), float(t["surf_c_s"]),
                float(t["surf_alpha"]), float(t["surf_alpha_s"]),
                float(t["bot_rho"]), float(t["bot_c"]), float(t["bot_c_s"]),
                float(t["bot_alpha"]), float(t["bot_alpha_s"]),
                float(t["bot_grain_speed_ratio"]), float(t["bot_grain_loss_parameter"]),
                t["ati_media_r"], t["ati_geo_cp"], t["ati_geo_cs"],
                t["ati_geo_rho"], t["ati_geo_alpha"], t["ati_geo_alpha_s"],
                t["bty_media_r"], t["bty_geo_cp"], t["bty_geo_cs"],
                t["bty_geo_rho"], t["bty_geo_alpha"], t["bty_geo_alpha_s"],
                t["surface_refl_angles"], t["surface_refl_amp"], t["surface_refl_phase"],
                t["bottom_refl_angles"], t["bottom_refl_amp"], t["bottom_refl_phase"],
                float(self.r_max),
                float(self.box_x), float(self.box_y), float(self.box_z),
                int(t["ssp_type_int"]),
                t["z_arr"], t["c_arr"], t["c_coeffs"],
                t["ssp3d_x"], t["ssp3d_y"], t["ssp3d_z"], t["ssp3d_c"],
                theta_arr, r_arr, z_arr_rx,
                float(self.config.frequency),
                float(d_azim), float(d_elev),
                bool(incoherent), bool(semicoherent),
                float(self.water_density),
                100000,
                int(n_chunks),
                self.water_z if self.has_water_loss else None,
                self.water_c if self.has_water_loss else None,
                self.water_coefficients if self.has_water_loss else None,
            )
        finally:
            if num_threads is not None:
                numba.set_num_threads(prev_threads)

        failed = err_ray_idx[err_ray_idx >= 0]
        if failed.size > 0:
            bad_idx = int(failed[0])
            n_elev_len = len(elevations)
            azim = float(azimuths[bad_idx // n_elev_len])
            elev = float(elevations[bad_idx % n_elev_len])
            raise FloatingPointError(
                "Bellhop3D dynamic matrix diverged; inspect grazing rays at "
                "SSP gradient discontinuities and boundary events "
                f"(elevation={elev:g}, azimuth={azim:g})."
            )

        return p_field
