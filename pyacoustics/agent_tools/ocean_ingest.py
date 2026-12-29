"""Agent tool for ingesting real ocean CTD/NetCDF profiles and bathymetry into validated scenes."""

from __future__ import annotations

from typing import Any

import numpy as np

from pyacoustics.agent_tools.contracts import ToolResult, classify_exception
from pyacoustics.agent_tools.scene import validate_scene
from pyacoustics.ocean_data import (
    load_bathymetry_netcdf,
    load_ctd_csv,
    load_ocean_netcdf_profile,
    profile_from_ctd_table,
)


def build_scene_from_ocean_data(
    *,
    ctd_table: list[dict[str, Any]] | None = None,
    ctd_csv_path: str | None = None,
    ocean_nc_path: str | None = None,
    bathymetry_nc_path: str | None = None,
    lat_deg: float | None = None,
    lon_deg: float | None = None,
    lat_bounds: list[float] | tuple[float, float] | None = None,
    lon_bounds: list[float] | tuple[float, float] | None = None,
    formula: str = "mackenzie",
    frequency_hz: float = 100.0,
    water_depth_m: float | None = None,
    bottom_c_p_mps: float = 1800.0,
    bottom_density_g_cm3: float = 1.8,
    bottom_attenuation_p_db_per_lambda: float = 0.5,
    source_depths_m: list[float] | None = None,
    receiver_depths_m: list[float] | None = None,
    range_min_m: float = 500.0,
    range_max_m: float = 10000.0,
    range_step_m: float = 250.0,
    name: str = "real_ocean_scene",
) -> ToolResult:
    """Ingest CTD/NetCDF ocean data and optional bathymetry into a validated scene spec."""
    try:
        sources = sum(x is not None for x in (ctd_table, ctd_csv_path, ocean_nc_path))
        if sources != 1:
            raise ValueError("Provide exactly one of 'ctd_table', 'ctd_csv_path', or 'ocean_nc_path'")

        if ctd_table is not None:
            profile = profile_from_ctd_table(
                ctd_table,
                formula=formula,
                latitude_deg=float(lat_deg) if lat_deg is not None else 30.0,
                longitude_deg=float(lon_deg) if lon_deg is not None else None,
            )
        elif ctd_csv_path is not None:
            profile = load_ctd_csv(
                ctd_csv_path,
                formula=formula,
                latitude_deg=float(lat_deg) if lat_deg is not None else 30.0,
            )
        else:
            assert ocean_nc_path is not None
            profile = load_ocean_netcdf_profile(
                ocean_nc_path,
                lat_deg=lat_deg,
                lon_deg=lon_deg,
                formula=formula,
            )

        bathy_meta: dict[str, Any] | None = None
        if bathymetry_nc_path is not None:
            _, bathy_meta = load_bathymetry_netcdf(
                bathymetry_nc_path,
                lat_bounds=lat_bounds,
                lon_bounds=lon_bounds,
                origin_lat_deg=lat_deg,
                origin_lon_deg=lon_deg,
            )

        eff_depth = (
            float(water_depth_m)
            if water_depth_m is not None
            else (
                float(bathy_meta["depth_median_m"])
                if bathy_meta is not None
                else float(profile.depths_m[-1])
            )
        )

        # Clip or extend SSP to match effective water depth [0, eff_depth]
        z_prof = profile.depths_m
        c_prof = profile.sound_speeds_mps
        keep = z_prof < eff_depth
        z_clipped = z_prof[keep]
        c_clipped = c_prof[keep]
        c_at_bottom = float(np.interp(eff_depth, z_prof, c_prof))
        z_final = np.concatenate([z_clipped, [eff_depth]])
        c_final = np.concatenate([c_clipped, [c_at_bottom]])

        src_depths = source_depths_m if source_depths_m is not None else [min(50.0, 0.25 * eff_depth)]
        rx_depths = (
            receiver_depths_m
            if receiver_depths_m is not None
            else [0.25 * eff_depth, 0.5 * eff_depth, 0.75 * eff_depth]
        )

        scene_spec: dict[str, Any] = {
            "name": name,
            "frequency_hz": float(frequency_hz),
            "water_depth_m": eff_depth,
            "ssp": [[float(z), float(c)] for z, c in zip(z_final, c_final)],
            "ssp_type": "c-linear",
            "bottom_type": "acousto-elastic",
            "bottom_c_p_mps": float(bottom_c_p_mps),
            "bottom_density_g_cm3": float(bottom_density_g_cm3),
            "bottom_attenuation_p_db_per_lambda": float(bottom_attenuation_p_db_per_lambda),
            "source_depths_m": [float(d) for d in src_depths],
            "receiver_depths_m": [float(d) for d in rx_depths],
            "range_min_m": float(range_min_m),
            "range_max_m": float(range_max_m),
            "range_step_m": float(range_step_m),
        }

        val = validate_scene(scene_spec)
        return ToolResult(
            ok=val.ok,
            tool="build_scene_from_ocean_data",
            data={
                "scene": scene_spec,
                "validation": val.data,
                "ocean_profile": {
                    "formula": profile.formula,
                    "num_ssp_points": int(z_final.size),
                    "depth_span_m": [float(z_final[0]), float(z_final[-1])],
                    "sound_speed_range_mps": [float(np.min(c_final)), float(np.max(c_final))],
                    "latitude_deg": profile.latitude_deg,
                    "longitude_deg": profile.longitude_deg,
                    "source_path": profile.source_path,
                },
                "bathymetry": bathy_meta,
            },
            warnings=val.warnings,
            error=val.error,
        )
    except Exception as exc:
        return ToolResult(ok=False, tool="build_scene_from_ocean_data", error=classify_exception(exc))
