"""Unit tests for real ocean data ingestion (Mackenzie/UNESCO, CSV/NetCDF, bathymetry, MCP)."""

from __future__ import annotations

import numpy as np
from scipy.io import netcdf_file

from pyacoustics.agent_tools import build_scene_from_ocean_data, run_forward
from pyacoustics.mcp import TOOL_DEFINITIONS, dispatch_tool
from pyacoustics.ocean_data import (
    load_bathymetry_netcdf,
    load_ctd_csv,
    load_ocean_netcdf_profile,
    mackenzie_sound_speed,
    unesco_sound_speed,
)


def test_mackenzie_and_unesco_sound_speed_match_textbook_values():
    # T=10 C, S=35 PSU, z=0 m -> ~1489.8 m/s
    c_mack_0 = float(mackenzie_sound_speed(10.0, 35.0, 0.0))
    c_unesco_0 = float(unesco_sound_speed(10.0, 35.0, 0.0, latitude_deg=30.0))
    assert abs(c_mack_0 - 1489.8) < 0.2
    assert abs(c_mack_0 - c_unesco_0) < 0.2

    # T=20 C, S=35 PSU, z=1000 m -> ~1538.1 m/s
    c_mack_1k = float(mackenzie_sound_speed(20.0, 35.0, 1000.0))
    c_unesco_1k = float(unesco_sound_speed(20.0, 35.0, 1000.0, latitude_deg=30.0))
    assert abs(c_mack_1k - 1538.1) < 0.4
    assert abs(c_mack_1k - c_unesco_1k) < 0.5


def test_ctd_csv_ingestion_and_end_to_end_forward_run(tmp_path):
    csv_path = tmp_path / "ctd_cast.csv"
    csv_path.write_text(
        "depth_m,temperature_c,salinity_psu\n"
        "5,22.0,34.5\n"
        "50,18.0,34.7\n"
        "100,14.0,34.8\n"
        "200,11.0,34.9\n",
        encoding="utf-8",
    )
    prof = load_ctd_csv(csv_path, formula="mackenzie")
    assert prof.depths_m[0] == 0.0  # auto-anchored at surface
    assert prof.depths_m[-1] == 200.0
    assert np.all(prof.sound_speeds_mps > 1450.0)

    built = build_scene_from_ocean_data(
        ctd_csv_path=str(csv_path),
        frequency_hz=100.0,
        range_min_m=1000.0,
        range_max_m=4000.0,
        range_step_m=1000.0,
    )
    assert built.ok is True
    assert built.data["validation"]["valid"] is True

    # Feed directly into run_forward
    fwd = run_forward(built.data["scene"], model="gama", controls={"cutoff_db": 60.0})
    assert fwd.ok is True
    assert fwd.data["features"]["tl_features"]["finite_fraction"] == 1.0


def test_netcdf_ocean_profile_and_gebco_bathymetry_slicing_via_mcp(tmp_path):
    ocean_nc = tmp_path / "woa_sample.nc"
    with netcdf_file(str(ocean_nc), "w") as ds:
        ds.createDimension("depth", 4)
        ds.createDimension("lat", 2)
        ds.createDimension("lon", 2)
        z = ds.createVariable("depth", "d", ("depth",))
        lat = ds.createVariable("lat", "d", ("lat",))
        lon = ds.createVariable("lon", "d", ("lon",))
        temp = ds.createVariable("temperature", "d", ("depth", "lat", "lon"))
        sal = ds.createVariable("salinity", "d", ("depth", "lat", "lon"))
        z[:] = [0.0, 50.0, 150.0, 300.0]
        lat[:] = [20.0, 21.0]
        lon[:] = [115.0, 116.0]
        temp[:] = np.array([24.0, 20.0, 15.0, 12.0])[:, None, None] * np.ones((1, 2, 2))
        sal[:] = np.full((4, 2, 2), 34.5)

    bathy_nc = tmp_path / "gebco_sample.nc"
    with netcdf_file(str(bathy_nc), "w") as ds:
        ds.createDimension("lat", 3)
        ds.createDimension("lon", 3)
        lat = ds.createVariable("lat", "d", ("lat",))
        lon = ds.createVariable("lon", "d", ("lon",))
        elev = ds.createVariable("elevation", "d", ("lat", "lon"))
        lat[:] = [19.5, 20.0, 20.5]
        lon[:] = [114.5, 115.0, 115.5]
        # Negative elevation (GEBCO convention) -> positive water depth 180..220 m
        elev[:] = [[-180.0, -200.0, -220.0], [-190.0, -200.0, -210.0], [-200.0, -210.0, -220.0]]

    prof = load_ocean_netcdf_profile(ocean_nc, lat_deg=20.0, lon_deg=115.0, formula="unesco")
    assert prof.formula == "unesco"
    assert prof.depths_m.size == 4

    bathy_model, meta = load_bathymetry_netcdf(
        bathy_nc,
        lat_bounds=(19.5, 20.5),
        lon_bounds=(114.5, 115.5),
    )
    assert meta["converted_from_negative_elevation"] is True
    assert meta["depth_median_m"] == 200.0
    assert len(bathy_model.x) == 3 and len(bathy_model.y) == 3

    tool_names = {t["name"] for t in TOOL_DEFINITIONS}
    assert "build_scene_from_ocean_data" in tool_names

    mcp_res = dispatch_tool(
        "build_scene_from_ocean_data",
        {
            "ocean_nc_path": str(ocean_nc),
            "bathymetry_nc_path": str(bathy_nc),
            "lat_deg": 20.0,
            "lon_deg": 115.0,
            "frequency_hz": 100.0,
        },
    )
    assert mcp_res.ok is True
    assert mcp_res.data["scene"]["water_depth_m"] == 200.0
    assert mcp_res.data["bathymetry"]["depth_median_m"] == 200.0
