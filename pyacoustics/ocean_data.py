"""Real ocean environmental data ingestion: CTD/NetCDF T-S-z to SSP and bathymetry slicing.

Zero new hard dependencies: supports CSV/TSV/JSON and classic NetCDF3 out of
the box via ``scipy.io.netcdf_file``, and automatically uses optional
``netCDF4`` or ``xarray`` when installed for NetCDF4/HDF5 ocean grids
(WOA, HYCOM, Argo, GEBCO, ETOPO).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from pyacoustics.schema import Bathymetry3DModel


@dataclass(frozen=True)
class OceanProfile:
    """Validated 1D ocean sound-speed profile derived from CTD or NetCDF data."""

    depths_m: np.ndarray
    sound_speeds_mps: np.ndarray
    temperatures_c: np.ndarray | None = None
    salinities_psu: np.ndarray | None = None
    formula: str = "direct"
    latitude_deg: float | None = None
    longitude_deg: float | None = None
    source_path: str | None = None


def mackenzie_sound_speed(
    temperature_c: np.ndarray | float,
    salinity_psu: np.ndarray | float,
    depth_m: np.ndarray | float,
) -> np.ndarray:
    """Mackenzie (1981) nine-term seawater sound-speed equation (m/s).

    Valid for -2 <= T <= 30 C, 25 <= S <= 40 PSU, 0 <= D <= 8000 m.
    """
    t = np.asarray(temperature_c, dtype=np.float64)
    s = np.asarray(salinity_psu, dtype=np.float64)
    d = np.asarray(depth_m, dtype=np.float64)
    c = (
        1448.96
        + 4.591 * t
        - 5.304e-2 * t ** 2
        + 2.374e-4 * t ** 3
        + 1.340 * (s - 35.0)
        + 1.630e-2 * d
        + 1.675e-7 * d ** 2
        - 1.025e-2 * t * (s - 35.0)
        - 7.139e-13 * t * d ** 3
    )
    return np.asarray(c, dtype=np.float64)


def depth_to_pressure_dbar(
    depth_m: np.ndarray | float,
    latitude_deg: float = 30.0,
) -> np.ndarray:
    """Approximate hydrostatic sea pressure in decibars from depth (m) and latitude."""
    z = np.asarray(depth_m, dtype=np.float64)
    sin_lat = math.sin(math.radians(float(latitude_deg)))
    x = sin_lat * sin_lat
    g0 = 9.780318 * (1.0 + (5.2788e-3 + 2.36e-5 * x) * x)
    # Approximate inversion of Saunders & Fofonoff (1976) / UNESCO 1983
    return np.asarray(z * (g0 / 9.72659) * (1.0 + 2.25e-6 * z), dtype=np.float64)


def unesco_sound_speed(
    temperature_c: np.ndarray | float,
    salinity_psu: np.ndarray | float,
    depth_m: np.ndarray | float,
    *,
    latitude_deg: float = 30.0,
) -> np.ndarray:
    """UNESCO 1983 / Chen & Millero (1977) seawater sound-speed equation (m/s)."""
    t = np.asarray(temperature_c, dtype=np.float64)
    s = np.asarray(salinity_psu, dtype=np.float64)
    p = depth_to_pressure_dbar(depth_m, latitude_deg=latitude_deg) / 10.0  # bar

    c00, c01, c02, c03, c04, c05 = 1402.388, 5.03830, -5.81090e-2, 3.3432e-4, -1.47797e-6, 3.1419e-9
    c10, c11, c12, c13 = 0.153563, 6.8999e-4, -8.1829e-6, 1.3632e-7
    c14 = -6.1260e-10
    c20, c21, c22, c23, c24 = 3.1260e-5, -1.7111e-6, 2.5986e-8, -2.5353e-10, 1.0415e-12
    c30, c31, c32 = -9.7729e-9, 3.8513e-10, -2.3654e-12

    cw = (
        (c00 + c01 * t + c02 * t ** 2 + c03 * t ** 3 + c04 * t ** 4 + c05 * t ** 5)
        + (c10 + c11 * t + c12 * t ** 2 + c13 * t ** 3 + c14 * t ** 4) * p
        + (c20 + c21 * t + c22 * t ** 2 + c23 * t ** 3 + c24 * t ** 4) * p ** 2
        + (c30 + c31 * t + c32 * t ** 2) * p ** 3
    )

    a00, a01, a02, a03, a04 = 1.389, -1.262e-2, 7.166e-5, 2.008e-6, -3.21e-8
    a10, a11, a12, a13, a14 = 9.4742e-5, -1.2583e-5, -6.4928e-8, 1.0515e-8, -2.0142e-10
    a20, a21, a22, a23 = -3.9064e-7, 9.1061e-9, -1.6009e-10, 7.994e-12
    a30, a31, a32 = 1.100e-10, 6.651e-12, -3.391e-13

    a = (
        (a00 + a01 * t + a02 * t ** 2 + a03 * t ** 3 + a04 * t ** 4)
        + (a10 + a11 * t + a12 * t ** 2 + a13 * t ** 3 + a14 * t ** 4) * p
        + (a20 + a21 * t + a22 * t ** 2 + a23 * t ** 3) * p ** 2
        + (a30 + a31 * t + a32 * t ** 2) * p ** 3
    )

    b00, b01 = -1.922e-2, -4.42e-5
    b10, b11 = 7.3637e-5, 1.7950e-7
    b = (b00 + b01 * t) + (b10 + b11 * t) * p

    d00, d10 = 1.727e-3, -7.9836e-6
    d = d00 + d10 * p

    return np.asarray(cw + a * s + b * np.power(np.maximum(s, 0.0), 1.5) + d * s ** 2, dtype=np.float64)


def compute_sound_speed(
    temperature_c: np.ndarray | float,
    salinity_psu: np.ndarray | float,
    depth_m: np.ndarray | float,
    *,
    formula: str = "mackenzie",
    latitude_deg: float = 30.0,
) -> np.ndarray:
    """Compute seawater sound speed (m/s) using Mackenzie (1981) or UNESCO (1983)."""
    key = str(formula).strip().lower()
    if key == "mackenzie":
        return mackenzie_sound_speed(temperature_c, salinity_psu, depth_m)
    if key in {"unesco", "chen-millero", "chen_millero"}:
        return unesco_sound_speed(temperature_c, salinity_psu, depth_m, latitude_deg=latitude_deg)
    raise ValueError(f"Unsupported sound-speed formula '{formula}'; expected 'mackenzie' or 'unesco'")


def _clean_profile_arrays(
    depths: np.ndarray,
    speeds: np.ndarray,
    temps: np.ndarray | None = None,
    sals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    mask = np.isfinite(depths) & np.isfinite(speeds) & (depths >= 0.0) & (speeds > 0.0)
    if not np.any(mask):
        raise ValueError("Ocean profile contains no valid positive finite depth/sound-speed samples")
    z = depths[mask]
    c = speeds[mask]
    t = temps[mask] if temps is not None else None
    s = sals[mask] if sals is not None else None

    order = np.argsort(z)
    z = z[order]
    c = c[order]
    if t is not None:
        t = t[order]
    if s is not None:
        s = s[order]

    # Deduplicate identical depths by keeping first occurrence
    unique_z, unique_idx = np.unique(z, return_index=True)
    z = unique_z
    c = c[unique_idx]
    if t is not None:
        t = t[unique_idx]
    if s is not None:
        s = s[unique_idx]

    # Anchor at z=0 m if shallowest sample is below surface
    if z[0] > 0.0:
        z = np.concatenate([[0.0], z])
        c = np.concatenate([[c[0]], c])
        if t is not None:
            t = np.concatenate([[t[0]], t])
        if s is not None:
            s = np.concatenate([[s[0]], s])

    return z, c, t, s


def profile_from_ctd_table(
    rows: list[dict[str, Any]],
    *,
    formula: str = "mackenzie",
    latitude_deg: float = 30.0,
    longitude_deg: float | None = None,
    source_path: str | None = None,
) -> OceanProfile:
    """Build an OceanProfile from a list of CTD/SSP row dictionaries."""
    if not rows:
        raise ValueError("CTD table must contain at least one row")

    def _pick(row: dict[str, Any], candidates: tuple[str, ...]) -> float | None:
        lower_map = {str(k).strip().lower(): v for k, v in row.items()}
        for name in candidates:
            if name in lower_map and lower_map[name] not in (None, ""):
                return float(lower_map[name])
        return None

    depths = []
    speeds = []
    temps = []
    sals = []
    has_direct_c = True
    has_ts = True
    for row in rows:
        z_v = _pick(row, ("depth_m", "depth", "z", "z_m"))
        if z_v is None:
            raise ValueError("Each CTD row must include a depth column (depth_m / depth / z)")
        depths.append(z_v)
        c_v = _pick(row, ("sound_speed_mps", "sound_speed", "c", "c_mps", "ssp"))
        t_v = _pick(row, ("temperature_c", "temperature", "temp", "t"))
        s_v = _pick(row, ("salinity_psu", "salinity", "sal", "s"))
        if c_v is None:
            has_direct_c = False
        else:
            speeds.append(c_v)
        if t_v is None or s_v is None:
            has_ts = False
        else:
            temps.append(t_v)
            sals.append(s_v)

    z_arr = np.asarray(depths, dtype=np.float64)
    if has_direct_c:
        c_arr = np.asarray(speeds, dtype=np.float64)
        t_arr = np.asarray(temps, dtype=np.float64) if has_ts else None
        s_arr = np.asarray(sals, dtype=np.float64) if has_ts else None
        used_formula = "direct"
    elif has_ts:
        t_arr = np.asarray(temps, dtype=np.float64)
        s_arr = np.asarray(sals, dtype=np.float64)
        c_arr = compute_sound_speed(t_arr, s_arr, z_arr, formula=formula, latitude_deg=latitude_deg)
        used_formula = formula
    else:
        raise ValueError("CTD rows must provide either sound_speed_mps or both temperature_c and salinity_psu")

    z_c, c_c, t_c, s_c = _clean_profile_arrays(z_arr, c_arr, t_arr, s_arr)
    return OceanProfile(
        depths_m=z_c,
        sound_speeds_mps=c_c,
        temperatures_c=t_c,
        salinities_psu=s_c,
        formula=used_formula,
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
        source_path=source_path,
    )


def load_ctd_csv(
    path: str | Path,
    *,
    formula: str = "mackenzie",
    latitude_deg: float = 30.0,
) -> OceanProfile:
    """Load a CTD or direct SSP profile from a CSV/TSV file."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    dialect = csv.Sniffer().sniff(text[:2048], delimiters=",\t;") if len(text) > 10 else csv.excel
    reader = csv.DictReader(text.splitlines(), dialect=dialect)
    rows = [dict(row) for row in reader]
    return profile_from_ctd_table(
        rows,
        formula=formula,
        latitude_deg=latitude_deg,
        source_path=str(file_path),
    )


def _open_netcdf_variables(path: Path) -> dict[str, np.ndarray]:
    """Read NetCDF variables using optional netCDF4/xarray or built-in scipy.io.netcdf_file."""
    try:
        import netCDF4  # type: ignore

        with netCDF4.Dataset(str(path), "r") as ds:
            return {name: np.asarray(var[:], dtype=np.float64) for name, var in ds.variables.items()}
    except ImportError:
        pass

    from scipy.io import netcdf_file

    with netcdf_file(str(path), "r", mmap=False) as ds:
        return {name: np.asarray(var[:], dtype=np.float64) for name, var in ds.variables.items()}


def _find_var(variables: dict[str, np.ndarray], candidates: tuple[str, ...]) -> np.ndarray | None:
    lower_map = {k.lower(): v for k, v in variables.items()}
    for name in candidates:
        if name in lower_map:
            return lower_map[name]
    return None


def load_ocean_netcdf_profile(
    path: str | Path,
    *,
    lat_deg: float | None = None,
    lon_deg: float | None = None,
    formula: str = "mackenzie",
) -> OceanProfile:
    """Extract a 1D CTD/SSP profile from a WOA/HYCOM/Argo-style NetCDF file."""
    file_path = Path(path)
    variables = _open_netcdf_variables(file_path)

    z_var = _find_var(variables, ("depth", "depth_m", "z", "lev", "level"))
    if z_var is None:
        raise ValueError(f"NetCDF file {file_path} has no recognized depth variable")
    z_1d = np.asarray(z_var, dtype=np.float64).ravel()

    lat_var = _find_var(variables, ("lat", "latitude", "y"))
    lon_var = _find_var(variables, ("lon", "longitude", "x"))

    def _slice_column(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float64)
        while a.ndim > 3:
            a = a[0]
        if a.ndim == 1:
            return a
        if a.ndim == 3 and lat_var is not None and lon_var is not None:
            lats = np.asarray(lat_var, dtype=np.float64).ravel()
            lons = np.asarray(lon_var, dtype=np.float64).ravel()
            ilat = int(np.argmin(np.abs(lats - (lat_deg if lat_deg is not None else float(np.median(lats))))))
            ilon = int(np.argmin(np.abs(lons - (lon_deg if lon_deg is not None else float(np.median(lons))))))
            return a[:, ilat, ilon]
        return a.reshape(z_1d.size, -1)[:, 0]

    c_var = _find_var(variables, ("sound_speed", "c", "ssp"))
    t_var = _find_var(variables, ("temperature", "temp", "t", "t_an", "water_temp"))
    s_var = _find_var(variables, ("salinity", "sal", "s", "s_an"))

    eff_lat = float(lat_deg) if lat_deg is not None else (float(np.median(lat_var)) if lat_var is not None else 30.0)
    eff_lon = float(lon_deg) if lon_deg is not None else (float(np.median(lon_var)) if lon_var is not None else None)

    if c_var is not None:
        c_1d = _slice_column(c_var)
        t_1d = _slice_column(t_var) if t_var is not None else None
        s_1d = _slice_column(s_var) if s_var is not None else None
        used_formula = "direct"
    elif t_var is not None and s_var is not None:
        t_1d = _slice_column(t_var)
        s_1d = _slice_column(s_var)
        c_1d = compute_sound_speed(t_1d, s_1d, z_1d, formula=formula, latitude_deg=eff_lat)
        used_formula = formula
    else:
        raise ValueError(f"NetCDF file {file_path} must contain sound_speed or both temperature and salinity")

    z_c, c_c, t_c, s_c = _clean_profile_arrays(z_1d, c_1d, t_1d, s_1d)
    return OceanProfile(
        depths_m=z_c,
        sound_speeds_mps=c_c,
        temperatures_c=t_c,
        salinities_psu=s_c,
        formula=used_formula,
        latitude_deg=eff_lat,
        longitude_deg=eff_lon,
        source_path=str(file_path),
    )


def load_bathymetry_netcdf(
    path: str | Path,
    *,
    lat_bounds: tuple[float, float] | list[float] | None = None,
    lon_bounds: tuple[float, float] | list[float] | None = None,
    origin_lat_deg: float | None = None,
    origin_lon_deg: float | None = None,
    positive_down: bool | None = None,
) -> tuple[Bathymetry3DModel, dict[str, Any]]:
    """Slice a GEBCO/ETOPO-style NetCDF bathymetry grid into local metric Bathymetry3DModel."""
    file_path = Path(path)
    variables = _open_netcdf_variables(file_path)

    lat_var = _find_var(variables, ("lat", "latitude", "y"))
    lon_var = _find_var(variables, ("lon", "longitude", "x"))
    z_var = _find_var(variables, ("elevation", "depth", "bathymetry", "z", "bathy"))
    if lat_var is None or lon_var is None or z_var is None:
        raise ValueError(f"Bathymetry NetCDF {file_path} must contain lat, lon, and elevation/depth variables")

    lats = np.asarray(lat_var, dtype=np.float64).ravel()
    lons = np.asarray(lon_var, dtype=np.float64).ravel()
    z_grid = np.asarray(z_var, dtype=np.float64)
    if z_grid.shape != (lats.size, lons.size):
        if z_grid.shape == (lons.size, lats.size):
            z_grid = z_grid.T
        else:
            raise ValueError(f"Bathymetry grid shape {z_grid.shape} does not match (lat={lats.size}, lon={lons.size})")

    lat_mask = np.ones(lats.size, dtype=bool)
    lon_mask = np.ones(lons.size, dtype=bool)
    if lat_bounds is not None:
        lat_mask = (lats >= float(lat_bounds[0])) & (lats <= float(lat_bounds[1]))
    if lon_bounds is not None:
        lon_mask = (lons >= float(lon_bounds[0])) & (lons <= float(lon_bounds[1]))

    lats_s = lats[lat_mask]
    lons_s = lons[lon_mask]
    z_s = z_grid[np.ix_(lat_mask, lon_mask)]
    if lats_s.size < 2 or lons_s.size < 2:
        raise ValueError("Bathymetry lat/lon slice must contain at least a 2x2 grid")

    # Auto-detect GEBCO elevation convention (negative below sea level -> positive water depth)
    if positive_down is None:
        is_elevation = float(np.nanmedian(z_s)) < 0.0
    else:
        is_elevation = not positive_down
    depths_m = -z_s if is_elevation else z_s
    depths_m = np.maximum(depths_m, 1.0)

    lat0 = float(origin_lat_deg) if origin_lat_deg is not None else float(0.5 * (lats_s[0] + lats_s[-1]))
    lon0 = float(origin_lon_deg) if origin_lon_deg is not None else float(0.5 * (lons_s[0] + lons_s[-1]))
    meters_per_deg_lat = 110574.0
    meters_per_deg_lon = 111320.0 * math.cos(math.radians(lat0))

    x_m = (lons_s - lon0) * meters_per_deg_lon
    y_m = (lats_s - lat0) * meters_per_deg_lat

    model = Bathymetry3DModel(
        x=x_m.tolist(),
        y=y_m.tolist(),
        z=depths_m.tolist(),
        interpolation="R",
    )
    meta = {
        "origin_lat_deg": lat0,
        "origin_lon_deg": lon0,
        "lat_span_deg": [float(lats_s[0]), float(lats_s[-1])],
        "lon_span_deg": [float(lons_s[0]), float(lons_s[-1])],
        "grid_shape": [int(lats_s.size), int(lons_s.size)],
        "depth_min_m": float(np.min(depths_m)),
        "depth_max_m": float(np.max(depths_m)),
        "depth_median_m": float(np.median(depths_m)),
        "converted_from_negative_elevation": is_elevation,
    }
    return model, meta
