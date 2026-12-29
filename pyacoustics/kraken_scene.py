"""Shared physical RI Kraken scene validation, independent of providers."""
import numpy as np
from .forward import ForwardCapabilityError


def validate_kraken_ri_scene(scene, *, allow_surface_depths=False, provider_label="AT"):
    scene.validate_coordinates()
    if scene.input_binding is not None or scene.run_grid.bearings_deg is not None:
        raise ForwardCapabilityError(f"{provider_label} RI fields require a scene-driven 2D input")
    if scene.source.x is not None or scene.source.y is not None:
        raise ForwardCapabilityError(f"{provider_label} RI fields do not consume source x/y coordinates")
    environment = scene.environment
    if environment.ssp.type not in {"c-linear", "n2-linear", "spline", "pchip"}:
        raise ForwardCapabilityError(f"{provider_label} RI fields require a supported 1D SSP")
    if any(getattr(environment.ssp, key) is not None for key in ("ranges", "c_matrix", "x", "y", "z", "c")):
        raise ForwardCapabilityError(f"{provider_label} RI fields do not consume range-dependent or 3D SSP coordinates")
    points = environment.ssp.data
    if len(points) < 2:
        raise ValueError(f"{provider_label} RI SSP requires at least two ordered nodes")
    node_depths = np.asarray([point.depth for point in points], dtype=float)
    if not np.isfinite(node_depths).all() or np.any(np.diff(node_depths) <= 0):
        raise ValueError(f"{provider_label} RI SSP nodes must be finite and strictly increasing")
    for point in points:
        if any(not np.isfinite(value) or value <= 0 for value in (point.c, point.density)):
            raise ValueError(f"{provider_label} RI sound speed and density must be finite and positive")
        if not np.isfinite(point.attenuation) or point.attenuation < 0:
            raise ValueError(f"{provider_label} RI water attenuation must be finite and non-negative")
    bottom = environment.bottom.depth
    if bottom is None or not np.isfinite(bottom) or bottom <= 0:
        raise ValueError(f"{provider_label} RI water depth must be finite and positive")
    if node_depths[0] != 0 or node_depths[-1] != bottom:
        raise ValueError(f"{provider_label} RI SSP must span the declared surface-to-bottom water column")
    for label, values in [("source depths", scene.source.depths), ("receiver depths", scene.run_grid.depths_m)]:
        values = np.asarray(values)
        if not np.all((values >= 0 if allow_surface_depths else values > 0) & (values < bottom)):
            raise ForwardCapabilityError(f"Standard {provider_label} {label} must lie strictly within water; use raw halfspace workflows")
    if np.any(np.asarray(scene.run_grid.ranges_m) <= 0):
        raise ValueError(f"Standard {provider_label} ranges must be positive")
    for side in (environment.surface, environment.bottom):
        if side.type not in {"vacuum", "rigid", "acousto-elastic"}:
            raise ForwardCapabilityError(f"Unsupported {provider_label} RI boundary type")
        for key in ("bathymetry", "bathymetry_file", "bathymetry_interpolation", "bathymetry_geoacoustics",
                    "altimetry", "altimetry_file", "altimetry_interpolation", "altimetry_geoacoustics",
                    "bathymetry_3d", "altimetry_3d", "grain_size_phi", "reflection_file"):
            if getattr(side, key) is not None:
                raise ForwardCapabilityError(f"Standard {provider_label} RI boundary does not consume {key}")
        if side.type != "acousto-elastic" and any(getattr(side, key) is not None for key in ("c_p", "c_s", "density")):
            raise ForwardCapabilityError("Inactive boundary material parameters are not consumed")
        if side.type != "acousto-elastic" and (side.attenuation_p or side.attenuation_s):
            raise ForwardCapabilityError("Inactive boundary loss parameters are not consumed")
        if side.reflection_table is not None:
            if any(getattr(side, key) is not None for key in ("c_p", "c_s", "density")) or side.attenuation_p or side.attenuation_s:
                raise ForwardCapabilityError("Reflection tables do not consume halfspace material or loss parameters")
        elif side.type == "acousto-elastic":
            if any(value is None or not np.isfinite(value) or value <= 0 for value in (side.c_p, side.density)):
                raise ValueError(f"Active {provider_label} halfspace cp and density must be explicitly positive and finite")
            if side.c_s is not None and (not np.isfinite(side.c_s) or side.c_s < 0):
                raise ValueError(f"{provider_label} halfspace shear speed must be finite and non-negative")
            if (side.c_s or 0) == 0 and (side.attenuation_s or 0) != 0:
                raise ForwardCapabilityError("Fluid halfspaces do not consume shear attenuation")
            if any(not np.isfinite(value or 0) or (value or 0) < 0 for value in (side.attenuation_p, side.attenuation_s)):
                raise ValueError(f"{provider_label} halfspace losses must be finite and non-negative")
    if environment.surface.depth not in (None, 0.):
        raise ForwardCapabilityError("The canonical RI water column must begin at depth zero")
    if environment.surface.rms_roughness_m not in (None, 0.):
        raise ForwardCapabilityError(f"{provider_label} RI surface roughness is not encoded by this compiler")
    if environment.absorption_model is None and any(getattr(environment, key) != value for key, value in (
            ("absorption_temperature_c", 20.), ("absorption_salinity_psu", 35.), ("absorption_ph", 8.), ("absorption_depth_m", 0.))):
        raise ForwardCapabilityError("Absorption parameters require an active absorption model")
