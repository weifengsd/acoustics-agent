"""One physical halfspace interpretation for native 3D and AT serialization."""
import numpy as np


def constant_water_density(environment):
    """Validated constant water density in g/cm^3 for 3D boundary impedance.

    Ray geometry and unit-source normalization are unchanged. Variable-density
    transport and non-unit density in H grids are not part of this contract.
    """
    raw = [layer.density for layer in environment.ssp.data]
    if not raw and environment.ssp.type == "hexahedral-3d":
        return 1.0
    if not raw or any(isinstance(v, (bool, np.bool_)) or np.iscomplexobj(v) for v in raw):
        raise ValueError("Bellhop3D water density must contain finite positive real values")
    values = np.asarray(raw, dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Bellhop3D water density must be finite and positive in g/cm^3")
    if np.any(values != values[0]):
        raise NotImplementedError("Bellhop3D supports constant water density only; variable density is not implemented")
    if environment.ssp.type == "hexahedral-3d" and values[0] != 1.0:
        raise NotImplementedError("Non-unit water density in hexahedral-3d SSP is not validated")
    return float(values[0])


def halfspace_material(boundary, side, *, require_explicit=False):
    """Resolve historical native defaults, or require a complete core scene.

    Values remain in the environment's attenuation unit. The historical
    bottom defaults are cp=1500, density=1, zero attenuation; surface cp=1600.
    Canonical scenes must supply cp and density rather than inherit them.
    This function does not map rigid/vacuum/grain-size into fluid material.
    """
    if boundary.type != "acousto-elastic" or side not in {"surface", "bottom"}:
        raise ValueError("Halfspace material requires an acousto-elastic surface or bottom")
    if require_explicit:
        for name in ("c_p", "density"):
            if getattr(boundary, name) is None:
                raise ValueError(f"Canonical 3D {side} requires explicit {name}; no implicit halfspace")
    defaults = {"c_p": 1500. if side == "bottom" else 1600., "c_s": 0., "density": 1.,
                "attenuation_p": 0., "attenuation_s": 0.}
    result = {}
    for name, default in defaults.items():
        value = getattr(boundary, name)
        value = default if value is None else value
        if isinstance(value, (bool, np.bool_)) or np.iscomplexobj(value):
            raise ValueError(f"3D {side}.{name} must be a finite real material value")
        value = float(value)
        if not np.isfinite(value) or (value <= 0 if name in {"c_p", "density"} else value < 0):
            raise ValueError(f"3D {side}.{name} must be finite and {'positive' if name in {'c_p', 'density'} else 'nonnegative'}")
        result[name] = value
    if result["c_s"] == 0 and result["attenuation_s"] != 0:
        raise ValueError(f"3D {side} shear attenuation requires positive c_s")
    return result


def province_materials(grid, boundary_type, *, physical=True):
    """Validate province IDs before casting and keep unconverted physical losses.

    Returns None for a geometry-only grid. Province IDs are one-based integers;
    material rows use cp/cs/density/alpha_p/alpha_s in the environment's unit.
    A standalone lossless codec can preserve unsupported finite material data
    with physical=False; solvers and ENV compilation keep physical=True.
    """
    indices = getattr(grid, "province_indices", None)
    properties = getattr(grid, "province_properties", None)
    grains = getattr(grid, "province_grain_sizes", None)
    if all(value is None for value in (indices, properties, grains)):
        return None
    if indices is None or (properties is None) == (grains is None):
        raise ValueError("3D provinces require indices and exactly one material family")
    raw = np.asarray(indices)
    if (raw.shape != np.asarray(grid.z).shape or raw.dtype.kind not in "iu"
            or any(isinstance(value, (bool, np.bool_)) for value in np.asarray(indices, dtype=object).flat)
            or np.any(raw < 1)):
        raise ValueError("3D province indices must be positive integers matching boundary depths")
    if properties is not None:
        if boundary_type != "acousto-elastic":
            raise ValueError("Geoacoustic provinces require an acousto-elastic bottom")
        objects = np.asarray(properties, dtype=object)
        if objects.ndim != 2 or objects.shape[0] == 0 or objects.shape[1] != 5:
            raise ValueError("Province materials require nonempty cp/cs/density/alpha_p/alpha_s rows")
        if any(isinstance(value, (bool, np.bool_)) or np.iscomplexobj(value) for value in objects.flat):
            raise ValueError("Province materials must contain finite real values, not booleans")
        values = np.asarray(properties, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Province materials must contain finite real values")
        if physical and (np.any(values[:, [0, 2]] <= 0) or np.any(values[:, [1, 3, 4]] < 0)):
            raise ValueError("Province materials require positive cp/density and nonnegative cs/losses")
        if physical and np.any((values[:, 1] == 0) & (values[:, 4] != 0)):
            raise ValueError("Province shear attenuation requires positive c_s")
        count = len(values)
        grain_values = None
    else:
        if boundary_type != "grain-size":
            raise ValueError("Grain provinces require a grain-size bottom")
        objects = np.asarray(grains, dtype=object)
        if objects.ndim != 1 or not len(objects) or any(
                isinstance(value, (bool, np.bool_)) or np.iscomplexobj(value) for value in objects):
            raise ValueError("Province grain sizes require a nonempty real vector")
        grain_values = np.asarray(grains, dtype=float)
        if not np.isfinite(grain_values).all():
            raise ValueError("Province grain sizes must be finite")
        if physical:
            from ..attenuation import grain_size_array_to_geoacoustic
            grain_size_array_to_geoacoustic(grain_values)
        count = len(grain_values)
        values = None
    if np.any(raw > count):
        raise ValueError("Province index refers to undefined material")
    return {"indices": raw.astype(np.int64), "geoacoustics": values, "grain_sizes": grain_values}
