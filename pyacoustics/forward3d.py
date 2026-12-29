"""Model-neutral 3D C/I/S fields with explicit unsqueezed coordinate axes."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json

import numpy as np

from .forward import (ForwardCapabilityError, ForwardModel, ForwardOutput, ForwardResult,
                      bellhop_field_capabilities, field_addition)
from .schema import Bellhop3DConfig, GeometryModel, SimulationConfig
from .solvers.bellhop3d.resources import output_budget_mib


def _json_value(value):
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(f"Unsupported canonical metadata type: {type(value).__name__}")


def source_axis(values, label):
    if np.iscomplexobj(values):
        raise ValueError(f"{label} must contain real coordinates")
    array = np.asarray([0.] if values is None else values, dtype=np.float64)
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise ValueError(f"{label} must be a nonempty finite 1D axis")
    return array.copy()


def validated_bellhop3d_controls(solver):
    """Normalize explicit controls shared by native and AT canonical adapters."""
    if not isinstance(solver, Bellhop3DConfig) or solver.type != "bellhop3d":
        raise ValueError("Canonical Bellhop3D requires Bellhop3DConfig")
    for name in ("num_elevation_beams", "num_azimuth_beams"):
        value = getattr(solver, name)
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ForwardCapabilityError(f"{name} must be an explicit integer >= 1")
    for name in ("elevation_angles", "azimuth_angles"):
        values = np.asarray(getattr(solver, name), dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all() or values[0] > values[1]:
            raise ValueError(f"{name} requires two finite ordered angles")
        count=getattr(solver,"num_elevation_beams" if name=="elevation_angles" else "num_azimuth_beams")
        if (count==1)!=(values[0]==values[1]):raise ValueError(f"{name}: a single launch requires equal endpoints; multiple launches require a nonzero span")
    if not -90 < solver.elevation_angles[0] <= solver.elevation_angles[1] < 90:
        raise ValueError("3D elevations must be inside (-90,90)")
    if solver.azimuth_angles[1]-solver.azimuth_angles[0] > 360:
        raise ValueError("3D azimuth span cannot exceed 360 degrees")
    if isinstance(solver.step_size, (bool,np.bool_)) or not np.isfinite(solver.step_size) or solver.step_size <= 0:
        raise ForwardCapabilityError("Canonical 3D fields require explicit positive step_size")
    for name in ("box_x", "box_y", "box_z"):
        value = getattr(solver, name)
        if value is not None and (isinstance(value,(bool,np.bool_)) or not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive")
    output_budget_mib(solver.max_output_mib)
    normalized = deepcopy(solver)
    normalized.num_elevation_beams = int(solver.num_elevation_beams)
    normalized.num_azimuth_beams = int(solver.num_azimuth_beams)
    normalized.elevation_angles = tuple(float(v) for v in solver.elevation_angles)
    normalized.azimuth_angles = tuple(float(v) for v in solver.azimuth_angles)
    normalized.step_size = float(solver.step_size)
    normalized.max_output_mib = output_budget_mib(solver.max_output_mib)
    for name in ("box_x","box_y","box_z"):
        value = getattr(solver,name)
        setattr(normalized,name,None if value is None else float(value))
    if solver.receiver_bearings is not None:
        normalized.receiver_bearings = source_axis(solver.receiver_bearings,"solver receiver bearings").tolist()
    return normalized


def validate_bellhop3d_scene(scenario, solver, *, require_bearings=True):
    """Reject unsupported physical fields before provider execution."""
    scenario.validate_coordinates()
    if scenario.input_binding is not None:
        raise ForwardCapabilityError("Canonical 3D fields require scene-driven input, not frozen replay")
    if require_bearings and scenario.run_grid.bearings_deg is None:
        raise ForwardCapabilityError("Canonical 3D fields require explicit receiver bearings")
    if solver.receiver_bearings is not None and not np.array_equal(solver.receiver_bearings, scenario.run_grid.bearings_deg):
        raise ForwardCapabilityError("Solver receiver_bearings disagree with canonical RunGrid bearings")
    sx = source_axis(scenario.source.x, "source x")
    sy = source_axis(scenario.source.y, "source y")
    sz = source_axis(scenario.source.depths, "source depths")
    if np.any(sz < 0):
        raise ValueError("3D source depths must be nonnegative")
    if scenario.environment.ssp.type not in {"c-linear", "spline", "pchip", "n2-linear", "hexahedral-3d"}:
        raise ForwardCapabilityError("Canonical 3D SSP requires C/S/P/N or hexahedral-3d input")
    if scenario.environment.surface.type not in {"vacuum","rigid","acousto-elastic"}:
        raise ForwardCapabilityError("Canonical 3D surface boundary type is unsupported")
    if scenario.environment.bottom.type not in {"vacuum","rigid","acousto-elastic","grain-size"}:
        raise ForwardCapabilityError("Canonical 3D bottom boundary type is unsupported")
    ssp = scenario.environment.ssp
    if ssp.ranges is not None or ssp.c_matrix is not None:
        raise ForwardCapabilityError("Canonical 3D does not consume 2D quadrilateral SSP fields")
    if ssp.type != "hexahedral-3d" and any(getattr(ssp,key) is not None for key in ("x","y","z","c")):
        raise ForwardCapabilityError("3D SSP grids require hexahedral-3d type")
    for boundary in (scenario.environment.surface, scenario.environment.bottom):
        if boundary.type == "acousto-elastic":
            from .solvers.bellhop3d.material import halfspace_material
            side = "surface" if boundary is scenario.environment.surface else "bottom"
            try:
                halfspace_material(boundary, side, require_explicit=True)
            except ValueError as exc:
                raise ForwardCapabilityError(str(exc)) from exc
        if (boundary.rms_roughness_m or 0.) != 0:
            raise ForwardCapabilityError("Canonical 3D does not consume boundary roughness/scattering")
        for key in ("bathymetry","bathymetry_file","bathymetry_interpolation","bathymetry_geoacoustics",
                    "altimetry","altimetry_file","altimetry_interpolation","altimetry_geoacoustics",
                    "reflection_table","reflection_file"):
            if getattr(boundary,key) is not None:
                raise ForwardCapabilityError(f"Canonical 3D does not consume legacy boundary.{key}; use explicit 3D boundaries")
        if boundary.type in {"vacuum","rigid"}:
            for key in ("c_p","c_s","density","grain_size_phi","attenuation_p","attenuation_s"):
                value = getattr(boundary,key)
                if value is not None and not (key.startswith("attenuation") and value==0.):
                    raise ForwardCapabilityError(f"Canonical 3D does not consume {boundary.type} boundary.{key}")
    from .solvers.bellhop3d.material import province_materials
    bottom_grid = scenario.environment.bottom.bathymetry_3d
    if bottom_grid is not None:
        province_materials(bottom_grid, scenario.environment.bottom.type)
    top_grid = scenario.environment.surface.altimetry_3d
    if top_grid is not None and any(getattr(top_grid, name) is not None for name in
            ("province_indices", "province_properties", "province_grain_sizes")):
        raise ForwardCapabilityError("Canonical 3D does not consume surface provinces")
    from .solvers.bellhop3d.material import constant_water_density
    try:
        constant_water_density(scenario.environment)
    except NotImplementedError as error:
        raise ForwardCapabilityError(str(error)) from error
    return sx, sy, sz


class NativeBellhop3DForwardModel(ForwardModel):
    """Canonical C/I/S fields; physical schemas reused, no legacy file dependency."""
    model_id = "native-bellhop3d"
    def __init__(self, solver: Bellhop3DConfig, *, mode_addition: str = "coherent", arrival_controls=None, ray_output_controls=None):
        from .forward_arrivals import ArrivalControls
        from .forward_rays import RayOutputControls
        self._ray_output_controls=ray_output_controls if ray_output_controls is not None else RayOutputControls()
        if not isinstance(self._ray_output_controls,RayOutputControls):raise TypeError("ray_output_controls requires RayOutputControls")
        self._arrival_controls = arrival_controls if arrival_controls is not None else ArrivalControls()
        if not isinstance(self._arrival_controls, ArrivalControls):
            raise TypeError("arrival_controls requires ArrivalControls")
        self._solver = validated_bellhop3d_controls(solver)
        self._mode_addition = field_addition(mode_addition)

    @property
    def capabilities(self):
        fields=(bellhop_field_capabilities(self._mode_addition)|{ForwardOutput.ARRIVALS}) if min(self._solver.num_elevation_beams,self._solver.num_azimuth_beams)>=2 else set()
        return fields | {ForwardOutput.RAYS}

    @classmethod
    def from_simulation_config(cls, config, *, mode_addition="coherent", arrival_controls=None, ray_output_controls=None):
        return cls(config.solver, mode_addition=mode_addition, arrival_controls=arrival_controls,ray_output_controls=ray_output_controls)

    def run(self, scenario, request):
        scenario.validate_coordinates()
        scenario = deepcopy(scenario)
        if not self.supports(request):
            raise ForwardCapabilityError(f"Native 3D {self._mode_addition} adapter cannot deliver the requested outputs")
        sx, sy, sz = validate_bellhop3d_scene(scenario, self._solver,
            require_bearings=bool(request.outputs.difference({ForwardOutput.RAYS})))
        shape = (len(scenario.frequency_grid_hz), len(sx), len(sy), len(sz),
                 len(scenario.run_grid.bearings_deg) if scenario.run_grid.bearings_deg is not None else 1, len(scenario.run_grid.depths_m), len(scenario.run_grid.ranges_m))
        has_field = bool(request.outputs.intersection(bellhop_field_capabilities(self._mode_addition)))
        arrival_plan = None
        if ForwardOutput.ARRIVALS in request.outputs:
            from .forward_arrivals import arrival_budget_plan
            if np.any(np.asarray(scenario.run_grid.ranges_m) <= 0):
                raise ForwardCapabilityError("Canonical point-source arrivals require strictly positive receiver ranges")
            arrival_plan = arrival_budget_plan(shape, self._arrival_controls, is_3d=True)
        cells = 1
        for value in shape:
            cells *= value
        per_cell = 48 + (16 if ForwardOutput.TRANSFER_FUNCTION in request.outputs else 0) + (8 if ForwardOutput.TL in request.outputs else 0) + (8 if ForwardOutput.INTENSITY in request.outputs else 0)
        plan = {"cells":cells, "estimated_bytes":cells*per_cell if has_field else 0, "budget_mib":output_budget_mib(self._solver.max_output_mib),
                "scope":"output tensors and construction temporaries; excludes beams, JIT and process RSS"}
        if has_field and plan["estimated_bytes"] > plan["budget_mib"]*2**20:
            raise MemoryError("Canonical 3D output exceeds max_output_mib; no solver started")
        ray_plan=None;ray_fans=None;remaining_points=remaining_bytes=0
        if ForwardOutput.RAYS in request.outputs:
            fan_shape=shape[:4];fan_count=1
            for value in fan_shape:fan_count*=value
            ray_count=fan_count*self._solver.num_elevation_beams*self._solver.num_azimuth_beams
            controls=self._ray_output_controls
            if ray_count>controls.max_rays or ray_count>controls.max_path_points:
                raise MemoryError("Canonical ray cardinality exceeds ray_output_controls; no numerics started")
            remaining_points=controls.max_path_points
            remaining_bytes=int(controls.max_output_mib*2**20)-fan_count*8
            if remaining_bytes<ray_count*336:
                raise MemoryError("Canonical ray minimum record arrays exceed max_output_mib; no numerics started")
            ray_fans=np.empty(fan_shape,object)
            ray_plan={"fan_count":fan_count,"ray_count":ray_count,"max_path_points":controls.max_path_points,
                "budget_mib":controls.max_output_mib,"scope":"ray arrays and conversion copy; excludes Python objects, working trace arrays, JIT and process RSS"}
        from .simulation import Simulation
        fields = []
        arrival_slices = []
        for frequency_index,frequency in enumerate(scenario.frequency_grid_hz):
            config = SimulationConfig(scenario.name, float(frequency), deepcopy(scenario.environment),
                GeometryModel(deepcopy(scenario.source), deepcopy(scenario.receivers)), deepcopy(self._solver))
            config.solver.receiver_bearings = list(scenario.run_grid.bearings_deg) if scenario.run_grid.bearings_deg is not None else None
            config.geometry.source.x = sx.tolist()
            config.geometry.source.y = sy.tolist()
            config.geometry.source.depths = sz.tolist()
            if ray_fans is not None:
                from .forward_rays import native_ray_fan,ARRAY_BYTES_PER_POINT
                for ix,x in enumerate(sx):
                    for iy,y in enumerate(sy):
                        for iz,z in enumerate(sz):
                            one=deepcopy(config)
                            one.geometry.source.x=[float(x)];one.geometry.source.y=[float(y)];one.geometry.source.depths=[float(z)]
                            fan=native_ray_fan(one,self._ray_output_controls,remaining_points,remaining_bytes)
                            points=sum(path.point_count for path in fan.paths.flat)
                            remaining_points-=points;remaining_bytes-=2*ARRAY_BYTES_PER_POINT*points
                            ray_fans[frequency_index,ix,iy,iz]=fan
            if ForwardOutput.ARRIVALS in request.outputs:
                from .forward_arrivals import compute_arrival_slice
                arrival_slices.append(compute_arrival_slice(config, self._arrival_controls))
            if not has_field:
                continue
            simulation = Simulation(config)
            simulation.compute_coherent_tl_3d_receiver_grid(theta_grid_deg=np.asarray(scenario.run_grid.bearings_deg),
                r_grid=np.asarray(scenario.run_grid.ranges_m), z_grid=np.asarray(scenario.run_grid.depths_m),
                mode_addition=self._mode_addition)
            full = getattr(simulation, f"_{self._mode_addition}_pressure_receiver_grid_3d_full")[0]
            if self._mode_addition != "coherent":
                # The legacy cache uses a complex container for real power.
                # A nonzero imaginary component is corruption, not phase.
                if np.any(full.imag != 0.) or np.any(full.real < 0):
                    raise FloatingPointError("Native 3D intensity must be real and nonnegative")
                full = full.real.copy()
            fields.append(full.transpose(0, 1, 3, 2, 4, 5))
            del simulation, full
        values = np.stack(fields, axis=0) if has_field else None
        if has_field and (values.shape != shape or not np.isfinite(values).all()):
            raise FloatingPointError("Native 3D returned invalid canonical field")
        pressure = values if self._mode_addition == "coherent" else None
        intensity = (np.abs(values)**2 if self._mode_addition == "coherent" else values) if ForwardOutput.INTENSITY in request.outputs else None
        magnitude = (np.abs(values) if pressure is not None else np.sqrt(values)) if has_field else None
        tl = -20.*np.log10(np.maximum(magnitude, 1e-15)) if has_field else None
        arrivals = None
        if arrival_slices:
            from .forward_arrivals import ArrivalGrid, AXES_3D
            arrivals = ArrivalGrid(np.stack(arrival_slices), AXES_3D,
                {"frequency": np.asarray(scenario.frequency_grid_hz), "source_x": sx, "source_y": sy, "source_depth": sz,
                 "bearing": np.asarray(scenario.run_grid.bearings_deg), "receiver_depth": np.asarray(scenario.run_grid.depths_m),
                 "range": np.asarray(scenario.run_grid.ranges_m)},
                "native Bellhop3D full-3D AT arrival coefficient; direct ray 1/(2*pi*distance)",
                "complex reflection/caustic phase; carrier and volume loss retained in complex delay_s",
                self._arrival_controls.max_arrivals)
        rays=None
        if ray_fans is not None:
            from .forward_rays import RayGrid
            rays=RayGrid(ray_fans,{"frequency":np.asarray(scenario.frequency_grid_hz),"source_x":sx,"source_y":sy,"source_depth":sz},
                "launch directivity times cumulative complex boundary reflection; excludes beam spreading, carrier and volume loss",
                "path_amplitude includes boundary reflection phase; travel_time_s retains complex volume loss; not a pressure response",
                "source-family rows (tilde,hat), normal-component columns; raw native path convention")
            ray_plan["actual_points"]=rays.point_count
            ray_plan["estimated_array_bytes_used"]=int(self._ray_output_controls.max_output_mib*2**20)-remaining_bytes
        return ForwardResult(model_id=self.model_id, frequency_hz=scenario.frequency_hz,
            source_depths_m=sz, receiver_depths_m=np.asarray(scenario.run_grid.depths_m), ranges_m=np.asarray(scenario.run_grid.ranges_m),
            pressure=pressure if ForwardOutput.PRESSURE in request.outputs else None,
            transfer_function=pressure.copy() if ForwardOutput.TRANSFER_FUNCTION in request.outputs else None,
            intensity=intensity,
            arrivals=arrivals,
            rays=rays,
            transmission_loss_db=tl if ForwardOutput.TL in request.outputs else None,
            frequencies_hz=np.asarray(scenario.frequency_grid_hz), source_x_m=sx, source_y_m=sy,
            bearings_deg=np.asarray(scenario.run_grid.bearings_deg) if scenario.run_grid.bearings_deg is not None else None,
            field_axes=("frequency","source_x","source_y","source_depth","bearing","receiver_depth","range") if scenario.run_grid.bearings_deg is not None else ("frequency","source_x","source_y","source_depth","receiver_depth","range"),
            diagnostics={"coordinate_frame":"global x/y, z positive down; receiver xy=source xy+r*(cos bearing,sin bearing)",
                         "water_density_g_cm3":float(scenario.environment.ssp.data[0].density) if scenario.environment.ssp.data else 1.0,
                         "water_density_scope":"constant 1D water; boundary impedance; unit-source normalization unchanged",
                         "source_layout":"Cartesian product, not paired x/y points", "output_budget_plan":plan,
                         "arrival_budget_plan":arrival_plan,
                         "ray_budget_plan":ray_plan,
                         "ray_receiver_grid_usage":"maximum range resolves default x/y box; depth/bearing are not path samples" if rays is not None else None,
                         "arrival_possibly_truncated_cells":arrivals.possibly_truncated_cells if arrivals is not None else [],
                         "arrival_grouping":"horizontal range bracket, Gaussian ellipse window 4, backend phase/delay grouping and strongest-path cap",
                         "pressure_reference":"unit-amplitude source", "pressure_floor":1e-15,
                         "mode_addition":self._mode_addition,
                         "phase_convention":("model-native" if pressure is not None else "not-defined-for-intensity") if has_field else "field-not-requested; see ArrivalGrid.phase_convention",
                         "intensity_definition":("coherent-magnitude-squared" if pressure is not None else f"{self._mode_addition}-beam-sum") if has_field else None,
                         "intensity_reference":"unit-source squared response; not W/m^2 power flux", "intensity_floor":1e-30,
                         "floor_count":int(np.count_nonzero(magnitude<1e-15)) if has_field else 0},
            provenance={"adapter":"NativeBellhop3DForwardModel","execution_mode":"native","controls":asdict(self._solver),
                        "mode_addition":self._mode_addition,
                        "arrival_controls":asdict(self._arrival_controls) if arrivals is not None else None,
                        "ray_output_controls":asdict(self._ray_output_controls) if rays is not None else None,
                        "scenario_sha256":hashlib.sha256(json.dumps(asdict(scenario),sort_keys=True,allow_nan=False,default=_json_value).encode()).hexdigest()}).validate(request)
