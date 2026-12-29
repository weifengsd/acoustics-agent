"""Explicit AT Bellhop3D fields, arrivals and sampled ray geometry."""
from copy import deepcopy
from dataclasses import asdict,replace
from hashlib import sha256
from importlib import resources
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .forward import (ForwardCapabilityError, ForwardModel, ForwardOutput, ForwardResult,
                      bellhop_field_capabilities, field_addition)
from .forward3d import source_axis, validate_bellhop3d_scene, validated_bellhop3d_controls
from .forward_at_bellhop import _positive_integer
from .schema import GeometryModel, ReceiverModel, SimulationConfig, SourceModel, SSPLayer
from .solvers.bellhop3d.resources import output_budget_mib


FIELD_AXES = ("frequency", "source_x", "source_y", "source_depth", "bearing", "receiver_depth", "range")


def _ordered_axis(values, name):
    axis = source_axis(values, name)
    if len(axis) < 2 or np.any(np.diff(axis) <= 0):
        raise ValueError(f"{name} must have at least two strictly increasing coordinates")
    return axis


def _validate_at_environment(scene, sx, sy, sz):
    """Validate physical fields which the external writer would otherwise ignore."""
    environment = scene.environment
    ssp = environment.ssp
    bottom = environment.bottom.depth
    if bottom is None or not np.isfinite(bottom) or bottom <= 0:
        raise ValueError("Canonical AT Bellhop3D requires a positive explicit bottom depth")
    if environment.surface.depth not in (None, 0.):
        raise ForwardCapabilityError("Canonical AT Bellhop3D requires a surface at zero nominal depth")
    if environment.attenuation_units not in {"N", "F", "M", "W", "Q", "L"}:
        raise ValueError("Invalid AT attenuation_units")
    if environment.absorption_model not in {None, "thorp", "francois-garrison"}:
        raise ValueError("Invalid AT absorption_model")
    defaults = {"absorption_temperature_c": 20., "absorption_salinity_psu": 35.,
                "absorption_ph": 8., "absorption_depth_m": 0.}
    for name, default in defaults.items():
        value = getattr(environment, name)
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if environment.absorption_model != "francois-garrison" and value != default:
            raise ForwardCapabilityError(f"AT does not consume {name} without francois-garrison absorption")
    if ssp.type == "hexahedral-3d":
        axes = [_ordered_axis(getattr(ssp, name), "H " + name) for name in ("x", "y", "z")]
        speed = np.asarray(ssp.c)
        if np.iscomplexobj(speed) or speed.shape != tuple(len(a) for a in axes) or not np.isfinite(speed).all() or np.any(speed <= 0):
            raise ValueError("H sound speeds must be a finite positive tensor matching x/y/z axes")
        for values, axis in zip((sx, sy, sz), axes):
            if np.any(values < axis[0]) or np.any(values > axis[-1]):
                raise ValueError("AT source is outside H coverage")
        if not ssp.data:
            if environment.absorption_model is not None:
                raise ForwardCapabilityError("Lossy H input requires an explicit nominal water-loss profile")
            if axes[2][0] != 0. or axes[2][-1] != bottom:
                raise ValueError("An empty H nominal profile requires vertical coverage from zero to bottom")
            # AT requires an ENV water block even when its H tensor supplies
            # every real speed. With zero loss these auxiliary values do not
            # replace the H interpolation. Preserve and label this mapping.
            ssp.data = [SSPLayer(0., float(speed[0, 0, 0])), SSPLayer(bottom, float(speed[0, 0, -1]))]
    z = _ordered_axis([p.depth for p in ssp.data], "SSP depths")
    if z[0] != 0. or z[-1] != bottom:
        raise ValueError("AT nominal water SSP must span zero to bottom.depth")
    for name, values, positive in (("water speeds", [p.c for p in ssp.data], True),
                                  ("water attenuation", [p.attenuation for p in ssp.data], False)):
        values = source_axis(values, name)
        if np.any(values <= 0 if positive else values < 0):
            raise ValueError(f"{name} contains invalid values")
    from .solvers.bellhop3d.water import prepare_water_profile
    from .solvers.attenuation import grain_size_to_geoacoustic
    for frequency in scene.frequency_grid_hz:
        prepare_water_profile(environment, frequency)
    for side, boundary, active, inactive in (("surface", environment.surface, "altimetry_3d", "bathymetry_3d"),
                                            ("bottom", environment.bottom, "bathymetry_3d", "altimetry_3d")):
        if getattr(boundary, inactive) is not None:
            raise ForwardCapabilityError(f"AT does not consume {side}.{inactive}")
        if boundary.type == "grain-size":
            if boundary.grain_size_phi is None:
                raise ValueError("grain-size bottom requires grain_size_phi")
            grain_size_to_geoacoustic(boundary.grain_size_phi)
            for name in ("c_p", "c_s", "density", "attenuation_p", "attenuation_s"):
                value = getattr(boundary, name)
                if value is not None and not (name.startswith("attenuation") and value == 0.):
                    raise ForwardCapabilityError(f"grain-size boundary does not consume {name}")
        elif boundary.grain_size_phi is not None:
            raise ForwardCapabilityError(f"{boundary.type} boundary does not consume grain_size_phi")
        grid = getattr(boundary, active)
        if grid is None:
            continue
        x, y = _ordered_axis(grid.x, side + " grid x"), _ordered_axis(grid.y, side + " grid y")
        depths = np.asarray(grid.z)
        if np.iscomplexobj(depths) or depths.shape != (len(y), len(x)) or not np.isfinite(depths).all():
            raise ValueError("3D boundary depths must be finite with shape (y,x)")
        if grid.interpolation not in {"R", "C"}:
            raise ForwardCapabilityError("AT 3D boundaries require R or C interpolation")
        if np.any(sx < x[0]) or np.any(sx > x[-1]) or np.any(sy < y[0]) or np.any(sy > y[-1]):
            raise ValueError("AT source is outside boundary horizontal coverage")
        province = (grid.province_indices, grid.province_properties, grid.province_grain_sizes)
        if side == "surface" and any(value is not None for value in province):
            raise ForwardCapabilityError("AT surface exporter does not consume 3D provinces")
        if any(value is not None for value in province):
            indices, properties, grains = province
            if indices is None or (properties is None) == (grains is None):
                raise ValueError("3D provinces require indices and exactly one material family")
            indices_array = np.asarray(indices)
            if (indices_array.shape != depths.shape or indices_array.dtype.kind not in "iu"
                    or np.any(indices_array < 1)):
                raise ValueError("3D province indices must be positive integers with shape (y,x)")
            if grains is not None:
                if boundary.type != "grain-size":
                    raise ValueError("Grain provinces require grain-size bottom")
                grains = source_axis(grains, "province grain sizes")
                for grain in grains:
                    grain_size_to_geoacoustic(grain)
                count = len(grains)
            else:
                if boundary.type != "acousto-elastic":
                    raise ValueError("Geoacoustic provinces require acousto-elastic bottom")
                values = np.asarray(properties)
                if np.iscomplexobj(values) or values.ndim != 2 or values.shape[1] != 5 or not np.isfinite(values).all():
                    raise ValueError("Province materials require finite cp/cs/density/alpha_p/alpha_s rows")
                if np.any(values[:, [0, 2]] <= 0) or np.any(values[:, [1, 3, 4]] < 0) or np.any((values[:, 1] == 0) & (values[:, 4] != 0)):
                    raise ValueError("Province material contains invalid or inactive shear parameters")
                count = len(values)
            if np.any(indices_array > count):
                raise ValueError("Province index refers to undefined material")
    return float(bottom)


class ATBellhop3DForwardModel(ForwardModel):
    """AT Gaussian Cartesian C/I/S fields; diagnostics require separate capabilities."""
    model_id = "at-bellhop3d"

    def __init__(self, solver, *, mode_addition="coherent", at_bin_path=None,
                 timeout_s=300., max_output_mib=None, max_external_runs=4096, source_batch_policy="literal", ray_output_controls=None, arrival_controls=None):
        self._solver = validated_bellhop3d_controls(solver)
        from .forward_rays import RayOutputControls
        from .forward_arrivals import ArrivalControls
        self._arrival_controls = arrival_controls if arrival_controls is not None else ArrivalControls()
        if not isinstance(self._arrival_controls, ArrivalControls):
            raise TypeError("arrival_controls requires ArrivalControls")
        self._ray_output_controls=ray_output_controls if ray_output_controls is not None else RayOutputControls()
        if not isinstance(self._ray_output_controls,RayOutputControls):raise TypeError("ray_output_controls requires RayOutputControls")
        self._mode_addition = field_addition(mode_addition)
        if timeout_s is not None and (isinstance(timeout_s, (bool, np.bool_)) or not np.isfinite(timeout_s) or timeout_s <= 0):
            raise ValueError("timeout_s must be positive and finite, or None")
        self.timeout_s = None if timeout_s is None else float(timeout_s)
        self.max_output_mib = output_budget_mib(self._solver.max_output_mib if max_output_mib is None else max_output_mib)
        self._solver.max_output_mib = self.max_output_mib
        if source_batch_policy not in {"literal", "independent"}:
            raise ValueError("source_batch_policy must be literal or independent")
        self.source_batch_policy = source_batch_policy
        self.max_external_runs = _positive_integer(max_external_runs, "max_external_runs")
        self.at_bin_path = at_bin_path

    @property
    def capabilities(self):
        fields=(bellhop_field_capabilities(self._mode_addition)|{ForwardOutput.ARRIVALS}) if min(self._solver.num_elevation_beams,self._solver.num_azimuth_beams)>=2 else set()
        return fields|{ForwardOutput.RAYS}

    def run(self, scenario, request):
        from .forward import ForwardRequest
        if not self.supports(request):raise ForwardCapabilityError(f"{self.model_id} cannot deliver requested outputs")
        diagnostics = request.outputs & {ForwardOutput.RAYS, ForwardOutput.ARRIVALS}
        if not diagnostics:return self._run_fields(scenario,request)
        from .forward_at_ray_geometry import run_at_ray_geometry
        from .forward_at_arrivals3d import run_at_arrivals3d
        from .forward_arrivals import arrival_budget_plan
        fields=request.outputs-diagnostics
        sizes=(len(scenario.frequency_grid_hz),len(scenario.source.x) if scenario.source.x is not None else 1,
            len(scenario.source.y) if scenario.source.y is not None else 1,len(scenario.source.depths))
        runs=sizes[0] if self.source_batch_policy=="literal" else int(np.prod(sizes,dtype=object))
        rays=int(np.prod(sizes,dtype=object))*self._solver.num_elevation_beams*self._solver.num_azimuth_beams
        if ForwardOutput.RAYS in diagnostics and (rays>self._ray_output_controls.max_rays or rays>self._ray_output_controls.max_path_points):
            raise ForwardCapabilityError("AT ray source/launch count exceeds output controls before execution")
        if runs*(len(diagnostics)+bool(fields))>self.max_external_runs:
            raise ForwardCapabilityError("AT combined field/ray/arrival runs exceed max_external_runs before execution")
        if ForwardOutput.ARRIVALS in diagnostics:
            validate_bellhop3d_scene(scenario, self._solver)
            arrival_budget_plan(sizes+(len(scenario.run_grid.bearings_deg),len(scenario.run_grid.depths_m),len(scenario.run_grid.ranges_m)),
                self._arrival_controls,is_3d=True)
        result=self._run_fields(scenario,ForwardRequest(frozenset(fields))) if fields else None
        for output,runner,label in ((ForwardOutput.ARRIVALS,run_at_arrivals3d,"arrivals"),
                                    (ForwardOutput.RAYS,run_at_ray_geometry,"ray_geometry")):
            if output not in diagnostics:continue
            item=runner(self,scenario)
            if result is None:
                result=item
                continue
            names=("frequencies_hz","source_x_m","source_y_m","source_depths_m")
            if output == ForwardOutput.ARRIVALS:
                names += ("receiver_depths_m","ranges_m","bearings_deg")
            for name in names:
                if not np.array_equal(getattr(result,name),getattr(item,name)):
                    raise RuntimeError(f"AT combined {label} executed {name} disagrees")
            result=replace(result,**({"arrivals":item.arrivals} if output==ForwardOutput.ARRIVALS else {"rays":item.rays}),
                diagnostics={**result.diagnostics,label:item.diagnostics},
                provenance={**result.provenance,label+"_execution":item.provenance})
        return result.validate(request)

    def _run_fields(self, scenario, request):
        from .models import scenario_fingerprint, input_fingerprint
        from .solvers.external import ExternalSolver
        from .solvers.external_io import generate_at_bellhop3d_env, read_at_shd_full
        from .solvers.bellhop.tl_parity import _raise_for_at_prt_errors
        if not self.supports(request):
            raise ForwardCapabilityError(f"{self.model_id} {self._mode_addition} cannot deliver requested outputs")
        scene = deepcopy(scenario)
        sx, sy, sz = validate_bellhop3d_scene(scene, self._solver)
        if not isinstance(scene.name, str) or not scene.name or any(c in scene.name for c in "\n\r'\x00"):
            raise ValueError("AT ENV title must be a nonempty single line without quotes or NUL")
        auxiliary_profile = scene.environment.ssp.type == "hexahedral-3d" and not scene.environment.ssp.data
        bottom = _validate_at_environment(scene, sx, sy, sz)
        scenario_digest = scenario_fingerprint(scenario)
        depths = source_axis(scene.run_grid.depths_m, "receiver depths")
        ranges = source_axis(scene.run_grid.ranges_m, "receiver ranges")
        theta = source_axis(scene.run_grid.bearings_deg, "receiver bearings")
        if np.any(ranges < 0):
            raise ValueError("AT receiver ranges must be nonnegative")
        with np.errstate(over="ignore", under="ignore"):
            executed_sz = sz.astype(np.float32).astype(float)
            executed_z = depths.astype(np.float32).astype(float)
        for requested, actual in ((sz, executed_sz), (depths, executed_z)):
            if np.any(requested < 0) or np.any(requested > bottom):
                raise ValueError("Requested AT depths lie outside nominal water before float32 conversion")
            if not np.isfinite(actual).all() or np.any(actual < 0) or np.any(actual > bottom):
                raise ValueError("AT depths overflow or lie outside nominal water")
            if np.any((requested > 0) & (actual == 0)) or np.any((requested < bottom) & (actual >= bottom)):
                raise ValueError("AT float32 depth rounds an interior point onto a boundary")
        r, r_inverse = np.unique(ranges, return_inverse=True)
        z, z_inverse = np.unique(executed_z, return_inverse=True)
        bearing, t_inverse = np.unique(theta, return_inverse=True)
        shape = (len(scene.frequency_grid_hz), len(sx), len(sy), len(sz), len(theta), len(depths), len(ranges))
        cells, runs_count = 1, 1
        for value in shape:
            cells *= value
        for value in shape[:1] if self.source_batch_policy == "literal" else shape[:4]:
            runs_count *= value
        estimate = cells * 96 / 2**20
        if estimate > self.max_output_mib:
            raise MemoryError("AT 3D field tensor estimate exceeds max_output_mib before execution")
        if runs_count > self.max_external_runs:
            raise ForwardCapabilityError("AT 3D query count exceeds max_external_runs before execution")
        solver = deepcopy(self._solver)
        # Resolve the canonical source-centered domain, independently of any
        # execution grid sorting or single-source batch partition.
        solver.box_x = 1.1 * max(ranges) if solver.box_x is None else solver.box_x
        solver.box_y = solver.box_x if solver.box_y is None else solver.box_y
        solver.box_z = 1e30 if solver.box_z is None else solver.box_z
        if not all(np.isfinite(v) and v > 0 for v in (solver.box_x, solver.box_y, solver.box_z)):
            raise ValueError("AT canonical trace box is not finite and positive")
        if np.any(executed_sz > solver.box_z):
            raise ValueError("AT source is outside vertical trace box")
        solver.receiver_bearings = bearing.tolist()
        config = SimulationConfig(scene.name, scene.frequency_hz, deepcopy(scene.environment),
            GeometryModel(deepcopy(scene.source), ReceiverModel(r.tolist(), z.tolist(), bearings_deg=bearing.tolist())), solver)
        if self.at_bin_path is not None and not Path(self.at_bin_path).is_dir():
            raise RuntimeError("Explicit AT binary directory is unavailable; no path fallback")
        runner = ExternalSolver(config, bin_path=self.at_bin_path, timeout_s=self.timeout_s)
        if not runner.is_available("bellhop3d"):
            raise RuntimeError("AT Bellhop3D executable is unavailable; no native fallback")
        binary = runner.bin_path / "bellhop3d"
        if not binary.exists():
            binary = binary.with_suffix(".exe")
        binary = binary.resolve()
        binary_hash = sha256(binary.read_bytes()).hexdigest()
        source_paths = ["forward.py", "forward3d.py", "forward_at_bellhop3d.py", "forward_at_bellhop.py", "models.py", "schema.py", "environment.py",
            "solvers/external.py", "solvers/external_io.py", "solvers/bellhop/tl_parity.py",
            "solvers/bellhop3d/material.py", "solvers/bellhop3d/water.py", "solvers/attenuation.py", "solvers/source_pattern.py"]
        hashes = {path: sha256(resources.files("pyacoustics").joinpath(path).read_bytes()).hexdigest() for path in source_paths}
        values = np.empty(shape, dtype=complex)
        observed_x, observed_y, observed_r = np.full(len(sx), np.nan), np.full(len(sy), np.nan), np.full(len(r), np.nan)
        manifest = []
        started = perf_counter()
        code = {"coherent": "C", "incoherent": "I", "semicoherent": "S"}[self._mode_addition]
        x_order, y_order, s_order = (np.argsort(axis, kind="stable") for axis in (sx, sy, executed_sz))
        x_inverse, y_inverse, s_inverse = (np.argsort(order) for order in (x_order, y_order, s_order))
        plan = [None] if self.source_batch_policy == "literal" else list(np.ndindex(len(sx), len(sy), len(sz)))
        with TemporaryDirectory(prefix="canonical-at-bellhop3d-") as directory:
            for fi, frequency in enumerate(scene.frequency_grid_hz):
                for qi, source_index in enumerate(plan):
                    leaf = Path(directory) / f"f{fi}-q{qi}"
                    leaf.mkdir()
                    query = deepcopy(config)
                    query.frequency = float(frequency)
                    if source_index is None:
                        xq, yq, sq = sx[x_order], sy[y_order], executed_sz[s_order]
                    else:
                        ix, iy, iz = source_index
                        xq, yq, sq = sx[ix:ix+1], sy[iy:iy+1], executed_sz[iz:iz+1]
                    query.geometry.source = SourceModel(sq.tolist(), x=xq.tolist(), y=yq.tolist(),
                        beam_pattern=deepcopy(scene.source.beam_pattern))
                    generate_at_bellhop3d_env(query, leaf / "case.env", run_type=code, sidecar_precision=17)
                    inputs = {p.name: sha256(p.read_bytes()).hexdigest() for p in leaf.iterdir() if p.is_file()}
                    runner.run_command([str(binary), "case"], cwd=str(leaf))
                    if any(sha256((leaf / p).read_bytes()).hexdigest() != digest for p, digest in inputs.items()):
                        raise RuntimeError("AT 3D inputs changed during execution")
                    _raise_for_at_prt_errors(leaf / "case.prt")
                    shade = read_at_shd_full(leaf / "case.shd")
                    expected = (1, len(xq), len(yq), len(bearing), len(sq), len(z), len(r))
                    if shade.pressure_frequency_full.shape != expected or not np.isfinite(shade.pressure_frequency_full).all():
                        raise RuntimeError("AT 3D returned incomplete or nonfinite fields")
                    for actual, planned, label in ((shade.frequency_vector_hz, [frequency], "frequency"),
                        (shade.source_depths_m, sq, "source depth"),
                        (shade.receiver_depths_m, z, "receiver depth"), (shade.bearings_deg, bearing, "bearing")):
                        if not np.array_equal(actual, planned):
                            raise RuntimeError(f"AT 3D {label} identity changed")
                    for actual, planned, label in ((shade.source_x_m, xq, "source x"),
                        (shade.source_y_m, yq, "source y"), (shade.receiver_ranges_m, r, "receiver range")):
                        tolerance = 32. * np.spacing(max(1., float(np.max(np.abs(planned)))))
                        if not np.allclose(actual, planned, rtol=0., atol=tolerance):
                            raise RuntimeError(f"AT 3D {label} differs from executed coordinates")
                    if source_index is None:
                        x_indices, y_indices = np.arange(len(sx)), np.arange(len(sy))
                        x_positions, y_positions = shade.source_x_m[x_inverse], shade.source_y_m[y_inverse]
                    else:
                        x_indices, y_indices = [ix], [iy]
                        x_positions, y_positions = shade.source_x_m, shade.source_y_m
                    for stored, indices, positions in ((observed_x, x_indices, x_positions),
                        (observed_y, y_indices, y_positions), (observed_r, np.arange(len(r)), shade.receiver_ranges_m)):
                        known = stored[indices]
                        if np.any(np.isfinite(known) & (known != positions)):
                            raise RuntimeError("AT 3D coordinate identity changed across the batch")
                        stored[indices] = positions
                    field = shade.pressure_frequency_full[0].transpose(0, 1, 3, 2, 4, 5).astype(complex)
                    if self._mode_addition != "coherent" and (np.any(field.imag != 0.) or np.any(field.real < 0.)):
                        raise RuntimeError("AT 3D I/S output has phase or negative intensity amplitude")
                    field = field[:, :, :, t_inverse][:, :, :, :, z_inverse][:, :, :, :, :, r_inverse]
                    if source_index is None:
                        values[fi] = field[x_inverse][:, y_inverse][:, :, s_inverse]
                    else:
                        values[fi, ix, iy, iz] = field[0, 0, 0]
                    manifest.append({"source_frequency_index": [fi, None, None, None] if source_index is None else [fi, ix, iy, iz],
                        "frequency_hz": float(frequency), "source_grid_m": {"x": shade.source_x_m.tolist(), "y": shade.source_y_m.tolist(), "depth": shade.source_depths_m.tolist()},
                        "execution_input_sha256": input_fingerprint({"simulation": asdict(query), "run_type": code, "sidecar_precision": 17}),
                        "input_artifact_sha256": inputs, "shd_sha256": sha256((leaf / "case.shd").read_bytes()).hexdigest(),
                        "prt_sha256": sha256((leaf / "case.prt").read_bytes()).hexdigest()})
        if sha256(binary.read_bytes()).hexdigest() != binary_hash or any(
            sha256(resources.files("pyacoustics").joinpath(path).read_bytes()).hexdigest() != digest for path, digest in hashes.items()):
            raise RuntimeError("AT 3D executable or provider sources changed during execution")
        coherent = self._mode_addition == "coherent"
        intensity = abs(values) ** 2
        tl = -20. * np.log10(np.maximum(abs(values), 1e-15))
        return ForwardResult(model_id=self.model_id, frequency_hz=scene.frequency_hz,
            frequencies_hz=np.asarray(scene.frequency_grid_hz), source_x_m=observed_x, source_y_m=observed_y,
            source_depths_m=executed_sz, receiver_depths_m=executed_z, ranges_m=observed_r[r_inverse], bearings_deg=theta,
            field_axes=FIELD_AXES,
            pressure=values if coherent and ForwardOutput.PRESSURE in request.outputs else None,
            transfer_function=values.copy() if coherent and ForwardOutput.TRANSFER_FUNCTION in request.outputs else None,
            intensity=intensity if ForwardOutput.INTENSITY in request.outputs else None,
            transmission_loss_db=tl if ForwardOutput.TL in request.outputs else None,
            diagnostics={"provider": "at", "mode_addition": self._mode_addition,
                "phase_convention": "exp(-i omega t)" if coherent else "not-defined-for-intensity",
                "pressure_reference": "AT Bellhop3D unit-source response; no fitted gain or phase",
                "intensity_definition": "coherent-magnitude-squared" if coherent else f"{self._mode_addition}-beam-sum",
                "intensity_reference": "squared unit-source response; not W/m^2 power flux",
                "pressure_floor": 1e-15, "intensity_floor": 1e-30, "floor_count": int(np.count_nonzero(abs(values) < 1e-15)),
                "receiver_grid_policy": "literal", "source_batch_policy": self.source_batch_policy, "external_runs": runs_count, "max_external_runs": self.max_external_runs,
                "estimated_tensor_mib": estimate, "max_output_mib": self.max_output_mib,
                "trace_box_m": [solver.box_x, solver.box_y, solver.box_z],
                "budget_scope": "field tensors and run count; excludes AT ray/work arrays, JIT, RSS and total batch duration"},
            provenance={"adapter": type(self).__name__, "interface_version": "at-bellhop3d-fields-1", "execution_mode": "external-at",
                "scenario_sha256": scenario_digest,
                "auxiliary_nominal_profile": [asdict(p) for p in scene.environment.ssp.data] if auxiliary_profile else None, "controls": asdict(self._solver), "executed_controls": asdict(solver),
                "mode_addition": self._mode_addition, "source_batch_policy": self.source_batch_policy,
                "execution_source_order": "AT ascending axes; restored to requested order, retaining duplicates", "source_sha256": hashes,
                "requested_source_x_m": sx.tolist(), "requested_source_y_m": sy.tolist(), "requested_source_depths_m": sz.tolist(),
                "requested_receiver_depths_m": depths.tolist(), "requested_ranges_m": ranges.tolist(), "requested_bearings_deg": theta.tolist(),
                "execution_receiver_ranges_m": r.tolist(), "execution_receiver_depths_m": z.tolist(), "execution_bearings_deg": bearing.tolist(),
                "depth_coordinate_precision": "AT float32; axes label executed positions", "sidecar_significant_digits": 17,
                "binary": {"path": str(binary), "sha256": binary_hash}, "runs": manifest,
                "timeout_per_command_s": self.timeout_s, "runtime_s": perf_counter() - started}).validate(request)
