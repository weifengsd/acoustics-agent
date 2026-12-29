"""AT Bellhop3D geometry R runs through a canonical scene/result boundary."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from importlib import resources
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from .forward import ForwardResult,ForwardCapabilityError
from .forward3d import validate_bellhop3d_scene,source_axis
from .forward_ray_geometry import RayGeometryPath,RayGeometryFan,RayGeometryGrid,read_at_ray_geometry_3d
from .schema import SimulationConfig,GeometryModel,ReceiverModel,SourceModel


def run_at_ray_geometry(model,scenario):
    from .forward_at_bellhop3d import _validate_at_environment
    from .models import scenario_fingerprint,input_fingerprint
    from .solvers.external import ExternalSolver
    from .solvers.external_io import generate_at_bellhop3d_env
    from .solvers.bellhop.tl_parity import _raise_for_at_prt_errors
    scene=deepcopy(scenario);solver=deepcopy(model._solver)
    sx,sy,sz=validate_bellhop3d_scene(scene,solver,require_bearings=False)
    if not isinstance(scene.name,str) or not scene.name or any(c in scene.name for c in "\n\r'\x00"):
        raise ValueError("AT ray title must be one nonempty line without quotes or NUL")
    bottom=_validate_at_environment(scene,sx,sy,sz)
    if np.any(sz<0) or np.any(sz>bottom):raise ValueError("AT ray source depth is outside nominal water")
    executed_z=sz.astype(np.float32).astype(float)
    if not np.isfinite(executed_z).all() or np.any(executed_z<0) or np.any(executed_z>bottom):raise ValueError("AT ray source depth overflows float32")
    if np.any((sz>0)&(executed_z==0)) or np.any((sz<bottom)&(executed_z>=bottom)):
        raise ValueError("AT ray interior source rounds onto a nominal boundary")
    solver.box_x=1.1*max(scene.run_grid.ranges_m) if solver.box_x is None else solver.box_x
    solver.box_y=solver.box_x if solver.box_y is None else solver.box_y
    solver.box_z=1e30 if solver.box_z is None else solver.box_z
    if not all(np.isfinite(value) and value>0 for value in (solver.box_x,solver.box_y,solver.box_z)):
        raise ValueError("AT ray tracing requires a finite positive box")
    if np.any(executed_z>solver.box_z):raise ValueError("AT ray source lies outside vertical trace box")
    solver.receiver_bearings=np.unique(scene.run_grid.bearings_deg or (0.,)).tolist()
    receiver_ranges=np.unique(scene.run_grid.ranges_m)
    receiver_depths=np.unique(np.asarray(scene.run_grid.depths_m,dtype=np.float32).astype(float))
    if not np.isfinite(receiver_depths).all():raise ValueError("AT ray parser receiver depths overflow float32")
    config=SimulationConfig(scene.name,scene.frequency_hz,deepcopy(scene.environment),GeometryModel(deepcopy(scene.source),
        ReceiverModel(receiver_ranges.tolist(),receiver_depths.tolist(),bearings_deg=solver.receiver_bearings)),solver)
    if model.at_bin_path is not None and not Path(model.at_bin_path).is_dir():raise RuntimeError("Explicit AT binary directory is unavailable; no fallback")
    runner=ExternalSolver(config,bin_path=model.at_bin_path,timeout_s=model.timeout_s)
    if not runner.is_available("bellhop3d"):raise RuntimeError("AT Bellhop3D executable is unavailable; no fallback")
    binary=runner.bin_path/"bellhop3d"
    if not binary.exists():binary=binary.with_suffix(".exe")
    binary=binary.resolve();binary_hash=sha256(binary.read_bytes()).hexdigest()
    sources=["forward_at_ray_geometry.py","forward_ray_geometry.py","forward_at_bellhop3d.py","forward3d.py","solvers/external_io.py"]
    hashes={name:sha256(resources.files("pyacoustics").joinpath(name).read_bytes()).hexdigest() for name in sources}
    controls=model._ray_output_controls
    source_shape=(len(scene.frequency_grid_hz),len(sx),len(sy),len(sz))
    ray_count=int(np.prod(source_shape,dtype=object))*solver.num_elevation_beams*solver.num_azimuth_beams
    runs=source_shape[0] if model.source_batch_policy=="literal" else int(np.prod(source_shape,dtype=object))
    if ray_count>controls.max_rays or ray_count>controls.max_path_points or runs>model.max_external_runs:
        raise ForwardCapabilityError("AT ray source/launch or external-run count exceeds output controls before execution")
    elevations=np.linspace(*solver.elevation_angles,solver.num_elevation_beams);azimuths=np.linspace(*solver.azimuth_angles,solver.num_azimuth_beams)
    fans=np.empty(source_shape,object);observed_x=np.full(len(sx),np.nan);observed_y=np.full(len(sy),np.nan)
    points=0;array_bytes=8*(sum(source_shape))+int(np.prod(source_shape,dtype=object))*8*(len(elevations)+len(azimuths)+3)
    if array_bytes>controls.max_output_mib*1024**2:raise MemoryError("AT ray coordinate/fan budget exceeded before execution")
    manifest=[];order_x=np.argsort(sx,kind="stable");order_y=np.argsort(sy,kind="stable");order_z=np.argsort(executed_z,kind="stable")
    plans=[None] if model.source_batch_policy=="literal" else list(np.ndindex(len(sx),len(sy),len(sz)))
    with TemporaryDirectory(prefix="canonical-at-rays-") as directory:
        for fi,frequency in enumerate(scene.frequency_grid_hz):
            for qi,source_index in enumerate(plans):
                leaf=Path(directory)/f"f{fi}-q{qi}";leaf.mkdir();query=deepcopy(config);query.frequency=float(frequency)
                if source_index is None:xs,ys,zs=sx[order_x],sy[order_y],executed_z[order_z]
                else:
                    ix,iy,iz=source_index;xs,ys,zs=sx[ix:ix+1],sy[iy:iy+1],executed_z[iz:iz+1]
                query.geometry.source=SourceModel(zs.tolist(),x=xs.tolist(),y=ys.tolist(),beam_pattern=deepcopy(scene.source.beam_pattern))
                generate_at_bellhop3d_env(query,leaf/"case.env",run_type="R",sidecar_precision=17)
                input_files={p.name:sha256(p.read_bytes()).hexdigest() for p in leaf.iterdir() if p.is_file()}
                runner.run_command([str(binary),"case"],cwd=str(leaf));_raise_for_at_prt_errors(leaf/"case.prt")
                data=read_at_ray_geometry_3d(leaf/"case.ray",max_rays=controls.max_rays,
                    max_points=controls.max_path_points-points,max_array_bytes=int(controls.max_output_mib*1024**2)-array_bytes)
                if data.frequency_hz!=frequency or data.source_counts!=(len(xs),len(ys),len(zs)) or data.launch_counts!=(len(elevations),len(azimuths)):
                    raise RuntimeError("AT ray frequency/source/launch header identity changed")
                cursor=0
                for zi in range(len(zs)):
                    for xi in range(len(xs)):
                        for yi in range(len(ys)):
                            ix,iy,iz=(int(order_x[xi]),int(order_y[yi]),int(order_z[zi])) if source_index is None else source_index
                            paths=np.empty((len(azimuths),len(elevations)),object);source=None
                            for ai,azimuth in enumerate(azimuths):
                                for ei,elevation in enumerate(elevations):
                                    angle,nt,nb,xyz=data.records[cursor];cursor+=1
                                    if abs(angle-elevation)>2e-11:raise RuntimeError("AT ray launch elevation changed")
                                    expected=np.array([xs[xi],ys[yi],zs[zi]])
                                    if np.any(abs(xyz[0]-expected)>8*np.spacing(np.maximum(abs(expected),1.))):raise RuntimeError("AT ray source record changed")
                                    if source is None:source=xyz[0].copy()
                                    elif not np.array_equal(source,xyz[0]):raise RuntimeError("AT ray fan has inconsistent source coordinates")
                                    path=RayGeometryPath(xyz,float(elevation),float(azimuth),nt,nb).validate();paths[ai,ei]=path
                                    points+=len(xyz);array_bytes+=xyz.nbytes
                            for axis,index,actual in ((observed_x,ix,source[0]),(observed_y,iy,source[1])):
                                if np.isnan(axis[index]):axis[index]=actual
                                elif axis[index]!=actual:raise RuntimeError("AT ray source coordinate axis changed across fans")
                            fans[fi,ix,iy,iz]=RayGeometryFan(paths,elevations.copy(),azimuths.copy(),source).validate()
                manifest.append({"frequency_index":fi,"source_index":source_index,"input_files_sha256":input_files,
                    "ray_file_sha256":sha256((leaf/"case.ray").read_bytes()).hexdigest(),"prt_sha256":sha256((leaf/"case.prt").read_bytes()).hexdigest(),
                    "execution_input_sha256":input_fingerprint({"config":asdict(query),"run_type":"R","sidecar_precision":17})})
    if sha256(binary.read_bytes()).hexdigest()!=binary_hash or any(sha256(resources.files("pyacoustics").joinpath(name).read_bytes()).hexdigest()!=value for name,value in hashes.items()):
        raise RuntimeError("AT ray binary or sources changed during execution")
    grid=RayGeometryGrid(fans,{"frequency":np.array(scene.frequency_grid_hz),"source_x":observed_x,"source_y":observed_y,"source_depth":executed_z}).validate()
    if grid.array_bytes>controls.max_output_mib*1024**2:raise MemoryError("AT ray geometry actual array budget exceeded")
    bearings=None if scene.run_grid.bearings_deg is None else np.array(scene.run_grid.bearings_deg)
    axes=("frequency","source_x","source_y","source_depth")+(("bearing",) if bearings is not None else ())+ ("receiver_depth","range")
    return ForwardResult(model_id=model.model_id,frequency_hz=scene.frequency_hz,frequencies_hz=np.array(scene.frequency_grid_hz),
        source_x_m=observed_x,source_y_m=observed_y,source_depths_m=executed_z,receiver_depths_m=np.array(scene.run_grid.depths_m),
        ranges_m=np.array(scene.run_grid.ranges_m),bearings_deg=bearings,field_axes=axes,rays=grid,
        diagnostics={"provider":"at","ray_output_kind":"geometry-only","ray_count":grid.ray_count,"ray_point_count":grid.point_count,
            "ray_array_bytes":grid.array_bytes,"sampling":"original AT compressed/write-sampled coordinates",
            "ray_unavailable_quantities":["travel_time","path_amplitude","phase","sound_speed","dynamic_q","per_point_bounces"],
            "receiver_role":"parser/input metadata; rays are not receiver-connected eigenrays",
            "termination":"external record; no finite-domain certification","external_runs":runs},
        provenance={"interface_version":"at-ray-geometry-1","scenario_sha256":scenario_fingerprint(scenario),"execution_mode":"external-at",
            "controls":asdict(solver),"ray_output_controls":asdict(controls),"source_batch_policy":model.source_batch_policy,"manifest":manifest,
            "binaries":{"bellhop3d":{"path":str(binary),"sha256":binary_hash}},"source_sha256":hashes,
            "requested_source_x_m":sx.tolist(),"requested_source_y_m":sy.tolist(),"requested_source_depths_m":sz.tolist(),
            "source_coordinate_precision":"AT float64 x/y and float32 depth; actual source axes returned"})
