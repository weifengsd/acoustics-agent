"""Original AT ASCII arrival coefficients mapped to canonical full 3D axes."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from importlib import resources
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import numpy as np
from .forward import ForwardResult,ForwardCapabilityError
from .forward3d import validate_bellhop3d_scene
from .forward_arrivals import ArrivalGrid,AXES_3D,arrival_budget_plan
from .at_arrival_records import read_at_arrivals3d
from .schema import SimulationConfig,GeometryModel,ReceiverModel,SourceModel


def run_at_arrivals3d(model,scenario):
    from .forward_at_bellhop3d import _validate_at_environment
    from .models import scenario_fingerprint,input_fingerprint
    from .solvers.external import ExternalSolver
    from .solvers.external_io import generate_at_bellhop3d_env
    from .solvers.bellhop.tl_parity import _raise_for_at_prt_errors
    scene=deepcopy(scenario);solver=deepcopy(model._solver);controls=model._arrival_controls
    sx,sy,sz=validate_bellhop3d_scene(scene,solver)
    if not isinstance(scene.name,str) or not scene.name or any(c in scene.name for c in "\n\r'\x00"):
        raise ValueError("AT arrival title must be a nonempty unquoted single line")
    bottom=_validate_at_environment(scene,sx,sy,sz)
    requested_depths=np.asarray(scene.run_grid.depths_m)
    with np.errstate(over='ignore',under='ignore'):
        executed_z=sz.astype(np.float32).astype(float);executed_depths=requested_depths.astype(np.float32).astype(float)
    for requested,actual in ((sz,executed_z),(requested_depths,executed_depths)):
        if np.any(requested<0) or np.any(requested>bottom) or not np.isfinite(actual).all() or np.any(actual<0) or np.any(actual>bottom):
            raise ValueError("AT arrival depth is outside nominal water or overflows float32")
        if np.any((requested>0)&(actual==0)) or np.any((requested<bottom)&(actual>=bottom)):
            raise ValueError("AT arrival interior depth rounds onto a nominal boundary")
    ranges,r_inverse=np.unique(scene.run_grid.ranges_m,return_inverse=True)
    depths,z_inverse=np.unique(executed_depths,return_inverse=True)
    bearings,t_inverse=np.unique(scene.run_grid.bearings_deg,return_inverse=True)
    shape=(len(scene.frequency_grid_hz),len(sx),len(sy),len(sz),len(scene.run_grid.bearings_deg),len(requested_depths),len(scene.run_grid.ranges_m))
    budget=arrival_budget_plan(shape,controls,is_3d=True)
    runs=shape[0] if model.source_batch_policy=="literal" else int(np.prod(shape[:4],dtype=object))
    if runs>model.max_external_runs:raise ForwardCapabilityError("AT arrival external-run count exceeds max_external_runs")
    solver.box_x=1.1*max(ranges) if solver.box_x is None else solver.box_x
    solver.box_y=solver.box_x if solver.box_y is None else solver.box_y;solver.box_z=1e30 if solver.box_z is None else solver.box_z
    if not all(np.isfinite(value) and value>0 for value in (solver.box_x,solver.box_y,solver.box_z)) or np.any(executed_z>solver.box_z):
        raise ValueError("AT arrival trace box is invalid or excludes a source")
    solver.receiver_bearings=bearings.tolist()
    config=SimulationConfig(scene.name,scene.frequency_hz,deepcopy(scene.environment),GeometryModel(deepcopy(scene.source),
        ReceiverModel(ranges.tolist(),depths.tolist(),bearings_deg=bearings.tolist())),solver)
    if model.at_bin_path is not None and not Path(model.at_bin_path).is_dir():raise RuntimeError("Explicit AT binary directory unavailable; no fallback")
    runner=ExternalSolver(config,bin_path=model.at_bin_path,timeout_s=model.timeout_s)
    if not runner.is_available('bellhop3d'):raise RuntimeError("AT Bellhop3D unavailable; no fallback")
    binary=runner.bin_path/'bellhop3d'
    if not binary.exists():binary=binary.with_suffix('.exe')
    binary=binary.resolve();binary_hash=sha256(binary.read_bytes()).hexdigest()
    sources=['forward_at_arrivals3d.py','at_arrival_records.py','forward_at_bellhop3d.py','forward3d.py','forward_arrivals.py','solvers/external_io.py']
    hashes={name:sha256(resources.files('pyacoustics').joinpath(name).read_bytes()).hexdigest() for name in sources}
    records=np.empty(shape,object);observed_x=np.full(len(sx),np.nan);observed_y=np.full(len(sy),np.nan)
    observed_ranges = np.full(len(ranges),np.nan)
    backend_cap_cells = []
    xorder,yorder,sorder=(np.argsort(axis,kind='stable') for axis in (sx,sy,executed_z))
    xinv,yinv,sinv=(np.argsort(order) for order in (xorder,yorder,sorder))
    plans=[None] if model.source_batch_policy=='literal' else list(np.ndindex(len(sx),len(sy),len(sz)))
    actual_bytes=8*int(np.prod(shape,dtype=object))+8*sum(shape);manifest=[]
    with TemporaryDirectory(prefix='canonical-at-arrivals-') as directory:
        for fi,frequency in enumerate(scene.frequency_grid_hz):
            for qi,source_index in enumerate(plans):
                leaf=Path(directory)/f'f{fi}-q{qi}';leaf.mkdir();query=deepcopy(config);query.frequency=float(frequency)
                if source_index is None:xs,ys,zs=sx[xorder],sy[yorder],executed_z[sorder]
                else:
                    ix,iy,iz=source_index;xs,ys,zs=sx[ix:ix+1],sy[iy:iy+1],executed_z[iz:iz+1]
                query.geometry.source=SourceModel(zs.tolist(),x=xs.tolist(),y=ys.tolist(),beam_pattern=deepcopy(scene.source.beam_pattern))
                generate_at_bellhop3d_env(query,leaf/'case.env',run_type='A',sidecar_precision=17)
                inputs={p.name:sha256(p.read_bytes()).hexdigest() for p in leaf.iterdir() if p.is_file()}
                runner.run_command([str(binary),'case'],cwd=str(leaf));_raise_for_at_prt_errors(leaf/'case.prt')
                if any(sha256((leaf/name).read_bytes()).hexdigest()!=value for name,value in inputs.items()):
                    raise RuntimeError("AT arrival inputs changed during execution")
                cap_match=re.search(r'Maximum\s*#\s*of arrivals\s*=\s*(\d+)',(leaf/'case.prt').read_text(),re.I)
                if cap_match is None or int(cap_match.group(1))<1:
                    raise RuntimeError("AT arrival backend capacity is unavailable")
                backend_cap=int(cap_match.group(1))
                raw=read_at_arrivals3d(leaf/'case.arr',max_arrivals=controls.max_arrivals,max_array_bytes=int(controls.max_output_mib*1024**2))
                if np.any(raw.maximum_counts_by_source>backend_cap):
                    raise RuntimeError("AT arrival records exceed reported backend capacity")
                if raw.frequency_hz!=frequency:raise RuntimeError("AT arrival frequency identity changed")
                expected={'source_x':xs,'source_y':ys,'source_depth':zs,'bearing':bearings,'receiver_depth':depths,'range':ranges}
                for name,value in expected.items():
                    actual=raw.coordinates[name]
                    if name in {'source_depth','receiver_depth'}:
                        actual=actual.astype(np.float32).astype(float)
                    if actual.shape!=value.shape or not np.allclose(actual,value,rtol=0,atol=8*np.spacing(np.maximum(abs(value),1.))):
                        raise RuntimeError(f"AT arrival {name} coordinate identity changed")
                for axis,index,value in ((observed_x,np.arange(len(sx)) if source_index is None else [source_index[0]],raw.coordinates['source_x'][xinv] if source_index is None else raw.coordinates['source_x']),
                                         (observed_y,np.arange(len(sy)) if source_index is None else [source_index[1]],raw.coordinates['source_y'][yinv] if source_index is None else raw.coordinates['source_y'])):
                    for target,item in zip(index,value):
                        if np.isnan(axis[target]):axis[target]=item
                        elif axis[target]!=item:raise RuntimeError("AT arrival source axis changed across executions")
                if np.any(np.isfinite(observed_ranges)&(observed_ranges!=raw.coordinates['range'])):
                    raise RuntimeError("AT arrival receiver range changed across executions")
                observed_ranges[:]=raw.coordinates['range']
                mapped=raw.records[:, :, :, t_inverse][:, :, :, :, z_inverse][:, :, :, :, :, r_inverse]
                if source_index is None:records[fi]=mapped[xinv][:,yinv][:,:,sinv]
                else:records[(fi,)+source_index]=mapped[0,0,0]
                for record in (records[fi].flat if source_index is None else records[(fi,)+source_index].flat):actual_bytes+=record.count*88
                if actual_bytes>controls.max_output_mib*1024**2:raise MemoryError("Canonical AT arrival actual array budget exceeded")
                for local_index in np.ndindex(records[fi].shape if source_index is None else records[(fi,)+source_index].shape):
                    index=(fi,)+local_index if source_index is None else (fi,)+source_index+local_index
                    if records[index].count>=backend_cap:backend_cap_cells.append(list(index))
                manifest.append({'frequency_index':fi,'source_index':source_index,'input_files_sha256':inputs,
                    'arr_sha256':sha256((leaf/'case.arr').read_bytes()).hexdigest(),'prt_sha256':sha256((leaf/'case.prt').read_bytes()).hexdigest(),
                    'maximum_counts_by_source':raw.maximum_counts_by_source.tolist(),
                    'backend_capacity_per_cell':backend_cap,
                    'execution_input_sha256':input_fingerprint({'config':asdict(query),'run_type':'A','sidecar_precision':17})})
    if sha256(binary.read_bytes()).hexdigest()!=binary_hash or any(sha256(resources.files('pyacoustics').joinpath(name).read_bytes()).hexdigest()!=value for name,value in hashes.items()):
        raise RuntimeError("AT arrival binary or provider sources changed during execution")
    coordinates={'frequency':np.array(scene.frequency_grid_hz),'source_x':observed_x,'source_y':observed_y,'source_depth':executed_z,
        'bearing':np.array(scene.run_grid.bearings_deg),'receiver_depth':executed_depths,'range':observed_ranges[r_inverse]}
    arrivals=ArrivalGrid(records,AXES_3D,coordinates,'original AT full-3D ASCII arrival coefficient; geometric factor already applied',
        'original complex reflection/caustic coefficient; carrier and volume loss remain in complex delay_s',controls.max_arrivals)
    return ForwardResult(model_id=model.model_id,frequency_hz=scene.frequency_hz,frequencies_hz=coordinates['frequency'],source_x_m=observed_x,
        source_y_m=observed_y,source_depths_m=executed_z,receiver_depths_m=executed_depths,ranges_m=coordinates['range'],bearings_deg=coordinates['bearing'],
        field_axes=AXES_3D,arrivals=arrivals,diagnostics={'provider':'at','arrival_budget_plan':budget,'arrival_actual_array_bytes':actual_bytes,
            'arrival_path_count':int(sum(record.count for record in records.flat)),'arrival_grouping':'original AT backend; output cap is admission, no truncation',
            'arrival_possibly_truncated_cells':sorted({tuple(i) for i in arrivals.possibly_truncated_cells+backend_cap_cells}),
            'arrival_backend_saturated_cells':backend_cap_cells,
            'budget_scope':'canonical/parsed arrival arrays; excludes Python objects, parser workspace and external AT work arrays/RSS',
            'external_runs':runs},
        provenance={'interface_version':'at-arrivals3d-1','execution_mode':'external-at','scenario_sha256':scenario_fingerprint(scenario),
            'controls':asdict(solver),'arrival_controls':asdict(controls),'source_batch_policy':model.source_batch_policy,'manifest':manifest,
            'binaries':{'bellhop3d':{'path':str(binary),'sha256':binary_hash}},'source_sha256':hashes,
            'requested_source_depths_m':sz.tolist(),'requested_receiver_depths_m':requested_depths.tolist(),
            'depth_precision':'AT float32; executed axes returned','amplitude_mapping':'raw coefficient retained; no re-scaling/conjugation/fitted gain or phase'})
