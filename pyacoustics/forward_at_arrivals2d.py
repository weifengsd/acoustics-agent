"""Original AT 2D ASCII arrivals mapped to canonical fields without rescaling."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import numpy as np
from .forward import ForwardResult,ForwardCapabilityError
from .forward_arrivals import ArrivalGrid,AXES_2D,arrival_budget_plan
from .at_arrival_records import read_at_arrivals2d
from .schema import SimulationConfig,GeometryModel,ReceiverModel


def run_at_arrivals2d(model,scenario):
    from .forward_at_bellhop import point_halo
    from .solvers.external import ExternalSolver
    from .solvers.external_io import generate_at_bellhop_env
    from .solvers.bellhop.tl_parity import _raise_for_at_prt_errors
    from .models import scenario_fingerprint,input_fingerprint
    scene=deepcopy(scenario);model._validate_scene(scene);controls=model._arrival_controls
    with np.errstate(over='ignore',under='ignore'):
        sources=np.asarray(scene.source.depths,np.float32).astype(float)
        executed_z=np.asarray(scene.run_grid.depths_m,np.float32).astype(float)
    bottom=scene.environment.bottom.depth
    for requested,actual in ((scene.source.depths,sources),(scene.run_grid.depths_m,executed_z)):
        if not np.isfinite(actual).all() or np.any(actual>=bottom) or np.any((np.asarray(requested)>0)&(actual==0)):
            raise ValueError('AT float32 arrival depth overflows or rounds onto a boundary')
    ranges,rinv=np.unique(scene.run_grid.ranges_m,return_inverse=True);depths,zinv=np.unique(executed_z,return_inverse=True)
    shape=(len(scene.frequency_grid_hz),len(sources),len(executed_z),len(scene.run_grid.ranges_m))
    budget=arrival_budget_plan(shape,controls,is_3d=False)
    plans=[(None,None,None,None)] if model.arrival_grid_policy=='literal' else [(float(z),float(r),zi,ri) for zi,z in enumerate(depths) for ri,r in enumerate(ranges)]
    runs=shape[0]*shape[1]*len(plans)
    if runs>model.max_external_runs:raise ForwardCapabilityError('AT arrival query count exceeds max_external_runs')
    box=1.1*max(ranges)
    if not np.isfinite(box):raise ValueError('AT arrival trace box cannot be represented')
    config=SimulationConfig(scene.name,scene.frequency_hz,deepcopy(scene.environment),
        GeometryModel(deepcopy(scene.source),ReceiverModel(ranges.tolist(),depths.tolist())),deepcopy(model._solver))
    if model.at_bin_path is not None and not Path(model.at_bin_path).is_dir():raise RuntimeError('Explicit AT binary directory unavailable; no path fallback')
    runner=ExternalSolver(config,bin_path=model.at_bin_path,timeout_s=model.timeout_s)
    if not runner.is_available('bellhop'):raise RuntimeError('AT Bellhop unavailable; no native fallback')
    binary=runner.bin_path/'bellhop'
    if not binary.exists():binary=binary.with_suffix('.exe')
    binary=binary.resolve();binary_hash=sha256(binary.read_bytes()).hexdigest()
    records=np.empty(shape,object);observed_r=np.full(len(ranges),np.nan);manifest=[];saturated=[]
    actual_bytes=8*int(np.prod(shape,dtype=object))+8*sum(shape)
    with TemporaryDirectory(prefix='canonical-at-arrivals2d-') as directory:
        for fi,frequency in enumerate(scene.frequency_grid_hz):
            for si,source in enumerate(sources):
                unique=np.empty((len(depths),len(ranges)),object)
                for qi,(z,r,zi,ri) in enumerate(plans):
                    leaf=Path(directory)/f'f{fi}-s{si}-q{qi}';leaf.mkdir();query=deepcopy(config);query.frequency=float(frequency)
                    query.geometry.source=deepcopy(scene.source);query.geometry.source.depths=[float(source)]
                    query_ranges = (ranges if r is None else
                        point_halo(r, model._solver.step_size, model.max_guard_points)
                        if model._solver.beam_type == 'geometric_hat_ray_centered' else np.array([r]))
                    target_range = 1 if r is not None and len(query_ranges) > 1 else 0
                    query.geometry.receivers=ReceiverModel(query_ranges.tolist(),depths.tolist() if z is None else [z])
                    generate_at_bellhop_env(query,leaf/'case.env',run_type='A',trace_range_m=box)
                    inputs={p.name:sha256(p.read_bytes()).hexdigest() for p in leaf.iterdir() if p.is_file()}
                    runner.run_command([str(binary),'case'],cwd=str(leaf));_raise_for_at_prt_errors(leaf/'case.prt')
                    if any(sha256((leaf/name).read_bytes()).hexdigest()!=value for name,value in inputs.items()):raise RuntimeError('AT arrival inputs changed during execution')
                    cap=re.search(r'Maximum\s*#\s*of arrivals\s*=\s*(\d+)',(leaf/'case.prt').read_text(),re.I)
                    if cap is None or int(cap.group(1))<1:raise RuntimeError('AT arrival capacity unavailable')
                    capacity=int(cap.group(1));raw=read_at_arrivals2d(leaf/'case.arr',max_arrivals=controls.max_arrivals,max_array_bytes=int(controls.max_output_mib*2**20))
                    if raw.frequency_hz!=frequency or raw.maximum_counts_by_source[0]>capacity:raise RuntimeError('AT arrival frequency/capacity identity invalid')
                    expected={'source_depth':np.array([source]),'receiver_depth':np.asarray(query.geometry.receivers.depths),'range':np.asarray(query.geometry.receivers.ranges)}
                    for name,value in expected.items():
                        actual=raw.coordinates[name]
                        if name.endswith('depth'):actual=actual.astype(np.float32).astype(float)
                        if actual.shape!=value.shape or not np.allclose(actual,value,rtol=0,atol=32*np.spacing(np.maximum(abs(value),1.))):
                            raise RuntimeError(f'AT arrival {name} identity changed')
                    indices=np.arange(len(ranges)) if r is None else np.array([ri])
                    positions=raw.coordinates['range'] if r is None else raw.coordinates['range'][target_range:target_range+1]
                    if np.any(np.isfinite(observed_r[indices])&(observed_r[indices]!=positions)):raise RuntimeError('Arrival ranges changed across executions')
                    observed_r[indices]=positions
                    if r is None:unique[:]=raw.records[0]
                    else:unique[zi,ri]=raw.records[0,0,target_range]
                    manifest.append({'frequency_index':fi,'source_index':si,'query_receiver_indices':None if r is None else [zi,ri],
                        'backend_capacity_per_cell':capacity,'input_sha256':inputs,
                        'query_ranges_m':query_ranges.tolist(),'target_range_indices':list(range(len(ranges))) if r is None else [target_range],
                        'execution_input_sha256':input_fingerprint(asdict(query)),
                        'arr_sha256':sha256((leaf/'case.arr').read_bytes()).hexdigest(),'prt_sha256':sha256((leaf/'case.prt').read_bytes()).hexdigest()})
                    checked = np.ndindex(raw.records.shape[1:]) if r is None else [(0,target_range)]
                    for uz,ur in checked:
                        if raw.records[0,uz,ur].count>=capacity:
                            target_z=uz if z is None else zi;target_r=ur if r is None else ri
                            saturated.extend([fi,si,int(iz),int(ir)] for iz in np.flatnonzero(zinv==target_z) for ir in np.flatnonzero(rinv==target_r))
                records[fi,si]=unique[zinv][:,rinv]
                actual_bytes+=sum(p.count*72 for p in records[fi,si].flat)
                if actual_bytes>controls.max_output_mib*2**20:raise MemoryError('AT 2D arrival actual arrays exceed delivery budget')
    if sha256(binary.read_bytes()).hexdigest()!=binary_hash:raise RuntimeError('AT arrival executable changed during execution')
    coords={'frequency':np.array(scene.frequency_grid_hz),'source_depth':sources,'receiver_depth':executed_z,'range':observed_r[rinv]}
    spreading = ('point source; 1/sqrt(range) factor already applied' if model._solver.source_type == 'point'
                 else 'line source; original 4*sqrt(pi) factor already applied')
    grid=ArrivalGrid(records,AXES_2D,coords,'original AT rectangular ASCII coefficient; '+spreading,
        'original reflection/caustic phase in coefficient; original carrier and loss in complex delay_s',controls.max_arrivals)
    possibly_truncated = sorted({tuple(index) for index in saturated + grid.possibly_truncated_cells})
    return ForwardResult(model.model_id,scene.frequency_hz,sources,executed_z,coords['range'],arrivals=grid,
        frequencies_hz=coords['frequency'],field_axes=AXES_2D,
        diagnostics={'provider':'at','external_runs':runs,'arrival_grid_policy':model.arrival_grid_policy,'arrival_budget_plan':budget,
            'arrival_actual_array_bytes':actual_bytes,'arrival_path_count':int(grid.counts.sum()),
            'arrival_backend_saturated_cells':saturated,'arrival_possibly_truncated_cells':[list(index) for index in possibly_truncated],
            'arrival_grouping':'original AT; delivery cap rejects, no truncation or native substitution'},
        provenance={'interface_version':'at-arrivals2d-1','execution_mode':'external-at','scenario_sha256':scenario_fingerprint(scenario),
            'controls':asdict(model._solver),'arrival_controls':asdict(controls),'arrival_grid_policy':model.arrival_grid_policy,'manifest':manifest,
            'binary':{'path':str(binary),'sha256':binary_hash},'trace_range_m':box,
            'requested_source_depths_m':list(scene.source.depths),'requested_receiver_depths_m':list(scene.run_grid.depths_m),
            'depth_coordinate_precision':'AT float32 reconstructed from ASCII; actual axes returned',
            'amplitude_mapping':'raw coefficient retained; no repeated spreading, conjugation or fitted gain/phase'})
