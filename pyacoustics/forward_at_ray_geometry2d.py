"""Original Bellhop 2D R executions with typed, geometry-only results."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .forward import ForwardResult, ForwardCapabilityError
from .forward_ray_geometry2d import RayGeometryPath2D, RayGeometryFan2D, RayGeometryGrid2D, read_at_ray_geometry_2d
from .schema import SimulationConfig, GeometryModel, ReceiverModel


def ray_geometry2d_admission(model, scene):
    controls = model._ray_output_controls
    if not np.isfinite(controls.max_output_mib*2**20):
        raise ValueError('AT 2D ray byte limit cannot be represented; reject before execution')
    fans = len(scene.frequency_grid_hz) * len(scene.source.depths)
    rays = fans * model._solver.num_beams
    # Fan/path pointer arrays, launch/source vectors, grid coordinates and the
    # mandatory source point per ray. Trace workspaces/Python objects excluded.
    minimum_bytes = (8*(len(scene.frequency_grid_hz)+len(scene.source.depths)) + fans*24 + rays*32)
    if rays > controls.max_rays or rays > controls.max_path_points:
        raise ForwardCapabilityError('AT 2D ray source/launch count exceeds output controls before execution')
    if minimum_bytes > controls.max_output_mib*2**20:
        raise MemoryError('AT 2D ray minimum array budget exceeded before execution')
    if scene.source.beam_pattern is not None:
        from .solvers.source_pattern import source_beam_pattern_amplitudes
        angles = np.linspace(*model._solver.angles, model._solver.num_beams)
        with np.errstate(under='ignore',over='ignore',invalid='ignore'):
            amplitudes = source_beam_pattern_amplitudes(scene.source.beam_pattern, angles)
        if not np.isfinite(amplitudes).all() or np.any(amplitudes <= 0):
            raise ForwardCapabilityError('Original AT omits zero-amplitude launches; a complete geometry fan requires finite positive launch amplitudes')
    return {'rays':rays, 'runs':fans, 'minimum_array_bytes':minimum_bytes}


def run_at_ray_geometry2d(model, scenario):
    from .models import scenario_fingerprint, input_fingerprint
    from .solvers.external import ExternalSolver
    from .solvers.external_io import generate_at_bellhop_env
    from .solvers.bellhop.tl_parity import _raise_for_at_prt_errors
    scene = deepcopy(scenario); model._validate_scene(scene)
    plan = ray_geometry2d_admission(model, scene); controls = model._ray_output_controls
    if plan['runs'] > model.max_external_runs: raise ForwardCapabilityError('AT 2D ray external-run count exceeds controls')
    with np.errstate(over='ignore', under='ignore'):
        sources = np.asarray(scene.source.depths, np.float32).astype(float)
        depths = np.asarray(scene.run_grid.depths_m, np.float32).astype(float)
    for requested, actual in ((scene.source.depths, sources), (scene.run_grid.depths_m, depths)):
        if not np.isfinite(actual).all() or np.any(actual >= scene.environment.bottom.depth) or np.any((np.asarray(requested)>0)&(actual==0)):
            raise ValueError('AT float32 ray depth overflows or rounds onto a boundary')
    box = 1.1*max(scene.run_grid.ranges_m)
    if not np.isfinite(box): raise ValueError('AT ray trace box is not representable')
    config = SimulationConfig(scene.name, scene.frequency_hz, deepcopy(scene.environment),
        GeometryModel(deepcopy(scene.source), ReceiverModel(np.unique(scene.run_grid.ranges_m).tolist(), np.unique(depths).tolist())), deepcopy(model._solver))
    if model.at_bin_path is not None and not Path(model.at_bin_path).is_dir(): raise RuntimeError('Explicit AT binary directory unavailable; no path fallback')
    runner = ExternalSolver(config, bin_path=model.at_bin_path, timeout_s=model.timeout_s)
    if not runner.is_available('bellhop'): raise RuntimeError('AT Bellhop unavailable; no native fallback')
    binary = runner.bin_path/'bellhop'
    if not binary.exists(): binary = binary.with_suffix('.exe')
    binary = binary.resolve(); binary_hash = sha256(binary.read_bytes()).hexdigest()
    fans = np.empty((len(scene.frequency_grid_hz), len(sources)), object)
    # Path-point bytes are charged by the reader; all fixed arrays are admitted
    # first. Canonical angles retain the actual degree values from the R file.
    points = 0; fixed_bytes = plan['minimum_array_bytes'] - plan['rays']*16
    manifest = []; expected_angles = np.linspace(*model._solver.angles, model._solver.num_beams)
    with TemporaryDirectory(prefix='canonical-at-rays2d-') as directory:
        for fi, frequency in enumerate(scene.frequency_grid_hz):
            for si, source in enumerate(sources):
                leaf = Path(directory)/f'f{fi}-s{si}'; leaf.mkdir(); query = deepcopy(config); query.frequency = float(frequency)
                query.geometry.source.depths = [float(source)]
                generate_at_bellhop_env(query, leaf/'case.env', run_type='R', trace_range_m=box)
                inputs = {p.name:sha256(p.read_bytes()).hexdigest() for p in leaf.iterdir() if p.is_file()}
                runner.run_command([str(binary), 'case'], cwd=str(leaf)); _raise_for_at_prt_errors(leaf/'case.prt')
                if any(sha256((leaf/name).read_bytes()).hexdigest()!=value for name,value in inputs.items()): raise RuntimeError('AT ray inputs changed during execution')
                if controls.max_path_points-points < model._solver.num_beams or int(controls.max_output_mib*2**20)-fixed_bytes-points*16 < model._solver.num_beams*16:
                    raise MemoryError('AT 2D ray output budget exhausted before decoding next fan')
                data = read_at_ray_geometry_2d(leaf/'case.ray', max_rays=controls.max_rays,
                    max_points=controls.max_path_points-points, max_array_bytes=int(controls.max_output_mib*2**20)-fixed_bytes-points*16)
                if data.frequency_hz != frequency or data.source_counts != (1,1,1) or data.launch_counts != (model._solver.num_beams,1):
                    raise RuntimeError('AT ray frequency/source/launch header identity changed')
                paths = np.empty(model._solver.num_beams, object); angles = np.array([r[0] for r in data.records])
                if not np.allclose(angles, expected_angles, rtol=0, atol=2e-11): raise RuntimeError('AT ray launch declinations changed')
                for i, (angle, top, bottom, rz) in enumerate(data.records):
                    expected_source = np.array([0., source])
                    if not np.array_equal(rz[0], expected_source): raise RuntimeError('AT 2D ray source identity changed')
                    paths[i] = RayGeometryPath2D(rz, angle, top, bottom).validate(); points += len(rz)
                fans[fi,si] = RayGeometryFan2D(paths, angles, np.array([0.,source])).validate()
                manifest.append({'frequency_index':fi,'source_index':si,'input_sha256':inputs,
                    'execution_input_sha256':input_fingerprint({'config':asdict(query),'run_type':'R','trace_range_m':box}),
                    'ray_sha256':sha256((leaf/'case.ray').read_bytes()).hexdigest(),'prt_sha256':sha256((leaf/'case.prt').read_bytes()).hexdigest()})
    if sha256(binary.read_bytes()).hexdigest() != binary_hash: raise RuntimeError('AT ray executable changed during execution')
    grid = RayGeometryGrid2D(fans, {'frequency':np.array(scene.frequency_grid_hz),'source_depth':sources}).validate()
    if grid.array_bytes > controls.max_output_mib*2**20: raise MemoryError('AT 2D ray actual array budget exceeded')
    return ForwardResult(model.model_id, scene.frequency_hz, sources, depths, np.array(scene.run_grid.ranges_m),
        rays=grid, frequencies_hz=np.array(scene.frequency_grid_hz), field_axes=('frequency','source_depth','receiver_depth','range'),
        diagnostics={'provider':'at','ray_output_kind':'geometry-only','ray_count':grid.ray_count,'ray_point_count':grid.point_count,
            'ray_array_bytes':grid.array_bytes,'ray_budget_plan':plan,'external_runs':plan['runs'],
            'ray_unavailable_quantities':['travel_time','path_amplitude','phase','sound_speed','dynamic_q','per_point_bounces'],
            'receiver_role':'input metadata; trajectories are not receiver-connected eigenrays',
            'sampling':'original AT write-sampled range/depth coordinates','termination':'external record; finite-domain-not-certified'},
        provenance={'interface_version':'at-rays2d-1','execution_mode':'external-at','scenario_sha256':scenario_fingerprint(scenario),
            'controls':asdict(model._solver),'ray_output_controls':asdict(controls),'manifest':manifest,
            'binary':{'path':str(binary),'sha256':binary_hash},'trace_range_m':box,
            'requested_source_depths_m':list(scene.source.depths),'requested_receiver_depths_m':list(scene.run_grid.depths_m),
            'source_coordinate_precision':'actual AT float32 source depth; original degree-based launch records'})
