"""Small, deterministic manual examples. Not a physics certification suite.

Run from any directory after installing the checkout:
  python /path/to/repo/examples/manual/run_examples.py --case all --output /tmp/acoustics-demo
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from pyacoustics.forward import ForwardOutput, ForwardRequest, ForwardScenario, NativeBellhopForwardModel
from pyacoustics.forward3d import NativeBellhop3DForwardModel
from pyacoustics.models import create_forward_model
from pyacoustics.schema import (BellhopConfig, Bellhop3DConfig, BoundaryCondition, EnvironmentModel,
    GeometryModel, ReceiverModel, SimulationConfig, SourceModel, SSPLayer, SSPModel)


def small_config():
    return SimulationConfig('manual-small-water', 200.,
        EnvironmentModel(SSPModel([SSPLayer(0.,1500.),SSPLayer(200.,1500.)],type='c-linear'),
                         BoundaryCondition('rigid',depth=200.)),
        GeometryModel(SourceModel([100.]),ReceiverModel([100.,200.],[50.,100.])),
        BellhopConfig((-10.,10.),num_beams=21,step_size=5.,beam_type='geometric_hat'))


def field2d(out):
    config=small_config()
    result=NativeBellhopForwardModel(config.solver).run(
        ForwardScenario.from_simulation_config(config),ForwardRequest.coherent_field())
    result.validate()
    assert result.pressure.shape==(1,2,2) and np.isfinite(result.pressure).all()
    np.savez(out/'field2d.npz',pressure=result.pressure,tl_db=result.transmission_loss_db,
             ranges_m=config.geometry.receivers.ranges,depths_m=config.geometry.receivers.depths)
    return {'shape':list(result.pressure.shape),'axes':list(result.field_axes),'finite':True,
            'scope':'API smoke only; 21 beams and 2x2 receiver samples are not convergence evidence'}


def paths(out):
    config=small_config();config.geometry.receivers.depths=[100.];config.solver.num_beams=5
    request=ForwardRequest(frozenset({ForwardOutput.ARRIVALS,ForwardOutput.RAYS}))
    result=NativeBellhopForwardModel(config.solver).run(ForwardScenario.from_simulation_config(config),request)
    result.validate(request)
    record=result.arrivals.records[0,0,0,0]
    np.testing.assert_allclose(record.delays_s,[100./1500.],rtol=1e-12,atol=1e-14)
    np.savez(out/'paths.npz',delays_s=record.delays_s,amplitudes=record.amplitudes,
             counts=result.arrivals.counts)
    return {'arrival_axes':list(result.arrivals.axes),'shape':list(result.arrivals.records.shape),
            'first_receiver_paths':int(record.count),'first_delay_s':float(record.delays_s[0].real),
            'ray_container':type(result.rays).__name__,'scope':'homogeneous direct-path check; not all-angle completeness'}


def field3d(out):
    config=small_config();config.geometry.receivers.bearings_deg=[-10.,10.]
    config.solver=Bellhop3DConfig((-10.,10.),(-30.,30.),num_elevation_beams=5,num_azimuth_beams=5,step_size=5.)
    result=NativeBellhop3DForwardModel(config.solver).run(
        ForwardScenario.from_simulation_config(config),ForwardRequest.coherent_field())
    result.validate();assert result.pressure.shape==(1,1,1,1,2,2,2)
    assert np.isfinite(result.pressure).all() and np.linalg.norm(result.pressure)>0
    np.savez(out/'field3d.npz',pressure=result.pressure,tl_db=result.transmission_loss_db)
    return {'shape':list(result.pressure.shape),'axes':list(result.field_axes),'finite':True,
            'scope':'seven-axis API smoke; not strict 3D oracle certification'}


def modes(out):
    config=small_config();config.environment.bottom=BoundaryCondition('acousto-elastic',depth=200.,c_p=1800.,density=2.,c_s=0.)
    scene=ForwardScenario.from_simulation_config(config)
    result=create_forward_model('kraken',depth_step_m=2.,max_modes=20).run(
        scene,ForwardRequest(frozenset({ForwardOutput.MODES})))
    profile=result.modes.profiles[0][0]
    assert profile.mode_count>0 and np.isfinite(profile.eigenfunctions).all()
    np.savez(out/'modes.npz',k_1pm=profile.wavenumbers_1pm,
             eigenfunctions=profile.eigenfunctions,depths_m=profile.depths_m)
    return {'axes':list(result.modes.axes),'mode_count':int(profile.mode_count),
            'eigenfunction_shape':list(profile.eigenfunctions.shape),'spectrum_status':profile.spectrum_status,
            'scope':'bounded discrete modal table; complete spectrum unverified'}


def batch(out):
    from pyacoustics.experiments import ForwardExperimentSample,run_native_bellhop_batch
    samples=[ForwardExperimentSample.from_profile(sample_id=f'water-{c:.0f}',
        ssp_layers=[SSPLayer(0.,c),SSPLayer(200.,c)],
        bottom=BoundaryCondition('rigid',depth=200.),frequency_hz=200.,source_depths_m=[100.],
        receiver_depths_m=[50.,100.],ranges_m=[100.,200.],
        bellhop=BellhopConfig((-10.,10.),num_beams=21,step_size=5.,beam_type='geometric_hat'),
        metadata={'purpose':'manual smoke; not uncertainty inference'}) for c in [1500.,1510.]]
    results=run_native_bellhop_batch(samples)
    for name,result in results.items():
        assert result.pressure.shape==(1,2,2) and np.isfinite(result.pressure).all()
        np.savez(out/f'{name}.npz',pressure=result.pressure,tl_db=result.transmission_loss_db)
        (out/f'{name}-provenance.json').write_text(json.dumps(result.provenance,ensure_ascii=False,indent=2,default=str)+'\n')
    return {'samples':list(results),'scope':'two deterministic inputs; no random sampling or statistical aggregation'}


def cli(out):
    import yaml
    config=small_config()
    # Use a small literal YAML schema supported by ConfigLoader.
    data={'project':config.project,'frequency':200.,'environment':{'ssp':{'type':'c-linear','data':[{'depth':0.,'c':1500.},{'depth':200.,'c':1500.}]},'bottom':{'type':'rigid','depth':200.}},'geometry':{'source':{'depths':[100.]},'receivers':{'ranges':[100.,200.],'depths':[50.,100.]}},'solver':{'type':'bellhop','angles':[-10.,10.],'num_beams':21,'step_size':5.,'beam_type':'geometric_hat'}}
    path=out/'small.yaml';path.write_text(yaml.safe_dump(data,sort_keys=False))
    command=[sys.executable,'-m','pyacoustics.cli','run',str(path),'--ray-output',str(out/'small.ray'),'--tl-output',str(out/'small-tl.png')]
    run=subprocess.run(command,cwd=out,capture_output=True,text=True,timeout=120)
    (out/'cli.log').write_text(run.stdout+run.stderr)
    if run.returncode:raise RuntimeError(run.stdout+run.stderr)
    assert (out/'small.ray').stat().st_size>0 and (out/'small-tl.png').stat().st_size>0
    return {'command':command,'returncode':run.returncode,'outputs':['small.yaml','small.ray','small-tl.png'],'scope':'CLI plus Simulation and plotting smoke'}


CASES={'field2d':field2d,'paths':paths,'field3d':field3d,'modes':modes,'batch':batch,'cli':cli}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',choices=['all',*CASES],default='all');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);records={}
    for name in CASES if a.case=='all' else [a.case]:
        t=time.perf_counter();records[name]=CASES[name](out);records[name]['elapsed_s']=round(time.perf_counter()-t,4);print(name,records[name],flush=True)
    (out/'verification.json').write_text(json.dumps({'python':sys.version,'cases':records},ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
