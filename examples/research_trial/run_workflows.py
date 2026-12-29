"""Three local scientific workflows with explicit evidence limits.
Install acoustics-agent, then run this file from any directory:
  python run_workflows.py --case all --output /tmp/acoustics-workflows
These examples do not certify an open Pekeris continuum or general 3D physics.
"""
from pathlib import Path
from dataclasses import asdict
import argparse,json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pyacoustics.schema import (SimulationConfig,EnvironmentModel,SSPModel,SSPLayer,BoundaryCondition,GeometryModel,SourceModel,ReceiverModel,BellhopConfig,KrakenConfig)
from pyacoustics.forward import ForwardScenario,ForwardRequest,ForwardOutput,NativeBellhopForwardModel
from pyacoustics.models import create_forward_model


def direct_config():
 return SimulationConfig('direct-path scientific workflow',200.,EnvironmentModel(SSPModel([SSPLayer(0.,1500.),SSPLayer(200.,1500.)],type='c-linear'),BoundaryCondition('rigid',depth=200.)),GeometryModel(SourceModel([100.]),ReceiverModel([100.,200.],[100.])),BellhopConfig((-10.,10.),num_beams=5,step_size=5.,beam_type='geometric_hat'))


def save_context(out,name,c,result):
 import pyacoustics
 payload={'input':asdict(c),'field_axes':result.field_axes,'provenance':result.provenance,'diagnostics':result.diagnostics,'installed_module':pyacoustics.__file__,'units':{'ranges':'m','depths':'m','frequency':'Hz','delay':'s','TL':'dB; see source reference'},'scope':'Frozen simple scenario only; see verification.json'}
 (out/f'{name}-context.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else str(x))+'\n')


def run_field(out):
 c=direct_config();s=ForwardScenario.from_simulation_config(c);r=NativeBellhopForwardModel(c.solver).run(s,ForwardRequest.coherent_field());r.validate();assert r.pressure.shape==(1,1,2) and np.isfinite(r.pressure).all()
 np.savez(out/'field2d.npz',pressure=r.pressure,tl_db=r.transmission_loss_db,ranges_m=c.geometry.receivers.ranges,depths_m=c.geometry.receivers.depths);save_context(out,'field2d',c,r)
 fig,ax=plt.subplots(figsize=(6.8,3.8));ax.plot(c.geometry.receivers.ranges,r.transmission_loss_db[0,0],'o-');ax.set(xlabel='Range (m)',ylabel='TL (dB)',title='Two-point direct-path workflow (not a dense TL map)');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'field2d.png',dpi=150);plt.close(fig)
 return {'passed':True,'evidence':'B01 paired beam/step convergence in research_trial report','output_axes':r.field_axes,'scope':'small compatible-adapter direct field; only two original receivers'}


def run_paths(out):
 c=direct_config();req=ForwardRequest(frozenset({ForwardOutput.ARRIVALS,ForwardOutput.RAYS}));r=NativeBellhopForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c),req);r.validate(req)
 delays=[];amplitudes=[]
 for i,distance in enumerate(c.geometry.receivers.ranges):
  cell=r.arrivals.records[0,0,0,i];assert cell.count==1;np.testing.assert_allclose(cell.delays_s,[distance/1500.],rtol=1e-12,atol=1e-14);np.testing.assert_allclose(cell.amplitudes,[1/distance],rtol=1e-12);delays.append(cell.delays_s[0]);amplitudes.append(cell.amplitudes[0])
 np.savez(out/'paths.npz',delays_s=delays,amplitudes=amplitudes,ranges_m=c.geometry.receivers.ranges);save_context(out,'paths',c,r)
 fig,ax=plt.subplots(figsize=(6.8,3.8));ax.plot(c.geometry.receivers.ranges,np.real(delays),'o',label='Computed');ax.plot(c.geometry.receivers.ranges,np.array(c.geometry.receivers.ranges)/1500.,'--',label='Analytic r/c');ax.set(xlabel='Range (m)',ylabel='Travel time (s)',title='B01 exact direct-path timing');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'paths.png',dpi=150);plt.close(fig)
 return {'passed':True,'evidence':'exact r/c and1/r assertions, not same-backend agreement','arrival_axes':r.arrivals.axes,'ray_container':type(r.rays).__name__,'scope':'raw compatible ray list; not all path families or typed3D rays'}


def image_reference(k,r,z,n=256):
 result=np.zeros((len(z),len(r)),complex)
 for j in range(-n,n+1):
  a=np.sqrt(r[None,:]**2+(z[:,None]-37.-200*j)**2);b=np.sqrt(r[None,:]**2+(z[:,None]+37.-200*j)**2);result-=np.exp(1j*k*a)/a-np.exp(1j*k*b)/b
 return result


def run_modes(out):
 ranges=np.array([1.,2.,10.,50.,200.]);depths=np.array([18.,37.,63.]);c=SimulationConfig('closed-guide scientific workflow',100.,EnvironmentModel(SSPModel([SSPLayer(0.,1500.,attenuation=.65),SSPLayer(100.,1500.,attenuation=.65)]),BoundaryCondition('vacuum',depth=100.)),GeometryModel(SourceModel([37.]),ReceiverModel(ranges.tolist(),depths.tolist())),KrakenConfig(n_mesh_points=4096,mesh_multiplier=[1,2],closed_depth_modes=256,radial_transform='hankel'))
 req=ForwardRequest(ForwardRequest.coherent_field().outputs|{ForwardOutput.MODES});r=create_forward_model('kraken',solver=c.solver).run(ForwardScenario.from_simulation_config(c),req);r.validate(req);p=r.pressure[0,0];profile=r.modes.profiles[0][0]
 k=2*np.pi*100/1500+1j*.65*np.log(10)/20*100/1500;reference=image_reference(k,ranges,depths);error=float(np.linalg.norm(p-reference)/np.linalg.norm(reference));delta=abs(-20*np.log10(abs(p))+20*np.log10(abs(reference)));assert error<=1e-3 and np.median(delta)<=.2 and np.percentile(delta,95)<=1
 np.savez(out/'modes-field.npz',pressure=p,reference_pressure=reference,k_1pm=profile.wavenumbers_1pm,modes=profile.eigenfunctions,mode_depths_m=profile.depths_m,ranges_m=ranges,receiver_depths_m=depths);save_context(out,'modes-field',c,r)
 fig,axes=plt.subplots(1,2,figsize=(10,4));
 for i in range(3):axes[0].plot(profile.eigenfunctions[i].real,profile.depths_m,label=f'Mode {i+1}')
 axes[0].invert_yaxis();axes[0].set(xlabel='Mode function (solver normalization)',ylabel='Depth (m)',title='Closed Dirichlet waveguide');axes[0].legend();axes[1].semilogx(ranges,-20*np.log10(abs(p[1])),'o-',label='Native');axes[1].semilogx(ranges,-20*np.log10(abs(reference[1])),'x--',label='Images');axes[1].set(xlabel='Range (m)',ylabel='TL (dB)',title='Receiver depth 37m');axes[1].legend();fig.tight_layout();fig.savefig(out/'modes-field.png',dpi=150);plt.close(fig)
 return {'passed':True,'pressure_relative_l2':error,'tl_median_db':float(np.median(delta)),'tl_p95_db':float(np.percentile(delta,95)),'evidence':'B02 closed-guide independent image Green sum','scope':'15 original points in closed absorbing Dirichlet guide; not open halfspace/Pekeris'}


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',choices=['all','field2d','paths','modes'],default='all');p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);functions={'field2d':run_field,'paths':run_paths,'modes':run_modes};result={}
 for name in functions if a.case=='all' else [a.case]:result[name]=functions[name](a.output);print(name,result[name],flush=True)
 (a.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
