"""Complex water travel time and raw AT pressure, without gain/phase fitting."""
import os
from pathlib import Path

import numpy as np
import pytest

from pyacoustics.benchmarks.bellhop_water import water_config
from pyacoustics.benchmarks.bellhop_grain import grain_pressure_pair
from pyacoustics.solvers.bellhop.core import PyBellhop
from pyacoustics.schema import SSPLayer


def test_slanted_constant_water_complex_delay_and_lossless_type():
    config = water_config()
    config.environment.bottom.depth=10000.
    config.environment.ssp.data[-1].depth=10000.
    config.solver.angles=(30.,30.)
    config.solver.num_beams=1
    ray=PyBellhop(config).run_beam_tracing()
    n=ray['ray_npts'][0]
    distance=np.hypot(ray['ray_r'][0,:n],ray['ray_z'][0,:n]-100.)
    c=1500.+1j*(.001/8.6858896)*1500.**2/(2*np.pi*1000.)
    np.testing.assert_allclose(ray['ray_tau'][0,:n],distance/c,rtol=1e-12,atol=1e-12)
    assert ray['ray_tau'][0,n-1].imag<0
    for point in config.environment.ssp.data:point.attenuation=0.
    assert not np.iscomplexobj(PyBellhop(config).run_beam_tracing()['ray_tau'])


def test_reused_solver_refreshes_current_loss_and_step():
    config=water_config(loss=0.)
    config.solver.angles=(0.,0.)
    config.solver.num_beams=1
    solver=PyBellhop(config)
    assert not np.iscomplexobj(solver.run_beam_tracing()['ray_tau'])
    for point in config.environment.ssp.data:point.attenuation=.001
    config.solver.step_size=.5
    data=solver.run_beam_tracing()
    assert data['ray_tau'][0,1].imag<0
    assert data['ray_r'][0,1]==pytest.approx(.5)


@pytest.mark.parametrize('kind',['c-linear','spline','pchip','n2-linear'])
def test_compiled_gradient_sampler_matches_scalar_evaluation(kind):
    from pyacoustics.solvers.bellhop.step import sample_step_gradients,evaluate_step_ssp
    solver=PyBellhop(water_config(kind=kind))
    ssp_type,z,c,coeff=solver._prepare_ssp_arrays()
    r=np.asarray([0.,500.,1000.]);depth=np.asarray([0.,75.,200.])
    args=(ssp_type,z,c,coeff,solver.ssp_r_arr,solver.water_z,solver.water_c,solver.water_coefficients)
    dr,dz=sample_step_gradients(r,depth,3,*args)
    scalar=[evaluate_step_ssp(ssp_type,x,y,z,c,coeff,solver.ssp_r_arr,solver.water_z,solver.water_c,solver.water_coefficients)
            for x,y in zip(r,depth)]
    np.testing.assert_array_equal(dr,[value[1] for value in scalar])
    np.testing.assert_array_equal(dz,[value[2] for value in scalar])


def test_env_keeps_explicit_water_density_and_loss(tmp_path):
    from pyacoustics.solvers.external_io import generate_at_bellhop_env
    config=water_config()
    config.environment.ssp.data[0].density=1.05
    path=tmp_path/'water.env'
    generate_at_bellhop_env(config,path,run_type='C')
    assert '0.0 1500.0 0.0 1.05 0.001 0.0 /' in path.read_text()


@pytest.mark.parametrize('change',['empty','duplicate','speed','density','roughness'])
def test_invalid_or_unsupported_raw_input_fails_before_tracing(change):
    config=water_config(loss=0.)
    if change=='empty':config.environment.ssp.data=[]
    elif change=='duplicate':config.environment.ssp.data[-1].depth=0.
    elif change=='speed':config.environment.ssp.data[0].c=np.nan
    elif change=='density':config.environment.ssp.data[0].density=1.05
    else:config.environment.bottom.rms_roughness_m=.1
    with pytest.raises((ValueError,NotImplementedError)):
        PyBellhop(config)


@pytest.mark.parametrize('value',[np.nan,np.inf,1e160])
def test_unsafe_dynamic_state_is_stopped_before_field_square(value):
    from pyacoustics.solvers.bellhop.step import require_finite_dynamic_2d
    with pytest.raises(FloatingPointError,match='dynamic state'):
        require_finite_dynamic_2d(value,1.,500.,100.)


def test_inclined_ray_allocation_uses_arc_length_not_horizontal_range():
    config=water_config(loss=0.)
    config.solver.angles=(60.,60.)
    config.solver.num_beams=1
    config.solver.step_size=.2
    data=PyBellhop(config).run_beam_tracing()
    n=data['ray_npts'][0]
    assert data['ray_r'][0,n-1]>=2200.


@pytest.mark.parametrize('run_type',['I','S'])
def test_water_loss_in_intensity_is_applied_once(run_type):
    from pyacoustics.solvers.bellhop.tl_parity import run_at_tl_grid,compute_native_tl_grid
    root=os.environ.get('AT_INTEGRATION_ROOT')
    if not root:pytest.skip('AT_INTEGRATION_ROOT is required')
    config=water_config(beam='geometric_gaussian',absorption='thorp')
    r=np.asarray(config.geometry.receivers.ranges);z=np.asarray(config.geometry.receivers.depths)
    native=compute_native_tl_grid(config,r,z,run_type=run_type)
    reference=run_at_tl_grid(config,r,z,run_type=run_type,at_bin_path=Path(root)/'bin')
    np.testing.assert_allclose(native,reference,atol=.01)


@pytest.mark.parametrize('unit,loss', [('N',.0001),('M',.001),('F',.002),('W',.01),('Q',100000.),('L',.00001)])
@pytest.mark.parametrize('beam',['geometric_hat','geometric_gaussian'])
def test_water_units_match_raw_at_pressure(unit,loss,beam):
    root=os.environ.get('AT_INTEGRATION_ROOT')
    if not root:pytest.skip('AT_INTEGRATION_ROOT is required')
    native,reference=grain_pressure_pair(water_config(unit=unit,loss=loss,beam=beam,step_m=.1),Path(root)/'bin')
    assert np.linalg.norm(native-reference)/np.linalg.norm(reference)<1e-3


@pytest.mark.parametrize('kind',['c-linear','spline','pchip','n2-linear'])
def test_depth_varying_loss_matches_raw_at_pressure(kind):
    root=os.environ.get('AT_INTEGRATION_ROOT')
    if not root:pytest.skip('AT_INTEGRATION_ROOT is required')
    config=water_config(kind=kind,beam='geometric_gaussian',step_m=.1)
    config.environment.ssp.data=[SSPLayer(0.,1510.,attenuation=.0001),
        SSPLayer(50.,1505.,attenuation=.0005),SSPLayer(125.,1500.,attenuation=.001),
        SSPLayer(200.,1520.,attenuation=.002)]
    native,reference=grain_pressure_pair(config,Path(root)/'bin')
    assert np.linalg.norm(native-reference)/np.linalg.norm(reference)<1e-3
