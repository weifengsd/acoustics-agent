"""ODE reconstruction at nodes, material interfaces and independent fields."""
from dataclasses import replace
import numpy as np
import pytest
from pyacoustics.solvers.kraken.modal_sampling import ClosedModeSampling
from pyacoustics.solvers.kraken.field import sample_field_modes
from pyacoustics.solvers.kraken import PyKraken
from pyacoustics.models import create_forward_model
from pyacoustics.forward import ForwardScenario,ForwardRequest,ForwardOutput,ForwardCapabilityError
from pyacoustics.solvers.kraken.material import KrakenWaterProfile
from tests.unit.test_kraken_closed_spectrum import closed_config
from tests.unit.test_kraken_hankel import image_pressure


def context(z,roots,potential):
    a=np.full(len(z)-1,potential,complex)
    return ClosedModeSampling(z,np.asarray(roots,complex),a,a.copy(),100.)


def test_sine_reconstruction_has_fourth_order_error_with_discrete_spatial_roots():
    errors=[];linear=[]
    for n in (16,32,64):
        z=np.linspace(0,100,n+1);q=3*np.pi/100;phi=np.sin(q*z)[None,:];h=100/n
        root=.2-4/h**2*np.sin(q*h/2)**2;c=context(z,[root],.2)
        samples=.5*(z[1:]+z[:-1]);expected=np.sin(q*samples)[None,:]
        cubic=c.sample(phi,z,samples);baseline=sample_field_modes(phi,z,np.array([root]),samples)
        errors.append(np.max(abs(cubic-expected)));linear.append(np.max(abs(baseline-expected)))
        np.testing.assert_array_equal(c.sample(phi,z,z),phi)
    assert errors[0]/errors[1]>12 and errors[1]/errors[2]>12
    assert errors[-1]<linear[-1]/100


def test_material_interface_uses_each_cell_side_and_preserves_flux_jump_shape():
    class Water:
        def sample(self,z):return np.where(np.asarray(z)<50,1500.,1700.).astype(complex)
    z=np.linspace(0,100,41);root=.1;wave=2*np.pi*100
    c=ClosedModeSampling.from_water(z,[root],Water(),100.)
    np.testing.assert_allclose(c.potential_left_1pm2[:20],np.full(20,(wave/1500)**2),rtol=4*np.finfo(float).eps,atol=0)
    np.testing.assert_array_equal(c.potential_right_1pm2[:20],c.potential_left_1pm2[:20])
    np.testing.assert_allclose(c.potential_left_1pm2[20:],np.full(20,(wave/1700)**2),rtol=4*np.finfo(float).eps,atol=0)
    a,b=np.sqrt((wave/1500)**2-root),np.sqrt((wave/1700)**2-root)
    def exact(x):
        x=np.asarray(x);return np.where(x<=50,np.sin(a*x)/a,
            np.sin(a*50)/a*np.cos(b*(x-50))+2*np.cos(a*50)*np.sin(b*(x-50))/b)
    phi=exact(z)[None,:];samples=np.array([49.7,50.,50.3]);expected=exact(samples)[None,:]
    cubic=c.sample(phi,z,samples);linear=sample_field_modes(phi,z,np.array([root]),samples)
    assert np.max(abs(cubic-expected))<np.max(abs(linear-expected))/10
    np.testing.assert_array_equal(cubic[:,1],phi[:,20])


@pytest.mark.parametrize('kind',['grid','outside','complex_depth','frequency','missing_root','missing_context'])
def test_invalid_context_cannot_silently_fall_back_to_linear(kind):
    z=np.array([0.,50.,100.]);phi=np.array([[0.,1.,0.]],complex);c=context(z,[.1],.2)
    depths=z;samples=np.array([25.]);frequency=100.
    if kind=='grid':depths=z+1
    elif kind=='outside':samples=np.array([-1.])
    elif kind=='complex_depth':samples=np.array([25.+1j])
    elif kind=='frequency':frequency=101.
    elif kind=='missing_root':c=replace(c,spatial_roots_1pm2=np.array([],complex))
    else:c=None
    with pytest.raises(ValueError):sample_field_modes(phi,depths,np.array([.1]),samples,
        frequency_hz=frequency,mode_interpolation='ode-cubic',sampling_context=c)


def test_sampler_changes_only_synthesis_and_tracks_control_identity():
    c=closed_config(points=256,count=128);s=ForwardScenario.from_simulation_config(c)
    request=ForwardRequest(ForwardRequest.coherent_field().outputs|{ForwardOutput.MODES})
    linear=create_forward_model('kraken',solver=c.solver).run(s,request)
    c.solver.mode_interpolation='ode-cubic';cubic=create_forward_model('kraken',solver=c.solver).run(s,request)
    p,q=linear.modes.profiles[0][0],cubic.modes.profiles[0][0]
    np.testing.assert_array_equal(p.wavenumbers_1pm,q.wavenumbers_1pm)
    np.testing.assert_array_equal(p.eigenfunctions,q.eigenfunctions)
    assert not np.array_equal(linear.pressure,cubic.pressure)
    assert linear.provenance['execution_receipt']['controls_sha256']!=cubic.provenance['execution_receipt']['controls_sha256']


def test_cubic_field_improves_independent_image_reference_without_fitting():
    c=closed_config(points=512,count=256);s=ForwardScenario.from_simulation_config(c)
    water=KrakenWaterProfile(c.environment,c.frequency)
    reference=image_pressure(2*np.pi*c.frequency/water.sample(37.),np.array(s.run_grid.ranges_m),np.array(s.run_grid.depths_m))
    linear=create_forward_model('kraken',solver=c.solver).run(s,ForwardRequest.coherent_field())
    c.solver.mode_interpolation='ode-cubic';cubic=create_forward_model('kraken',solver=c.solver).run(s,ForwardRequest.coherent_field())
    error=lambda r:np.linalg.norm(r.pressure[0,0]-reference)/np.linalg.norm(reference)
    assert error(linear)>1e-3 and error(cubic)<1e-4


def test_at_and_open_controller_reject_native_closed_reconstruction_before_solving():
    from pyacoustics.solvers.external import KrakenExternal
    from pyacoustics.solvers.kraken.tl_parity import run_at_tl_grid
    c=closed_config();c.solver.closed_depth_modes=0;c.solver.mode_interpolation='ode-cubic'
    with pytest.raises(NotImplementedError,match='closed fluid'):PyKraken(c).run_normal_modes()
    with pytest.raises(ForwardCapabilityError,match='mode_interpolation'):create_forward_model('kraken',provider='at',solver=c.solver)
    with pytest.raises(ValueError,match='mode_interpolation'):KrakenExternal(c).run()
    with pytest.raises(ValueError,match='mode_interpolation'):run_at_tl_grid(c,np.array([1.]),np.array([37.]))
