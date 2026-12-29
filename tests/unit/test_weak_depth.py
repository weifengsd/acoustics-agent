"""Continuous modes, manufactured interface flux and weak delta projection."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.linalg import eigh
from pyacoustics.solvers.weak_depth import assemble_weak_depth


@pytest.mark.parametrize('rho',[1.,1.8])
def test_homogeneous_continuous_modes_and_point_sources(rho):
    height=100.;mesh=np.linspace(0.,height,81)
    op=assemble_weak_depth(mesh,lambda z:np.full(z.shape,rho),lambda z:np.full(z.shape,.2))
    n=op.mass.shape[0];values,vectors=eigh(op.operator.toarray(),op.mass.toarray(),subset_by_index=(n-6,n-1))
    values=values[::-1];vectors=vectors[:,::-1];indices=np.arange(1,7)
    np.testing.assert_allclose(values,.2-(indices*np.pi/height)**2,rtol=0,atol=1e-11)
    np.testing.assert_allclose(vectors.T@op.mass@vectors,np.eye(6),rtol=0,atol=1e-12)
    for i,mode in enumerate(indices):
        v=vectors[:,i]
        if op.pressure_at(v,5.)<0:v=-v
        for z in (30.,70.):
            expected=np.sqrt(2*rho/height)*np.sin(mode*np.pi*z/height)
            assert abs(op.pressure_at(v,z)-expected)<1e-9
            projected=op.project_point_source(z,rho)
            assert abs(v@op.mass@projected-expected/rho)<1e-9


def test_manufactured_pressure_and_flux_across_density_interface():
    faces=np.linspace(0.,100.,21);interface=50.
    rho=lambda z:np.where(z<interface,1.,1.8)
    potential=lambda z:.02+.0001*z
    op=assemble_weak_depth(faces,rho,potential)
    def pressure(z):
        return 80*z-z*z if z<interface else 24*(100-z)+.12*(100-z)**2
    def forcing(z):return ((-2. if z<interface else .24)+float(potential(z))*pressure(z))/float(rho(z))
    # p(left)=p(right)=1500; p'(left)/rho(left)=p'(right)/rho(right)=-20.
    coefficients=np.array([pressure(z) for z in op.nodes_m[1:-1]])
    load=np.zeros(len(op.nodes_m))
    for cell,(left,right) in enumerate(zip(faces,faces[1:])):
        nodes=op.nodes_m[cell*op.degree:cell*op.degree+op.degree+1]
        for i,node in enumerate(nodes):
            def cardinal(z):return np.prod([(z-other)/(node-other) for j,other in enumerate(nodes) if j!=i])
            load[cell*op.degree+i]+=quad(lambda z:forcing(z)*cardinal(z),left,right,epsabs=1e-10,epsrel=1e-12)[0]
    np.testing.assert_allclose(op.operator@coefficients,load[1:-1],rtol=0,atol=2e-9)
    for z in (1.2,17.4,49.9,50.,50.1,77.7,99.9):
        assert abs(op.pressure_at(coefficients,z)-pressure(z))<1e-9
    for source,density in ((17.4,1.),(77.7,1.8)):
        assert abs(op.point_source_load(source,density)@coefficients-pressure(source)/density)<1e-9


def test_complex_uniform_potential_has_exact_mass_shift():
    mesh=np.linspace(0.,20.,9);density=lambda z:np.ones_like(z)
    real=assemble_weak_depth(mesh,density,lambda z:.2+0*z)
    complex_op=assemble_weak_depth(mesh,density,lambda z:.2+.003j+0*z)
    np.testing.assert_allclose(complex_op.operator.toarray(),real.operator.toarray()+.003j*real.mass.toarray(),rtol=0,atol=1e-13)


def test_real_callbacks_keep_real_sparse_storage():
    op=assemble_weak_depth([0.,1.,2.],lambda z:np.ones_like(z),lambda z:np.full(z.shape,2.),degree=2)
    assert op.mass.dtype==np.dtype('float64')
    assert op.operator.dtype==np.dtype('float64')


def test_late_complex_callback_promotes_without_losing_real_prefix():
    faces=np.array([0.,1.,2.,3.]);potential=lambda z:np.full(z.shape,2.) if z[0]<1. else np.full(z.shape,2.+.1j)
    op=assemble_weak_depth(faces,lambda z:np.ones_like(z),potential,degree=2)
    mass=np.array([[4,2,-1],[2,16,2],[-1,2,4]],float)/30
    stiffness=np.array([[7,-8,1],[-8,16,-8],[1,-8,7]],float)/3
    expected=np.zeros((7,7),complex)
    for cell in range(3):
        ids=np.arange(cell*2,cell*2+3);value=2. if cell==0 else 2.+.1j
        expected[np.ix_(ids,ids)]+=value*mass-stiffness
    assert op.operator.dtype==np.dtype('complex128')
    np.testing.assert_allclose(op.operator.toarray(),expected[1:-1,1:-1],rtol=0,atol=1e-13)


@pytest.mark.parametrize('density_dtype,potential_dtype',[(np.longdouble,np.longdouble),(np.longdouble,np.clongdouble)])
def test_callback_arithmetic_precision_is_not_narrowed(density_dtype,potential_dtype):
    density=lambda z:np.full(z.shape,1.125,dtype=density_dtype)
    potential=lambda z:np.full(z.shape,2.,dtype=potential_dtype)
    op=assemble_weak_depth([0.,1.,2.],density,potential,degree=2)
    assert op.mass.dtype==np.result_type(np.float64,density_dtype)
    assert op.operator.dtype==np.result_type(np.float64,density_dtype,potential_dtype)


@pytest.mark.parametrize('limits',[{'max_unknowns':3},{'max_operator_mib':1e-6}])
def test_retention_limits_refuse_before_callbacks(limits):
    def forbidden(z):pytest.fail('callback ran before retained-array admission')
    with pytest.raises(MemoryError):assemble_weak_depth([0.,1.,2.],forbidden,forbidden,**limits)


@pytest.mark.parametrize('faces',[[0.,1.,1.],[-1.,1.],[0.,float('nan')],[0.,1.+0j],[False,True]])
def test_invalid_mesh_is_rejected(faces):
    with pytest.raises(ValueError):assemble_weak_depth(faces,lambda z:np.ones_like(z),lambda z:np.zeros_like(z))


@pytest.mark.parametrize('density',[0.,-1.,np.nan,1.+0j,True])
def test_invalid_density_callback_is_rejected(density):
    with pytest.raises(ValueError):assemble_weak_depth([0.,1.],lambda z:np.full(z.shape,density),lambda z:np.zeros_like(z))


def test_actual_retention_and_boundary_sources_are_explicit():
    op=assemble_weak_depth([0.,1.,2.],lambda z:np.ones_like(z),lambda z:np.zeros_like(z))
    actual=op.faces_m.nbytes+op.nodes_m.nbytes+sum(p.coeffs.nbytes for p in op.polynomials)
    actual+=sum(x.nbytes for matrix in (op.mass,op.operator) for x in (matrix.data,matrix.indices,matrix.indptr))
    assert actual==op.retained_array_bytes
    for depth in (0.,2.,np.nan,True):
        with pytest.raises(ValueError):op.point_source_load(depth,1.)
    assert op.pressure_at(np.ones(len(op.nodes_m)-2),0.)==0.
    assert op.pressure_at(np.ones(len(op.nodes_m)-2),2.)==0.


@pytest.mark.parametrize('controls',[{'degree':True},{'degree':1},{'degree':9},{'max_unknowns':False},
    {'max_operator_mib':False},{'max_operator_mib':np.inf}])
def test_invalid_controls_refuse_before_callbacks(controls):
    def forbidden(z):pytest.fail('callback ran for invalid controls')
    with pytest.raises(ValueError):assemble_weak_depth([0.,1.],forbidden,forbidden,**controls)


@pytest.mark.parametrize('potential',[np.nan,True,'invalid'])
def test_invalid_potential_callback_is_rejected(potential):
    with pytest.raises(ValueError):assemble_weak_depth([0.,1.],lambda z:np.ones_like(z),lambda z:np.full(z.shape,potential))


def test_callback_shape_is_not_silently_broadcast():
    with pytest.raises(ValueError):assemble_weak_depth([0.,1.],lambda z:1.,lambda z:np.zeros_like(z))
    with pytest.raises(ValueError):assemble_weak_depth([0.,1.],lambda z:np.ones_like(z),lambda z:.1)


def test_extreme_positive_density_does_not_publish_nonfinite_matrix():
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        with pytest.raises(FloatingPointError):assemble_weak_depth([0.,1.],lambda z:np.full(z.shape,1e-320),lambda z:np.zeros_like(z))


@pytest.mark.parametrize('degree',range(2,9))
def test_each_allowed_degree_reproduces_quadratic_pressure_and_positive_mass(degree):
    op=assemble_weak_depth([0.,1.,2.,3.],lambda z:np.ones_like(z),lambda z:np.zeros_like(z),degree=degree)
    coefficients=op.nodes_m[1:-1]*(3-op.nodes_m[1:-1])
    np.linalg.cholesky(op.mass.toarray())
    assert coefficients@op.operator@coefficients<0.
    for depth in (.13,1.,1.37,2.,2.83):
        expected=depth*(3-depth)
        assert abs(op.pressure_at(coefficients,depth)-expected)<1e-10
        assert abs(op.point_source_load(depth,1.8)@coefficients-expected/1.8)<1e-10
