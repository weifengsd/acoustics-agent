"""Generalized weak rational factors versus dense and continuous eigen actions."""
import numpy as np
import pytest
from scipy.linalg import eigh
from pyacoustics.solvers.weak_depth import assemble_weak_depth,factor_weak_rational


@pytest.mark.parametrize('complex_potential',[False,True])
def test_banded_factor_chain_matches_independent_dense_solve(complex_potential):
    faces=np.linspace(0.,40.,17)
    density=lambda z:np.where(z<20.,1.,1.8)
    potential=lambda z:.2+.001*z+(1j*.002*z/40 if complex_potential else 0.)
    op=assemble_weak_depth(faces,density,potential)
    a=np.array([.12+.03j,.01-.04j]);b=np.array([.21+.02j,.1-.01j]);k0=.5
    plan=factor_weak_rational(op,a,b,k0)
    field=np.sin(np.pi*op.nodes_m[1:-1]/40)+.2j*np.sin(3*np.pi*op.nodes_m[1:-1]/40)
    mass,space=op.mass.toarray(),op.operator.toarray();expected=field.copy()
    for alpha,beta in zip(a,b):
        expected=np.linalg.solve((1-beta)*mass+beta*space/k0**2,
            ((1-alpha)*mass+alpha*space/k0**2)@expected)
    np.testing.assert_allclose(plan.apply(field),expected,rtol=2e-12,atol=2e-12)
    np.testing.assert_array_equal(plan.apply(field),plan.apply(field))
    assert plan.retained_array_bytes==sum(lu.nbytes+pivots.nbytes+rhs.nbytes for lu,pivots,rhs in plan.factors)


def test_generalized_eigenvector_has_exact_scalar_factor_action():
    op=assemble_weak_depth(np.linspace(0.,100.,41),lambda z:np.where(z<50.,1.,1.8),lambda z:.2+.0001*z)
    n=op.mass.shape[0];eigen,vectors=eigh(op.operator.toarray(),op.mass.toarray(),subset_by_index=(n-4,n-1))
    a=np.array([.04+.01j,.03-.02j]);b=np.array([.08+.02j,.06-.01j]);k0=.5
    plan=factor_weak_rational(op,a,b,k0)
    for value,vector in zip(eigen,vectors.T):
        x=value/k0**2-1;expected=np.prod((1+a*x)/(1+b*x))*vector
        np.testing.assert_allclose(plan.apply(vector),expected,rtol=0,atol=2e-12)


def test_identity_factor_is_identity_without_source_or_gain_scaling():
    op=assemble_weak_depth([0.,1.,2.],lambda z:np.ones_like(z),lambda z:.2+0*z)
    field=np.arange(op.mass.shape[0])+1j
    plan=factor_weak_rational(op,[0.],[0.],1.)
    np.testing.assert_allclose(plan.apply(field),field,rtol=0,atol=2e-14)


@pytest.mark.parametrize('limit',[{'max_factors':1},{'max_factor_mib':1e-6}])
def test_budget_refuses_before_lapack_or_band_allocation(limit,monkeypatch):
    op=assemble_weak_depth([0.,1.,2.],lambda z:np.ones_like(z),lambda z:.2+0*z)
    monkeypatch.setattr('pyacoustics.solvers.weak_depth._to_band',lambda *a:pytest.fail('band allocated before admission'))
    with pytest.raises(MemoryError):factor_weak_rational(op,[.1,.2],[.2,.3],1.,**limit)


@pytest.mark.parametrize('value',[0.,True,np.nan,np.inf,1.+0j,1e308,1e-300])
def test_bad_reference_wavenumber_does_not_factor(value):
    op=assemble_weak_depth([0.,1.],lambda z:np.ones_like(z),lambda z:.2+0*z)
    with pytest.raises(ValueError):factor_weak_rational(op,[.1],[.2],value)


@pytest.mark.parametrize('a,b',[([],[]),([True],[.1]),([.1],[np.nan]),([.1,.2],[.3]),([[.1]],[.2])])
def test_bad_factor_vectors_are_rejected(a,b):
    op=assemble_weak_depth([0.,1.],lambda z:np.ones_like(z),lambda z:.2+0*z)
    with pytest.raises(ValueError):factor_weak_rational(op,a,b,1.)


def test_nonfinite_state_is_not_accepted():
    op=assemble_weak_depth([0.,1.],lambda z:np.ones_like(z),lambda z:.2+0*z)
    plan=factor_weak_rational(op,[.1],[.2],1.)
    with pytest.raises(ValueError):plan.apply(np.full(op.mass.shape[0],np.nan))


@pytest.mark.parametrize('degree',range(2,9))
def test_single_element_identity_handles_bandwidth_larger_than_unknown_count(degree):
    op=assemble_weak_depth([0.,1.],lambda z:np.ones_like(z),lambda z:.2+0*z,degree=degree)
    field=np.arange(op.mass.shape[0])+1j
    plan=factor_weak_rational(op,[0.],[0.],1.)
    np.testing.assert_allclose(plan.apply(field),field,rtol=0,atol=2e-13)
