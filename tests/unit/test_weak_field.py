"""Closed weak point-source normalization, full spectrum and refusal gates."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from pyacoustics.solvers.weak_depth import assemble_weak_depth
from pyacoustics.solvers.weak_field import synthesize_closed_weak_field


def images(k,ranges,depths,source,height,count=128):
    result=np.zeros((len(depths),len(ranges)),complex)
    for index in range(-count,count+1):
        direct=np.sqrt(ranges[None,:]**2+(depths[:,None]-source-2*index*height)**2)
        mirror=np.sqrt(ranges[None,:]**2+(depths[:,None]+source-2*index*height)**2)
        result+=np.exp(1j*k*direct)/direct-np.exp(1j*k*mirror)/mirror
    return result


def test_closed_full_field_refines_to_independent_images_without_gain_or_phase_fit():
    height=100.;source=37.;ranges=np.array([2.,10.,50.,200.]);depths=np.array([18.,37.,63.]);k=2*np.pi*100/1500+.005j
    reference=images(k,ranges,depths,source,height);errors=[]
    for step in (5.,2.5,1.25):
        op=assemble_weak_depth(np.arange(0.,height+step/2,step),lambda z:np.ones_like(z),lambda z:k*k+0*z)
        actual,info=synthesize_closed_weak_field(op,source,1.,depths,ranges)
        errors.append(np.linalg.norm(actual-reference)/np.linalg.norm(reference))
        assert info['modes_removed']==0 and info['evanescent_modes']>0 and info['discrete_modes_retained']==op.mass.shape[0]
        assert info['mass_gram_max_abs_error']<1e-9 and info['maximum_generalized_residual']<1e-10
    assert errors[0]>errors[1]>errors[2]
    assert errors[-1]<1e-3


def test_constant_density_does_not_change_unit_point_source_normalization():
    faces=np.linspace(0.,100.,41);k=.4+.005j;depths=[25.,60.];ranges=[10.,100.]
    fields=[]
    for rho in (1.,1.8):
        op=assemble_weak_depth(faces,lambda z:np.full(z.shape,rho),lambda z:k*k+0*z)
        fields.append(synthesize_closed_weak_field(op,37.,rho,depths,ranges)[0])
    np.testing.assert_allclose(fields[0],fields[1],rtol=0,atol=2e-12)


def test_dense_budget_refuses_before_conversion(monkeypatch):
    op=assemble_weak_depth([0.,1.,2.],lambda z:np.ones_like(z),lambda z:.2+0*z)
    monkeypatch.setattr(csr_matrix,'toarray',lambda *a,**k:pytest.fail('dense conversion occurred before admission'))
    with pytest.raises(MemoryError):synthesize_closed_weak_field(op,.5,1.,[.7],[1.],max_dense_mib=1e-6)


def test_nonuniform_imaginary_potential_is_consumed_by_complex_spectrum():
    op=assemble_weak_depth(np.linspace(0.,10.,9),lambda z:np.ones_like(z),lambda z:.2+.001j*z)
    pressure,info=synthesize_closed_weak_field(op,3.,1.,[5.],[10.])
    assert np.isfinite(pressure).all() and info['uniform_imaginary_potential_per_m2'] is None
    assert info['spectrum_method']=='complete complex symmetric generalized spectrum'
    different=assemble_weak_depth(np.linspace(0.,10.,9),lambda z:np.ones_like(z),lambda z:.2+.002j*z)
    other,_=synthesize_closed_weak_field(different,3.,1.,[5.],[10.])
    assert not np.allclose(pressure,other,rtol=1e-3,atol=0)


def test_nonuniform_gain_is_not_hidden_by_a_positive_average():
    op=assemble_weak_depth(np.linspace(0.,10.,9),lambda z:np.ones_like(z),lambda z:.2+.001j*(z-4.))
    with pytest.raises(NotImplementedError):synthesize_closed_weak_field(op,3.,1.,[5.],[10.])


@pytest.mark.parametrize('ranges',[[0.],[-1.],[np.nan],[True],[1.+0j]])
def test_invalid_range_does_not_synthesize(ranges):
    op=assemble_weak_depth([0.,1.,2.],lambda z:np.ones_like(z),lambda z:.2+0*z)
    with pytest.raises(ValueError):synthesize_closed_weak_field(op,.5,1.,[.7],ranges)


def test_uniform_gain_is_refused_instead_of_changing_the_radiation_branch():
    op=assemble_weak_depth([0.,1.,2.],lambda z:np.ones_like(z),lambda z:.2-.001j+0*z)
    with pytest.raises(NotImplementedError):synthesize_closed_weak_field(op,.5,1.,[.7],[1.])


def test_cutoff_modes_are_not_deleted_or_replaced():
    op=assemble_weak_depth([0.,1.,2.],lambda z:np.ones_like(z),lambda z:.2+0*z)
    with pytest.raises(RuntimeError,match='cutoff'):
        synthesize_closed_weak_field(op,.5,1.,[.7],[1.],cutoff_tolerance=1e9)


def test_collapsed_complex_eigenpairs_are_refused_without_real_fallback(monkeypatch):
    op=assemble_weak_depth(np.linspace(0.,10.,9),lambda z:np.ones_like(z),lambda z:.2+.001j*z)
    n=op.mass.shape[0]
    monkeypatch.setattr('pyacoustics.solvers.weak_field.eig',lambda *a,**k:(np.full(n,.1+.01j),np.eye(n,dtype=complex)))
    with pytest.raises(RuntimeError,match='unresolved eigenpairs'):
        synthesize_closed_weak_field(op,3.,1.,[5.],[10.])


def test_failed_complex_normalization_does_not_publish_a_field(monkeypatch):
    op=assemble_weak_depth(np.linspace(0.,10.,9),lambda z:np.ones_like(z),lambda z:.2+.001j*z)
    n=op.mass.shape[0]
    monkeypatch.setattr('pyacoustics.solvers.weak_field.eig',lambda *a,**k:(np.arange(n)*.01+.001j,np.ones((n,n),complex)))
    with pytest.raises(RuntimeError,match='normalization or residual'):
        synthesize_closed_weak_field(op,3.,1.,[5.],[10.])


def test_negative_complex_root_is_refused_without_conjugation(monkeypatch):
    op=assemble_weak_depth(np.linspace(0.,10.,9),lambda z:np.ones_like(z),lambda z:.2+.001j*z)
    n=op.mass.shape[0]
    monkeypatch.setattr('pyacoustics.solvers.weak_field.eig',lambda *a,**k:(np.arange(n)*.01-1e-15j,np.eye(n,dtype=complex)))
    with pytest.raises(RuntimeError,match='radiation branch'):
        synthesize_closed_weak_field(op,3.,1.,[5.],[10.])
