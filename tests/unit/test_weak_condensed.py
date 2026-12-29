from dataclasses import replace
import numpy as np
import pytest
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import spsolve
from pyacoustics.solvers.weak_depth import assemble_weak_depth
from pyacoustics.solvers.weak_condensed import factor_condensed_resolvents


@pytest.mark.parametrize('degree',[2,4,8])
@pytest.mark.parametrize('variable_density',[False,True])
def test_all_unknowns_agree_with_independent_full_sparse_resolvents(degree,variable_density):
    faces=np.array([0.,.8,1.7,3.,5.,8.])
    rho=lambda z: 1+.1*z if variable_density else np.ones_like(z)
    potential=lambda z: 3-.12*z+1j*(.002+.007*z*z)
    op=assemble_weak_depth(faces,rho,potential,degree=degree)
    poles=np.array([-.8-.001j,-1.00001-.00003j,-5-.1j,-200j])
    residues=np.array([.7-.2j,.001j,.3+.5j,-.9j])
    plan=factor_condensed_resolvents(op,1.5,poles,residues)
    rng=np.random.default_rng(391);state=rng.normal(size=op.mass.shape[0])+1j*rng.normal(size=op.mass.shape[0])
    rhs=op.mass@state;expected=np.zeros_like(state)
    for pole,residue in zip(poles,residues):
        expected+=residue*spsolve(op.operator/1.5**2-(1+pole)*op.mass,rhs)
    assert plan.fallback_poles==0
    assert np.linalg.norm(plan.apply(state)-expected)/np.linalg.norm(expected)<2e-11
    # Several successive applications exercise interior recovery, not just interfaces.
    for _ in range(4):
        state=plan.apply(state);expected=np.zeros_like(state)
        for pole,residue in zip(poles,residues):
            expected+=residue*spsolve(op.operator/1.5**2-(1+pole)*op.mass,op.mass@state)
        np.testing.assert_allclose(plan.apply(state),expected,rtol=2e-11,atol=2e-11)


def test_singular_element_block_falls_back_for_nonsingular_full_system():
    op=assemble_weak_depth(np.arange(4.),lambda z:np.ones_like(z),lambda z:np.ones_like(z),degree=2)
    a=np.diag([0.,2.,3.,4.,5.])+np.diag(np.ones(4),1)+np.diag(np.ones(4),-1)
    mass=eye(5,format='csr');op=replace(op,mass=mass,operator=csr_matrix(a)+mass)
    plan=factor_condensed_resolvents(op,1.,[0.],[1.]);state=np.arange(1.,6.)
    assert plan.fallback_poles==1
    np.testing.assert_allclose(plan.apply(state),np.linalg.solve(a,state),atol=1e-13)


def test_interface_zero_leading_minor_uses_partial_pivoting():
    op=assemble_weak_depth(np.arange(5.),lambda z:np.ones_like(z),lambda z:np.ones_like(z),degree=2)
    a=np.eye(7,dtype=complex);edges=[1,3,5]
    a[np.ix_(edges,edges)]=np.array([[0.,1.,0.],[1.,2.,1.],[0.,1.,3.]])
    mass=eye(7,format='csr');op=replace(op,mass=mass,operator=csr_matrix(a)+mass)
    plan=factor_condensed_resolvents(op,1.,[0.],[1.]);state=np.arange(1.,8.)
    assert plan.fallback_poles==0
    np.testing.assert_allclose(plan.apply(state),np.linalg.solve(a,state),atol=1e-13)


@pytest.mark.parametrize('cells',[1,2,3])
def test_small_mesh_keeps_full_system(cells):
    op=assemble_weak_depth(np.arange(cells+1.),lambda z:np.ones_like(z),lambda z:np.ones_like(z)*(2+.1j),degree=4)
    plan=factor_condensed_resolvents(op,1.,[-2j],[1.]);state=np.ones(op.mass.shape[0])
    assert plan.fallback_poles==1
    np.testing.assert_allclose(plan.apply(state),spsolve(op.operator-(1-2j)*op.mass,op.mass@state),atol=1e-13)


def test_budget_precedes_band_allocation(monkeypatch):
    op=assemble_weak_depth(np.arange(5.),lambda z:np.ones_like(z),lambda z:np.ones_like(z),degree=4)
    def forbidden(*args):raise AssertionError('Allocated before admission')
    monkeypatch.setattr('pyacoustics.solvers.weak_condensed._to_band',forbidden)
    with pytest.raises(MemoryError):factor_condensed_resolvents(op,1.,[-2j],[1.],max_factor_mib=1e-8)


def test_bad_state_and_nonfinite_design_rejected():
    op=assemble_weak_depth(np.arange(4.),lambda z:np.ones_like(z),lambda z:np.ones_like(z),degree=4)
    with pytest.raises(ValueError):factor_condensed_resolvents(op,1.,[np.nan],[1.])
    plan=factor_condensed_resolvents(op,1.,[-2j],[1.])
    with pytest.raises(ValueError):plan.apply(np.ones(op.mass.shape[0]-1))
    with pytest.raises(ValueError):plan.apply(np.full(op.mass.shape[0],np.nan))


def test_underflowing_squared_wavenumber_rejected_before_allocation(monkeypatch):
    op=assemble_weak_depth(np.arange(5.),lambda z:np.ones_like(z),lambda z:np.ones_like(z),degree=4)
    def forbidden(*args):raise AssertionError('Allocated before validation')
    monkeypatch.setattr('pyacoustics.solvers.weak_condensed._to_band',forbidden)
    with pytest.raises(ValueError):factor_condensed_resolvents(op,1e-300,[-2j],[1.])


def test_cross_element_interior_coupling_is_preserved_in_full_band_path():
    op=assemble_weak_depth(np.arange(5.),lambda z:np.ones_like(z),lambda z:np.ones_like(z),degree=2)
    a=np.eye(7,dtype=complex)*3
    a[0,2]=.7+.3j;a[2,0]=.2-.1j
    mass=eye(7,format='csr');op=replace(op,mass=mass,operator=csr_matrix(a)+mass)
    plan=factor_condensed_resolvents(op,1.,[0.],[1.]);state=np.arange(1.,8.)
    assert plan.fallback_poles==1
    np.testing.assert_allclose(plan.apply(state),np.linalg.solve(a,state),atol=1e-13)
