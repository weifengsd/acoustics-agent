"""Independent full-state and pivot/fallback checks for the parallel candidate."""
import numpy as np
import pytest
from numba import get_num_threads, set_num_threads
from scipy.sparse.linalg import spsolve
from pyacoustics.solvers.weak_depth import assemble_weak_depth
from pyacoustics.solvers.weak_condensed import factor_condensed_resolvents, _factor_cells, _solve_cells
from pyacoustics.solvers.weak_condensed_parallel import factor_parallel_condensed_resolvents, _solve_cells_parallel


@pytest.mark.parametrize('degree',[2,4,8])
def test_complete_states_and_thread_counts_match_serial_and_sparse(degree):
    op=assemble_weak_depth(np.linspace(0.,10.,11),lambda z:1.+.03*z,lambda z:2.+.1j+.02*z,degree=degree)
    poles=np.array([-3.+.2j,1.+2j]);residues=np.array([.3+.2j,-.1j])
    serial=factor_condensed_resolvents(op,1.,poles,residues)
    parallel=factor_parallel_condensed_resolvents(op,1.,poles,residues)
    state=np.exp(.01j*np.arange(op.mass.shape[0]))
    expected=sum(a*spsolve(op.operator-(1+b)*op.mass,op.mass@state) for a,b in zip(residues,poles))
    original=get_num_threads()
    try:
        for threads in [1,min(2,original),original]:
            set_num_threads(threads)
            result=parallel.apply(state)
            # Numba prange/FMA contraction can differ from serial summation by 1-2 ULPs (~3e-17);
            # exact sparse linear system agreement is verified below.
            np.testing.assert_allclose(result,serial.apply(state),rtol=1e-14,atol=1e-15)
            np.testing.assert_allclose(result,expected,rtol=2e-11,atol=2e-11)
    finally:set_num_threads(original)
    assert parallel.retained_array_bytes==serial.retained_array_bytes


def test_cell_pivots_and_multiple_rhs_preserve_all_entries():
    blocks=np.array([[[0.,2.],[3.,4.]],[[1e-30,1.],[2.,3.]]],complex)
    lu,piv=_factor_cells(blocks);rhs=np.arange(12.).reshape(2,2,3).astype(complex)
    np.testing.assert_array_equal(_solve_cells_parallel(lu,piv,rhs),_solve_cells(lu,piv,rhs))
    np.testing.assert_allclose(_solve_cells_parallel(lu,piv,rhs),np.linalg.solve(blocks,rhs),atol=1e-13)


def test_small_system_band_fallback_preserved():
    op=assemble_weak_depth(np.arange(4.),lambda z:np.ones_like(z),lambda z:np.ones_like(z)*2,degree=2)
    serial=factor_condensed_resolvents(op,1.,[1j],[1.]);parallel=factor_parallel_condensed_resolvents(op,1.,[1j],[1.])
    assert serial.fallback_poles==parallel.fallback_poles==1
    np.testing.assert_array_equal(parallel.apply(np.ones(5)),serial.apply(np.ones(5)))
    with pytest.raises(ValueError):parallel.apply(np.ones(4))
    with pytest.raises(ValueError):parallel.apply(np.full(5,np.nan))
