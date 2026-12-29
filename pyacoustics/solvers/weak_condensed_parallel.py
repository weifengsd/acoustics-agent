"""Experimental parallel cell solves of the identical full condensed systems.

Cells and distinct output entries are independent. Pole accumulation stays
serial and in the original order; no state, mode or receiver is removed.
"""
import numpy as np
from numba import njit, prange
from scipy.linalg.lapack import get_lapack_funcs
from .weak_condensed import CondensedResolventPlan, factor_condensed_resolvents


@njit(cache=True, fastmath=False, parallel=True)
def _solve_cells_parallel(lu, pivots, rhs):
    answer=rhs.copy();cells,q,columns=rhs.shape
    for c in prange(cells):
        for j in range(q):
            pivot=pivots[c,j]
            if pivot!=j:
                for k in range(columns):
                    old=answer[c,j,k];answer[c,j,k]=answer[c,pivot,k];answer[c,pivot,k]=old
        for j in range(q):
            for i in range(j):
                for k in range(columns):answer[c,j,k]-=lu[c,j,i]*answer[c,i,k]
        for j in range(q-1,-1,-1):
            for i in range(j+1,q):
                for k in range(columns):answer[c,j,k]-=lu[c,j,i]*answer[c,i,k]
            for k in range(columns):answer[c,j,k]/=lu[c,j,j]
    return answer


@njit(cache=True, fastmath=False, parallel=True)
def _mass_product_parallel(mass, p, state):
    n=len(state);rhs=np.zeros(n,np.complex128)
    for i in prange(n):
        # Preserve the original ascending-column summation for each row.
        for j in range(max(0,i-p),min(n,i+p+1)):
            rhs[i]+=mass[p+i-j,j]*state[j]
    return rhs


@njit(cache=True, fastmath=False)
def _condense_rhs_parallel(lu,pivots,coupling,rhs,degree):
    cells,q,_=lu.shape;internal=np.empty((cells,q,1),np.complex128)
    for c in range(cells):
        for j in range(q):internal[c,j,0]=rhs[c*degree+j]
    internal=_solve_cells_parallel(lu,pivots,internal)
    edge=np.empty(cells-1,np.complex128)
    for c in range(cells-1):
        value=rhs[(c+1)*degree-1]
        for j in range(q):
            value-=coupling[c,1,j]*internal[c,j,0]+coupling[c+1,0,j]*internal[c+1,j,0]
        edge[c]=value
    return internal,edge


@njit(cache=True, fastmath=False, parallel=True)
def _accumulate_parallel(answer,residue,internal,response,edge,degree):
    cells,q,_=internal.shape
    for c in prange(cells):
        left=0j if c==0 else edge[c-1]
        right=0j if c==cells-1 else edge[c]
        for j in range(q):
            answer[c*degree+j]+=residue*(internal[c,j,0]-response[c,j,0]*left-response[c,j,1]*right)
        if c<cells-1:answer[(c+1)*degree-1]+=residue*right


class ParallelCondensedResolventPlan(CondensedResolventPlan):
    def apply(self,state):
        state=np.asarray(state);n=self.mass_band.shape[1];p=self.degree
        if state.ndim!=1 or len(state)!=n or state.dtype.kind not in 'iufc' or not np.isfinite(state).all():
            raise ValueError('state must contain every finite interior unknown')
        rhs=_mass_product_parallel(self.mass_band,p,state.astype(complex,copy=False))
        answer=np.zeros(n,complex)
        for residue,factor in zip(self.residues,self.factors):
            if factor[0]=='band':
                lu,piv=factor[1:]
                value,info=get_lapack_funcs('gbtrs',(lu,))(lu,p,p,rhs[:,None].copy(),piv,overwrite_b=1)
                if info:raise RuntimeError('Fallback band solve failed')
                answer+=residue*value[:,0]
            else:
                lu,piv,coupling,response,tri=factor[1:]
                internal,edge=_condense_rhs_parallel(lu,piv,coupling,rhs,p)
                value,info=get_lapack_funcs('gttrs',(tri[1],))(*tri,edge[:,None],overwrite_b=1)
                if info:raise RuntimeError('Pivoted interface solve failed')
                _accumulate_parallel(answer,residue,internal,response,value[:,0],p)
        if not np.isfinite(answer).all():raise FloatingPointError('Condensed resolvent returned nonfinite state')
        return answer


def factor_parallel_condensed_resolvents(operator,k0,poles,residues,*,max_factor_mib=512.):
    """Reuse exactly the serial factors and their existing admission checks."""
    plan=factor_condensed_resolvents(operator,k0,poles,residues,max_factor_mib=max_factor_mib)
    return ParallelCondensedResolventPlan(plan.mass_band,plan.factors,plan.residues,
        plan.degree,plan.retained_array_bytes,plan.fallback_poles,plan.budget_scope)
