"""Experimental exact static condensation of weak-depth resolvents.

Every element-interior unknown is recovered after the interface solve. This
changes the linear-solve implementation, not the mesh, spectrum or PE function.
Local LU and the interface tridiagonal LU use partial pivoting. An unusable
interior block falls back to full band LU; it does not reject a valid system.
"""
from dataclasses import dataclass
from numbers import Real
import numpy as np
from numba import njit
from scipy.linalg.lapack import get_lapack_funcs
from .weak_depth import WeakDepthOperator, _to_band


@njit(cache=True, fastmath=False)
def _factor_cells(blocks):
    cells, q, _ = blocks.shape
    lu = blocks.copy(); pivots = np.empty((cells, q), np.int32)
    for c in range(cells):
        for j in range(q):
            selected = j; largest = 0.
            for k in range(j, q):
                value = abs(lu[c,k,j].real)+abs(lu[c,k,j].imag)
                if value > largest: selected = k; largest = value
            if largest == 0: raise np.linalg.LinAlgError('Singular element interior')
            pivots[c,j] = selected
            if selected != j:
                for k in range(q):
                    old = lu[c,j,k]; lu[c,j,k] = lu[c,selected,k]; lu[c,selected,k] = old
            for k in range(j+1, q):
                lu[c,k,j] /= lu[c,j,j]
                for i in range(j+1, q): lu[c,k,i] -= lu[c,k,j]*lu[c,j,i]
    return lu, pivots


@njit(cache=True, fastmath=False)
def _solve_cells(lu, pivots, rhs):
    answer = rhs.copy(); cells, q, columns = rhs.shape
    for c in range(cells):
        for j in range(q):
            pivot = pivots[c,j]
            if pivot != j:
                for k in range(columns):
                    old = answer[c,j,k]; answer[c,j,k] = answer[c,pivot,k]; answer[c,pivot,k] = old
        for j in range(q):
            for i in range(j):
                for k in range(columns): answer[c,j,k] -= lu[c,j,i]*answer[c,i,k]
        for j in range(q-1,-1,-1):
            for i in range(j+1,q):
                for k in range(columns): answer[c,j,k] -= lu[c,j,i]*answer[c,i,k]
            for k in range(columns): answer[c,j,k] /= lu[c,j,j]
    return answer


@njit(cache=True, fastmath=False)
def _mass_product(mass, p, state):
    n = len(state); rhs = np.zeros(n, np.complex128)
    for j in range(n):
        for i in range(max(0,j-p),min(n,j+p+1)):
            rhs[i] += mass[p+i-j,j]*state[j]
    return rhs


@njit(cache=True, fastmath=False)
def _condense_rhs(lu, pivots, coupling, rhs, degree):
    cells, q, _ = lu.shape
    internal = np.empty((cells,q,1), np.complex128)
    for c in range(cells):
        for j in range(q): internal[c,j,0] = rhs[c*degree+j]
    internal = _solve_cells(lu,pivots,internal)
    edge = np.empty(cells-1, np.complex128)
    for c in range(cells-1):
        value = rhs[(c+1)*degree-1]
        for j in range(q):
            value -= coupling[c,1,j]*internal[c,j,0]+coupling[c+1,0,j]*internal[c+1,j,0]
        edge[c] = value
    return internal, edge


@njit(cache=True, fastmath=False)
def _accumulate(answer, residue, internal, response, edge, degree):
    cells, q, _ = internal.shape
    for c in range(cells):
        left = 0j if c == 0 else edge[c-1]
        right = 0j if c == cells-1 else edge[c]
        for j in range(q):
            answer[c*degree+j] += residue*(internal[c,j,0]-response[c,j,0]*left-response[c,j,1]*right)
        if c < cells-1: answer[(c+1)*degree-1] += residue*right


@dataclass(frozen=True)
class CondensedResolventPlan:
    mass_band: np.ndarray
    factors: tuple
    residues: np.ndarray
    degree: int
    retained_array_bytes: int
    fallback_poles: int
    budget_scope: str = 'retained factors/mass/residues; excludes assembly, factorization scratch, compilation and RSS'

    def apply(self, state):
        state = np.asarray(state)
        n = self.mass_band.shape[1]; p = self.degree
        if state.ndim != 1 or len(state) != n or state.dtype.kind not in 'iufc' or not np.isfinite(state).all():
            raise ValueError('state must contain every finite interior unknown')
        rhs = _mass_product(self.mass_band,p,state.astype(complex,copy=False))
        answer = np.zeros(n,complex)
        for residue, factor in zip(self.residues,self.factors):
            if factor[0] == 'band':
                lu, piv = factor[1:]
                value,info = get_lapack_funcs('gbtrs',(lu,))(lu,p,p,rhs[:,None].copy(),piv,overwrite_b=1)
                if info: raise RuntimeError('Fallback band solve failed')
                answer += residue*value[:,0]
            else:
                lu,piv,coupling,response,tri = factor[1:]
                internal,edge = _condense_rhs(lu,piv,coupling,rhs,p)
                value,info = get_lapack_funcs('gttrs',(tri[1],))(*tri,edge[:,None],overwrite_b=1)
                if info: raise RuntimeError('Pivoted interface solve failed')
                _accumulate(answer,residue,internal,response,value[:,0],p)
        if not np.isfinite(answer).all(): raise FloatingPointError('Condensed resolvent returned nonfinite state')
        return answer


def factor_condensed_resolvents(operator,k0,poles,residues,*,max_factor_mib=512.):
    """Factor the identical full resolvents with no spectral truncation."""
    if not isinstance(operator,WeakDepthOperator): raise TypeError('Expected WeakDepthOperator')
    if operator.bottom_boundary != 'dirichlet': raise ValueError('Condensation currently requires both Dirichlet endpoints')
    for value,name in [(k0,'k0'),(max_factor_mib,'max_factor_mib')]:
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real) or not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite real and positive')
    if not np.isfinite(k0*k0) or k0*k0 <= 0: raise ValueError('Squared k0 must be finite and positive')
    poles=np.asarray(poles);residues=np.asarray(residues)
    if (poles.ndim != 1 or not poles.size or poles.shape != residues.shape
        or poles.dtype.kind not in 'iufc' or residues.dtype.kind not in 'iufc'
        or not np.isfinite(poles).all() or not np.isfinite(residues).all()):
        raise ValueError('poles/residues require matching finite nonempty vectors')
    n=operator.mass.shape[0];p=operator.degree;q=p-1;cells=len(operator.faces_m)-1
    # Foreign banded matrices need not have separable element interiors.
    # Keep their full couplings through the band path, never discard them.
    separable=True
    for matrix in (operator.mass,operator.operator):
        coo=matrix.tocoo()
        interior=((coo.row+1)%p!=0)&((coo.col+1)%p!=0)
        cross=(coo.row+1)//p!=(coo.col+1)//p
        if np.any(interior&cross&(coo.data!=0)): separable=False
    per_band=n*((3*p+1)*16+4)
    per_condensed=cells*((q*q+4*q)*16+q*4)+(cells-1)*68
    shared=n*(2*p+1)*16+residues.size*16
    estimate=(per_condensed if separable and cells>=4 else per_band)*len(poles)+shared
    if estimate > max_factor_mib*2**20: raise MemoryError('Resolvent retained-array plan exceeds budget before band allocation')
    mass=_to_band(operator.mass,p);space=_to_band(operator.operator,p)/(k0*k0)
    inside=np.arange(cells)[:,None]*p+np.arange(q)[None,:]
    edges=np.arange(1,cells)*p-1
    factors=[];fallbacks=0;retained_so_far=shared
    for pole in poles:
        band=space-(1+pole)*mass
        try:
            if not separable or cells < 4: raise np.linalg.LinAlgError('Use full band for nonseparable or small systems')
            blocks=band[p+np.arange(q)[:,None]-np.arange(q)[None,:],inside[:,None,:]]
            lu,piv=_factor_cells(np.ascontiguousarray(blocks))
            coupling=np.zeros((cells,2,q),complex);reverse=np.zeros((cells,q,2),complex)
            for c in range(cells):
                for side,b in enumerate([c*p-1,(c+1)*p-1]):
                    if 0 <= b < n:
                        coupling[c,side]=band[p+b-inside[c],inside[c]]
                        reverse[c,:,side]=band[p+inside[c]-b,b]
            response=_solve_cells(lu,piv,reverse)
            schur=np.einsum('cei,cij->cej',coupling,response)
            diag=band[p,edges]-schur[:-1,1,1]-schur[1:,0,0]
            upper=band[0,edges[1:]]-schur[1:-1,0,1]
            lower=band[2*p,edges[:-1]]-schur[1:-1,1,0]
            *tri,info=get_lapack_funcs('gttrf',(diag,))(lower,diag,upper)
            if info: raise np.linalg.LinAlgError('Interface Schur factor unusable')
            factors.append(('condensed',lu,piv,coupling,response,tuple(tri)))
        except np.linalg.LinAlgError:
            if retained_so_far+per_band > max_factor_mib*2**20:
                raise MemoryError('Full-band fallback exceeds retained budget before band allocation')
            storage=np.zeros((3*p+1,n),complex,order='F');storage[p:]=band
            lu,piv,info=get_lapack_funcs('gbtrf',(storage,))(storage,p,p,overwrite_ab=1)
            if info: raise np.linalg.LinAlgError('Full resolvent is singular')
            factors.append(('band',lu,piv));fallbacks+=1
        for value in factors[-1][1:]:
            retained_so_far+=sum(x.nbytes for x in value) if isinstance(value,tuple) else value.nbytes
        if retained_so_far > max_factor_mib*2**20:
            raise MemoryError('Retained factors exceed budget during preparation')
    retained=mass.nbytes+residues.size*16
    for factor in factors:
        for value in factor[1:]:
            if isinstance(value,tuple): retained+=sum(x.nbytes for x in value)
            else: retained+=value.nbytes
    if retained > max_factor_mib*2**20: raise MemoryError('Actual retained factors exceed budget')
    return CondensedResolventPlan(mass,tuple(factors),residues.astype(complex,copy=True),p,retained,fallbacks)
