"""Experimental fluid depth operator; not a forward-model provider.

Assemble (p'/rho)' + potential*p/rho = lambda*p/rho in weak form.
Mesh faces must include every material discontinuity. Pressure is continuous;
normal flux matching follows from the weak form. The top is Dirichlet; the
bottom is either Dirichlet or retained for a separately supplied boundary law.
Potential is supplied in inverse square metres; no loss-unit conversion occurs.
"""
from dataclasses import dataclass
from numbers import Real
import numpy as np
from numpy.polynomial.legendre import Legendre,leggauss
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.linalg.lapack import get_lapack_funcs


def _positive_integer(value,name,minimum=1,maximum=None):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<minimum or (maximum is not None and value>maximum):
        raise ValueError(f'{name} must be an integer in its allowed range')


def _basis(degree):
    nodes=np.r_[-1.,Legendre.basis(degree).deriv().roots(),1.]
    polynomials=[]
    for i,x in enumerate(nodes):
        p=np.poly1d([1.])
        for j,y in enumerate(nodes):
            if i!=j:p*=np.poly1d([1.,-y])/(x-y)
        polynomials.append(p)
    return nodes,tuple(polynomials)


@dataclass(frozen=True)
class WeakDepthOperator:
    """Retained sparse matrices and interpolation metadata."""
    faces_m: np.ndarray
    nodes_m: np.ndarray
    degree: int
    mass: object
    operator: object
    polynomials: tuple
    retained_array_bytes: int
    budget_scope: str = 'retained sparse matrix and mesh arrays; excludes assembly scratch, callback data, factorization, fields and RSS'
    bottom_boundary: str = 'dirichlet'

    def _location(self,depth):
        if isinstance(depth,(bool,np.bool_)) or not isinstance(depth,Real) or not np.isfinite(depth) or not self.faces_m[0]<=depth<=self.faces_m[-1]:
            raise ValueError('depth must be a finite real coordinate inside the closed domain')
        cell=min(int(np.searchsorted(self.faces_m,depth,side='right')-1),len(self.faces_m)-2)
        width=self.faces_m[cell+1]-self.faces_m[cell]
        return cell,2*(depth-self.faces_m[cell])/width-1,width

    def pressure_at(self,coefficients,depth):
        values=np.asarray(coefficients)
        if values.ndim!=1 or values.dtype.kind not in 'iufc' or values.size!=self.mass.shape[0] or not np.isfinite(values).all():
            raise ValueError('coefficients must contain all finite interior degrees of freedom')
        cell,x,_width=self._location(depth)
        full=np.r_[0.,values,0.] if self.bottom_boundary=='dirichlet' else np.r_[0.,values]
        local=full[cell*self.degree:cell*self.degree+self.degree+1]
        return np.dot(self._shape(x),local)

    def _shape(self,x):
        # Cardinal endpoint values are exact; avoid polynomial roundoff leaking
        # a nonzero pressure at a prescribed Dirichlet boundary.
        if x in (-1.,1.):
            values=np.zeros(self.degree+1);values[0 if x==-1. else -1]=1.
            return values
        return np.array([p(x) for p in self.polynomials])

    def point_source_load(self,depth,density):
        """Weak delta load phi(depth)/rho(depth), with no fitted gain."""
        cell,x,_width=self._location(depth)
        if depth in (self.faces_m[0],self.faces_m[-1]):
            raise ValueError('point source must lie strictly inside the closed domain')
        if isinstance(density,(bool,np.bool_)) or not isinstance(density,Real) or not np.isfinite(density) or density<=0:
            raise ValueError('source density must be a finite positive real value')
        full=np.zeros(len(self.nodes_m))
        full[cell*self.degree:cell*self.degree+self.degree+1]=self._shape(x)/density
        if not np.isfinite(full).all():raise FloatingPointError('Weak point-source load overflowed')
        return full[1:-1] if self.bottom_boundary=='dirichlet' else full[1:]

    def project_point_source(self,depth,density):
        return spsolve(self.mass,self.point_source_load(depth,density))


def assemble_weak_depth(faces_m,density_at,potential_at,*,degree=4,max_unknowns=200000,max_operator_mib=256.,bottom_boundary='dirichlet'):
    """Assemble sparse fluid matrices after retained-array admission.

    Callbacks receive the interior Gauss coordinates of one element and must
    return arrays of the same shape. Density must be real, finite and positive.
    Potential may be complex and must be finite. No passive-physics certification
    or open-halfspace boundary is implied by this mathematical assembly helper.
    A retained endpoint alone has no radiation law; use an explicit DtN solve.
    """
    _positive_integer(degree,'degree',2,8);_positive_integer(max_unknowns,'max_unknowns')
    if bottom_boundary not in ('dirichlet','retained'):raise ValueError('bottom_boundary must be dirichlet or retained')
    if isinstance(max_operator_mib,(bool,np.bool_)) or not isinstance(max_operator_mib,Real) or not np.isfinite(max_operator_mib) or max_operator_mib<=0:
        raise ValueError('max_operator_mib must be a finite positive real value')
    faces=np.asarray(faces_m)
    if faces.ndim!=1 or faces.size<2 or faces.dtype.kind not in 'iuf' or not np.isfinite(faces).all() or faces[0]<0 or np.any(np.diff(faces)<=0):
        raise ValueError('faces must be finite real, nonnegative and strictly increasing')
    faces=faces.astype(float,copy=True);cells=len(faces)-1;unknowns=cells*degree-(1 if bottom_boundary=='dirichlet' else 0)
    entries=cells*(degree+1)**2
    upper=2*(entries*24+(unknowns+1)*8)+(cells*degree+1+len(faces)+(degree+1)**2)*8
    if unknowns>max_unknowns or upper>max_operator_mib*2**20:
        raise MemoryError('Weak depth retained-array plan exceeds limits before quadrature or matrix allocation')
    nodes,polynomials=_basis(degree);points,weights=leggauss(degree+4)
    shape=np.stack([p(points) for p in polynomials],axis=-1)
    derivative=np.stack([p.deriv()(points) for p in polynomials],axis=-1)
    global_nodes=np.empty(cells*degree+1)
    # Fill COO storage directly. Scalar Python lists retain hundreds of
    # thousands of boxed numbers on fine meshes without changing quadrature.
    rows=np.empty(entries,np.int64);columns=np.empty(entries,np.int64)
    mvalues=None;hvalues=None
    local_entries=(degree+1)**2
    for cell,(left,right) in enumerate(zip(faces,faces[1:])):
        width=right-left;z=(left+right)/2+points*width/2
        rho=np.asarray(density_at(z));potential=np.asarray(potential_at(z))
        if rho.shape!=z.shape or rho.dtype.kind not in 'iuf' or not np.isfinite(rho).all() or np.any(rho<=0):
            raise ValueError('density callback must return matching finite positive real values')
        if potential.shape!=z.shape or potential.dtype.kind not in 'iufc' or not np.isfinite(potential).all():
            raise ValueError('potential callback must return matching finite real or complex values')
        w=weights*width/(2*rho);gradient=derivative*2/width
        local_mass=shape.T@(w[:,None]*shape)
        local_operator=shape.T@((w*potential)[:,None]*shape)-gradient.T@(w[:,None]*gradient)
        if not np.isfinite(local_mass).all() or not np.isfinite(local_operator).all():
            raise FloatingPointError('Weak depth element assembly overflowed')
        indices=np.arange(cell*degree,cell*degree+degree+1)
        global_nodes[indices]=(left+right)/2+nodes*width/2
        rr,cc=np.meshgrid(indices,indices,indexing='ij')
        start=cell*local_entries
        if mvalues is None:
            mvalues=np.empty(entries,dtype=local_mass.dtype)
            hvalues=np.empty(entries,dtype=local_operator.dtype)
        else:
            mass_dtype=np.result_type(mvalues.dtype,local_mass.dtype)
            operator_dtype=np.result_type(hvalues.dtype,local_operator.dtype)
            if mass_dtype!=mvalues.dtype:
                promoted=np.empty(entries,dtype=mass_dtype)
                promoted[:start]=mvalues[:start];mvalues=promoted
            if operator_dtype!=hvalues.dtype:
                promoted=np.empty(entries,dtype=operator_dtype)
                promoted[:start]=hvalues[:start];hvalues=promoted
        window=slice(start,(cell+1)*local_entries)
        rows[window]=rr.ravel();columns[window]=cc.ravel()
        mvalues[window]=local_mass.ravel();hvalues[window]=local_operator.ravel()
    total=cells*degree+1;stop=-1 if bottom_boundary=='dirichlet' else None
    mass=coo_matrix((mvalues,(rows,columns)),shape=(total,total)).tocsr()[1:stop,1:stop]
    operator=coo_matrix((hvalues,(rows,columns)),shape=(total,total)).tocsr()[1:stop,1:stop]
    retained=faces.nbytes+global_nodes.nbytes+sum(p.coeffs.nbytes for p in polynomials)+sum(a.nbytes for matrix in (mass,operator) for a in (matrix.data,matrix.indices,matrix.indptr))
    if retained>max_operator_mib*2**20:raise MemoryError('Weak depth actual retained arrays exceed limits')
    return WeakDepthOperator(faces,global_nodes,degree,mass,operator,polynomials,retained,bottom_boundary=bottom_boundary)


@dataclass(frozen=True)
class WeakRationalPlan:
    """Cached banded factors for X=M^-1 H/k0^2-I, without source scaling."""
    unknowns: int
    bandwidth: int
    factors: tuple
    retained_array_bytes: int
    budget_scope: str = 'retained band LU, RHS and pivot arrays; excludes the source operator, assembly/factorization scratch, fields, Python/LAPACK overhead and RSS'

    def apply(self,coefficients):
        values=np.asarray(coefficients)
        if values.ndim!=1 or values.dtype.kind not in 'iufc' or values.size!=self.unknowns or not np.isfinite(values).all():
            raise ValueError('rational input must contain all finite interior coefficients')
        values=values.astype(complex,copy=True);p=self.bandwidth
        for lu,pivots,right in self.factors:
            rhs=np.zeros(self.unknowns,dtype=complex)
            for offset in range(-p,p+1):
                first=max(0,-offset);last=min(self.unknowns,self.unknowns-offset)
                if last<=first:continue
                rhs[first+offset:last+offset]+=right[p+offset,first:last]*values[first:last]
            if not np.isfinite(rhs).all():raise FloatingPointError('Weak rational RHS overflowed')
            solve=get_lapack_funcs('gbtrs',(lu,))
            answer,info=solve(lu,p,p,rhs[:,None],pivots,overwrite_b=1)
            if info!=0:raise RuntimeError(f'Weak banded solve failed with LAPACK status {info}')
            values=answer[:,0]
            if not np.isfinite(values).all():raise FloatingPointError('Weak rational factor returned a nonfinite state')
        return values


def _to_band(matrix,bandwidth):
    matrix=matrix.tocoo();n=matrix.shape[0]
    if matrix.shape!=(n,n) or np.any(abs(matrix.row-matrix.col)>bandwidth):
        raise ValueError('weak matrix exceeds the declared element bandwidth')
    result=np.zeros((2*bandwidth+1,n),dtype=complex,order='F')
    result[bandwidth+matrix.row-matrix.col,matrix.col]=matrix.data
    return result


def factor_weak_rational(operator,numerator,denominator,reference_wavenumber,*,max_factors=64,max_factor_mib=256.):
    """Cache banded rational factors after an explicit retained-array check.

    This applies mathematical factors only; it does not certify PE accuracy,
    passivity, source normalization or an open radiation boundary.
    """
    if not isinstance(operator,WeakDepthOperator):raise TypeError('operator requires WeakDepthOperator')
    _positive_integer(max_factors,'max_factors')
    if isinstance(reference_wavenumber,(bool,np.bool_)) or not isinstance(reference_wavenumber,Real) or not np.isfinite(reference_wavenumber) or reference_wavenumber<=0:
        raise ValueError('reference wavenumber must be finite, real and positive')
    squared=float(reference_wavenumber)*float(reference_wavenumber)
    if not np.isfinite(squared) or squared<=0:raise ValueError('squared reference wavenumber must be finite and positive')
    if isinstance(max_factor_mib,(bool,np.bool_)) or not isinstance(max_factor_mib,Real) or not np.isfinite(max_factor_mib) or max_factor_mib<=0:
        raise ValueError('max_factor_mib must be finite and positive')
    a,b=np.asarray(numerator),np.asarray(denominator)
    if a.ndim!=1 or a.size==0 or a.shape!=b.shape or a.dtype.kind not in 'iufc' or b.dtype.kind not in 'iufc' or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('rational coefficients must be matching nonempty finite vectors')
    if a.size>max_factors:raise MemoryError('Weak rational factor count exceeds max_factors')
    n=operator.mass.shape[0];p=operator.degree
    upper=int(a.size)*n*((5*p+2)*16+8)
    if upper>max_factor_mib*2**20:raise MemoryError('Weak rational retained-array plan exceeds limits before band allocation or factorization')
    mass=_to_band(operator.mass,p);space=_to_band(operator.operator,p)
    if space.shape!=mass.shape:raise ValueError('weak mass and spatial shapes differ')
    factorize=get_lapack_funcs('gbtrf',(mass,));factors=[];retained=0
    for alpha,beta in zip(a,b):
        left=(1-beta)*mass+(beta/squared)*space
        right=(1-alpha)*mass+(alpha/squared)*space
        if not np.isfinite(left).all() or not np.isfinite(right).all():raise FloatingPointError('Weak rational matrix combination overflowed')
        storage=np.zeros((3*p+1,n),dtype=complex,order='F');storage[p:]=left
        lu,pivots,info=factorize(storage,p,p,overwrite_ab=1)
        if info!=0:raise RuntimeError(f'Weak banded factorization failed with LAPACK status {info}')
        retained+=lu.nbytes+pivots.nbytes+right.nbytes
        if retained>max_factor_mib*2**20:raise MemoryError('Weak rational actual retained arrays exceed limits')
        factors.append((lu,pivots,right))
    return WeakRationalPlan(n,p,tuple(factors),retained)
