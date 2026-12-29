"""Experimental RI closed-waveguide point-source field, including all modes.

Uses the pressure convention exp(-i omega t), outgoing positive exp(ikR)/R
image normalization. This is not a registered provider or an open halfspace.
Real and passive complex symmetric potentials are supported. Exceptional or
unresolved eigenpairs are refused; no real-spectrum fallback is performed.
"""
from numbers import Real
import numpy as np
from scipy.linalg import eigh,eig,eigvalsh
from scipy.special import hankel1
from .weak_depth import WeakDepthOperator,_positive_integer


def _real_vector(values,name,positive=False):
    values=np.asarray(values)
    if values.ndim!=1 or values.size==0 or values.dtype.kind not in 'iuf' or not np.isfinite(values).all() or (positive and np.any(values<=0)):
        raise ValueError(f'{name} must be a nonempty finite real vector')
    return values.astype(float,copy=False)


def synthesize_closed_weak_field(operator,source_depth_m,source_density,receiver_depths_m,ranges_m,*,max_dense_unknowns=1024,max_dense_mib=256.,cutoff_tolerance=1e-14):
    """Synthesize the complete discrete closed spectrum without fitted phase.

    Retained-array admission precedes dense conversion/eigensolution. Limits
    exclude the sparse source operator, eigensolver workspace, Python and RSS.
    All eigenmodes are retained, including evanescent ones. Near-cutoff roots
    are refused rather than deleted. Complex spectra use bilinear mass norms.
    """
    if not isinstance(operator,WeakDepthOperator):raise TypeError('operator requires WeakDepthOperator')
    if operator.bottom_boundary!='dirichlet':raise ValueError('Closed weak field requires two Dirichlet depth boundaries')
    _positive_integer(max_dense_unknowns,'max_dense_unknowns')
    for value,name in ((max_dense_mib,'max_dense_mib'),(cutoff_tolerance,'cutoff_tolerance')):
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real) or not np.isfinite(value) or value<=0:
            raise ValueError(f'{name} must be finite, real and positive')
    receivers=_real_vector(receiver_depths_m,'receiver depths');ranges=_real_vector(ranges_m,'ranges',True)
    if np.any(receivers<operator.faces_m[0]) or np.any(receivers>operator.faces_m[-1]):
        raise ValueError('receiver depth lies outside the closed domain')
    load=operator.point_source_load(source_depth_m,source_density)
    n=operator.mass.shape[0]
    estimate=96*n*n+16*n*(len(receivers)+len(ranges)+4)+16*len(receivers)*len(ranges)
    if n>max_dense_unknowns or estimate>max_dense_mib*2**20:
        raise MemoryError('Closed weak dense-array plan exceeds limits before dense conversion')
    mass=operator.mass.toarray();space=operator.operator.toarray()
    if not np.isfinite(mass).all() or not np.isfinite(space).all():raise FloatingPointError('Closed weak matrices are nonfinite')
    gamma=float(np.sum(space.imag.diagonal())/np.sum(mass.diagonal()))
    tolerance=1e-11*max(float(np.max(abs(space))),float(np.max(abs(mass))),1.)
    if np.max(abs(mass-mass.T))>tolerance or np.max(abs(space-space.T))>tolerance:
        raise ValueError('Closed weak field requires symmetric mass and complex symmetric spatial matrices')
    uniform=np.max(abs(space.imag-gamma*mass))<=tolerance
    if uniform:
        if gamma<0:raise NotImplementedError('Closed weak field does not support gain')
        eigen,vectors=eigh(space.real,mass);roots=eigen.astype(complex)+1j*gamma
        spectral_space=space.real
        spectrum_method='real spectrum with exact uniform imaginary shift'
    else:
        minimum_loss=float(eigvalsh(space.imag,subset_by_index=(0,0))[0])
        if minimum_loss < -tolerance:raise NotImplementedError('Closed weak field requires a passive imaginary spatial form')
        roots,vectors=eig(space,mass)
        if not np.isfinite(roots).all() or not np.isfinite(vectors).all():raise RuntimeError('Closed weak complex eigensystem is nonfinite')
        if np.any(roots.imag<0):raise RuntimeError('Closed weak complex roots have an unresolved passive radiation branch')
        gap=abs(roots[:,None]-roots[None,:]);np.fill_diagonal(gap,np.inf)
        if float(gap.min())<=1e-10*max(float(abs(roots).max()),1.):
            raise RuntimeError('Closed weak complex spectrum has unresolved eigenpairs')
        for column in range(n):
            v=vectors[:,column];bilinear=v.T@mass@v;hermitian=float(np.vdot(v,mass@v).real)
            if abs(bilinear)<=1e-10*hermitian:raise RuntimeError('Closed weak complex mode is near self-orthogonal')
            vectors[:,column]/=np.sqrt(complex(bilinear))
        eigen=roots;spectral_space=space;spectrum_method='complete complex symmetric generalized spectrum'
    gram_error=float(np.max(abs(vectors.T@mass@vectors-np.eye(n))))
    residual=spectral_space@vectors-mass@(vectors*eigen[None,:])
    scale=(np.linalg.norm(spectral_space,ord=np.inf)+abs(eigen)*np.linalg.norm(mass,ord=np.inf))*np.linalg.norm(vectors,axis=0)
    residual_error=float(np.max(np.linalg.norm(residual,axis=0)/np.maximum(scale,np.finfo(float).tiny)))
    if gram_error>1e-9 or residual_error>1e-10:
        raise RuntimeError('Closed weak eigensystem failed normalization or residual validation')
    if np.min(roots.imag)<-tolerance:raise RuntimeError('Closed weak complex roots violate the passive radiation branch')
    if np.any(abs(roots)<=cutoff_tolerance):
        raise RuntimeError('Closed weak spectrum contains an unresolved cutoff root')
    wave=np.sqrt(roots);source=load@vectors
    evaluation=np.zeros((len(receivers),n))
    for i,depth in enumerate(receivers):
        if depth not in (operator.faces_m[0],operator.faces_m[-1]):evaluation[i]=operator.point_source_load(float(depth),1.)
    modes=evaluation@vectors
    radial=hankel1(0,wave[:,None]*ranges[None,:])
    pressure=1j*np.pi*(modes*source[None,:])@radial
    if not np.isfinite(pressure).all():raise FloatingPointError('Closed weak field is nonfinite')
    info={'experimental':True,'registered_provider':False,'boundary':'Dirichlet at both depth endpoints',
        'phase_convention':'exp(-i omega t), outgoing exp(+ikR)',
        'pressure_reference':'positive unit-point-source image Green function exp(ikR)/R',
        'modal_prefactor':'i*pi; weak source load phi(source)/rho(source)',
        'discrete_modes_retained':n,'propagating_modes':int(np.count_nonzero(roots.real>0)),
        'evanescent_modes':int(np.count_nonzero(roots.real<0)),'modes_removed':0,
        'mass_gram_max_abs_error':gram_error,'maximum_generalized_residual':residual_error,
        'spectrum_method':spectrum_method,'normalization':'bilinear mass; no conjugation for complex modal residues',
        'uniform_imaginary_potential_per_m2':gamma if uniform else None,'estimated_retained_array_bytes':estimate,
        'budget_scope':'dense matrices, eigenbasis, radial and delivered arrays; excludes sparse source operator, eigensolver workspace, Python and RSS'}
    return pressure,info
