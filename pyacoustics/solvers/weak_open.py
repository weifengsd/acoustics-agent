"""Experimental spectral depth Green function with an exact fluid halfspace DtN.

Top pressure is zero. The lower mesh endpoint is retained and represents an
interface to a homogeneous exterior. Horizontal wavenumbers are real here;
no contour continuation or full radial field is certified by this function.
"""
from numbers import Real
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_banded
from scipy.special import j0
from .weak_depth import WeakDepthOperator,_to_band,_positive_integer


def solve_open_weak_green(operator,source_depth_m,source_density,receiver_depths_m,horizontal_wavenumber,exterior_potential,exterior_density,*,max_solve_mib=256.):
    """Return outgoing spectral pressure with flux i*alpha*p/rho at the bottom."""
    if isinstance(horizontal_wavenumber,(bool,np.bool_)) or not isinstance(horizontal_wavenumber,Real) or not np.isfinite(horizontal_wavenumber) or horizontal_wavenumber<0:
        raise ValueError('horizontal wavenumber must be finite real and nonnegative')
    return prepare_open_weak_green(operator,source_depth_m,source_density,receiver_depths_m,exterior_potential,exterior_density,max_solve_mib=max_solve_mib).solve(horizontal_wavenumber)


def prepare_open_weak_green(operator,source_depth_m,source_density,receiver_depths_m,exterior_potential,exterior_density,*,max_solve_mib=256.):
    """Bind band matrices, source load and local receiver interpolation once."""
    if not isinstance(operator,WeakDepthOperator) or operator.bottom_boundary!='retained':
        raise ValueError('Open weak Green function requires a retained lower endpoint')
    for value,name in ((exterior_density,'exterior density'),(max_solve_mib,'max_solve_mib')):
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real) or not np.isfinite(value) or value<=0:
            raise ValueError(f'{name} must be finite real and in its positive range')
    potential=np.asarray(exterior_potential)
    if potential.ndim!=0 or potential.dtype.kind not in 'iufc' or not np.isfinite(potential) or complex(potential).imag<0:
        raise ValueError('exterior potential must be a finite passive scalar')
    receivers=np.asarray(receiver_depths_m)
    if receivers.ndim!=1 or receivers.size==0 or receivers.dtype.kind not in 'iuf' or not np.isfinite(receivers).all() or np.any(receivers<operator.faces_m[0]) or np.any(receivers>operator.faces_m[-1]):
        raise ValueError('receiver depths must be finite coordinates inside the mesh')
    n=operator.mass.shape[0];p=operator.degree
    estimate=n*((6*p+3)*16+64)+16*len(receivers)*(p+2)
    if estimate>max_solve_mib*2**20:raise MemoryError('Open weak band-array plan exceeds limits before conversion')
    load=operator.point_source_load(source_depth_m,source_density).astype(complex)
    mass=_to_band(operator.mass,p);space=_to_band(operator.operator,p);evaluation=[]
    for depth in receivers:
        cell,x,_width=operator._location(float(depth));weights=operator._shape(x).copy()
        indices=np.arange(cell*p,cell*p+p+1)-1
        mask=indices>=0;evaluation.append((indices[mask],weights[mask]))
    retained=mass.nbytes+space.nbytes+load.nbytes+sum(i.nbytes+w.nbytes for i,w in evaluation)
    return OpenWeakGreenPlan(mass,space,load,tuple(evaluation),complex(potential),float(exterior_density),p,estimate,retained)


def _band_product(matrix,values,p):
    n=len(values);result=np.zeros(n,complex)
    for offset in range(-p,p+1):
        first=max(0,-offset);last=min(n,n-offset)
        if last>first:result[first+offset:last+offset]+=matrix[p+offset,first:last]*values[first:last]
    return result


@dataclass(frozen=True)
class OpenWeakGreenPlan:
    mass_band: np.ndarray
    space_band: np.ndarray
    load: np.ndarray
    receiver_evaluation: tuple
    exterior_potential: complex
    exterior_density: float
    bandwidth: int
    estimated_solve_array_bytes: int
    retained_array_bytes: int

    def solve(self,horizontal_wavenumber):
        if isinstance(horizontal_wavenumber,(bool,np.bool_)) or not isinstance(horizontal_wavenumber,Real) or not np.isfinite(horizontal_wavenumber) or horizontal_wavenumber<0:
            raise ValueError('horizontal wavenumber must be finite real and nonnegative')
        horizontal=float(horizontal_wavenumber);squared=horizontal*horizontal
        if not np.isfinite(squared):raise ValueError('squared horizontal wavenumber is nonfinite')
        alpha=np.sqrt(self.exterior_potential-squared)
        if alpha.imag<0 or alpha.real<0:raise RuntimeError('Open weak exterior radiation branch is unresolved')
        p=self.bandwidth;matrix=squared*self.mass_band-self.space_band
        matrix[p,-1]-=1j*alpha/self.exterior_density
        values=solve_banded((p,p),matrix,self.load)
        if not np.isfinite(values).all():raise FloatingPointError('Open weak spectral solution is nonfinite')
        relative=float(np.linalg.norm(_band_product(matrix,values,p)-self.load)/max(float(np.linalg.norm(self.load)),np.finfo(float).tiny))
        if relative>1e-9:raise RuntimeError('Open weak spectral solve failed residual validation')
        pressure=np.array([weights@values[indices] for indices,weights in self.receiver_evaluation])
        info={'experimental':True,'registered_provider':False,'boundary':'exact homogeneous-fluid outgoing DtN at retained endpoint',
            'horizontal_wavenumber_per_m':horizontal,'exterior_vertical_wavenumber_per_m':[float(alpha.real),float(alpha.imag)],
            'maximum_linear_residual':relative,'bottom_pressure':[float(values[-1].real),float(values[-1].imag)],
            'bottom_flux':[float((1j*alpha*values[-1]/self.exterior_density).real),float((1j*alpha*values[-1]/self.exterior_density).imag)],
            'estimated_solve_array_bytes':self.estimated_solve_array_bytes,'prepared_retained_array_bytes':self.retained_array_bytes,
            'budget_scope':'prepared band, source/interpolation and solve arrays; excludes source sparse operator, LAPACK workspace, Python and RSS'}
        return pressure,info


def integrate_open_weak_field(operator,source_depth_m,source_density,receiver_depths_m,ranges_m,exterior_potential,exterior_density,*,maximum_horizontal_wavenumber,samples=2049,max_solve_mib=256.,max_field_mib=256.):
    """Stream Simpson's real-wavenumber J0 integral without a Green grid.

    Spectral cutoff and sampling are explicit numerical controls. This function
    does not certify the infinite tail or provide complex-contour continuation.
    """
    _positive_integer(samples,'samples',17)
    if samples%2!=1:raise ValueError('Simpson integration requires an odd sample count')
    for value,name in ((maximum_horizontal_wavenumber,'maximum horizontal wavenumber'),(max_field_mib,'max_field_mib')):
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real) or not np.isfinite(value) or value<=0:
            raise ValueError(f'{name} must be finite real and positive')
    ranges=np.asarray(ranges_m);receivers=np.asarray(receiver_depths_m)
    if ranges.ndim!=1 or ranges.size==0 or ranges.dtype.kind not in 'iuf' or not np.isfinite(ranges).all() or np.any(ranges<=0):
        raise ValueError('ranges must be finite positive real values')
    if receivers.ndim!=1 or receivers.size==0:raise ValueError('receiver depths must be a nonempty vector')
    spacing=float(maximum_horizontal_wavenumber)/(samples-1)
    if spacing*float(ranges.max())>=np.pi:raise ValueError('spectral spacing does not resolve the longest receiver range')
    estimate=3*16*len(receivers)*len(ranges)+32*(len(receivers)+len(ranges))
    if estimate>max_field_mib*2**20:raise MemoryError('Open weak delivered-field plan exceeds limits before source/band preparation')
    plan=prepare_open_weak_green(operator,source_depth_m,source_density,receivers,exterior_potential,exterior_density,max_solve_mib=max_solve_mib)
    pressure=np.zeros((len(receivers),len(ranges)),complex);maximum_residual=0.
    for index in range(samples):
        horizontal=index*spacing;green,info=plan.solve(horizontal)
        weight=1 if index in (0,samples-1) else 4 if index%2 else 2
        pressure+=weight*horizontal*green[:,None]*j0(horizontal*ranges)[None,:]
        maximum_residual=max(maximum_residual,info['maximum_linear_residual'])
    pressure*=2*spacing/3
    if not np.isfinite(pressure).all():raise FloatingPointError('Open weak integrated field is nonfinite')
    return pressure,{'experimental':True,'registered_provider':False,'spectral_samples':samples,
        'maximum_horizontal_wavenumber_per_m':float(maximum_horizontal_wavenumber),'spectral_spacing_per_m':spacing,
        'phase_convention':'exp(-i omega t), positive unit-source exp(ikR)/R',
        'integration':'streamed Simpson J0; no gain or phase fit','maximum_linear_residual':maximum_residual,
        'prepared_retained_array_bytes':plan.retained_array_bytes,'estimated_field_array_bytes':estimate,
        'infinite_tail_or_contour_certified':False,'green_grid_retained':False}
