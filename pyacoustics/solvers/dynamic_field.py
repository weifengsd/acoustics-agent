"""Experimental streamed finite-contour field from exact-cell depth Green.

This is a scalar-fluid RI spectral candidate/reference, not a PE march or a
registered provider. Space, quadrature, contour and infinite-tail accuracy
remain independent gates, even when the array and residual checks pass.
"""
from numbers import Complex, Real
import numpy as np
from scipy.special import jv
from numba import config

from .dynamic_depth import DynamicDepthPlan


def _count(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


def homogeneous_green(q, k, source, depths, surface):
    """Analytic outgoing halfspace Green, including the local cutoff limit."""
    alpha = np.sqrt(k*k-q*q)
    distance = abs(depths[:, None]-source)
    overlap = np.minimum(depths, source)-surface
    result = np.empty((len(depths), len(q)), complex)
    small = abs(alpha) < 1e-12
    result[:, small] = overlap[:, None]
    a = alpha[~small]
    result[:, ~small] = (1j/(2*a)[None, :]*np.exp(1j*a[None, :]*distance)
                         *(-np.expm1(2j*a[None, :]*overlap[:, None])))
    return result


def integrate_dynamic_field(plan, ranges_m, *, homogeneous_reference_wavenumber,
        maximum_horizontal_wavenumber, contour_depth_per_m, samples=32769,
        endpoint_samples=65, chunk_size=1024, threads=4, max_arrays_mib=256.,
        max_contour_growth=16., progress=None):
    """Keep both contour caps and exact homogeneous source contribution."""
    if not isinstance(plan, DynamicDepthPlan):
        raise TypeError('dynamic field requires a DynamicDepthPlan')
    for count, name, minimum in ((samples, 'samples', 17), (endpoint_samples, 'endpoint_samples', 3),
                                (chunk_size, 'chunk_size', 1), (threads, 'threads', 1)):
        _count(count, name, minimum)
    if samples % 2 != 1 or endpoint_samples % 2 != 1:
        raise ValueError('Simpson sample counts must be odd')
    if threads > config.NUMBA_NUM_THREADS:
        raise ValueError('threads exceeds configured Numba capacity')
    for value, name in ((maximum_horizontal_wavenumber, 'maximum_horizontal_wavenumber'),
                        (contour_depth_per_m, 'contour_depth_per_m'), (max_arrays_mib, 'max_arrays_mib'),
                        (max_contour_growth, 'max_contour_growth')):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite real and positive')
    k = homogeneous_reference_wavenumber
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, Complex) or not np.isfinite(k) or k.real <= 0 or k.imag < 0:
        raise ValueError('homogeneous reference wavenumber must be finite and passive')
    k = complex(k)
    ranges = np.asarray(ranges_m)
    if ranges.ndim != 1 or not ranges.size or ranges.dtype.kind not in 'iuf' or not np.isfinite(ranges).all() or np.any(ranges <= 0):
        raise ValueError('ranges must be a finite positive real vector')
    K, height = float(maximum_horizontal_wavenumber), float(contour_depth_per_m)
    spacing = K/(samples-1)
    if spacing*float(ranges.max()) >= np.pi:
        raise ValueError('spectral spacing does not resolve the longest receiver range')
    if height*float(ranges.max()) > max_contour_growth:
        raise ValueError('contour growth exceeds the declared conditioning limit')
    if progress is not None and not callable(progress):
        raise TypeError('progress must be a callable observer')
    depths = plan.faces_m[plan.receiver_indices]
    source = float(plan.faces_m[plan.source_index])
    surface = float(plan.faces_m[0])
    estimate = (plan.retained_array_bytes+6*16*len(plan.widths_m)*threads
                + 16*chunk_size*(len(ranges)+6*len(depths)+8)
                + 4*16*len(depths)*len(ranges)+32*(len(depths)+len(ranges)))
    if estimate > max_arrays_mib*2**20:
        raise MemoryError('dynamic field array plan exceeds limits before radial allocation')
    field = np.zeros((len(depths), len(ranges)), complex)
    maximum_residual = 0.
    norms = []
    total = samples+2*endpoint_samples
    completed = 0
    legs = ((0j, -1j*height, endpoint_samples), (-1j*height, K-1j*height, samples),
            (K-1j*height, complex(K), endpoint_samples))
    for leg, (start, end, count) in enumerate(legs):
        step = (end-start)/(count-1)
        leg_field = np.zeros_like(field)
        for first in range(0, count, chunk_size):
            indices = np.arange(first, min(first+chunk_size, count))
            q = start+indices*step
            q[indices == count-1] = end
            green, info = plan.solve(q, threads=threads, max_arrays_mib=max_arrays_mib)
            green -= homogeneous_green(q, k, source, depths, surface)
            weights = np.where((indices == 0) | (indices == count-1), 1., np.where(indices % 2, 4., 2.))
            radial = jv(0, q[:, None]*ranges[None, :])
            leg_field += (green*(weights*q)[None, :])@radial
            maximum_residual = max(maximum_residual, info['maximum_linear_residual'])
            completed += len(q)
            if progress is not None:
                progress({'leg': leg, 'completed_samples': completed, 'total_samples': total,
                          'maximum_linear_residual': maximum_residual})
        leg_field *= 2*step/3
        norms.append(float(np.linalg.norm(leg_field)))
        field += leg_field
    direct = np.sqrt(ranges[None, :]**2+(depths[:, None]-source)**2)
    image = np.sqrt(ranges[None, :]**2+(depths[:, None]+source-2*surface)**2)
    field += np.exp(1j*k*direct)/direct-np.exp(1j*k*image)/image
    if not np.isfinite(field).all():
        raise FloatingPointError('dynamic field is nonfinite')
    return field, {'experimental': True, 'registered_provider': False,
        'phase_convention': 'exp(-i omega t), positive unit-source exp(ikR)/R',
        'method': 'finite lower J0 contour, both caps; analytic homogeneous Green subtraction and restoration',
        'samples': samples, 'endpoint_samples': endpoint_samples, 'chunk_size': chunk_size, 'threads': threads,
        'maximum_horizontal_wavenumber_per_m': K, 'contour_depth_per_m': height,
        'spectral_spacing_per_m': spacing, 'homogeneous_reference_wavenumber_per_m': [k.real, k.imag],
        'maximum_linear_residual': maximum_residual, 'leg_field_l2_norms': norms,
        'estimated_array_bytes': estimate, 'retained_depth_array_bytes': plan.retained_array_bytes,
        'budget_scope': 'declared depth worker, radial chunk and delivered arrays; excludes compilation, Python, library overhead and RSS',
        'gain_or_phase_fit': False, 'full_green_grid_retained': False,
        'infinite_tail_certified': False, 'space_or_sampling_certified': False,
        'scope': 'Scalar-fluid RI finite-domain candidate; does not change the default PE algorithm.'}
