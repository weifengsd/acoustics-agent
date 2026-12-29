"""Experimental finite J0 integral along a lower rectangular contour.

This is an open weak Green-function helper, not a registered PE provider.
Both vertical end segments are retained. The cutoff is finite and the caller
must separately verify space, sampling, deformation and infinite-tail errors.
"""
from numbers import Complex, Real
import numpy as np
from scipy.linalg import eig_banded, solve_banded
from scipy.special import jv

from .weak_depth import WeakDepthOperator, _positive_integer, _to_band, assemble_weak_depth
from .weak_open import OpenWeakGreenPlan, _band_product, prepare_open_weak_green


def solve_lower_weak_green(plan, horizontal_wavenumber):
    """Solve Re(q)>=0, Im(q)<=0 with the same outgoing exterior DtN.

    On this quadrant, a passive exterior potential gives Im(V-q*q)>=0.
    The principal vertical square root therefore retains the real-axis
    outgoing branch without conjugating a root or flipping its sign.
    """
    q = horizontal_wavenumber
    if (isinstance(q, (bool, np.bool_)) or not isinstance(q, Complex)
            or not np.isfinite(q) or q.real < 0 or q.imag > 0):
        raise ValueError('lower contour wavenumber requires finite Re>=0 and Im<=0')
    if not isinstance(plan, OpenWeakGreenPlan):
        raise TypeError('lower contour solve requires an OpenWeakGreenPlan')
    q = complex(q)
    squared = q*q
    if not np.isfinite(squared):
        raise ValueError('squared contour wavenumber is nonfinite')
    alpha = np.sqrt(plan.exterior_potential-squared)
    if alpha.imag < 0 or alpha.real < 0:
        raise RuntimeError('lower contour exterior radiation branch is unresolved')
    p = plan.bandwidth
    matrix = squared*plan.mass_band-plan.space_band
    matrix[p, -1] -= 1j*alpha/plan.exterior_density
    values = solve_banded((p, p), matrix, plan.load)
    if not np.isfinite(values).all():
        raise FloatingPointError('lower contour solution is nonfinite')
    residual = float(np.linalg.norm(_band_product(matrix, values, p)-plan.load)
                     / max(float(np.linalg.norm(plan.load)), np.finfo(float).tiny))
    if residual > 1e-9:
        raise RuntimeError('lower contour solve failed residual validation')
    pressure = np.array([weights@values[indices] for indices, weights in plan.receiver_evaluation])
    return pressure, residual


def _passive_weak_form(operator):
    imaginary = operator.operator.imag.tocsc()
    if not imaginary.nnz or not np.any(imaginary.data):
        return 0.
    difference = imaginary-imaginary.T
    scale = max(float(np.max(abs(imaginary.data))), np.finfo(float).tiny)
    if difference.nnz and np.max(abs(difference.data)) > 1e-12*scale:
        raise ValueError('lower contour requires a symmetric weak imaginary form')
    lower = _to_band(imaginary, operator.degree)[operator.degree:].real.copy()
    least = float(eig_banded(lower, lower=True, eigvals_only=True,
                            select='i', select_range=(0, 0), check_finite=False)[0])
    if least < -1e-10*scale:
        raise ValueError('lower contour requires a passive weak imaginary form')
    return least


def integrate_lower_weak_field(operator, source_depth_m, source_density,
        receiver_depths_m, ranges_m, exterior_potential, exterior_density, *,
        maximum_horizontal_wavenumber, contour_depth_per_m, samples=4097,
        endpoint_samples=65, max_contour_mib=256., max_contour_growth=16.,
        homogeneous_subtraction_wavenumber=None, max_reference_operator_mib=256.):
    """Stream all three finite-contour legs with the complex line element.

    The contour is 0 -> -i*h -> K-i*h -> K. The two caps are necessary to
    compare the same finite real-axis integral. A growing J0 factor is bounded
    before preparation; no taper or empirical pressure normalization is used.
    """
    if not isinstance(operator, WeakDepthOperator) or operator.bottom_boundary != 'retained':
        raise ValueError('lower contour requires a retained weak depth operator')
    for count, name, minimum in ((samples, 'samples', 17), (endpoint_samples, 'endpoint_samples', 3)):
        _positive_integer(count, name, minimum)
        if count % 2 != 1:
            raise ValueError(f'{name} must be odd for Simpson integration')
    for value, name in ((maximum_horizontal_wavenumber, 'maximum_horizontal_wavenumber'),
                        (contour_depth_per_m, 'contour_depth_per_m'),
                        (max_contour_mib, 'max_contour_mib'), (max_contour_growth, 'max_contour_growth'),
                        (max_reference_operator_mib, 'max_reference_operator_mib')):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite real and positive')
    ranges = np.asarray(ranges_m)
    receivers = np.asarray(receiver_depths_m)
    if (ranges.ndim != 1 or ranges.size == 0 or ranges.dtype.kind not in 'iuf'
            or not np.isfinite(ranges).all() or np.any(ranges <= 0)):
        raise ValueError('ranges must be a finite positive real vector')
    if receivers.ndim != 1 or not receivers.size:
        raise ValueError('receiver depths must be a nonempty vector')
    K = float(maximum_horizontal_wavenumber)
    height = float(contour_depth_per_m)
    spacing = K/(samples-1)
    if spacing*float(ranges.max()) >= np.pi:
        raise ValueError('contour spacing does not resolve the longest receiver range')
    if height*float(ranges.max()) > max_contour_growth:
        raise ValueError('contour J0 growth exceeds the declared conditioning limit')
    n = operator.mass.shape[0]
    p = operator.degree
    reference_k = homogeneous_subtraction_wavenumber
    if reference_k is not None:
        if (isinstance(reference_k, (bool, np.bool_)) or not isinstance(reference_k, Complex)
                or not np.isfinite(reference_k) or reference_k.real <= 0 or reference_k.imag < 0):
            raise ValueError('homogeneous subtraction wavenumber must be finite and passive')
        reference_k = complex(reference_k)
        if operator.faces_m[0] != 0.:
            raise ValueError('homogeneous surface-image subtraction requires a zero-depth top')
    plans = 1 if reference_k is None else 2
    estimate = (plans*(n*((6*p+3)*16+64) + 16*len(receivers)*(p+2))
                + n*(p+1)*8 + 4*16*len(receivers)*len(ranges)
                + 64*(len(ranges)+len(receivers)))
    if estimate > max_contour_mib*2**20:
        raise MemoryError('lower contour array plan exceeds limits before band conversion')
    least = _passive_weak_form(operator)
    plan = prepare_open_weak_green(operator, source_depth_m, source_density,
        receivers, exterior_potential, exterior_density, max_solve_mib=max_contour_mib)
    reference_plan = None
    reference_retained = 0
    if reference_k is not None:
        # Subtract the *discretized* homogeneous Green function on the same
        # mesh. This cancels the point-load/high-q discretization response;
        # restore the exact spherical direct-minus-image field afterwards.
        reference_operator = assemble_weak_depth(operator.faces_m,
            lambda z: np.ones_like(z)*source_density,
            lambda z: np.ones_like(z)*reference_k**2, degree=p,
            bottom_boundary='retained', max_unknowns=n,
            max_operator_mib=max_reference_operator_mib)
        reference_retained = reference_operator.retained_array_bytes
        reference_plan = prepare_open_weak_green(reference_operator, source_depth_m,
            source_density, receivers, reference_k**2, source_density,
            max_solve_mib=max_contour_mib)
    pressure = np.zeros((len(receivers), len(ranges)), complex)
    residual = 0.
    leg_norms = []
    legs = ((0j, -1j*height, endpoint_samples),
            (-1j*height, K-1j*height, samples),
            (K-1j*height, complex(K), endpoint_samples))
    for start, end, count in legs:
        step = (end-start)/(count-1)
        field = np.zeros_like(pressure)
        for index in range(count):
            q = end if index == count-1 else start+index*step
            green, error = solve_lower_weak_green(plan, q)
            if reference_plan is not None:
                baseline, baseline_error = solve_lower_weak_green(reference_plan, q)
                green -= baseline
                error = max(error, baseline_error)
            weight = 1 if index in (0, count-1) else 4 if index % 2 else 2
            field += weight*q*green[:, None]*jv(0, q*ranges)[None, :]
            residual = max(residual, error)
        field *= 2*step/3
        leg_norms.append(float(np.linalg.norm(field)))
        pressure += field
    if reference_k is not None:
        direct = np.sqrt(ranges[None, :]**2+(receivers[:, None]-source_depth_m)**2)
        image = np.sqrt(ranges[None, :]**2+(receivers[:, None]+source_depth_m)**2)
        pressure += np.exp(1j*reference_k*direct)/direct-np.exp(1j*reference_k*image)/image
    if not np.isfinite(pressure).all():
        raise FloatingPointError('lower contour integrated pressure is nonfinite')
    return pressure, {
        'experimental': True, 'registered_provider': False,
        'integration': 'finite lower rectangular J0 contour with both vertical caps',
        'spectral_samples': samples, 'endpoint_samples_per_cap': endpoint_samples,
        'maximum_horizontal_wavenumber_per_m': K, 'spectral_spacing_per_m': spacing,
        'contour_depth_per_m': height, 'contour_growth_exponent': height*float(ranges.max()),
        'leg_field_l2_norms': leg_norms, 'maximum_linear_residual': residual,
        'weak_imaginary_form_minimum_eigenvalue': least,
        'phase_convention': 'exp(-i omega t), positive unit-source exp(ikR)/R',
        'gain_or_phase_fit': False, 'green_grid_retained': False,
        'homogeneous_subtraction_wavenumber_per_m': None if reference_k is None else [reference_k.real, reference_k.imag],
        'reference_operator_retained_array_bytes': reference_retained,
        'estimated_array_bytes': estimate, 'prepared_retained_array_bytes': plan.retained_array_bytes,
        'budget_scope': 'declared bands, source/interpolation, passivity band and field arrays; reference sparse operator has separate budget; excludes original sparse operator, eigensolver/LAPACK workspace, Python and RSS',
        'infinite_tail_certified': False, 'contour_deformation_certified': False,
        'scope': 'Finite weak discretization and finite cutoff; independently verify all controls and continuous physics.'}
