"""Experimental exact-cell scalar-fluid depth Green functions.

The endpoints use analytic pressure/flux maps. This is a spectral reference
and candidate depth engine, not a registered PE marching provider. Physical
interfaces, sources and receivers must lie on supplied mesh faces.
"""
from dataclasses import dataclass
from numbers import Real
import numpy as np
from numba import njit, prange, get_num_threads, set_num_threads, config


@njit(cache=True, fastmath=False, parallel=True)
def _solve_batch(widths, potential, densities, source, source_density, receivers,
                 exterior_potential, exterior_density, horizontal):
    n = len(widths)
    pressure = np.empty((len(receivers), len(horizontal)), np.complex128)
    residuals = np.empty(len(horizontal), np.float64)
    for k in prange(len(horizontal)):
        squared = horizontal[k]**2
        cell_diagonal = np.empty(n, np.complex128)
        cell_off = np.empty(n, np.complex128)
        for j in range(n):
            beta = np.sqrt(potential[j]-squared)
            argument = beta*widths[j]
            if abs(argument) < 1e-5:
                a2 = argument*argument
                cell_diagonal[j] = (1-a2/3-a2*a2/45)/(widths[j]*densities[j])
                cell_off[j] = -(1+a2/6+7*a2*a2/360)/(widths[j]*densities[j])
            else:
                cell_diagonal[j] = beta/np.tan(argument)/densities[j]
                cell_off[j] = -beta/np.sin(argument)/densities[j]
        diagonal = np.empty(n, np.complex128)
        for j in range(n-1):
            diagonal[j] = cell_diagonal[j]+cell_diagonal[j+1]
        diagonal[n-1] = cell_diagonal[n-1]-1j*np.sqrt(exterior_potential-squared)/exterior_density
        pivots = diagonal.copy()
        # Adjacent partial pivoting, with second-superdiagonal fill, avoids
        # false singularities at a zero leading principal minor. The full
        # tridiagonal system can still be nonsingular at that point.
        # Reference algorithm: https://www.netlib.org/lapack/complex16/zgtsv.f
        upper = cell_diagonal
        for j in range(n-1):
            upper[j] = cell_off[j+1]
        second = np.zeros(n, np.complex128)
        values = np.zeros(n, np.complex128)
        values[source-1] = 1/source_density
        singular = False
        for j in range(n-1):
            below = cell_off[j+1]
            if abs(pivots[j].real)+abs(pivots[j].imag) >= abs(below.real)+abs(below.imag):
                if pivots[j] == 0:
                    singular = True
                    break
                factor = below/pivots[j]
                pivots[j+1] -= factor*upper[j]
                values[j+1] -= factor*values[j]
            else:
                factor = pivots[j]/below
                pivots[j] = below
                old_next = pivots[j+1]
                pivots[j+1] = upper[j]-factor*old_next
                if j < n-2:
                    second[j] = upper[j+1]
                    upper[j+1] *= -factor
                upper[j] = old_next
                old_value = values[j]
                values[j] = values[j+1]
                values[j+1] = old_value-factor*values[j+1]
        if singular or pivots[n-1] == 0:
            residuals[k] = np.inf
            for j in range(len(receivers)):
                pressure[j, k] = complex(np.nan, np.nan)
            continue
        values[n-1] /= pivots[n-1]
        for j in range(n-2, -1, -1):
            right = values[j]-upper[j]*values[j+1]
            if j < n-2:
                right -= second[j]*values[j+2]
            values[j] = right/pivots[j]
        norm2 = 0.
        for j in range(n):
            error = diagonal[j]*values[j]
            if j > 0:
                error += cell_off[j]*values[j-1]
            if j < n-1:
                error += cell_off[j+1]*values[j+1]
            if j == source-1:
                error -= 1/source_density
            norm2 += error.real*error.real+error.imag*error.imag
        residuals[k] = np.sqrt(norm2)*source_density
        for j in range(len(receivers)):
            pressure[j, k] = 0j if receivers[j] == 0 else values[receivers[j]-1]
    return pressure, residuals


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite real and positive')


def _face_indices(faces, values, name):
    values = np.asarray(values)
    if values.ndim != 1 or not values.size or values.dtype.kind not in 'iuf' or not np.isfinite(values).all():
        raise ValueError(f'{name} must be a nonempty finite real vector')
    indices = np.searchsorted(faces, values)
    if np.any(indices >= len(faces)) or not np.array_equal(faces[indices], values):
        raise ValueError(f'{name} must be exact supplied mesh faces; coordinates are not quantized')
    return indices.astype(np.int64)


@dataclass(frozen=True)
class DynamicDepthPlan:
    faces_m: np.ndarray
    widths_m: np.ndarray
    potential_per_m2: np.ndarray
    density: np.ndarray
    source_index: int
    source_density: float
    receiver_indices: np.ndarray
    exterior_potential: complex
    exterior_density: float
    retained_array_bytes: int

    def solve(self, horizontal_wavenumbers, *, threads=4, max_arrays_mib=256.):
        """Return all requested depth Green functions; retain no full state grid."""
        _positive(max_arrays_mib, 'max_arrays_mib')
        if isinstance(threads, (bool, np.bool_)) or not isinstance(threads, (int, np.integer)) or not 1 <= threads <= config.NUMBA_NUM_THREADS:
            raise ValueError('threads exceeds configured Numba thread capacity')
        q = np.asarray(horizontal_wavenumbers)
        if (q.ndim != 1 or not q.size or q.dtype.kind not in 'iufc' or not np.isfinite(q).all()
                or np.any(q.real < 0) or np.any(q.imag > 0)):
            raise ValueError('dynamic wavenumbers require finite Re>=0 and Im<=0')
        if not np.isfinite(q*q).all():
            raise ValueError('squared dynamic wavenumber is nonfinite')
        # Endpoint/upper, original off-diagonal, diagonal, pivots, second
        # superdiagonal and state per active worker; output buffers included.
        estimated = (self.retained_array_bytes+6*16*len(self.widths_m)*threads
                     + 2*16*q.size*(len(self.receiver_indices)+1))
        if estimated > max_arrays_mib*2**20:
            raise MemoryError('dynamic depth array plan exceeds limits before execution')
        before = get_num_threads()
        try:
            set_num_threads(int(threads))
            pressure, residuals = _solve_batch(self.widths_m, self.potential_per_m2, self.density,
                self.source_index, self.source_density, self.receiver_indices,
                self.exterior_potential, self.exterior_density, q.astype(complex))
        finally:
            set_num_threads(before)
        if not np.isfinite(pressure).all() or not np.isfinite(residuals).all():
            raise FloatingPointError('dynamic depth solve returned nonfinite values')
        maximum = float(np.max(residuals))
        if maximum > 1e-9:
            raise RuntimeError('dynamic depth solve failed residual validation')
        return pressure, {'experimental': True, 'registered_provider': False,
            'maximum_linear_residual': maximum, 'estimated_array_bytes': estimated,
            'retained_array_bytes': self.retained_array_bytes, 'threads': int(threads),
            'budget_scope': 'declared retained/worker/output arrays; excludes Python, compilation, library overhead and RSS',
            'depth_method': 'analytic scalar-fluid cell endpoint flux maps; top pressure release, outgoing homogeneous halfspace',
            'phase_convention': 'exp(-i omega t); positive point-source load delta/rho(source)'}


def prepare_dynamic_depth(faces_m, potential_per_m2, densities, source_depth_m, source_density,
                          receiver_depths_m, exterior_potential, exterior_density, *, max_plan_mib=256.):
    """Bind piecewise-constant fluid cells without interpolating source identity."""
    for value, name in ((source_density, 'source_density'), (exterior_density, 'exterior_density'),
                        (max_plan_mib, 'max_plan_mib')):
        _positive(value, name)
    faces = np.asarray(faces_m)
    if (faces.ndim != 1 or faces.size < 2 or faces.dtype.kind not in 'iuf'
            or not np.isfinite(faces).all() or faces[0] < 0 or np.any(np.diff(faces) <= 0)):
        raise ValueError('faces must be finite nonnegative and strictly increasing')
    n = len(faces)-1
    potentials = np.asarray(potential_per_m2)
    rhos = np.asarray(densities)
    if (potentials.shape != (n,) or potentials.dtype.kind not in 'iufc'
            or not np.isfinite(potentials).all() or np.any(potentials.imag < 0)):
        raise ValueError('cell potentials must be matching finite passive values')
    if rhos.shape != (n,) or rhos.dtype.kind not in 'iuf' or not np.isfinite(rhos).all() or np.any(rhos <= 0):
        raise ValueError('cell densities must be matching finite positive real values')
    exterior = np.asarray(exterior_potential)
    if exterior.ndim != 0 or exterior.dtype.kind not in 'iufc' or not np.isfinite(exterior) or complex(exterior).imag < 0:
        raise ValueError('exterior potential must be a finite passive scalar')
    source = _face_indices(faces, [source_depth_m], 'source')[0]
    if source in (0, n):
        raise ValueError('source must be strictly inside the depth domain')
    receivers = _face_indices(faces, receiver_depths_m, 'receivers')
    estimate = (n*4+1)*8+n*16+receivers.nbytes
    if estimate > max_plan_mib*2**20:
        raise MemoryError('dynamic retained-array plan exceeds limits before copies')
    copied = [faces.astype(float, copy=True), np.diff(faces).astype(float),
              potentials.astype(complex, copy=True), rhos.astype(float, copy=True), receivers.copy()]
    for array in copied:
        array.setflags(write=False)
    retained = sum(a.nbytes for a in copied)
    return DynamicDepthPlan(copied[0], copied[1], copied[2], copied[3], int(source), float(source_density),
                            copied[4], complex(exterior), float(exterior_density), retained)


def prepare_cf4_dynamic_depth(faces_m, density_at, potential_at, source_depth_m, source_density,
                              receiver_depths_m, exterior_potential, exterior_density, *, max_plan_mib=256.):
    """Use two CF4 effective half cells; density must be constant per full cell.

    Caller faces must include material interfaces and requested source/depth
    coordinates. Intermediate effective potentials must remain passive.
    """
    faces = np.asarray(faces_m)
    if (faces.ndim != 1 or faces.size < 2 or faces.dtype.kind not in 'iuf'
            or not np.isfinite(faces).all() or np.any(np.diff(faces) <= 0) or faces[0] < 0):
        raise ValueError('CF4 faces must be finite nonnegative and strictly increasing')
    _positive(max_plan_mib, 'max_plan_mib')
    if (len(faces)-1)*256 > max_plan_mib*2**20:
        raise MemoryError('CF4 preparation plan exceeds limits before callbacks')
    centres = (faces[:-1]+faces[1:])/2
    offsets = np.diff(faces)/(2*np.sqrt(3.))
    r1, r2 = np.asarray(density_at(centres-offsets)), np.asarray(density_at(centres+offsets))
    if r1.shape != centres.shape or r2.shape != centres.shape or not np.array_equal(r1, r2):
        raise ValueError('CF4 dynamic cells require piecewise-constant density inside each full cell')
    v1, v2 = np.asarray(potential_at(centres-offsets)), np.asarray(potential_at(centres+offsets))
    if v1.shape != centres.shape or v2.shape != centres.shape or v1.dtype.kind not in 'iufc' or v2.dtype.kind not in 'iufc':
        raise ValueError('CF4 potential callbacks must return matching numeric values')
    a1, a2 = (3-2*np.sqrt(3.))/12, (3+2*np.sqrt(3.))/12
    potential = np.empty(2*len(centres), complex)
    potential[0::2] = 2*(a2*v1+a1*v2)
    potential[1::2] = 2*(a1*v1+a2*v2)
    half_faces = np.empty(2*len(centres)+1, float)
    half_faces[0::2] = faces
    half_faces[1::2] = centres
    return prepare_dynamic_depth(half_faces, potential, np.repeat(r1, 2), source_depth_m, source_density,
        receiver_depths_m, exterior_potential, exterior_density, max_plan_mib=max_plan_mib)
