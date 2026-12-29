"""Typed 2D external ray geometry, without invented 3D or dynamic quantities."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
from collections.abc import Mapping
import numpy as np
from .forward_ray_geometry import ATGeometryRayFile

SOURCE_AXES_2D = ('frequency', 'source_depth')


def _vector(value, name):
    if (not isinstance(value, np.ndarray) or value.ndim != 1 or not value.size
            or not np.issubdtype(value.dtype, np.number) or np.iscomplexobj(value)
            or not np.isfinite(value).all()):
        raise ValueError(f'{name} requires a finite real nonempty vector')


@dataclass(frozen=True)
class RayGeometryPath2D:
    position_m: np.ndarray
    launch_declination_deg: float
    terminal_top_bounces: int
    terminal_bottom_bounces: int
    position_axes: tuple[str, ...] = ('range', 'depth')
    sampling: str = 'external-write-sampled'
    termination: str = 'external-record; finite-domain-not-certified'

    @property
    def point_count(self): return len(self.position_m)

    def validate(self):
        a = self.position_m
        if (not isinstance(a, np.ndarray) or a.ndim != 2 or a.shape[1] != 2 or not len(a)
                or not np.issubdtype(a.dtype, np.number) or np.iscomplexobj(a) or not np.isfinite(a).all()):
            raise ValueError('2D ray geometry requires a finite real nonempty (point, range/depth) array')
        if (isinstance(self.launch_declination_deg, (bool, np.bool_)) or np.iscomplexobj(self.launch_declination_deg)
                or np.ndim(self.launch_declination_deg) != 0 or not np.isfinite(self.launch_declination_deg)):
            raise ValueError('Ray declination must be a finite real scalar')
        for value in (self.terminal_top_bounces, self.terminal_bottom_bounces):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError('Terminal bounce counts require nonnegative integers')
        if self.position_axes != ('range', 'depth') or self.sampling != 'external-write-sampled' or self.termination != 'external-record; finite-domain-not-certified':
            raise ValueError('2D external geometry cannot certify full states or finite-domain termination')
        return self


@dataclass(frozen=True)
class RayGeometryFan2D:
    paths: np.ndarray
    declinations_deg: np.ndarray
    source_position_m: np.ndarray

    def validate(self):
        _vector(self.declinations_deg, 'Launch declinations'); _vector(self.source_position_m, 'Source position')
        if (self.source_position_m.shape != (2,) or not isinstance(self.paths, np.ndarray)
                or self.paths.dtype != object or self.paths.shape != self.declinations_deg.shape):
            raise ValueError('2D fan must retain one path per declination and a range/depth source')
        for i, path in enumerate(self.paths):
            if not isinstance(path, RayGeometryPath2D): raise TypeError('2D fan requires typed geometry paths')
            path.validate()
            if not np.array_equal(path.position_m[0], self.source_position_m): raise ValueError('2D ray source differs from fan source')
            if path.launch_declination_deg != self.declinations_deg[i]: raise ValueError('2D launch identity differs from fan axis')
        return self


@dataclass(frozen=True)
class RayGeometryGrid2D:
    fans: np.ndarray
    coordinates: Mapping[str, np.ndarray]
    axes: tuple[str, ...] = SOURCE_AXES_2D
    launch_identity: str = 'original 2D declination in degrees; ordered launch records'

    def validate(self):
        if self.axes != SOURCE_AXES_2D or not isinstance(self.coordinates, Mapping) or set(self.coordinates) != set(self.axes):
            raise ValueError('2D ray grid requires frequency/source-depth coordinates')
        for name, a in self.coordinates.items(): _vector(a, name)
        if np.any(self.coordinates['frequency'] <= 0): raise ValueError('Ray frequencies must be positive')
        if (not isinstance(self.fans, np.ndarray) or self.fans.dtype != object
                or self.fans.shape != tuple(len(self.coordinates[n]) for n in self.axes)):
            raise ValueError('2D fan tensor differs from frequency/source axes')
        if self.launch_identity != 'original 2D declination in degrees; ordered launch records':
            raise ValueError('2D geometry must retain original degree-based launch identity')
        for (f, s), fan in np.ndenumerate(self.fans):
            if not isinstance(fan, RayGeometryFan2D): raise TypeError('2D grid requires typed fans')
            fan.validate()
            if not np.array_equal(fan.source_position_m, [0., self.coordinates['source_depth'][s]]):
                raise ValueError('2D fan source differs from grid source depth')
        return self

    @property
    def ray_count(self): return sum(f.paths.size for f in self.fans.flat)

    @property
    def point_count(self): return sum(p.point_count for f in self.fans.flat for p in f.paths.flat)

    @property
    def array_bytes(self):
        return self.fans.nbytes + sum(a.nbytes for a in self.coordinates.values()) + sum(
            f.paths.nbytes + f.declinations_deg.nbytes + f.source_position_m.nbytes
            + sum(p.position_m.nbytes for p in f.paths.flat) for f in self.fans.flat)


def read_at_ray_geometry_2d(path, *, max_rays=1_000_000, max_points=5_000_000, max_array_bytes=256*1024**2):
    """Stream the complete modern rz file; 2D angles are degrees, not radians."""
    for name, value in (('max_rays', max_rays), ('max_points', max_points), ('max_array_bytes', max_array_bytes)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    with open(path, encoding='utf-8') as file:
        def line():
            for raw in file:
                raw = raw.split('!', 1)[0].strip()
                if raw: return raw
            raise ValueError('AT 2D ray file ended before declared records')
        def tokens(text, count):
            values = text.replace(',', ' ').replace('/', ' ').split()
            if len(values) != count: raise ValueError('AT ray numeric record has wrong size')
            return [v.replace('D', 'E').replace('d', 'e') for v in values]
        def numbers(text, count):
            a = np.asarray([float(v) for v in tokens(text, count)])
            if not np.isfinite(a).all(): raise ValueError('AT ray data must be finite')
            return a
        def integers(text, count, minimum):
            try: values = [Decimal(v) for v in tokens(text, count)]
            except InvalidOperation as e: raise ValueError('Invalid AT ray integer') from e
            if any(not v.is_finite() or v != v.to_integral_value() or v < minimum or v > np.iinfo(np.int64).max for v in values):
                raise ValueError('AT ray counts require exact int64 values in range')
            return tuple(int(v) for v in values)
        title = line(); frequency = float(numbers(line(), 1)[0])
        if frequency <= 0: raise ValueError('AT ray frequency must be positive')
        sources = integers(line(), 3, 1); launches = integers(line(), 2, 1)
        top = float(numbers(line(), 1)[0]); bottom = float(numbers(line(), 1)[0])
        if line().strip("'\"") != 'rz' or sources[:2] != (1, 1) or launches[1] != 1:
            raise ValueError('2D rz geometry requires one source x/y and one azimuth header')
        if top >= bottom: raise ValueError('AT ray nominal boundary depths must be ordered')
        count = math.prod(sources) * math.prod(launches)
        if count > max_rays: raise MemoryError('AT ray count exceeds output budget before allocation')
        records = []; points = 0
        for _ in range(count):
            angle = float(numbers(line(), 1)[0]); n, nt, nb = integers(line(), 3, 0)
            if n < 1: raise ValueError('AT ray requires its source point')
            points += n
            if points > max_points or points * 16 > max_array_bytes:
                raise MemoryError('AT 2D ray point/array budget exceeded before allocation')
            rz = np.empty((n, 2))
            for i in range(n): rz[i] = numbers(line(), 2)
            records.append((angle, nt, nb, rz))
        if any(raw.split('!', 1)[0].strip() for raw in file): raise ValueError('AT ray has undeclared trailing data')
    return ATGeometryRayFile(frequency, sources, launches, tuple(records), (top, bottom))
