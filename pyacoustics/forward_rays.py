"""Model-neutral 3D path diagnostics, independent of AT files and solver tuples."""
from dataclasses import dataclass
from collections.abc import Mapping
import numpy as np

SOURCE_AXES = ("frequency", "source_x", "source_y", "source_depth")
ARRAY_BYTES_PER_POINT = 168


@dataclass(frozen=True)
class RayOutputControls:
    """Output admission; working trace arrays, Python objects and RSS are separate."""
    max_rays: int = 1000000
    max_path_points: int = 5000000
    max_output_mib: float = 256.

    def __post_init__(self):
        from .solvers.bellhop3d.resources import output_budget_mib
        for key in ("max_rays", "max_path_points"):
            value = getattr(self, key)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
            object.__setattr__(self, key, int(value))
        object.__setattr__(self, "max_output_mib", output_budget_mib(self.max_output_mib))


@dataclass(frozen=True)
class RayPath:
    """A traced path, not a pressure response or a receiver-connected eigenray."""
    position_m: np.ndarray
    travel_time_s: np.ndarray
    path_amplitude: np.ndarray
    reflection_phase_rad: np.ndarray
    sound_speed_mps: np.ndarray
    dynamic_q: np.ndarray
    frame_rotation_rad: np.ndarray
    caustic_index: np.ndarray
    top_bounces: np.ndarray
    bottom_bounces: np.ndarray
    launch_elevation_deg: float
    launch_azimuth_deg: float
    termination: str

    @property
    def point_count(self):
        return len(self.position_m)

    @property
    def array_bytes(self):
        return sum(getattr(self, name).nbytes for name in (
            "position_m", "travel_time_s", "path_amplitude", "reflection_phase_rad", "sound_speed_mps",
            "dynamic_q", "frame_rotation_rad", "caustic_index", "top_bounces", "bottom_bounces"))

    def validate(self):
        if not isinstance(self.position_m,np.ndarray):raise TypeError("RayPath arrays must be numpy arrays")
        n = self.point_count
        shapes = {"position_m": (n,3), "dynamic_q": (n,2,2)}
        for key in ("position_m", "travel_time_s", "path_amplitude", "reflection_phase_rad", "sound_speed_mps",
                    "dynamic_q", "frame_rotation_rad", "caustic_index", "top_bounces", "bottom_bounces"):
            a = np.asarray(getattr(self,key))
            if not isinstance(getattr(self,key),np.ndarray):raise TypeError(f"RayPath {key} must be a numpy array")
            if n < 1 or a.shape != shapes.get(key,(n,)) or not np.issubdtype(a.dtype,np.number) or not np.isfinite(a).all():
                raise ValueError(f"RayPath {key} requires finite values with one entry per path point")
            if key in {"travel_time_s", "path_amplitude", "dynamic_q"}:
                if not np.iscomplexobj(a):raise TypeError(f"RayPath {key} requires explicit complex data")
            elif np.iscomplexobj(a):raise TypeError(f"RayPath {key} must be real")
            if key in {"top_bounces", "bottom_bounces"}:
                if not np.issubdtype(a.dtype,np.integer) or np.any(a<0) or np.any(np.diff(a)<0):
                    raise ValueError(f"RayPath {key} requires nondecreasing nonnegative integer counts")
        if np.any(self.sound_speed_mps<=0) or np.any(self.travel_time_s.real<0) or np.any(np.diff(self.travel_time_s.real)<0):
            raise ValueError("RayPath requires positive speeds and nondecreasing nonnegative travel time")
        if self.travel_time_s[0] != 0:
            raise ValueError("RayPath travel time must start at the source with zero time")
        for value in (self.launch_elevation_deg,self.launch_azimuth_deg):
            if not np.isfinite(value):raise ValueError("RayPath launch angles must be finite")
        if self.termination != "finite-domain":
            raise ValueError("Canonical RayPath requires verified finite-domain termination, not truncated storage")
        return self


@dataclass(frozen=True)
class RayFan:
    """Launch Cartesian product, preserving order and every traced launch."""
    paths: np.ndarray
    elevations_deg: np.ndarray
    azimuths_deg: np.ndarray
    source_position_m: np.ndarray
    domain_limits_m: np.ndarray

    def validate(self):
        for key in ("elevations_deg","azimuths_deg"):
            a=np.asarray(getattr(self,key))
            if a.ndim!=1 or not a.size or not np.issubdtype(a.dtype,np.number) or np.iscomplexobj(a) or not np.isfinite(a).all():
                raise ValueError(f"RayFan {key} must be a finite real axis")
        if self.paths.dtype!=object or self.paths.shape!=(len(self.azimuths_deg),len(self.elevations_deg)):
            raise ValueError("RayFan paths require unsqueezed azimuth/elevation axes")
        source=np.asarray(self.source_position_m);limits=np.asarray(self.domain_limits_m)
        if source.shape!=(3,) or limits.shape!=(3,2) or np.iscomplexobj(source) or np.iscomplexobj(limits) or not np.isfinite(source).all() or not np.isfinite(limits).all() or np.any(limits[:,0]>=limits[:,1]):
            raise ValueError("RayFan requires finite source and ordered finite domain limits")
        for (az,el),path in np.ndenumerate(self.paths):
            if not isinstance(path,RayPath):raise TypeError("RayFan requires typed RayPath records")
            path.validate()
            if not np.array_equal(path.position_m[0],source):raise ValueError("RayFan path source differs from declared source")
            if path.launch_elevation_deg!=self.elevations_deg[el] or path.launch_azimuth_deg!=self.azimuths_deg[az]:
                raise ValueError("RayFan path launch identity differs from declared launch axes")
            if np.any(path.position_m<limits[:,0]) or np.any(path.position_m>limits[:,1]):
                raise ValueError("RayFan path escaped its declared finite domain")
            last=path.position_m[-1]
            tolerance=8*np.spacing(np.maximum(np.maximum(abs(last),np.max(abs(limits),axis=1)),1.))
            if not np.any(np.minimum(abs(last-limits[:,0]),abs(last-limits[:,1]))<=tolerance):
                raise ValueError("RayFan finite-domain endpoint does not reach a declared face")
        return self


@dataclass(frozen=True)
class RayGrid:
    """Source/frequency tensor of fans, with separate launch axes in each fan."""
    fans: np.ndarray
    coordinates: Mapping[str,np.ndarray]
    amplitude_reference: str
    phase_convention: str
    dynamic_matrix_layout: str

    def __post_init__(self):self.validate()

    def validate(self):
        if not isinstance(self.coordinates,Mapping) or set(self.coordinates)!=set(SOURCE_AXES):
            raise ValueError("RayGrid requires frequency/source x/y/depth coordinates")
        for name,value in self.coordinates.items():
            a=np.asarray(value)
            if a.ndim!=1 or not a.size or not np.issubdtype(a.dtype,np.number) or np.iscomplexobj(a) or not np.isfinite(a).all():
                raise ValueError(f"RayGrid {name} requires a finite real vector")
            if name=="frequency" and np.any(a<=0):raise ValueError("RayGrid frequency must be positive")
        expected=tuple(len(self.coordinates[name]) for name in SOURCE_AXES)
        if self.fans.dtype!=object or self.fans.shape!=expected:raise ValueError("RayGrid fan tensor does not match source axes")
        for key in ("amplitude_reference","phase_convention","dynamic_matrix_layout"):
            if not isinstance(getattr(self,key),str) or not getattr(self,key):raise ValueError(f"RayGrid requires {key}")
        for (f,x,y,z),fan in np.ndenumerate(self.fans):
            if not isinstance(fan,RayFan):raise TypeError("RayGrid requires typed RayFan records")
            fan.validate()
            if not np.array_equal(fan.source_position_m,[self.coordinates['source_x'][x],self.coordinates['source_y'][y],self.coordinates['source_depth'][z]]):
                raise ValueError("RayGrid fan source differs from grid coordinates")
        return self

    @property
    def ray_count(self):return sum(fan.paths.size for fan in self.fans.flat)

    @property
    def point_count(self):return sum(path.point_count for fan in self.fans.flat for path in fan.paths.flat)


def native_ray_fan(config,controls,remaining_points,remaining_bytes):
    """Validate one source execution without inferring time, phase or directions."""
    from .solvers.bellhop3d.core import PyBellhop3D
    solver=PyBellhop3D(config)
    point_budget=min(remaining_points,remaining_bytes//(2*ARRAY_BYTES_PER_POINT))
    if point_budget<1:raise MemoryError("Canonical ray output budget exhausted before tracing")
    raw=solver.run_ray_tracing(include_phi=True,max_retained_points=point_budget)
    group=solver.ray_source_groups[0]
    elevations=np.asarray(group["elevations_deg"]);azimuths=np.asarray(group["azimuths_deg"])
    if len(raw)!=len(elevations)*len(azimuths):raise ValueError("Native ray execution omitted requested launches")
    paths=np.empty((len(azimuths),len(elevations)),object)
    for i,ray in enumerate(raw):
        if len(ray[0])>=100000:raise MemoryError("Canonical ray trace reached the working storage limit; no truncated fan delivered")
        az,el=divmod(i,len(elevations))
        if float(ray[-1])!=float(elevations[el]):raise ValueError("Native ray launch elevation differs from execution metadata")
        position=np.column_stack(ray[:3]);q=np.stack(ray[3:7],axis=1).reshape((-1,2,2))
        path=RayPath(position,np.asarray(ray[9],dtype=np.complex128).copy(),ray[7],ray[8],ray[11],q,ray[12],ray[10],
            ray[13],ray[14],float(elevations[el]),float(azimuths[az]),"finite-domain")
        paths[az,el]=path
    fan=RayFan(paths,elevations,azimuths,np.asarray(group["source_position_m"]),np.asarray(group["domain_limits_m"]))
    fan.validate()
    return fan
