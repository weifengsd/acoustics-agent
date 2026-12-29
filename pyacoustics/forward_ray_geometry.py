"""Geometry-only ray records; missing dynamic quantities are never invented."""
from dataclasses import dataclass
from typing import Mapping
import numpy as np
from .forward_rays import SOURCE_AXES


@dataclass(frozen=True)
class RayGeometryPath:
    position_m: np.ndarray
    launch_elevation_deg: float
    launch_azimuth_deg: float
    terminal_top_bounces: int
    terminal_bottom_bounces: int
    sampling: str="external-write-sampled"
    termination: str="external-record; finite-domain-not-certified"

    @property
    def point_count(self):return len(self.position_m)

    def validate(self):
        a=self.position_m
        if not isinstance(a,np.ndarray) or a.ndim!=2 or a.shape[1]!=3 or not len(a) or np.iscomplexobj(a) or not np.issubdtype(a.dtype,np.number) or not np.isfinite(a).all():
            raise ValueError("Ray geometry requires a nonempty finite real (point, xyz) array")
        for angle in (self.launch_elevation_deg,self.launch_azimuth_deg):
            if not np.isfinite(angle):raise ValueError("Ray geometry launch angles must be finite")
        for value in (self.terminal_top_bounces,self.terminal_bottom_bounces):
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<0:
                raise ValueError("Terminal reflection counts must be nonnegative integers")
        if self.sampling!="external-write-sampled" or self.termination!="external-record; finite-domain-not-certified":
            raise ValueError("External geometry cannot certify native sampling or finite-domain termination")
        return self


@dataclass(frozen=True)
class RayGeometryFan:
    paths: np.ndarray
    elevations_deg: np.ndarray
    azimuths_deg: np.ndarray
    source_position_m: np.ndarray

    def validate(self):
        for name in ("elevations_deg","azimuths_deg","source_position_m"):
            a=getattr(self,name)
            if not isinstance(a,np.ndarray) or a.ndim!=1 or not len(a) or np.iscomplexobj(a) or not np.isfinite(a).all():
                raise ValueError("Geometry fan requires finite real source/launch vectors")
        if self.source_position_m.shape!=(3,) or self.paths.dtype!=object or self.paths.shape!=(len(self.azimuths_deg),len(self.elevations_deg)):
            raise ValueError("Geometry fan shape must retain azimuth/elevation axes")
        for (az,el),path in np.ndenumerate(self.paths):
            if not isinstance(path,RayGeometryPath):raise TypeError("Geometry fan requires typed paths")
            path.validate()
            if not np.array_equal(path.position_m[0],self.source_position_m):raise ValueError("Ray geometry source differs from fan source")
            if path.launch_elevation_deg!=self.elevations_deg[el] or path.launch_azimuth_deg!=self.azimuths_deg[az]:
                raise ValueError("Ray geometry launch identity differs from fan axes")
        return self


@dataclass(frozen=True)
class RayGeometryGrid:
    fans: np.ndarray
    coordinates: Mapping[str,np.ndarray]
    axes: tuple[str,...]=SOURCE_AXES
    launch_identity: str="ordered external execution; azimuth not written in original record"

    @property
    def ray_count(self):return sum(fan.paths.size for fan in self.fans.flat)

    @property
    def point_count(self):return sum(path.point_count for fan in self.fans.flat for path in fan.paths.flat)

    @property
    def array_bytes(self):
        return sum(a.nbytes for a in self.coordinates.values())+sum(fan.elevations_deg.nbytes+fan.azimuths_deg.nbytes+fan.source_position_m.nbytes+
            sum(path.position_m.nbytes for path in fan.paths.flat) for fan in self.fans.flat)

    def validate(self):
        if self.axes!=SOURCE_AXES or set(self.coordinates)!=set(SOURCE_AXES):raise ValueError("Geometry grid requires frequency/source XYZ axes")
        for name,a in self.coordinates.items():
            if not isinstance(a,np.ndarray) or a.ndim!=1 or not len(a) or np.iscomplexobj(a) or not np.isfinite(a).all():
                raise ValueError("Geometry grid coordinates must be finite real vectors")
            if name=="frequency" and np.any(a<=0):raise ValueError("Geometry frequencies must be positive")
        if self.fans.dtype!=object or self.fans.shape!=tuple(len(self.coordinates[name]) for name in SOURCE_AXES):
            raise ValueError("Geometry grid fan tensor differs from coordinate axes")
        for (f,x,y,z),fan in np.ndenumerate(self.fans):
            if not isinstance(fan,RayGeometryFan):raise TypeError("Geometry grid requires typed fans")
            fan.validate()
            if not np.array_equal(fan.source_position_m,[self.coordinates['source_x'][x],self.coordinates['source_y'][y],self.coordinates['source_depth'][z]]):
                raise ValueError("Geometry fan source differs from grid coordinates")
        return self


@dataclass(frozen=True)
class ATGeometryRayFile:
    frequency_hz: float
    source_counts: tuple[int,int,int]
    launch_counts: tuple[int,int]
    records: tuple
    boundary_depths_m: tuple[float,float]


def read_at_ray_geometry_3d(path,*,max_rays=1_000_000,max_points=5_000_000,max_array_bytes=256*1024**2):
    """Stream every source/beta/alpha record; refuse truncation/extra data."""
    with open(path,encoding="utf-8") as file:
        def line():
            for value in file:
                value=value.strip()
                if value:return value
            raise ValueError("AT ray geometry file ended before declared records")
        def numbers(text,count):
            try:a=np.asarray([float(token.replace('D','E').replace('d','e')) for token in text.split()])
            except ValueError as error:raise ValueError("Invalid AT ray numeric record") from error
            if a.shape!=(count,) or not np.isfinite(a).all():raise ValueError("AT ray numeric record has wrong size or nonfinite values")
            return a
        def integers(text,count,minimum):
            a=numbers(text,count)
            if np.any(a!=np.floor(a)) or np.any(a<minimum):raise ValueError("AT ray counts must be integral and in range")
            return tuple(int(value) for value in a)
        title=line();frequency=float(numbers(line(),1)[0])
        if frequency<=0:raise ValueError("AT ray frequency must be positive")
        sources=integers(line(),3,1);launches=integers(line(),2,1)
        top=float(numbers(line(),1)[0]);bottom=float(numbers(line(),1)[0])
        if line().strip("'\"")!="xyz":raise ValueError("Strict 3D ray geometry requires xyz records")
        count=int(np.prod(sources,dtype=object))*int(np.prod(launches,dtype=object))
        if count>max_rays:raise MemoryError("AT ray count exceeds geometry output budget")
        records=[];points=0
        for _ in range(count):
            angle=float(numbers(line(),1)[0])*180/np.pi
            metadata=integers(line(),3,0);n,nt,nb=metadata
            if n<1:raise ValueError("AT ray must contain its source point")
            points+=n
            if points>max_points or points*24>max_array_bytes:raise MemoryError("AT ray geometry point/array budget exceeded before allocation")
            xyz=np.empty((n,3))
            for index in range(n):xyz[index]=numbers(line(),3)
            records.append((angle,nt,nb,xyz))
        if any(value.strip() for value in file):raise ValueError("AT ray geometry contains undeclared trailing records")
    return ATGeometryRayFile(frequency,sources,launches,tuple(records),(top,bottom))
