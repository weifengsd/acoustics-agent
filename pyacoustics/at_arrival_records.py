"""Strict, budgeted AT ASCII 2D/3D arrivals without inferred amplitude factors."""
from dataclasses import dataclass
import math
from decimal import Decimal, InvalidOperation
import numpy as np
from .forward_arrivals import ArrivalPaths


@dataclass(frozen=True)
class ATParsedArrivals3D:
    frequency_hz: float
    coordinates: dict
    records: np.ndarray
    maximum_counts_by_source: np.ndarray
    array_bytes: int


@dataclass(frozen=True)
class ATParsedArrivals2D(ATParsedArrivals3D):
    """2D records in source-depth/receiver-depth/range order."""


def read_at_arrivals3d(path,*,max_arrivals=200,max_cells=10_000_000,max_array_bytes=256*1024**2):
    """Stream the wrapped list-directed format; reject incomplete/extra data."""
    for label,value in (('max_arrivals',max_arrivals),('max_cells',max_cells),('max_array_bytes',max_array_bytes)):
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<1:
            raise ValueError(f"{label} must be a positive integer")
    with open(path,encoding="utf-8") as file:
        def tokens():
            for line in file:
                for token in line.split('!',1)[0].replace(',',' ').replace('/',' ').split():
                    yield token
        iterator=tokens()
        def take():
            try:return next(iterator)
            except StopIteration as error:raise ValueError("AT arrival file ended before declared data") from error
        def number():
            try:value=float(take().replace('D','E').replace('d','e'))
            except ValueError as error:raise ValueError("Invalid AT arrival numeric token") from error
            if not np.isfinite(value):raise ValueError("AT arrival data must be finite")
            return value
        def count(minimum=0):
            try:value=Decimal(take().replace('D','E').replace('d','e'))
            except InvalidOperation as error:raise ValueError("Invalid AT arrival count") from error
            if not value.is_finite() or value!=value.to_integral_value() or value<minimum:
                raise ValueError("AT arrival counts must be nonnegative integers")
            if value>9223372036854775807:
                raise ValueError("AT arrival counts exceed int64 capacity")
            return int(value)
        if take().strip("'\"")!="3D":raise ValueError("Canonical AT 3D arrivals require ASCII 3D output")
        frequency=number()
        if frequency<=0:raise ValueError("AT arrival frequency must be positive")
        coordinates={};coordinate_bytes=0
        for name in ('source_x','source_y','source_depth','receiver_depth','range','bearing'):
            size=count(1)
            if size>max_cells or coordinate_bytes+size*8>max_array_bytes:raise MemoryError("AT arrival coordinate budget exceeded")
            coordinate_bytes+=size*8
            coordinates[name]=np.asarray([number() for _ in range(size)],float)
        axes=('source_x','source_y','source_depth','bearing','receiver_depth','range')
        shape=tuple(len(coordinates[name]) for name in axes);cells=math.prod(shape)
        array_bytes=coordinate_bytes+cells*8+math.prod(shape[:3])*8
        if cells>max_cells or array_bytes>max_array_bytes:raise MemoryError("AT arrival cell/record budget exceeded before allocation")
        records=np.empty(shape,object);maxima=np.empty(shape[:3],np.int64)
        for iz in range(shape[2]):
            for ix in range(shape[0]):
                for iy in range(shape[1]):
                    declared=count();maxima[ix,iy,iz]=declared;observed=0
                    for bearing in range(shape[3]):
                        for depth in range(shape[4]):
                            for distance in range(shape[5]):
                                n=count();observed=max(observed,n)
                                if n>max_arrivals:raise MemoryError("Original AT arrival cell exceeds max_arrivals; no truncation performed")
                                array_bytes+=n*88
                                if array_bytes>max_array_bytes:raise MemoryError("AT arrival path-array budget exceeded before allocation")
                                data=np.empty((n,8));bounce=np.empty((n,2),np.int64)
                                for path_index in range(n):
                                    data[path_index]=[number() for _ in range(8)]
                                    bounce[path_index]=[count(),count()]
                                phase=np.deg2rad(data[:,1])
                                record=ArrivalPaths(data[:,0]*np.exp(1j*phase),data[:,2]+1j*data[:,3],
                                    data[:,4].copy(),data[:,6].copy(),bounce[:,0].astype(np.int64),bounce[:,1].astype(np.int64),phase,
                                    data[:,5].copy(),data[:,7].copy()).validate(is_3d=True)
                                records[ix,iy,iz,bearing,depth,distance]=record
                    if declared!=observed:raise ValueError("AT arrival per-source maximum does not match its cells")
        if next(iterator,None) is not None:raise ValueError("AT arrival file contains undeclared trailing data")
    return ATParsedArrivals3D(frequency,coordinates,records,maxima,array_bytes)


def read_at_arrivals2d(path,*,max_arrivals=200,max_cells=10_000_000,max_array_bytes=256*1024**2):
    """Strict rectangular ASCII records; keep original point/line spreading."""
    for label,value in (('max_arrivals',max_arrivals),('max_cells',max_cells),('max_array_bytes',max_array_bytes)):
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<1:
            raise ValueError(f"{label} must be a positive integer")
    with open(path,encoding='utf-8') as file:
        def tokens():
            for line in file:
                yield from line.split('!',1)[0].replace(',',' ').replace('/',' ').split()
        iterator=tokens()
        def take():
            try:return next(iterator)
            except StopIteration as e:raise ValueError('AT arrivals ended before declared data') from e
        def number():
            value=float(take().replace('D','E').replace('d','e'))
            if not np.isfinite(value):raise ValueError('AT arrivals require finite data')
            return value
        def count(minimum=0):
            try:value=Decimal(take().replace('D','E').replace('d','e'))
            except InvalidOperation as e:raise ValueError('Invalid arrival integer') from e
            if not value.is_finite() or value!=value.to_integral_value() or value<minimum or value>9223372036854775807:
                raise ValueError('Arrival counts require exact nonnegative int64 values')
            return int(value)
        if take().strip("'\"")!='2D':raise ValueError('Canonical AT 2D arrivals require rectangular ASCII 2D output')
        frequency=number()
        if frequency<=0:raise ValueError('Arrival frequency must be positive')
        coordinates={};coordinate_bytes=0
        for name in ('source_depth','receiver_depth','range'):
            n=count(1);coordinate_bytes+=8*n
            if n>max_cells or coordinate_bytes>max_array_bytes:raise MemoryError('Arrival coordinate budget exceeded')
            coordinates[name]=np.asarray([number() for _ in range(n)],float)
        shape=tuple(len(coordinates[name]) for name in ('source_depth','receiver_depth','range'));cells=math.prod(shape)
        size=coordinate_bytes+8*cells+8*shape[0]
        if cells>max_cells or size>max_array_bytes:raise MemoryError('Arrival cell/array budget exceeded before allocation')
        records=np.empty(shape,object);maxima=np.empty(shape[0],np.int64)
        for s in range(shape[0]):
            declared=count();maxima[s]=declared;observed=0
            for z,r in np.ndindex(shape[1:]):
                n=count();observed=max(observed,n)
                if n>max_arrivals:raise MemoryError('Original arrival cell exceeds max_arrivals; no truncation')
                size+=72*n
                if size>max_array_bytes:raise MemoryError('Arrival path budget exceeded before allocation')
                data=np.empty((n,6));bounces=np.empty((n,2),np.int64)
                for j in range(n):data[j]=[number() for _ in range(6)];bounces[j]=[count(),count()]
                phase=np.deg2rad(data[:,1])
                records[s,z,r]=ArrivalPaths(data[:,0]*np.exp(1j*phase),data[:,2]+1j*data[:,3],
                    data[:,4].copy(),data[:,5].copy(),bounces[:,0].copy(),bounces[:,1].copy(),phase).validate()
            if declared!=observed:raise ValueError('Arrival maximum does not match source cells')
        if next(iterator,None) is not None:raise ValueError('Arrival file contains undeclared extra data')
    return ATParsedArrivals2D(frequency,coordinates,records,maxima,size)
