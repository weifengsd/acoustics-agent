"""Nested acoustic meshes with exact material interfaces and a fixed budget."""
import numpy as np


def allocate_acoustic_intervals(boundaries, intervals, multiplier=1):
    """Apportion a total interval budget without moving material boundaries."""
    boundaries = np.asarray(boundaries, dtype=float)
    if (boundaries.ndim != 1 or boundaries.size < 2
            or not np.isfinite(boundaries).all() or np.any(np.diff(boundaries) <= 0)):
        raise ValueError("Kraken mesh requires ordered finite acoustic boundaries")
    if (not isinstance(intervals, (int, np.integer))
            or not isinstance(multiplier, (int, np.integer))
            or isinstance(intervals, (bool, np.bool_))
            or isinstance(multiplier, (bool, np.bool_))
            or intervals < 1 or multiplier < 1):
        raise ValueError("Kraken mesh interval count and multiplier must be positive integers")
    lengths = np.diff(boundaries)
    if intervals < len(lengths):
        raise ValueError("Kraken mesh must allocate at least one interval to each ordered acoustic medium")
    quotas = (int(intervals) - len(lengths)) * lengths / lengths.sum()
    counts = np.floor(quotas).astype(np.int64) + 1
    remainder = int(intervals) - int(counts.sum())
    order = np.argsort(-(quotas - np.floor(quotas)), kind="stable")
    counts[order[:remainder]] += 1
    return counts * int(multiplier)


def acoustic_mesh(depths, densities, bottom_depth, intervals, multiplier=1, single=False):
    depths=np.asarray(depths,dtype=float)
    densities=np.asarray(densities,dtype=float)
    if depths.ndim!=1 or densities.shape!=depths.shape or not depths.size or not np.isfinite(depths).all() or np.any(np.diff(depths)<=0):
        raise ValueError("Kraken material depths must be finite, ordered and match density values")
    if not np.isfinite(densities).all() or np.any(densities<=0):
        raise ValueError("Kraken material densities must be positive and finite")
    if not np.isfinite(bottom_depth) or bottom_depth<=0:
        raise ValueError("Kraken bottom depth must be positive and finite")
    boundaries=[0.]
    rhos=[float(densities[0])]
    if not single:
        for index in range(1,len(depths)-1):
            if 0<depths[index]<bottom_depth and not np.isclose(rhos[-1],densities[index]):
                boundaries.append(float(depths[index]))
                rhos.append(float(densities[index]))
    boundaries.append(float(bottom_depth))
    lengths=np.diff(boundaries)
    counts = allocate_acoustic_intervals(boundaries, intervals, multiplier)
    steps=lengths/counts
    ends=np.cumsum(counts)
    starts=np.concatenate(([0],ends[:-1]))
    pieces=[np.linspace(a,b,int(n)+1)[0 if index==0 else 1:]
        for index,(a,b,n) in enumerate(zip(boundaries[:-1],boundaries[1:],counts))]
    return np.concatenate(pieces),starts,ends,np.asarray(rhos),steps
