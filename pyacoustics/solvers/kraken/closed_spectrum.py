"""Finite-volume depth spectra for closed fluid waveguides.

The weighted stiffness is symmetric. A spatially uniform imaginary potential
can be added exactly after its real eigenproblem. Nonuniform imaginary
potentials use explicitly checked complex-symmetric branch continuation.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal


def closed_depth_modes(z, potential, starts, ends, densities, count, *, top_rigid=False, bottom_rigid=False,
                       complex_steps=8,eigen_tolerance=1e-10,max_iterations=20,complex_detour=0.):
    """Return the largest ``count`` k², normalized pressure modes and mass.

    The depth mode ordering is fixed by eigenvalue rank and includes negative
    k². Pressure-release endpoints are removed. Rigid endpoints have half
    nodal mass and zero exterior flux. No fitted vector phase is used.
    """
    if not isinstance(top_rigid,(bool,np.bool_)) or not isinstance(bottom_rigid,(bool,np.bool_)):
        raise TypeError("Closed endpoint flags must be booleans")
    starts=np.asarray(starts);ends=np.asarray(ends);densities=np.asarray(densities,dtype=float)
    if (starts.ndim!=1 or ends.shape!=starts.shape or densities.shape!=starts.shape or not len(starts)
            or not np.issubdtype(starts.dtype,np.integer) or not np.issubdtype(ends.dtype,np.integer)):
        raise ValueError("Closed acoustic media require matching integer start/end and density vectors")
    z=np.asarray(z,dtype=float); potential=np.asarray(potential,dtype=complex)
    if z.ndim!=1 or len(z)<3 or potential.shape!=z.shape or not np.isfinite(z).all() or np.any(np.diff(z)<=0):
        raise ValueError("Closed spectrum requires an ordered depth grid and one potential per node")
    if not np.isfinite(potential).all(): raise ValueError("Closed spectrum potential must be finite")
    if isinstance(count,(bool,np.bool_)) or not isinstance(count,(int,np.integer)) or count<1:
        raise ValueError("closed_depth_modes must be a positive integer")
    imag=float(potential.imag[0]); spread=float(np.max(abs(potential.imag-imag)))
    tolerance=64*np.finfo(float).eps*max(float(np.max(abs(potential))),abs(imag),np.finfo(float).tiny)
    for name,value in (("closed_complex_steps",complex_steps),("closed_complex_max_iterations",max_iterations)):
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<1:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(eigen_tolerance,(bool,np.bool_)) or not np.isfinite(eigen_tolerance) or eigen_tolerance<=0 or eigen_tolerance>=1e-3:
        raise ValueError("closed_eigen_tolerance must be positive and smaller than 1e-3")
    if isinstance(complex_detour,(bool,np.bool_)) or not np.isfinite(complex_detour) or complex_detour<0 or complex_detour>1:
        raise ValueError("closed_complex_detour must be finite and within [0, 1]")
    interval_density=np.zeros(len(z)-1)
    covered=np.zeros(len(z)-1,dtype=bool)
    for start,end,rho in zip(starts,ends,densities):
        if not np.isfinite(rho) or rho<=0 or not 0<=start<end<len(z):
            raise ValueError("Closed spectrum acoustic media require positive density and valid node intervals")
        if np.any(covered[int(start):int(end)]): raise ValueError("Closed spectrum media overlap")
        interval_density[int(start):int(end)]=rho;covered[int(start):int(end)]=True
    if not np.all(covered): raise ValueError("Closed spectrum media must cover every depth interval")
    step=np.diff(z);half_mass=.5*step/interval_density;conductance=1/(step*interval_density)
    mass=np.zeros(len(z));mass[:-1]+=half_mass;mass[1:]+=half_mass
    stiffness=np.zeros(len(z));stiffness[:-1]-=conductance;stiffness[1:]-=conductance
    first=0 if top_rigid else 1;stop=len(z) if bottom_rigid else len(z)-1
    size=stop-first
    if count>size: raise ValueError("closed_depth_modes exceeds the discrete depth-space dimension; refine the mesh")
    active_mass=mass[first:stop]
    diagonal=potential.real[first:stop]+stiffness[first:stop]/active_mass
    off_diagonal=conductance[first:stop-1]/np.sqrt(active_mass[:-1]*active_mass[1:])
    tracked=min(size,count+1) if spread>tolerance else count
    roots,vectors=eigh_tridiagonal(diagonal,off_diagonal,select="i",select_range=(size-tracked,size-1),lapack_driver="stebz")
    roots=roots[::-1];vectors=vectors[:,::-1]
    continuation=None
    if spread>tolerance:
        from .complex_depth import continue_complex_depth
        roots,vectors,continuation=continue_complex_depth(diagonal,off_diagonal,potential.imag[first:stop],roots,vectors,
            steps=complex_steps,tolerance=eigen_tolerance,max_iterations=max_iterations,detour=complex_detour)
        roots=roots[:count];vectors=vectors[:,:count]
        continuation["halo_branch_count"]=tracked-count
    else:
        roots=roots.astype(complex)+1j*imag
    modes=np.zeros((count,len(z)),complex)
    modes[:,first:stop]=vectors.T/np.sqrt(active_mass)[None,:]
    for row in modes:
        if row[np.argmax(abs(row))].real<0: row*=-1
    return roots,modes,mass,{"imaginary_potential_spread_1pm2":spread,"uniform_imaginary_tolerance_1pm2":tolerance,
        "discrete_dimension":size,"depth_mode_count":int(count),"selection":"largest k^2 by depth-eigenvalue rank",
        "spectrum_scope":"finite closed depth-spectrum prefix; infinite tail not certified",
        "complex_continuation":continuation}
