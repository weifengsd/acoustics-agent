"""Leading eigenvalue defect of the acoustic central-difference stencil."""
import numpy as np


def estimate_root_defects(roots, modes, h, potential, starts, ends, densities,
                          bottom_admittance, top_admittance, media_h=None):
    """Return k2_FD - k2_cont to leading order, without another spatial grid.

    For phi'' + q*phi = 0, the stencil error is h^2*phi''''/12.
    Integration by parts and the central boundary derivative give
    h^2/12 * [integral(q^2*phi^2/rho) + sum((q'*phi^2 +
    2*q*phi*phi')/rho)|ends]. Divide by the bilinear volume norm
    and the eigenvalue derivatives of the exterior boundary admittances.
    No conjugation is used. Each material contributes its own endpoints.
    """
    defects=[]
    for k2,phi in zip(roots,modes):
        numerator=0j
        norm=0j
        for index,(start,end,rho) in enumerate(zip(starts,ends,densities)):
            if end-start < 2:
                raise ValueError("Root defect requires at least two intervals per acoustic medium")
            values=np.asarray(phi[start:end+1],dtype=np.complex128)
            q=potential[start:end+1]-k2
            step=h if media_h is None else float(media_h[index])
            qprime=np.gradient(q,step,edge_order=2)
            derivative=np.gradient(values,step,edge_order=2)
            if start==0:
                f,g=top_admittance(k2)
                if g!=0:
                    derivative[0]=-rho*f/g*values[0]
            if end==len(phi)-1:
                f,g=bottom_admittance(k2)
                if g!=0:
                    derivative[-1]=-rho*f/g*values[-1]
            bulk=np.trapezoid(q*q*values*values,dx=step)/rho
            norm+=np.trapezoid(values*values,dx=step)/rho
            flux=qprime*values*values+2*q*values*derivative
            edge=(flux[-1]-flux[0])/rho
            numerator+=step*step/12*(bulk+edge)
        delta=1e-7*k2 if abs(k2)>0 else 1e-7
        for admittance,endpoint,sign in [(top_admittance,0,-1),(bottom_admittance,-1,1)]:
            f1,g1=admittance(k2-delta)
            f2,g2=admittance(k2+delta)
            if g1!=0 and g2!=0:
                norm+=sign*(f2/g2-f1/g1)/(2*delta)*phi[endpoint]**2
        if not np.isfinite(norm) or abs(norm)==0:
            raise RuntimeError("Root defect has a singular bilinear norm")
        defects.append(numerator/norm)
    return np.asarray(defects,dtype=np.complex128)
