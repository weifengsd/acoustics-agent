"""Independent fluid-waveguide roots and RAM's compact depth-operator spectrum."""
import numpy as np
from scipy.optimize import brentq,root
from scipy.sparse import diags
from scipy.sparse.linalg import eigs,splu,LinearOperator


def pekeris_fluid_roots(frequency,depth,water_speed,bottom_speed,bottom_density,bottom_attenuation):
    """Pressure-release fluid waveguide, outgoing +i*k*r convention.

    Water pressure is sin(mu*z); matching pressure and normal velocity gives
    mu*cot(mu*H) + gamma/rho_b = 0. Follow each lossless bound root into loss.
    """
    kw=2*np.pi*frequency/water_speed
    kb=2*np.pi*frequency/bottom_speed
    maximum_mu=np.sqrt(kw*kw-kb*kb)
    eta=1/(40*np.pi*np.log10(np.e))
    loss_kb=kb*(1+1j*eta*bottom_attenuation)
    roots=[]
    def lossless(mu):
        return mu/np.tan(mu*depth)+np.sqrt(max(0.,maximum_mu**2-mu**2))/bottom_density
    n=0
    while (n+.5)*np.pi/depth<maximum_mu:
        lo=(n+.5)*np.pi/depth+1e-12
        hi=min((n+1)*np.pi/depth-1e-12,maximum_mu)
        if lossless(lo)*lossless(hi)<0:
            start=brentq(lossless,lo,hi,xtol=1e-14)
            def residual(value):
                mu=complex(*value)
                gamma=np.sqrt(kw*kw-mu*mu-loss_kb*loss_kb)
                if gamma.real<0:gamma=-gamma
                f=mu/np.tan(mu*depth)+gamma/bottom_density
                return [f.real,f.imag]
            solved=root(residual,[start,0.],tol=1e-11)
            if not solved.success and np.linalg.norm(residual(solved.x))>1e-10:
                raise ValueError("Pekeris complex dispersion root failed")
            mu=complex(*solved.x)
            roots.append(np.sqrt(kw*kw-mu*mu))
        n+=1
    return np.asarray(roots,dtype=complex)


def ramgeo_horizontal_wavenumbers(environment,frequency,count,interface_scheme="legacy"):
    """Diagnose spatial dispersion before any Pade march or self-starter."""
    from pyacoustics.solvers.ramgeo import build_ramgeo_acoustic_profile,build_ramgeo_matrices,nodal_fluid_stencil
    acoustic=build_ramgeo_acoustic_profile(environment,0,frequency)
    k0=2*np.pi*frequency/environment.reference_sound_speed
    boundary=int(1+environment.bathymetry_depths[0]/environment.depth_step)
    matrices,_=build_ramgeo_matrices(acoustic,bottom_index=boundary,depth_step=environment.depth_step,
        reference_wavenumber=k0,numerator=[0.],denominator=[0.],interface_scheme=interface_scheme)
    f1,f2,f3,q=(matrices.factor_left,matrices.factor_center,matrices.factor_right,matrices.wavenumber_squared)
    cf=.5/environment.depth_step**2
    lower=cf*f1[1:-1]*(f2[:-2]+f2[1:-1])*f3[:-2]+(q[:-2]+q[1:-1])/12
    center=-cf*f1[1:-1]*(f2[:-2]+2*f2[1:-1]+f2[2:])*f3[1:-1]+(q[:-2]+6*q[1:-1]+q[2:])/12
    upper=cf*f1[1:-1]*(f2[1:-1]+f2[2:])*f3[2:]+(q[1:-1]+q[2:])/12
    n=len(center)
    mass_lower=np.full(n,k0*k0/6,dtype=complex)
    mass_center=np.full(n,2*k0*k0/3,dtype=complex)
    mass_upper=np.full(n,k0*k0/6,dtype=complex)
    if interface_scheme == "nodal-fluid":
        for index in range(1,n+1):
            a,b,c,d,e,f=nodal_fluid_stencil(index,boundary,environment.depth_step,k0,f3,q,acoustic.bottom_density[0])
            mass_lower[index-1],mass_center[index-1],mass_upper[index-1]=a,b,c
            lower[index-1],center[index-1],upper[index-1]=d,e,f
    stiffness=diags([lower[1:],center,upper[:-1]],[-1,0,1],shape=(n,n),format="csc")
    mass=diags([mass_lower[1:],mass_center,mass_upper[:-1]],[-1,0,1],shape=(n,n),format="csc")
    # The transformed interface mass need not be Hermitian. Do not use the
    # ARPACK generalized-M shortcut, which assumes a Hermitian mass matrix.
    mass_lu,stiffness_lu=splu(mass),splu(stiffness)
    operator=LinearOperator((n,n),matvec=lambda v:mass_lu.solve(stiffness@v),dtype=complex)
    inverse=LinearOperator((n,n),matvec=lambda v:stiffness_lu.solve(mass@v),dtype=complex)
    eigenvalues=eigs(operator,OPinv=inverse,k=count,which="LM",sigma=0.,return_eigenvectors=False,tol=1e-11,
                    v0=np.ones(n,dtype=complex))
    wavenumbers=k0*np.sqrt(1+eigenvalues)
    return wavenumbers[np.argsort(wavenumbers.real)[::-1]]
