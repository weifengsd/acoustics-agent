"""Separate phase-group derivatives from AT's frozen-material diagnostic."""
import numpy as np

from .material import KrakenWaterProfile,boundary_losses
from .core import (bottom_impedance_complex_with_table,top_impedance_complex,complex_sound_speed)


def _boundary_kind(boundary):
    if boundary.reflection_table is not None:
        return 4
    if boundary.type=="vacuum":
        return 0
    if boundary.type=="rigid":
        return 1
    return 3 if (boundary.c_s or 0)>0 else 2


def _admittances(environment,frequency,k2,inside,inside_rhos):
    omega=2*np.pi*frequency
    top=environment.surface
    bottom=environment.bottom
    top_loss=boundary_losses(environment,top,frequency)
    bottom_loss=boundary_losses(environment,bottom,frequency)
    def density(boundary,default):
        rho=boundary.density or default
        return rho/1000 if rho>10 else rho
    top_pair=top_impedance_complex(k2,omega,_boundary_kind(top),float(inside[0].real),float(inside_rhos[0]),
        top.reflection_table,top.c_p or 1600.,density(top,1.),top.c_s or 0.,*top_loss)
    bottom_pair=bottom_impedance_complex_with_table(k2,omega,_boundary_kind(bottom),bottom.c_p or 1600.,
        density(bottom,1.8),bottom.c_s or 0.,*bottom_loss,float(inside[-1].real),float(inside_rhos[-1]),bottom.reflection_table)
    return tuple(None if g==0 else f/g for f,g in (top_pair,bottom_pair))


def group_velocity_diagnostics(environment,frequency,roots,modes,z,starts,ends,rhos,frequency_step_relative=1e-3):
    """Differentiate the bilinear eigenproblem, including exterior admittances.

    N = int(phi^2/rho) - dY_top/dlambda*phi_top^2
        + dY_bottom/dlambda*phi_bottom^2.
    d(lambda)/domega = [int(dV/domega*phi^2/rho)
        + dY_top/domega*phi_top^2 - dY_bottom/domega*phi_bottom^2]/N.
    Derivatives of material and boundary values use a centered frequency step;
    no extra modal solve is used. Invalid diagnostics are None, not fake zeros.
    """
    count=len(roots)
    if not np.isfinite(frequency_step_relative) or not 0<frequency_step_relative<.1:
        raise ValueError("Group material frequency step must be finite and within (0, 0.1)")
    result={"group_speeds":[None]*count,"group_slowness_s_per_m":[None]*count,
        "at_group_speeds":[None]*count,"group_velocity_status":["unavailable"]*count,
        "at_group_velocity_status":["unavailable"]*count,
        "group_velocity_definition":"1/Re(dk/domega); bilinear material and boundary derivative",
        "at_group_velocity_definition":"Re(1/Slow); AT frozen-material Normalize on native modal grid",
        "group_material_frequency_step_relative":frequency_step_relative}
    if count==0:
        return result
    omega=2*np.pi*frequency
    profile=KrakenWaterProfile(environment,frequency)
    speed=profile.sample(z)
    plus_f=frequency*(1+frequency_step_relative)
    minus_f=frequency*(1-frequency_step_relative)
    plus=KrakenWaterProfile(environment,plus_f).sample(z)
    minus=KrakenWaterProfile(environment,minus_f).sample(z)
    delta_omega=2*np.pi*(plus_f-minus_f)
    derivative_potential=((2*np.pi*plus_f/plus)**2-(2*np.pi*minus_f/minus)**2)/delta_omega
    for index,(root,phi) in enumerate(zip(roots,modes)):
        wave=np.sqrt(complex(root))
        if abs(wave)==0:
            result["group_velocity_status"][index]="zero-wavenumber"
            result["at_group_velocity_status"][index]="zero-wavenumber"
            continue
        perturbative=not np.iscomplexobj(modes) and abs(root.imag)>64*np.finfo(float).eps*abs(root)
        norm=0j
        numerator=0j
        frozen=0j
        for a,b,rho in zip(starts,ends,rhos):
            squared=np.asarray(phi[a:b+1],complex)**2/rho
            norm+=np.trapezoid(squared,z[a:b+1])
            numerator+=np.trapezoid(derivative_potential[a:b+1]*squared,z[a:b+1])
            frozen+=np.trapezoid(squared/speed[a:b+1]**2,z[a:b+1])
        try:
            for endpoint,boundary in [(0,environment.surface),(-1,environment.bottom)]:
                if _boundary_kind(boundary) in {2,3}:
                    loss=boundary_losses(environment,boundary,frequency)[0]
                    cp=complex_sound_speed(boundary.c_p or 1600.,loss)
                    rho=boundary.density or (1. if endpoint==0 else 1.8)
                    rho=rho/1000 if rho>10 else rho
                    argument=root-(omega/cp)**2
                    if perturbative and argument.real<=0:
                        raise ArithmeticError("AT real leaky-mode group diagnostic is undefined")
                    if abs(argument)==0:
                        raise ArithmeticError("Singular halfspace tail")
                    frozen+=phi[endpoint]**2/(2*np.sqrt(complex(argument))*rho*cp**2)
            slow_frozen=frozen*omega/wave
            if abs(slow_frozen)==0:
                raise ArithmeticError("Zero frozen-material slowness")
            compatible=(1/slow_frozen).real
            if not np.isfinite(compatible):
                raise ArithmeticError("Non-finite frozen-material diagnostic")
            result["at_group_speeds"][index]=float(compatible)
            result["at_group_velocity_status"][index]="available"
        except (ArithmeticError,ZeroDivisionError,FloatingPointError):
            result["at_group_velocity_status"][index]="undefined-real-radiating-or-singular-mode"
        if perturbative:
            result["group_velocity_status"][index]="requires-full-complex-eigenvector; perturbative radiation"
            continue
        step=1e-7*root if abs(root)>0 else 1e-7
        inside_rhos=(rhos[0],rhos[-1])
        left=_admittances(environment,frequency,root-step,speed,inside_rhos)
        right=_admittances(environment,frequency,root+step,speed,inside_rhos)
        high=_admittances(environment,plus_f,root,plus,inside_rhos)
        low=_admittances(environment,minus_f,root,minus,inside_rhos)
        for side,endpoint,sign in [(0,0,1),(1,-1,-1)]:
            if left[side] is not None and right[side] is not None:
                norm-=sign*(right[side]-left[side])/(2*step)*phi[endpoint]**2
            if high[side] is not None and low[side] is not None:
                numerator+=sign*(high[side]-low[side])/delta_omega*phi[endpoint]**2
        if abs(norm)==0 or abs(wave)==0:
            result["group_velocity_status"][index]="singular-bilinear-norm-or-wavenumber"
            continue
        slowness=numerator/(2*wave*norm)
        if not np.isfinite(slowness) or slowness.real<=0:
            result["group_velocity_status"][index]="non-finite-or-nonforward-group-slowness"
            continue
        result["group_slowness_s_per_m"][index]=complex(slowness)
        result["group_speeds"][index]=float(1/slowness.real)
        result["group_velocity_status"][index]="available"
    return result
