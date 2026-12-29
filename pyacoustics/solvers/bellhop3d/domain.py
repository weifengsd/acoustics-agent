"""Finite horizontal support and Cartesian-box events without minimum-step escape."""
import numpy as np
from numba import njit


@njit(fastmath=False)
def finite_domain_limits(source_x, source_y, box_x, box_y, box_z,
                         bty_x, bty_y, ati_x, ati_y, ssp_x, ssp_y, use_ssp3d):
    limits = np.array([[source_x-box_x, source_x+box_x],
                       [source_y-box_y, source_y+box_y], [-box_z, box_z]])
    if len(bty_x)>1 and len(bty_y)>1:
        limits[0,0]=max(limits[0,0],bty_x[0]);limits[0,1]=min(limits[0,1],bty_x[-1])
        limits[1,0]=max(limits[1,0],bty_y[0]);limits[1,1]=min(limits[1,1],bty_y[-1])
    if len(ati_x)>1 and len(ati_y)>1:
        limits[0,0]=max(limits[0,0],ati_x[0]);limits[0,1]=min(limits[0,1],ati_x[-1])
        limits[1,0]=max(limits[1,0],ati_y[0]);limits[1,1]=min(limits[1,1],ati_y[-1])
    if use_ssp3d:
        limits[0,0]=max(limits[0,0],ssp_x[0]);limits[0,1]=min(limits[0,1],ssp_x[-1])
        limits[1,0]=max(limits[1,0],ssp_y[0]);limits[1,1]=min(limits[1,1],ssp_y[-1])
    for axis in range(3):
        if limits[axis,0]>=limits[axis,1]:
            raise ValueError("Bellhop3D finite box/support intersection is empty")
    return limits


@njit(fastmath=False)
def domain_predictor_step(state, rhs, step, limits):
    """Keep the Euler midpoint inside finite support, with no h_min floor."""
    accepted=step
    for axis in range(3):
        position,velocity=state[axis],rhs[axis]
        if position<limits[axis,0] or position>limits[axis,1]:
            raise ValueError("Bellhop3D state is outside finite support")
        trial=position+step*velocity
        if velocity>0 and trial>limits[axis,1]:
            accepted=min(accepted,(limits[axis,1]-position)/velocity)
        elif velocity<0 and trial<limits[axis,0]:
            accepted=min(accepted,(limits[axis,0]-position)/velocity)
    return accepted


@njit(fastmath=False)
def domain_accepted_step(state, rhs0, rhs1, predictor_h, accepted_h, limits):
    """Find the first outward root of the actual modified-midpoint polynomial.

    Position is x0 + h*v0 + h*h*(v1-v0)/predictor_h. The same accepted h
    must then be used for slowness, travel time, transported frame and Q/P.
    No final-state interpolation or clipped-medium extrapolation is used.
    """
    result=accepted_h
    axis_hit=-1
    face=0.
    for axis in range(3):
        a=(rhs1[axis]-rhs0[axis])/predictor_h
        b=rhs0[axis]
        position=state[axis]
        for side in range(2):
            boundary=limits[axis,side]
            c=position-boundary
            direction=-1. if side==0 else 1.
            if c==0 and (direction*b>0 or (b==0 and direction*a>0)):
                # Exact 90-degree launch directions can have a tiny residual
                # cosine. If the coordinate polynomial does not move even
                # one representable coordinate outward, it is a tangent.
                trial=position+accepted_h*b+accepted_h*accepted_h*a
                extreme=trial
                if a!=0.:
                    turning=-b/(2.*a)
                    if 0.<turning<accepted_h:
                        extreme=position+turning*b+turning*turning*a
                if direction*(trial-boundary)>0. or direction*(extreme-boundary)>0.:
                    return 0.,axis,boundary
            root0,root1=-1.,-1.
            if a==0.:
                if b!=0.:root0=-c/b
            else:
                discriminant=b*b-4.*a*c
                if discriminant>=0.:
                    q=-.5*(b+np.copysign(np.sqrt(discriminant),b))
                    if q!=0.:
                        root0=q/a;root1=c/q
                    else:
                        root0=-b/(2.*a)
            for root in (root0,root1):
                if root>0. and root<=result and direction*(b+2.*a*root)>0.:
                    result=root;axis_hit=axis;face=boundary
    return result,axis_hit,face


@njit(fastmath=False)
def domain_endpoint(position, limits, hit_axis, hit_face):
    """Round a solved boundary coordinate; reject any material overshoot."""
    result=np.array(position)
    if hit_axis>=0:
        residual=abs(result[hit_axis]-hit_face)
        tolerance=8.*np.spacing(max(abs(hit_face),abs(result[hit_axis]),1.))
        if residual>tolerance:
            raise FloatingPointError("Bellhop3D finite-domain root residual exceeds coordinate precision")
        result[hit_axis]=hit_face
    for axis in range(3):
        for side in range(2):
            face=limits[axis,side]
            tolerance=8.*np.spacing(max(abs(face),abs(result[axis]),1.))
            outside=result[axis]<face if side==0 else result[axis]>face
            if outside:
                if abs(result[axis]-face)>tolerance:
                    raise FloatingPointError("Bellhop3D accepted step escaped finite support")
                result[axis]=face
    return result


@njit(fastmath=False)
def projected_terminal_state(q11a,q12a,q21a,q22a,q11b,q12b,q21b,q22b,
                             taua,taub,fraction,projection_length,segment_length,endpoint_index,tail,c_src):
    """Use differential state when a tiny final segment cannot form stable secants."""
    q11=q11a+fraction*(q11b-q11a);q12=q12a+fraction*(q12b-q12a)
    q21=q21a+fraction*(q21b-q21a);q22=q22a+fraction*(q22b-q22a)
    tau=complex(taua+fraction*(taub-taua))
    if tail is not None:
        if (int(tail[0,5].real)==endpoint_index-1 and int(tail[1,5].real)==endpoint_index and
            segment_length<np.sqrt(np.finfo(np.float64).eps)*max(abs(taua)*c_src,1.)):
            q11=q11a+projection_length*.5*(tail[0,1]+tail[1,1])
            q12=q12a+projection_length*.5*(tail[0,2]+tail[1,2])
            q21=q21a+projection_length*.5*(tail[0,3]+tail[1,3])
            q22=q22a+projection_length*.5*(tail[0,4]+tail[1,4])
            tau=complex(taua)+projection_length*.5*(tail[0,0]+tail[1,0])
    return q11,q12,q21,q22,tau


@njit(fastmath=False)
def terminal_unit_tangent(tx,ty,tz,segment_length,endpoint_index,tail,taua,c_src):
    """Use eikonal directions when subtracting terminal coordinates loses precision."""
    if tail is not None:
        if (int(tail[0,5].real)==endpoint_index-1 and int(tail[1,5].real)==endpoint_index and
            segment_length<np.sqrt(np.finfo(np.float64).eps)*max(abs(taua)*c_src,1.)):
            ax=.5*(tail[0,6].real+tail[1,6].real)
            ay=.5*(tail[0,7].real+tail[1,7].real)
            az=.5*(tail[0,8].real+tail[1,8].real)
            norm=np.sqrt(ax*ax+ay*ay+az*az)
            if norm>0.:return ax/norm,ay/norm,az/norm
    return tx,ty,tz
