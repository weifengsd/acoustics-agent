"""Optional fused scalar depth sweep; no fastmath or changed fluid equation."""
import numpy as np
from numba import njit,prange,get_num_threads,set_num_threads,config


@njit(cache=True,fastmath=False)
def _normalize(p,f,log):
    scale=max(abs(p),abs(f))
    if scale<=0 or not np.isfinite(scale):return complex(np.nan,np.nan),complex(np.nan,np.nan),np.nan
    return p/scale,f/scale,log+np.log(scale)


@njit(cache=True,fastmath=False)
def _step(p,f,log,alpha,rho,distance):
    arg=alpha*distance;shift=abs(arg.real)
    forward=np.exp(arg-shift);backward=np.exp(-arg-shift)
    cosine=.5*(forward+backward);sine=.5*(forward-backward)
    quotient=distance*np.exp(-shift) if abs(alpha)<1e-12 else sine/alpha
    new_p=cosine*p+rho*quotient*f
    new_f=alpha*sine*p/rho+cosine*f
    return _normalize(new_p,new_f,log+shift)


@njit(cache=True,fastmath=False,parallel=True)
def _sweep(z,rhos,wave_squared,horizontal,depths,from_bottom):
    pressure=np.full((len(depths),len(horizontal)),complex(np.nan,np.nan),np.complex128)
    flux=np.full_like(pressure,complex(np.nan,np.nan));logs=np.full(pressure.shape,np.nan,np.float64)
    for k in prange(len(horizontal)):
        hh=horizontal[k]**2
        if from_bottom:
            p=1.+0j;f=-np.sqrt(hh-wave_squared[-1])/rhos[-1]
        else:p=0.+0j;f=1.+0j
        p,f,log=_normalize(p,f,0.)
        found=np.zeros(len(depths),np.bool_);nfound=0
        for j in range(len(z)-1):
            i=len(z)-2-j if from_bottom else j
            start=z[i];stop=z[i+1];distance=start-stop if from_bottom else stop-start
            alpha=np.sqrt(hh-wave_squared[i]);full_done=False
            fp=0j;ff=0j;fl=0.
            for d in range(len(depths)):
                target=depths[d]
                if found[d] or target<start or target>stop:continue
                local=target-stop if from_bottom else target-start
                if local==0.:rp,rf,rl=p,f,log
                elif local==distance:
                    if not full_done:fp,ff,fl=_step(p,f,log,alpha,rhos[i],distance);full_done=True
                    rp,rf,rl=fp,ff,fl
                else:rp,rf,rl=_step(p,f,log,alpha,rhos[i],local)
                pressure[d,k]=rp;flux[d,k]=rf;logs[d,k]=rl;found[d]=True;nfound+=1
            if nfound==len(depths):break
            if not full_done:fp,ff,fl=_step(p,f,log,alpha,rhos[i],distance)
            p,f,log=fp,ff,fl
    return pressure,flux,logs


def compiled_depth_states(acoustic,horizontal,frequency,depths,from_bottom=False,threads=4):
    from .oases import _oast_acoustic_wavenumber
    if isinstance(threads,bool) or not isinstance(threads,(int,np.integer)) or not 1<=threads<=config.NUMBA_NUM_THREADS:
        raise ValueError('depth_kernel_threads exceeds configured Numba thread capacity')
    depths=np.asarray(sorted(set(float(d) for d in depths)),float)
    z=np.array([l.top_depth for l in acoustic]);rhos=np.array([l.density for l in acoustic])
    if not len(depths) or not np.isfinite(depths).all() or np.any(depths<z[0]) or np.any(depths>z[-1]):
        raise ValueError('Compiled sweep depth outside finite water column')
    waves=np.array([_oast_acoustic_wavenumber(l,frequency)**2 for l in acoustic],complex)
    before=get_num_threads()
    try:
        set_num_threads(int(threads));p,f,logs=_sweep(z,rhos,waves,horizontal,depths,from_bottom)
    finally:set_num_threads(before)
    if not np.isfinite(p).all() or not np.isfinite(f).all() or not np.isfinite(logs).all():
        raise FloatingPointError('OAST compiled depth sweep produced invalid or incomplete states')
    return {float(d):(p[i],f[i],logs[i]) for i,d in enumerate(depths)}
