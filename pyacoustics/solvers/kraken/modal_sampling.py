"""Cell-local mode reconstruction using the closed fluid depth equation."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ClosedModeSampling:
    depths_m: np.ndarray
    spatial_roots_1pm2: np.ndarray
    potential_left_1pm2: np.ndarray
    potential_right_1pm2: np.ndarray
    frequency_hz: float

    def validate(self):
        z=np.asarray(self.depths_m);roots=np.asarray(self.spatial_roots_1pm2)
        if z.ndim!=1 or len(z)<2 or np.iscomplexobj(z) or not np.isfinite(z).all() or np.any(np.diff(z)<=0):
            raise ValueError('Closed sampling requires ordered finite real depths')
        if roots.ndim!=1 or not np.iscomplexobj(roots) or not np.isfinite(roots).all():
            raise ValueError('Closed sampling requires finite complex spatial roots')
        for value in (self.potential_left_1pm2,self.potential_right_1pm2):
            a=np.asarray(value)
            if a.shape!=(len(z)-1,) or not np.iscomplexobj(a) or not np.isfinite(a).all():
                raise ValueError('Closed sampling requires complex potential on both sides of every cell')
        if not np.isfinite(self.frequency_hz) or self.frequency_hz<=0:
            raise ValueError('Closed sampling requires a positive frequency')
        return self

    @classmethod
    def from_water(cls,depths,spatial_roots,water,frequency):
        z=np.asarray(depths,float)
        # Each endpoint is evaluated from inside its own cell. Do not spline
        # across a material interface or mix left/right acoustic potentials.
        left=np.nextafter(z[:-1],z[1:]);right=np.nextafter(z[1:],z[:-1])
        omega=2*np.pi*frequency
        return cls(z.copy(),np.asarray(spatial_roots,complex).copy(),
            np.asarray(omega**2/water.sample(left)**2,complex),
            np.asarray(omega**2/water.sample(right)**2,complex),float(frequency)).validate()

    def sample(self,modes,depths,samples,frequency=None):
        self.validate();modes=np.asarray(modes);samples=np.asarray(samples)
        if not np.array_equal(depths,self.depths_m) or modes.ndim!=2 or modes.shape[1]!=len(self.depths_m):
            raise ValueError('Closed sampling depth grid differs from the modal table')
        if len(self.spatial_roots_1pm2)<len(modes):
            raise ValueError('Closed sampling has too few spatial roots')
        if samples.ndim!=1 or np.iscomplexobj(samples) or not np.isfinite(samples).all():
            raise ValueError('Closed sampling requires finite real sample depths')
        if frequency is not None and frequency!=self.frequency_hz:
            raise ValueError('Closed sampling frequency differs from the modal solution')
        if np.any(samples<self.depths_m[0]) or np.any(samples>self.depths_m[-1]):
            raise ValueError('Closed cubic sampling does not extrapolate outside the depth domain')
        i=np.clip(np.searchsorted(self.depths_m,samples,side='right')-1,0,len(self.depths_m)-2)
        h=self.depths_m[i+1]-self.depths_m[i];t=(samples-self.depths_m[i])/h;u=1-t
        values=np.empty((len(modes),len(samples)),complex)
        # Retain one output table and bounded mode-row scratch blocks.
        for start in range(0,len(modes),64):
            stop=min(start+64,len(modes));a,b=modes[start:stop,i],modes[start:stop,i+1]
            roots=self.spatial_roots_1pm2[start:stop,None]
            curvature_a=-(self.potential_left_1pm2[i][None,:]-roots)*a
            curvature_b=-(self.potential_right_1pm2[i][None,:]-roots)*b
            values[start:stop]=u*a+t*b+h*h/6*((u**3-u)*curvature_a+(t**3-t)*curvature_b)
        if not np.isfinite(values).all():raise FloatingPointError('Closed cubic sampling produced nonfinite modes')
        return values
