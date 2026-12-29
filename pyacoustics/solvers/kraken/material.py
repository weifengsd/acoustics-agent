"""AT-compatible complex water profiles for native Kraken."""
import numpy as np
from scipy.interpolate import CubicSpline

from pyacoustics.environment import at_pchip_coefficients, evaluate_analytic_munk_ssp
from pyacoustics.solvers.attenuation import (attenuation_array_to_db_per_wavelength,
    validate_volume_absorption_settings,volume_attenuation_db_per_km)


DB_WAVE_TO_BETA = 40*np.pi*np.log10(np.e)
AT_DB_WAVE_TO_BETA = 8.6858896*2*np.pi
ATTENUATION_UNITS = {"N","M","F","W","Q","L"}


def validate_material_options(environment):
    if environment.attenuation_units not in ATTENUATION_UNITS:
        raise ValueError("Kraken attenuation_units must be N, M, F, W, Q or L")
    validate_volume_absorption_settings(environment)


def absorption_rate(environment,frequency_hz):
    validate_material_options(environment)
    if not np.isfinite(frequency_hz) or frequency_hz<=0:
        raise ValueError("Kraken frequency must be positive and finite")
    value=volume_attenuation_db_per_km(environment,frequency_hz)
    if not np.isfinite(value) or value<0:
        raise ValueError("Kraken volume absorption must be finite and nonnegative")
    return value


def boundary_losses(environment,boundary,frequency_hz):
    validate_material_options(environment)
    rates=np.asarray([boundary.attenuation_p or 0.,boundary.attenuation_s or 0.],dtype=float)
    speeds=np.asarray([boundary.c_p or 1600.,boundary.c_s or 0.],dtype=float)
    if not np.isfinite(rates).all() or np.any(rates<0):
        raise ValueError("Kraken boundary attenuation must be finite and nonnegative")
    if not np.isfinite(speeds).all() or np.any((speeds<=0)&(rates!=0)):
        raise ValueError("Kraken nonzero boundary attenuation requires a positive wave speed")
    converted=attenuation_array_to_db_per_wavelength(rates,speeds,frequency_hz,environment.attenuation_units)
    # AT applies the global volume law to both wave speeds in halfspaces.
    converted+=absorption_rate(environment,frequency_hz)*speeds/(1000*frequency_hz)
    if np.any(converted>AT_DB_WAVE_TO_BETA):
        raise ValueError("Kraken imaginary boundary speed exceeds real speed")
    # Encode AT's rounded conversion constant for the analytical kernel.
    return converted*DB_WAVE_TO_BETA/AT_DB_WAVE_TO_BETA


class KrakenWaterProfile:
    def __init__(self,environment,frequency_hz):
        validate_material_options(environment)
        if not np.isfinite(frequency_hz) or frequency_hz<=0:
            raise ValueError("Kraken frequency must be positive and finite")
        self.kind=environment.ssp.type
        self.unit=environment.attenuation_units
        self.absorption_model=environment.absorption_model
        self.volume_rate=absorption_rate(environment,frequency_hz)
        self.frequency_hz=float(frequency_hz)
        self.depths=np.asarray([p.depth for p in environment.ssp.data],dtype=float)
        speeds=np.asarray([p.c for p in environment.ssp.data],dtype=float)
        attenuation=np.asarray([p.attenuation for p in environment.ssp.data],dtype=float)
        minimum_nodes=1 if self.kind=="analytic" else 2
        if self.depths.ndim!=1 or len(self.depths)<minimum_nodes or not np.isfinite(self.depths).all() or np.any(np.diff(self.depths)<=0):
            raise ValueError("Kraken SSP depths must be finite and strictly increasing")
        if (self.kind!="analytic" and (not np.isfinite(speeds).all() or np.any(speeds<=0))) or not np.isfinite(attenuation).all() or np.any(attenuation<0):
            raise ValueError("Kraken SSP speeds and loss must be finite, with speed>0 and loss>=0")
        rates=attenuation_array_to_db_per_wavelength(attenuation,speeds,frequency_hz,self.unit)
        rates+=self.volume_rate*speeds/(1000*frequency_hz)
        if np.any(rates>AT_DB_WAVE_TO_BETA):
            raise ValueError("Kraken imaginary water speed exceeds real speed")
        self.nodes=speeds*(1-1j*rates/AT_DB_WAVE_TO_BETA)
        self.coefficients=None
        if self.kind=="spline":
            self.coefficients=CubicSpline(self.depths,self.nodes,bc_type="not-a-knot").c
        elif self.kind=="pchip":
            self.coefficients=at_pchip_coefficients(self.depths,self.nodes)
        elif self.kind=="analytic":
            if np.any(attenuation!=0):
                raise NotImplementedError("Kraken analytic Munk does not consume explicit node attenuation")
        elif self.kind not in {"c-linear","n2-linear"}:
            raise NotImplementedError(f"Kraken does not consume SSP type {self.kind}")

    def sample(self,depths):
        values=np.asarray(depths,dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Kraken material sampling depths must be finite")
        if self.kind=="analytic":
            result=np.asarray([evaluate_analytic_munk_ssp(float(z))[0] for z in values.ravel()]).reshape(values.shape).astype(complex)
            result-=1j*self.volume_rate*result.real**2/(1000*self.frequency_hz*AT_DB_WAVE_TO_BETA)
        else:
            index=np.clip(np.searchsorted(self.depths,values,side="left")-1,0,len(self.depths)-2)
            offset=values-self.depths[index]
            fraction=offset/(self.depths[index+1]-self.depths[index])
            if self.kind=="n2-linear":
                slowness=1/self.nodes**2
                result=1/np.sqrt((1-fraction)*slowness[index]+fraction*slowness[index+1])
            elif self.coefficients is not None:
                c=self.coefficients
                result=c[3,index]+offset*(c[2,index]+offset*(c[1,index]+offset*c[0,index]))
            else:
                result=(1-fraction)*self.nodes[index]+fraction*self.nodes[index+1]
        if not np.isfinite(result).all() or np.any(result.real<=0):
            raise ValueError("Kraken interpolated complex speed must be finite with positive real part")
        if np.any(result.imag>64*np.finfo(float).eps*abs(result)):
            raise ValueError("Kraken interpolation produces active water loss; change the SSP interpolant or nodes")
        if np.any(-result.imag>result.real):
            raise ValueError("Kraken interpolated imaginary water speed exceeds real speed")
        return np.asarray(result,dtype=np.complex128)

    def effective_arrays(self,depths):
        values=self.sample(depths)
        return values.real.copy(),-values.imag/values.real*DB_WAVE_TO_BETA
