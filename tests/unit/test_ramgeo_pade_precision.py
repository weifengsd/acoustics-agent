"""Extended coefficient conditioning and exact scalar propagation symbols."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pyacoustics.solvers.ramgeo import pade_coefficients


def rational(factors,x):
    a,b=factors
    return np.prod((1+x[:,None]*a)/(1+x[:,None]*b),axis=1)


@pytest.mark.parametrize("operator",[1,2])
def test_extended_propagating_symbol_matches_exact_function(operator):
    k0=2*np.pi*50/1500;h=50.
    x=np.linspace(-.6,0.,401)
    value=rational(pade_coefficients(16,1,operator,k0,h,precision="extended"),x)
    exact=np.exp(1j*k0*h*(np.sqrt(1+x)-1))
    if operator==2:exact*=(1-x)**2*(1+x)**(-.25)
    assert np.max(abs(value/exact-1))<1e-7


def test_extended_precision_removes_spurious_absorbing_state_gain():
    x=-np.geomspace(1.00001,1e4,3000)+.006j
    k0=2*np.pi*50/1500
    legacy=rational(pade_coefficients(16,1,1,k0,50.),x)
    extended=rational(pade_coefficients(16,1,1,k0,50.,precision="extended"),x)
    assert np.max(abs(legacy))>1.2
    assert np.max(abs(extended))<1.


def test_legacy_default_precision_and_dtype_are_preserved():
    args=(5,1,1,.41887902,5.)
    default=pade_coefficients(*args)
    explicit=pade_coefficients(*args,precision="legacy")
    for a,b in zip(default,explicit):
        assert a.dtype==np.complex64
        np.testing.assert_array_equal(a,b)


def test_extended_precision_has_isolated_thread_contexts():
    def compute(h):
        return pade_coefficients(8,1,2,.2,h,precision="extended")
    expected=[compute(h) for h in (3.,20.)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        actual=list(pool.map(compute,(3.,20.)))
    for pair,reference in zip(actual,expected):
        for a,b in zip(pair,reference):np.testing.assert_array_equal(a,b)
