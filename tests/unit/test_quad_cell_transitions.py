"""Q corners must apply a full vector jump once, with depth priority."""
import numpy as np
import pytest

from pyacoustics.benchmarks.bellhop_water import water_config
from pyacoustics.schema import SSPModel,SSPLayer
from pyacoustics.solvers.bellhop.core import PyBellhop


def corner_config(angle=30.):
    c=water_config(loss=0.,step_m=1.)
    c.geometry.source.depths=[40.];c.geometry.receivers.ranges=[20.]
    c.solver.num_beams=1;c.solver.angles=(angle,angle)
    c.environment.ssp=SSPModel([SSPLayer(0.,1500.),SSPLayer(40.,1500.),SSPLayer(200.,1540.)],type="quad-2d",
        ranges=[-50.,0.,300.],c_matrix=[[1500.,1500.,1560.],[1500.,1500.,1560.],[1540.,1540.,1600.]])
    return c


def test_source_at_corner_uses_both_gradient_components_with_depth_priority():
    b=PyBellhop(corner_config()).run_beam_tracing()
    i=1;xi=b["ray_xi"][0,i];zeta=b["ray_zeta"][0,i];speed=b["ray_c"][0,i];q=b["ray_q"][0,i]
    ratio=xi/zeta
    normal=-.2*zeta+.25*xi;tangent=.2*xi+.25*zeta
    expected=1.-q*ratio*(2*normal-ratio*tangent)/speed
    np.testing.assert_allclose(b["ray_p"][0,i],expected,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(b["ray_p"][0,2:10],expected,rtol=1e-12,atol=1e-12)


def test_reverse_depth_departure_from_initial_corner_does_not_invent_depth_jump():
    b=PyBellhop(corner_config(-30.)).run_beam_tracing()
    # The source cell is upper-left; only the range cell changes on departure.
    xi=b["ray_xi"][0,1];zeta=b["ray_zeta"][0,1];q=b["ray_q"][0,1];speed=b["ray_c"][0,1]
    ratio=-zeta/xi;normal=-.2*zeta;tangent=.2*xi
    expected=1.-q*ratio*(2*normal-ratio*tangent)/speed
    np.testing.assert_allclose(b["ray_p"][0,1],expected,rtol=1e-12,atol=1e-12)
