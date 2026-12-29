"""Grid-node source states must receive one dynamic-gradient correction."""
from copy import deepcopy

import numpy as np
import pytest

from pyacoustics.benchmarks.bellhop_water import water_config
from pyacoustics.schema import SSPModel,SSPLayer
from pyacoustics.solvers.bellhop.core import PyBellhop


@pytest.mark.parametrize("axis",["depth","range"])
def test_quad_source_on_grid_line_has_a_single_pending_jump(axis):
    c=water_config(loss=0.,step_m=1.)
    c.geometry.source.depths=[40.]
    c.geometry.receivers.ranges=[100.]
    c.solver.angles=(10.,10.);c.solver.num_beams=1
    if axis=="depth":
        c.environment.ssp=SSPModel([SSPLayer(0.,1500.),SSPLayer(40.,1510.),SSPLayer(200.,1530.)],type="quad-2d",
            ranges=[0.,1000.],c_matrix=[[1500.,1500.],[1510.,1510.],[1530.,1530.]])
    else:
        # The source is at r=0, an interior range grid line.
        c.environment.ssp=SSPModel([SSPLayer(0.,1490.),SSPLayer(200.,1490.)],type="quad-2d",
            ranges=[-50.,0.,1000.],c_matrix=[[1490.,1500.,1520.],[1490.,1500.,1520.]])
    data=PyBellhop(c).run_beam_tracing()
    p=data["ray_p"][0];n=int(data["ray_npts"][0])
    assert abs(p[1]-1.)>1e-10
    np.testing.assert_allclose(p[2:min(n,10)],p[1],rtol=1e-12,atol=1e-12)
