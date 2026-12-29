"""Receiver invariance at rounded vertices and on nonuniform sampling axes."""
import numpy as np
import pytest

from pyacoustics.solvers.bellhop.beam import (
    _duplicate_segment_2d, _incoming_range_segment_2d,
    compute_pressure_field_coherent,
)


def field(r_grid, z_grid, r_path, z_path, amplitudes=None):
    r_path=np.asarray(r_path,dtype=float);z_path=np.asarray(z_path,dtype=float)
    arc=np.r_[0.,np.cumsum(np.hypot(np.diff(r_path),np.diff(z_path)))]
    amplitudes=np.ones(len(arc),complex) if amplitudes is None else np.asarray(amplitudes,complex)
    return compute_pressure_field_coherent(np.asarray(r_grid,float),np.asarray(z_grid,float),
        r_path[None,:],z_path[None,:],np.full((1,len(arc)),1500.),
        (arc/1500.-1j*arc*1e-9)[None,:],(1500.*arc)[None,:],amplitudes[None,:],
        np.asarray([len(arc)]),np.asarray([0.]),100.,1500.,.05)


def test_nonuniform_receiver_samples_equal_individual_queries():
    ranges=np.asarray([50.,130.,410.,780.]);depths=np.asarray([40.,85.,100.,115.,160.])
    combined=field(ranges,depths,[0.,1000.],[100.,100.])
    singles=np.asarray([[field([r],[z],[0.,1000.],[100.,100.])[0,0] for z in depths] for r in ranges])
    np.testing.assert_allclose(combined,singles,rtol=1e-14,atol=1e-16)


def test_vertex_rounding_does_not_choose_another_reflection_branch():
    offset=np.spacing(1000.)
    results=[field([1000.],[50.],[0.,1000.+delta,2000.],[100.,0.,100.],[1.,1.,-1.])
             for delta in [-offset,0.,offset]]
    assert np.linalg.norm(results[1])>0
    np.testing.assert_allclose(results[0],results[1],rtol=1e-11,atol=1e-16)
    np.testing.assert_allclose(results[2],results[1],rtol=1e-11,atol=1e-16)


@pytest.mark.parametrize('direction',[1.,-1.])
def test_vertex_belongs_to_one_incoming_segment(direction):
    assert _incoming_range_segment_2d(direction,0.,direction,1e-12)
    assert not _incoming_range_segment_2d(direction,direction,2*direction,1e-12)


def test_duplicate_guard_scales_with_coordinate_resolution():
    for coordinate in [-1500.,0.,1500.]:
        spacing=max(abs(np.spacing(coordinate)),np.finfo(float).tiny)
        assert _duplicate_segment_2d(500*spacing,coordinate)
        assert not _duplicate_segment_2d(2000*spacing,coordinate)


@pytest.mark.parametrize('axis',[[100.,50.],[100.,100.],[np.nan],[np.inf],[]])
def test_invalid_receiver_axis_fails_explicitly(axis):
    with pytest.raises(ValueError,match='receiver axes'):
        field(axis,[100.],[0.,1000.],[100.,100.])
