"""Regression checks for this experiment. Run pytest with this file's explicit path."""
import math

import numpy as np
import pytest

from trials import COORDS, positions
from evaluate import first_metre_sec, geometry, perimeter
from box_only import BASE, compose_layout, scene_layout
from sim_world import RecordedWorld


def test_departure_grid_is_identical_and_all_eight_starts_are_valid():
    base = scene_layout(BASE, COORDS[:2], COORDS[2:])
    expected,_,_,tags = compose_layout(base)
    starts = positions()
    assert len(starts)==8
    for name,(start,_) in starts.items():
        grid, pose, _, markers = compose_layout(dict(base,start=list(start)))
        assert np.array_equal(grid.data,expected.data) and tags==markers
        assert RecordedWorld(grid,pose).world_pose()==start
        clearance, forward = geometry(grid,start)
        assert clearance > .1
        if name in ('box','post','wall'):
            assert clearance == pytest.approx(.30,abs=.01)
            assert forward == pytest.approx(.30,abs=.01)
        if name=='aisle':
            assert clearance < .15 and forward > 4.
    assert starts['wall'][0][:2]==starts['oblique'][0][:2]
    assert starts['box'][0][:2]==starts['reverse'][0][:2]
    assert starts['reverse'][0][2]-starts['box'][0][2]==math.pi


def test_cyclic_order_is_not_enough_to_credit_a_small_inner_loop():
    trace=np.array([[0,1,4,0],[1,-3,11,0],[2,-8,4,0],[3,-3,-3,0]],float)
    for k in range(4):
        assert perimeter(np.roll(trace,k,axis=0))
    assert not perimeter(trace[::-1])
    assert not perimeter(trace[:3])
    trace[:,1:3] *= .3
    assert not perimeter(trace)


def test_rotation_and_back_and_forth_do_not_count_as_leaving():
    t=np.array([[0,0,0,0],[1,0,0,2],[2,.9,0,0],[3,0,0,0],[4,.6,.8,0]])
    assert first_metre_sec(t[:-1]) is None
    assert first_metre_sec(t)==4.
