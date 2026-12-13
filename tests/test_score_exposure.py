"""Offline visibility, including near views, shutter timing and occlusion."""
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from score_exposure import Exposure, resample, side_sites
from sim_scene import layers
from tb4_mission.frontier import GridMap


def test_inventory_matches_comparison_wall_patches():
    sites = list(side_sites(layers()[2]))
    assert sum(side == 'west' for side, *_ in sites) == 79
    assert sum(side == 'east' for side, *_ in sites) == 82
    assert len({(i,j,n) for _,i,j,x,y,n in sites}) == len(sites)


def test_shutter_wrap_clipping_and_missing_intervals():
    p = np.array([[0,0,0,3.1], [.4,.4,0,-3.1], [1.4,1.4,0,0], [1.6,1.6,0,0]])
    v = resample(p, limit=1.5)
    assert v[:,0] == pytest.approx([0,.1,.2,.3,.4,1.4,1.5])
    assert v[2,3] == pytest.approx(math.pi)
    assert v[:,1] == pytest.approx(v[:,0])
    with pytest.raises(ValueError):
        resample(np.vstack([p,p[-1]]))


def test_marker_must_fit_and_face_camera_and_have_clear_sight():
    cells = np.zeros((60,60), dtype=int)
    grid = GridMap(60,60,.05,0.,0.,0.,cells.ravel())
    calibration = (640,480,[500.,0.,320.,0.,500.,240.,0.,0.,1.])
    poses = np.array([[0, .42,1.,0.], [.1,.42,1.,math.pi], [.2,.42,1.,0.], [.3,.42,1.,0.]])
    camera = Exposure(grid, poses, calibration)
    for x in (1.,1.5):
        counts = {}
        assert camera.times(x,1.,math.pi,.22,counts=counts).tolist() == [0.,.2,.3]
        assert counts == dict(near=4, angle=4, fov=3)
    assert not len(camera.times(1.5,1.,0.,.22))
    assert not len(camera.times(1.5,1.,math.pi,.22,height=1.))
    assert not len(camera.times(1.5,1.48,math.pi,.22))
    assert not len(camera.times(2.31,1.,math.pi,.22))
    # Obstruction across just the bottom edge while the center ray is free.
    cells[18,24] = 100
    assert not len(camera.times(1.5,1.,math.pi,.22))
    cells[18,24] = -1
    assert not len(camera.times(1.5,1.,math.pi,.22))


def test_fixed_path_preview_preserves_position_and_resumes_after_larger_turn():
    from score_exposure import preview_sweeps

    trace = np.array([[0.,1.,1.,0.], [1.,1.,1.,-.75], [2.,1.,1.,0.], [3.,1.3,1.,0.]])
    preview, seconds = preview_sweeps(trace, [(0., 45)], 85)
    assert seconds == 2.4
    assert np.all(np.diff(preview[:,0]) > 0)
    assert np.allclose(preview[1:-2,1:3], (1., 1.))
    assert min(preview[:,3]) == pytest.approx(-.75-math.radians(40))
    assert preview[-1].tolist() == pytest.approx([5.4,1.3,1.,0.])
    assert trace[-1,0] == 3.
