"""Checks for the offline comparison of optional stops in the 092909 simulation."""
from pathlib import Path
import runpy

import numpy as np
import pytest

pytest.importorskip('matplotlib')
report = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                            'simulation/092909/comparison/marker-look/compare.py'))


def test_look_requires_three_aligned_samples_within_its_own_command(tmp_path):
    (tmp_path/'clock.csv').write_text('wall_unix_sec,sim_sec\n10,1000\n11,1001\n12,1002\n13,1003\n')
    (tmp_path/'console.log').write_text(
        '[INFO] [10] [explorer]: Mission started\n'
        '[INFO] [11] [explorer]: Box route: {"event":"route_look","action_token":1,"xy":[1,0],"yaw":0}\n'
        '[INFO] [11] [explorer]: Box route: {"event":"selected_view","action_token":1}\n'
        '[INFO] [12] [explorer]: Box route: {"event":"selected_view","action_token":2}\n'
        '[INFO] [13] [explorer]: Box route: {"event":"route_look","action_token":3,"xy":[1,0],"yaw":0}\n')
    trace = np.zeros((32, 4))
    trace[:, 0] = np.arange(32)/10
    trace[:, 1] = 1.
    trace[13:18, 3] = 1.
    seen = {'42': [9, 10, 12, 18, 19, 30, 31], '43': [11, 20, 21, 22]}
    result = report['optional_looks'](tmp_path, ({}, trace, trace[5:], [], seen))
    assert result == dict(planned=2, reached=1, look_indices='11', look42=2, look43=1)
