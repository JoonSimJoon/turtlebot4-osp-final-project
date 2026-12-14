"""TurtleBot4 response and sensor geometry measured on the project robot."""
from collections import deque
import math

import numpy as np


LASER_XYZ = (-.04, 0., .1929)
LASER_YAW = math.pi/2
LASER_PERIOD = .126
CAMERA_XYZ = (-.0596, 0., .24353)
CAMERA_AGE = .183
ODOM_AGE = .042


class BaseResponse:
    """Final cmd_vel to odometry, fitted independently for translation and rotation."""

    def __init__(self):
        self.commands = deque()
        self.v = self.w = 0.

    def command(self, now, v, w):
        self.commands.append((now, v, w))

    def step(self, now, dt):
        while self.commands and self.commands[0][0] < now-.55:
            self.commands.popleft()
        def axis(index, previous, delay, tau, gain):
            for sample in reversed(self.commands):
                age = now-sample[0]
                if age >= delay:
                    target = gain*sample[index] if age < delay+.4 else 0.
                    break
            else:
                target = 0.
            return target+(previous-target)*math.exp(-dt/tau)
        self.v = axis(1, self.v, .055, .024, .996)
        self.w = axis(2, self.w, .083, .022, 1.027)
        return self.v, self.w


class PoseHistory:
    """Short odometry history for the acquisition time of delayed measurements."""

    def __init__(self):
        self.samples = deque()

    def add(self, t, pose, v, w):
        self.samples.append((t, *pose, v, w))
        while len(self.samples) > 2 and self.samples[1][0] < t-.5:
            self.samples.popleft()

    def at(self, t):
        samples = np.asarray(self.samples)
        i = np.searchsorted(samples[:, 0], t)
        if i == 0 or i == len(samples):
            return samples[0 if i == 0 else -1].copy()
        a, b = samples[i-1], samples[i]
        diff = b-a
        diff[3] = math.remainder(diff[3], math.tau)
        return a+diff*((t-a[0])/(b[0]-a[0]))
