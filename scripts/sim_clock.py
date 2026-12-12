"""Fixed-step time for the recorded-world simulator. No ROS dependencies."""
import math


class StepClock:
    hz = 30
    # A nonzero epoch keeps zero available for uninitialized ROS clocks.
    epoch_ns = 1000_000_000_000

    def __init__(self, speed, wall):
        if speed is not None and (not math.isfinite(speed) or speed <= 0):
            raise ValueError('speed must be positive and finite')
        self.speed = speed  # None selects the phase-dependent fast profile.
        self.tick = 0
        self.deadline = wall
        self.last_response = wall
        self.acked = None

    @property
    def ns(self):
        return self.epoch_ns + round(self.tick*1_000_000_000/self.hz)

    def acknowledge(self, seconds, wall):
        if self.acked is None or seconds > self.acked:
            self.acked = seconds
            self.last_response = wall

    def advance(self, wall, *, navigating=False):
        if wall < self.deadline:
            return False
        if self.acked is None and wall-self.last_response > 60:
            raise RuntimeError('No mission start within 60 wall seconds. Check TF and Nav2 readiness.')
        # Give the 5 Hz controller at least one complete tick to process sensors.
        if self.acked is not None and self.ns*1e-9-self.acked >= .23333:
            if wall-self.last_response > 12:
                raise RuntimeError('No control tick for 12 wall seconds')
            return False
        # Discovery and lifecycle activation run in real time.
        # Nav2's controller loop runs at a wall-clock rate. Allow more
        # controller iterations per simulated second during goal tracking.
        speed = self.speed if self.speed is not None else (4. if navigating else 8.)
        if self.acked is None:
            speed = 1.
        period = 1/(self.hz*speed)
        self.deadline = max(self.deadline+period, wall+.5*period)
        self.tick += 1
        return True


class CommandRamp:
    """Planar open-loop ramp stepped at 50 Hz of simulated time, before collision monitoring."""

    def __init__(self, linear=.23, angular=.6):
        from tb4_mission.launch_config import smoothing_limits
        limits = smoothing_limits(linear, angular)
        self.hz = int(limits['smoothing_frequency'])
        self.linear, self.angular = linear, angular
        self.accel = limits['max_accel'][::2]
        self.brake = [-a for a in limits['max_decel'][::2]]
        self.current = (0., 0.)
        self.target = (0., 0.)
        self.received = -math.inf
        self.steps = 0

    def command(self, linear, angular, stamp):
        if all(math.isfinite(v) for v in (linear, angular, stamp)):
            self.target = max(0., min(self.linear, linear)), max(-self.angular, min(self.angular, angular))
            self.received = stamp

    def advance(self, tick):
        # Carry fractional samples across physics steps. Both rates divide 150 Hz.
        until = tick*self.hz//StepClock.hz
        while self.steps < until:
            self.steps += 1
            target = self.target if self.steps/self.hz-self.received < 1. else (0., 0.)
            factor = 1.
            for value, requested, accel, brake in zip(self.current, target, self.accel, self.brake):
                change = abs(requested-value)
                if change:
                    accelerating = requested*value >= 0 and abs(requested) >= abs(value)
                    factor = min(factor, (accel if accelerating else brake)/(self.hz*change))
            self.current = tuple(v+factor*(goal-v) for v, goal in zip(self.current, target))
        return self.current


def event_clock(directory):
    """Map ROS console wall stamps to the last published /clock tick."""
    import bisect
    import csv
    import gzip
    import json
    path = directory/'clock.csv'
    if not path.is_file():
        path = directory/'clock.csv.gz'
    if not path.is_file():
        meta = directory/'simulation.json'
        if meta.exists() and json.loads(meta.read_text()).get('clock') == 'ros':
            raise ValueError(f'Missing clock timeline in {directory}')
        return float
    wall, sim, epochs = [], [], [0]
    reader = gzip.open if path.suffix == '.gz' else open
    with reader(path, 'rt') as stream:
        for row in csv.DictReader(stream):
            w, s = float(row['wall_unix_sec']), float(row['sim_sec'])
            if wall and w < wall[-1]:
                # A VM can resynchronize its system clock mid-run.
                epochs.append(len(wall))
            if not math.isfinite(w+s) or (sim and s <= sim[-1]):
                raise ValueError(f'Invalid timeline in {directory}')
            wall.append(w)
            sim.append(s)
    if not sim:
        raise ValueError(f'Empty clock timeline in {directory}')

    epochs.append(len(wall))
    epoch = 0
    previous = -math.inf

    def convert(stamp):
        nonlocal epoch, previous
        stamp = float(stamp)
        while epoch+2 < len(epochs) and (stamp < previous or stamp > wall[epochs[epoch+1]-1]):
            epoch += 1
        previous = stamp
        lo, hi = epochs[epoch:epoch+2]
        return sim[max(lo, bisect.bisect_right(wall, stamp, lo, hi)-1)]
    return convert


def performance(directory, summary):
    """Measure the mission only; lifecycle startup and plotting are excluded."""
    import re
    duration = summary.get('elapsed_sec')
    wall = summary.get('mission_wall_sec')
    if duration is None:
        return {}
    if wall is None:
        # Legacy runs only recorded console wall timestamps.
        log = directory/'console.log'
        if not log.is_file():
            return {}
        text = log.read_text(errors='replace')
        start = re.search(r'\[([\d.]+)\] \[explorer\]: Mission started', text)
        end = re.search(r'\[([\d.]+)\] \[explorer\]: Mission (?:finished|error):', text)
        if not start or not end:
            return {}
        wall = float(end[1])-float(start[1])
    if wall <= 0:
        return {}
    return {'mission_wall_sec':round(wall, 3), 'mission_sim_sec':duration,
            'real_time_factor':round(duration/wall, 3)}
