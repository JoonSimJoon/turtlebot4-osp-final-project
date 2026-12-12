"""Small deterministic mission policies, independent of ROS and wall clocks."""

import math


def exploration_utility(information, distance, turn, x, y, *, linear=.2,
                        angular=.6, failures=(), failure_radius=.65):
    """Information per estimated travel time, discounted near failed attempts."""
    attempts = sum(count for fx, fy, count in failures
                   if math.hypot(x-fx, y-fy) <= failure_radius)
    return information / ((2.0 + distance/linear + abs(turn)/angular) * (1.0 + attempts))


def terminal_reason(elapsed, target_ids, time_limit=600.0, target_count=3, *, stop_on_target_count=True):
    if elapsed >= time_limit:
        return 'time_limit'
    if stop_on_target_count and len(set(target_ids)) >= target_count:
        return 'targets_found'
    return None


def confirmed_target_ids(payload):
    result = set()
    if not isinstance(payload, dict):
        return result
    targets = payload.get('targets', [])
    if not isinstance(targets, list):
        return result
    for target in targets:
        if not isinstance(target, dict):
            continue
        marker_id = target.get('id')
        if isinstance(marker_id, bool) or not isinstance(marker_id, int):
            continue
        if not 0 <= marker_id < 1024:
            continue
        try:
            finite = all(math.isfinite(float(target[key])) for key in ('x', 'y'))
        except (KeyError, TypeError, ValueError):
            continue
        if finite and target.get('observations', 1) >= 1:
            result.add(marker_id)
    return result


class GoalBlacklist:
    def __init__(self, ttl=60.0, radius=0.6):
        if ttl <= 0 or radius < 0:
            raise ValueError('Blacklist TTL must be positive and radius nonnegative')
        self.ttl, self.radius, self.entries = ttl, radius, []

    def add(self, x, y, now):
        self.entries.append((float(x), float(y), now + self.ttl))

    def active(self, now):
        self.entries = [entry for entry in self.entries if entry[2] > now]
        return [(x, y, self.radius) for x, y, _ in self.entries]


class GoalFailureCounts:
    """Keep repeatedly failed world-space goal areas out of a mapping session."""

    def __init__(self, limit=3, radius=0.65):
        self.limit, self.radius, self.entries = limit, radius, []

    def add(self, x, y):
        for entry in self.entries:
            if math.hypot(x - entry[0], y - entry[1]) <= self.radius:
                entry[2] += 1
                return
        self.entries.append([float(x), float(y), 1])

    def blocked(self):
        return [(x, y, self.radius) for x, y, count in self.entries if count >= self.limit]


def exploration_exhaustion_reason(diagnostics, *, successful_moves, observations, spin_blocked):
    """A failed start or unapproachable boundary is never completed coverage."""
    start_reason = diagnostics.get('reason', 'unknown')
    if start_reason != 'ready':
        return 'start_position_blocked:' + start_reason
    if spin_blocked:
        return 'no_safe_exploration_goal:rotation_blocked'
    if (successful_moves > 0 and observations > 0 and
            diagnostics.get('reachable_cells', 0) > 0 and
            diagnostics.get('frontier_cells', 0) == 0):
        return 'coverage_complete'
    return 'no_safe_exploration_goal'
