import math

from tb4_mission.mission_logic import (GoalBlacklist, confirmed_target_ids,
                                      exploration_exhaustion_reason, terminal_reason)


def test_timer_takes_precedence_at_exact_deadline():
    assert terminal_reason(599.99, {1, 2}) is None
    assert terminal_reason(600.0, {1, 2}) == 'time_limit'
    assert terminal_reason(600.0, {1, 2, 3}) == 'time_limit'
    assert terminal_reason(30.0, [2, 2, 7]) is None
    assert terminal_reason(30.0, [2, 7, 29]) == 'targets_found'


def test_continuous_run_keeps_recorded_targets_and_honors_deadline():
    for targets in ([3, 920, 4], [3, 920, 4, 12]):
        assert terminal_reason(125., targets, stop_on_target_count=False) is None
        assert terminal_reason(600., targets, stop_on_target_count=False) == 'time_limit'


def test_target_ids_require_real_coordinates_and_valid_original_dictionary_id():
    payload = {'targets': [
        {'id': 8, 'x': 1, 'y': 2, 'observations': 3},
        {'id': 8, 'x': 1, 'y': 2},
        {'id': 99, 'x': 1, 'y': math.nan},
        {'id': 1024, 'x': 1, 'y': 2},
        {'id': True, 'x': 1, 'y': 2},
        {'id': 1}, None,
    ]}
    assert confirmed_target_ids(payload) == {8}
    assert confirmed_target_ids({'targets': 'bad'}) == set()


def test_blacklist_expiration_and_world_space_radius():
    blacklist = GoalBlacklist(ttl=5.0, radius=0.6)
    blacklist.add(1.0, 2.0, 10.0)
    assert blacklist.active(14.99) == [(1.0, 2.0, 0.6)]
    assert blacklist.active(15.0) == []


def test_exhausted_goal_search_does_not_certify_unvisited_or_blocked_coverage():
    ready = {'reason': 'ready', 'reachable_cells': 50, 'frontier_cells': 0}
    assert exploration_exhaustion_reason(ready, successful_moves=0, observations=1,
                                        spin_blocked=False) == 'no_safe_exploration_goal'
    assert exploration_exhaustion_reason(ready, successful_moves=1, observations=0,
                                        spin_blocked=False) == 'no_safe_exploration_goal'
    assert exploration_exhaustion_reason(ready, successful_moves=1, observations=1,
                                        spin_blocked=True) == 'no_safe_exploration_goal:rotation_blocked'
    assert exploration_exhaustion_reason(dict(ready, reason='start_occupied'),
                                        successful_moves=10, observations=10,
                                        spin_blocked=False) == 'start_position_blocked:start_occupied'
    assert exploration_exhaustion_reason(dict(ready, frontier_cells=4),
                                        successful_moves=10, observations=10,
                                        spin_blocked=False) == 'no_safe_exploration_goal'
    assert exploration_exhaustion_reason(ready, successful_moves=1, observations=1,
                                        spin_blocked=False) == 'coverage_complete'


def test_exploration_utility_penalizes_turning_and_previous_failures():
    import math
    from tb4_mission.mission_logic import exploration_utility
    forward = exploration_utility(1., 1., 0., 1., 0.)
    behind = exploration_utility(1., 1., math.pi, -1., 0.)
    failed = exploration_utility(1., 1., 0., 1., 0., failures=[(1., 0., 2)])
    assert forward > behind and forward > failed
    assert exploration_utility(1., 1., 0., 1., 0., failures=[(-2., 0., 2)]) == forward
