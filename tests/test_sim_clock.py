from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from sim_clock import CommandRamp, StepClock, event_clock, performance
from simulate import main


@pytest.mark.parametrize('args', [['--speed', 'nan'], ['--speed', 'inf'], ['--speed', '0'],
                                  ['--speed', '-1'], ['--fast', '--speed', '5']])
def test_invalid_speed_fails_before_ros(monkeypatch, args):
    monkeypatch.setattr(sys, 'argv', ['simulate', *args])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_startup_timeout_when_nav2_never_becomes_ready():
    with pytest.raises(RuntimeError, match='No mission start'):
        StepClock(None, 0.).advance(61.)


def test_fixed_step_startup_and_control_backpressure():
    clock = StepClock(5., 0.)
    assert clock.advance(0.)
    assert not clock.advance(.02)
    assert clock.ns == clock.epoch_ns + 33_333_333
    clock.acknowledge(clock.ns*1e-9, .03)
    for _ in range(7):
        assert clock.advance(clock.deadline)
    wall = clock.deadline
    assert not clock.advance(wall)
    clock.acknowledge(1000., wall)
    with pytest.raises(RuntimeError, match='No control tick'):
        clock.advance(wall+13)
    clock.acknowledge(clock.ns*1e-9, wall+14)
    assert clock.advance(wall+14)
    assert clock.ns == clock.epoch_ns + 300_000_000


@pytest.mark.parametrize('speed,navigating,factor', [(None, True, 4), (None, False, 8), (5., True, 5.)])
def test_pacing_keeps_sim_time_fixed(speed, navigating, factor):
    clock = StepClock(speed, 0.)
    for _ in range(clock.hz):
        clock.acknowledge(clock.ns*1e-9, clock.deadline)
        assert clock.advance(clock.deadline, navigating=navigating)
    assert clock.deadline == pytest.approx(1/factor)
    assert clock.ns == clock.epoch_ns + 1_000_000_000


def test_ramp_and_command_timeout_are_in_simulated_seconds():
    ramp = CommandRamp()
    ramp.command(.25, .6, 0.)
    assert ramp.advance(3) == pytest.approx((.023, .06))
    assert ramp.advance(29) == pytest.approx((.23*.96, .6*.96))
    assert ramp.advance(31)[1] < .59
    assert ramp.advance(52) == pytest.approx((0., 0.))
    ramp.command(-1., -1., 52/30)
    assert ramp.advance(55) == pytest.approx((0., -.06))


def test_clock_timeline_supports_legacy_and_vm_wall_clock_corrections(tmp_path):
    assert event_clock(tmp_path)('9.5') == 9.5
    (tmp_path/'simulation.json').write_text('{"clock":"ros"}')
    with pytest.raises(ValueError, match='Missing clock'):
        event_clock(tmp_path)
    timeline = tmp_path/'clock.csv'
    timeline.write_text('wall_unix_sec,sim_sec\n8,1000\n10,1001\n9,1002\n11,1003\n')
    convert = event_clock(tmp_path)
    assert [convert(i) for i in (7, 10, 9.5, 12)] == [1000, 1001, 1002, 1003]
    import gzip
    (tmp_path/'clock.csv.gz').write_bytes(gzip.compress(timeline.read_bytes()))
    timeline.unlink()
    assert event_clock(tmp_path)(10) == 1001
    timeline.write_text('wall_unix_sec,sim_sec\n8,1000\n9,999\n')
    with pytest.raises(ValueError, match='Invalid timeline'):
        event_clock(tmp_path)


def test_mission_performance_uses_monotonic_runtime(tmp_path):
    data = performance(tmp_path, {'elapsed_sec': 510., 'mission_wall_sec': 102.})
    assert data == dict(mission_wall_sec=102., mission_sim_sec=510., real_time_factor=5.)
