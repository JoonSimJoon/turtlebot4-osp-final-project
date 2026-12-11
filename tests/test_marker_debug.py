"""Check saved evidence, bounded disk work, and visible storage errors."""
import json

import pytest

cv2 = pytest.importorskip('cv2')
np = pytest.importorskip('numpy')

from tb4_mission.marker_debug import MarkerSnapshots


def detection(marker_id=817):
    return [(marker_id, np.asarray([[20., 20.], [80., 20.], [80., 80.], [20., 80.]]))]


def test_snapshot_preserves_raw_pixels_and_records_overlay_and_id(tmp_path):
    raw = np.full((100, 100, 3), 255, dtype=np.uint8)
    snapshots = MarkerSnapshots(tmp_path)
    try:
        assert snapshots.submit(raw, detection(), {'image_stamp_sec': 123., 'frame_id': 'camera'})
    finally:
        snapshots.close()
    directory = tmp_path / 'marker_snapshots'
    assert np.array_equal(cv2.imread(str(directory / '0001-raw.png')), raw)
    assert not np.array_equal(cv2.imread(str(directory / '0001-annotated.png')), raw)
    evidence = json.loads((directory / '0001.json').read_text())
    assert evidence['image_stamp_sec'] == 123. and evidence['frame_id'] == 'camera'
    assert evidence['dictionary'] == 'DICT_ARUCO_ORIGINAL'
    assert evidence['image_width'] == evidence['image_height'] == 100
    assert evidence['detections'] == [{'id': 817, 'corners': detection()[0][1].tolist()}]


def test_repeated_ids_are_throttled_and_total_images_are_bounded(tmp_path, monkeypatch):
    clock = [10.]
    monkeypatch.setattr('tb4_mission.marker_debug.time.monotonic', lambda: clock[0])
    snapshots = MarkerSnapshots(tmp_path, limit=3)
    raw = np.full((100, 100), 255, dtype=np.uint8)
    try:
        assert not snapshots.submit(raw, [], {})
        assert snapshots.submit(raw, detection(), {})
        snapshots.future.result(timeout=5)
        assert not snapshots.submit(raw, detection(), {})
        # A different ID can be saved immediately; the same ID requires 5 s.
        assert snapshots.submit(raw, detection(42), {})
        snapshots.future.result(timeout=5)
        clock[0] += 5.
        assert snapshots.submit(raw, detection(), {})
        snapshots.future.result(timeout=5)
        clock[0] += 10.
        assert not snapshots.submit(raw, detection(255), {})
    finally:
        snapshots.close()
    assert len(list((tmp_path / 'marker_snapshots').glob('*-raw.png'))) == 3


def test_storage_error_is_reported_by_close(tmp_path):
    (tmp_path / 'marker_snapshots').write_text('not a directory')
    snapshots = MarkerSnapshots(tmp_path)
    assert snapshots.submit(np.zeros((100, 100, 3), dtype=np.uint8), detection(), {})
    with pytest.raises(OSError):
        snapshots.close()


def test_periodic_empty_samples_have_a_separate_budget_and_interval(tmp_path,monkeypatch):
    clock=[0.]
    monkeypatch.setattr('tb4_mission.marker_debug.time.monotonic',lambda: clock[0])
    snapshots=MarkerSnapshots(tmp_path,limit=1,empty_limit=2)
    raw=np.full((100,100),255,dtype=np.uint8)
    try:
        assert snapshots.submit(raw,[],{'sample_kind':'periodic_no_marker'},allow_empty=True)
        snapshots.future.result(timeout=5)
        assert not snapshots.submit(raw,[],{},allow_empty=True)
        clock[0]=15.
        assert snapshots.submit(raw,[],{},allow_empty=True)
        snapshots.future.result(timeout=5)
        clock[0]=30.
        assert not snapshots.submit(raw,[],{},allow_empty=True)
        # Empty frames cannot exhaust evidence reserved for actual decoded IDs.
        assert snapshots.submit(raw,detection(),{})
    finally:
        snapshots.close()
    metadata=json.loads((tmp_path/'marker_snapshots/0001.json').read_text())
    assert metadata['detections']==[] and metadata['sample_kind']=='periodic_no_marker'
