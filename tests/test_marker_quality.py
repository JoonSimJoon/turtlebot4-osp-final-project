"""Replay real saved detections and reject degenerate candidate geometry."""
import pytest

cv2 = pytest.importorskip('cv2')
np = pytest.importorskip('numpy')
from tb4_mission.marker_geometry import valid_marker_quad, valid_marker_border, detect_original_markers


@pytest.mark.parametrize('corners', [
    [[11.,93.],[13.,92.],[19.,92.],[22.,93.]],  # Saved chair falsely decoded as ID 0.
    [[0.,0.],[1.,0.],[1.,1.],[0.,1.]],
    [[0.,0.],[20.,20.],[20.,0.],[0.,20.]],
    [[0.,0.],[20.,0.],[20.,float('nan')],[0.,20.]],
])
def test_unreliable_marker_geometry_is_rejected(corners):
    assert not valid_marker_quad(corners)


def test_oblique_real_id7_geometry_remains_valid():
    assert valid_marker_quad([[223.,142.],[239.,142.],[228.,168.],[214.,166.]])


def test_small_quad_and_partially_damaged_border_are_tolerated():
    assert valid_marker_quad([[0.,0.],[6.,0.],[6.,7.],[0.,7.]])
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    generator=getattr(cv2.aruco,'generateImageMarker',None) or cv2.aruco.drawMarker
    pixels=generator(dictionary,7,70)
    pixels[:10,20:50]=255  # Three damaged border cells; the previous limit was two.
    assert valid_marker_border(pixels, [[0.,0.],[69.,0.],[69.,69.],[0.,69.]])


@pytest.mark.parametrize('marker_id', [0,7,817,1023])
def test_filter_does_not_blacklist_legitimate_ids(marker_id):
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    generator=getattr(cv2.aruco,'generateImageMarker',None) or cv2.aruco.drawMarker
    image=np.full((200,200),255,dtype=np.uint8)
    image[30:170,30:170]=generator(dictionary,marker_id,140)
    assert [i for i,_ in detect_original_markers(image)] == [marker_id]


def test_false_striped_chair_edge_without_black_perimeter_is_rejected():
    pixels = np.zeros((70,70), dtype=np.uint8)
    pixels[:,:20] = 255  # Similar to saved false ID 0: bright strip through the border.
    assert not valid_marker_border(pixels, [[0.,0.],[69.,0.],[69.,69.],[0.,69.]])


def test_diagnostics_distinguish_opencv_decode_from_filter_rejection(monkeypatch):
    from tb4_mission import marker_geometry as module
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    generator=getattr(cv2.aruco,'generateImageMarker',None) or cv2.aruco.drawMarker
    image=np.full((200,200),255,dtype=np.uint8)
    image[30:170,30:170]=generator(dictionary,817,140)
    quality={}
    monkeypatch.setattr(module,'valid_marker_border',lambda *args: False)
    assert detect_original_markers(image,diagnostics=quality)==[]
    assert quality['decoded'][0]['id']==817
    assert quality['decoded'][0]['rejection']=='border'
