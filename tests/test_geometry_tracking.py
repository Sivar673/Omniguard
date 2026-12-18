from omniguard.geometry import box_gap, iou, overlap_fraction, point_in_polygon
from omniguard.tracking import IoUTracker
from omniguard.types import Detection


def test_iou_and_overlap():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9
    assert overlap_fraction((0, 0, 2, 2), (0, 0, 10, 10)) == 1.0


def test_box_gap():
    assert box_gap((0, 0, 10, 10), (5, 5, 20, 20)) == 0
    assert box_gap((0, 0, 10, 10), (13, 14, 20, 20)) == 5.0


def test_point_in_polygon():
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), sq)
    assert not point_in_polygon((15, 5), sq)


def test_tracker_keeps_ids():
    t = IoUTracker()
    a = [Detection("person", 0.9, (0, 0, 10, 20)), Detection("person", 0.9, (100, 0, 110, 20))]
    t.update(a)
    ids = [d.track_id for d in a]
    b = [Detection("person", 0.9, (101, 1, 111, 21)), Detection("person", 0.9, (1, 0, 11, 20))]
    t.update(b)
    assert [d.track_id for d in b] == [ids[1], ids[0]]
    c = [Detection("person", 0.9, (300, 300, 310, 320))]
    t.update(c)
    assert c[0].track_id not in ids
