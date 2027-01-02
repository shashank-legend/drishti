import math

import numpy as np
import pytest

from app.perception.tracker3d import Tracker
from app.reasoning.surround import assess_surround


def det(x, y, conf=0.9):
    return {"cls": "car", "g": "vehicle", "conf": conf, "city": np.array([x, y], float)}


def test_tracker_measures_speed_and_keeps_identity():
    rng, tr, ids = np.random.default_rng(0), Tracker(), set()
    for i in range(50):
        out = tr.step([det(20 + 0.8 * i + rng.normal(0, 0.3), 4 + rng.normal(0, 0.1))], 0.1, (0, 0))
        ids |= {t.id for t in out}
    assert len(ids) == 1
    assert abs(out[0].x[2] - 8.0) < 1.5 and abs(out[0].x[3]) < 1.0


def test_tracker_coasts_briefly_then_forgets():
    tr = Tracker(coast_s=0.3)
    for _ in range(3):
        tr.step([det(10, 0)], 0.1, (0, 0))
    assert len(tr.step([], 0.1, (0, 0))) == 1
    for _ in range(4):
        out = tr.step([], 0.1, (0, 0))
    assert out == []


def test_weak_detection_cannot_start_a_track():
    tr = Tracker()
    for _ in range(5):
        out = tr.step([det(10, 0, conf=0.3)], 0.1, (0, 0))
    assert out == []


def obj(x, y, vx=0.0, vy=0.0, g="vehicle", cls="car"):
    return {"g": g, "cls": cls, "x": x, "y": y, "vx": vx, "vy": vy, "heading": 0.0, "reliable": True}


def test_stopped_car_ahead_is_danger_when_close():
    a = assess_surround(obj(14, 0), ego_speed=8.0)
    assert a["level"] == "danger" and "ahead" in a["reason"]


def test_fast_car_from_behind_is_flagged():
    a = assess_surround(obj(-14, 0, vx=10.0), ego_speed=2.0)
    assert a["level"] in ("caution", "danger") and a["reason"].startswith("behind")


def test_next_lane_traffic_and_queues_are_safe():
    assert assess_surround(obj(2, 3.5, vx=8.0), ego_speed=8.0)["level"] == "safe"
    assert assess_surround(obj(7, 0), ego_speed=0.0)["level"] == "safe"


def test_reversing_towards_a_person():
    a = assess_surround(obj(-4, 0, g="person", cls="person"), ego_speed=-1.5)
    assert a["level"] in ("caution", "danger")


def test_far_off_contact_is_not_yet_a_warning():
    assert assess_surround(obj(24, 0), ego_speed=8.0)["level"] == "safe"       # about 2.5 s away
    assert assess_surround(obj(18, 0), ego_speed=8.0)["level"] == "caution"


def test_nearest_point_and_centre_agree():
    """A 3D detector gives centres; the page and scoring also need the point of the body closest to us."""
    from app.perception.shapes import near_from_centre

    assert near_from_centre(10.0, 0.0, 0.0, 4.0, 2.0) == pytest.approx((8.0, 0.0))       # ahead, same direction
    assert near_from_centre(0.0, 5.0, 0.0, 4.0, 2.0) == pytest.approx((0.0, 4.0))        # beside us
    assert near_from_centre(10.0, 0.0, math.pi / 2, 4.0, 2.0) == pytest.approx((9.0, 0.0))  # crossing
