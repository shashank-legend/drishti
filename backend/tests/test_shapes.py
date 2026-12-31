import math

from app.perception.shapes import centre_from_near, overlap, separate, vehicle_type


def car(x, y, l=4.4, w=1.85):
    return {"g": "vehicle", "cx": x, "cy": y, "yaw": 0.0, "l": l, "w": w}


def test_height_tells_pickup_from_truck():
    assert vehicle_type("truck", [1.9, 2.1]) == "pickup"
    assert vehicle_type("truck", [3.4]) == "truck"
    assert vehicle_type("car", [1.85]) == "suv"
    assert vehicle_type("car", []) == "car"


def test_centre_is_half_a_body_beyond_the_near_point():
    assert math.isclose(centre_from_near(10, 0, 0.0, 4.4, 1.85)[0], 12.2)
    assert math.isclose(centre_from_near(0, 5, 0.0, 4.4, 1.85)[1], 5.925)


def test_no_two_vehicles_share_space():
    out = separate([car(0, 0), car(3.0, 0.2)])
    assert len(out) == 2 and not overlap(*out)
    assert len(separate([car(0, 0), car(0.5, 0.1)])) == 1       # the same vehicle twice
