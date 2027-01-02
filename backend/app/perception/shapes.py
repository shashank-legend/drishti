"""What kind of vehicle it is, how big to draw it, and keeping two vehicles out of the same space.

The detector knows only photo classes (car, truck, bus), so pickups and large SUVs often come out as "truck".
Their height does not lie: box height x depth / focal length gives it to within a few tens of centimetres.
"""
from __future__ import annotations

import math
from statistics import median

# length, width, height in metres
SIZES = {"car": (4.4, 1.85, 1.5), "suv": (4.8, 1.95, 1.8), "pickup": (5.4, 2.0, 2.0),
         "truck": (7.5, 2.55, 3.3), "bus": (11.0, 2.55, 3.1)}
SUV_FROM, TRUCK_FROM = 1.72, 2.45      # estimated heights, chosen on the tuning drives


def vehicle_type(cls: str, heights) -> str:
    h = median(heights) if heights else None
    if cls == "bus":
        return "bus"
    if cls == "truck":
        return "truck" if h is None or h >= TRUCK_FROM else "pickup"
    return "suv" if h is not None and h >= SUV_FROM else "car"


def centre_from_near(x, y, heading, length, width):
    """A detection marks the nearest point of a body: the centre lies further along the line of sight."""
    r = max(math.hypot(x, y), 1.0)
    a = math.atan2(y, x) - heading
    half = min(abs(length / 2 / math.cos(a)) if abs(math.cos(a)) > 1e-6 else math.inf,
               abs(width / 2 / math.sin(a)) if abs(math.sin(a)) > 1e-6 else math.inf)
    return x * (1 + half / r), y * (1 + half / r)


def near_from_centre(cx, cy, heading, length, width):
    """The point of a body closest to our origin, given its centre: the inverse of centre_from_near."""
    c, s = math.cos(heading), math.sin(heading)
    along = min(max(-(cx * c + cy * s), -length / 2), length / 2)
    across = min(max(cx * s - cy * c, -width / 2), width / 2)
    return cx + along * c - across * s, cy + along * s + across * c


def _corners(o):
    c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
    return [(o["cx"] + c * i * o["l"] / 2 - s * j * o["w"] / 2, o["cy"] + s * i * o["l"] / 2 + c * j * o["w"] / 2)
            for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def overlap(a, b) -> bool:
    """Do two oriented rectangles {cx, cy, yaw, l, w} intersect? (separating axis test)"""
    pa, pb = _corners(a), _corners(b)
    for yaw in (a["yaw"], a["yaw"] + math.pi / 2, b["yaw"], b["yaw"] + math.pi / 2):
        ax, ay = math.cos(yaw), math.sin(yaw)
        qa, qb = [x * ax + y * ay for x, y in pa], [x * ax + y * ay for x, y in pb]
        if max(qa) <= min(qb) + 0.05 or max(qb) <= min(qa) + 0.05:
            return False
    return True


def separate(objs: list[dict]) -> list[dict]:
    """Vehicles are solid. `objs` come strongest first: a later one that sits on top of an earlier one is the
    same vehicle if their centres nearly coincide (dropped), otherwise it is moved apart."""
    placed, kept = [], []
    for o in objs:
        if o["g"] != "vehicle":
            kept.append(o)
            continue
        duplicate = False
        for _ in range(12):
            hit = next((p for p in placed if overlap(o, p)), None)
            if hit is None:
                break
            dx, dy = o["cx"] - hit["cx"], o["cy"] - hit["cy"]
            d = math.hypot(dx, dy)
            if d < 0.45 * min(o["l"], hit["l"]):
                duplicate = True
                break
            o["cx"] += 0.3 * dx / d
            o["cy"] += 0.3 * dy / d
        if not duplicate:
            placed.append(o)
            kept.append(o)
    return kept
