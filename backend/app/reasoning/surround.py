"""Collision risk all around the car (ahead, beside and behind), for the 360° replay.

Our car follows its current speed and turn rate, every road user keeps its velocity, and both are rolled forward
together. Risk comes from when their outlines would touch, plus the cases that matter before any contact is
predicted: a road user close beside us, a pedestrian or rider near a moving car, something behind while reversing.

Frame: x forward, y left, metres, origin at our rear axle. Velocities are over the ground.
"""
from __future__ import annotations

import math

from .risk import VULNERABLE

EGO_BACK, EGO_FRONT, EGO_HALF_W = -1.0, 3.8, 1.0
SHAPE = {"vehicle": (4.4, 1.9), "two-wheeler": (1.8, 0.7), "person": (0.6, 0.6)}   # length, width
HORIZON, STEP = 4.0, 0.2
# seconds to contact. Further ahead than 2 s, straight-line guesses were mostly wrong (see av2_alerts.py)
TTC_DANGER, TTC_CAUTION = 1.5, 2.0


def zone(x: float, y: float) -> str:
    side = "left" if y > 1.6 else "right" if y < -1.6 else ""
    along = "ahead" if x > EGO_FRONT else "behind" if x < EGO_BACK else "beside"
    if along == "beside":
        return f"{side or 'beside'} side" if side else "beside"
    return f"{along} {side}".strip()


def clearance(cx, cy, ex, ey, eyaw, heading, group, size=None) -> float:
    """Gap between our rectangle (posed at ex, ey, eyaw) and a road user (three circles along its length)."""
    length, width = size or SHAPE[group]
    radius = width / 2
    best = math.inf
    for k in (-1, 0, 1):
        along = k * (length / 2 - radius)
        px, py = cx + along * math.cos(heading) - ex, cy + along * math.sin(heading) - ey
        lx = px * math.cos(eyaw) + py * math.sin(eyaw)
        ly = -px * math.sin(eyaw) + py * math.cos(eyaw)
        dx = max(EGO_BACK - lx, 0.0, lx - EGO_FRONT)
        dy = max(abs(ly) - EGO_HALF_W, 0.0)
        best = min(best, math.hypot(dx, dy) - radius)
    return best


def assess_surround(obj: dict, ego_speed: float, yaw_rate: float = 0.0) -> dict:
    """obj: {g, cls, x, y, vx, vy, heading, reliable}. Returns {level, risk, ttc, reason}."""
    x, y, g = obj["x"], obj["y"], obj["g"]
    vx, vy = (obj["vx"], obj["vy"]) if obj.get("reliable", True) else (0.0, 0.0)
    heading = obj.get("heading", 0.0)
    moving = abs(ego_speed) > 0.6
    size = (obj["l"], obj["w"]) if "l" in obj else None
    gap = clearance(x, y, 0.0, 0.0, 0.0, heading, g, size)

    ttc = None
    if obj.get("reliable", True):
        ex = ey = eyaw = 0.0
        for i in range(1, int(HORIZON / STEP) + 1):
            ex += ego_speed * math.cos(eyaw) * STEP
            ey += ego_speed * math.sin(eyaw) * STEP
            eyaw += yaw_rate * STEP
            t = i * STEP
            now = clearance(x + vx * t, y + vy * t, ex, ey, eyaw, heading, g, size)
            if now <= 0.2 and now < gap - 0.2:          # touching AND closer than it is now
                ttc = round(t, 1)
                break

    r = math.hypot(x, y) or 1.0
    closing = -((vx - ego_speed) * x + vy * y) / r        # + = the distance between us is shrinking
    where = zone(x, y)
    level, why = "safe", ""
    if ttc is not None and ttc <= TTC_DANGER:
        level, why = "danger", f"contact in {ttc:.1f} s"
    elif ttc is not None and ttc <= TTC_CAUTION:
        level, why = "caution", f"contact in {ttc:.1f} s"
    elif moving and obj["cls"] in VULNERABLE and gap < 1.5:
        level, why = "caution", f"{gap:.1f} m from us"
    elif moving and ego_speed > 0 and where in ("left side", "right side") and gap < 1.0 and closing > 0.5:
        level, why = "caution", "closing in from the side"
    elif ego_speed < -0.6 and x < EGO_BACK and abs(y) < 2.5 and gap < 5.0:
        level, why = "danger" if gap < 1.5 else "caution", f"behind while reversing, {max(gap, 0):.1f} m"

    risk = 0.0 if ttc is None else max(0.0, min(1.0, 1.0 - (ttc - TTC_DANGER) / (HORIZON - TTC_DANGER)))
    risk = max(risk, {"safe": 0.0, "caution": 0.45, "danger": 0.8}[level])
    reason = " · ".join(p for p in (where, f"closing {closing:.1f} m/s" if closing > 0.5 else "", why) if p)
    return {"level": level, "risk": round(risk, 2), "ttc": ttc, "reason": reason}
