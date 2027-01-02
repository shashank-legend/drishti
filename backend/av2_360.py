"""360° replay from one Argoverse 2 drive: run the detector once on all 7 ring cameras, place every
object on the ground around the car, add the drive's map and exact ego speed, and score the result
against the dataset's 3D labels. The dashboard page av360.html only replays the result, so it is light.

    pip install pyarrow
    python av2_360.py ../../data/av2/20dd185d        # writes <drive>/drishti/

Data: Argoverse 2, CC BY-NC-SA 4.0 (non-commercial). Keep it out of the repository.
"""
from __future__ import annotations

import json
import sys
from bisect import bisect_left
from pathlib import Path

import cv2
import numpy as np
import pyarrow.feather as feather

from app.config import CONFIG
from app.perception.tracker3d import Tracker
from app.perception.shapes import SIZES, centre_from_near, near_from_centre, separate, vehicle_type
from app.reasoning.surround import SHAPE, assess_surround

CAMS = ["ring_front_left", "ring_front_center", "ring_front_right", "ring_side_left",
        "ring_side_right", "ring_rear_left", "ring_rear_right"]
GROUND_Z = -0.33                     # road height in the ego frame (origin is on the rear axle)
HEIGHT = {"car": 1.6, "truck": 3.0, "bus": 3.2, "person": 1.7, "bicycle": 1.5, "motorcycle": 1.5}
GROUP = {"car": "vehicle", "truck": "vehicle", "bus": "vehicle", "person": "person",
         "bicycle": "two-wheeler", "motorcycle": "two-wheeler"}
GT_GROUP = {**dict.fromkeys(["REGULAR_VEHICLE", "LARGE_VEHICLE", "BOX_TRUCK", "TRUCK", "TRUCK_CAB", "BUS",
                             "SCHOOL_BUS", "ARTICULATED_BUS", "VEHICULAR_TRAILER"], "vehicle"),
            **dict.fromkeys(["PEDESTRIAN", "OFFICIAL_SIGNALER"], "person"),
            **dict.fromkeys(["BICYCLE", "MOTORCYCLE", "BICYCLIST", "MOTORCYCLIST"], "two-wheeler")}
SCORE_RANGE = 30.0                   # metres
RAW_CONF = 0.2                       # detections are cached from this confidence up

# Placement settings. Chosen with av2_tune.py on the TUNING drives only (data/av2/split.json).
DETECTOR = str(Path(__file__).parent / "weights" / "yolo26" / "yolo26m.pt")

PARAMS = {
    "conf": 0.2,             # minimum detector confidence
    "terrain": True,         # intersect with the map's ground-height raster instead of a flat plane
    "size_weight": 0.25,     # trust in the size prior relative to the ground contact
    "height_scale": 1.0,     # scales the assumed object heights
    "drop_side_cut": False,  # ignore boxes cut off by the left / right image edge
    "gap_min": 3.5,          # two cameras' detections closer than this are one object (metres) ...
    "gap_k": 0.08,           # ... or closer than this fraction of the distance
    "high_conf": 0.6,        # detections this confident may start a track
    "confirm_hits": 2,       # ... shown after this many sightings
    "coast_s": 0.3,          # a confirmed track survives this long unseen
    "large_conf": 0.2,       # minimum confidence for a truck or bus
    "noise_scale": 2.0,      # trust in a single measurement (higher = smoother tracks)
}


def table(path):
    return feather.read_table(path).to_pylist()


def rot(q):
    w, x, y, z = q["qw"], q["qx"], q["qy"], q["qz"]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def nearest(sorted_values, v):
    i = bisect_left(sorted_values, v)
    return min(sorted_values[max(i - 1, 0):i + 1], key=lambda s: abs(s - v))


class Terrain:
    """Ground height from the drive's map raster, in city coordinates."""

    def __init__(self, folder: Path):
        sim = json.loads(next(folder.glob("*img_Sim2_city.json")).read_text())
        self.R, self.t, self.s = np.array(sim["R"]).reshape(2, 2), np.array(sim["t"]), sim["s"]
        self.z = np.load(next(folder.glob("*ground_height_surface*.npy"))).astype(float)

    def height(self, xy):
        col, row = np.round(self.s * (self.R @ xy + self.t)).astype(int)
        inside = 0 <= row < self.z.shape[0] and 0 <= col < self.z.shape[1]
        return float(self.z[row, col]) if inside and np.isfinite(self.z[row, col]) else None


def ground_depth(cam, ray, pose, terrain):
    """Depth along `ray` to the road: a flat plane, or the mapped terrain (walked out along the ray)."""
    t = cam["t"]
    flat = (GROUND_Z - t[2]) / ray[2] if ray[2] < -1e-3 else None
    if terrain is None:
        return flat
    R_city, origin = pose
    start, step = origin + R_city @ t, R_city @ ray
    lo = 0.0
    for d in np.arange(1.0, 90.0, 1.0):
        p = start + d * step
        h = terrain.height(p[:2])
        if h is None:
            return flat
        if p[2] <= h:
            above = (start + lo * step)
            gap_lo = above[2] - (terrain.height(above[:2]) or h)
            return float(lo + (d - lo) * gap_lo / max(gap_lo + h - p[2], 1e-6))
        lo = d
    return flat


def locate(cls, box, cam, img_h, pose, terrain, params):
    """Box -> (x forward, y left) on the ground, from the ground contact ray and the size prior."""
    x1, y1, x2, y2 = box
    R, t, K = cam["R"], cam["t"], cam["K"]
    ray = R @ np.array([((x1 + x2) / 2 - K["cx_px"]) / K["fx_px"], (y2 - K["cy_px"]) / K["fy_px"], 1.0])
    size = K["fy_px"] * HEIGHT[cls] * params["height_scale"] / max(y2 - y1, 1.0)   # depth along the optical axis
    ground = ground_depth(cam, ray, pose, terrain)
    if ground is None or ground <= 0:
        depth = size
    elif y2 > img_h - 4:             # cut off by the image edge: both cues read too far
        depth = min(ground, size)
    else:
        wg = 1.0 / (0.08 * ground * (1 + ground / 20)) ** 2
        ws = params["size_weight"] / (0.15 * size) ** 2
        depth = (wg * ground + ws * size) / (wg + ws)
    p = t + depth * ray
    whole = y1 > 4 and y2 < img_h - 4
    high = (y2 - y1) * ground / K["fy_px"] if whole and ground and 0 < ground < 45 else None
    return float(p[0]), float(p[1]), None if high is None else float(high)


def dedupe(found, params):
    """Neighbouring cameras overlap: keep the most confident of two detections at the same spot."""
    kept = []
    for d in sorted(found, key=lambda d: -d["conf"]):
        gap = max(params["gap_min"], params["gap_k"] * np.hypot(d["x"], d["y"]))
        if not any(k["g"] == d["g"] and k["cam"] != d["cam"] and np.hypot(k["x"] - d["x"], k["y"] - d["y"]) < gap
                   for k in kept):
            kept.append(d)
    return kept


def footprint_near(a):
    """Nearest point of a labelled box to the car: what a camera's ground contact actually sees."""
    R = rot(a)[:2, :2]
    centre = np.array([a["tx_m"], a["ty_m"]])
    local = R.T @ -centre
    half = np.array([a["length_m"], a["width_m"]]) / 2
    return centre + R @ np.clip(local, -half, half)


def score_motion(frames):
    """Speed error of matched road users, and how often a labelled object changes track id."""
    errors, moving, last, switches, pairs = [], [], {}, 0, 0
    for f in frames:
        used = set()
        for g in f["gt"]:
            r = np.hypot(g["x"], g["y"])
            if r > SCORE_RANGE:
                continue
            options = [(np.hypot(d["x"] - g["nx"], d["y"] - g["ny"]), i) for i, d in enumerate(f["objs"])
                       if i not in used and d["g"] == g["g"]]
            if not options or min(options)[0] >= max(2.5, 0.2 * r):
                continue
            i = min(options)[1]
            used.add(i)
            d = f["objs"][i]
            if g["speed"] is not None:
                errors.append(abs(d["speed"] - g["speed"]))
                if g["speed"] > 1:
                    moving.append(abs(d["speed"] - g["speed"]))
            pairs += 1
            if g["uid"] in last and last[g["uid"]] != d["id"]:
                switches += 1
            last[g["uid"]] = d["id"]
    return {"speed_error_ms": round(float(np.mean(errors)), 2), "moving_speed_error_ms": round(float(np.mean(moving)), 2),
            "id_switches_per_100": round(100 * switches / max(pairs, 1), 2)}


def score_types(frames):
    """Of the vehicles we matched to a label: how often do we get "large (lorry, bus)" versus "not large" right?"""
    right, lorries_right, lorries = 0, 0, 0
    total = 0
    for f in frames:
        for d in f["objs"]:
            if d["g"] != "vehicle" or np.hypot(d["x"], d["y"]) > SCORE_RANGE:
                continue
            r = max(2.5, 0.2 * float(np.hypot(d["x"], d["y"])))
            options = [(np.hypot(d["x"] - g["nx"], d["y"] - g["ny"]), i) for i, g in enumerate(f["gt"]) if g["g"] == "vehicle"]
            if not options or min(options)[0] >= r:
                continue
            truly = f["gt"][min(options)[1]]["h"] > 2.5
            said = d.get("type", d["cls"]) in ("truck", "bus")
            total += 1
            right += truly == said
            if said:
                lorries += 1
                lorries_right += truly
    return {"size_class_right_pct": round(100 * right / max(total, 1), 1),
            "drawn_as_lorry_that_are_pct": round(100 * lorries_right / max(lorries, 1), 1)}


def score(frames, only_cam=None):
    hit = total = right = shown = 0
    errors = []
    for f in frames:
        det = [d for d in f["objs"] if np.hypot(d["x"], d["y"]) < SCORE_RANGE and (only_cam is None or d["cam"] == only_cam)]
        used = set()
        for g in f["gt"]:
            r = np.hypot(g["nx"], g["ny"])
            if r >= SCORE_RANGE:
                continue
            total += 1
            options = [(np.hypot(d["x"] - g["nx"], d["y"] - g["ny"]), i) for i, d in enumerate(det)
                       if i not in used and d["g"] == g["g"]]
            if options and min(options)[0] < max(2.5, 0.2 * r):
                _, i = min(options)
                used.add(i)
                hit += 1
                errors.append(abs(np.hypot(det[i]["x"], det[i]["y"]) - r))
        right += len(used)
        shown += len(det)
    return {"labelled_objects": total, "found_pct": round(100 * hit / max(total, 1), 1),
            "correct_detections_pct": round(100 * right / max(shown, 1), 1),
            "median_distance_error_m": round(float(np.median(errors)), 2) if errors else None}


def detect(drive: Path, weights: str = DETECTOR):
    """The slow part, done once per drive: run the detector on every camera and cache raw boxes."""
    out = drive / "drishti"
    cache = out / f"raw_{Path(weights).stem}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from ultralytics import YOLO
    import torch

    torch.set_num_threads(3)             # keep the laptop cool; this runs once
    model = YOLO(weights)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    out.mkdir(exist_ok=True)
    images = {c: {int(p.stem): p for p in (drive / "sensors" / "cameras" / c).glob("*.jpg")} for c in CAMS}
    stamps = {c: sorted(images[c]) for c in CAMS}
    times = sorted({r["timestamp_ns"] for r in table(drive / "annotations.feather")})   # 10 Hz

    frames = []
    for n, ts in enumerate(times):
        boxes, shots = [], {}
        for c in CAMS:
            shot = nearest(stamps[c], ts)
            img = cv2.imread(str(images[c][shot]))
            shots[c] = f"{c}/{shot}.jpg"
            res = model.predict(img, imgsz=800, conf=RAW_CONF, classes=list(CONFIG.detector.classes),
                                agnostic_nms=True, device=device, verbose=False)[0]
            h, w = img.shape[:2]
            for cid, conf, box in zip(res.boxes.cls.int().tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist()):
                cls = model.names[cid]
                if cls not in GROUP:
                    continue
                if box[3] > h - 4 and box[2] - box[0] > 0.45 * w:
                    continue                  # our own bodywork, seen by the rear and side cameras
                boxes.append({"cam": c, "cls": cls, "conf": round(conf, 3), "box": [round(v, 1) for v in box],
                              "w": w, "h": h})
        frames.append({"ts": ts, "boxes": boxes, "shots": shots})
        if n % 20 == 0:
            print(f"{n}/{len(times)} frames", flush=True)
    cache.write_text(json.dumps(frames))
    return frames


def draw_thumbs(drive: Path, raw_frames, conf: float):
    """Small camera pictures for the page, with the boxes of the detector that was actually used."""
    out = drive / "drishti" / "thumbs"
    for frame in raw_frames:
        for cam, shot in frame["shots"].items():
            img = cv2.imread(str(drive / "sensors" / "cameras" / shot.split("/")[0] / shot.split("/")[1]))
            for b in frame["boxes"]:
                if b["cam"] == cam and b["conf"] >= conf:
                    x1, y1, x2, y2 = map(int, b["box"])
                    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 200, 60), 6)
            (out / cam).mkdir(parents=True, exist_ok=True)
            k = 360 / img.shape[1]
            cv2.imwrite(str(out / shot), cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 70])


def lane_segments(drive: Path, origin):
    """Every lane-boundary segment as arrays (start, step), for the direction of parked and slow vehicles."""
    raw = json.loads(next((drive / "map").glob("log_map_archive_*.json")).read_text())
    a, d = [], []
    for s in raw["lane_segments"].values():
        for side in ("left", "right"):
            pts = np.array([[p["x"], p["y"]] for p in s[f"{side}_lane_boundary"]]) - origin
            a.extend(pts[:-1])
            d.extend(np.diff(pts, axis=0))
    return np.array(a), np.array(d)


def lane_heading(lanes, p, ego_yaw):
    """City heading of the nearest lane line within 6 m, pointing the same general way as us."""
    a, d = lanes
    k = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
    dist = np.linalg.norm(p - a - d * k[:, None], axis=1)
    i = int(np.argmin(dist))
    return float(np.arctan2(d[i, 1], d[i, 0])) if dist[i] < 6 else ego_yaw


def build(drive: Path, raw_frames, params=PARAMS):
    """The cheap part: place cached boxes on the ground, track them and assess risk."""
    calib = drive / "calibration"
    intr = {r["sensor_name"]: r for r in table(calib / "intrinsics.feather")}
    cams = {r["sensor_name"]: {"R": rot(r), "t": np.array([r["tx_m"], r["ty_m"], r["tz_m"]]), "K": intr[r["sensor_name"]]}
            for r in table(calib / "egovehicle_SE3_sensor.feather") if r["sensor_name"] in CAMS}
    poses = {r["timestamp_ns"]: r for r in table(drive / "city_SE3_egovehicle.feather")}
    pose_ts = sorted(poses)
    labels = {}
    for r in table(drive / "annotations.feather"):
        labels.setdefault(r["timestamp_ns"], []).append(r)
    terrain = Terrain(drive / "map") if params["terrain"] else None

    origin = poses[pose_ts[0]]
    ox, oy = origin["tx_m"], origin["ty_m"]
    lanes = lane_segments(drive, np.array([ox, oy]))

    def pose_at(ts):
        p = poses[nearest(pose_ts, ts)]
        R = rot(p)
        return np.array([p["tx_m"] - ox, p["ty_m"] - oy]), float(np.arctan2(R[1, 0], R[0, 0]))

    def turn(yaw):
        return np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])

    # where every labelled object is over the ground, to know its true velocity
    truth = {}
    for ts, rows in labels.items():
        pos, yaw = pose_at(ts)
        for a in rows:
            truth.setdefault(a["track_uuid"], {})[ts] = pos + turn(yaw) @ np.array([a["tx_m"], a["ty_m"]])

    def true_velocity(uuid, ts):
        path = truth[uuid]
        near = sorted(t for t in path if abs(t - ts) <= 260_000_000)
        if len(near) < 3:
            return None
        return (path[near[-1]] - path[near[0]]) / ((near[-1] - near[0]) / 1e9)

    tracker = Tracker(high_conf=params["high_conf"], confirm_hits=params["confirm_hits"], coast_s=params["coast_s"],
                      noise_scale=params["noise_scale"])
    frames, memory, t0, last_ts = [], {}, raw_frames[0]["ts"], None
    for raw in raw_frames:
        ts = raw["ts"]
        dt = 0.1 if last_ts is None else max((ts - last_ts) / 1e9, 0.02)
        last_ts = ts
        pos, yaw = pose_at(ts)
        full = poses[nearest(pose_ts, ts)]
        pose3d = (rot(full), np.array([full["tx_m"], full["ty_m"], full["tz_m"]]))
        (before, yaw0), (after, yaw1) = pose_at(ts - 250_000_000), pose_at(ts + 250_000_000)
        span = max((nearest(pose_ts, ts + 250_000_000) - nearest(pose_ts, ts - 250_000_000)) / 1e9, 0.1)
        velocity = (after - before) / span
        yaw_rate = float(np.arctan2(np.sin(yaw1 - yaw0), np.cos(yaw1 - yaw0)) / span)
        speed = float(velocity @ np.array([np.cos(yaw), np.sin(yaw)]))        # signed: negative = reversing
        to_city = turn(yaw)

        found = [dict(d, box=(d["yaw"] + yaw, d["l"], d["w"])) for d in raw.get("found", [])]   # a 3D detector's own
        for b in raw.get("boxes", []):
            if b["conf"] < params["conf"]:
                continue
            if params["drop_side_cut"] and (b["box"][0] < 4 or b["box"][2] > b["w"] - 4):
                continue
            if b["cls"] in ("truck", "bus") and b["conf"] < params["large_conf"]:
                continue
            x, y, high = locate(b["cls"], b["box"], cams[b["cam"]], b["h"], pose3d, terrain, params)
            if GROUP[b["cls"]] == "vehicle" and high is not None and high > 4.6:
                continue                      # taller than any road vehicle: a wall or a hoarding
            if np.hypot(x, y) < 80:
                found.append({"cls": b["cls"], "g": GROUP[b["cls"]], "conf": b["conf"], "x": x, "y": y, "cam": b["cam"], "h": high})
        if "found" not in raw:
            found = dedupe(found, params)
        for d in found:
            d["city"] = pos + to_city @ np.array([d["x"], d["y"]])

        objs, alive, extra = [], {}, {}
        for t in sorted(tracker.step(found, dt, pos), key=lambda t: -t.hits):
            x, y = to_city.T @ (t.x[:2] - pos)
            reliable = t.hits >= 5 and float(np.sqrt(t.P[2, 2] + t.P[3, 3])) < 3.0
            v = t.x[2:] if reliable and np.linalg.norm(t.x[2:]) > 0.8 else np.zeros(2)
            vx, vy = to_city.T @ v
            seen = memory.get(t.id, {})
            if t.boxes:                       # a 3D detector says which way it faces, even when still or reversing
                recent = [b[0] for b in t.boxes[-5:]]
                city_heading = float(np.arctan2(np.sin(recent).sum(), np.cos(recent).sum()))
            elif np.linalg.norm(v) > 1.5:
                city_heading = float(np.arctan2(v[1], v[0]))
            elif "heading" in seen:
                city_heading = seen["heading"]
            else:
                city_heading = lane_heading(lanes, t.x[:2], yaw) if t.group != "person" else yaw
            heading = float(np.arctan2(np.sin(city_heading - yaw), np.cos(city_heading - yaw)))
            kind = vehicle_type(t.cls, t.heights) if t.group == "vehicle" else t.group
            length, width = SIZES[kind][:2] if t.group == "vehicle" else SHAPE[t.group]
            if t.boxes:                       # it tracks centres and measures the size
                length, width = (float(v) for v in np.median([b[1:] for b in t.boxes], axis=0))
                cx, cy = x, y
                x, y = near_from_centre(float(cx), float(cy), heading, length, width)
            else:
                cx, cy = centre_from_near(float(x), float(y), heading, length, width) if t.group == "vehicle" else (x, y)
            objs.append({"id": t.id, "cls": t.cls, "type": kind, "g": t.group, "conf": round(float(t.best_conf), 3),
                         "x": float(x), "y": float(y), "cx": float(cx), "cy": float(cy), "l": round(length, 2), "w": round(width, 2),
                         "vx": float(vx), "vy": float(vy), "speed": float(np.linalg.norm(v)), "yaw": heading,
                         "cam": t.cam, "coasted": t.missed > 0})
            extra[t.id] = (reliable, city_heading, seen)

        objs = separate(objs)                       # longest-tracked first: no two vehicles in one place
        for d in objs:
            reliable, city_heading, seen = extra[d["id"]]
            risk = assess_surround({**d, "x": d["cx"], "y": d["cy"], "heading": d["yaw"], "reliable": reliable},
                                   speed, yaw_rate)
            # an alert has to hold for two frames, unless contact is imminent
            rank = {"safe": 0, "caution": 1, "danger": 2}
            level = risk["level"]
            if rank[level] > rank[seen.get("raw", "safe")] and not (risk["ttc"] is not None and risk["ttc"] <= 0.8):
                level = seen.get("raw", "safe")
            d.update(level=level, risk=risk["risk"] if level != "safe" else 0.0, reason=risk["reason"])
            alive[d["id"]] = {"heading": city_heading, "raw": risk["level"]}
        memory = alive

        gt = []
        for a in labels[ts]:
            g = GT_GROUP.get(a["category"])
            if g and a["num_interior_pts"] > 0:
                near = footprint_near(a)
                tv = true_velocity(a["track_uuid"], ts)
                gt.append({"g": g, "h": a["height_m"], "uid": a["track_uuid"][:8], "speed": None if tv is None else round(float(np.linalg.norm(tv)), 2),
                           "x": a["tx_m"], "y": a["ty_m"], "nx": float(near[0]), "ny": float(near[1]),
                           "l": a["length_m"], "w": a["width_m"], "yaw": float(np.arctan2(rot(a)[1, 0], rot(a)[0, 0]))})
        frames.append({"t": round((ts - t0) / 1e9, 2), "pos": [float(pos[0]), float(pos[1])], "yaw": yaw,
                       "speed": round(speed, 2), "yaw_rate": round(yaw_rate, 4), "objs": objs, "gt": gt, "images": raw["shots"]})
    return frames, (ox, oy)


def inside(polys, p):
    """Is point p inside any of the drivable polygons? (ray casting)"""
    for a in polys:
        b = np.roll(a, -1, axis=0)
        cross = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
        if cross.any():
            x = a[cross, 0] + (p[1] - a[cross, 1]) * (b[cross, 0] - a[cross, 0]) / (b[cross, 1] - a[cross, 1])
            if (x > p[0]).sum() % 2:
                return True
    return False


def kerbs(drivable):
    """[x1, y1, x2, y2, nx, ny, width]: one metre pieces of road edge, outward normal and free pavement width."""
    polys = [np.array(a) for a in drivable]
    out = []
    for a in polys:
        for p, q in zip(a, np.roll(a, -1, axis=0)):
            length = float(np.linalg.norm(q - p))
            if length < 0.05:
                continue
            normal = np.array([-(q - p)[1], (q - p)[0]]) / length
            for k in range(int(np.ceil(length))):
                s0, s1 = p + (q - p) * k / np.ceil(length), p + (q - p) * (k + 1) / np.ceil(length)
                mid = (s0 + s1) / 2
                left, right = inside(polys, mid + 0.4 * normal), inside(polys, mid - 0.4 * normal)
                if left == right:
                    continue                  # a seam between two road polygons, not an edge
                n = -normal if left else normal
                width = next((w - 0.6 for w in (1.2, 1.8, 2.4, 3.0) if inside(polys, mid + w * n)), 2.4)
                out.append([round(float(v), 2) for v in (*s0, *s1, *n, width)])
    return out


def write_replay(drive: Path, frames, origin, detector: str, path: Path, **extra):
    """Map, frames and accuracy figures, as the page reads them."""
    ox, oy = origin
    raw = json.loads(next((drive / "map").glob("log_map_archive_*.json")).read_text())
    line = lambda pts: [[round(p["x"] - ox, 2), round(p["y"] - oy, 2)] for p in pts]
    road = {
        "drivable": [line(a["area_boundary"]) for a in raw["drivable_areas"].values()],
        "crossings": [line(c["edge1"] + c["edge2"][::-1]) for c in raw["pedestrian_crossings"].values()],
        "lanes": [{"pts": line(s[f"{side}_lane_boundary"]), "mark": s[f"{side}_lane_mark_type"]}
                  for s in raw["lane_segments"].values() for side in ("left", "right")],
    }
    road["kerbs"] = kerbs(road["drivable"])
    metrics = {"drive": drive.name, "range_m": SCORE_RANGE, "frames": len(frames),
               "detector": detector, **extra, "motion": score_motion(frames), "types": score_types(frames),
               "all_7_cameras": score(frames), "front_camera_only": score(frames, "ring_front_center")}
    for f in frames:
        for d in f["objs"]:
            for k in ("x", "y", "cx", "cy", "vx", "vy", "speed", "yaw"):
                d[k] = round(d[k], 2)
    path.write_text(json.dumps({"map": road, "frames": frames, "metrics": metrics}))
    return metrics


def main(drive: Path):
    out = drive / "drishti"
    found = detect(drive)
    draw_thumbs(drive, found, PARAMS["conf"])
    frames, origin = build(drive, found)
    others = {"models": ["far3d"]} if (out / "replay_far3d.json").exists() else {}
    metrics = write_replay(drive, frames, origin, Path(DETECTOR).stem, out / "replay.json", **others)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
