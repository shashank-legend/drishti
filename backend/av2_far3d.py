"""Use a 3D detector's boxes (Far3D, run in Colab with notebooks/far3d_stage1.ipynb) in the 360° replay.

    python av2_far3d.py <drive folder> <far3d_*.json>

The boxes go through the same tracker, risk rules and page as the 2D detector's. The drive must already have been
prepared with av2_360.py. Settings below were not tuned on any drive.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from av2_360 import CAMS, PARAMS, build, detect, rot, score_motion, table, write_replay
from av2_alerts import score_alerts

SETTINGS = {**PARAMS, "conf": 0.3, "high_conf": 0.4}

# Far3D's categories -> the classes the tracker knows. Cones, signs, bollards and the like are left out.
CLASSES = {
    **dict.fromkeys(["REGULAR_VEHICLE"], "car"),
    **dict.fromkeys(["LARGE_VEHICLE", "BOX_TRUCK", "TRUCK", "TRUCK_CAB", "VEHICULAR_TRAILER"], "truck"),
    **dict.fromkeys(["BUS", "SCHOOL_BUS", "ARTICULATED_BUS"], "bus"),
    **dict.fromkeys(["PEDESTRIAN", "OFFICIAL_SIGNALER"], "person"),
    **dict.fromkeys(["BICYCLE", "BICYCLIST", "WHEELED_RIDER"], "bicycle"),
    **dict.fromkeys(["MOTORCYCLE", "MOTORCYCLIST"], "motorcycle"),
}
GROUP = {"car": "vehicle", "truck": "vehicle", "bus": "vehicle", "person": "person",
         "bicycle": "two-wheeler", "motorcycle": "two-wheeler"}
SAME_SPOT = {"vehicle": 1.5, "two-wheeler": 1.0, "person": 0.4}   # metres: a second box this close is a repeat


def cameras(drive: Path):
    intr = {r["sensor_name"]: r for r in table(drive / "calibration" / "intrinsics.feather")}
    return {r["sensor_name"]: (rot(r), np.array([r["tx_m"], r["ty_m"], r["tz_m"]]), intr[r["sensor_name"]])
            for r in table(drive / "calibration" / "egovehicle_SE3_sensor.feather") if r["sensor_name"] in CAMS}


def corners(b):
    """The eight corners of a box, in the ego frame."""
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    return np.array([[b["x"] + c * i * b["l"] / 2 - s * j * b["w"] / 2, b["y"] + s * i * b["l"] / 2 + c * j * b["w"] / 2,
                      b["z"] + k * b["h"] / 2] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])


def project(points, cam):
    """Ego points -> pixels and depths."""
    R, t, K = cam
    p = (points - t) @ R
    z = p[:, 2]
    d = np.maximum(z, 0.1)
    return np.stack([K["fx_px"] * p[:, 0] / d + K["cx_px"], K["fy_px"] * p[:, 1] / d + K["cy_px"]], 1), z


def best_camera(b, cams):
    """The camera that sees the box's centre nearest the middle of its picture."""
    def off(name):
        uv, z = project(np.array([[b["x"], b["y"], b["z"]]]), cams[name])
        K = cams[name][2]
        return abs(uv[0, 0] - K["cx_px"]) / K["cx_px"] if z[0] > 0.5 else np.inf
    return min(cams, key=off)


def detections(boxes, cams):
    found = []
    for b in sorted(boxes, key=lambda b: -b["score"]):
        cls = CLASSES.get(b["cat"])
        if cls is None or b["score"] < SETTINGS["conf"] or np.hypot(b["x"], b["y"]) >= 80:
            continue
        g = GROUP[cls]
        if any(f["g"] == g and np.hypot(f["x"] - b["x"], f["y"] - b["y"]) < SAME_SPOT[g] for f in found):
            continue
        found.append({**b, "cls": cls, "g": g, "conf": b["score"], "cam": best_camera(b, cams)})
    return found


def draw_thumbs(drive: Path, frames, cams):
    """The same small camera pictures as for the 2D detector, with these boxes on them."""
    out = drive / "drishti" / "thumbs_far3d"
    for f in frames:
        for cam, shot in f["shots"].items():
            img = cv2.imread(str(drive / "sensors" / "cameras" / shot))
            h, w = img.shape[:2]
            for b in f["found"]:
                uv, z = project(corners(b), cams[cam])
                if z.min() < 0.5:
                    continue
                (x1, y1), (x2, y2) = uv.min(0), uv.max(0)
                if x2 > 0 and x1 < w and y2 > 0 and y1 < h:
                    cv2.rectangle(img, (int(max(x1, 0)), int(max(y1, 0))), (int(min(x2, w)), int(min(y2, h))),
                                  (255, 200, 60), 6)
            (out / cam).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / shot), cv2.resize(img, None, fx=360 / w, fy=360 / w, interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 70])


def main(drive: Path, result: Path):
    far3d = json.loads(result.read_text())
    assert drive.name == far3d["log"][:len(drive.name)], f"those boxes are for drive {far3d['log'][:8]}"
    out = drive / "drishti"
    shots = {f["ts"]: f["shots"] for f in detect(drive)}                 # cached: the same pictures, per frame
    cams = cameras(drive)
    frames = [{"ts": f["ts"], "shots": shots[f["ts"]], "found": detections(f["boxes"], cams)} for f in far3d["frames"]]
    cv2.setNumThreads(2)                                                  # keep the laptop cool
    draw_thumbs(drive, frames, cams)
    replay, origin = build(drive, frames, SETTINGS)
    metrics = write_replay(drive, replay, origin, "far3d", out / "replay_far3d.json",
                           models=["far3d"], thumbs="thumbs_far3d")

    base = json.loads((out / "replay.json").read_text())                  # tell the page there is a second result
    base["metrics"]["models"] = ["far3d"]
    (out / "replay.json").write_text(json.dumps(base))

    for name, m, fr in (("current", base["metrics"], base["frames"]), ("far3d", metrics, replay)):
        print(name, json.dumps({"all": m["all_7_cameras"], "motion": score_motion(fr), "types": m["types"],
                                "warnings": score_alerts(fr)}))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
