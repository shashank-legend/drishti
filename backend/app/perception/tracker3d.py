"""Tracking on the ground plane, across all cameras: one Kalman filter per road user.

State [x, y, vx, vy] in city metres (constant velocity). Because tracks live on the ground and not in any one
image, an object keeps its identity when it passes from one camera to the next, and its velocity is its real
velocity over the road, not ours mixed in. Association follows ByteTrack's idea in metres: confident detections
are matched first, weak ones may only keep an existing track alive.
"""
from __future__ import annotations

from collections import Counter

import lap
import numpy as np

H = np.hstack([np.eye(2), np.zeros((2, 2))])
ACCEL = {"vehicle": 2.0, "two-wheeler": 2.0, "person": 0.8}   # how sharply each group changes velocity, m/s^2
GATE = 11.8                                                   # 2D chi-square, 99.7 %


def measurement_noise(xy, sensor_xy, scale: float = 1.0) -> np.ndarray:
    """A camera knows the direction well and the distance badly, more so far away."""
    ray = np.asarray(xy, float) - sensor_xy
    r = max(float(np.linalg.norm(ray)), 1.0)
    u = ray / r
    rot = np.array([u, [-u[1], u[0]]]).T
    return rot @ np.diag([(0.4 + 0.04 * r) ** 2, (0.25 + 0.01 * r) ** 2]) @ rot.T * scale


class Track:
    def __init__(self, tid: int, det: dict, R: np.ndarray):
        self.id, self.group = tid, det["g"]
        self.x = np.array([*det["city"], 0.0, 0.0])
        self.P = np.diag([R[0, 0], R[1, 1], 36.0, 36.0])
        self.hits, self.missed = 1, 0.0
        self.best_conf = det["conf"]
        self.classes = Counter({det["cls"]: det["conf"]})
        self.cam = det.get("cam")
        self.heights = [det["h"]] if det.get("h") else []
        self.boxes = [det["box"]] if det.get("box") else []   # (city yaw, length, width) from a 3D detector

    def predict(self, dt: float):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * ACCEL[self.group] ** 2

    def distance2(self, xy, R) -> float:
        y = xy - H @ self.x
        return float(y @ np.linalg.solve(H @ self.P @ H.T + R, y))

    def update(self, det: dict, R: np.ndarray, dt: float):
        y = det["city"] - H @ self.x
        K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + R)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P
        self.hits, self.missed = self.hits + 1, 0.0
        self.best_conf = max(self.best_conf, det["conf"])
        self.classes[det["cls"]] += det["conf"]
        self.cam = det.get("cam")
        if det.get("h"):
            self.heights = (self.heights + [det["h"]])[-30:]
        if det.get("box"):
            self.boxes = (self.boxes + [det["box"]])[-30:]

    @property
    def cls(self) -> str:
        return self.classes.most_common(1)[0][0]


class Tracker:
    def __init__(self, high_conf=0.4, confirm_hits=2, sure_conf=0.6, coast_s=0.3, noise_scale=1.0):
        self.high_conf, self.confirm_hits, self.sure_conf = high_conf, confirm_hits, sure_conf
        self.coast_s, self.noise_scale = coast_s, noise_scale
        self.tracks: list[Track] = []
        self.next_id = 1

    def _match(self, tracks, dets, noises, sensor_xy):
        if not tracks or not dets:
            return []
        cost = np.full((len(tracks), len(dets)), 1e6)
        for i, t in enumerate(tracks):
            for j, d in enumerate(dets):
                if t.group != d["g"]:
                    continue
                gap = np.linalg.norm(d["city"] - t.x[:2])
                if gap > max(3.0, 0.15 * np.linalg.norm(d["city"] - sensor_xy)):
                    continue
                m = t.distance2(d["city"], noises[j])
                if m < GATE:
                    cost[i, j] = m + gap
        _, rows, _ = lap.lapjv(cost, extend_cost=True, cost_limit=1e5)
        return [(i, int(j)) for i, j in enumerate(rows) if j >= 0 and cost[i, j] < 1e5]

    def step(self, dets: list[dict], dt: float, sensor_xy) -> list[Track]:
        """dets: {cls, g, conf, city: np.array([x, y])}. Returns the confirmed tracks."""
        sensor_xy = np.asarray(sensor_xy, float)
        for t in self.tracks:
            t.predict(dt)
            t.missed += dt
        noises = [measurement_noise(d["city"], sensor_xy, self.noise_scale) for d in dets]
        free_t, used_d = list(range(len(self.tracks))), set()
        for strong in (True, False):
            idx = [j for j, d in enumerate(dets) if (d["conf"] >= self.high_conf) == strong]
            pool = [self.tracks[i] for i in free_t]
            pairs = self._match(pool, [dets[j] for j in idx], [noises[j] for j in idx], sensor_xy)
            for i, j in pairs:
                pool[i].update(dets[idx[j]], noises[idx[j]], dt)
                used_d.add(idx[j])
            matched = {pool[i].id for i, _ in pairs}
            free_t = [i for i in free_t if self.tracks[i].id not in matched]
        for j, d in enumerate(dets):
            if j not in used_d and d["conf"] >= self.high_conf:
                self.tracks.append(Track(self.next_id, d, noises[j]))
                self.next_id += 1
        # unconfirmed tracks die on their first miss; confirmed ones coast through short occlusions
        self.tracks = [t for t in self.tracks
                       if t.missed <= (self.coast_s if self.confirmed(t) else 0.0) + 1e-6]
        return [t for t in self.tracks if self.confirmed(t)]

    def confirmed(self, t: Track) -> bool:
        return t.hits >= self.confirm_hits or t.best_conf >= self.sure_conf
