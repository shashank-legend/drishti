"""Choose the placement settings on the tuning drives only (data/av2/split.json). Test drives are never read.

    python av2_tune.py ../../data/av2 [detector weights]
"""
import json
import sys
from pathlib import Path

from av2_360 import DETECTOR, PARAMS, build, detect, score, score_motion

CHOICES = {"conf": [0.2, 0.25, 0.3, 0.4], "size_weight": [0.25, 0.5, 1.0], "gap_min": [2.5, 3.5, 4.5],
           "high_conf": [0.3, 0.4, 0.5, 0.6], "confirm_hits": [2, 3], "coast_s": [0.0, 0.2, 0.3, 0.6],
           "noise_scale": [0.5, 1.0, 2.0, 4.0], "large_conf": [0.2, 0.35, 0.5, 0.65]}


def main(root: Path, weights: str = DETECTOR):
    drives = json.loads((root / "split.json").read_text())["tune"]
    raw = {d: detect(root / d, weights) for d in drives}

    def evaluate(params):
        frames = [f for d in drives for f in build(root / d, raw[d], params)[0]]
        m = score(frames)
        found, real = m["found_pct"], m["correct_detections_pct"]
        f1 = 2 * found * real / (found + real)
        motion = score_motion(frames)
        # one F1 point = 0.2 m of distance error = 0.33 m/s of speed error = 0.5 identity switches per 100
        value = f1 - 5 * m["median_distance_error_m"] - 3 * motion["speed_error_ms"] - 2 * motion["id_switches_per_100"]
        return value, f1, {**m, **motion}

    best = dict(PARAMS)
    value, f1, m = evaluate(best)
    print(f"start  F1 {f1:.1f}  {m}", flush=True)
    for sweep in range(2):
        for key, options in CHOICES.items():
            for option in options:
                if option == best[key]:
                    continue
                trial = {**best, key: option}
                v, tf1, tm = evaluate(trial)
                if v > value + 0.2:              # ignore changes too small to mean anything
                    best, value = trial, v
                    print(f"keep {key}={option}  F1 {tf1:.1f}  {tm}", flush=True)
    print("best", json.dumps(best))
    print("tune", json.dumps(evaluate(best)[2]))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), *sys.argv[2:])
