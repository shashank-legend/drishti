"""Score prepared drives by set. Drives are split whole (never by frame) into tuning and test, listed in
data/av2/split.json: tune detection and distance logic on "tune" only, report "test".

    python av2_score.py ../../data/av2
"""
import json
import sys
from pathlib import Path

from av2_alerts import score_alerts
from av2_360 import score, score_motion, score_types


def main(root: Path):
    split = json.loads((root / "split.json").read_text())
    report = {}
    for name, drives in split.items():
        frames = [f for d in drives for f in json.loads((root / d / "drishti" / "replay.json").read_text())["frames"]]
        report[name] = {"drives": drives, "frames": len(frames), "all_7_cameras": score(frames), "motion": score_motion(frames), "types": score_types(frames),
                        "front_camera_only": score(frames, "ring_front_center")}
        total = {}
        for d in drives:          # per drive: a warning's future must not run into the next drive
            for k, v in score_alerts(json.loads((root / d / "drishti" / "replay.json").read_text())["frames"]).items():
                if k != "right_pct":
                    total[k] = total.get(k, 0) + v
        report[name]["warnings"] = {**total, "right_pct": round(100 * total["right"] / max(total["warnings"], 1), 1)}
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "docs" / "benchmark_av2.json"
    out.write_text(json.dumps(main(Path(sys.argv[1]).resolve()), indent=2) + "\n")
