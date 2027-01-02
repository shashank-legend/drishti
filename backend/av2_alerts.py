"""Are the warnings right? For every warning, did that road user really come close to our car in the next four
seconds of the recording? And of the close passes that really happened, how many were warned about?

    python av2_alerts.py ../../data/av2
"""
import json
import math
import sys
from pathlib import Path

from app.reasoning.surround import clearance

CLOSE, AHEAD = 1.5, 4.0       # metres, seconds


def score_alerts(frames) -> dict:
    gaps = [{g["uid"]: clearance(g["x"], g["y"], 0, 0, 0, g["yaw"], g["g"], (g["l"], g["w"])) for g in f["gt"]}
            for f in frames]
    alerts = right = 0
    passes, warned = set(), set()
    for i, f in enumerate(frames):
        later = [gaps[j] for j in range(i, len(frames)) if frames[j]["t"] - f["t"] <= AHEAD]
        low = {u: min(x.get(u, math.inf) for x in later) for u in gaps[i]}
        passes |= {u for u, now in gaps[i].items() if low[u] < 1.0 and low[u] < now - 0.5}     # got really close
        for o in f["objs"]:
            if o["level"] == "safe":
                continue
            reach = max(2.5, 0.2 * math.hypot(o["x"], o["y"]))
            options = [(math.hypot(o["x"] - g["nx"], o["y"] - g["ny"]), g["uid"]) for g in f["gt"] if g["g"] == o["g"]]
            uid = min(options)[1] if options and min(options)[0] < reach else None
            alerts += 1
            if uid is not None and low[uid] < CLOSE:
                right += 1
                warned.add(uid)
    return {"warnings": alerts, "right": right, "right_pct": round(100 * right / alerts, 1) if alerts else None,
            "close_passes": len(passes), "close_passes_warned": len(passes & warned)}


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    for name, drives in json.loads((root / "split.json").read_text()).items():
        total = {}
        for d in drives:
            r = score_alerts(json.loads((root / d / "drishti" / "replay.json").read_text())["frames"])
            for k in ("warnings", "right", "close_passes", "close_passes_warned"):
                total[k] = total.get(k, 0) + r[k]
        total["right_pct"] = round(100 * total["right"] / max(total["warnings"], 1), 1)
        print(name, total)
