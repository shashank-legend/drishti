# Architecture

Drishti has two modes. The main one is **surround** (seven cameras); the **single-camera** dashboard works on any
dashcam video.

| | Surround (`/av360.html`) | Single camera (`/`) |
|---|---|---|
| Input | Argoverse 2 drive: 7 cameras, road map, vehicle pose | one dashcam video, or a simulation |
| Detector | YOLO26-medium, run once in advance | YOLO11-nano, live |
| Tracking | Kalman filter on the road, across cameras | ByteTrack + Kalman filter |
| Distance | mapped road height + object size | flat road + object size |
| Risk | ahead, beside and behind | mainly ahead |
| Speed and gear | from the recorded pose | estimated from the video |

## Live dashboard

```mermaid
flowchart LR
  A[Dashcam frame] --> B[YOLO11n + ByteTrack]
  B --> C[Monocular distance]
  C --> D[Kalman filter]
  D --> E[Risk model]
  A --> F[Lanes and self-calibration]
  A --> G[Ego motion, incl. reverse]
  F --> E
  G --> E
  E -->|WebSocket| H[Three.js 3D twin]
```

## Surround mode

```mermaid
flowchart LR
  A[7 ring cameras] --> B["YOLO26m, cached"]
  B --> C[Place on the mapped road]
  M[HD map + pose] --> C
  C --> D[Merge duplicates across cameras]
  D --> E["Kalman tracker: position, speed, identity"]
  E --> F["All-round risk: predict both paths 4 s"]
  F --> G[replay.json]
  G --> H["3D views: back, front, top, orbit"]
  L[Dataset labels] --> S[Accuracy score]
  G --> S
```

**Tracker** (`app/perception/tracker3d.py`): state `[x, y, vx, vy]` in city metres. Measurement noise is larger along
the viewing ray than across it. Confident detections are matched first and weak ones may only extend a track
(ByteTrack's idea), using the Hungarian method with a Mahalanobis gate. Tracks coast through 0.3 s without a sighting.

**Vehicle type and size** (`app/perception/shapes.py`): detector classes are photo classes, so pickups often come out
as "truck". The height worked out from each box separates car, SUV, pickup/van, truck and bus, and two vehicles are
never allowed to occupy the same space. Road edges are drawn as kerbs with pavements.

**Risk** (`app/reasoning/surround.py`): our car follows its speed and turn rate, each road user keeps its velocity,
and the outlines are rolled 4 s forward. Predicted contact within 1.5 s is danger, within 2 s caution. Extra cautions
cover a pedestrian or rider near a moving car, a vehicle closing in from the side, and anything behind while reversing.

Code: `backend/av2_360.py` (pipeline), `app/perception/tracker3d.py`, `app/reasoning/surround.py`, `backend/av2_tune.py` (settings), `backend/av2_score.py` (scores),
`frontend/src/av360.js` and `frontend/src/replay3d.js` (display).

## Accuracy of the surround mode

The drives are split whole: the detector and settings are chosen on two tuning drives and scored on two test drives.
Objects within 30 m, test drives:

| | Before (YOLO11n, nearest-neighbour) | Now (YOLO26m, Kalman tracker) |
|---|---|---|
| Labelled objects found | 71.2% | 76.1% |
| Detections that match a label | 79.9% | 86.3% |
| Median distance error | 0.88 m | 0.80 m |
| Mean speed error | 1.16 m/s | 0.56 m/s |
| Identity changes per 100 matches | 7.4 | 1.4 |
| Matched vehicles drawn as lorry or bus that really are large | 6.7% | 100% |

No network was trained. The gains depend on an HD map. Warnings are scored against the recording itself (`av2_alerts.py`): was that road user within 1.5 m of us in the
next 4 s? Shortening the caution horizon from 3 s to 2 s raised this from 36% (21 of 59) to 82% (18 of 22) on the
tuning drives. The test drives gave no correct warnings either way (0 of 12, then 0 of 5), so the gain is not yet
confirmed on unseen data.
