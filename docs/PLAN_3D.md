# Plan: real 3D detection with Far3D

Today each camera is searched for 2D boxes, and position, direction and size are then estimated. A multi-camera 3D
detector predicts them directly from all seven pictures.

## Checked (31 December 2026)

| Item | Finding |
|---|---|
| Model | [Far3D](https://github.com/megvii-research/Far3D), Apache 2.0, trained for Argoverse 2 cameras |
| Weights | `iter_82548.pth`, 1.09 GB, from the repository's v1.0 release |
| Published score | mAP 0.244, CDS 0.181 on the validation set (26 classes, up to 150 m) |
| Software it expects | Python 3.8, PyTorch 1.9 to 1.13, mmcv-full 1.6.0, mmdet3d 1.0.0rc6 |
| What Colab ships | Much newer (Python 3.12, PyTorch 2.x), so a separate old environment must be built |
| Free Colab GPU | Usually a T4 with 16 GB, not guaranteed |

Not checked: that the old environment builds on today's Colab, that the model fits on a T4, and how well it does
within 30 m on our drives.

## Data

The two tuning drives (`20dd185d`, `074d2237`) come from Argoverse's **training** set, so Far3D has seen them. Scores on
them would look better than they are. The two test drives (`1f434d15`, `0bae3b5e`) come from the validation set and are fair.

To tune the tracker for the new detector, two more validation drives are needed (about 450 MB each).

## Stages

1. **Can it run at all?** Build the environment in Colab and run one validation drive. Stop here if it does not build
   or fit; nothing in the project changes.
2. **Export.** Run the drives and save each frame's 3D boxes (class, position, size, direction, score) as a small JSON
   file. Download it to the laptop.
3. **Connect.** Feed those boxes to the existing tracker, risk logic and 3D page, in place of "2D box, then estimate".
   YOLO stays as the option for machines without a GPU.
4. **Compare.** Same measures as now, plus a new one for vehicle direction. Keep Far3D only if it wins on the
   validation drives that were not used for tuning.

## What it will and will not change

It should improve vehicle direction and size. It does not read lanes, draw buildings or run live on the laptop: the
page would replay results computed in Colab. Whether it also finds more objects is unknown until stage 4.

## Needed from the team

- A Google account to run [the stage 1 notebook](../notebooks/far3d_stage1.ipynb): upload it to Colab, pick a T4 GPU,
  Run all. It fetches the code, the weights (1.1 GB) and one validation drive itself; nothing else is uploaded.
- A yes to downloading two more validation drives, only if stage 1 passes.

Argoverse 2 is CC BY-NC-SA 4.0: non-commercial use, and do not republish the pictures.

## Stage 1 result: passed

One validation drive (`1f434d15`), vehicles within 30 m, matched if the centre is within 2 m. Raw Far3D boxes
(score 0.3, no tracking) against the current system:

| | Current system | Far3D |
|---|---|---|
| Vehicles found | 73.6% | 98.6% |
| Detections that are real | 64.7% | 88.2% |
| Median centre error | 0.98 m | 0.46 m |
| Median direction error (matched only) | 1.6° | 2.6° |

One drive only, and this measure is stricter than `benchmark_av2.json`, so the two must not be mixed.

## Stages 2 and 3: connected for one drive

```bash
cd backend && ./.venv-unix/bin/python av2_far3d.py ../../data/av2/<drive> <far3d_*.json from the notebook>
```

It writes `drishti/replay_far3d.json`; the page then offers a YOLO26 / Far3D menu for that drive. Far3D's boxes use
the same tracker and risk rules, keeping the model's own direction and size. No setting was tuned.

Drive `1f434d15` after tracking, scored like `benchmark_av2.json`:

| | YOLO26 (2D) | Far3D (3D) |
|---|---|---|
| Objects found | 66.5% | 81.6% |
| Detections that are real | 73.6% | 78.6% |
| Median distance error | 0.71 m | 0.35 m |
| Mean speed error | 1.31 m/s | 0.75 m/s |
| Id switches per 100 | 0.75 | 0.13 |

Warnings are not improved: each raised 3 on this drive, none followed by a close pass (there was none).
