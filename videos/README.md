# Dashcam videos

Any `.mp4 / .mov / .avi / .mkv / .webm` file in this folder appears in the dashboard's source
dropdown. Camera settings per video live in `presets.json`.

No sample clips are included. Recorded test data now comes from Argoverse 2 (see the main README).

## Adding your own

Forward-facing camera, roughly level, daytime with traffic. Then add an entry to
`presets.json`: `hfov_deg` (most dashcams 80–110°, phones ~65°), `height_m`,
`horizon_ratio` (where the road meets the sky, 0 = top), `bottom_crop` (where the bonnet /
overlay text starts). The thin cyan line on the camera feed is the horizon in use.
