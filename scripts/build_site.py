"""Build the static 360° replay: the page plus the prepared drives. No server and no model are needed to view it.

    python3 scripts/build_site.py <data folder> <output folder>

The data folder holds <drive>/drishti/ (made by backend/av2_360.py) and optionally split.json.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
PAGE = ("av360.html", "style.css", "src/av360.js", "src/replay3d.js", "src/models.js")


def drive_files(data: Path):
    """What the page reads, as paths relative to the data folder. Nothing else in it is published."""
    files = [data / "split.json"] if (data / "split.json").exists() else []
    for replay in sorted(data.glob("*/drishti/replay.json")):
        out = replay.parent
        files += sorted(out.glob("replay*.json")) + sorted(out.glob("thumbs*/**/*.jpg"))
    return [f.relative_to(data) for f in files]


def build(data: Path, site: Path):
    files = drive_files(data)
    drives = sorted({f.parts[0] for f in files if f.name == "replay.json"})
    assert drives, f"no prepared drive in {data}"
    assert not site.exists() or (site / "api" / "drives").exists(), f"{site} exists and is not a built site"
    shutil.rmtree(site, ignore_errors=True)
    for name in PAGE:
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(FRONTEND / name, site / name)
    shutil.copy(FRONTEND / "av360.html", site / "index.html")
    shutil.copytree(FRONTEND / "brand", site / "brand")
    for f in files:
        (site / "av2" / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(data / f, site / "av2" / f)
    (site / "api").mkdir()
    (site / "api" / "drives").write_text(json.dumps(drives))      # what the server's /api/drives would answer
    size = sum(p.stat().st_size for p in site.rglob("*") if p.is_file())
    print(f"{site}: {len(drives)} drives, {size / 1e6:.0f} MB")


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
