"""Send new drive results to the hosted site: zip them, attach the zip to the "site-data" release, redeploy.

    python3 scripts/publish_site_data.py [data folder]

Needs the GitHub CLI (gh) signed in to the repository's account. Code changes do not need this: a push is enough.
What it uploads is public, including the small camera pictures (Argoverse 2, CC BY-NC-SA 4.0).
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from build_site import drive_files

ROOT = Path(__file__).resolve().parent.parent


def gh(*args, check=True):
    return subprocess.run(["gh", *args], cwd=ROOT, check=check)


def main(data: Path):
    files = drive_files(data)
    assert any(f.name == "replay.json" for f in files), f"no prepared drive in {data}"
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "site-data.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(data / f, f.as_posix())
        print(f"{len(files)} files, {archive.stat().st_size / 1e6:.0f} MB")
        if gh("release", "view", "site-data", check=False).returncode:
            gh("release", "create", "site-data", "--title", "Data for the hosted replay", "--latest=false", "--notes",
               "Replay results and small camera pictures used by the website. Made from the Argoverse 2 Sensor "
               "Dataset (https://www.argoverse.org/av2.html), licensed CC BY-NC-SA 4.0.")
        gh("release", "upload", "site-data", str(archive), "--clobber")
    gh("workflow", "run", "ci.yml", "--ref", "main")
    print("uploaded; the site updates in a few minutes")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "data" / "av2").resolve())
