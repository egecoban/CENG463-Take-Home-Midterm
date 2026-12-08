"""Download the two raw datasets and pin them with SHA-256 checksums.

Usage:
    python -m src.download_data            # download missing files, verify existing ones
    python -m src.download_data --verify   # only verify existing files against MANIFEST.json

The first download writes data/raw/MANIFEST.json (URL, UTC download time, size, SHA-256).
Later runs verify the local files against that manifest. The EPA file is updated by the
publisher, so a fresh download may differ: the archived copy in data/raw (shipped with the
submission) is the authoritative version for every reported result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from src.config import EPA_ZIP, MANIFEST, SUPPORT2_CSV

SOURCES = {
    "support2": {
        "url": "https://archive.ics.uci.edu/static/public/880/data.csv",
        "path": SUPPORT2_CSV,
        "description": "SUPPORT2 (UCI id 880; Vanderbilt Biostatistics, F. Harrell)",
    },
    "epa_vehicles": {
        "url": "https://www.fueleconomy.gov/feg/epadata/vehicles.csv.zip",
        "path": EPA_ZIP,
        "description": "U.S. EPA / DOE fuel economy data (fueleconomy.gov)",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib (course project)"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    tmp.replace(dest)


def zip_members(path: Path) -> list[dict]:
    with zipfile.ZipFile(path) as z:
        return [
            {"name": i.filename, "bytes": i.file_size,
             "modified": datetime(*i.date_time).isoformat()}
            for i in z.infolist()
        ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="verify only, never download")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    ok = True
    for key, src in SOURCES.items():
        path: Path = src["path"]
        if not path.exists():
            if args.verify:
                print(f"[MISSING] {key}: {path}")
                ok = False
                continue
            print(f"[DOWNLOAD] {key} <- {src['url']}")
            download(src["url"], path)

        digest = sha256(path)
        if args.verify and key not in manifest:
            print(f"[NO MANIFEST ENTRY] {key}: nothing to verify against.")
            ok = False
            continue
        if key in manifest:
            if manifest[key]["sha256"] == digest:
                print(f"[OK] {key}: sha256 matches manifest ({digest[:12]}...)")
            else:
                print(f"[MISMATCH] {key}: local {digest[:12]}... != manifest "
                      f"{manifest[key]['sha256'][:12]}... -- use the archived copy.")
                ok = False
        else:
            entry = {
                "description": src["description"],
                "url": src["url"],
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": digest,
                "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            if path.suffix == ".zip":
                entry["zip_members"] = zip_members(path)
            manifest[key] = entry
            print(f"[PINNED] {key}: sha256 {digest}")

    if not args.verify:  # verify mode is strictly read-only
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
