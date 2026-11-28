"""CLI wrapper for the Pillow contact-sheet helper."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import stitch_contact_sheet  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    stitch_contact_sheet(
        [Path(path) for path in manifest["tiles"]],
        manifest["output"],
        labels=manifest.get("labels"),
        columns=manifest.get("columns", 2),
        tile_size=tuple(manifest["tile_size"]) if manifest.get("tile_size") else None,
    )


if __name__ == "__main__":
    main()
