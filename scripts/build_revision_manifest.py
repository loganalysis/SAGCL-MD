"""Build the SHA-256 manifest for the IJMLC revision artifact."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TARGETS = [
    ROOT / "README_REVISION.md",
    ROOT / "DATA_CARD_REVISION.md",
    ROOT / "autoresearch" / "data" / "sagcl_revision_v2",
    ROOT / "autoresearch" / "data" / "streamspot_revision",
    ROOT / "ijmlc_revision",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_files():
    for target in TARGETS:
        candidates = [target] if target.is_file() else target.rglob("*")
        for path in candidates:
            if path.is_file() and "__pycache__" not in path.parts:
                yield path


def main() -> None:
    files = []
    for path in sorted(set(iter_files())):
        files.append(
            {
                "path": path.relative_to(ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    payload = {
        "artifact": "ijmlc-major-revision-v2",
        "release_tag": "ijmlc-revision-v2",
        "parent_revision": "1d36338475ca35121a9d2d3c0fe0d04971293d8c",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "files": files,
    }
    output = ROOT / "REVISION_ARTIFACT_MANIFEST.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output.name}: {payload['file_count']} files, {payload['total_bytes']} bytes")


if __name__ == "__main__":
    main()
