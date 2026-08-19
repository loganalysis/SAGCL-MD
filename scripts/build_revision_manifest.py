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
    ROOT / "pyproject.toml",
    ROOT / "uv.lock",
    ROOT / "prepare.py",
    ROOT / "train.py",
    ROOT / "scripts",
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
        "artifact": "ijmlc-reviewer3-closure-v3",
        "release_tag": "ijmlc-revision-v3-reviewer3-closure",
        "protocol_commit": "a423120",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "files": files,
    }
    output = ROOT / "REVISION_ARTIFACT_MANIFEST.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    checksum_output = ROOT / "MANIFEST.sha256"
    checksum_output.write_text(
        "".join(f"{item['sha256']}  {item['path']}\n" for item in files),
        encoding="utf-8",
    )
    print(
        f"Wrote {output.name} and {checksum_output.name}: "
        f"{payload['file_count']} files, {payload['total_bytes']} bytes"
    )


if __name__ == "__main__":
    main()
