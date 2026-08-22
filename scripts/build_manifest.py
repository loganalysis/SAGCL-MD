"""Generate checksums for the public SAGCL-MD reproducibility files."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MANIFEST.sha256"
EXCLUDED = {"MANIFEST.sha256"}


def tracked_paths() -> list[Path]:
    output = subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=ROOT, text=False
    )
    return sorted(
        (ROOT / item.decode("utf-8") for item in output.split(b"\0") if item),
        key=lambda path: path.as_posix(),
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    entries: list[str] = []
    for path in tracked_paths():
        relative = path.relative_to(ROOT).as_posix()
        if relative in EXCLUDED:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Tracked file is missing: {relative}")
        entries.append(f"{sha256(path)}  {relative}")
    MANIFEST.write_text("\n".join(entries) + "\n", encoding="utf-8")
    print(f"Wrote {len(entries)} entries to {MANIFEST.name}")


if __name__ == "__main__":
    main()
