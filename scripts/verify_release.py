"""Verify that a checkout contains the expected public reproducibility files."""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "README.md",
    "RUN_COMMANDS.md",
    "MANIFEST.sha256",
    "reproducibility/artifacts/benchmark/splits.json",
    "reproducibility/artifacts/benchmark/sources.csv",
    "reproducibility/artifacts/benchmark/construction_ledger.json",
    "reproducibility/artifacts/benchmark/leakage_audit.json",
    "reproducibility/artifacts/benchmark/pair_ledger.csv",
)
FORBIDDEN_NAME = re.compile(
    r"(?:^|[/_.-])(reviewer|response_to_reviewers|cover[_-]?letter|"
    r"manuscript|submission|rebuttal|editor[_-]?letter|major[_-]?revision)(?:$|[/_.-])",
    re.IGNORECASE,
)
FORBIDDEN_SUFFIX = {".tex", ".pdf", ".docx"}
SENSITIVE_TEXT = re.compile(
    r"(?:BEGIN [A-Z ]*PRIVATE KEY|gh[pousr]_[A-Za-z0-9_]{20,}|"
    r"AKIA[0-9A-Z]{16}|(?:api[_-]?key|password)\s*[:=])",
    re.IGNORECASE,
)
WINDOWS_PATH = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\")


def tracked_paths() -> list[str]:
    output = subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=ROOT, text=False
    )
    return sorted(item.decode("utf-8") for item in output.split(b"\0") if item)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_manifest(errors: list[str]) -> None:
    manifest = ROOT / "MANIFEST.sha256"
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            continue
        try:
            expected, relative = line.split("  ", 1)
        except ValueError:
            errors.append(f"Malformed manifest entry at line {line_number}")
            continue
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            errors.append(f"Unsafe manifest path at line {line_number}: {relative}")
            continue
        path = ROOT / relative
        if not path.is_file():
            errors.append(f"Manifest path is missing: {relative}")
        elif sha256(path) != expected:
            errors.append(f"Checksum mismatch: {relative}")


def main() -> int:
    errors: list[str] = []
    for relative in REQUIRED:
        if not (ROOT / relative).is_file():
            errors.append(f"Required file is missing: {relative}")

    for relative in tracked_paths():
        path = ROOT / relative
        if FORBIDDEN_NAME.search(relative) or path.suffix.lower() in FORBIDDEN_SUFFIX:
            errors.append(f"Forbidden public file: {relative}")
            continue
        if path.stat().st_size > 10 * 1024 * 1024:
            errors.append(f"Unexpected large public file: {relative}")
            continue
        if path.suffix.lower() in {".json", ".md", ".py", ".toml", ".csv", ".txt", ".lock"}:
            content = path.read_text(encoding="utf-8", errors="ignore")
            if WINDOWS_PATH.search(content):
                errors.append(f"Windows path found: {relative}")
            if SENSITIVE_TEXT.search(content):
                errors.append(f"Sensitive value pattern found: {relative}")

    verify_manifest(errors)
    if errors:
        print("Release verification failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    print("Release verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
