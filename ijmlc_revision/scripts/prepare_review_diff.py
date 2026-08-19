"""Generate a color-marked latexdiff source with continuous line numbers."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latexdiff", type=Path)
    args = parser.parse_args()
    executable = str(args.latexdiff) if args.latexdiff else shutil.which("latexdiff")
    if not executable:
        raise RuntimeError("latexdiff was not found; pass --latexdiff with its executable path")
    completed = subprocess.run(
        [executable, "--type=CFONT", str(args.old), str(args.new)],
        check=True,
        capture_output=True,
    )
    text = completed.stdout.decode("utf-8", errors="replace")
    begin_document = r"\begin{document}"
    if begin_document not in text:
        raise RuntimeError("latexdiff output has no document body")
    text = text.replace(
        begin_document,
        r"\usepackage[switch]{lineno}" + "\n\n" + begin_document + "\n" + r"\modulolinenumbers[1]" + "\n" + r"\linenumbers",
        1,
    )
    args.output.write_text(text, encoding="utf-8")
    print(f"Wrote marked, continuously line-numbered source: {args.output}")


if __name__ == "__main__":
    main()
