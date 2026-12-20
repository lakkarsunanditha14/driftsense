"""P11.2: print docs/report/report.html to docs/report/DriftSense_report.pdf.

Uses a Chromium browser (Microsoft Edge or Google Chrome) in headless mode, so no extra
Python packages or LaTeX are needed.

Run from the repository root:
    uv run python docs/report/build_pdf.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "report.html"
OUTPUT = HERE / "DriftSense_report.pdf"

CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge",
    "google-chrome",
    "chromium",
]


def find_browser() -> str:
    for c in CANDIDATES:
        found = shutil.which(c) or (c if Path(c).is_file() else None)
        if found:
            return found
    sys.exit("No Edge or Chrome found: open report.html in a browser and print it to PDF.")


def main() -> None:
    cmd = [
        find_browser(),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUTPUT}",
        SOURCE.as_uri(),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    pages = OUTPUT.read_bytes().count(b"/Type /Page") - OUTPUT.read_bytes().count(b"/Type /Pages")
    print(f"wrote {OUTPUT.relative_to(HERE.parent.parent)} ({pages} pages)")


if __name__ == "__main__":
    main()
