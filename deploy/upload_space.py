"""P10.2: upload the static DriftSense demo to its own Hugging Face Space (free).

Docker Spaces need a paid plan, so the Space is static: the dashboard built with
`npm run build:demo`, which plays back a recording of the real model
(`python -m driftsense.serve.record_demo`). Only ever touches the Space in SPACE_ID,
never any other Space of the account.

    uv run python deploy/upload_space.py              # dry run: lists what would be sent
    uv run python deploy/upload_space.py --upload --private   (or --public)

Log in once before uploading with `uv run hf auth login`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

SPACE_ID = "nanditha-lakkarsu/driftsense"

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "frontend" / "dist-demo"  # npm run build:demo
SPACE_CARD = ROOT / "deploy" / "space" / "README.md"  # uploaded as the Space's README.md
NEEDED = [
    "index.html",
    "demo/snapshot.json",
    "demo/replay_events.json",
    "demo/replay_events_reword.json",
    "demo/replay_events_new_message.json",
]


def check() -> list[Path]:
    missing = [f for f in NEEDED if not (SITE / f).exists()]
    if missing:
        raise SystemExit(
            f"static demo not built, missing {missing}: run record_demo, then npm run build:demo"
        )
    if not SPACE_CARD.exists():
        raise SystemExit(f"missing {SPACE_CARD}")
    return sorted(p for p in SITE.rglob("*") if p.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Upload DriftSense to {SPACE_ID}.")
    parser.add_argument("--upload", action="store_true", help="really upload (default: dry run)")
    visibility = parser.add_mutually_exclusive_group()
    visibility.add_argument("--public", action="store_true")
    visibility.add_argument("--private", action="store_true")
    args = parser.parse_args()

    files = check()
    size = sum(f.stat().st_size for f in files) + SPACE_CARD.stat().st_size
    print(f"Space: {SPACE_ID}")
    for f in files:
        print(f"  {f.relative_to(SITE).as_posix()}  ({f.stat().st_size / 1024:.0f} KB)")
    print(f"  README.md  <- {SPACE_CARD.relative_to(ROOT).as_posix()}")
    print(f"{len(files) + 1} files, {size / 1024 / 1024:.1f} MB")

    if not args.upload:
        print("Dry run only. Add --upload and --public or --private to send these files.")
        return
    if not (args.public or args.private):
        raise SystemExit("choose --public or --private")

    from huggingface_hub import HfApi

    api = HfApi()
    if api.whoami()["name"] != SPACE_ID.split("/")[0]:
        raise SystemExit("logged in as a different account: run `uv run hf auth login`")
    api.create_repo(
        SPACE_ID, repo_type="space", space_sdk="static", private=args.private, exist_ok=True
    )
    api.upload_folder(
        repo_id=SPACE_ID,
        repo_type="space",
        folder_path=SITE,
        delete_patterns=["assets/*"],  # drop old hashed bundles from earlier uploads
        commit_message="Deploy the DriftSense static demo",
    )
    api.upload_file(
        repo_id=SPACE_ID,
        repo_type="space",
        path_or_fileobj=SPACE_CARD,
        path_in_repo="README.md",
        commit_message="Space card",
    )
    print(f"Uploaded: https://huggingface.co/spaces/{SPACE_ID}")


if __name__ == "__main__":
    main()
