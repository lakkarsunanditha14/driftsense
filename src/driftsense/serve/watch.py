"""P8.3: watch the live stream in the terminal (until the dashboard exists in Phase 9).

Start the API first, then in a second terminal:
    uv run python -m driftsense.serve.watch --speed 600
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import websockets


async def watch(url: str) -> None:
    start = time.perf_counter()
    async with websockets.connect(url, max_size=2**22) as ws:
        ticks = 0
        async for message in ws:
            event = json.loads(message)
            clock = f"[{time.perf_counter() - start:5.1f}s]"
            if event["type"] == "tick":
                ticks += 1
                if ticks % 10 == 1:
                    print(
                        f"{clock} log time {event['log_time']}  lines {event['lines']:,}  "
                        f"blocks {event['blocks']:,}  alerts now {event['alerts']}"
                    )
            elif event["type"] == "session" and event["alert"] and event["final"]:
                truth = {1: "real anomaly", 0: "normal (false alarm)"}.get(event["label"], "?")
                print(
                    f"{clock} ALERT {event['block_id']}  score {event['score']:.1f}  "
                    f"[{truth}]  -> {event['top_lines'][0]['text'][:70]}"
                )
            elif event["type"] == "done":
                print(
                    f"{clock} DONE: {event['true_alerts']} real anomalies caught, "
                    f"{event['missed']} missed, {event['false_alerts']} false alarms "
                    f"(precision {event['precision']:.3f}, recall {event['recall']:.3f}); "
                    f"{event['normal_blocks_with_a_provisional_alert']} normal blocks had a "
                    "provisional alert that was later corrected."
                )
            elif event["type"] == "error":
                print("error:", event["detail"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch the DriftSense live stream.")
    parser.add_argument("--host", default="127.0.0.1:8000")
    parser.add_argument("--speed", type=float, default=600, help="log seconds per second")
    parser.add_argument("--idle-s", type=float, default=60)
    args = parser.parse_args()
    asyncio.run(watch(f"ws://{args.host}/ws/stream?speed={args.speed}&idle_s={args.idle_s}"))


if __name__ == "__main__":
    main()
