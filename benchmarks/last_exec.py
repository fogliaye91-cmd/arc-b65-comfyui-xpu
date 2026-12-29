#!/usr/bin/env python3
"""Server-side seconds (execution_start -> execution_success/error) of the most recent prompt in /history."""
import argparse, os

import comfy_client

ap = argparse.ArgumentParser(description="Print server-side execution seconds of the most recent prompt in /history.")
ap.add_argument("host", nargs="?", default=os.environ.get("COMFY_HOST", "http://127.0.0.1:8188"))
args = ap.parse_args()

try:
    h = comfy_client.get_json(args.host, "/history?max_items=1", timeout=30)
except comfy_client.ComfyClientError as exc:
    comfy_client.die(exc.message, code=exc.exit_code)

if not h:
    print("no history")
else:
    for _, v in h.items():
        info = comfy_client.extract_execution_info(v)
        print(f"{info.server_s:.1f} s ({info.status_str})" if info.server_s is not None else "no timing")
