#!/usr/bin/env python3
"""Print the OmniXPUStatus node's report (attention / INT8 routing counters of the running server).
The node has no inputs, so ComfyUI caches it: pass a different integer each call to force a rerun."""
import argparse, os, time

import comfy_client

ap = argparse.ArgumentParser(description="Print the OmniXPUStatus node report from a running ComfyUI server.")
ap.add_argument("n", nargs="?", type=int, default=None, help="Integer nonce to bypass ComfyUI node caching (default: current unix timestamp)")
ap.add_argument("--host", default=os.environ.get("COMFY_HOST", "http://127.0.0.1:8188"), help="ComfyUI server URL (default: COMFY_HOST or http://127.0.0.1:8188)")
args = ap.parse_args()

HOST = args.host
n = args.n if args.n is not None else int(time.time())
wf = {"1": {"class_type": "OmniXPUStatus", "inputs": {}},
      "2": {"class_type": "PreviewAny", "inputs": {"source": ["1", 0]}},
      "3": {"class_type": "PrimitiveInt", "inputs": {"value": n}},
      "4": {"class_type": "PreviewAny", "inputs": {"source": ["3", 0]}}}

try:
    pid = comfy_client.submit_prompt(HOST, wf, timeout=30)
    entry = comfy_client.poll_history(HOST, pid, timeout_s=15.0, poll_interval=0.5, request_timeout=30.0)
except comfy_client.ComfyClientError as exc:
    comfy_client.die(exc.message, code=exc.exit_code)

info = comfy_client.extract_execution_info(entry)
if not info.is_success:
    detail = info.format_error() or (f"status={info.status_str}" if info.status_str else "unknown error")
    comfy_client.die(f"OmniXPUStatus workflow failed: {detail}")

outputs = entry.get("outputs")
out = outputs.get("2", {}) if isinstance(outputs, dict) else {}
if isinstance(out, dict):
    for v in out.values():
        if isinstance(v, list):
            for s in v:
                print(s)
