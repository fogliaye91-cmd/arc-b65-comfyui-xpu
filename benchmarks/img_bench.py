#!/usr/bin/env python3
"""Text-to-image bench with core nodes only, wired like the official blueprints.

Krea-2 Turbo, 8 steps. (Qwen-Image 2.1 has its own script, q21_bench.py.)

usage: img_bench.py krea2 <label> <seed> [w=1024] [h=1024] [steps=8] [host]
env:   K2_QUANT=bf16|int8_convrot   IMG_PROMPT=... (change it to defeat ComfyUI's node cache)
Prints one JSON line with the server-side execution time (execution_start -> success).
"""
import argparse, json, os, sys, time

import comfy_client

ap = argparse.ArgumentParser(description="Text-to-image ComfyUI benchmark (Krea-2 Turbo).")
ap.add_argument("kind", choices=["krea2"])
ap.add_argument("label")
ap.add_argument("seed", type=int)
ap.add_argument("w", nargs="?", type=int, default=1024)
ap.add_argument("h", nargs="?", type=int, default=1024)
ap.add_argument("steps", nargs="?", type=int, default=8)
ap.add_argument("host", nargs="?", default="http://127.0.0.1:8188")
args = ap.parse_args()

kind, label, seed = args.kind, args.label, args.seed
W = args.w
H = args.h
HOST = args.host
Q = os.environ.get("K2_QUANT", "bf16")
PROMPT = os.environ.get("IMG_PROMPT",
    "A tabby cat sushi chef behind a wooden counter, pressing rice with a paw, warm lantern light, "
    "shallow depth of field, a small sign on the wall that reads \"OPEN\", photorealistic.")

steps = args.steps
wf = {
 "1": {"class_type": "UNETLoader", "inputs": {"unet_name": f"krea2_turbo_{Q}.safetensors", "weight_dtype": "default"}},
 "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_bf16.safetensors", "type": "krea2", "device": "default"}},
 "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
 "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": PROMPT}},
 "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
 "6": {"class_type": "EmptyLatentImage", "inputs": {"width": W, "height": H, "batch_size": 1}},
 "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0],
        "latent_image": ["6", 0], "seed": seed, "steps": steps, "cfg": 1.0,
        "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
 "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
 "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "bench/" + label}},
}
t0 = time.monotonic()
try:
    pid = comfy_client.submit_prompt(HOST, wf, timeout=30)
    entry = comfy_client.poll_history(
        HOST, pid, timeout_s=1800, poll_interval=1.0, request_timeout=30.0, start_time=t0
    )
except comfy_client.ComfyClientError as exc:
    comfy_client.emit_json_error(
        exc,
        fields={"label": label, "kind": kind, "seed": seed, "steps": steps, "res": f"{W}x{H}"},
    )

info = comfy_client.extract_execution_info(entry)
srv = round(info.server_s, 1) if info.server_s is not None else None
print(json.dumps({"label": label, "kind": kind, "seed": seed, "status": info.status_str, "server_s": srv,
                  "wall_s": round(time.monotonic() - t0, 1), "steps": steps, "res": f"{W}x{H}",
                  "err": info.format_error(max_msg_len=600)},
                 ensure_ascii=False), flush=True)
if not info.is_success:
    sys.exit(1)
