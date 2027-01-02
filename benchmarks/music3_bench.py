#!/usr/bin/env python3
"""MiniMax Music 3 bench, derived from ComfyUI's own audio_minimax_music_3 template.

The template's subgraph is expanded into a flat API graph. The text encoder stays on the
pruned bf16 checkpoint: its INT8 build is not faster on this card and changes the audio.

usage: music3_bench.py <label> <seed> [steps=30] [seconds=120] [host]
env:   M3_DIT=fp16|int8_convrot   M3_TE_SEED=<int>
"""
import argparse, json, os, sys, time

import comfy_client

ap = argparse.ArgumentParser(description="MiniMax Music 3 ComfyUI benchmark.")
ap.add_argument("label")
ap.add_argument("seed", type=int)
ap.add_argument("steps", nargs="?", type=int, default=30)
ap.add_argument("seconds", nargs="?", type=float, default=120.0)
ap.add_argument("host", nargs="?", default="http://127.0.0.1:8188")
args = ap.parse_args()

label = args.label
seed = args.seed
steps = args.steps
seconds = args.seconds
HOST = args.host
DIT = os.environ.get("M3_DIT", "fp16")              # fp16 | int8_convrot
TE_SEED = int(os.environ.get("M3_TE_SEED", "222"))  # change it to get a "new song": reruns the autoregressive token stage

GLOBAL_META = ("Global Metadata: Lo-fi hip-hop, chillhop. 78 BPM, D flat major, major scale "
               "with jazzy extensions. Laid-back and dreamy throughout, a gentle warm drift "
               "with a subtle late-night glow.")
LYRICS = ""

wf = {
 "1": {"class_type": "UNETLoader",
       "inputs": {"unet_name": f"minimax_music3_dit_{DIT}.safetensors", "weight_dtype": "default"}},
 "2": {"class_type": "CLIPLoader",
       "inputs": {"clip_name": "minimax_music3_text_encoder_pruned_bf16.safetensors",
                  "type": "minimax", "device": "default"}},
 "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_music3_dav.safetensors"}},
 "4": {"class_type": "MiniMaxMusic3TextEncode",
       "inputs": {"clip": ["2", 0], "caption": GLOBAL_META, "lyrics": LYRICS,
                  "seed": TE_SEED, "max_duration": seconds, "cfg_scale": 1.7, "top_k": 50}},
 "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
 "6": {"class_type": "EmptyMiniMaxMusic3LatentAudio",
       "inputs": {"seconds": seconds, "batch_size": 1}},
 "7": {"class_type": "KSampler",
       "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0],
                  "latent_image": ["6", 0], "seed": seed,
                  "steps": steps, "cfg": 1.7, "sampler_name": "euler",
                  "scheduler": "simple", "denoise": 1.0}},
 "8": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
 "9": {"class_type": "SaveAudio",
       "inputs": {"audio": ["8", 0], "filename_prefix": "bench/" + label}},
}

t0 = time.monotonic()
try:
    pid = comfy_client.submit_prompt(HOST, wf, client_id="music3bench", timeout=120)
    h = comfy_client.poll_history(
        HOST, pid, timeout_s=7200, poll_interval=5.0, request_timeout=60.0, start_time=t0
    )
except comfy_client.ComfyClientError as exc:
    comfy_client.emit_json_error(
        exc,
        fields={"label": label, "seed": seed, "steps": steps, "seconds": seconds},
    )

info = comfy_client.extract_execution_info(h)
srv = round(info.server_s, 1) if info.server_s is not None else None
err = [m[:400] for m in info.error_messages]
out = [f.get("filename") for o in (h.get("outputs") or {}).values() for f in (o.get("audio") or [])]
print(json.dumps({"label": label, "seed": seed, "status": info.status_str, "server_s": srv,
                  "steps": steps, "seconds": seconds, "files": out, "err": err}, ensure_ascii=False), flush=True)
if not info.is_success:
    sys.exit(1)
