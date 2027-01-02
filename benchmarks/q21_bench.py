#!/usr/bin/env python3
"""Qwen-Image 2.1 text-to-image bench, wired like the official template (orig) and like
Viggle's README (viggle: unmerged LoRA -> QwenImage21Cache -> BasicGuider, ViggleTurboSigmas).

usage: q21_bench.py <orig|viggle> <label> <seed> [w=1280] [h=720] [steps] [host]
env:   Q21_QUANT=bf16|int8_convrot (default bf16)   Q21_CACHE=auto|gpu|cpu|off (KV cache device)   IMG_PROMPT=... (change to defeat the node cache)
"""
import argparse, json, os, sys, time

import comfy_client

ap = argparse.ArgumentParser(description="Qwen-Image 2.1 text-to-image ComfyUI benchmark.")
ap.add_argument("mode", choices=["orig", "viggle"])
ap.add_argument("label")
ap.add_argument("seed", type=int)
ap.add_argument("w", nargs="?", type=int, default=1280)
ap.add_argument("h", nargs="?", type=int, default=720)
ap.add_argument("steps", nargs="?", type=int, default=25)
ap.add_argument("host", nargs="?", default="http://127.0.0.1:8188")
args = ap.parse_args()

mode, label, seed = args.mode, args.label, args.seed
W = args.w
H = args.h
steps = args.steps
HOST = args.host
Q = os.environ.get("Q21_QUANT", "bf16")
CACHE = os.environ.get("Q21_CACHE", "auto")   # auto|gpu|cpu|off
PROMPT = os.environ.get("IMG_PROMPT",
    "A tabby cat sushi chef behind a wooden counter, pressing rice with a paw, warm lantern light, "
    "shallow depth of field, a small wooden sign on the wall that reads \"OPEN\", photorealistic.")
wf = {
 "1": {"class_type": "UNETLoader", "inputs": {"unet_name": f"qwen_image_2.1_{Q}.safetensors", "weight_dtype": "default"}},
 "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": f"qwen3vl_8b_{Q}.safetensors", "type": "qwen_image", "device": "default"}},
 "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
 "4": {"class_type": "TextEncodeQwenImage21", "inputs": {"clip": ["2", 0], "prompt": PROMPT, "negative_prompt": "", "resolution": 1024}},
 "6": {"class_type": "EmptyLatentImage", "inputs": {"width": W, "height": H, "batch_size": 1}},
 "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
 "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "bench/" + label}},
}
if mode == "orig":
    wf["5"] = {"class_type": "QwenImage21Cache", "inputs": {"model": ["1", 0], "device": CACHE, "dtype": "default"}}
    wf["7"] = {"class_type": "KSampler", "inputs": {"model": ["5", 0], "positive": ["4", 0], "negative": ["4", 1],
               "latent_image": ["6", 0], "seed": seed, "steps": steps, "cfg": 1.0,
               "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}}
else:
    wf["10"] = {"class_type": "ViggleTurboLora", "inputs": {"model": ["1", 0],
                "lora_name": "Qwen-Image-2.1-viggle-turbo-v0.3-6step-lora-r256.safetensors", "strength": 1.0}}
    wf["5"] = {"class_type": "QwenImage21Cache", "inputs": {"model": ["10", 0], "device": CACHE, "dtype": "default"}}
    wf["11"] = {"class_type": "BasicGuider", "inputs": {"model": ["5", 0], "conditioning": ["4", 0]}}
    wf["12"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    wf["13"] = {"class_type": "ViggleTurboSigmas", "inputs": {"latent": ["6", 0], "nodes": "1.0, 0.9375, 0.875, 0.75, 0.5, 0.25"}}
    wf["14"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    wf["7"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["14", 0], "guider": ["11", 0],
               "sampler": ["12", 0], "sigmas": ["13", 0], "latent_image": ["6", 0]}}
    steps = 6

t0 = time.monotonic()
try:
    pid = comfy_client.submit_prompt(HOST, wf, timeout=30)
    entry = comfy_client.poll_history(
        HOST, pid, timeout_s=1800, poll_interval=1.0, request_timeout=30.0, start_time=t0
    )
except comfy_client.ComfyClientError as exc:
    comfy_client.emit_json_error(
        exc,
        fields={"label": label, "mode": mode, "quant": Q, "seed": seed, "steps": steps, "res": f"{W}x{H}"},
    )

info = comfy_client.extract_execution_info(entry)
srv = round(info.server_s, 1) if info.server_s is not None else None
print(json.dumps({"label": label, "mode": mode, "quant": Q, "seed": seed, "status": info.status_str, "server_s": srv,
                  "steps": steps, "res": f"{W}x{H}",
                  "err": info.format_error(max_msg_len=700)},
                 ensure_ascii=False), flush=True)
if not info.is_success:
    sys.exit(1)
