#!/usr/bin/env python3
"""H3 turbo 6-step bench, core-nodes only so it runs on both stacks.

The production workflow uses ComfyUI-MiniMax-H3-Turbo's MiniMaxH3TurboLoRA /
MiniMaxH3TurboSampler, which the official omni image does not ship. This graph
uses only core ComfyUI nodes (LoraLoaderModelOnly + KSamplerSelect), so the
identical prompt JSON can be submitted to either server and the only variable
left is the runtime.

usage: h3_bench.py <label> <seed> [steps] [length] [w] [h] [host]
env:   H3_PROMPT_SUFFIX=...  appended to the prompt. Change it between runs: ComfyUI caches nodes by
                             input, so a new seed alone skips the text encoder and the model swap.
       H3_VIDEO_VAE=fp16|int8_convrot   H3_IMAGE=<file in ComfyUI/input>
"""
import argparse, json, os, sys, time

import comfy_client

ap = argparse.ArgumentParser(description="H3 turbo 6-step ComfyUI benchmark.")
ap.add_argument("label")
ap.add_argument("seed", type=int)
ap.add_argument("steps", nargs="?", type=int, default=6)
ap.add_argument("length", nargs="?", type=int, default=124)
ap.add_argument("w", nargs="?", type=int, default=480)
ap.add_argument("h", nargs="?", type=int, default=864)
ap.add_argument("host", nargs="?", default="http://127.0.0.1:8188")
args = ap.parse_args()

label  = args.label
seed   = args.seed
steps  = args.steps
length = args.length
W      = args.w
H      = args.h
HOST   = args.host

VAE   = os.environ.get("H3_VIDEO_VAE", "fp16")          # fp16 | int8_convrot
IMAGE = os.environ.get("H3_IMAGE", "cat.jpeg")          # first frame, a file in ComfyUI/input
BASE = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
LORA = "minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors"
PROMPT = (
    "寿司店柜台后，一只健壮的虎斑猫师傅站在高台后制作寿司，"
    "前爪是闭合的肉垫猫爪，四趾并排朝前，爪甲完全收进肉垫里，"
    "手腕到脚趾是一条完整连贯的毛茸茸弧线。"
    "猫爪用肉垫平面向下压实米饭，动作缓慢从容。"
    "固定机位，低视角微仰角，全景深清晰。"
    "环境音：案板轻响、食材摩擦声、店内细微环境声，没有配乐。"
) + os.environ.get("H3_PROMPT_SUFFIX", "")

wf = {
 "1":  {"class_type": "UNETLoader", "inputs": {"unet_name": BASE, "weight_dtype": "default"}},
 "5":  {"class_type": "LoraLoaderModelOnly",
        "inputs": {"model": ["1", 0], "lora_name": LORA, "strength_model": 1.0}},
 "2":  {"class_type": "CLIPLoader",
        "inputs": {"clip_name": "MiniMax-H3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                   "type": "minimax", "device": "default"}},
 "3":  {"class_type": "VAELoader", "inputs": {"vae_name": f"minimax_h3_video_vae_{VAE}.safetensors"}},
 "4":  {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
 "16": {"class_type": "LoadImage", "inputs": {"image": IMAGE, "upload": "image"}},
 "6":  {"class_type": "MiniMaxH3ImageToVideo",
        "inputs": {"clip": ["2", 0], "vae": ["3", 0], "first_frame": ["16", 0],
                   "prompt": PROMPT, "width": W, "height": H, "length": length}},
 "7":  {"class_type": "BasicGuider", "inputs": {"model": ["5", 0], "conditioning": ["6", 0]}},
 "8":  {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
 "9":  {"class_type": "BasicScheduler",
        "inputs": {"model": ["5", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
 "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
 "11": {"class_type": "SamplerCustomAdvanced",
        "inputs": {"noise": ["10", 0], "guider": ["7", 0], "sampler": ["8", 0],
                   "sigmas": ["9", 0], "latent_image": ["6", 1]}},
 "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
 "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
 "14": {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "audio": ["13", 0], "fps": 24.0}},
 "15": {"class_type": "SaveVideo",
        "inputs": {"video": ["14", 0], "filename_prefix": "bench/" + label,
                   "format": "auto", "codec": "auto"}},
}

t_submit = time.monotonic()
try:
    pid = comfy_client.submit_prompt(HOST, wf, client_id="h3bench", timeout=120)
    h = comfy_client.poll_history(
        HOST, pid, timeout_s=7200, poll_interval=3.0, request_timeout=60.0, start_time=t_submit
    )
except comfy_client.ComfyClientError as exc:
    comfy_client.emit_json_error(
        exc,
        fields={"label": label, "seed": seed, "steps": steps, "len": length, "res": f"{W}x{H}"},
    )

info = comfy_client.extract_execution_info(h)
# server-side timestamps: excludes client queue/poll jitter
srv = round(info.server_s, 1) if info.server_s is not None else None
err = [m[:300] for m in info.error_messages]
print(json.dumps({"label": label, "seed": seed, "status": info.status_str,
                  "server_s": srv, "wall_s": round(time.monotonic() - t_submit, 1),
                  "steps": steps, "len": length, "res": f"{W}x{H}", "err": err},
                 ensure_ascii=False), flush=True)
if not info.is_success:
    sys.exit(1)
