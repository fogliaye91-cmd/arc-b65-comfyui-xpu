#!/usr/bin/env python3
"""3-modality ComfyUI benchmark for Intel Arc Pro B65 (Image + Music + Video).

Uses ONLY native local models already present under /ai/models/comfyui:
  - image : Qwen-Image 2.1 Turbo INT8-ConvRot (1344x768, 8 steps, euler+ManualSigmas)
  - music : YuE2 3B INT8-ConvRot (60s, 16 steps, dpm_2/sgm_uniform)
  - video : MiniMax H3 FL2VA INT8-ConvRot + turbo_v4 LoRA (864x480, 65f, 6 steps, video+audio)

Reports server-side exact execution duration (execution_start -> execution_success)
and wall-clock duration, plus saves structured JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def post_json(host: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"{host}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(host: str, path: str) -> dict:
    with urllib.request.urlopen(f"{host}{path}", timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_image_wf(seed: int, label: str, quality: bool = False) -> dict:
    if quality:
        unet_name = "qwen_image_2.1_int8_convrot.safetensors"
        w, h, steps = 1536, 1024, 25
        return {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_bf16.safetensors", "type": "qwen_image", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
            "4": {"class_type": "TextEncodeQwenImage21", "inputs": {
                "clip": ["2", 0],
                "prompt": "A serene traditional East Asian pavilion overlooking misty mountains at golden sunrise, architectural concept art, ultra detailed, dramatic warm light.",
                "negative_prompt": "low quality, blurry, deformed",
                "resolution": 1536,
            }},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
            "6": {"class_type": "KSampler", "inputs": {
                "model": ["1", 0], "positive": ["4", 0], "negative": ["4", 1], "latent_image": ["5", 0],
                "seed": seed, "steps": steps, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
            }},
            "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 0]}},
            "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": f"bench/{label}"}},
        }
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_2.1_turbo_int8_convrot.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_bf16.safetensors", "type": "qwen_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
        "4": {"class_type": "TextEncodeQwenImage21", "inputs": {
            "clip": ["2", 0],
            "prompt": "A serene traditional East Asian pavilion overlooking misty mountains at golden sunrise, architectural concept art, ultra detailed, dramatic warm light.",
            "negative_prompt": "low quality, blurry, deformed",
            "resolution": 1024,
        }},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 1344, "height": 768, "batch_size": 1}},
        "6": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "7": {"class_type": "ManualSigmas", "inputs": {"sigmas": "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"}},
        "8": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["4", 1], "cfg": 1.0}},
        "9": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "10": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["9", 0], "guider": ["8", 0], "sampler": ["6", 0], "sigmas": ["7", 0], "latent_image": ["5", 0],
        }},
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
        "12": {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": f"bench/{label}"}},
    }


def build_music_wf(seed: int, label: str, seconds: float = 30.0, steps: int = 16) -> dict:
    style = "female vocal, dreamy synth pop, warm analog pads, gentle arpeggio, slow tempo 78 bpm, intimate, clean studio mix"
    lyrics = "[verse]\nCity lights are drifting down the rain\nSoft reflections glowing on the pane\n[chorus]\nHold the moment till the morning sky\nWatch the quiet echoes passing by"
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "yue2_3b_int8_convrot.safetensors"}},
        "2": {"class_type": "YuE2GenerateABC", "inputs": {
            "clip": ["1", 1], "style": style, "lyrics": lyrics, "seed": seed, "mode": "full",
            "max_abc_tokens": 512, "temperature": 1.0, "top_p": 0.9, "top_k": 30,
            "repetition_penalty": 1.05, "penalty_window": 64,
        }},
        "3": {"class_type": "YuE2GenerateMusic", "inputs": {
            "clip": ["1", 1], "style": style, "lyrics": lyrics, "abc": ["2", 0], "seed": seed,
            "mode": "full", "max_duration": seconds, "temperature": 1.0, "top_p": 0.9, "top_k": 30,
            "repetition_penalty": 1.05, "cfg_scale": 1.5,
        }},
        "4": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["3", 0]}},
        "5": {"class_type": "EmptyYuE2LatentAudio", "inputs": {"seconds": ["3", 1], "batch_size": 1}},
        "6": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["3", 0], "negative": ["4", 0], "latent_image": ["5", 0],
            "seed": seed, "steps": steps, "cfg": 1.0, "sampler_name": "dpm_2", "scheduler": "sgm_uniform", "denoise": 1.0,
        }},
        "7": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveAudio", "inputs": {"audio": ["7", 0], "filename_prefix": f"bench/{label}"}},
    }


def build_video_wf(seed: int, label: str, width: int = 864, height: int = 480, length: int = 65, steps: int = 6, use_lora: bool = True) -> dict:
    prompt = (
        "A serene wooden lantern floating slowly down a misty night river between mossy stones, "
        "warm candlelight reflecting gently on ripples, steady cinematic camera, ambient river water sounds."
    )
    model_ref = ["5", 0] if use_lora else ["1", 0]
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "MiniMax-H3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "type": "minimax", "device": "default",
        }},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "6": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["2", 0], "vae": ["3", 0], "prompt": prompt, "width": width, "height": height, "length": length,
        }},
        "7": {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": ["6", 0]}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "9": {"class_type": "BasicScheduler", "inputs": {"model": model_ref, "scheduler": "simple", "steps": steps, "denoise": 1.0}},
        "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "11": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["10", 0], "guider": ["7", 0], "sampler": ["8", 0], "sigmas": ["9", 0], "latent_image": ["6", 1],
        }},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
        "14": {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "audio": ["13", 0], "fps": 24.0}},
        "15": {"class_type": "SaveVideo", "inputs": {"video": ["14", 0], "filename_prefix": f"bench/{label}", "format": "auto", "codec": "auto"}},
    }
    if use_lora:
        wf["5"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": "minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors", "strength_model": 1.0,
        }}
    return wf


def run_once(host: str, wf: dict, timeout_s: int = 900) -> dict:
    t0 = time.monotonic()
    try:
        pid = post_json(host, "/prompt", {"prompt": wf, "client_id": "b65bench"})["prompt_id"]
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:2000]
        return {"ok": False, "error": f"HTTP {e.code}: {body}"}

    while True:
        if time.monotonic() - t0 > timeout_s:
            return {"ok": False, "error": f"timeout after {timeout_s}s", "prompt_id": pid}
        hist = get_json(host, f"/history/{pid}").get(pid)
        if hist:
            st = hist.get("status", {})
            sstr = st.get("status_str")
            if sstr in ("success", "error"):
                wall_s = time.monotonic() - t0
                msgs = {m[0]: m[1].get("timestamp") for m in st.get("messages", []) if isinstance(m, list) and len(m) == 2}
                exec_s = None
                if "execution_start" in msgs and "execution_success" in msgs:
                    exec_s = (msgs["execution_success"] - msgs["execution_start"]) / 1000.0
                return {
                    "ok": sstr == "success",
                    "prompt_id": pid,
                    "wall_s": round(wall_s, 3),
                    "exec_s": round(exec_s, 3) if exec_s is not None else round(wall_s, 3),
                    "status": sstr,
                    "error": None if sstr == "success" else str(st.get("messages", []))[:1000],
                }
        time.sleep(1.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:8299")
    ap.add_argument("--task", required=True, choices=["image", "music", "video"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--mode", default="speed", choices=["speed", "quality"])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    q = args.mode == "quality"
    if args.task == "image":
        wf = build_image_wf(args.seed, f"{args.label}_{args.mode}_image_s{args.seed}", quality=q)
    elif args.task == "music":
        wf = build_music_wf(args.seed, f"{args.label}_{args.mode}_music_s{args.seed}",
                            seconds=60.0 if q else 30.0, steps=32 if q else 16)
    else:
        wf = build_video_wf(args.seed, f"{args.label}_{args.mode}_video_s{args.seed}",
                            width=864, height=480, length=124 if q else 65, steps=16 if q else 6, use_lora=not q)

    res = run_once(args.host, wf, timeout_s=1800 if q else 900)
    res.update({"task": args.task, "mode": args.mode, "label": args.label, "seed": args.seed})
    line = json.dumps(res, ensure_ascii=False)
    print(line, flush=True)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
