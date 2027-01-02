#!/usr/bin/env python3
"""Bench for the 2026-12 round's new models, wired like the official ComfyUI templates (core nodes only).

usage: newmodels_bench.py <kind> <label> <seed> [host]
kinds:
  h3img   MiniMax H3-Image t2i (image_minimax_h3_image_t2i): pruned INT8 ConvRot DiT, H3's 32B INT8 text encoder,
          H3-Image fp16 VAE, 6 steps, CFG 1, euler/simple. Size from H3I_MP (megapixels, default 4; template default 16).
  flux3   FLUX 3 Image Klein distilled t2i (image_flux3_klein_distilled_t2i): INT8 ConvRot DiT, qwen3vl 4B INT8 text
          encoder, flux2 VAE, 15 steps, CFG 1, er_sde/simple, 1024x1024.
  ace     ACE Music V1 Flash (audio_ace_music_flash): INT8 ConvRot checkpoint, Generate ABC (score + plan) ->
          TextEncodeAceMusicFlash -> 15 steps ab3/simple, 60 s.  <seed> is the KSampler seed;
          ACE_SONG_SEED (default 42, as in the template) seeds the ABC + text-encoder stage: change it for a new song.
The template's optional prompt upsampler (Qwen3.5 9B) is off by default there and is not used here.
env: NM_NODE_TIMES=1 also records per-node times over the websocket (node start -> next node start; KSampler split
     into setup = start -> first step, steps = first -> last step, tail) and adds "nodes" to the JSON line.
env: ACE_CAPTION_FILE / ACE_LYRICS_FILE / ACE_SECONDS replace the template's song for the ace kind.
env: ACE_VAE_TILE=<n> decodes ACE audio with VAEDecodeAudioTiled (tile n, overlap 64).
env: NM_PROMPT_SUFFIX appended to the image prompt (a new prompt defeats ComfyUI's cache: text encoder runs again).
Prompts and lyrics are read from the official template JSON (comfyui_workflow_templates_json, installed with ComfyUI;
run with ComfyUI's Python, e.g. inside the image: python /llm/benchmarks/newmodels_bench.py ...).
Prints one JSON line with the server-side time (execution_start -> success).
"""
import argparse, json, math, os, sys, time

import comfy_client

ap = argparse.ArgumentParser(description="ComfyUI benchmark for H3-Image, FLUX 3 Klein, and ACE Music V1 Flash.")
ap.add_argument("kind", choices=["h3img", "flux3", "ace"])
ap.add_argument("label")
ap.add_argument("seed", type=int)
ap.add_argument("host", nargs="?", default="http://127.0.0.1:8188")
args = ap.parse_args()

kind, label, seed = args.kind, args.label, args.seed
HOST = args.host

_TPL_DIR = None


def _templates():
    """The official template JSONs: NM_TEMPLATES, or the comfyui_workflow_templates_json package of this Python."""
    global _TPL_DIR
    if _TPL_DIR is not None:
        return _TPL_DIR
    if os.environ.get("NM_TEMPLATES"):
        _TPL_DIR = os.environ["NM_TEMPLATES"]
        return _TPL_DIR
    import importlib.util
    spec = importlib.util.find_spec("comfyui_workflow_templates_json")
    if spec is None or not spec.submodule_search_locations:
        comfy_client.die("comfyui_workflow_templates_json not found: run with ComfyUI's Python or set NM_TEMPLATES")
    _TPL_DIR = os.path.join(list(spec.submodule_search_locations)[0], "templates")
    return _TPL_DIR


def tpl_widget(name, node_id, idx=0):
    path = os.path.join(_templates(), f"{name}.json")
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except OSError as exc:
        comfy_client.die(f"failed to read template file {path}: {exc}")
    except json.JSONDecodeError as exc:
        comfy_client.die(f"invalid JSON in template file {path}: {exc}")
    try:
        return next(n for n in d["nodes"] if n["id"] == node_id)["widgets_values"][idx]
    except (KeyError, IndexError, StopIteration, TypeError) as exc:
        comfy_client.die(f"missing node {node_id} widget[{idx}] in template file {path}: {exc}")


def _read_text_file(env_name, path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError as exc:
        comfy_client.die(f"failed to read {env_name} ({path}): {exc}")


suffix = os.environ.get("NM_PROMPT_SUFFIX", "")
info = {}
if kind == "h3img":
    mp = float(os.environ.get("H3I_MP", "4"))
    side = int(math.sqrt(mp) * 1024) // 32 * 32
    prompt = tpl_widget("image_minimax_h3_image_t2i", 23) + suffix
    info = {"res": f"{side}x{side}", "steps": 6}
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_image_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "MiniMax-H3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_image_vae_fp16.safetensors"}},
        "5": {"class_type": "MiniMaxH3ImageConditioning", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt, "width": side, "height": side}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["5", 1],
              "seed": seed, "steps": 6, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "bench/" + label}},
    }
elif kind == "flux3":
    prompt = tpl_widget("image_flux3_klein_distilled_t2i", 18) + suffix
    info = {"res": "1024x1024", "steps": 15}
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux3-image-klein-int8-convrot.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_int8_convrot.safetensors", "type": "flux3", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
              "seed": seed, "steps": 15, "cfg": 1.0, "sampler_name": "er_sde", "scheduler": "simple", "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "bench/" + label}},
    }
elif kind == "ace":
    # ACE_CAPTION_FILE / ACE_LYRICS_FILE / ACE_SECONDS override the template's song (for listening tests)
    caption = _read_text_file("ACE_CAPTION_FILE", os.environ["ACE_CAPTION_FILE"]) if os.environ.get("ACE_CAPTION_FILE") else tpl_widget("audio_ace_music_flash", 2)
    lyrics = _read_text_file("ACE_LYRICS_FILE", os.environ["ACE_LYRICS_FILE"]) if os.environ.get("ACE_LYRICS_FILE") else tpl_widget("audio_ace_music_flash", 3)
    duration = float(os.environ.get("ACE_SECONDS") or tpl_widget("audio_ace_music_flash", 4))
    song = int(os.environ.get("ACE_SONG_SEED", "42"))
    info = {"seconds": duration, "steps": 15, "song_seed": song}
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ace_music_v1_flash_int8_convrot.safetensors"}},
        "6": {"class_type": "AceMusicFlashGenerateABC", "inputs": {"clip": ["1", 1], "caption": caption, "lyrics": lyrics, "duration": duration,
              "seed": song, "max_abc_tokens": 8192, "plan_mode": "generate", "plan_mode.plan_temperature": 1.0, "plan_mode.plan_top_k": 30,
              "plan_mode.plan_top_p": 0.9, "plan_mode.plan_repetition_penalty": 1.0, "plan_mode.plan_penalty_window": 0,
              "abc_temperature": 0.7, "abc_top_k": 30, "abc_top_p": 0.9, "abc_repetition_penalty": 1.005, "abc_penalty_window": 100, "loop_depth": 2}},
        "7": {"class_type": "TextEncodeAceMusicFlash", "inputs": {"clip": ["1", 1], "caption": caption, "lyrics": lyrics, "duration": duration,
              "seed": song, "use_abc": False, "plan_mode": "use supplied plan", "plan_mode.plan": ["6", 1], "abc": ["6", 0],
              "music_temperature": 1.0, "music_top_k": 100, "music_top_p": 0.95, "music_repetition_penalty": 1.2, "music_penalty_window": 50,
              "abc_temperature": 0.7, "abc_top_k": 30, "abc_top_p": 0.9, "abc_repetition_penalty": 1.005, "abc_penalty_window": 100, "loop_depth": 2}},
        "8": {"class_type": "EmptyAceMusicFlashLatentAudio", "inputs": {"seconds": ["7", 1], "batch_size": 1}},
        "9": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["7", 0]}},
        "10": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["7", 0], "negative": ["9", 0], "latent_image": ["8", 0],
               "seed": seed, "steps": 15, "cfg": 1.0, "sampler_name": "ab3", "scheduler": "simple", "denoise": 1.0}},
        "11": ({"class_type": "VAEDecodeAudioTiled", "inputs": {"samples": ["10", 0], "vae": ["1", 2], "tile_size": int(os.environ["ACE_VAE_TILE"]), "overlap": 64}}
               if os.environ.get("ACE_VAE_TILE") else {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["10", 0], "vae": ["1", 2]}}),
        "13": {"class_type": "SaveAudio", "inputs": {"audio": ["11", 0], "filename_prefix": "bench/" + label}},
    }
else:
    sys.exit("unknown kind " + kind)


events = []
client_id = None
if os.environ.get("NM_NODE_TIMES"):
    import asyncio, threading, uuid
    import aiohttp
    client_id = uuid.uuid4().hex; ready = threading.Event()

    async def _ws():
        async with aiohttp.ClientSession() as s:
            async with s.ws_connect(comfy_client.normalize_host(HOST).replace("http", "ws", 1) + "/ws?clientId=" + client_id, max_msg_size=0) as ws:
                ready.set()
                async for m in ws:
                    if m.type != aiohttp.WSMsgType.TEXT: continue
                    d = json.loads(m.data); dd = d.get("data") or {}
                    if d.get("type") in ("executing", "execution_cached", "progress", "execution_success"):
                        events.append((time.time(), d["type"], dd.get("node"), dd.get("value"), dd.get("max"), dd.get("nodes")))
    threading.Thread(target=lambda: asyncio.run(_ws()), daemon=True).start()
    ready.wait(15)


def node_times():
    if not events: return None
    out, cur, t_cur, steps = {}, None, None, {}
    for t, typ, node, val, mx, _ in events:
        if typ == "progress" and node is not None:
            steps.setdefault(node, []).append(t)
        if typ == "executing" or typ == "execution_success":
            if cur is not None:
                name = f"{cur}:{wf[cur]['class_type']}" if cur in wf else str(cur)
                out[name] = round(t - t_cur, 2)
                st = steps.get(cur)
                if st and len(st) > 1:
                    out[name + ".setup"] = round(st[0] - t_cur, 2); out[name + ".steps"] = round(st[-1] - st[0], 2)
                    out[name + ".tail"] = round(t - st[-1], 2)
            cur, t_cur = (node, t) if typ == "executing" else (None, None)
    cached = [e[5] for e in events if e[1] == "execution_cached"]
    if cached and cached[0]: out["cached"] = ",".join(cached[0])
    return out


t0 = time.monotonic()
try:
    pid = comfy_client.submit_prompt(HOST, wf, client_id=client_id, timeout=30)
    entry = comfy_client.poll_history(
        HOST, pid, timeout_s=3600, poll_interval=1.0, request_timeout=30.0, start_time=t0
    )
except comfy_client.ComfyClientError as exc:
    comfy_client.emit_json_error(
        exc,
        fields={"label": label, "kind": kind, "seed": seed, **info},
    )
if events: time.sleep(0.5)  # let the websocket thread see the last events
exec_info = comfy_client.extract_execution_info(entry)
srv = round(exec_info.server_s, 1) if exec_info.server_s is not None else None
print(json.dumps({"label": label, "kind": kind, "seed": seed, "status": exec_info.status_str, "server_s": srv,
                  "wall_s": round(time.monotonic() - t0, 1), **info, **({"nodes": node_times()} if events else {}),
                  "err": exec_info.format_error(max_msg_len=600)},
                 ensure_ascii=False), flush=True)
if not exec_info.is_success:
    sys.exit(1)
