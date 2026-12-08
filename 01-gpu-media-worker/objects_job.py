"""Objects with Feelings as a batch Job (lesson 04 pattern): load the model once, make every image, stop.

Runs inside a Nebius Serverless AI Job on the course worker image (docker.io/mnrozhkov/santa-worker),
which has torch, diffusers 0.39 and transformers. The notebook passes this file and prompts.json to the
container with --inject-file. The bucket is mounted at /data, so everything written under --out is in S3.

Each image and metrics.json are written as soon as they exist, so a preempted run keeps what it made.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

MODELS = {
    # 32B transformer + 24B Mistral text encoder: ~113 GB in bf16, so an H200 (141 GB), not an H100 (80 GB)
    "flux2-dev": {"repo": "black-forest-labs/FLUX.2-dev", "pipeline": "Flux2Pipeline", "steps": 50, "guidance": 4.0},
    # 6B, 8 steps, fits anything from an L40S up; useful as a fast comparison
    "z-image-turbo": {"repo": "Tongyi-MAI/Z-Image-Turbo", "pipeline": "ZImagePipeline", "steps": 9, "guidance": 0.0},
}
# Only the diffusers folders: FLUX.2-dev also ships a 64 GB single-file copy of the transformer at the repo root.
ALLOW = ["model_index.json", "*/config.json", "*/*.json", "*/*.txt", "*/*.model", "*/*.jinja",
         "transformer/*.safetensors", "text_encoder/*.safetensors", "vae/*.safetensors"]

T0 = time.monotonic()


def log(msg: str) -> None:
    print(f"[{time.monotonic() - T0:7.1f} s] {msg}", flush=True)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), default="flux2-dev")
    ap.add_argument("--prompts", default="/job/prompts.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--guidance", type=float)
    a = ap.parse_args()

    spec = MODELS[a.model]
    steps = a.steps or spec["steps"]
    guidance = spec["guidance"] if a.guidance is None else a.guidance
    prompts = json.loads(Path(a.prompts).read_text())
    out = Path(a.out) / a.model
    out.mkdir(parents=True, exist_ok=True)

    import diffusers
    import torch
    from huggingface_hub import snapshot_download

    gpu = torch.cuda.get_device_name(0)
    metrics = {
        "model": spec["repo"], "started_at": now(), "status": "running",
        "settings": {"size": f"{a.size}x{a.size}", "seed": a.seed, "steps": steps, "guidance_scale": guidance},
        "env": {"gpu": gpu, "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
                "torch": torch.__version__, "cuda": torch.version.cuda, "diffusers": diffusers.__version__,
                "python": platform.python_version()},
        "download_s": None, "load_s": None, "latency_s": [], "assets": [],
    }
    write_json(out / "metrics.json", metrics)
    log(f"{gpu}, {metrics['env']['gpu_memory_gb']} GB | {spec['repo']} | {len(prompts)} prompts -> {out}")

    t = time.monotonic()
    local = snapshot_download(spec["repo"], allow_patterns=ALLOW, token=os.getenv("HF_TOKEN") or None)
    metrics["download_s"] = round(time.monotonic() - t, 1)
    size_gb = sum(f.stat().st_size for f in Path(local).rglob("*") if f.is_file()) / 1e9
    metrics["download_gb"] = round(size_gb, 1)
    log(f"downloaded {size_gb:.1f} GB in {metrics['download_s']} s")

    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    pipe = getattr(diffusers, spec["pipeline"]).from_pretrained(local, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    torch.cuda.synchronize()
    metrics["load_s"] = round(time.monotonic() - t, 1)
    metrics["load_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    log(f"model loaded in {metrics['load_s']} s, {metrics['load_vram_gb']} GB on the GPU")
    write_json(out / "metrics.json", metrics)

    for item in prompts:
        t = time.monotonic()
        image = pipe(
            prompt=item["prompt"], width=a.size, height=a.size, num_inference_steps=steps,
            guidance_scale=guidance, generator=torch.Generator("cuda").manual_seed(a.seed),
        ).images[0]
        torch.cuda.synchronize()
        dt = round(time.monotonic() - t, 3)
        path = out / f"{item['label']}.png"
        image.save(path, format="PNG")
        data = path.read_bytes()
        metrics["latency_s"].append(dt)
        metrics["assets"].append({"file": path.name, "bytes": len(data),
                                  "sha256": hashlib.sha256(data).hexdigest(), "prompt": item["prompt"]})
        metrics["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        write_json(out / "metrics.json", metrics)
        log(f"{item['label']:<34} {dt:6.2f} s")

    metrics.update(status="done", finished_at=now(), median_s=statistics.median(metrics["latency_s"]),
                   wall_s=round(time.monotonic() - T0, 1))
    write_json(out / "metrics.json", metrics)
    log(f"done: median {metrics['median_s']:.2f} s, peak VRAM {metrics['peak_vram_gb']} GB")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # the log is all we see from a Job: make the failure obvious
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise
    sys.exit(0)
