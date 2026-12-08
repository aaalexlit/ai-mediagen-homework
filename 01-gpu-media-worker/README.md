# Homework 1: GPU Media Worker

Module 1 of [Production AI Agents for Generative Media](https://github.com/DataTalksClub/production-ai-agents-for-media-generation) (DataTalks.Club × Nebius).

**Objects with Feelings**: ten everyday objects caught in a very human moment: a coffee mug dreading Monday, a toaster in love, a phone panicking at 1% battery.
I like how a face and one feeling turn a boring object into a character. It's also a game: guess what each object feels.
In Homework 3 the object can come from a kid's wishlist, excited to meet them.

I ran it twice with the same ten prompts and the same seed:

| | Take 1 | **Take 2 (final)** |
|---|---|---|
| Model | Sana 1600M | **FLUX.2 [dev]** (32B transformer + 24B Mistral text encoder) |
| How | Endpoint, called from my laptop | **Job** (lesson 04 batch pattern) |
| GPU | preemptible H100, 80 GB | **preemptible H200, 141 GB** |
| Median per image | 1.85 s | **28.11 s** |
| Cost per image at N = 1000 | $0.00077 | **$0.0155** |

Take 1 was fast and cheap, but the images were flat: "claymation" came out as glossy 3D.
So take 2 uses a model that doesn't fit an H100 at all, and runs it the batch way.

## Take 2: FLUX.2 [dev] as a Job on an H200

![Objects with Feelings, FLUX.2 [dev]](runs/objects-with-feelings-job/objects-20261208t202219z/contact-sheet-flux2-dev.jpg)

Notebook: [`objects-with-feelings-job.ipynb`](objects-with-feelings-job.ipynb). Worker: [`objects_job.py`](objects_job.py).
Run files: [`summary.json`](runs/objects-with-feelings-job/objects-20261208t202219z/summary.json), [`metrics.json`](runs/objects-with-feelings-job/objects-20261208t202219z/flux2-dev/metrics.json) (prompts, per-image times, hashes), [`job.log`](runs/objects-with-feelings-job/objects-20261208t202219z/job.log), [`job-timeline.json`](runs/objects-with-feelings-job/objects-20261208t202219z/job-timeline.json).

### Why an H200

FLUX.2 [dev] is ~113 GB in bf16: a 64 GB transformer and a 48 GB text encoder. It loaded at 112.65 GB and peaked at **115.26 GB** while generating.
That's more than an H100's 80 GB without offloading or quantization, and fits an H200's 141 GB.
(Other models in that range that I looked at: P-Image-OSS needs ~101 GB but diffusers from git; MiniMax-H3-Image needs ~135 GB, too tight. Qwen-Image, Krea-2, Z-Image-Turbo all fit an H100.)

### How it ran

One `nebius ai job create`, built and submitted by the notebook:

- **Image:** the course's worker image, `docker.io/mnrozhkov/santa-worker:v0.1.0` (torch 2.13, diffusers 0.39 with `Flux2Pipeline`). No image build: `objects_job.py` and `prompts.json` go into the container with `--inject-file`.
- **GPU:** `gpu-h200-sxm`, `1gpu-16vcpu-200gb`, `--preemptible --follows-spot-price`, eu-north1, `--disk-size 300Gi`.
- **Guards:** `--timeout 1h`, `--restart-policy never`. A Job deletes its VM when the script ends: nothing to forget to stop.
- **Outputs:** my bucket is mounted at `/data` (`--volume <bucket-id>:/data:rw`). The worker writes each PNG and `metrics.json` as soon as they exist, so a preempted run keeps what it made. The notebook downloads them with the AWS CLI.
- **Hugging Face token** (FLUX.2 [dev] is gated): from Nebius SecretStash with `--env-secret HF_TOKEN=hf-token`, never in the Job spec or the logs.
- **Settings:** 1024×1024, 50 steps, guidance 4.0, seed 7. The worker downloads only the diffusers folders: the repo also has a 64 GB single-file copy of the transformer.

The worker loads the model **once** and makes all ten images, the point of a batch.

### Numbers

Job `aijob-e00skjdn28rg2111mg`, 8 Dec 2026, from the notebook's state polling and the worker's log:

| Step | Elapsed | |
|---|---|---|
| Job created | 0 s | PROVISIONING → STARTING → IMAGE_PULLING |
| RUNNING | 174.1 s | **startup: 174.1 s** |
| Weights downloaded | +738.3 s | **112.8 GB at ~153 MB/s** |
| Model loaded | +21.7 s | **load: 21.7 s** |
| Ten images | +289.8 s | 30.50 s (first, warm-up), then 28.08–28.14 s |
| COMPLETED | 1227.1 s | 20.5 min |

Median generation: **28.11 s** per image on the GPU (no network in the loop, unlike take 1).

Cost, the way lesson 05 splits it, at the H200 spot price at submit time, **$1.924 per GPU-hour** (vCPU, RAM and disk not included):

- Fixed cost per run: `F = (174.1 + 738.3 + 21.7) s × $1.924/3600 = $0.4992`
- Cost per image: `c = 28.11 s × $1.924/3600 = $0.01502`
- Cost per image at N: `F / N + c`

| N | 1 | 10 | 100 | **1000** |
|---|---|---|---|---|
| USD per image | 0.514 | 0.065 | 0.020 | **0.0155** |

The weights download is 79% of the fixed cost. The whole Job was 20.5 min, about **$0.66** of GPU.
Against Sana, each image costs 20× more at N = 1000, and takes 15× longer.

### What still didn't work

- The umbrella is again a small character *holding* an umbrella, at a window, not an umbrella with a face.
- The phone "panicking at 1 percent battery" shows a **full** green battery.
- The "spotless rug" under the smug vacuum cleaner has a white mess on it.

The rest is much better than take 1: real clay texture with fingerprints and seams, the toaster's heart-shaped toast and shy butter dish, the melting ice cream, the suitcase in its sun hat.

## Take 1: Sana 1600M on an Endpoint (H100)

![Objects with Feelings, Sana](runs/objects-with-feelings/20261207T221716Z/contact-sheet.jpg)

Notebook: [`objects-with-feelings.ipynb`](objects-with-feelings.ipynb). Prompts, times and hashes: [`metrics.json`](runs/objects-with-feelings/20261207T221716Z/metrics.json).

- **Model:** Sana 1600M (`Efficient-Large-Model/Sana_1600M_1024px_diffusers`), 1024×1024, 20 steps, guidance 4.5, seed 7.
- **Where:** a Nebius Serverless AI **Endpoint** from the Sana cookbook template, on a **preemptible H100** (`gpu-h100-sxm`, `1gpu-16vcpu-200gb`), eu-north1. Called from my laptop.
- **One run:** one cold start, one model load, ten generations. The notebook starts the stopped Endpoint with the `nebius` CLI ([`endpoint_run.py`](endpoint_run.py)), and the last cell stops it.

Cold start of `sana-endpoint-4`, 7 Dec 2026, from the Endpoint's start operation and container logs ([`runs/endpoint-timeline.json`](runs/endpoint-timeline.json)):

| Step | UTC | Elapsed |
|---|---|---|
| Start called | 22:03:16.8 | 0 s |
| Provisioning resources | 22:03:19.8 | 3 s |
| Downloading container image | 22:04:54.9 | 98 s |
| Container started | 22:05:59.1 | **startup: 162.3 s** |
| Sana loaded, server ready | 22:06:54.1 | **load: 55.0 s** |

(My notebook's own timer hung on a bug: `public_endpoints` also lists a raw `ip:port`, and the code took that one instead of the https URL. Fixed now; these times come from Nebius' own records.)

Generation, measured on my laptop with the network included: 5.74 s for the first image (warm-up), then 1.74–2.07 s. **Median 1.85 s.**

Cost at **$1.335 per GPU-hour** (H100 spot at run time):
`F = (162.3 + 55.0) s × $1.335/3600 = $0.0806`, `c = 1.85 s × $1.335/3600 = $0.000688`.

| N | 1 | 10 | 100 | 1000 |
|---|---|---|---|---|
| USD per image | 0.0813 | 0.0087 | 0.0015 | 0.00077 |

What didn't work: "claymation stop-motion style" came out as a glossy 3D render; the umbrella became a small character holding an umbrella; the jealous sock got a matching pair with faces.
The whole GPU session, including about 10 idle minutes lost to the bug, was 16 minutes, about $0.35.

### Bonus: Mashup Monsters

![Mashup Monsters](runs/mashup-monsters/20261207T221743Z/contact-sheet.jpg)

Half animal, half everyday object, one mood. Guess all three.
Notebook: [`mashup-monsters.ipynb`](mashup-monsters.ipynb), run on the same Endpoint right after take 1, while it was still warm.
"Half animal, half object" mostly became an animal *holding* the object (hedgehog, giraffe, chameleon). The octopus-teapot, turtle-backpack and owl-mug did fuse.

## Re-running

From this folder, with the course repo's environment: `uv run --project ../../production-ai-agents-for-media-generation jupyter lab`.

- **Take 2:** the `nebius` CLI, a bucket (set `BUCKET` and `BUCKET_ID`), an AWS CLI profile for it (`nebius-mediagen`), and a SecretStash secret `hf-token` with key `HF_TOKEN` (accept the FLUX.2 [dev] licence on Hugging Face first).
- **Take 1:** put `TOKEN=` in a git-ignored `.env` here or type it when asked, and set `ENDPOINT_ID` to your own stopped Endpoint.

Helpers `common.py`, `image.py`, `models.py`, `share_card.py` are copied unchanged from the course repo (header comments name the upstream commit).
