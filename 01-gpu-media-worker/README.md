# Homework 1: GPU Media Worker

Module 1 of [Production AI Agents for Generative Media](https://github.com/DataTalksClub/production-ai-agents-for-media-generation) (DataTalks.Club × Nebius).
Two small image projects, generated on one Sana Endpoint: **Objects with Feelings** (the one I submit) and **Mashup Monsters** (a guessing game).

## Objects with Feelings (submitted)

![Objects with Feelings](runs/objects-with-feelings/20261207T221716Z/contact-sheet.jpg)

**Idea.** Ten everyday objects caught in a very human moment: a coffee mug dreading Monday, a toaster in love, a phone panicking at 1% battery.
I like how a face and one feeling turn a boring object into a character. It's also a game: guess what each object feels.
In Homework 3 the object can come from a kid's wishlist, excited to meet them.

Notebook: [`objects-with-feelings.ipynb`](objects-with-feelings.ipynb). Prompts, times and hashes: [`metrics.json`](runs/objects-with-feelings/20261207T221716Z/metrics.json).

## Mashup Monsters (bonus)

![Mashup Monsters](runs/mashup-monsters/20261207T221743Z/contact-sheet.jpg)

Half animal, half everyday object, one mood. Guess all three.
Notebook: [`mashup-monsters.ipynb`](mashup-monsters.ipynb), run on the same Endpoint right after, while it was still warm.

## How it ran

- **Model:** Sana 1600M (`Efficient-Large-Model/Sana_1600M_1024px_diffusers`), 1024×1024, 20 steps, guidance 4.5, seed 7.
- **Where:** a Nebius Serverless AI **Endpoint** from the Sana cookbook template, on a **preemptible H100** (`gpu-h100-sxm`, `1gpu-16vcpu-200gb`), eu-north1. Called from my laptop.
- **One run:** one cold start, one model load, ten generations. The notebook starts the stopped Endpoint with the `nebius` CLI ([`endpoint_run.py`](endpoint_run.py)), and the last cell stops it.
- Helpers `common.py`, `image.py`, `models.py`, `share_card.py` are copied unchanged from the course repo (header comments name the upstream commit).

To re-run: `uv run --project ../../production-ai-agents-for-media-generation jupyter lab` (the course repo's environment), put `TOKEN=` in a git-ignored `.env` here or type it when asked, and set `ENDPOINT_ID` to your own stopped Endpoint.

## Numbers

Cold start of `sana-endpoint-4`, 7 Dec 2026, from the Endpoint's start operation and container logs ([`runs/endpoint-timeline.json`](runs/endpoint-timeline.json)):

| Step | UTC | Elapsed |
|---|---|---|
| Start called | 22:03:16.8 | 0 s |
| Provisioning resources | 22:03:19.8 | 3 s |
| Downloading container image | 22:04:54.9 | 98 s |
| Container started | 22:05:59.1 | **startup: 162.3 s** |
| Sana loaded, server ready | 22:06:54.1 | **load: 55.0 s** |

(My notebook's own timer hung on a bug: `public_endpoints` also lists a raw `ip:port`, and the code took that one instead of the https URL. Fixed now; these times come from Nebius' own records.)

Generation, measured on my laptop with the network included:

| | Objects with Feelings | Mashup Monsters |
|---|---|---|
| Per image, s | 5.74 (first, warm-up), then 1.74–2.07 | 1.76–2.01 |
| **Median per image** | **1.85 s** | 1.91 s |

Cost, the way lesson 05 splits it, at the H100 spot price at run time, **$1.335 per GPU-hour** (it was $1.26 during the cold start; vCPU, RAM and disk not included):

- Fixed cost per run: `F = (162.3 + 55.0) s × $1.335/3600 = $0.0806`
- Cost per image: `c = 1.85 s × $1.335/3600 = $0.000688`
- Cost per image at N: `F / N + c`

| N | 1 | 10 | 100 | **1000** |
|---|---|---|---|---|
| USD per image | 0.0813 | 0.0087 | 0.0015 | **0.00077** |

At ten images the cold start is 92% of the cost. At 1000 it nearly vanishes: the GPU time per image is what's left.

## What didn't work

- "Half animal, half object" mostly became an animal *holding* the object (hedgehog, giraffe, chameleon). The octopus-teapot, turtle-backpack and owl-mug did fuse.
- The umbrella came out as a small character holding an umbrella, and the jealous sock got a matching pair with faces.
- "Claymation stop-motion style" came out as a glossy 3D render.

The whole GPU session, including about 10 idle minutes lost to the bug, was 16 minutes, about $0.35.
