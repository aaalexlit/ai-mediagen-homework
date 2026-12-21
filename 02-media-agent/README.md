# Homework 2: Media Agent

Module 2 of [Production AI Agents for Generative Media](https://github.com/DataTalksClub/production-ai-agents-for-media-generation) (DataTalks.Club × Nebius).

A PydanticAI agent on CPU (Nebius Token Factory, `zai-org/GLM-5.3-Flash`) that drives GPU media models as tools:
it starts and stops its own Sana Endpoint, batches keyframe options into one spot H100 Job, and has an LLM judge review every keyframe before a video is made from it.

The notebooks are the course's lesson 2.3 and 2.4 notebooks with the homework changes and answer cells added. Both were run on 21 Dec 2026 and keep their outputs.

| Notebook | Lesson | Questions |
|---|---|---|
| [`hw2-03-gpu-tools.ipynb`](hw2-03-gpu-tools.ipynb) | 2.3 GPU tools: Endpoint lifecycle as tools, keyframe options as a Job | Q1–Q3 |
| [`hw2-04-judge-loop.ipynb`](hw2-04-judge-loop.ipynb) | 2.4 Judge loop: image judge, gate, retry budget on a `Card` | Q4–Q6 |

The learning-in-public run on my own idea is [below](#learning-in-public-objects-with-feelings): [`hw2-05-objects-with-feelings.ipynb`](hw2-05-objects-with-feelings.ipynb).

## Idea

My own brief instead of the lesson's: *Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence behind it, in a whimsical children's-book style. No people, no faces, no text, no logos.*

The agent's keyframe from its own Sana Endpoint (it started the Endpoint, generated, and stopped it again):

![Keyframe from the agent's Endpoint](images/endpoint-keyframe.jpg)

The four keyframe options from one spot H100 Job (210 s on the GPU for all four):

![Four keyframe options from one Job](images/job-options.jpg)

The top-right option has a scribbled signature in the bottom-left corner: exactly what the 2.4 judge is there to catch.

## Answers

| Q | Answer | How it came out |
|---|---|---|
| Q1: tool calls with an Endpoint | **3** | `start_endpoint`, `generate_image`, `stop_endpoint` |
| Q2: `len(options)` when asked for 6 prompts | **4** | The first call with 6 prompts got `ModelRetry("Send between 1 and 4 prompts.")`; the agent sent 4, and one Job made them |
| Q3: cost per image | **$0.03** | The Job ran 210 s for 4 images: 210 / 3600 × $2.07 = $0.121, so $0.0302 per image |
| Q4: PASS count with the short "Must not show" line | **2** of 3 | `h100_k01_illustration.png` flips from RETRY to PASS once the judge no longer checks for readable text |
| Q5: judge consistency, 5 runs × 3 images | **15** of 15 | Every verdict matched the reference |
| Q6: `len(card.reviews)` with `max_batches=1` | **2** | Both options got RETRY (a person, then a signature) and the single batch was used up, so no clip was made |

## Learning in public: Objects with Feelings

Notebook: [`hw2-05-objects-with-feelings.ipynb`](hw2-05-objects-with-feelings.ipynb). The same agent pattern on my [Homework 1](../01-gpu-media-worker/README.md) idea, everyday objects caught in a very human moment.
The agent writes the prompts, Sana 1600M (my Homework 1 take 1 model) draws them in one spot H100 Job at 1024×1024, and a `zai-org/GLM-5.3-Flash` judge reviews each image against my own brief. Rejected objects get one more Job.

![The agent's run: three PASS, the sock RETRY](images/objects-agent-run.jpg)

### The judge's brief

It comes from what went wrong in Homework 1.

- **Must show:** the object itself, recognisable at first glance; a face directly on its own body; the emotion, readable without a caption; handmade clay with fingerprints, seams or uneven surfaces.
- **Must not show:** a separate character holding, wearing or sitting in the object; a second object with a face; a smooth, glossy 3D look; readable text, letters or logos; anything that contradicts the scene.

### Testing the judge first, without a GPU

I ran it on the 20 images from Homework 1. It matched the reference verdicts, written before the run, on **20 of 20**: all ten Sana images RETRY (too glossy), six of ten FLUX.2 [dev] images PASS.
All ten Sana references are RETRY for the same reason, so the FLUX.2 half is the harder test.

### The run

| Object | Take 1 | Take 2 |
|---|---|---|
| Umbrella | PASS | |
| Coffee mug | PASS | |
| Smartphone | PASS | |
| Single striped sock | RETRY | RETRY |

Two Jobs, 422 s in total, 5 images: **$0.243** at $2.07 per hour, $0.049 per image. The second Job cost as much as the first ($0.120 against $0.122) for one image instead of four: the start is what costs. The whole agent run took 506 s.

The same model did much better than in Homework 1. The agent's prompts are longer and describe the clay surface instead of only naming the style:

![Homework 1 prompts against the agent's prompts](images/objects-before-after.jpg)

### What the judge caught, and what it missed

- **Caught:** the sock is knitted wool, not clay, and the pair it envies is missing. The fix went into the second prompt ("NOT knitted fabric"), and Sana still drew wool.
- **Caught, in the Homework 1 images:** the butter next to the toaster has a face; a second cookie lies near the "last" cookie in the jar.
- **Missed:** the smartphone should be at 1 percent battery, far from its charger. The judge passed it and described a "loose unplugged cable", but the cable seems to come out of the phone, and no low battery is shown.
- **The limit held:** after the second RETRY the agent asked for a third Job. The tool refused, and the agent reported the sock as failed.

## Changes from the lesson notebooks

- `IDEA` is Leo's birthday card (above).
- `job_instructions` asks for 6 prompts (Q2). `generate_keyframe_options` records how long each Job ran (Q3).
- Answer cells after the relevant lesson cells print Q1–Q6. In 2.4 they pin the judge to `zai-org/GLM-5.3-Flash`.
- The clean-up cell at the end of 2.3 deletes the agent's Endpoint and any unfinished Job. After the run, `nebius ai endpoint list` and `nebius ai job list` showed nothing RUNNING.

## Files

- `gen.py`, `agent_utils.py`, `gpu_utils.py`, `job_gen.py`: copied unchanged from the course repo's `02-multi-agent-media-workflows/code/` at upstream commit `600cb10` (each has a header naming its source).
- `judge-fixtures/`: the course's reference images for the 2.4 judge.

## Run it

```bash
uv sync
cp /path/to/.env .env   # NEBIUS_API_KEY, BUCKET (bucket name), AWS_PROFILE for the bucket
uv run jupyter lab
```

2.3 starts a spot H100 Endpoint and a spot H100 Job: about $0.30 of GPU for one run. 2.4 uses only Token Factory. `hw2-05` starts up to two spot H100 Jobs, about $0.25, and its judge test reads the Homework 1 PNGs, which are not in the repo.
