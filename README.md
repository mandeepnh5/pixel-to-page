# PixelToPage

PixelToPage turns a screenshot of a web page into HTML, and measures how close the result is.

A small vision-language model writes the HTML. A headless browser renders it, and a reward function compares the render with the screenshot on eight scores, from 0 to 1. The same score drives three things:

- **A web UI** where you pick a page or upload a screenshot, generate HTML step by step, and see the score of every attempt.
- **Agent loops** where a Developer agent writes the page and a Critic agent says what to fix.
- **Reinforcement learning (GRPO)** that fine-tunes the model with the score as its reward.

Everything runs on a Windows laptop with a 1 GB model through Ollama. Training and the larger evaluations run on Kaggle's free T4 GPUs.

![The Studio page: the target page, the model's render, the score breakdown and the Critic's notes](docs/screenshots/studio.png)

## At a glance

| | |
|---|---|
| Target pages | 15 HTML pages (533 lines, 49 KB), 5 per difficulty, plus 105 damaged versions for testing the reward |
| Reward check | Spearman correlation of **0.953** with the expected order across the 105 versions; all 15 pages pass on their own |
| Models | 0.5B to 1.6B parameters; the main one is InternVL3.5-1B (1.06B), with 10.1M LoRA parameters trained (0.94% of the total) |
| Speed on a laptop | 208 tokens/s on an RTX 3050 (4 GB), 62 tokens/s on the CPU only (Core i5-12500H). Scoring a step takes 2.8 s |
| Kaggle run | 2 x T4 for about 6 hours: 29 GRPO episodes of 4 attempts each, 3 models evaluated, 36 agent episodes |
| Result | The base model scores 0.44 on held-out pages. GRPO did not improve it (0.39), mainly because 16 of 29 updates ran out of GPU memory |
| Code | About 5,000 lines of Python, 1,300 of HTML, CSS and JavaScript, and 720 of tests (33 tests) |

## Contents

- [Use cases](#use-cases)
- [Built with](#built-with)
- [Quick start](#quick-start)
- [The web UI](#the-web-ui)
- [How it works](#how-it-works)
- [The reward](#the-reward)
- [Models](#models)
- [Agent loops](#agent-loops)
- [Training](#training)
- [Results](#results)
- [Run on Kaggle](#run-on-kaggle)
- [API](#api)
- [Settings](#settings)
- [Tests](#tests)
- [Docker](#docker)
- [Problems solved along the way](#problems-solved-along-the-way)
- [Project structure](#project-structure)
- [Limitations](#limitations)

## Use cases

- Turn a design mockup or a screenshot into a first HTML draft, then edit it in the browser.
- Compare vision models, or ways of prompting them, on a task that is scored automatically.
- Test a reward function before using it for reinforcement learning.
- Learn how GRPO fine-tuning of a vision-language model is put together, at a size that fits a free GPU.

## Built with

| Part | Libraries and tools |
|---|---|
| Server and API | Python 3.11, FastAPI, Uvicorn, Pydantic |
| Rendering | Playwright with headless Chromium |
| Reward | PyTorch and Hugging Face Transformers (CLIP), scikit-image (SSIM, CIEDE2000 color difference), SciPy (Hungarian matching, Spearman correlation), Beautiful Soup, Pillow, NumPy |
| Agents | OpenAI Python client against Ollama (llama.cpp, 8-bit GGUF model) |
| Training and evaluation | PyTorch, Transformers, PEFT (LoRA), fp16 with gradient scaling, gradient checkpointing |
| Web UI | Plain HTML, CSS and JavaScript, with no framework or build step |
| Charts | Matplotlib |
| Tooling | uv, pytest, Kaggle CLI, Docker, PowerShell |

## Quick start

You need Windows 10 or 11, [uv](https://docs.astral.sh/uv/) (`winget install astral-sh.uv`) and [Ollama](https://ollama.com/download/windows).

```powershell
git clone https://github.com/mandeepnh5/pixel-to-page.git
cd pixel-to-page
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
powershell -ExecutionPolicy Bypass -File scripts\serve.ps1
```

Then open **http://localhost:7860**.

`setup.ps1` installs Python 3.11 and the packages (with CPU-only PyTorch), downloads Chromium, and creates the Ollama model `pixeltopage-small` (about 1 GB). The first page you score also downloads the CLIP model used by the reward (about 600 MB).

Without Ollama, everything except generation still works: you can paste HTML and score it, and browse the explorer and results.

## The web UI

The UI has three pages, in a light theme that switches to dark with your system setting.

**Studio**

1. Choose a target: one of the 15 sample pages, or your own screenshot (drag and drop, click, or paste with Ctrl+V).
2. Choose the number of steps, tokens per step, and whether the Critic gives feedback between steps.
3. Press **Generate HTML**. Each step revises the best page so far. A step takes about 10 seconds with a laptop GPU, and about a minute on the CPU only.

Every attempt appears as a chip with its score. For each attempt you can see:

- the target and the render side by side, or overlaid with a slider;
- the total score and all eight parts, with their weights and the change from the previous attempt;
- the Critic's notes, and which step used them;
- the HTML, which you can edit and score again, copy, download, or open in a new tab (in a sandbox, so scripts in generated pages don't run).

**Load original** puts the page's own HTML in the editor. Change a color or a word and score it to see how the reward reacts.

An uploaded screenshot has no source HTML to compare with, so it gets a visual score only: CLIP, color and SSIM.

**Reward explorer.** The 15 pages, each in seven versions from an exact copy to a blank page, with every score. It shows whether the reward ranks the versions in the expected order.

![The reward explorer, showing the seven versions of one page and the scores of the selected version](docs/screenshots/explorer.png)

**Results.** The measured numbers and charts from the Kaggle run, described in [Results](#results).

## How it works

```mermaid
flowchart LR
    subgraph Agents
        D[Developer<br/>writes HTML]
        C[Critic<br/>says what to fix]
    end
    subgraph Server["Server (FastAPI)"]
        API["/reset  /step  /render"]
        B[Headless Chromium]
        R[Reward function]
        UI[Web UI and /studio API]
    end
    P[(15 target pages<br/>easy, medium, hard)] --> API
    API -- screenshot --> D
    D -- HTML --> API
    API --> B
    B -- render --> R
    R -- reward and render --> API
    API -- render --> C
    C -- notes --> D
    UI --- API
    O[Ollama<br/>pixeltopage-small] --- D
    O --- C
```

### One episode

```mermaid
sequenceDiagram
    participant D as Developer
    participant E as Environment
    participant C as Critic
    D->>E: POST /reset
    E-->>D: session_id, screenshot
    loop until the step limit, or no improvement for 2 steps
        D->>E: POST /step with HTML
        E->>E: render and score
        E-->>D: reward, render
        E-->>C: screenshot, render, HTML
        C-->>D: fixes, for example "nav { background: #0f172a; }"
    end
```

The Developer always edits its best page so far, so one bad step doesn't carry over to the next.

### Target pages

There are 15 target pages in `data\`, five per difficulty:

| Difficulty | Pages |
|---|---|
| Easy | sign-in form, blog post, contact form, product card, landing section |
| Medium | product landing page, pricing table, team page, article with sidebar, settings page |
| Hard | dashboard, shop catalogue, analytics page, documentation page, task board |

Pages 0, 1 and 2 of each difficulty are used for training. Pages 3 and 4 are only used for evaluation.

## The reward

The reward is a weighted mean of eight scores. Each is from 0 to 1.

| Score | Weight | What it checks |
|---|---:|---|
| `text_block` | 3.0 | The text of each block, and whether it overlaps its match in the target |
| `clip` | 2.5 | Overall visual similarity (CLIP ViT-B/32 image embeddings) |
| `color` | 1.5 | Color difference (CIEDE2000) over the target's non-white pixels |
| `ssim` | 1.5 | Pixel structure (SSIM at 320 x 240) |
| `position` | 1.0 | Distance between matching text blocks |
| `format` | 0.5 | An HTML document, and a ```` ```html ```` code block around it |
| `validity` | 0.5 | `<html>`, `<head>` and `<body>`, and at least 8 kinds of tags |
| `structural` | 0.5 | Tag order, and the CSS properties used |

A blank page used to earn points for valid HTML and matching white areas: 0.22 on average and up to 0.28, more than the weakest unstyled page (0.26). A model in training could learn to submit nothing. So when the target has content and the render is blank, the total is now **0**.

Text blocks are matched with the Hungarian algorithm on their overlap. At first, each step launched Chromium five times: once for the render, and twice each (target and submission) for the text and position scores. Text blocks are now cached, so the target's blocks are extracted once per page, and the two scores share the submission's blocks. Scoring a step went from 6.8 s to 2.8 s, with identical scores.

![Share of the total reward](docs/charts/reward_weights.png)

### Does the reward rank pages correctly?

Each of the 15 pages has seven versions: an exact copy, small changes, wrong colors, half the styles, no layout, no styles, and a blank page. The expected order is set by hand from how much each version damages the page. It is never taken from the reward's own output.

An earlier version of this test compared the reward with expected scores that had been saved from the reward itself, so it could never fail. The expected order is now a fixed list in `tests\test_rewards.py`.

The Spearman correlation between the reward and the expected order is **0.953** across all 105 versions. Each page must reach at least 0.80 on its own, and all 15 do.

![Reward for each kind of damage](docs/charts/reward_by_variant.png)

![The same page at different quality levels, with its reward](docs/charts/reward_examples.png)

- An exact copy scores 0.98, not 1.00: it has no code block markers, and the `format` score expects them.
- The ranges overlap. Wrong colors sometimes cost less than a small layout change, so the reward is better at ranking large differences than small ones.

## Models

| Use | Model | Size |
|---|---|---|
| Training and evaluation on Kaggle | [InternVL3.5-1B](https://huggingface.co/OpenGVLab/InternVL3_5-1B-HF) | 1.06B parameters |
| Agents and the web UI, through Ollama | [InternVL3-1B, 8-bit GGUF](https://huggingface.co/ggml-org/InternVL3-1B-Instruct-GGUF) | about 1 GB |
| Comparison | [SmolVLM2-500M](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) | 0.51B parameters |
| Comparison | [LFM2.5-VL-1.6B](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B) | 1.60B parameters |
| Reward | [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) | about 600 MB, runs on CPU |

None of them needs an API key. Any OpenAI-compatible server with a vision model can replace Ollama (see [Settings](#settings)).

## Agent loops

`benchmark.py` compares four ways of running the agents:

| Loop | How it works |
|---|---|
| A | Developer and Critic. The Critic keeps a running fix list, and the Developer edits its best page |
| B | Developer only. It sees every earlier render and its HTML |
| C | Developer only. It sees just its last render and HTML |
| D | Developer with every earlier render (low resolution), plus short free-form notes from a Critic |

The Studio's generation works like loop A with free-form Critic notes: each step revises the best attempt so far.

## Training

```mermaid
flowchart LR
    P[Pick one training page] --> K[Generate 4 attempts<br/>at the same page]
    K --> S[Render and score<br/>each step of each attempt]
    S --> A[Compare each score<br/>with the group average]
    A --> U[Update the LoRA weights]
    U --> P
```

```
return(t)    = final_reward + 0.2 * (final_reward - reward(t))
advantage(t) = (return(t) - group mean) / group std
loss         = -advantage * mean log-probability of the generated tokens
```

- **Same page in each group:** all four attempts use the same page, so a score reflects the attempt and not how hard the page is.
- **Same input in the update:** log-probabilities are computed on the full prompt the model saw, including the screenshot.
- **Fits on a T4:** gradients are added up one turn at a time, in fp16 with loss scaling. Only the language model gets LoRA layers (rank 16).
- **Separate test pages:** training uses pages 0, 1 and 2. Pages 3 and 4 are only for evaluation.

Settings for the full run: 4 attempts per page, 2 Developer steps per attempt, up to 1,024 new tokens per step, and learning rate 1e-4. Training stops after 300 minutes. Only the Developer is trained. The Critic uses the base model.

### Fitting it on a free T4

- **No bf16.** The T4 has no native bf16, so the model runs in fp16, where small gradients underflow to zero. The loss is scaled with PyTorch's `GradScaler`, and an update with non-finite values is skipped instead of corrupting the weights.
- **LoRA on the right layers.** The vision encoder also has layers named `q_proj` and `v_proj`, so plain names would have put LoRA on the image side as well. A regular expression limits it to the language model: 10.1M trainable parameters, 0.94% of the total.
- **Slow generation.** Transformers' `generate` ran at about 8 tokens/s on the T4, against 208 tokens/s for the same size of model in Ollama on a laptop GPU. With 4 attempts of up to 2 steps each, one episode takes about 10 minutes, so the full run was cut to 1,024 tokens per step and a 300-minute limit to stay inside Kaggle's 12-hour session.
- **Memory in the update.** The loss needs the model's output scores for every generated token over its 151,936-token vocabulary: about 0.6 GB per copy in fp32 for 1,024 tokens, and the update keeps several copies. Gradients are therefore summed one turn at a time, and only the scores for generated tokens are computed (`logits_to_keep`). This was still not enough for long outputs (see [Results](#training-1)).
- **A broken package on Kaggle.** Kaggle's image includes an old `torchao` that makes PEFT fail on import. The job removes it, and a preflight step checks the GPU, CLIP and Chromium before the long stages start.

## Results

All numbers come from one Kaggle run on 2 x T4 (`kaggle_jobs\launch.py full`). The raw files are in [results/](results/). The Results page of the UI shows the same numbers.

The held-out evaluation uses pages 3 and 4 of each difficulty, with 2 attempts per page and 2 Developer steps per attempt. That is 4 scores per difficulty and 12 in total, so differences under about 0.05 are within noise.

### Training

![Reward on the training pages](docs/charts/training_curve.png)

Training ran for 29 episodes before the 300-minute limit. **16 of the 29 updates were skipped** because the GPU ran out of memory when computing the loss for long outputs. That happened on most medium and hard pages, so the model was updated only 13 times, mostly on easy pages. The reward on the training pages did not go up.

Each failure asked for 1.4 to 1.7 GB while only 1.2 to 1.5 GB was free, and about 4 GB was reserved by PyTorch but fragmented. The training job now sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and clears the cache between generation and the update. These changes have not been tested in a new full run.

### Base vs trained

![Base vs trained model on held-out pages](docs/charts/base_vs_trained.png)

| | easy | medium | hard | mean |
|---|---:|---:|---:|---:|
| InternVL3.5-1B, base | 0.41 | 0.47 | 0.45 | **0.44** |
| After GRPO | 0.33 | 0.44 | 0.40 | **0.39** |

The trained model scored lower than the base model on every difficulty. With only 13 updates, this run does not show that GRPO helps here.

### Small models compared

![Small base models on held-out pages](docs/charts/model_comparison.png)

| Model | easy | medium | hard | mean |
|---|---:|---:|---:|---:|
| SmolVLM2-500M | 0.36 | 0.40 | 0.31 | 0.36 |
| InternVL3.5-1B | 0.41 | 0.47 | 0.45 | **0.44** |
| LFM2.5-VL-1.6B | 0.24 | 0.54 | 0.45 | 0.41 |

InternVL3.5-1B had the best mean, so it is the model used for training. LFM2.5-VL-1.6B was best on medium pages but returned a blank page on one easy attempt, which scores 0.

### Agent loops

![Agent loops with InternVL3-1B](docs/charts/agent_loops.png)

InternVL3-1B (8-bit) through Ollama, 4 steps per episode, 3 episodes per difficulty (9 per loop), on the training pages. An episode's score is the reward of its last step.

| Loop | Mean reward | Time for 9 episodes |
|---|---:|---:|
| A: Developer and Critic | 0.33 | 7.6 min |
| B: Developer, full history | 0.33 | 6.0 min |
| C: Developer, last attempt only | 0.31 | 5.9 min |
| D: Full history and a simple Critic | 0.28 | 6.1 min |

A and B are tied. With a 1B model the Critic doesn't add much, and it makes each episode slower. C and D each had one episode that ended with a blank page.

Loop A had a bug in this run. When the Critic's reply had no items in the fix-list format, the loop took that as "everything is fixed" and stopped, so 2 of its 9 episodes ended after one step. Loop A now stops only when the Critic marks every item done, and passes the Critic's plain text to the Developer otherwise. Loop A has not been benchmarked again since the fix.

## Run on Kaggle

1. Create an API token in your Kaggle account settings and save it as `%USERPROFILE%\.kaggle\kaggle.json`.
2. Verify your phone number on Kaggle so that you can use GPUs and internet access.
3. Start a job:

```powershell
# Short test of every stage (about 20 minutes). Run this first.
.\.venv\Scripts\python.exe kaggle_jobs\launch.py smoke

# Training, evaluation and benchmark (about 6 hours)
.\.venv\Scripts\python.exe kaggle_jobs\launch.py full

.\.venv\Scripts\python.exe kaggle_jobs\launch.py status full
.\.venv\Scripts\python.exe kaggle_jobs\launch.py download full
.\.venv\Scripts\python.exe scripts\make_charts.py
```

Jobs are private and keep running when your computer is off. `download` shows whether each stage passed and copies the result files to `results\`, where the charts and the UI read them.

```mermaid
flowchart TB
    L[launch.py on Windows] -- uploads code and pages --> K[Private Kaggle job, 2 x T4]
    K --> G0[GPU 0]
    K --> G1[GPU 1]
    G0 --> T[Train the LoRA] --> E[Compare base and trained models]
    G1 --> M[Score the comparison models] --> O[Benchmark four agent loops with Ollama]
    E --> R[results and logs]
    O --> R
```

Each stage runs as its own process with its own log, and a failed stage doesn't stop the other GPU's work.

## API

Interactive docs are at http://localhost:7860/docs.

| Endpoint | What it does |
|---|---|
| `POST /reset` | Starts an episode and returns the target screenshot. Options: `difficulty` (easy, medium, hard, mixed), `max_steps`, `sample_index` |
| `POST /step` | Scores HTML and returns the reward, all eight scores and the render |
| `POST /render` | Renders HTML without scoring it |
| `GET /state` | Details of the latest episode |
| `POST /reset_dataset` | Starts every difficulty from its first page again |
| `GET /health` | Checks that the server is running |
| `GET /studio/config` | The model the UI uses, and whether it is ready |
| `GET /studio/pages` | The 15 target pages with thumbnails |
| `POST /studio/generate` | One Developer call: a new page, or a revision with feedback |
| `POST /studio/critique` | One Critic call on a render |
| `POST /studio/score` | Visual score of HTML against an uploaded screenshot |

An episode ends after `max_steps` steps, and further steps return an error. The server keeps the 256 most recent sessions.

From PowerShell:

```powershell
$episode = Invoke-RestMethod -Method Post "http://localhost:7860/reset?difficulty=easy&sample_index=0"
$body = @{ session_id = $episode.session_id; html = "<!DOCTYPE html><html><body><h1>Sign In</h1></body></html>" } | ConvertTo-Json
(Invoke-RestMethod -Method Post "http://localhost:7860/step" -ContentType "application/json" -Body $body).reward
```

From Python:

```python
from pixeltopage import Action, PixelToPageClient

with PixelToPageClient("http://localhost:7860") as env:
    obs = env.reset(difficulty="easy", sample_index=0)
    result = env.step(Action(html="<!DOCTYPE html><html><body><h1>Sign In</h1></body></html>",
                             session_id=obs.session_id))
    print(result.reward, result.metadata["rewards"])
```

### Run the agents from the command line

```powershell
$env:MAX_STEPS = "2"
.\.venv\Scripts\python.exe inference.py
```

This runs loop A on the first page of each difficulty. Set `$env:DEBUG = "1"` to save every prompt, render and score to `outputs\`.

## Settings

| Environment variable | Default | Used for |
|---|---|---|
| `API_BASE_URL` | `http://localhost:11434/v1` | Any OpenAI-compatible model server |
| `MODEL_NAME` | `pixeltopage-small` | Model used by the agents and the UI |
| `HF_TOKEN` | not set | API key, only if your model server needs one |
| `MAX_STEPS` | `5` | Default steps in an episode |
| `DEBUG` | not set | Saves a log of each episode run by `inference.py` |
| `PORT` | `7860` | Port of `python -m pixeltopage.server.app` |

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests
```

33 tests, about 2 minutes. The first run takes longer because it renders every page. No model server is needed. The tests run locally; there is no CI.

- `tests\test_rewards.py`: the rank test above, for each page and overall, and that a blank page scores 0.
- `tests\test_server.py`: the API, the Studio endpoints and the UI files; that episodes end after `max_steps`; that renders keep the page's proportions; that the environment and the test suite give the same score; that a missing Ollama gives a clear error; and that loop A keeps going when the Critic replies in plain text.

After changing the reward, update the explorer data and the charts:

```powershell
.\.venv\Scripts\python.exe scripts\generate_site_data.py
.\.venv\Scripts\python.exe scripts\make_charts.py
```

## Docker

Docker isn't needed on Windows, but it works if you prefer it:

```powershell
docker build -t pixel-to-page .
docker run -p 7860:7860 pixel-to-page
```

The image is about 6 GB (PyTorch, Chromium and CLIP). The container reaches Ollama on your computer through `host.docker.internal`.

## Problems solved along the way

Apart from the reward and training issues above:

- **Text encoding on Windows.** Python on Windows reads files as cp1252 by default. 88 of the 135 HTML files contain characters such as ✓, •, ↑ and ★: 24 of them failed to load, and the other 64 loaded with garbled characters. Every file is now read and written as UTF-8, and console output is switched to UTF-8 so logs with these characters don't crash.
- **Unfinished output from small models.** A 1B model often stops in the middle of a ```` ```html ```` block, with no closing fence. The HTML extractor accepts an unclosed block, so these answers are still rendered and scored.
- **A Critic that ignores the format.** The small Critic often replies in plain sentences instead of the fix list it was asked for. Loop A took an empty fix list as "everything is fixed" and stopped after one step. It now stops only when the Critic marks every item done, and otherwise passes the plain text on.
- **Squeezed renders.** Renders were resized to 640 x 480 for the agents, which squeezed most pages, since 11 of the 15 are taller than 480 px (up to 890 px). They now keep their proportions.
- **Watching a Kaggle job.** Kaggle doesn't return a job's log while it is running. Each stage writes its exit code and running time to `summary.json` as soon as it ends, and `launch.py download` reads it afterwards. The two GPUs run separate lanes, so a failed stage on one doesn't stop the other.
- **Shipping code to Kaggle without a dataset.** `launch.py` zips the code and pages (about 100 KB) into the job script itself, so a job needs no uploaded dataset and always runs the current code.

## Project structure

```
ui/                  web UI: Studio, Reward explorer, Results
src/
  server/
    app.py           FastAPI app: environment API, web UI, static files
    studio.py        /studio API used by the web UI
    environment.py   episodes, sessions and scoring
    rewards/         the eight scores and the blank-page rule
  agents.py          Developer, Critic and the four agent loops
  prompts.py         prompts
  train.py           GRPO training
  vlm.py             model loading, shared by training and evaluation
  dataset.py         the 15 target pages
  client.py          Python client
  settings.py        default models
data/                target pages, plus the damaged versions used in tests
tests/               reward, environment, API and UI tests
kaggle_jobs/         Kaggle launcher and the job it runs
ollama/Modelfile     the model used by the agents
scripts/             setup, server, explorer data and charts
docs/                charts, screenshots and the explorer's data
results/             measured results from Kaggle
eval_lora.py         scores a base model, and optionally a trained LoRA
benchmark.py         compares the agent loops
```

## Limitations

- There are only 15 pages: 9 for training and 6 for evaluation. Small score differences may be noise.
- The benchmark uses the training pages (the first three of each difficulty), so its scores can't be compared with the evaluation scores.
- The pages are static. The reward doesn't check JavaScript, hover effects or mobile layouts.
- The prompts ask for HTML without a code block, but the `format` score gives 0.25 of its 0.5 weight for one. This costs every answer the same 0.02, so rankings don't change.
- The evaluation prompt is a little different from the training prompt.
- In the agent-loop benchmark, renders of pages taller than 480 px were squeezed to 640 x 480 before the Critic saw them. Renders now keep their proportions, which may change those results slightly. The reward was not affected.
- The visual-only score for uploaded screenshots is generous to mostly white pages: color and SSIM stay fairly high even when the layout is wrong.
- Models with around 1B parameters struggle with dense dashboards and often get small text wrong.
