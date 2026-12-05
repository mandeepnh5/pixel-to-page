"""Runs on Kaggle (2x T4). launch.py fills in PAYLOAD and TASK before uploading.

Lane 0 (GPU 0): train a LoRA, then compare base vs trained.
Lane 1 (GPU 1): score small base models, then benchmark the agent loops on Ollama.

Each stage is a separate process with its own log. A failed stage does not stop
the other lane. summary.json records the exit code of every stage.
"""
import base64
import io
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import zipfile
from pathlib import Path

PAYLOAD = "__PAYLOAD__"
TASK = "__TASK__"

PROJECT = Path("/tmp/pixel-to-page")
RESULTS = Path("/kaggle/working/results")
LOGS = RESULTS / "logs"
BASE_MODEL = "OpenGVLab/InternVL3_5-1B-HF"
OTHER_MODELS = ["HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "LiquidAI/LFM2.5-VL-1.6B"]
LORA = RESULTS / "checkpoints" / "developer_final"

SMOKE = TASK == "smoke"
# Generation on a T4 runs at about 8 tokens/s, so these keep the job well
# inside Kaggle's 12-hour session limit.
TOKENS = "256" if SMOKE else "1024"
PAGES = ["3"] if SMOKE else ["3", "4"]
EPISODES = "1" if SMOKE else "2"

summary: dict = {"task": TASK, "stages": {}}
summary_lock = threading.Lock()


def run(name: str, cmd: list, gpu: int = 0, port: int = 18081, **env: str) -> bool:
    """Run one stage, copying its output to the kernel log and to logs/<name>.log."""
    start = time.time()
    print(f"=== {name}: start", flush=True)
    full_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "TRAIN_SERVER_PORT": str(port),
        "INFERENCE_SERVER_PORT": str(port),
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
        # The first full run skipped 16 of 29 updates with out-of-memory errors
        # while about 4 GB was reserved but fragmented.
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        **env,
    }
    with open(LOGS / f"{name}.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [str(c) for c in cmd], cwd=RESULTS, env=full_env, text=True,
            encoding="utf-8", errors="replace",
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(f"[{name}] {line}", end="", flush=True)
        code = proc.wait()
    minutes = round((time.time() - start) / 60, 1)
    with summary_lock:
        summary["stages"][name] = {"exit_code": code, "minutes": minutes}
        (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== {name}: exit={code} after {minutes} min", flush=True)
    return code == 0


def setup() -> bool:
    PROJECT.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(PROJECT)
    py = sys.executable
    check = (
        "import torch, transformers, peft\n"
        "from peft.import_utils import is_torchao_available\n"
        "is_torchao_available()  # raises if an incompatible version is installed\n"
        "from pixeltopage.server.rewards.visual_rewards import _get_clip, _render_html\n"
        "from pixeltopage.vlm import pick_dtype\n"
        "print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)\n"
        "print('gpus', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], pick_dtype())\n"
        "assert torch.cuda.is_available(), 'no GPU'\n"
        "torch.ones(8, device='cuda').sum().item()\n"
        "_get_clip()\n"
        "assert _render_html('<h1>ok</h1>') is not None, 'Chromium cannot render'\n"
        "print('preflight ok')\n"
    )
    return (
        run("pip", [py, "-m", "pip", "install", "-q", "transformers>=4.57", "peft>=0.17", "accelerate",
                    "playwright", "openai", "fastapi", "uvicorn", "httpx", "beautifulsoup4",
                    "scipy", "scikit-image", "num2words"])
        # Kaggle ships an old torchao that makes peft raise an error. Not used here.
        and run("remove_torchao", [py, "-m", "pip", "uninstall", "-y", "torchao"])
        and run("install", [py, "-m", "pip", "install", "-q", "--no-deps", "-e", PROJECT])
        and run("chromium", [py, "-m", "playwright", "install", "--with-deps", "chromium"])
        and run("preflight", [py, "-c", check])
    )


def lane_train() -> None:
    py = sys.executable
    episodes, rollouts, minutes = ("2", "2", "20") if SMOKE else ("36", "4", "300")
    trained = run("train", [
        py, "-m", "pixeltopage.train", "--phase", "developer", "--model", BASE_MODEL,
        "--episodes", episodes, "--k-rollouts", rollouts, "--max-steps", "2",
        "--max-new-tokens", TOKENS, "--lr", "1e-4", "--max-minutes", minutes,
        "--checkpoint-dir", RESULTS / "checkpoints",
    ])
    if trained:
        run("eval_base_vs_trained", [
            py, PROJECT / "eval_lora.py", "--model", BASE_MODEL, "--lora-path", LORA,
            "--pages", *PAGES, "--episodes", EPISODES, "--max-new-tokens", TOKENS,
            "--output", RESULTS / "eval_base_vs_trained.json",
        ])


def lane_compare() -> None:
    py = sys.executable
    for model in OTHER_MODELS:
        short = model.split("/")[-1]
        run(f"eval_{short}", [
            py, PROJECT / "eval_lora.py", "--model", model, "--pages", *PAGES,
            "--episodes", EPISODES, "--max-new-tokens", TOKENS,
            "--output", RESULTS / f"eval_{short}.json",
        ], gpu=1, port=18082)
    benchmark()


def benchmark() -> None:
    ok = run("ollama_install", [
        "bash", "-c",
        "set -e; apt-get update -qq; apt-get install -y -qq zstd; "
        "curl -fsSL https://ollama.com/install.sh | sh",
    ])
    if not ok:
        return
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "OLLAMA_KEEP_ALIVE": "-1"}
    with open(LOGS / "ollama_server.log", "w") as log:
        server = subprocess.Popen(["ollama", "serve"], env=env, stdout=log, stderr=log)
        try:
            for _ in range(60):
                try:
                    urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2)
                    break
                except OSError:
                    time.sleep(1)
            if run("ollama_model", ["ollama", "create", "pixeltopage-small",
                                    "-f", PROJECT / "ollama" / "Modelfile"]):
                run("benchmark", [sys.executable, PROJECT / "benchmark.py"], gpu=1, port=18083,
                    API_BASE_URL="http://127.0.0.1:11434/v1", MODEL_NAME="pixeltopage-small",
                    MAX_STEPS="2" if SMOKE else "4", NUM_EPISODES="1" if SMOKE else "3",
                    ONLY_APPROACHES="A,D" if SMOKE else "")
        finally:
            server.terminate()


def guarded(lane) -> None:
    try:
        lane()
    except Exception:
        traceback.print_exc()
        with summary_lock:
            summary["stages"][lane.__name__] = {"exit_code": -1, "error": traceback.format_exc()}


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi", "-L"])
    if setup():
        threads = [threading.Thread(target=guarded, args=(lane,)) for lane in (lane_train, lane_compare)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    failed = [n for n, s in summary["stages"].items() if s["exit_code"] != 0]
    summary["failed"] = failed
    summary["finished"] = True
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # The kernel still ends normally so Kaggle keeps the output files;
    # `launch.py download` reports failed stages.
    print(f"=== DONE failed={failed}", flush=True)


main()
