"""Start a Kaggle GPU job from Windows, check on it, and download its results.

    python kaggle_jobs/launch.py smoke             # short check of every stage
    python kaggle_jobs/launch.py full              # train, evaluate and benchmark
    python kaggle_jobs/launch.py status full
    python kaggle_jobs/launch.py download full     # saves to outputs/kaggle/full

The job is private and runs on Kaggle's servers, so the laptop can be turned off.
Credentials come from the Kaggle CLI (%USERPROFILE%\\.kaggle\\kaggle.json).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ("smoke", "full")
ACCELERATOR = "NvidiaTeslaT4"
# Only these files are uploaded.
PAYLOAD_GLOBS = (
    "src/**/*.py", "data/easy/*.html", "data/medium/*.html", "data/hard/*.html",
    "eval_lora.py", "benchmark.py", "pyproject.toml", "ollama/Modelfile",
)


def kaggle(*args: str, check: bool = True) -> str:
    exe = Path(sys.executable).with_name("kaggle.exe")
    command = str(exe) if exe.exists() else shutil.which("kaggle")
    if not command:
        sys.exit("Kaggle CLI not found. Run scripts\\setup.ps1 first.")
    result = subprocess.run(
        [command, *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONUTF8": "1"},  # kernel logs contain non-cp1252 characters
    )
    output = (result.stdout + result.stderr).strip()
    if check and result.returncode != 0:
        sys.exit(f"kaggle {' '.join(args[:2])} failed:\n{output}")
    return output


def kernel_id(task: str) -> str:
    for line in kaggle("config", "view").splitlines():
        if "username:" in line:
            return f"{line.split('username:')[1].strip()}/pixel-to-page-{task}"
    sys.exit("No Kaggle username found. Check %USERPROFILE%\\.kaggle\\kaggle.json")


def build_payload() -> str:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for pattern in PAYLOAD_GLOBS:
            files = sorted(ROOT.glob(pattern))
            if not files:
                sys.exit(f"Nothing matches {pattern}")
            for path in files:
                archive.write(path, path.relative_to(ROOT).as_posix())
    return base64.b64encode(buffer.getvalue()).decode()


def start(task: str) -> None:
    kernel = kernel_id(task)
    source = (ROOT / "kaggle_jobs" / "job.py").read_text(encoding="utf-8")
    source = source.replace("__PAYLOAD__", build_payload()).replace("__TASK__", task)
    metadata = {
        "id": kernel, "title": kernel.split("/")[1], "code_file": "job.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": ACCELERATOR,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "job.py").write_text(source, encoding="utf-8", newline="\n")
        Path(folder, "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        print(kaggle("kernels", "push", "-p", folder, "--accelerator", ACCELERATOR))
    print(f"https://www.kaggle.com/code/{kernel}")


def copy_results(source: Path) -> None:
    """Copy the small result files that the README charts use into results/."""
    target = ROOT / "results"
    target.mkdir(exist_ok=True)
    files = [source / "summary.json", source / "checkpoints" / "reward_log.csv", *source.glob("eval_*.json")]
    for path in files:
        if path.exists():
            shutil.copy(path, target / path.name)
    benchmarks = sorted(source.glob("benchmark_summary_*.json"))
    if benchmarks:
        shutil.copy(benchmarks[-1], target / "benchmark_summary.json")


def download(task: str) -> None:
    target = ROOT / "outputs" / "kaggle" / task
    target.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", kernel_id(task), "-p", str(target), "-o")
    summary_path = target / "results" / "summary.json"
    if not summary_path.exists():
        sys.exit(f"No summary.json yet. Check: python kaggle_jobs/launch.py status {task}")
    if task == "full":
        copy_results(target / "results")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for name, stage in summary["stages"].items():
        print(f"{'ok' if stage['exit_code'] == 0 else 'FAILED':<7}{name} ({stage.get('minutes', '?')} min)")
    if not summary.get("finished") or summary.get("failed"):
        sys.exit(f"Not all stages passed. Logs: {target / 'results' / 'logs'}")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=(*TASKS, "status", "download"))
    parser.add_argument("task", nargs="?", choices=TASKS, default="full")
    args = parser.parse_args()
    if args.action in TASKS:
        start(args.action)
    elif args.action == "status":
        print(kaggle("kernels", "status", kernel_id(args.task)))
    else:
        download(args.task)


if __name__ == "__main__":
    main()
