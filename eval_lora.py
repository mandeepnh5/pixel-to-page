"""Evaluate a base model, and optionally a trained LoRA, on the PixelToPage environment.

Needs a GPU, so run it on Kaggle from Windows:
    python kaggle_jobs/launch.py full

Prints per-difficulty rewards for base (LoRA disabled) and trained (LoRA enabled).
Both are scored on the same pages, which training never uses (--pages 3 4).
Starts its own environment server on INFERENCE_SERVER_PORT (default 18081).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import statistics
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional

import httpx
import torch
from PIL import Image

from pixeltopage.settings import DEFAULT_TRAIN_MODEL, configure_console
from pixeltopage.vlm import load_vlm, prepare_inputs

SERVER_PORT = int(os.environ.get("INFERENCE_SERVER_PORT", "18081"))
SERVER_URL = f"http://127.0.0.1:{SERVER_PORT}"
DIFFICULTIES = ["easy", "medium", "hard"]
MAX_STEPS = 2
MAX_NEW_TOKENS = 1024


def _b64_to_image(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def run_episode_eval(model, processor, env_client: httpx.Client, difficulty: str, use_lora: bool, page: int) -> float:
    if use_lora:
        model.enable_adapter_layers()
    elif hasattr(model, "peft_config"):
        model.disable_adapter_layers()

    resp = env_client.post("/reset", params={
        "difficulty": difficulty, "max_steps": MAX_STEPS, "sample_index": page,
    })
    resp.raise_for_status()
    obs = resp.json()
    session_id = obs["session_id"]
    ref_image = _b64_to_image(obs["screenshot_b64"])

    best_reward = 0.0
    current_html = ""

    for _ in range(MAX_STEPS):
        messages = [
            {"role": "system", "content": (
                "You are a UI-to-code expert. Given a reference screenshot, "
                "generate complete HTML with inline CSS. Output ONLY raw HTML."
            )},
            {"role": "user", "content": [
                {"type": "image", "image": ref_image},
                {"type": "text", "text": (
                    "Generate complete HTML with inline CSS to reproduce this screenshot."
                    if not current_html else
                    f"Improve this HTML:\n```html\n{current_html[:2000]}\n```\nOutput revised HTML only."
                )},
            ]},
        ]

        inputs = prepare_inputs(processor, messages, [ref_image], model)

        with torch.no_grad():
            prompt_len = inputs["input_ids"].shape[1]
            output_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=0.3,
                do_sample=True,
                pad_token_id=processor.tokenizer.eos_token_id,
            )
        current_html = processor.decode(output_ids[0, prompt_len:], skip_special_tokens=True)

        step_resp = env_client.post("/step", json={"html": current_html, "session_id": session_id})
        step_resp.raise_for_status()
        result = step_resp.json()
        reward = float(result.get("reward", 0.0))
        best_reward = max(best_reward, reward)
        if result.get("done"):
            break

    return best_reward


def evaluate(model, processor, label: str, use_lora: bool, episodes: int,
             pages: list[int], env_client: httpx.Client) -> dict:
    print(f"\n--- {label} (lora={'ON' if use_lora else 'OFF'}) ---")
    # Same random seed for every evaluated model
    torch.manual_seed(0)
    results = {}
    for diff in DIFFICULTIES:
        rewards = []
        for page in pages:
            for ep in range(episodes):
                r = run_episode_eval(model, processor, env_client, diff, use_lora, page)
                rewards.append(r)
                print(f"  {diff} page={page} ep={ep+1}: {r:.4f}", flush=True)
        mean = statistics.mean(rewards)
        results[diff] = mean
        results[f"{diff}_rewards"] = rewards
        print(f"  {diff} mean: {mean:.4f}")
    overall = statistics.mean(results[d] for d in DIFFICULTIES)
    print(f"  OVERALL mean: {overall:.4f}")
    results["mean"] = overall
    return results


def _start_server() -> None:
    from pixeltopage.server.app import app
    import uvicorn
    config = uvicorn.Config(app, host="127.0.0.1", port=SERVER_PORT, log_level="error")
    uvicorn.Server(config).run()


def _wait_for_server(timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"{SERVER_URL}/health", timeout=2)
            return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError(f"Server did not start within {timeout}s")


def main() -> None:
    global MAX_NEW_TOKENS

    configure_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora-path", default=None,
                        help="Trained LoRA directory (omit to evaluate the base model only)")
    parser.add_argument("--model", default=DEFAULT_TRAIN_MODEL, help="Base model path or ID")
    parser.add_argument("--output", default="checkpoints/eval_results.json", help="Results JSON path")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--episodes", type=int, default=2, help="Episodes per page")
    parser.add_argument("--pages", type=int, nargs="+", default=[3, 4],
                        help="Page indices per difficulty (training uses 0, 1 and 2)")
    args = parser.parse_args()

    MAX_NEW_TOKENS = args.max_new_tokens
    lora_path = Path(args.lora_path) if args.lora_path else None
    if lora_path and not lora_path.exists():
        parser.error(f"LoRA path not found: {lora_path}")

    # Start environment server
    print(f"Starting environment server on port {SERVER_PORT}...")
    t = threading.Thread(target=_start_server, daemon=True)
    t.start()
    _wait_for_server()
    print("Server ready.")

    env_client = httpx.Client(base_url=SERVER_URL, timeout=180.0)

    print(f"Loading model: {args.model}")
    model, processor = load_vlm(args.model)
    if lora_path:
        from peft import PeftModel

        print(f"Attaching LoRA from: {lora_path}")
        model = PeftModel.from_pretrained(model, str(lora_path), is_trainable=False)
    model.eval()

    base_results = evaluate(model, processor, "BASE (no LoRA)", use_lora=False, episodes=args.episodes, pages=args.pages, env_client=env_client)
    if not lora_path:
        _save_results(args, base_results, None)
        env_client.close()
        return

    trained_results = evaluate(model, processor, "TRAINED (with LoRA)", use_lora=True, episodes=args.episodes, pages=args.pages, env_client=env_client)

    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    print(f"{'Difficulty':<12} {'Base':>8} {'Trained':>10} {'Delta':>8} {'Δ%':>8}")
    print("-"*60)
    for diff in DIFFICULTIES + ["mean"]:
        b = base_results.get(diff, 0)
        t = trained_results.get(diff, 0)
        delta = t - b
        pct = (delta / b * 100) if b > 0 else 0
        symbol = "+" if delta >= 0 else ""
        print(f"{diff:<12} {b:>8.4f} {t:>10.4f} {symbol}{delta:>7.4f} {symbol}{pct:>6.1f}%")

    print("\n# Markdown table:")
    print("| Difficulty | Base | Trained (GRPO) | Delta |")
    print("|---|---|---|---|")
    for diff in DIFFICULTIES + ["**mean**"]:
        key = diff.strip("*")
        b = base_results.get(key, 0)
        t = trained_results.get(key, 0)
        delta = t - b
        symbol = "+" if delta >= 0 else ""
        print(f"| {diff} | {b:.3f} | **{t:.3f}** | {symbol}{delta:.3f} |")

    _save_results(args, base_results, trained_results)
    env_client.close()


def _save_results(args: argparse.Namespace, base: dict, trained: Optional[dict]) -> None:
    results = {
        "base": base,
        "trained": trained,
        "lora_path": args.lora_path,
        "model": args.model,
        "pages": args.pages,
        "episodes_per_page": args.episodes,
        "developer_steps": MAX_STEPS,
        "max_new_tokens": args.max_new_tokens,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
