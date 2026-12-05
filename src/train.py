"""GRPO training of the Developer (and optionally the Critic) with LoRA.

Each training episode takes one page, runs K attempts at it, scores every
Developer step in the environment and updates the LoRA weights from the
group-normalised returns. Phases: developer, critic, combined, or alternate.

Return of step t:
  R(t) = R_terminal + λ · (R_terminal − r_t),  λ = 0.2

Usage:
  python -m pixeltopage.train --phase developer --episodes 200 --k-rollouts 4
  python -m pixeltopage.train --phase critic    --episodes 200 --k-rollouts 4
  python -m pixeltopage.train --phase alternate --episodes-per-phase 200 --k-rollouts 4 --num-phases 4

Training needs a GPU, so run it on Kaggle (see kaggle_jobs/launch.py):
  python kaggle_jobs/launch.py full
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn.functional as F

from pixeltopage.prompts import DEVELOPER_TRAIN_SYSTEM, CRITIC_TRAIN_SYSTEM
from pixeltopage.settings import DEFAULT_TRAIN_MODEL, configure_console
from pixeltopage.vlm import LORA_TARGET_MODULES, load_vlm, pick_dtype, prepare_inputs

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_NAME = os.environ.get("TRAIN_MODEL", DEFAULT_TRAIN_MODEL)
CHECKPOINT_DIR = Path(os.environ.get("CHECKPOINT_DIR", "checkpoints"))
SERVER_PORT = int(os.environ.get("TRAIN_SERVER_PORT", "18081"))
SERVER_URL = f"http://127.0.0.1:{SERVER_PORT}"
LAMBDA_SHAPED = 0.2   # weight for shaped improvement reward
MAX_STEPS = 5         # max developer turns per episode (sent to /reset; see --max-steps)
DIFFICULTIES = ["easy", "medium", "hard"]
TRAIN_PAGES = [0, 1, 2]   # pages 3 and 4 of each difficulty are held out for eval_lora.py

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

LR = 2e-5
CHECKPOINT_EVERY = 10   # episodes
MAX_GRAD_NORM = 1.0
MAX_NEW_TOKENS = 2048   # HTML pages need 1500-2500 tokens; 1024 caused truncation + low training rewards
CRITIC_MAX_TOKENS = 512

DEVELOPER_SYSTEM = DEVELOPER_TRAIN_SYSTEM
CRITIC_SYSTEM = CRITIC_TRAIN_SYSTEM


class Phase(Enum):
    DEVELOPER = "developer"
    CRITIC = "critic"
    COMBINED = "combined"   # train both agents simultaneously


# ---------------------------------------------------------------------------
# Rollout data structures
# ---------------------------------------------------------------------------

@dataclass
class TurnData:
    """One agent turn: stored tokens + reward for log-prob recomputation."""
    phase: Phase                               # which agent generated this
    input_ids: torch.Tensor                    # prompt tokens [seq_len]
    vision_inputs: dict                        # image tensors the turn was conditioned on (CPU)
    generated_ids: torch.Tensor                # generated tokens [gen_len]
    text_output: str                           # decoded text
    reward_after: Optional[float] = None       # env reward after developer turn (None for critic turns)
    step_idx: int = 0


@dataclass
class EpisodeRollout:
    turns: List[TurnData] = field(default_factory=list)
    developer_rewards: List[float] = field(default_factory=list)  # one per developer turn

    @property
    def R_terminal(self) -> float:
        return self.developer_rewards[-1] if self.developer_rewards else 0.0


# ---------------------------------------------------------------------------
# Shaped return computation
# ---------------------------------------------------------------------------

def compute_step_returns(rewards: List[float], lambda_shaped: float = LAMBDA_SHAPED) -> List[float]:
    """Compute R_total for each developer step.

    R_total(t) = R_terminal + λ · Σ(r_s - r_{s-1}  for s = t+1 .. n)

    Telescope: Σ(delta_s for s=t+1..n) = r_n - r_t
    So R_total(t) = R_terminal + λ · (R_terminal - r_t)
    """
    R_terminal = rewards[-1]
    return [R_terminal + lambda_shaped * (R_terminal - r_t) for r_t in rewards]


def grpo_advantages(returns_per_rollout: List[List[float]]) -> List[List[float]]:
    """Group-relative advantages: (return − mean) / std over every step of the K rollouts."""
    import numpy as np

    # Flatten all returns across rollouts and positions
    flat = [r for rollout in returns_per_rollout for r in rollout]
    if not flat:
        return returns_per_rollout

    mean_r = float(np.mean(flat))
    std_r = float(np.std(flat)) + 1e-8

    return [
        [(r - mean_r) / std_r for r in rollout]
        for rollout in returns_per_rollout
    ]


# ---------------------------------------------------------------------------
# Environment server
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def setup_model(model_name: str = MODEL_NAME, resume_from: Optional[str] = None):
    """Load the vision-language model with LoRA. Returns (model, processor).

    If resume_from is set, loads a previously saved LoRA checkpoint instead of
    initialising fresh LoRA weights — allowing training to continue from run N.
    """
    from peft import LoraConfig, get_peft_model, PeftModel, TaskType

    logger.info("Loading %s …", model_name)
    model, processor = load_vlm(model_name)

    if resume_from:
        logger.info("Resuming LoRA from checkpoint: %s", resume_from)
        model = PeftModel.from_pretrained(model, resume_from, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            target_modules=LORA_TARGET_MODULES,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()
    return model, processor


def _vision_inputs(inputs: dict) -> dict:
    """Image tensors only; the text mask is rebuilt for prompt + generated tokens."""
    return {k: v.cpu() for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}


def _device(model) -> str:
    return next(model.parameters()).device


# ---------------------------------------------------------------------------
# Rollout collection
# ---------------------------------------------------------------------------

def rollout_episode(
    model,
    processor,
    env_client,
    difficulty: str,
    training_phase: Phase,
    sample_index: int,
) -> EpisodeRollout:
    """Collect one full episode (Developer + Critic alternating).

    All K rollouts of a group use the same sample_index, so their rewards are comparable.

    During DEVELOPER training: LoRA ON for Developer, OFF for Critic.
    During CRITIC training:    LoRA OFF for Developer, ON for Critic.
    """
    import base64
    import io
    from PIL import Image

    # eval() keeps gradient checkpointing off, which would disable the KV cache
    # and make generation extremely slow. run_phase() switches back to train().
    model.eval()
    episode = EpisodeRollout()

    # Reset environment
    resp = env_client.post("/reset", params={
        "difficulty": difficulty, "max_steps": MAX_STEPS, "sample_index": sample_index,
    })
    resp.raise_for_status()
    obs = resp.json()
    session_id = obs["session_id"]
    ref_b64 = obs["screenshot_b64"]
    ref_image = Image.open(io.BytesIO(base64.b64decode(ref_b64))).convert("RGB")

    current_html = ""
    critique: Optional[str] = None
    render_prev_b64: Optional[str] = None

    for step_i in range(MAX_STEPS):
        # --- Developer turn ---
        dev_messages = [{"role": "system", "content": DEVELOPER_SYSTEM}]
        user_content: list = [
            {"type": "image", "image": ref_image},
        ]
        if current_html and critique:
            user_content.append({
                "type": "text",
                "text": (
                    f"Revise your HTML to fix this critique:\n{critique}\n\n"
                    f"Previous HTML:\n```html\n{current_html[:2000]}\n```\n\n"
                    "Output only the revised raw HTML."
                ),
            })
        else:
            user_content.append({
                "type": "text",
                "text": "Generate complete HTML with inline CSS to reproduce this screenshot.",
            })
        dev_messages.append({"role": "user", "content": user_content})

        is_dev_trainable = training_phase in (Phase.DEVELOPER, Phase.COMBINED)
        if not is_dev_trainable:
            model.disable_adapter_layers()
        try:
            with torch.no_grad():
                inputs = prepare_inputs(processor, dev_messages, [ref_image], model)
                prompt_len = inputs["input_ids"].shape[1]
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=processor.tokenizer.eos_token_id,
                )
        finally:
            if not is_dev_trainable:
                model.enable_adapter_layers()
        generated_ids = output_ids[0, prompt_len:]
        current_html = processor.decode(generated_ids, skip_special_tokens=True)

        episode.turns.append(TurnData(
            phase=Phase.DEVELOPER,
            input_ids=inputs["input_ids"][0].cpu(),
            vision_inputs=_vision_inputs(inputs),
            generated_ids=generated_ids.cpu(),
            text_output=current_html,
            step_idx=step_i,
        ))

        # --- Step environment ---
        step_resp = env_client.post(
            "/step",
            json={"html": current_html, "session_id": session_id},
        )
        step_resp.raise_for_status()
        result = step_resp.json()
        reward = float(result.get("reward", 0.0))
        done = bool(result.get("done", False))
        render_full_b64 = result.get("render_full")

        episode.developer_rewards.append(reward)
        episode.turns[-1].reward_after = reward

        if done:
            break

        # --- Critic turn ---
        is_crit_trainable = training_phase in (Phase.CRITIC, Phase.COMBINED)
        if not is_crit_trainable:
            model.disable_adapter_layers()

        try:
            render_curr = Image.open(
                io.BytesIO(base64.b64decode(render_full_b64))
            ).convert("RGB") if render_full_b64 else None

            crit_messages = [{"role": "system", "content": CRITIC_SYSTEM}]
            crit_content: list = [
                {"type": "text", "text": "Reference:"},
                {"type": "image", "image": ref_image},
            ]
            if render_prev_b64:
                prev_img = Image.open(
                    io.BytesIO(base64.b64decode(render_prev_b64))
                ).convert("RGB")
                crit_content += [
                    {"type": "text", "text": f"Previous render (critique was: {critique or 'none'}):"},
                    {"type": "image", "image": prev_img},
                ]
            if render_curr:
                crit_content += [
                    {"type": "text", "text": "Current render:"},
                    {"type": "image", "image": render_curr},
                ]
            crit_content.append({
                "type": "text",
                "text": "List specific differences or output DONE.",
            })
            crit_messages.append({"role": "user", "content": crit_content})

            images_for_critic = [ref_image]
            if render_prev_b64:
                images_for_critic.append(prev_img)
            if render_curr:
                images_for_critic.append(render_curr)

            with torch.no_grad():
                crit_inputs = prepare_inputs(processor, crit_messages, images_for_critic, model)
                crit_prompt_len = crit_inputs["input_ids"].shape[1]
                crit_output = model.generate(
                    **crit_inputs,
                    max_new_tokens=CRITIC_MAX_TOKENS,
                    do_sample=False,
                    pad_token_id=processor.tokenizer.eos_token_id,
                )
            crit_gen_ids = crit_output[0, crit_prompt_len:]
            critique = processor.decode(crit_gen_ids, skip_special_tokens=True)

            episode.turns.append(TurnData(
                phase=Phase.CRITIC,
                input_ids=crit_inputs["input_ids"][0].cpu(),
                vision_inputs=_vision_inputs(crit_inputs),
                generated_ids=crit_gen_ids.cpu(),
                text_output=critique,
                step_idx=step_i,
            ))

            if "DONE" in critique:
                break

        except Exception as exc:
            logger.warning("Critic failed at step %d: %s", step_i, exc)
            critique = None
        finally:
            if not is_crit_trainable:
                model.enable_adapter_layers()

        render_prev_b64 = render_full_b64

    return episode


# ---------------------------------------------------------------------------
# Policy gradient loss
# ---------------------------------------------------------------------------

def backward_pg_loss(
    model,
    episode: EpisodeRollout,
    advantages_per_dev_step: List[float],
    training_phase: Phase,
    device: str,
    scaler: torch.amp.GradScaler,
    num_rollouts: int,
) -> Optional[float]:
    """Accumulate gradients of the GRPO policy gradient loss for one rollout.

    Re-runs model forward pass with gradients over the stored sequences, calling
    backward() after each turn. The gradient equals that of the mean over turns
    and rollouts, but only one turn's graph is in memory, so it fits a 16 GB T4.

    Returns the rollout's mean loss, or None if it has no trainable turns.
    """
    trainable = [
        t for t in episode.turns
        if (training_phase == Phase.COMBINED or t.phase == training_phase)
        and len(t.generated_ids) > 0
    ]
    if not trainable:
        return None
    loss_sum = 0.0

    dev_step_idx = 0  # tracks which developer step we're on
    is_combined = (training_phase == Phase.COMBINED)

    for turn in episode.turns:
        # Combined: train all turns; otherwise only the matching phase
        if not is_combined and turn.phase != training_phase:
            dev_step_idx += (1 if turn.phase == Phase.DEVELOPER else 0)
            continue

        if turn.phase == Phase.DEVELOPER:
            advantage = advantages_per_dev_step[min(dev_step_idx, len(advantages_per_dev_step) - 1)]
            dev_step_idx += 1
        else:
            # Critic turn: use advantage of the NEXT developer step (or last)
            advantage = advantages_per_dev_step[min(dev_step_idx, len(advantages_per_dev_step) - 1)]

        if len(turn.generated_ids) == 0:
            continue

        # Same full input the policy saw when it generated: whole prompt + images
        gen_ids = turn.generated_ids.to(device)
        gen_len = len(gen_ids)
        full_ids = torch.cat([turn.input_ids.to(device), gen_ids]).unsqueeze(0)
        vision = {
            k: v.to(device, pick_dtype()) if v.is_floating_point() else v.to(device)
            for k, v in turn.vision_inputs.items()
        }
        outputs = model(
            input_ids=full_ids,
            attention_mask=torch.ones_like(full_ids),
            use_cache=False,
            logits_to_keep=gen_len + 1,
            **vision,
        )
        # Logits at position i predict token i + 1, so drop the last one
        gen_logits = outputs.logits[0, -(gen_len + 1):-1]

        log_probs = F.log_softmax(gen_logits.float(), dim=-1)
        token_log_probs = log_probs.gather(1, gen_ids.unsqueeze(1)).squeeze(1)
        seq_log_prob = token_log_probs.mean()

        loss = -advantage * seq_log_prob
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {turn.step_idx}")
        scaler.scale(loss / (len(trainable) * num_rollouts)).backward()
        loss_sum += loss.item()

    return loss_sum / len(trainable)


# ---------------------------------------------------------------------------
# train.jsonl writer
# ---------------------------------------------------------------------------

class TrainLog:
    """Writes one JSONL entry per episode tracking per-difficulty reward progression.

    Each line: {"iter": N, "easy": float|null, "medium": float|null,
                "hard": float|null, "mean": float|null, "loss": float}
    Difficulties are filled in as they are seen; unseen ones stay null.
    Default path: outputs/<checkpoint_dir_name>/train.jsonl
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "w", buffering=1, encoding="utf-8")
        self._last: dict[str, float] = {}
        self._iter = 0

    def write(self, difficulty: str, reward: float, loss: float) -> None:
        self._iter += 1
        self._last[difficulty] = reward
        entry: dict = {"iter": self._iter}
        for d in DIFFICULTIES:
            entry[d] = round(self._last[d], 4) if d in self._last else None
        seen = [entry[d] for d in DIFFICULTIES if entry[d] is not None]
        entry["mean"] = round(sum(seen) / len(seen), 4) if seen else None
        entry["loss"] = round(loss, 4)
        self._file.write(json.dumps(entry) + "\n")

    def close(self) -> None:
        self._file.close()
        logger.info("Train log written to %s", self.path)


# ---------------------------------------------------------------------------
# Training phase
# ---------------------------------------------------------------------------

def run_phase(
    model,
    processor,
    optimizer,
    scaler: torch.amp.GradScaler,
    phase: Phase,
    num_episodes: int,
    k_rollouts: int,
    log_writer: csv.DictWriter,
    train_log: "TrainLog | None" = None,
    deadline: Optional[float] = None,
) -> None:
    """Run one training phase (Developer or Critic) for num_episodes episodes."""
    import httpx

    env_client = httpx.Client(base_url=SERVER_URL, timeout=180.0)
    device = str(_device(model))

    episode_num = 0
    difficulty_cycle = iter(DIFFICULTIES * (num_episodes // len(DIFFICULTIES) + 1))

    while episode_num < num_episodes:
        if deadline is not None and time.time() > deadline:
            logger.warning("Time limit reached after %d episodes, saving and stopping.", episode_num)
            break
        difficulty = next(difficulty_cycle)
        sample_index = TRAIN_PAGES[(episode_num // len(DIFFICULTIES)) % len(TRAIN_PAGES)]

        # Collect K rollouts
        rollouts: List[EpisodeRollout] = []
        for k in range(k_rollouts):
            try:
                ep = rollout_episode(model, processor, env_client, difficulty, phase, sample_index)
                rollouts.append(ep)
            except Exception as exc:
                logger.warning("Rollout %d failed: %s", k, exc)

        if not rollouts:
            episode_num += 1
            continue

        # Compute shaped returns per rollout
        returns_per_rollout = [
            compute_step_returns(ep.developer_rewards)
            for ep in rollouts
        ]

        # Group-relative advantages
        adv_per_rollout = grpo_advantages(returns_per_rollout)

        # Policy gradient update for each rollout. Release cached blocks from
        # generation first: the loss pass needs large contiguous buffers.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model.train()
        optimizer.zero_grad()
        episode_loss = 0.0
        update_ok = True
        usable = [
            (ep, adv) for ep, adv in zip(rollouts, adv_per_rollout)
            if ep.developer_rewards
            and (phase != Phase.CRITIC or any(t.phase == Phase.CRITIC for t in ep.turns))
        ]
        try:
            for ep, adv in usable:
                loss = backward_pg_loss(model, ep, adv, phase, device, scaler, len(usable))
                if loss is not None:
                    episode_loss += loss / len(usable)
        except Exception as exc:
            # Gradients may be partly accumulated, so drop the whole update.
            logger.warning("Loss computation failed, skipping this update: %s", exc)
            update_ok = False
            episode_loss = float("nan")

        if update_ok and any(p.grad is not None for p in model.parameters()):
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], MAX_GRAD_NORM
            )
            scaler.step(optimizer)  # skipped by the scaler if fp16 gradients overflowed
            scaler.update()
            logger.info("Optimizer update: grad_norm=%.4f loss_scale=%.0f",
                        float(grad_norm), scaler.get_scale())
        optimizer.zero_grad()

        # Logging
        mean_terminal = float(sum(ep.R_terminal for ep in rollouts) / len(rollouts))
        mean_steps = float(sum(len(ep.developer_rewards) for ep in rollouts) / len(rollouts))
        logger.info(
            "Phase=%s ep=%d/%d diff=%s page=%d k=%d mean_R=%.4f mean_steps=%.1f loss=%.4f",
            phase.value, episode_num + 1, num_episodes, difficulty, sample_index,
            len(rollouts), mean_terminal, mean_steps,
            episode_loss,
        )
        log_writer.writerow({
            "phase": phase.value,
            "episode": episode_num,
            "difficulty": difficulty,
            "mean_terminal_reward": mean_terminal,
            "mean_steps": mean_steps,
            "loss": episode_loss,
        })
        if train_log is not None:
            train_log.write(difficulty, mean_terminal, episode_loss)

        episode_num += 1

        if episode_num % CHECKPOINT_EVERY == 0:
            ckpt = CHECKPOINT_DIR / f"{phase.value}_ep{episode_num}"
            ckpt.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ckpt)
            processor.save_pretrained(ckpt)
            logger.info("Checkpoint saved: %s", ckpt)

    env_client.close()

    # Final checkpoint
    final_ckpt = CHECKPOINT_DIR / f"{phase.value}_final"
    final_ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_ckpt)
    processor.save_pretrained(final_ckpt)
    logger.info("Final checkpoint saved: %s", final_ckpt)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    global MODEL_NAME, CHECKPOINT_DIR, MAX_STEPS, MAX_NEW_TOKENS

    configure_console()
    parser = argparse.ArgumentParser(description="PixelToPage GRPO training")
    parser.add_argument("--phase", choices=["developer", "critic", "alternate", "combined"],
                        default="alternate")
    parser.add_argument("--episodes", type=int, default=200,
                        help="Episodes for single-phase training")
    parser.add_argument("--episodes-per-phase", type=int, default=200,
                        help="Episodes per phase in alternating mode")
    parser.add_argument("--k-rollouts", type=int, default=4,
                        help="Rollouts per episode for GRPO")
    parser.add_argument("--num-phases", type=int, default=4,
                        help="Number of alternating phases")
    parser.add_argument("--model", type=str, default=MODEL_NAME)
    parser.add_argument("--checkpoint-dir", type=str, default=str(CHECKPOINT_DIR))
    parser.add_argument("--resume-from", type=str, default=None,
                        help="Path to a previously saved LoRA checkpoint to continue training from")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS,
                        help="Max developer turns per episode")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS,
                        help="Max tokens the Developer generates per turn")
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--max-minutes", type=float, default=None,
                        help="Stop after this many minutes and save the final checkpoint")
    args = parser.parse_args()

    torch.manual_seed(0)
    deadline = time.time() + args.max_minutes * 60 if args.max_minutes else None

    MAX_STEPS = args.max_steps
    MAX_NEW_TOKENS = args.max_new_tokens
    MODEL_NAME = args.model
    CHECKPOINT_DIR = Path(args.checkpoint_dir)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # Start environment server
    t = threading.Thread(target=_start_server, daemon=True)
    t.start()
    logger.info("Waiting for environment server …")
    _wait_for_server()
    logger.info("Environment server ready at %s", SERVER_URL)

    # Load model
    model, processor = setup_model(MODEL_NAME, resume_from=args.resume_from)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    # fp16 gradients underflow without loss scaling; a no-op for bf16 and CPU.
    scaler = torch.amp.GradScaler("cuda", enabled=pick_dtype() == torch.float16)

    # Reward log (CSV, in checkpoint dir)
    log_path = CHECKPOINT_DIR / "reward_log.csv"
    log_file = open(log_path, "w", newline="", buffering=1, encoding="utf-8")
    log_writer = csv.DictWriter(
        log_file,
        fieldnames=["phase", "episode", "difficulty", "mean_terminal_reward", "mean_steps", "loss"],
    )
    log_writer.writeheader()

    # train.jsonl (in outputs/<run>/, gitignored)
    run_name = CHECKPOINT_DIR.name
    train_log_path = Path("outputs") / run_name / "train.jsonl"
    train_log = TrainLog(train_log_path)
    logger.info("Train JSONL log: %s", train_log_path)

    try:
        if args.phase in ("developer", "critic", "combined"):
            phase = Phase(args.phase)
            run_phase(model, processor, optimizer, scaler, phase, args.episodes, args.k_rollouts,
                      log_writer, train_log, deadline)
        else:
            # Alternate: Developer → Critic → Developer → ...
            phases = [Phase.DEVELOPER, Phase.CRITIC] * (args.num_phases // 2)
            if args.num_phases % 2:
                phases.append(Phase.DEVELOPER)
            for p in phases:
                logger.info("Starting phase: %s", p.value)
                run_phase(model, processor, optimizer, scaler, p,
                          args.episodes_per_phase, args.k_rollouts, log_writer, train_log, deadline)
    finally:
        log_file.close()
        logger.info("Reward log written to %s", log_path)
        train_log.close()


if __name__ == "__main__":
    main()
