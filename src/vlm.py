"""Vision-language model helpers shared by train.py and eval_lora.py.

Uses the generic transformers Auto classes. The defaults are tested with
InternVL; LORA_TARGET_MODULES expects the same language-model layer names.
"""
from __future__ import annotations

from typing import Any

import torch

# Only adapt the language model: the vision tower has q_proj/k_proj/v_proj too.
LORA_TARGET_MODULES = (
    r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
)


def pick_dtype() -> torch.dtype:
    """bf16 where the GPU supports it natively, else fp16 (Kaggle T4), else fp32 (CPU)."""
    if not torch.cuda.is_available():
        return torch.float32
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def load_vlm(model_name: str) -> tuple[Any, Any]:
    """Load (model, processor) for an image-text-to-text model on one device."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        dtype=pick_dtype(),
        # One device on purpose: a ~1B model fits on a single T4, and splitting
        # it across Kaggle's two T4s only adds transfer overhead.
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
    )
    return model, processor


def prepare_inputs(processor, messages: list, images: list, model) -> dict:
    """Apply the chat template and processor; return tensors on the model's device."""
    param = next(model.parameters())
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images or None, return_tensors="pt")
    return {
        k: v.to(param.device, pick_dtype()) if v.is_floating_point() else v.to(param.device)
        for k, v in inputs.items()
    }
