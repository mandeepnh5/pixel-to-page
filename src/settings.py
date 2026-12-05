"""Shared defaults: which models to use, and console setup.

Every default can be overridden with an environment variable or CLI flag.
"""
from __future__ import annotations

import sys

# Training / evaluation on Kaggle (1.06B parameters, Apache-2.0, not gated).
DEFAULT_TRAIN_MODEL = "OpenGVLab/InternVL3_5-1B-HF"

# Inference through Ollama, locally or on Kaggle. The name is created from
# ollama/Modelfile, which wraps a ~1 GB InternVL3-1B build.
DEFAULT_API_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL_NAME = "pixeltopage-small"


def configure_console() -> None:
    """Make stdout/stderr UTF-8.

    On Windows, redirected output defaults to cp1252, so printing a character
    such as an arrow raises UnicodeEncodeError.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
