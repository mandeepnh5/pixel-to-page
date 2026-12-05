"""PixelToPage environment: multi-step, session-aware screenshot-to-HTML scoring."""
from __future__ import annotations

import base64
import io
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

from PIL import Image

from pixeltopage.dataset import load_pages
from pixeltopage.models import Action, Observation, RenderRequest, RenderResponse, State
from pixeltopage.server.rewards import extract_html
from pixeltopage.server.rewards.color_rewards import color_reward
from pixeltopage.server.rewards.content import content_factor
from pixeltopage.server.rewards.format_rewards import format_reward
from pixeltopage.server.rewards.position_rewards import position_reward
from pixeltopage.server.rewards.ssim_reward import ssim_reward
from pixeltopage.server.rewards.structural_rewards import structural_similarity_reward
from pixeltopage.server.rewards.text_block_rewards import text_block_reward
from pixeltopage.server.rewards.validity_rewards import html_validity_reward
from pixeltopage.server.rewards.visual_rewards import _render_html, clip_visual_reward

DEFAULT_MAX_STEPS = 5
DEFAULT_LOW_RES = (320, 240)
DEFAULT_FULL_RES = (640, 480)
MAX_SESSIONS = 256  # oldest sessions are dropped after this many

REWARD_WEIGHTS = {
    "format": 0.5,
    "validity": 0.5,
    "structural": 0.5,
    "text_block": 3.0,
    "position": 1.0,
    "color": 1.5,
    "clip": 2.5,
    "ssim": 1.5,
}
_WEIGHT_SUM = sum(REWARD_WEIGHTS.values())  # 11.0

# For a screenshot without its source HTML, only the image scores can be computed.
VISUAL_WEIGHTS = {"clip": 2.5, "color": 1.5, "ssim": 1.5}

DIFFICULTY_PROMPTS = {
    "easy": (
        "You are a UI-to-code assistant. Given a screenshot of a simple website, "
        "generate complete HTML with inline CSS. Output only raw HTML."
    ),
    "medium": (
        "You are a UI-to-code assistant. Given a screenshot of a website with navigation "
        "and multiple sections, generate complete HTML with inline CSS. Output only raw HTML."
    ),
    "hard": (
        "You are a UI-to-code assistant. Given a screenshot of a complex website with forms, "
        "tables, and rich layout, generate complete HTML with inline CSS. Output only raw HTML."
    ),
}
_DEFAULT_PROMPT = DIFFICULTY_PROMPTS["medium"]


def image_to_b64(image: Image.Image, width: Optional[int] = None) -> str:
    """PNG as base64. With width, scale down to that width and keep the aspect ratio."""
    if width is not None and image.width > width:
        height = max(1, round(image.height * width / image.width))
        image = image.resize((width, height), Image.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def render_or_blank(html: str, width: int, height: int) -> Image.Image:
    """Render HTML; a page that fails to render counts as a blank white page."""
    image = _render_html(extract_html(html), width=width, height=height)
    return image if image is not None else Image.new("RGB", (width, height), (255, 255, 255))


def score_html(html: str, ref_image: Image.Image, ref_html: str) -> tuple[dict, Image.Image]:
    """All eight scores and the weighted total for HTML against a target page."""
    completions = [[{"content": html}]]
    solutions = [ref_html]
    pred = render_or_blank(html, ref_image.width, ref_image.height)
    rewards = {
        "format": format_reward(completions)[0],
        "validity": html_validity_reward(completions)[0],
        "structural": structural_similarity_reward(completions, solution=solutions)[0],
        "text_block": text_block_reward(completions, solution=solutions)[0],
        "position": position_reward(completions, solution=solutions)[0],
        "color": color_reward(completions, image=[ref_image], pred_image=[pred])[0],
        "clip": clip_visual_reward(completions, image=[ref_image], pred_image=[pred])[0],
        "ssim": ssim_reward(completions, image=[ref_image], pred_image=[pred])[0],
    }
    raw = sum(REWARD_WEIGHTS[k] * rewards[k] for k in REWARD_WEIGHTS) / _WEIGHT_SUM
    rewards["total"] = raw * content_factor(pred, ref_image)
    return rewards, pred


def score_screenshot(html: str, ref_image: Image.Image) -> tuple[dict, Image.Image]:
    """Image-only score for a screenshot without source HTML (CLIP, color, SSIM).

    The page is rendered at the screenshot's width, so a wide desktop screenshot
    is compared with a wide render.
    """
    completions = [[{"content": html}]]
    width = min(max(ref_image.width, 320), 1600)
    pred = render_or_blank(html, width, min(max(ref_image.height, 240), 1200))
    rewards = {
        "color": color_reward(completions, image=[ref_image], pred_image=[pred])[0],
        "clip": clip_visual_reward(completions, image=[ref_image], pred_image=[pred])[0],
        "ssim": ssim_reward(completions, image=[ref_image], pred_image=[pred])[0],
    }
    raw = sum(VISUAL_WEIGHTS[k] * rewards[k] for k in VISUAL_WEIGHTS) / sum(VISUAL_WEIGHTS.values())
    rewards["total"] = raw * content_factor(pred, ref_image)
    return rewards, pred


@dataclass
class _Session:
    episode_id: str
    session_id: str
    difficulty: str
    sample: dict
    ref_image: Image.Image
    max_steps: int
    step_count: int = 0
    sample_index: int = 0


class PixelToPageEnvironment:
    """Screenshot-to-HTML environment with independent sessions.

    reset() picks a page, renders it and returns the screenshot with a session_id.
    step() scores HTML for that session and returns the reward and the render.
    An episode ends after max_steps steps; further steps are rejected.

    Args:
        max_steps: Default steps per episode (can be set per reset).
        low_res:   The width of render_low is low_res[0]; the aspect ratio is kept.
        full_res:  Size of the blank page used when a target page fails to render.
    """

    def __init__(
        self,
        max_steps: int = DEFAULT_MAX_STEPS,
        low_res: tuple = DEFAULT_LOW_RES,
        full_res: tuple = DEFAULT_FULL_RES,
    ):
        self._default_max_steps = max_steps
        self._low_res = low_res
        self._full_res = full_res
        self._dataset_indices: dict[str, int] = {"easy": 0, "medium": 0, "hard": 0, "mixed": 0}
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        self._last_session_id: Optional[str] = None
        self._lock = threading.Lock()

    def reset_page_order(self) -> None:
        """Start every difficulty from its first page again."""
        with self._lock:
            self._dataset_indices = {key: 0 for key in self._dataset_indices}

    def reset(
        self,
        difficulty: str = "mixed",
        max_steps: Optional[int] = None,
        sample_index: Optional[int] = None,
    ) -> Observation:
        """Start a new episode and return the target screenshot.

        Args:
            difficulty:   easy | medium | hard | mixed (all 15 pages).
            max_steps:    Steps for this episode; the server default when None.
            sample_index: Use this page instead of the next one in order.
        """
        key = difficulty if difficulty in ("easy", "medium", "hard") else "mixed"
        pages = load_pages(key)
        with self._lock:
            if sample_index is None:
                idx = self._dataset_indices[key]
                self._dataset_indices[key] = (idx + 1) % len(pages)
            else:
                idx = sample_index % len(pages)
        sample = pages[idx]

        ref_image = _render_html(sample["solution"])
        if ref_image is None:
            ref_image = Image.new("RGB", self._full_res, color=(255, 255, 255))

        session = _Session(
            episode_id=str(uuid.uuid4()),
            session_id=str(uuid.uuid4()),
            difficulty=difficulty,
            sample=sample,
            ref_image=ref_image,
            max_steps=max_steps if max_steps is not None else self._default_max_steps,
            sample_index=idx,
        )
        with self._lock:
            self._sessions[session.session_id] = session
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)
            self._last_session_id = session.session_id

        return Observation(
            done=False,
            session_id=session.session_id,
            screenshot_b64=image_to_b64(ref_image),
            prompt=DIFFICULTY_PROMPTS.get(difficulty, _DEFAULT_PROMPT),
            metadata={
                "episode_id": session.episode_id,
                "session_id": session.session_id,
                "sample_index": idx,
                "source": sample["source"],
                "difficulty": difficulty,
                "max_steps": session.max_steps,
                "low_res": list(self._low_res),
                "full_res": list(self._full_res),
            },
        )

    def step(self, action: Action) -> Observation:
        """Score the submitted HTML.

        Uses action.session_id, or the latest session when it is omitted.
        Raises RuntimeError for an unknown session or a finished episode.
        """
        with self._lock:
            session_id = action.session_id or self._last_session_id
            session = self._sessions.get(session_id) if session_id else None
            if session is None:
                raise RuntimeError("No active session. Call reset() first.")
            if session.step_count >= session.max_steps:
                raise RuntimeError(
                    f"Episode is over after {session.max_steps} steps. Call reset() to start a new one."
                )
            session.step_count += 1
            step_count = session.step_count
        done = step_count >= session.max_steps

        rewards, pred = score_html(action.html, session.ref_image, session.sample["solution"])

        return Observation(
            done=done,
            reward=rewards["total"],
            session_id=session_id,
            render_low=image_to_b64(pred, width=self._low_res[0]),
            render_full=image_to_b64(pred),
            metadata={
                "episode_id": session.episode_id,
                "session_id": session_id,
                "step_count": step_count,
                "difficulty": session.difficulty,
                "max_steps": session.max_steps,
                "rewards": rewards,
            },
        )

    def render(self, request: RenderRequest) -> RenderResponse:
        """Render HTML without scoring it."""
        image = render_or_blank(request.html, *self._full_res)
        return RenderResponse(
            image_b64=image_to_b64(image),
            image_low_b64=image_to_b64(image, width=self._low_res[0]),
        )

    @property
    def state(self) -> State:
        """Details of the most recently created session."""
        with self._lock:
            s = self._sessions.get(self._last_session_id) if self._last_session_id else None
        if s is None:
            return State()
        return State(
            episode_id=s.episode_id,
            session_id=s.session_id,
            step_count=s.step_count,
            sample_index=s.sample_index,
            max_steps=s.max_steps,
        )
