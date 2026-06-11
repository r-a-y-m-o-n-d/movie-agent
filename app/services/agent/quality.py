"""Shared quality evaluation for cache hits, graph answers, and regenerate flow."""

from __future__ import annotations

import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.core.config import Settings
from app.core.logging import get_logger
from app.services.agent.llm_factory import create_llm_for_step
from app.services.agent.prompts import QUALITY_EVAL_SYSTEM_PROMPT

logger = get_logger(__name__)


_TOOL_EVIDENCE_KEYWORDS = ("recommend", "details", "imdb", "search", "similar", "where can i watch")
_SCORE_PATTERN = re.compile(r"\b(10|[1-9])\b")


def should_run_llm_quality_eval(
    settings: Settings,
    *,
    user_query: str,
    draft_response: str,
    tool_calls_made: list[str] | None = None,
) -> tuple[bool, str]:
    """
    Fast rule gate:
    - skip expensive quality eval on obviously adequate answers
    - trigger eval when confidence is low
    """
    text = (draft_response or "").strip()
    if not text:
        return True, "empty_response"
    if len(text) < settings.QUALITY_RULE_MIN_CHARS:
        return True, "too_short"
    q = (user_query or "").lower()
    needs_tools = any(k in q for k in _TOOL_EVIDENCE_KEYWORDS)
    if needs_tools and not (tool_calls_made or []):
        return True, "missing_tool_evidence"
    return False, "rule_pass"


def parse_quality_score(response_text: str) -> tuple[int, str]:
    text = str(response_text or "").strip()
    score = 5
    reason = text
    first_line = text.split("\n")[0] if text else ""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]

    match = _SCORE_PATTERN.search(first_line)
    if match:
        score = int(match.group(1))
    if len(lines) > 1:
        reason = lines[1]
    elif lines:
        reason = lines[0]
    return score, reason


async def evaluate_answer_quality(
    settings: Settings,
    *,
    user_query: str,
    draft_response: str,
    source: str,
    run_config: dict | None = None,
) -> tuple[int, str]:
    """
    Score 1–10 and short reason. ``source`` is ``cache`` | ``graph`` | ``regenerate`` for logging.
    """
    if not (draft_response or "").strip():
        return 1, "Empty response"

    llm = create_llm_for_step(settings, "quality")
    human = HumanMessage(
        content=(
            f"User request:\n{user_query}\n\n"
            f"Assistant draft to evaluate:\n{draft_response}\n\n"
            "Reply on line 1 with only an integer 1–10. Line 2: one short sentence."
        )
    )
    cfg = run_config or {}
    res = await llm.ainvoke(
        [SystemMessage(content=QUALITY_EVAL_SYSTEM_PROMPT), human],
        config=cfg,
    )
    text = str(res.content or "").strip()
    try:
        score, reason = parse_quality_score(text)
    except Exception as e:
        score = 5
        reason = text
        logger.warning("Quality parse failed (%s): %s", source, e)

    logger.debug("Quality [%s] score=%s", source, score)
    return score, reason
