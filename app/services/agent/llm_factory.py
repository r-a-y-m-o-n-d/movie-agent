"""OpenAI chat models for all agent steps (required: OPENAI_API_KEY)."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from app.core.config import Settings


def _require_openai(settings: Settings) -> None:
    if not settings.openai_configured:
        raise RuntimeError(
            "OPENAI_API_KEY is required. The agent no longer supports Ollama; "
            "set OPENAI_API_KEY in the environment.",
        )


def create_chat_model(
    settings: Settings,
    *,
    model_name: str,
    temperature: float = 0.0,
) -> BaseChatModel:
    _require_openai(settings)
    return ChatOpenAI(
        api_key=settings.OPENAI_API_KEY,
        model=model_name,
        temperature=temperature,
    )


def create_llm_for_step(
    settings: Settings, step: str, *, use_fallback: bool = False
) -> BaseChatModel:
    """Maps logical steps to OpenAI model names (tiers + per-step overrides)."""
    _require_openai(settings)
    tiers = settings.openai_chat_tiers
    tier0 = tiers[0] if tiers else "gpt-4o-mini"
    tier1 = tiers[1] if len(tiers) > 1 else tiers[0]

    if step == "context":
        model = (settings.OPENAI_CHAT_MODEL_CONTEXT or "").strip() or tier0
    elif step == "tool_decision":
        model = (settings.OPENAI_CHAT_MODEL_TOOLS or "").strip() or tier0
    elif step == "quality":
        model = (settings.OPENAI_CHAT_MODEL_QUALITY or "").strip() or tier0
    else:  # synth
        if use_fallback:
            model = tier1
        else:
            model = tier0
    return create_chat_model(
        settings, model_name=model, temperature=0.0 if step != "synth" else 0.0
    )


def create_llm_for_synth_tier(settings: Settings, tier_index: int) -> BaseChatModel:
    """tier_index 0 = cheapest tier; 1+ = more expensive."""
    _require_openai(settings)
    tiers = settings.openai_chat_tiers
    if not tiers:
        tiers = ["gpt-4o-mini", "gpt-4o"]
    idx = max(0, min(tier_index, len(tiers) - 1))
    model_name = tiers[idx]
    temp = 0.15 if idx > 0 else 0.0
    return create_chat_model(settings, model_name=model_name, temperature=temp)


def get_llm_model_label(llm: BaseChatModel) -> str:
    m = getattr(llm, "model", None) or getattr(llm, "model_name", None)
    return str(m or "unknown")
