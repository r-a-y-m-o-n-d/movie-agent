from app.core.config import Settings
from app.services.agent.agent import create_llm_for_step
from app.services.agent.quality import parse_quality_score, should_run_llm_quality_eval


def _settings() -> Settings:
    return Settings(
        APP_NAME="test",
        DATABASE_URL="mysql+aiomysql://root:Admin123@localhost:3306/movie_agent_test",
        OPENAI_API_KEY="test",
        OPENAI_CHAT_MODEL_TIERS="best-synth,fallback-synth",
        OPENAI_CHAT_MODEL_CONTEXT="tiny-context",
        OPENAI_CHAT_MODEL_TOOLS="mid-tools",
        OPENAI_CHAT_MODEL_QUALITY="tiny-judge",
        OMDB_API_KEY="k",
    )


def test_step_model_routing_prefers_step_override():
    s = _settings()
    assert create_llm_for_step(s, "context").model_name == "tiny-context"
    assert create_llm_for_step(s, "tool_decision").model_name == "mid-tools"
    assert create_llm_for_step(s, "synth").model_name == "best-synth"
    assert create_llm_for_step(s, "quality").model_name == "tiny-judge"


def test_synth_fallback_model_used_on_retry():
    s = _settings()
    assert create_llm_for_step(s, "synth", use_fallback=True).model_name == "fallback-synth"


def test_quality_rule_gate_skips_llm_when_confident():
    s = _settings()
    needs_eval, reason = should_run_llm_quality_eval(
        s,
        user_query="Recommend sci-fi movies",
        draft_response="Here are several strong sci-fi picks with short reasons and release years.",
        tool_calls_made=["search_movies"],
    )
    assert needs_eval is False
    assert reason == "rule_pass"


def test_quality_rule_gate_triggers_on_short_response():
    s = _settings()
    needs_eval, reason = should_run_llm_quality_eval(
        s,
        user_query="Recommend movies",
        draft_response="Try Inception.",
        tool_calls_made=["search_movies"],
    )
    assert needs_eval is True
    assert reason == "too_short"


def test_parse_quality_score_handles_rating_format():
    score, reason = parse_quality_score("9/10\nHelpful and grounded in evidence.")
    assert score == 9
    assert reason == "Helpful and grounded in evidence."
