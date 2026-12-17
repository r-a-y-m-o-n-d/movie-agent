from langchain_core.messages import AIMessage, HumanMessage

from app.core.config import Settings
from app.services.agent.agent import (
    decide_quality_route,
    route_after_eval_gate,
    route_after_tools_decision,
)


def _settings() -> Settings:
    return Settings(
        APP_NAME="test",
        DATABASE_URL="mysql+aiomysql://root:Admin123@localhost:3306/movie_agent_test",
        OPENAI_API_KEY="test",
        OMDB_API_KEY="k",
    )


def test_route_after_tools_decision_to_tool_executor_when_tool_calls_exist():
    state = {
        "messages": [
            AIMessage(content="", tool_calls=[{"name": "search_movies", "args": {}, "id": "1"}])
        ]
    }
    assert route_after_tools_decision(state) == "tool_executor"


def test_route_after_tools_decision_to_synthesizer_without_tool_calls():
    state = {"messages": [HumanMessage(content="hello"), AIMessage(content="plain answer")]}
    assert route_after_tools_decision(state) == "synthesizer"


def test_route_after_eval_gate_switches_on_flag():
    assert route_after_eval_gate({"quality_needs_eval": True}) == "quality_eval"
    assert route_after_eval_gate({"quality_needs_eval": False}) == "end"


def test_decide_quality_route_ends_when_good_enough():
    settings = _settings()
    route = decide_quality_route(
        score=settings.QUALITY_GOOD_ENOUGH,
        quality_feedback="good",
        synthesis_pass_count=1,
        min_q=settings.QUALITY_MIN_SCORE,
        good_enough=settings.QUALITY_GOOD_ENOUGH,
        max_passes=settings.MAX_SYNTHESIS_PASSES,
    )
    assert route == "end"


def test_decide_quality_route_retries_mid_band_on_recoverable_feedback():
    settings = _settings()
    route = decide_quality_route(
        score=settings.QUALITY_MIN_SCORE,
        quality_feedback="missing important detail",
        synthesis_pass_count=1,
        min_q=settings.QUALITY_MIN_SCORE,
        good_enough=settings.QUALITY_GOOD_ENOUGH,
        max_passes=settings.MAX_SYNTHESIS_PASSES,
    )
    assert route == "synthesizer"


def test_decide_quality_route_returns_to_tool_path_when_evidence_missing():
    settings = _settings()
    route = decide_quality_route(
        score=settings.QUALITY_MIN_SCORE - 1,
        quality_feedback="missing_tool_evidence",
        synthesis_pass_count=1,
        min_q=settings.QUALITY_MIN_SCORE,
        good_enough=settings.QUALITY_GOOD_ENOUGH,
        max_passes=settings.MAX_SYNTHESIS_PASSES,
    )
    assert route == "tools_decision"


def test_decide_quality_route_ends_when_no_passes_remain():
    settings = _settings()
    route = decide_quality_route(
        score=settings.QUALITY_MIN_SCORE - 1,
        quality_feedback="missing_tool_evidence",
        synthesis_pass_count=settings.MAX_SYNTHESIS_PASSES,
        min_q=settings.QUALITY_MIN_SCORE,
        good_enough=settings.QUALITY_GOOD_ENOUGH,
        max_passes=settings.MAX_SYNTHESIS_PASSES,
    )
    assert route == "end"
