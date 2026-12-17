"""context_builder must not save the 'no summary' placeholder, and must summarize long chats."""

from types import SimpleNamespace

from app.core.config import Settings
from app.services.agent import agent as agent_module
from app.services.agent.prompt_optimization import NO_SUMMARY_PLACEHOLDER


def _settings() -> Settings:
    return Settings(
        APP_NAME="test",
        DATABASE_URL="mysql+aiomysql://root:Admin123@localhost:3306/movie_agent_test",
        OPENAI_API_KEY="test",
        OMDB_API_KEY="k",
    )


class _FakeLLM:
    def __init__(self, text: str):
        self.text = text
        self.calls = 0

    async def ainvoke(self, *_args, **_kwargs):
        self.calls += 1
        return SimpleNamespace(content=self.text)


def _history(n: int) -> list[dict[str, str]]:
    roles = ("user", "assistant")
    return [{"role": roles[i % 2], "content": f"turn {i}"} for i in range(n)]


def _config(settings: Settings) -> dict:
    return {"configurable": {"settings": settings}}


async def test_short_chat_does_not_save_placeholder_as_summary(monkeypatch):
    fake = _FakeLLM("should not be used")
    monkeypatch.setattr(agent_module, "create_llm_for_step", lambda *_a, **_k: fake)
    settings = _settings()

    out = await agent_module.context_builder(
        {"user_query": "hi", "raw_history": _history(1), "history_summary": None},
        _config(settings),
    )

    assert fake.calls == 0
    assert out["history_summary"] == ""
    assert NO_SUMMARY_PLACEHOLDER in out["optimized_prompt"]


async def test_long_chat_with_saved_placeholder_still_gets_llm_summary(monkeypatch):
    fake = _FakeLLM("User likes 90s sci-fi.")
    monkeypatch.setattr(agent_module, "create_llm_for_step", lambda *_a, **_k: fake)
    settings = _settings()

    out = await agent_module.context_builder(
        {
            "user_query": "more like that",
            "raw_history": _history(settings.HISTORY_SUMMARY_MIN_MESSAGES),
            # Older conversations saved the placeholder as if it were a summary.
            "history_summary": NO_SUMMARY_PLACEHOLDER,
        },
        _config(settings),
    )

    assert fake.calls == 1
    assert out["history_summary"] == "User likes 90s sci-fi."


async def test_existing_real_summary_is_kept_without_llm_call(monkeypatch):
    fake = _FakeLLM("should not be used")
    monkeypatch.setattr(agent_module, "create_llm_for_step", lambda *_a, **_k: fake)
    settings = _settings()

    out = await agent_module.context_builder(
        {
            "user_query": "and another",
            "raw_history": _history(settings.HISTORY_SUMMARY_MIN_MESSAGES + 2),
            "history_summary": "User likes Nolan films.",
        },
        _config(settings),
    )

    assert fake.calls == 0
    assert out["history_summary"] == "User likes Nolan films."
