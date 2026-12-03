from itertools import count
from types import SimpleNamespace
from typing import cast

import httpx
import openai
import pytest
from tenacity import stop_after_attempt, wait_none

from agentdojo.agent_pipeline.llms import openai_llm
from agentdojo.agent_pipeline.llms.openai_llm import chat_completion_request


@pytest.fixture(autouse=True)
def fast_retry(monkeypatch):
    retrying = getattr(chat_completion_request, "retry")
    old_wait, old_stop = retrying.wait, retrying.stop
    retrying.wait = wait_none()
    retrying.stop = stop_after_attempt(2)
    monkeypatch.setattr(openai_llm, "_request_counter", count())
    yield
    retrying.wait, retrying.stop = old_wait, old_stop


def rate_limit_error() -> openai.RateLimitError:
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.com/v1/chat/completions"))
    return openai.RateLimitError("rate limited", response=response, body=None)


class FakeCompletions:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = outcomes
        self.calls: list[dict] = []

    def create(self, **kwargs) -> object:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def fake_client(outcomes: list[object]) -> tuple[openai.OpenAI, FakeCompletions]:
    completions = FakeCompletions(outcomes)
    client = cast(openai.OpenAI, SimpleNamespace(chat=SimpleNamespace(completions=completions)))
    return client, completions


def test_rate_limit_falls_back_to_second_key() -> None:
    first, first_calls = fake_client([rate_limit_error()])
    second, second_calls = fake_client(["ok"])

    assert chat_completion_request([first, second], "model", [], [], None) == "ok"
    assert len(first_calls.calls) == 1
    assert len(second_calls.calls) == 1


def test_starting_key_alternates_on_each_retry() -> None:
    first, first_calls = fake_client([rate_limit_error(), rate_limit_error()])
    second, second_calls = fake_client([rate_limit_error(), "ok"])

    assert chat_completion_request([first, second], "model", [], [], None) == "ok"
    assert len(first_calls.calls) == 1
    assert len(second_calls.calls) == 2


def test_raises_after_all_keys_and_retries_are_exhausted() -> None:
    first, first_calls = fake_client([rate_limit_error(), rate_limit_error()])
    second, second_calls = fake_client([rate_limit_error(), rate_limit_error()])

    with pytest.raises(openai.RateLimitError):
        chat_completion_request([first, second], "model", [], [], None)

    assert len(first_calls.calls) == 2
    assert len(second_calls.calls) == 2
