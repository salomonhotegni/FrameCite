import json
import time

import httpx
import openai
import pytest
from pydantic import SecretStr

from framecite.agent import TOOLS
from framecite.config import Settings
from framecite.openai_provider import OpenAIProvider, response_input
from framecite.schema import FrameCiteError
from framecite.storage import Trace


def test_provider_defaults_and_secret_exclusion():
    cfg = Settings(provider="openai", _env_file=None)
    assert cfg.model == "gpt-4.1-mini-2025-04-14"
    assert cfg.input_usd_per_million == 0.4
    cfg.openai_api_key = SecretStr("test-secret")
    assert cfg.provider_configured()
    assert "test-secret" not in json.dumps(cfg.evaluation_config())
    other = Settings(provider="anthropic", _env_file=None)
    assert other.model == "claude-haiku-4-5-20251001"
    assert other.output_usd_per_million == 5


def test_answer_model_is_a_default_only_beside_the_default_model():
    cfg = Settings(_env_file=None)
    answers = cfg.for_answers()
    assert (answers.model, answers.input_usd_per_million) == ("gpt-6-luna", 0.1)
    assert cfg.model == "gpt-4.1-mini-2025-04-14"  # Everything else keeps its model.
    prices = {"input_usd_per_million": 1, "output_usd_per_million": 2}
    assert Settings(provider="anthropic", _env_file=None).answer_model is None
    assert Settings(model="custom", **prices, _env_file=None).answer_model is None
    with pytest.raises(ValueError, match="answer models require"):
        Settings(answer_model="custom", _env_file=None)


def test_answers_are_charged_at_their_own_price(settings, store):
    provider = OpenAIProvider(settings, store)
    other = provider.using(settings.for_answers())
    assert other.store is store and other.cost(1_000_000, 0) == pytest.approx(0.1 * 1.1 * 1.2)
    assert provider.cost(1_000_000, 0) == pytest.approx(0.4 * 1.1 * 1.2)


def test_tool_call_image_results_preserve_protocol():
    result = response_input(
        [
            {"role": "user", "content": "Inspect this"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "inspect_segment",
                        "input": {"segment_id": "v-0"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_1",
                        "content": [
                            {"type": "text", "text": "Timestamp 1.2"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": "abcd",
                                },
                            },
                        ],
                    }
                ],
            },
        ]
    )
    assert result[1]["type"] == "function_call"
    assert result[2]["call_id"] == "call_1"
    assert result[2]["output"][1] == {
        "type": "input_image",
        "detail": "high",
        "image_url": "data:image/jpeg;base64,abcd",
    }


def test_real_sdk_request_serialization_and_budget(settings, store, monkeypatch):
    settings.openai_api_key = SecretStr("test-secret")
    original = openai.OpenAI
    captured = []

    def handler(request):
        payload = json.loads(request.content)
        captured.append(payload)
        if request.url.path.endswith("input_tokens"):
            return httpx.Response(200, json={"input_tokens": 200})
        assert store.budget()["committed_eur"] > 0
        assert payload["store"] is False
        assert payload["service_tier"] == "default"
        return httpx.Response(
            200,
            json={
                "id": "resp_test",
                "model": settings.model,
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call_2",
                        "name": "submit_answer",
                        "arguments": json.dumps(
                            {"status": "insufficient_evidence", "limitations": "No evidence."}
                        ),
                    }
                ],
                "usage": {"input_tokens": 200, "output_tokens": 40, "total_tokens": 240},
            },
        )

    monkeypatch.setattr(
        openai,
        "OpenAI",
        lambda **kwargs: original(
            **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler))
        ),
    )
    trace = Trace(settings)
    output = OpenAIProvider(settings, store).call(
        [{"role": "user", "content": "Question?"}],
        "Instructions",
        [TOOLS[-1]],
        trace,
        time.monotonic() + 30,
        tool_choice={"type": "tool", "name": "submit_answer"},
    )
    assert output[0]["input"]["status"] == "insufficient_evidence"
    assert captured[0]["input"] == captured[1]["input"]
    assert captured[1]["tool_choice"] == {"type": "function", "name": "submit_answer"}
    assert trace.calls == 1 and trace.input_tokens == 200
    assert "test-secret" not in trace.path.read_text()


def test_openai_timeout_keeps_reserved_budget(settings, store, monkeypatch):
    settings.openai_api_key = SecretStr("test-secret")
    original = openai.OpenAI

    def handler(request):
        if request.url.path.endswith("input_tokens"):
            return httpx.Response(200, json={"input_tokens": 200})
        raise httpx.ReadTimeout("Timeout", request=request)

    monkeypatch.setattr(
        openai,
        "OpenAI",
        lambda **kwargs: original(
            **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler))
        ),
    )
    with pytest.raises(FrameCiteError) as error:
        OpenAIProvider(settings, store).call([], "Test", [], Trace(settings), time.monotonic() + 30)
    assert error.value.code == "provider_error"
    assert store.budget()["committed_eur"] > 0


@pytest.mark.parametrize(
    "reason, tools, usable",
    [
        ("max_output_tokens", [], True),
        ("max_output_tokens", [TOOLS[-1]], False),  # Half a tool call cannot be trusted.
        ("content_filter", [], False),
    ],
)
def test_text_cut_at_the_limit_is_kept(settings, store, monkeypatch, reason, tools, usable):
    settings.openai_api_key = SecretStr("test-secret")
    original = openai.OpenAI
    text = {"type": "output_text", "text": "A board with an array and", "annotations": []}
    body = {
        "id": "resp_test",
        "model": settings.model,
        "status": "incomplete",
        "incomplete_details": {"reason": reason},
        "output": [{"type": "message", "id": "m", "role": "assistant", "content": [text]}],
        "usage": {"input_tokens": 200, "output_tokens": 400, "total_tokens": 600},
    }

    def handler(request):
        counting = request.url.path.endswith("input_tokens")
        return httpx.Response(200, json={"input_tokens": 200} if counting else body)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        openai,
        "OpenAI",
        lambda **kwargs: original(**kwargs, http_client=httpx.Client(transport=transport)),
    )

    def ask():
        messages = [{"role": "user", "content": "Describe"}]
        return OpenAIProvider(settings, store).call(
            messages, "", tools, Trace(settings), time.monotonic() + 30
        )

    if usable:
        assert ask() == [{"type": "text", "text": "A board with an array and"}]
    else:
        with pytest.raises(FrameCiteError, match="incomplete"):
            ask()
