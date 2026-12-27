import base64
import time
from pathlib import Path

from .schema import FrameCiteError


def image_block(path):
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": base64.b64encode(Path(path).read_bytes()).decode("ascii"),
        },
    }


def rejected(exc, name, key_name):
    """Map an unambiguous provider rejection to an actionable error, or None if uncertain.

    A 4xx response means nothing was generated or billed, so its reservation can be released.
    Timeouts, connection failures and 5xx responses stay uncertain and keep theirs.
    """
    status = getattr(exc, "status_code", None)
    code = str(getattr(exc, "code", None) or "")
    if status in {401, 403}:
        return FrameCiteError(
            "provider_auth", f"{name} rejected the API key. Check {key_name} in .env", 502
        )
    if status == 429 and code == "insufficient_quota":
        return FrameCiteError(
            "provider_quota", f"Your {name} account has no remaining quota. Check its billing", 502
        )
    if status == 429:
        return FrameCiteError(
            "provider_rate_limited", f"{name} rate limit reached. Wait a moment and try again", 503
        )
    if status in {400, 404, 413, 422}:
        return FrameCiteError(
            "provider_rejected", f"{name} rejected the request; inspect the trace", 502
        )
    return None


def make_provider(settings, store):
    if settings.provider == "openai":
        from .openai_provider import OpenAIProvider

        return OpenAIProvider(settings, store)
    return Claude(settings, store)


class Claude:
    def __init__(self, settings, store):
        self.settings, self.store = settings, store

    def call(self, messages, system, tools, trace, deadline, max_tokens=1600, tool_choice=None):
        import anthropic

        if not self.settings.api_key.get_secret_value():
            raise FrameCiteError("provider_unconfigured", "Set ANTHROPIC_API_KEY in .env", 503)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FrameCiteError("deadline", "Request deadline exceeded", 504)
        if trace.calls >= 8:
            raise FrameCiteError("call_limit", "Model call limit reached", 422)
        trace.calls += 1
        cfg = self.settings
        client = anthropic.Anthropic(
            api_key=cfg.api_key.get_secret_value(), max_retries=0, timeout=min(45, remaining)
        )
        payload = dict(model=cfg.model, messages=messages, system=system)
        if tools:
            payload["tools"] = tools
        started = time.monotonic()
        reservation = None
        try:
            counted = client.messages.count_tokens(**payload)
            input_bound = int(counted.input_tokens * 1.05) + 256
            upper = self.cost(input_bound, max_tokens)
            reservation = self.store.reserve(trace.id, upper)
            trace.write("reservation", id=reservation, maximum_eur=upper)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.store.settle(reservation, 0)
                raise FrameCiteError("deadline", "Request deadline exceeded", 504)
            if tool_choice:
                payload["tool_choice"] = tool_choice
            response = client.messages.create(
                **payload, max_tokens=max_tokens, temperature=0, timeout=min(45, remaining)
            )
        except anthropic.APIError as exc:
            # An uncertain request may have been billed: retain its reservation.
            trace.write("provider_error", error_type=type(exc).__name__)
            if known := rejected(exc, "Anthropic", "ANTHROPIC_API_KEY"):
                if reservation:
                    self.store.settle(reservation, 0)
                raise known from exc
            raise FrameCiteError(
                "provider_error", "Inference provider failed; inspect trace and retry", 502
            ) from exc
        finally:
            client.close()
        usage = response.usage
        actual = self.cost(usage.input_tokens, usage.output_tokens)
        self.store.settle(reservation, actual)
        trace.input_tokens += usage.input_tokens
        trace.output_tokens += usage.output_tokens
        trace.cost += actual
        trace.write(
            "model",
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            estimated_eur=actual,
            duration=time.monotonic() - started,
        )
        return [block.model_dump(exclude_none=True) for block in response.content]

    def cost(self, inputs, outputs):
        s = self.settings
        return (
            (inputs * s.input_usd_per_million + outputs * s.output_usd_per_million)
            / 1_000_000
            * s.eur_per_usd
            * s.cost_margin
        )
