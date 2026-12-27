"""OpenAI Responses adapter for the same agent/evidence protocol as Claude."""

import json
import time

from .provider import Claude, rejected
from .schema import FrameCiteError


def input_content(blocks):
    if isinstance(blocks, str):
        return [{"type": "input_text", "text": blocks}]
    result = []
    for block in blocks:
        if block["type"] == "text":
            result.append({"type": "input_text", "text": block["text"]})
        elif block["type"] == "image":
            source = block["source"]
            result.append(
                {
                    "type": "input_image",
                    "detail": "high",
                    "image_url": f"data:{source['media_type']};base64,{source['data']}",
                }
            )
    return result


def response_input(messages):
    result = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            result.append({"role": message["role"], "content": content})
            continue
        ordinary = []
        for block in content:
            if block["type"] == "tool_use":
                result.append(
                    {
                        "type": "function_call",
                        "call_id": block["id"],
                        "name": block["name"],
                        "arguments": json.dumps(block["input"]),
                    }
                )
            elif block["type"] == "tool_result":
                result.append(
                    {
                        "type": "function_call_output",
                        "call_id": block["tool_use_id"],
                        "output": input_content(block["content"]),
                    }
                )
            else:
                ordinary.append(block)
        if ordinary:
            if message["role"] == "assistant":
                result.append(
                    {
                        "role": "assistant",
                        "content": " ".join(b["text"] for b in ordinary if b["type"] == "text"),
                    }
                )
            else:
                result.append({"role": message["role"], "content": input_content(ordinary)})
    return result


class OpenAIProvider(Claude):
    def call(self, messages, system, tools, trace, deadline, max_tokens=1600, tool_choice=None):
        import openai

        cfg = self.settings
        if not cfg.openai_api_key.get_secret_value():
            raise FrameCiteError("provider_unconfigured", "Set OPENAI_API_KEY in .env", 503)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FrameCiteError("deadline", "Request deadline exceeded", 504)
        if trace.calls >= 8:
            raise FrameCiteError("call_limit", "Model call limit reached", 422)
        trace.calls += 1
        payload = {"model": cfg.model, "input": response_input(messages), "instructions": system}
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                    "strict": False,
                }
                for t in tools
            ]
        client = openai.OpenAI(
            api_key=cfg.openai_api_key.get_secret_value(), max_retries=0, timeout=min(45, remaining)
        )
        started = time.monotonic()
        reservation = None
        try:
            counted = client.responses.input_tokens.count(**payload)
            upper = self.cost(int(counted.input_tokens * 1.05) + 256, max_tokens)
            reservation = self.store.reserve(trace.id, upper)
            trace.write("reservation", id=reservation, maximum_eur=upper)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.store.settle(reservation, 0)
                raise FrameCiteError("deadline", "Request deadline exceeded", 504)
            extra = {}
            if tools:
                extra["parallel_tool_calls"] = False
                extra["tool_choice"] = (
                    {"type": "function", "name": tool_choice["name"]}
                    if tool_choice and tool_choice["type"] == "tool"
                    else "required"
                )
            response = client.responses.create(
                **payload,
                **extra,
                max_output_tokens=max_tokens,
                store=False,
                service_tier="default",
                timeout=min(45, remaining),
            )
        except openai.APIError as exc:
            trace.write("provider_error", error_type=type(exc).__name__)
            if known := rejected(exc, "OpenAI", "OPENAI_API_KEY"):
                if reservation:
                    self.store.settle(reservation, 0)
                raise known from exc
            raise FrameCiteError(
                "provider_error", "OpenAI request failed; inspect trace and retry", 502
            ) from exc
        finally:
            client.close()
        if response.usage is None:
            raise FrameCiteError(
                "provider_error", "OpenAI returned no usage; reservation retained", 502
            )
        actual = self.cost(response.usage.input_tokens, response.usage.output_tokens)
        self.store.settle(reservation, actual)
        trace.input_tokens += response.usage.input_tokens
        trace.output_tokens += response.usage.output_tokens
        trace.cost += actual
        trace.write(
            "model",
            provider="openai",
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            estimated_eur=actual,
            duration=time.monotonic() - started,
        )
        reason = getattr(response.incomplete_details, "reason", None)
        # Plain text that ran out of room is still usable. Cut-off tool arguments are not.
        shortened = not tools and reason == "max_output_tokens"
        if shortened:
            trace.write("text_shortened", max_tokens=max_tokens)
        elif response.status != "completed":
            raise FrameCiteError("invalid_output", "OpenAI response was incomplete", 422)
        blocks = []
        for item in response.output:
            if item.type == "function_call":
                try:
                    arguments = json.loads(item.arguments)
                except json.JSONDecodeError:
                    arguments = {"invalid_json": True}
                blocks.append(
                    {"type": "tool_use", "id": item.call_id, "name": item.name, "input": arguments}
                )
            elif item.type == "message":
                for part in item.content:
                    if part.type == "output_text":
                        blocks.append({"type": "text", "text": part.text})
        return blocks
