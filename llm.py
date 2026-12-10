"""One place for model calls: LiteLLM + Gemini on Vertex AI (same setup as Project 2).

The project ID comes from the environment, so the same code runs locally and on Cloud Run.
"""
import json
import os
import random
import time

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "agenticai-p3-zi2141")
os.environ.setdefault("GOOGLE_CLOUD_PROJECT", PROJECT)
os.environ.setdefault("VERTEXAI_PROJECT", PROJECT)

import litellm  # noqa: E402  (import after the env vars are set)

litellm.suppress_debug_info = True  # retries are handled below; don't print a banner for each one

MODEL_SMART = os.environ.get("MODEL_SMART", "vertex_ai/gemini-3.5-flash")       # analyst, interviews
MODEL_FAST = os.environ.get("MODEL_FAST", "vertex_ai/gemini-3.5-flash-lite")   # the 48 residents
LOCATION = "global"


def usage_of(resp) -> dict:
    """Token counts for one call, including how much of the prompt was served from cache."""
    u = resp.usage
    details = getattr(u, "prompt_tokens_details", None)
    return {
        "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens,
        "cached_tokens": (getattr(details, "cached_tokens", 0) or 0) if details else 0,
    }


MAX_ATTEMPTS = 4


def complete(model: str, messages: list[dict], **kw):
    """One model call, retried with exponential backoff + jitter.

    48 residents calling at once trips Vertex rate limits (429s); without retries a run
    loses decisions and slows to a crawl. Waits ~1s, 2s, 4s between attempts.
    """
    for attempt in range(MAX_ATTEMPTS):
        try:
            return litellm.completion(model=model, vertex_location=LOCATION, messages=messages, **kw)
        except (litellm.RateLimitError, litellm.ServiceUnavailableError, litellm.InternalServerError,
                litellm.Timeout, litellm.APIConnectionError):
            if attempt == MAX_ATTEMPTS - 1:
                raise
            time.sleep(2 ** attempt + random.random())


def complete_json(model: str, messages: list[dict], schema: dict, **kw) -> tuple[dict, dict]:
    """Structured output: the model must answer with JSON matching `schema`.

    Returns (parsed_json, usage). Raises ValueError if the reply still isn't valid JSON,
    so callers can decide what a failed decision means.
    """
    resp = complete(model, messages,
                    response_format={"type": "json_object", "response_schema": schema}, **kw)
    text = resp.choices[0].message.content or ""
    try:
        return json.loads(text), usage_of(resp)
    except json.JSONDecodeError as e:
        raise ValueError(f"Model did not return valid JSON: {text[:200]}") from e


if __name__ == "__main__":
    # Smoke test: one structured call to each model
    schema = {"type": "object",
              "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"}},
              "required": ["answer", "confidence"]}
    for model in (MODEL_FAST, MODEL_SMART):
        out, usage = complete_json(model, [{"role": "user",
                                            "content": "What borough is Mott Haven in? Answer in JSON."}], schema)
        print(model, "->", out, usage)