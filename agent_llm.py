"""
BananaAlgo — LLM Agent
OpenAI-compatible chat API adapter for user-provided LLMs (OpenAI, NVIDIA/Kimi, etc.)
"""
import json
import urllib.request
import urllib.error
from typing import Any, Dict, List, Optional


def _parse_llm_error_body(body_str: str, status_code: int) -> str:
    """Extract a helpful error message from API error response (OpenRouter/OpenAI shape)."""
    msg = body_str
    try:
        err = json.loads(body_str)
        if isinstance(err, dict):
            # OpenAI / OpenRouter: { "error": { "message": "...", "code": "..." } }
            err_obj = err.get("error") or err
            if isinstance(err_obj, dict):
                m = err_obj.get("message") or err.get("message")
                if m:
                    msg = m
                code = err_obj.get("code") or err.get("code")
                if code:
                    msg = f"{msg} (code: {code})"
            # Some providers: { "message": "..." } or nested provider error
            elif not msg or msg == "Provider returned error":
                alt = err.get("message") or (err.get("error") if isinstance(err.get("error"), str) else None)
                if alt:
                    msg = alt
            if (not msg or msg == "Provider returned error") and len(body_str) < 800:
                msg = body_str
            elif (not msg or msg == "Provider returned error") and len(body_str) >= 800:
                msg = msg or "Provider returned error"
                msg = f"{msg} — Raw response (first 500 chars): {body_str[:500]}"
    except Exception:
        if len(body_str) > 500:
            msg = body_str[:500] + "..."
    return msg

# Default configs for known providers
PROVIDER_DEFAULTS = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o",
        "extra_body": None,
    },
    "nvidia": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "default_model": "moonshotai/kimi-k2.5",
        "extra_body": {"chat_template_kwargs": {"thinking": False}},
    },
    "anthropic": {
        "base_url": "https://api.anthropic.com/v1",
        "default_model": "claude-3-5-sonnet-20241022",
        "extra_body": None,
    },
    "litellm": {
        "base_url": "http://localhost:4000/v1",
        "default_model": "gpt-4o",
        "extra_body": None,
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "openai/gpt-4o",
        "extra_body": None,
    },
}


def chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict]] = None,
    tool_choice: Optional[str] = None,
    max_tokens: int = 4096,
    temperature: float = 0.6,
    provider: str = "openai",
    extra_body: Optional[Dict] = None,
    thinking: bool = False,
) -> Dict[str, Any]:
    """
    Call OpenAI-compatible chat completion API.
    Supports OpenAI, NVIDIA (Kimi K2.5), and other providers.
    When thinking=True and provider=nvidia, enables Kimi thinking mode (returns reasoning_content).
    """
    url = base_url.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
    if tool_choice:
        payload["tool_choice"] = tool_choice

    # Provider-specific extras (e.g. NVIDIA Kimi chat_template_kwargs)
    defaults = PROVIDER_DEFAULTS.get(provider, {})
    merged_extra = dict(defaults.get("extra_body") or {})
    if extra_body:
        merged_extra.update(extra_body)
    # Override thinking mode for NVIDIA/Kimi (and LiteLLM when routing to Kimi)
    if provider == "nvidia":
        merged_extra["chat_template_kwargs"] = merged_extra.get("chat_template_kwargs") or {}
        merged_extra["chat_template_kwargs"]["thinking"] = thinking
    elif provider == "litellm" and thinking:
        merged_extra["chat_template_kwargs"] = merged_extra.get("chat_template_kwargs") or {}
        merged_extra["chat_template_kwargs"]["thinking"] = True
    elif provider == "openrouter" and thinking:
        merged_extra["reasoning"] = {"enabled": True}
    for k, v in merged_extra.items():
        payload[k] = v

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=86400) as resp:  # 24h for long-thinking models
            data = json.loads(resp.read().decode())
            return data
    except urllib.error.HTTPError as e:
        body_str = e.read().decode() if e.fp else str(e)
        msg = _parse_llm_error_body(body_str, e.code)
        raise RuntimeError(f"LLM API error {e.code}: {msg}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"LLM API connection error: {e.reason}")


def chat_completion_stream(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict]] = None,
    tool_choice: Optional[str] = None,
    max_tokens: int = 4096,
    temperature: float = 0.6,
    provider: str = "openai",
    extra_body: Optional[Dict] = None,
    thinking: bool = False,
):
    """
    Stream OpenAI-compatible chat completion. Yields (reasoning_delta, content_delta) tuples.
    When stream ends, yields (None, None) and the final message dict is in the generator's
    .result attribute after iteration (for tool_calls handling).
    """
    url = base_url.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if tools:
        payload["tools"] = tools
    if tool_choice:
        payload["tool_choice"] = tool_choice

    defaults = PROVIDER_DEFAULTS.get(provider, {})
    merged_extra = dict(defaults.get("extra_body") or {})
    if extra_body:
        merged_extra.update(extra_body)
    if provider == "nvidia":
        merged_extra["chat_template_kwargs"] = merged_extra.get("chat_template_kwargs") or {}
        merged_extra["chat_template_kwargs"]["thinking"] = thinking
    elif provider == "litellm" and thinking:
        merged_extra["chat_template_kwargs"] = merged_extra.get("chat_template_kwargs") or {}
        merged_extra["chat_template_kwargs"]["thinking"] = True
    elif provider == "openrouter" and thinking:
        merged_extra["reasoning"] = {"enabled": True}
    for k, v in merged_extra.items():
        payload[k] = v

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=86400) as resp:  # 24h for long-thinking models
            full_message: Dict[str, Any] = {"content": "", "reasoning_content": ""}
            buffer = ""
            for line_bytes in resp:
                buffer += line_bytes.decode("utf-8", errors="replace")
                while "\n" in buffer or buffer.endswith("\n"):
                    idx = buffer.find("\n")
                    if idx >= 0:
                        line = buffer[:idx].strip()
                        buffer = buffer[idx + 1:]
                    else:
                        line = buffer.strip()
                        buffer = ""
                    if line.startswith("data: "):
                        data = line[6:].strip()
                        if data == "[DONE]":
                            yield ("_done_", full_message)
                            return
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("error"):
                            err = chunk["error"]
                            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                            raise RuntimeError(f"LLM API error in stream: {msg}")
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        msg_obj = choices[0].get("message") or {}
                        reasoning_delta = delta.get("reasoning_content") or msg_obj.get("reasoning_content") or ""
                        content_delta = delta.get("content") or msg_obj.get("content") or ""
                        # OpenRouter uses reasoning_details array: [{type:"reasoning.text", text:"..."}]
                        if not reasoning_delta and (delta.get("reasoning_details") or msg_obj.get("reasoning_details")):
                            rd_list = delta.get("reasoning_details") or msg_obj.get("reasoning_details") or []
                            if isinstance(rd_list, list):
                                full_message.setdefault("reasoning_details", []).extend(rd_list)
                                for item in rd_list:
                                    if isinstance(item, dict) and item.get("type") == "reasoning.text":
                                        t = item.get("text")
                                        if isinstance(t, str) and t:
                                            reasoning_delta += t
                        # Also check delta.reasoning (OpenRouter alias)
                        if not reasoning_delta:
                            r = delta.get("reasoning") or msg_obj.get("reasoning")
                            if isinstance(r, str) and r:
                                reasoning_delta = r
                        if not isinstance(reasoning_delta, str):
                            reasoning_delta = str(reasoning_delta) if reasoning_delta else ""
                        if not isinstance(content_delta, str):
                            content_delta = str(content_delta) if content_delta else ""
                        if isinstance(reasoning_delta, str) and reasoning_delta:
                            full_message["reasoning_content"] = (full_message.get("reasoning_content") or "") + reasoning_delta
                        if isinstance(content_delta, str) and content_delta:
                            full_message["content"] = (full_message.get("content") or "") + content_delta
                        if reasoning_delta or content_delta:
                            yield (reasoning_delta, content_delta)
                        if "tool_calls" in delta and delta["tool_calls"]:
                            for tc in delta["tool_calls"]:
                                idx_tc = tc.get("index", 0)
                                if "tool_calls" not in full_message:
                                    full_message["tool_calls"] = []
                                while len(full_message.get("tool_calls", [])) <= idx_tc:
                                    full_message.setdefault("tool_calls", []).append({})
                                existing = full_message["tool_calls"][idx_tc]
                                if "id" in tc:
                                    existing["id"] = existing.get("id", "") + (tc.get("id") or "")
                                if "function" in tc:
                                    fn = tc["function"]
                                    existing["function"] = existing.get("function") or {}
                                    if "name" in fn:
                                        existing["function"]["name"] = (existing["function"].get("name") or "") + (fn.get("name") or "")
                                    if "arguments" in fn:
                                        existing["function"]["arguments"] = (existing["function"].get("arguments") or "") + (fn.get("arguments") or "")
            yield ("_done_", full_message)
    except urllib.error.HTTPError as e:
        body_str = e.read().decode() if e.fp else str(e)
        msg = _parse_llm_error_body(body_str, e.code)
        raise RuntimeError(f"LLM API error {e.code}: {msg}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"LLM API connection error: {e.reason}")
