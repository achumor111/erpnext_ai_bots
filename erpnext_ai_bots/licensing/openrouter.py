"""OpenRouter API client.

Sends chat-completion requests to https://openrouter.ai/api/v1/chat/completions
using the user's BYOK API key stored in AI Bot Settings.

OpenRouter is OpenAI-compatible, so we use the same tool/function-call format.
Streaming is supported via Server-Sent Events.
"""
import frappe
import json
import re
import time
import requests
from frappe import _

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
CHAT_COMPLETIONS_URL = f"{OPENROUTER_BASE_URL}/chat/completions"
MODELS_URL = f"{OPENROUTER_BASE_URL}/models"
CONNECT_TIMEOUT_SECONDS = 15
STREAM_READ_TIMEOUT_SECONDS = 45

# Default OpenRouter model. The ":free" suffix keeps the community build on
# OpenRouter's zero-cost provider route when no free model is configured.
DEFAULT_MODEL = "openrouter/free"


class OpenRouterClient:
    """Thin wrapper around the OpenRouter chat-completions API.

    Uses the API key stored in AI Bot Settings → OpenRouter API Key.
    Supports streaming and OpenAI-format function/tool calling.
    """

    def __init__(self):
        settings = frappe.get_cached_doc("AI Bot Settings")

        
        api_key = None
        try:
            if settings.openrouter_api_key:
                api_key = settings.get_password("openrouter_api_key")
        except Exception:
            pass

        if not api_key:
            # Fallback: reuse the shared API Key field
            try:
                if settings.api_key:
                    api_key = settings.get_password("api_key")
            except Exception:
                pass

        if not api_key:
            frappe.throw(
                _(
                    "OpenRouter API key is not configured. "
                    "Set it in AI Bot Settings → OpenRouter API Key "
                    "(or the shared API Key field as a fallback)."
                )
            )
        self._api_key = api_key
        self._site_url = frappe.utils.get_url()
        self._site_name = frappe.get_conf().get("site_name", "ERPNext AI Bots")

    # ── public API ──────────────────────────────────────────────────

    def send_streaming(
        self,
        messages: list,
        model: str = None,
        system: str = None,
        tools: list = None,
        max_tokens: int = 1024,
        on_delta=None,
    ) -> dict:
        #frappe.throw("OPENROUTER SEND_STREAMING CALLED")
        Send a streaming chat-completion request to OpenRouter.

        Args:
            messages: List of ``{"role": ..., "content": ...}`` dicts.
            model: OpenRouter model slug (e.g. ``"openai/gpt-4o"``).
                   Falls back to ``DEFAULT_MODEL`` if None.
            system: System prompt string, injected as the first message.
            tools: OpenAI-format tool schemas for function calling.
            on_delta: Optional callback invoked with each text delta string.

        Returns:
            Dict with keys:
              - text (str): Full assembled response text.
              - usage (dict): ``{input_tokens, output_tokens}``.
              - function_calls (list): Completed function-call descriptors::

                    [{"id": "call_...", "call_id": "call_...",
                      "name": "tool_name", "arguments": "{...}"}]

              - finish_reason (str): "stop" | "tool_calls"
        """
        api_messages = []
        if system:
            api_messages.append({"role": "system", "content": system})
        api_messages.extend(messages)

        payload: dict = {
            "model": model or DEFAULT_MODEL,
            "messages": api_messages,
            "stream": True,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto" 

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            # OpenRouter recommends these headers for attribution / rate-limit
            "HTTP-Referer": self._site_url,
            "X-Title": self._site_name,
        }

        frappe.log_error(
            title="OPENROUTER DEBUG",
            message=f"""
            Model: {payload.get('model')}
            API Key Prefix: {self._api_key[:10]}...
            URL: {CHAT_COMPLETIONS_URL}
            """,
        )
        frappe.logger().info(f"Model: {payload.get('model')}")
        frappe.logger().info(f"API Key Prefix: {self._api_key[:10]}...")
        frappe.logger().info(f"URL: {CHAT_COMPLETIONS_URL}")
        start_time = time.time()
        resp = self._post_chat_completion_with_retry(headers=headers, payload=payload)
        request_time_ms = int((time.time() - start_time) * 1000)
        frappe.logger().info(
            f"OpenRouter request completed status={resp.status_code} duration_ms={request_time_ms} model={payload.get('model')}"
        )

        if resp.status_code == 402:
            affordable_tokens = self._extract_affordable_tokens(resp.text)
            retry_tokens = min(max_tokens, affordable_tokens or 0)
            if retry_tokens and retry_tokens < max_tokens:
                resp.close()
                payload["max_tokens"] = retry_tokens
                resp = self._post_chat_completion_with_retry(headers=headers, payload=payload)
                request_time_ms = int((time.time() - start_time) * 1000)
                frappe.logger().info(
                    f"OpenRouter request retried due to 402 status; duration_ms={request_time_ms} model={payload.get('model')}"
                )

        if resp.status_code != 200:
            frappe.throw(
                _("OpenRouter API error ({0}): {1}").format(
                    resp.status_code, resp.text[:500]
                )
            )
        frappe.logger().info(
        f"OpenRouter Response Status: {resp.status_code}"
        )
        return self._consume_stream(resp, on_delta=on_delta)
    

    def get_available_models(self) -> list:
        """Return a list of model IDs available on OpenRouter."""
        headers = {
            "Authorization": f"Bearer {self._api_key}",
        }
        resp = requests.get(MODELS_URL, headers=headers, timeout=15)
        if resp.status_code != 200:
            return []
        data = resp.json()
        return [m["id"] for m in data.get("data", [])]

    # ── stream parser ────────────────────────────────────────────────

    def _post_chat_completion(self, headers: dict, payload: dict) -> requests.Response:
        return requests.post(
            CHAT_COMPLETIONS_URL,
            headers=headers,
            json=payload,
            stream=True,
            timeout=(CONNECT_TIMEOUT_SECONDS, STREAM_READ_TIMEOUT_SECONDS),
        )

    def _post_chat_completion_with_retry(self, headers: dict, payload: dict) -> requests.Response:
        resp = self._post_chat_completion(headers=headers, payload=payload)
        if resp.status_code not in {500, 502, 503, 504}:
            return resp

        resp.close()
        time.sleep(1)
        return self._post_chat_completion(headers=headers, payload=payload)

    @staticmethod
    def _extract_affordable_tokens(error_text: str) -> int:
        """Read OpenRouter's "can only afford N" token hint from 402 errors."""
        match = re.search(r"can only afford\s+([\d,]+)", error_text or "", re.IGNORECASE)
        if not match:
            return 0
        return int(match.group(1).replace(",", ""))

    def _consume_stream(self, resp: requests.Response, on_delta=None) -> dict:
        """Parse the OpenAI-compatible SSE stream from OpenRouter.

        OpenRouter uses the same chunk format as OpenAI:
          - ``choices[0].delta.content`` for text deltas
          - ``choices[0].delta.tool_calls`` for function-call deltas
          - ``choices[0].finish_reason`` on the final chunk
          - ``usage`` on the final chunk (when stream_options.include_usage=True,
            or sometimes included by default)
        """
        full_text = ""
        finish_reason = "stop"
        usage: dict = {}

        # Tool-call assembly: keyed by index (int) as OpenAI streams them
        # by index rather than by id.
        _pending: dict = {}  # index -> {"id", "name", "args_buf"}

        for line_bytes in resp.iter_lines():
            if not line_bytes:
                continue
            line = (
                line_bytes.decode("utf-8")
                if isinstance(line_bytes, bytes)
                else line_bytes
            )
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str.strip() == "[DONE]":
                break

            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            # Usage may appear on the last chunk
            if chunk.get("usage"):
                u = chunk["usage"]
                usage = {
                    "input_tokens": u.get("prompt_tokens", 0),
                    "output_tokens": u.get("completion_tokens", 0),
                }

            choices = chunk.get("choices", [])
            if not choices:
                continue

            choice = choices[0]
            delta = choice.get("delta", {})

            # Text delta
            text_delta = delta.get("content") or ""
            if text_delta:
                full_text += text_delta
                if on_delta:
                    on_delta(text_delta)

            # Tool-call deltas
            tool_call_deltas = delta.get("tool_calls") or []
            for tc_delta in tool_call_deltas:
                idx = tc_delta.get("index", 0)
                if idx not in _pending:
                    _pending[idx] = {"id": "", "name": "", "args_buf": ""}

                entry = _pending[idx]
                if tc_delta.get("id"):
                    entry["id"] = tc_delta["id"]
                fn = tc_delta.get("function", {})
                if fn.get("name"):
                    entry["name"] = fn["name"]
                if fn.get("arguments"):
                    entry["args_buf"] += fn["arguments"]

            # Finish reason
            fr = choice.get("finish_reason")
            if fr:
                finish_reason = fr

        # Assemble completed function calls
        function_calls = []
        for idx in sorted(_pending.keys()):
            entry = _pending[idx]
            if entry["name"]:
                function_calls.append({
                    "id": entry["id"],
                    "call_id": entry["id"],  # same field used by orchestrator
                    "name": entry["name"],
                    "arguments": entry["args_buf"] or "{}",
                })

        return {
            "text": full_text,
            "usage": usage,
            "function_calls": function_calls,
            "finish_reason": finish_reason,
        }
