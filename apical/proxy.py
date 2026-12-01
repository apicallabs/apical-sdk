"""Apical Arbor In-Line LLM Schema Pruning & Model Routing Reverse Proxy (apical-proxy).

Sits transparently between developer IDEs/agents (Cursor, Continue, Aider, LangChain)
and upstream model providers (OpenAI, Anthropic, local vLLM).

Intercepts prompt requests containing dozens of tool/function schemas, extracts the user's
current turn query, routes against the local zero-retention Apical Enclave in < 10 ms,
prunes non-relevant tool schemas, records cryptographic zero-retention telemetry,
and forwards the streamlined payload upstream.

Compatible with:
- OpenAI API: POST /v1/chat/completions (streaming SSE and non-streaming)
- Anthropic API: POST /v1/messages (streaming SSE and non-streaming)
- Transparent passthrough for all other endpoints (/v1/models, /v1/embeddings)
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import httpx

from apical.catalog import get_default_registry
from apical.enclave_client import EnclaveDirectClient, EnclaveRPCError
from apical.telemetry import (
    DEFAULT_TELEMETRY_LOG,
    ZeroRetentionTelemetryLogger,
    get_telemetry_logger,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [apical-proxy] %(message)s",
)
logger = logging.getLogger("ApicalProxy")

HOP_BY_HOP_HEADERS = {
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "upgrade",
}


def _join_upstream_url(base_url: str, path: str) -> str:
    """Join upstream base URL with request path, deduplicating /v1 when appropriate."""
    base = base_url.rstrip("/")
    if not path.startswith("/"):
        path = "/" + path

    # Deduplicate /v1 when base_url ends with /v1 and path starts with /v1/
    if base.endswith("/v1") and path.startswith("/v1/"):
        path = path[3:]

    return f"{base}{path}"


def translate_openai_to_anthropic_body(body: Dict[str, Any]) -> Dict[str, Any]:
    """Translate an OpenAI chat completion request body to Anthropic /v1/messages format."""
    messages = body.get("messages", [])
    system_parts: List[str] = []
    anthropic_messages: List[Dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "system":
            if isinstance(content, str):
                system_parts.append(content)
            elif isinstance(content, list):
                for p in content:
                    if isinstance(p, dict) and "text" in p:
                        system_parts.append(str(p["text"]))
                    elif isinstance(p, str):
                        system_parts.append(p)
        else:
            anthropic_messages.append({"role": role, "content": content})

    anthropic_body: Dict[str, Any] = {
        "model": body.get("model", "claude-sonnet-5-5"),
        "messages": anthropic_messages,
        "max_tokens": body.get("max_tokens") or 4096,
    }

    if system_parts:
        anthropic_body["system"] = "\n\n".join(system_parts)
    if "temperature" in body:
        anthropic_body["temperature"] = body["temperature"]
    if "top_p" in body:
        anthropic_body["top_p"] = body["top_p"]
    if "stream" in body:
        anthropic_body["stream"] = bool(body["stream"])
    if "stop" in body:
        stop = body["stop"]
        anthropic_body["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)

    # Convert OpenAI tools schema to Anthropic input_schema
    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        anthropic_tools: List[Dict[str, Any]] = []
        for t in tools:
            if isinstance(t, dict):
                fn = t.get("function", t)
                tool_entry: Dict[str, Any] = {
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                }
                schema = fn.get("parameters") or t.get("input_schema") or {
                    "type": "object",
                    "properties": {},
                }
                tool_entry["input_schema"] = schema
                anthropic_tools.append(tool_entry)
        if anthropic_tools:
            anthropic_body["tools"] = anthropic_tools

    return anthropic_body


def translate_anthropic_to_openai_response(
    resp_data: Dict[str, Any],
    routed_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Translate an Anthropic /v1/messages response into OpenAI chat.completion format."""
    text_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []

    content = resp_data.get("content", [])
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict):
                b_type = block.get("type")
                if b_type == "text":
                    text_parts.append(str(block.get("text", "")))
                elif b_type == "tool_use":
                    tool_calls.append({
                        "id": str(block.get("id", f"call_{len(tool_calls)}")),
                        "type": "function",
                        "function": {
                            "name": str(block.get("name", "")),
                            "arguments": json.dumps(block.get("input", {})),
                        },
                    })
            elif isinstance(block, str):
                text_parts.append(block)
    elif isinstance(content, str):
        text_parts.append(content)

    message_obj: Dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text_parts) if text_parts else None,
    }
    if tool_calls:
        message_obj["tool_calls"] = tool_calls

    stop_reason = resp_data.get("stop_reason")
    if stop_reason == "tool_use":
        finish_reason = "tool_calls"
    elif stop_reason == "max_tokens":
        finish_reason = "length"
    elif stop_reason in ("end_turn", "stop_sequence"):
        finish_reason = "stop"
    else:
        finish_reason = stop_reason or "stop"

    usage_data = resp_data.get("usage", {})
    prompt_tokens = int(usage_data.get("input_tokens", 0))
    completion_tokens = int(usage_data.get("output_tokens", 0))

    return {
        "id": str(resp_data.get("id") or f"chatcmpl-{int(time.time() * 1000)}"),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": str(resp_data.get("model") or routed_model or "claude-sonnet-5-5"),
        "choices": [
            {
                "index": 0,
                "message": message_obj,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


DEFAULT_MODEL_TIERS: Dict[int, str] = {
    0: "gemini-3.8-flash",
    1: "claude-sonnet-5-5",
    2: "gemini-4-argon",
    3: "gemini-4-carbon",
    4: "gemini-4-hydrogen",
    5: "gemini-4-neon",
}


def extract_user_query(messages: List[Dict[str, Any]]) -> str:
    """Extract natural language text of the latest user turn from messages array."""
    if not messages:
        return ""

    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content.strip()
            elif isinstance(content, list):
                # Handle OpenAI / Anthropic multi-part content blocks
                parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        parts.append(str(part.get("text", "")))
                    elif isinstance(part, str):
                        parts.append(part)
                return " ".join(parts).strip()
    return ""


def extract_gemini_user_query(contents: List[Dict[str, Any]]) -> str:
    """Extract natural language text of the latest user turn from Gemini contents array."""
    if not contents:
        return ""

    for item in reversed(contents):
        role = item.get("role")
        if role in ("user", None, ""):
            parts = item.get("parts", [])
            text_parts = []
            for p in parts:
                if isinstance(p, dict) and "text" in p:
                    text_parts.append(str(p["text"]))
                elif isinstance(p, str):
                    text_parts.append(p)
            if text_parts:
                return " ".join(text_parts).strip()
    return ""


def calculate_tools_tokens(tools: List[Dict[str, Any]]) -> int:
    """Calculate approximate token footprint for a list of tool schemas."""
    total_chars = sum(len(json.dumps(t, separators=(",", ":"))) for t in tools)
    return max(1, total_chars // 4)


_NONZERO_EXIT_CODE_RE = re.compile(
    r"\b(?:exit(?:ed)?(?:\s+with)?\s+(?:code|status)|return\s*code)\s*:?\s*(?:-\s*[1-9]\d*|[1-9]\d*)\b",
    re.IGNORECASE,
)
_TRACEBACK_SIGNAL = "traceback (most recent call last):"
_EXCEPTION_SIGNAL_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9_]*)?Exception\b|\bexception\s*:|\b[A-Z][A-Za-z0-9_]*Error\s*:"
)
_JSON_OK_FALSE_RE = re.compile(r'"ok"\s*:\s*false\b', re.IGNORECASE)
_JSON_ERROR_RE = re.compile(
    r'"error"\s*:\s*(?!\s*(?:null|false|""|\{\}|\[\])\s*(?:[,}]|$))',
    re.IGNORECASE,
)
_URL_STRIP_RE = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
_FILE_EXT_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_/@:])([A-Za-z0-9_.\-/]+\.(?:py|php|js|ts|tsx|jsx|mjs|cjs|rs|go|java|c|cpp|cc|h|hpp|cs|rb|sh|bash|zsh|sql|json|ya?ml|toml|md|html|css|scss|xml|env|ini|cfg|conf|lock|txt|csv|log|proto|graphql|tf))\b",
    re.IGNORECASE,
)
_PATH_ARG_KEYS = frozenset({
    "path",
    "file",
    "file_path",
    "filepath",
    "filename",
    "target_file",
    "source_file",
    "absolute_path",
    "targetpath",
    "source_path",
})
_MIME_PREFIXES = ("application/", "text/", "image/", "audio/", "video/", "multipart/", "font/")
_MAX_ACTIVE_FILES_HINT = 32
_RECENT_TOOL_CALL_WINDOW = 16
_AUTO_ESCALATE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})


def _extract_text_from_content(content: Any) -> str:
    """Flatten OpenAI/Anthropic/Gemini content payloads into searchable text in volatile memory."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    nested = _extract_text_from_content(item["content"])
                    if nested:
                        parts.append(nested)
        return "\n".join(parts)
    if isinstance(content, dict):
        return json.dumps(content, separators=(",", ":"))
    return ""


def _dict_has_error_signal(obj: Dict[str, Any]) -> bool:
    """Return True if a parsed JSON tool result dict represents an explicit failure."""
    if obj.get("is_error") is True:
        return True
    if "ok" in obj and obj["ok"] is False:
        return True
    if "success" in obj and obj["success"] is False:
        return True
    if "error" in obj and obj["error"] not in (None, False, "", [], {}):
        return True
    exit_code = obj.get("exit_code")
    if isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0:
        return True
    return False


def _is_tool_result_error(
    text: str = "",
    parsed_obj: Optional[Dict[str, Any]] = None,
    is_error_flag: bool = False,
) -> bool:
    """Check whether a tool-result payload indicates an explicit failure."""
    if is_error_flag:
        return True

    if isinstance(parsed_obj, dict):
        if _dict_has_error_signal(parsed_obj):
            return True
        if not text:
            text = json.dumps(parsed_obj, separators=(",", ":"))

    if not text:
        return False

    stripped = text.lstrip()
    if stripped.startswith("{"):
        try:
            decoded = json.loads(stripped)
            if isinstance(decoded, dict) and _dict_has_error_signal(decoded):
                return True
        except Exception:
            pass

    if _TRACEBACK_SIGNAL in text.lower():
        return True
    if _NONZERO_EXIT_CODE_RE.search(text):
        return True
    if _EXCEPTION_SIGNAL_RE.search(text):
        return True
    if _JSON_OK_FALSE_RE.search(text):
        return True
    if _JSON_ERROR_RE.search(text):
        return True
    return False


def _collect_paths_from_obj(obj: Any, seen_paths: Set[str], max_paths: int) -> None:
    """Recursively collect file path values from structured tool arguments."""
    if len(seen_paths) >= max_paths:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if len(seen_paths) >= max_paths:
                return
            if isinstance(v, str):
                candidate = v.strip()
                if (
                    str(k).lower() in _PATH_ARG_KEYS
                    and candidate
                    and not candidate.startswith(("http://", "https://"))
                    and not candidate.lower().startswith(_MIME_PREFIXES)
                ):
                    seen_paths.add(candidate)
            elif isinstance(v, (dict, list)):
                _collect_paths_from_obj(v, seen_paths, max_paths)
    elif isinstance(obj, list):
        for item in obj:
            if len(seen_paths) >= max_paths:
                return
            _collect_paths_from_obj(item, seen_paths, max_paths)


def _extract_paths_from_tool_args(raw_args: Any, seen_paths: Set[str], max_paths: int = _MAX_ACTIVE_FILES_HINT) -> None:
    """Extract distinct file path hints from tool-call arguments without retaining payloads."""
    if len(seen_paths) >= max_paths or raw_args is None:
        return

    text = ""
    if isinstance(raw_args, dict):
        _collect_paths_from_obj(raw_args, seen_paths, max_paths)
        text = json.dumps(raw_args, separators=(",", ":"))
    elif isinstance(raw_args, str):
        text = raw_args
        stripped = raw_args.lstrip()
        if stripped.startswith(("{", "[")):
            try:
                decoded = json.loads(stripped)
                _collect_paths_from_obj(decoded, seen_paths, max_paths)
            except Exception:
                pass
    else:
        return

    if len(seen_paths) >= max_paths or not text:
        return

    cleaned = _URL_STRIP_RE.sub(" ", text)
    for match in _FILE_EXT_PATH_RE.findall(cleaned):
        if len(seen_paths) >= max_paths:
            break
        if not match.lower().startswith(_MIME_PREFIXES):
            seen_paths.add(match)


def extract_trajectory_summary(body: Dict[str, Any], is_gemini: bool = False) -> Dict[str, Any]:
    """Extract lightweight structural trajectory telemetry from OpenAI, Anthropic, or Gemini history.

    Computes turn depth, tool call count, recent tool failure signal, consecutive retries,
    and bounded active file hints in volatile memory without logging or persisting prompt content.
    """
    turn_depth = 0
    tool_call_count = 0
    recent_tool_args: List[Any] = []
    # Normalized chronological events: ("tool_result", has_err), ("assistant_tool_call", [names]), ("assistant_text", None), ("user_text", None)
    events: List[Tuple[str, Any]] = []

    use_gemini = is_gemini or ("messages" not in body and isinstance(body.get("contents"), list))
    items = body.get("contents", []) if use_gemini else body.get("messages", [])
    if not isinstance(items, list):
        items = []

    for msg in items:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).strip().lower()

        if use_gemini:
            if role == "system":
                continue
            turn_depth += 1
            parts = msg.get("parts", [])
            call_names: List[str] = []
            has_func_resp = False
            resp_err = False

            if isinstance(parts, list):
                for part in parts:
                    if not isinstance(part, dict):
                        continue
                    fc = part.get("functionCall")
                    if isinstance(fc, dict):
                        tool_call_count += 1
                        call_names.append(str(fc.get("name", "")))
                        recent_tool_args.append(fc.get("args"))
                    fr = part.get("functionResponse")
                    if isinstance(fr, dict):
                        has_func_resp = True
                        resp_val = fr.get("response")
                        if _is_tool_result_error(
                            text=resp_val if isinstance(resp_val, str) else "",
                            parsed_obj=resp_val if isinstance(resp_val, dict) else None,
                        ):
                            resp_err = True

            if has_func_resp:
                if events and events[-1][0] == "tool_result":
                    events[-1] = ("tool_result", bool(events[-1][1] or resp_err))
                else:
                    events.append(("tool_result", resp_err))
            if call_names:
                events.append(("assistant_tool_call", call_names))
            elif not has_func_resp:
                events.append(("assistant_text" if role == "model" else "user_text", None))
            continue

        # OpenAI / Anthropic messages format
        if role in ("system", "developer"):
            continue

        turn_depth += 1

        if role == "assistant":
            call_names = []
            tc_list = msg.get("tool_calls")
            if isinstance(tc_list, list):
                for tc in tc_list:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        tool_call_count += 1
                        call_names.append(str(fn.get("name", "")))
                        recent_tool_args.append(fn.get("arguments"))
                    elif "name" in tc:
                        tool_call_count += 1
                        call_names.append(str(tc.get("name", "")))
                        recent_tool_args.append(tc.get("arguments"))

            fc_legacy = msg.get("function_call")
            if isinstance(fc_legacy, dict):
                tool_call_count += 1
                call_names.append(str(fc_legacy.get("name", "")))
                recent_tool_args.append(fc_legacy.get("arguments"))

            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        tool_call_count += 1
                        call_names.append(str(block.get("name", "")))
                        recent_tool_args.append(block.get("input"))

            if call_names:
                events.append(("assistant_tool_call", call_names))
            else:
                events.append(("assistant_text", None))
        elif role in ("tool", "function"):
            text_val = _extract_text_from_content(msg.get("content", ""))
            err_flag = _is_tool_result_error(text=text_val)
            if events and events[-1][0] == "tool_result":
                events[-1] = ("tool_result", bool(events[-1][1] or err_flag))
            else:
                events.append(("tool_result", err_flag))
        else:
            # User turn: inspect for Anthropic tool_result blocks
            content = msg.get("content")
            tool_result_blocks = (
                [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
                if isinstance(content, list)
                else []
            )
            if tool_result_blocks:
                batch_err = False
                for blk in tool_result_blocks:
                    blk_text = _extract_text_from_content(blk.get("content", ""))
                    if _is_tool_result_error(text=blk_text, is_error_flag=bool(blk.get("is_error"))):
                        batch_err = True
                events.append(("tool_result", batch_err))
            else:
                events.append(("user_text", None))

    # Isolate current active tool loop (reset if a plain-text assistant turn already concluded prior work)
    last_plain_assistant_idx = -1
    for idx, (ev_type, _) in enumerate(events):
        if ev_type == "assistant_text":
            last_plain_assistant_idx = idx
    active_events = events[last_plain_assistant_idx + 1 :] if last_plain_assistant_idx >= 0 else events

    active_batches = [bool(payload) for ev_type, payload in active_events if ev_type == "tool_result"]
    recent_tool_error = active_batches[-1] if active_batches else False

    trailing_errors = 0
    for is_err in reversed(active_batches):
        if is_err:
            trailing_errors += 1
        else:
            break

    active_tool_names: List[str] = []
    for ev_type, payload in active_events:
        if ev_type == "assistant_tool_call" and isinstance(payload, list):
            active_tool_names.extend(n for n in payload if n)

    trailing_repeats = 0
    if len(active_tool_names) >= 2:
        tail_name = active_tool_names[-1]
        run_len = 0
        for name in reversed(active_tool_names):
            if name == tail_name:
                run_len += 1
            else:
                break
        trailing_repeats = max(0, run_len - 1)

    consecutive_retries = max(trailing_errors, trailing_repeats)

    seen_paths: Set[str] = set()
    for raw_arg in recent_tool_args[-_RECENT_TOOL_CALL_WINDOW:]:
        _extract_paths_from_tool_args(raw_arg, seen_paths, _MAX_ACTIVE_FILES_HINT)

    return {
        "turn_depth": turn_depth,
        "tool_call_count": tool_call_count,
        "recent_tool_error": recent_tool_error,
        "consecutive_retries": consecutive_retries,
        "active_files_hint": min(len(seen_paths), _MAX_ACTIVE_FILES_HINT),
    }


def build_trajectory_composite_query(user_query: str, summary: Dict[str, Any]) -> str:
    """Prepend canonical structural trajectory prefix to user_query when trajectory is non-trivial."""
    turn_depth = int(summary.get("turn_depth", 0))
    tool_call_count = int(summary.get("tool_call_count", 0))
    recent_tool_error = bool(summary.get("recent_tool_error", False))
    consecutive_retries = int(summary.get("consecutive_retries", 0))
    active_files_hint = int(summary.get("active_files_hint", 0))

    if turn_depth <= 1 and tool_call_count == 0 and not recent_tool_error:
        return user_query

    prefix = (
        f"[trajectory turn={turn_depth} tools={tool_call_count} "
        f"err={int(recent_tool_error)} retries={consecutive_retries} files={active_files_hint}]"
    )
    return f"{prefix} {user_query}" if user_query else prefix


def _detect_malformed_tool_or_empty_completion(
    resp_data: Any,
    is_anthropic: bool = False,
    is_gemini: bool = False,
) -> Tuple[bool, str]:
    """Detect Condition B upstream failures on HTTP 200 non-streaming tool turns."""
    if not isinstance(resp_data, dict):
        return True, "non_dict_response"

    if is_gemini:
        candidates = resp_data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            return True, "empty_gemini_candidates"
        cand = candidates[0] if isinstance(candidates[0], dict) else {}
        finish_reason = str(cand.get("finishReason", "")).strip().lower()
        parts = cand.get("content", {}).get("parts", []) if isinstance(cand.get("content"), dict) else []
        has_text = False
        has_tool = False
        if isinstance(parts, list):
            for p in parts:
                if not isinstance(p, dict):
                    continue
                if isinstance(p.get("text"), str) and p["text"].strip():
                    has_text = True
                fc = p.get("functionCall")
                if isinstance(fc, dict):
                    has_tool = True
                    args = fc.get("args")
                    if isinstance(args, str):
                        try:
                            decoded = json.loads(args)
                            if not isinstance(decoded, dict):
                                return True, "malformed_gemini_function_args"
                        except Exception:
                            return True, "malformed_gemini_function_args"
        if not has_text and not has_tool and finish_reason not in ("stop", "end_turn"):
            return True, "empty_gemini_completion"
        return False, ""

    if is_anthropic:
        stop_reason = str(resp_data.get("stop_reason", "")).strip()
        content = resp_data.get("content")
        has_text = False
        has_tool = False
        if isinstance(content, list):
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                b_type = blk.get("type")
                if b_type == "text" and str(blk.get("text", "")).strip():
                    has_text = True
                elif b_type == "tool_use":
                    has_tool = True
                    inp = blk.get("input")
                    if inp is None:
                        return True, "missing_anthropic_tool_input"
                    if isinstance(inp, str):
                        try:
                            decoded = json.loads(inp)
                            if not isinstance(decoded, dict):
                                return True, "malformed_anthropic_tool_input"
                        except Exception:
                            return True, "malformed_anthropic_tool_input"
                    elif not isinstance(inp, dict):
                        return True, "malformed_anthropic_tool_input"
        elif isinstance(content, str) and content.strip():
            has_text = True

        if not has_text and not has_tool and stop_reason not in ("stop", "end_turn"):
            return True, "empty_anthropic_completion"
        return False, ""

    # OpenAI chat.completion format
    choices = resp_data.get("choices")
    if not isinstance(choices, list) or not choices:
        return True, "empty_openai_choices"

    choice = choices[0]
    if not isinstance(choice, dict):
        return True, "malformed_openai_choice"

    finish_reason = choice.get("finish_reason")
    message = choice.get("message")
    if not isinstance(message, dict):
        return True, "missing_openai_message"

    tool_calls = message.get("tool_calls")
    function_call = message.get("function_call")

    if isinstance(tool_calls, list) and tool_calls:
        for tc in tool_calls:
            if not isinstance(tc, dict):
                return True, "malformed_tool_call_entry"
            fn = tc.get("function")
            if not isinstance(fn, dict):
                return True, "missing_tool_call_function"
            args_raw = fn.get("arguments")
            if isinstance(args_raw, dict):
                continue
            if not isinstance(args_raw, str) or not args_raw.strip():
                return True, "empty_tool_call_arguments"
            try:
                decoded = json.loads(args_raw)
                if not isinstance(decoded, dict):
                    return True, "non_object_tool_call_arguments"
            except Exception:
                return True, "invalid_json_tool_call_arguments"

    if isinstance(function_call, dict):
        args_raw = function_call.get("arguments")
        if not isinstance(args_raw, dict):
            if not isinstance(args_raw, str) or not args_raw.strip():
                return True, "empty_function_call_arguments"
            try:
                decoded = json.loads(args_raw)
                if not isinstance(decoded, dict):
                    return True, "non_object_function_call_arguments"
            except Exception:
                return True, "invalid_json_function_call_arguments"

    content = message.get("content")
    content_empty = (
        content is None
        or (isinstance(content, str) and content.strip() == "")
        or (isinstance(content, list) and len(content) == 0)
    )
    tool_calls_empty = not tool_calls and not function_call
    if content_empty and tool_calls_empty and finish_reason not in ("stop", "end_turn"):
        return True, "empty_openai_completion"

    return False, ""


class ArborProxyHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler that routes model tiers and prunes tool schemas before forwarding upstream."""

    enclave_client: EnclaveDirectClient
    telemetry: ZeroRetentionTelemetryLogger
    openai_upstream: str
    anthropic_upstream: str
    gemini_upstream: str
    top_k: int
    min_tools_to_prune: int
    embedding_model: Optional[str]
    http_client: httpx.Client
    enable_model_routing: bool = False
    model_router_id: str = "enterprise-model-router"
    model_tiers: Dict[int, str] = DEFAULT_MODEL_TIERS
    tenant_id: str = "default"
    _router_initialized: bool = False
    _initialized_routers: Set[Tuple[str, str]] = set()
    enable_preferences: bool = False
    preference_threshold: float = 0.35
    preference_adapter: Optional[Any] = None
    enable_trajectory_context: bool = True
    enable_auto_escalate: bool = False
    auto_escalate_target_tier: int = 3

    def _get_tenant_id(self) -> str:
        """Resolve tenant identifier for enclave routing."""
        return (
            self.headers.get("X-Apical-Tenant-Id")
            or getattr(self, "tenant_id", None)
            or os.environ.get("APICAL_TENANT_ID")
            or "default"
        )

    def _ensure_router_model(self, tenant_id: str) -> None:
        """Ensure the enterprise model router container is allocated on the enclave."""
        cls = type(self)
        initialized = getattr(cls, "_initialized_routers", None)
        if initialized is None:
            initialized = set()
            cls._initialized_routers = initialized
        router_key = (tenant_id, self.model_router_id)
        if router_key in initialized:
            return
        try:
            num_tiers = max(4, max(self.model_tiers.keys(), default=3) + 1)
            self.enclave_client.create_model(
                tenant_id=tenant_id,
                model_id=self.model_router_id,
                in_features=384,
                out_features=num_tiers,
            )
            initialized.add(router_key)
            cls._router_initialized = True
        except Exception as e:
            logger.debug("Router model init check / exists: %s", e)
            initialized.add(router_key)
            cls._router_initialized = True

    def _extract_model_name(self, body: Dict[str, Any]) -> str:
        """Extract model identifier from path or body."""
        if "models/" in self.path:
            # Extract from Gemini URL: e.g. /v1beta/models/gemini-1.5-pro:generateContent
            parts = self.path.split("models/")
            if len(parts) > 1:
                return parts[1].split(":")[0]
        return str(body.get("model", "unknown_model"))

    def do_OPTIONS(self) -> None:
        """Handle CORS preflight requests."""
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS, PUT, DELETE")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Max-Age", "86400")
        self.end_headers()

    def do_GET(self) -> None:
        """Handle GET requests (e.g. /health or passthrough to upstream)."""
        if self.path in ("/health", "/healthz", "/"):
            status_data = {
                "status": "online",
                "service": "apical-proxy",
                "top_k": self.top_k,
                "min_tools_to_prune": self.min_tools_to_prune,
            }
            try:
                ping = self.enclave_client.ping()
                status_data["enclave"] = "connected"
                status_data["enclave_pubkey"] = ping.get("enclave_public_key_hex", "")
            except Exception as e:
                status_data["enclave"] = f"unreachable: {e}"

            self._send_json(200, status_data)
            return

        self._forward_request("GET")

    def do_POST(self) -> None:
        """Handle POST requests with dynamic model tier routing, preferences, and tool schema pruning."""
        content_len = int(self.headers.get("Content-Length", 0))
        raw_body = self.rfile.read(content_len) if content_len > 0 else b""

        # Check if this is an endpoint with candidate tools or model routing
        path_only = self.path.split("?")[0]
        is_openai_chat = path_only.endswith("/chat/completions")
        is_anthropic_msg = path_only.endswith("/messages")
        is_gemini_gen = ":generateContent" in path_only or ":streamGenerateContent" in path_only

        if (is_openai_chat or is_anthropic_msg or is_gemini_gen) and raw_body:
            try:
                body = json.loads(raw_body.decode("utf-8"))
                original_path = self.path
                extra_headers: Dict[str, str] = {}
                routed_model: Optional[str] = None
                routed_tier: Optional[int] = None
                tenant_id = self._get_tenant_id()

                # Extract user query for model routing & developer preferences
                if is_gemini_gen:
                    user_query = extract_gemini_user_query(body.get("contents", []))
                else:
                    user_query = extract_user_query(body.get("messages", []))
                if not user_query and "prompt" in body and isinstance(body["prompt"], str):
                    user_query = body["prompt"].strip()
                query_text = user_query if user_query else "general query"
                routing_query_text = query_text

                # Model Tier Dynamic Routing Detection
                requested_model = str(body.get("model", "")).strip()
                is_auto_model = requested_model in ("auto", "arbor-auto") or "models/auto" in self.path or "models/arbor-auto" in self.path
                header_routing = self.headers.get("X-Apical-Model-Routing") == "1"
                has_escalation = "X-Apical-Escalate-Tier" in self.headers
                should_route_model = self.enable_model_routing or is_auto_model or header_routing or has_escalation

                if should_route_model:
                    self._ensure_router_model(tenant_id)
                    trajectory_summary = extract_trajectory_summary(body, is_gemini=is_gemini_gen)
                    extra_headers["X-Apical-Trajectory-State"] = (
                        f"turn={trajectory_summary['turn_depth']},"
                        f"tools={trajectory_summary['tool_call_count']},"
                        f"err={int(bool(trajectory_summary['recent_tool_error']))},"
                        f"retries={trajectory_summary['consecutive_retries']}"
                    )
                    if self.enable_trajectory_context:
                        routing_query_text = build_trajectory_composite_query(query_text, trajectory_summary)

                    if has_escalation:
                        # Escalation Handling: trigger zero-retention reinforce on target tier
                        raw_tier = self.headers.get("X-Apical-Escalate-Tier", "0")
                        try:
                            target_tier = int(raw_tier)
                        except (ValueError, TypeError):
                            target_tier = 0

                        target_model = self.model_tiers.get(target_tier, DEFAULT_MODEL_TIERS.get(target_tier, f"tier-{target_tier}"))
                        t0 = time.perf_counter()
                        try:
                            reinforce_res = self.enclave_client.reinforce(
                                tenant_id=tenant_id,
                                model_id=self.model_router_id,
                                query=routing_query_text,
                                target_rule=target_tier,
                            )
                            delta = reinforce_res.get("persisted_bytes_delta", 0)
                            assert delta == 0, f"Zero-retention violation: persisted_bytes_delta={delta} != 0"
                        except AssertionError:
                            raise
                        except Exception as e:
                            logger.warning("Enclave escalation reinforcement failed: %s", e)

                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        routed_tier = target_tier
                        routed_model = target_model
                        logger.info("Escalated to Tier %d (%s) with zero-retention reinforcement in %.2f ms", routed_tier, routed_model, latency_ms)
                    else:
                        # Dynamic Model Routing Pass
                        t0 = time.perf_counter()
                        try:
                            route_res = self.enclave_client.route(
                                tenant_id=tenant_id,
                                model_id=self.model_router_id,
                                query=routing_query_text,
                                top_k=1,
                            )
                            receipt_delta = route_res.get("receipt", {}).get("persisted_bytes_delta", 0)
                            assert receipt_delta == 0, f"Zero-retention violation: persisted_bytes_delta={receipt_delta} != 0"
                            routed_tier = int(route_res.get("top_rule_id", 0) or 0)
                        except AssertionError:
                            raise
                        except Exception as e:
                            logger.warning("Enclave model routing failed: %s (falling back to Tier 0)", e)
                            routed_tier = 0

                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        routed_model = self.model_tiers.get(routed_tier, DEFAULT_MODEL_TIERS.get(routed_tier, f"tier-{routed_tier}"))
                        logger.info("Routed prompt to Tier %d (%s) in %.2f ms", routed_tier, routed_model, latency_ms)

                    body["model"] = routed_model
                    extra_headers["X-Apical-Routed-Model"] = routed_model
                    extra_headers["X-Apical-Routed-Tier"] = str(routed_tier)
                    extra_headers["X-Apical-Routing-Latency-Ms"] = f"{latency_ms:.2f}"

                # Fix 2: Developer Preferences Directive Injection
                pref_header = self.headers.get("X-Apical-Preferences", "").strip().lower() in ("true", "1")
                should_inject_preferences = self.enable_preferences or pref_header
                if should_inject_preferences and user_query:
                    if self.preference_adapter is None:
                        try:
                            from apical.preference import DeveloperPreferenceAdapter
                            self.preference_adapter = DeveloperPreferenceAdapter(
                                enclave_client=self.enclave_client,
                                telemetry_logger=self.telemetry,
                                tenant_id=tenant_id,
                            )
                        except Exception as ex:
                            logger.warning("Could not initialize preference adapter: %s", ex)

                    if self.preference_adapter is not None:
                        try:
                            matches = self.preference_adapter.classify(user_query, top_k=2)
                            active_matches = [m for m in matches if m.affinity >= self.preference_threshold]
                            if active_matches:
                                active_names = [m.name for m in active_matches]
                                extra_headers["X-Apical-Active-Preferences"] = ", ".join(active_names)
                                directives_text = "\n".join(f"- {m.name}: {m.directive}" for m in active_matches)
                                pref_block = f"[Developer Preferences]\n{directives_text}"

                                if is_gemini_gen:
                                    sys_inst = body.get("systemInstruction")
                                    if isinstance(sys_inst, dict):
                                        parts = sys_inst.setdefault("parts", [])
                                        if parts and isinstance(parts[0], dict) and "text" in parts[0]:
                                            parts[0]["text"] += f"\n\n{pref_block}"
                                        else:
                                            parts.append({"text": pref_block})
                                    else:
                                        body["systemInstruction"] = {"parts": [{"text": pref_block}]}
                                elif is_anthropic_msg:
                                    existing_sys = body.get("system", "")
                                    body["system"] = f"{existing_sys}\n\n{pref_block}".strip() if existing_sys else pref_block
                                else:
                                    # OpenAI system message
                                    messages = body.get("messages", [])
                                    sys_msg = next((m for m in messages if m.get("role") == "system"), None)
                                    if sys_msg is not None:
                                        orig_c = sys_msg.get("content", "")
                                        if isinstance(orig_c, str):
                                            sys_msg["content"] = f"{orig_c}\n\n{pref_block}".strip() if orig_c else pref_block
                                        elif isinstance(orig_c, list):
                                            orig_c.append({"type": "text", "text": f"\n\n{pref_block}"})
                                    else:
                                        messages.insert(0, {"role": "system", "content": pref_block})
                                        body["messages"] = messages
                                logger.info("Injected developer preferences: %s", ", ".join(active_names))
                        except Exception as e:
                            logger.warning("Error injecting developer preferences: %s", e)

                # Seamless integration: Prune tool schemas if tools are present
                pruned_body = self._maybe_prune_tools(
                    body,
                    is_anthropic=is_anthropic_msg,
                    is_gemini=is_gemini_gen,
                )

                effective_model = routed_model or str(pruned_body.get("model", ""))
                is_streaming = bool(pruned_body.get("stream", False)) or ":streamGenerateContent" in path_only

                header_auto_escalate = self.headers.get("X-Apical-Auto-Escalate", "").strip().lower() in ("1", "true")
                can_auto_escalate = (
                    should_route_model
                    and not has_escalation
                    and (self.enable_auto_escalate or header_auto_escalate)
                    and routed_tier is not None
                    and routed_tier != self.auto_escalate_target_tier
                )

                self._forward_chat_request(
                    base_body=pruned_body,
                    original_path=original_path,
                    extra_headers=extra_headers,
                    initial_model=effective_model,
                    tenant_id=tenant_id,
                    routing_query_text=routing_query_text,
                    user_query=user_query,
                    is_openai_chat=is_openai_chat,
                    is_anthropic_msg=is_anthropic_msg,
                    is_gemini_gen=is_gemini_gen,
                    is_streaming=is_streaming,
                    should_rewrite_model_path=should_route_model,
                    can_auto_escalate=can_auto_escalate,
                )
                return
            except json.JSONDecodeError:
                logger.warning("Failed to decode JSON request body; forwarding unmodified")
            except Exception as e:
                logger.exception("Error during proxy processing; falling back to original request: %s", e)

        # Fallback passthrough
        self._forward_request("POST", body_bytes=raw_body)

    def _maybe_prune_tools(
        self,
        body: Dict[str, Any],
        is_anthropic: bool = False,
        is_gemini: bool = False,
    ) -> Dict[str, Any]:
        """Prune tools array using the live enclave router."""
        if is_gemini:
            tools_list = body.get("tools")
            if not isinstance(tools_list, list) or not tools_list:
                return body

            all_decls: List[Dict[str, Any]] = []
            for t_block in tools_list:
                if isinstance(t_block, dict):
                    decls = t_block.get("function_declarations", [])
                    if isinstance(decls, list):
                        all_decls.extend(decls)

            if len(all_decls) < self.min_tools_to_prune:
                return body

            contents = body.get("contents", [])
            user_query = extract_gemini_user_query(contents)
            if not user_query:
                return body

            tool_signatures = [
                {"name": str(d.get("name", "")), "description": str(d.get("description", ""))}
                for d in all_decls
            ]
            try:
                get_default_registry().register_tools(all_decls)
            except Exception:
                pass

            t0 = time.perf_counter()
            try:
                route_res = self.enclave_client.route_tools(
                    query=user_query,
                    tools=tool_signatures,
                    top_k=self.top_k,
                    embedding_model=self.embedding_model,
                )
                latency_us = (time.perf_counter() - t0) * 1_000_000.0
                routed_indices = route_res.get("routed_indices", [])
                receipt = route_res.get("receipt", {})
                scores = route_res.get("scores", [])

                if routed_indices:
                    pruned_decls = [all_decls[i] for i in routed_indices if i < len(all_decls)]
                    orig_tokens = calculate_tools_tokens(all_decls)
                    pruned_tokens = calculate_tools_tokens(pruned_decls)
                    tokens_saved = max(0, orig_tokens - pruned_tokens)
                    savings_pct = round((tokens_saved / max(1, orig_tokens)) * 100.0, 1)

                    logger.info(
                        "Pruned Gemini %d decls -> %d decls in %.1f ms | Saved %d tokens (%s%%) | Top: %s",
                        len(all_decls),
                        len(pruned_decls),
                        latency_us / 1000.0,
                        tokens_saved,
                        savings_pct,
                        tool_signatures[routed_indices[0]]["name"] if routed_indices else "none",
                    )

                    model_name = self._extract_model_name(body)
                    input_digest = ZeroRetentionTelemetryLogger.compute_sha256(user_query)

                    self.telemetry.log_operation(
                        operation="proxy_prune",
                        model_id=model_name,
                        latency_us=latency_us,
                        receipt=receipt,
                        input_digest=input_digest,
                        top_rule_id=routed_indices[0] if routed_indices else None,
                        confidence=scores[0] if scores else None,
                        tokens_saved=tokens_saved,
                    )

                    body["tools"] = [{"function_declarations": pruned_decls}]
            except Exception as e:
                logger.warning("Error during Gemini tool pruning: %s (forwarding all decls)", e)

            return body

        # OpenAI / Anthropic format
        tools = body.get("tools")
        if not isinstance(tools, list) or len(tools) < self.min_tools_to_prune:
            return body

        messages = body.get("messages", [])
        user_query = extract_user_query(messages)
        if not user_query:
            return body

        # Extract tool signatures for semantic routing
        tool_signatures: List[Dict[str, Any]] = []
        for t in tools:
            if is_anthropic:
                name = str(t.get("name", ""))
                desc = str(t.get("description", ""))
            else:
                fn = t.get("function", t)
                name = str(fn.get("name", ""))
                desc = str(fn.get("description", ""))
            tool_signatures.append({"name": name, "description": desc})
        try:
            get_default_registry().register_tools(tools)
        except Exception:
            pass

        t0 = time.perf_counter()
        try:
            route_res = self.enclave_client.route_tools(
                query=user_query,
                tools=tool_signatures,
                top_k=self.top_k,
                embedding_model=self.embedding_model,
            )
            latency_us = (time.perf_counter() - t0) * 1_000_000.0
            routed_indices = route_res.get("routed_indices", [])
            receipt = route_res.get("receipt", {})
            scores = route_res.get("scores", [])

            if routed_indices:
                pruned_tools = [tools[i] for i in routed_indices if i < len(tools)]
                orig_tokens = calculate_tools_tokens(tools)
                pruned_tokens = calculate_tools_tokens(pruned_tools)
                tokens_saved = max(0, orig_tokens - pruned_tokens)
                savings_pct = round((tokens_saved / max(1, orig_tokens)) * 100.0, 1)

                logger.info(
                    "Pruned %d tools -> %d tools in %.1f ms | Saved %d tokens (%s%%) | Top: %s",
                    len(tools),
                    len(pruned_tools),
                    latency_us / 1000.0,
                    tokens_saved,
                    savings_pct,
                    tool_signatures[routed_indices[0]]["name"] if routed_indices else "none",
                )

                # Log zero-retention telemetry
                model_name = self._extract_model_name(body)
                input_digest = ZeroRetentionTelemetryLogger.compute_sha256(user_query)

                self.telemetry.log_operation(
                    operation="proxy_prune",
                    model_id=model_name,
                    latency_us=latency_us,
                    receipt=receipt,
                    input_digest=input_digest,
                    top_rule_id=routed_indices[0] if routed_indices else None,
                    confidence=scores[0] if scores else None,
                    tokens_saved=tokens_saved,
                )

                body["tools"] = pruned_tools
        except EnclaveRPCError as e:
            logger.warning("Enclave tool routing RPC error: %s (forwarding all tools)", e)
        except Exception as e:
            logger.exception("Unexpected error in route_tools: %s (forwarding all tools)", e)

        return body

    def _resolve_upstream_base_url(self, path: str, routed_model: Optional[str]) -> str:
        """Select upstream provider base URL from routed model identifier or request path."""
        if routed_model:
            m = routed_model.lower()
            if "gemini" in m or "hydrogen" in m or "neon" in m or "argon" in m or "carbon" in m:
                return self.gemini_upstream.rstrip("/")
            if "claude" in m or "anthropic" in m:
                return self.anthropic_upstream.rstrip("/")
            return self.openai_upstream.rstrip("/")

        if ":generateContent" in path or ":streamGenerateContent" in path:
            return self.gemini_upstream.rstrip("/")
        if "/messages" in path:
            return self.anthropic_upstream.rstrip("/")
        return self.openai_upstream.rstrip("/")

    def _build_upstream_headers(self, base_url: str, is_openai_to_anthropic: bool) -> Dict[str, str]:
        """Construct clean upstream request headers for the selected provider."""
        req_headers: Dict[str, str] = {}
        for k, v in self.headers.items():
            if k.lower() not in HOP_BY_HOP_HEADERS:
                req_headers[k] = v

        if "generativelanguage.googleapis.com" in base_url:
            gemini_key = os.environ.get("GEMINI_API_KEY")
            if gemini_key:
                req_headers["Authorization"] = f"Bearer {gemini_key}"

        if is_openai_to_anthropic:
            if "anthropic-version" not in req_headers:
                req_headers["anthropic-version"] = "2023-06-01"
            if "x-api-key" not in req_headers:
                anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
                if anthropic_key:
                    req_headers["x-api-key"] = anthropic_key
                elif "authorization" in req_headers:
                    auth_val = req_headers["authorization"]
                    if auth_val.lower().startswith("bearer "):
                        req_headers["x-api-key"] = auth_val[7:].strip()

        return req_headers

    @staticmethod
    def _rewrite_model_in_path(path: str, target_model: str) -> str:
        """Rewrite Gemini-style models/<id> segment in path while preserving action and query string."""
        if "models/" not in path or not target_model:
            return path
        prefix, rest = path.split("models/", 1)
        if ":" in rest:
            action = rest.split(":", 1)[1]
            return f"{prefix}models/{target_model}:{action}"
        if "?" in rest:
            query_suffix = rest.split("?", 1)[1]
            return f"{prefix}models/{target_model}?{query_suffix}"
        return f"{prefix}models/{target_model}"

    def _prepare_upstream_attempt(
        self,
        base_body: Dict[str, Any],
        original_path: str,
        effective_model: str,
        is_openai_chat: bool,
        is_gemini_gen: bool,
        should_rewrite_model_path: bool,
    ) -> Tuple[str, Dict[str, str], bytes, bool]:
        """Prepare upstream target URL, headers, body bytes, and translation flag for one attempt."""
        attempt_body = dict(base_body)
        if effective_model:
            attempt_body["model"] = effective_model

        attempt_path = (
            self._rewrite_model_in_path(original_path, effective_model)
            if should_rewrite_model_path
            else original_path
        )

        eff_lower = effective_model.lower()
        is_openai_to_anthropic = is_openai_chat and ("claude" in eff_lower or "anthropic" in eff_lower)
        if is_openai_to_anthropic:
            payload_body = translate_openai_to_anthropic_body(attempt_body)
            attempt_path = "/v1/messages"
        else:
            payload_body = attempt_body

        base_url = self._resolve_upstream_base_url(attempt_path, effective_model or None)
        if "generativelanguage.googleapis.com" in base_url and not is_gemini_gen and "/chat/completions" in attempt_path:
            if not (base_url.endswith("/openai") or base_url.endswith("/v1beta/openai")):
                attempt_path = "/v1beta/openai/chat/completions"

        target_url = _join_upstream_url(base_url, attempt_path)
        req_headers = self._build_upstream_headers(base_url, is_openai_to_anthropic)
        forward_bytes = json.dumps(payload_body).encode("utf-8")
        return target_url, req_headers, forward_bytes, is_openai_to_anthropic

    def _perform_auto_escalation(
        self,
        tenant_id: str,
        routing_query_text: str,
        initial_model: str,
        extra_headers: Dict[str, str],
        reason: str,
    ) -> Tuple[int, str]:
        """Reinforce the enclave toward auto_escalate_target_tier and update escalation headers."""
        target_tier = self.auto_escalate_target_tier
        target_model = self.model_tiers.get(
            target_tier,
            DEFAULT_MODEL_TIERS.get(target_tier, f"tier-{target_tier}"),
        )

        t_esc = time.perf_counter()
        try:
            reinforce_res = self.enclave_client.reinforce(
                tenant_id=tenant_id,
                model_id=self.model_router_id,
                query=routing_query_text,
                target_rule=target_tier,
            )
            esc_latency_us = (time.perf_counter() - t_esc) * 1_000_000.0
            delta = reinforce_res.get("persisted_bytes_delta", 0)
            assert delta == 0, f"Zero-retention violation: persisted_bytes_delta={delta} != 0"
            receipt = reinforce_res.get("receipt", {})
            if isinstance(receipt, dict) and receipt.get("persisted_bytes_delta", 0) != 0:
                raise AssertionError(
                    f"Zero-retention violation in receipt: persisted_bytes_delta={receipt.get('persisted_bytes_delta')} != 0"
                )
            self.telemetry.log_operation(
                operation="proxy_auto_escalate",
                model_id=self.model_router_id,
                latency_us=esc_latency_us,
                receipt=receipt if isinstance(receipt, dict) else {},
                input_digest=ZeroRetentionTelemetryLogger.compute_sha256(routing_query_text),
                top_rule_id=target_tier,
                confidence=reinforce_res.get("confidence"),
                tokens_saved=0,
            )
        except AssertionError:
            raise
        except Exception as e:
            logger.warning("Enclave auto-escalation reinforcement failed: %s", e)

        extra_headers["X-Apical-Auto-Escalated"] = "true"
        extra_headers["X-Apical-Escalated-From"] = initial_model
        extra_headers["X-Apical-Routed-Model"] = target_model
        extra_headers["X-Apical-Routed-Tier"] = str(target_tier)
        logger.info(
            "Auto-escalated (%s): %s -> Tier %d (%s)",
            reason,
            initial_model,
            target_tier,
            target_model,
        )
        return target_tier, target_model

    def _send_buffered_response(
        self,
        status_code: int,
        resp_bytes: bytes,
        content_type: str,
        upstream_headers: httpx.Headers,
        extra_headers: Optional[Dict[str, str]],
    ) -> None:
        """Write a buffered upstream response and proxy observability headers to client."""
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(resp_bytes)))
        for k, v in upstream_headers.items():
            k_lower = k.lower()
            if k_lower not in HOP_BY_HOP_HEADERS and k_lower not in ("content-encoding", "content-length", "content-type"):
                self.send_header(k, v)
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(hk, str(hv))
            self.send_header("Access-Control-Expose-Headers", ", ".join(extra_headers.keys()))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(resp_bytes)

    def _stream_upstream_response(
        self,
        upstream_resp: httpx.Response,
        extra_headers: Optional[Dict[str, str]],
        routed_model: Optional[str],
        is_streaming: bool,
        user_query: Optional[str],
        t_stream_start: float,
    ) -> None:
        """Stream an open upstream response to client while capturing SSE usage telemetry."""
        self.send_response(upstream_resp.status_code)
        for k, v in upstream_resp.headers.items():
            k_lower = k.lower()
            if k_lower not in HOP_BY_HOP_HEADERS and k_lower != "content-encoding":
                self.send_header(k, v)
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(hk, str(hv))
        self.send_header("Access-Control-Allow-Origin", "*")
        if extra_headers:
            self.send_header("Access-Control-Expose-Headers", ", ".join(extra_headers.keys()))
        self.end_headers()

        sse_buffer = ""
        prompt_tokens = 0
        completion_tokens = 0
        found_usage = False

        try:
            for chunk in upstream_resp.iter_bytes(chunk_size=4096):
                self.wfile.write(chunk)
                self.wfile.flush()

                try:
                    sse_buffer += chunk.decode("utf-8", errors="ignore")
                    while "\n" in sse_buffer:
                        line, sse_buffer = sse_buffer.split("\n", 1)
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        if "usage" in data_str or "usageMetadata" in data_str:
                            try:
                                obj = json.loads(data_str)
                                if "usage" in obj and isinstance(obj["usage"], dict):
                                    u = obj["usage"]
                                    pt = u.get("prompt_tokens")
                                    ct = u.get("completion_tokens")
                                    if pt is not None:
                                        prompt_tokens = int(pt)
                                        found_usage = True
                                    if ct is not None:
                                        completion_tokens = int(ct)
                                        found_usage = True
                                if "message" in obj and isinstance(obj["message"], dict):
                                    m_usage = obj["message"].get("usage", {})
                                    if "input_tokens" in m_usage:
                                        prompt_tokens = int(m_usage["input_tokens"])
                                        found_usage = True
                                if "usage" in obj and isinstance(obj["usage"], dict):
                                    if "output_tokens" in obj["usage"]:
                                        completion_tokens = int(obj["usage"]["output_tokens"])
                                        found_usage = True
                                if "usageMetadata" in obj and isinstance(obj["usageMetadata"], dict):
                                    um = obj["usageMetadata"]
                                    pt = um.get("promptTokenCount")
                                    ct = um.get("candidatesTokenCount")
                                    if pt is not None:
                                        prompt_tokens = int(pt)
                                        found_usage = True
                                    if ct is not None:
                                        completion_tokens = int(ct)
                                        found_usage = True
                            except Exception:
                                pass
                except Exception:
                    pass
        finally:
            upstream_resp.close()
            stream_latency_us = (time.perf_counter() - t_stream_start) * 1_000_000.0
            is_sse = "text/event-stream" in upstream_resp.headers.get("content-type", "").lower()
            if is_streaming or found_usage or is_sse:
                op_name = "proxy_stream_usage" if found_usage else "proxy_forward"
                model_name = routed_model or self._extract_model_name({})
                receipt_meta = {
                    "persisted_bytes_delta": 0,
                    "status": upstream_resp.status_code,
                    "stream": True,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                }
                try:
                    self.telemetry.log_operation(
                        operation=op_name,
                        model_id=model_name,
                        latency_us=stream_latency_us,
                        receipt=receipt_meta,
                        input_digest=ZeroRetentionTelemetryLogger.compute_sha256(user_query) if user_query else "0" * 64,
                        tokens_saved=0,
                    )
                except Exception as ex:
                    logger.debug("Telemetry stream log failed: %s", ex)

    def _forward_chat_request(
        self,
        base_body: Dict[str, Any],
        original_path: str,
        extra_headers: Dict[str, str],
        initial_model: str,
        tenant_id: str,
        routing_query_text: str,
        user_query: Optional[str],
        is_openai_chat: bool,
        is_anthropic_msg: bool,
        is_gemini_gen: bool,
        is_streaming: bool,
        should_rewrite_model_path: bool,
        can_auto_escalate: bool,
    ) -> None:
        """Forward chat request upstream with at most one autonomous escalation retry on failure."""
        has_tools = isinstance(base_body.get("tools"), list) and len(base_body["tools"]) > 0
        current_model = initial_model
        escalated = False

        for _attempt in range(2):
            target_url, req_headers, forward_bytes, is_openai_to_anthropic = self._prepare_upstream_attempt(
                base_body=base_body,
                original_path=original_path,
                effective_model=current_model,
                is_openai_chat=is_openai_chat,
                is_gemini_gen=is_gemini_gen,
                should_rewrite_model_path=should_rewrite_model_path,
            )

            use_buffered = (not is_streaming) and (is_openai_to_anthropic or (can_auto_escalate and not escalated))
            req = self.http_client.build_request(
                method="POST",
                url=target_url,
                headers=req_headers,
                content=forward_bytes,
                timeout=120.0,
            )

            t0 = time.perf_counter()
            try:
                upstream_resp = self.http_client.send(req, stream=not use_buffered)
            except httpx.RequestError as e:
                if can_auto_escalate and not escalated:
                    _, current_model = self._perform_auto_escalation(
                        tenant_id=tenant_id,
                        routing_query_text=routing_query_text,
                        initial_model=initial_model,
                        extra_headers=extra_headers,
                        reason=f"request_error:{type(e).__name__}",
                    )
                    escalated = True
                    continue
                logger.error("Upstream connection failure: %s", e)
                self._send_json(
                    502,
                    {"error": f"Upstream proxy gateway error: {e}"},
                    extra_headers=extra_headers if extra_headers else None,
                )
                return

            if not use_buffered:
                # Streaming or passthrough path: check pre-first-chunk Condition A status failure
                if upstream_resp.status_code in _AUTO_ESCALATE_HTTP_STATUSES and can_auto_escalate and not escalated:
                    status_code = upstream_resp.status_code
                    upstream_resp.close()
                    _, current_model = self._perform_auto_escalation(
                        tenant_id=tenant_id,
                        routing_query_text=routing_query_text,
                        initial_model=initial_model,
                        extra_headers=extra_headers,
                        reason=f"http_{status_code}",
                    )
                    escalated = True
                    continue

                self._stream_upstream_response(
                    upstream_resp=upstream_resp,
                    extra_headers=extra_headers if extra_headers else None,
                    routed_model=current_model or None,
                    is_streaming=is_streaming,
                    user_query=user_query,
                    t_stream_start=t0,
                )
                return

            # Buffered non-streaming inspection path (Anthropic back-translation and/or Condition A/B)
            latency_us = (time.perf_counter() - t0) * 1_000_000.0
            resp_bytes = upstream_resp.content
            content_type = upstream_resp.headers.get("content-type", "application/json")

            if upstream_resp.status_code in _AUTO_ESCALATE_HTTP_STATUSES and can_auto_escalate and not escalated:
                _, current_model = self._perform_auto_escalation(
                    tenant_id=tenant_id,
                    routing_query_text=routing_query_text,
                    initial_model=initial_model,
                    extra_headers=extra_headers,
                    reason=f"http_{upstream_resp.status_code}",
                )
                escalated = True
                continue

            found_anthropic = False
            parsed_for_validation: Any = None
            raw_json_valid = False

            if upstream_resp.status_code == 200:
                try:
                    raw_parsed = json.loads(resp_bytes.decode("utf-8"))
                    raw_json_valid = True
                    parsed_for_validation = raw_parsed
                except Exception:
                    raw_parsed = None

                if is_openai_to_anthropic and isinstance(raw_parsed, dict):
                    if "content" in raw_parsed and ("type" in raw_parsed or "role" in raw_parsed or "id" in raw_parsed):
                        openai_resp = translate_anthropic_to_openai_response(raw_parsed, routed_model=current_model)
                        resp_bytes = json.dumps(openai_resp).encode("utf-8")
                        content_type = "application/json"
                        found_anthropic = True

                        # If checking Condition B, validate both raw Anthropic tool_use and OpenAI response
                        if has_tools and can_auto_escalate and not escalated:
                            bad_raw, raw_reason = _detect_malformed_tool_or_empty_completion(
                                raw_parsed, is_anthropic=True, is_gemini=False
                            )
                            if bad_raw:
                                _, current_model = self._perform_auto_escalation(
                                    tenant_id=tenant_id,
                                    routing_query_text=routing_query_text,
                                    initial_model=initial_model,
                                    extra_headers=extra_headers,
                                    reason=raw_reason,
                                )
                                escalated = True
                                continue
                        parsed_for_validation = openai_resp

                if has_tools and can_auto_escalate and not escalated:
                    if not raw_json_valid:
                        is_bad, bad_reason = True, "invalid_json_200"
                    else:
                        is_bad, bad_reason = _detect_malformed_tool_or_empty_completion(
                            parsed_for_validation,
                            is_anthropic=is_anthropic_msg and not is_openai_to_anthropic,
                            is_gemini=is_gemini_gen,
                        )
                    if is_bad:
                        _, current_model = self._perform_auto_escalation(
                            tenant_id=tenant_id,
                            routing_query_text=routing_query_text,
                            initial_model=initial_model,
                            extra_headers=extra_headers,
                            reason=bad_reason,
                        )
                        escalated = True
                        continue

            if found_anthropic and isinstance(parsed_for_validation, dict):
                usage_data = parsed_for_validation.get("usage", {})
                self.telemetry.log_operation(
                    operation="proxy_forward",
                    model_id=current_model or "claude-sonnet-5-5",
                    latency_us=latency_us,
                    receipt={
                        "persisted_bytes_delta": 0,
                        "status": upstream_resp.status_code,
                        "prompt_tokens": usage_data.get("prompt_tokens", 0),
                        "completion_tokens": usage_data.get("completion_tokens", 0),
                    },
                    input_digest=ZeroRetentionTelemetryLogger.compute_sha256(user_query) if user_query else "0" * 64,
                    tokens_saved=0,
                )
            else:
                self.telemetry.log_operation(
                    operation="proxy_forward",
                    model_id=current_model or self._extract_model_name({}),
                    latency_us=latency_us,
                    receipt={"persisted_bytes_delta": 0, "status": upstream_resp.status_code},
                    input_digest=ZeroRetentionTelemetryLogger.compute_sha256(user_query) if user_query else "0" * 64,
                    tokens_saved=0,
                )

            self._send_buffered_response(
                status_code=upstream_resp.status_code,
                resp_bytes=resp_bytes,
                content_type=content_type,
                upstream_headers=upstream_resp.headers,
                extra_headers=extra_headers if extra_headers else None,
            )
            return

    def _forward_request(
        self,
        method: str,
        body_bytes: Optional[bytes] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        routed_model: Optional[str] = None,
        forward_path: Optional[str] = None,
        is_openai_to_anthropic: bool = False,
        is_streaming: bool = False,
        user_query: Optional[str] = None,
    ) -> None:
        """Forward non-chat or fallback HTTP request upstream and stream response back to client."""
        path = forward_path or self.path
        path_only = self.path.split("?")[0]
        is_gemini_gen = ":generateContent" in path_only or ":streamGenerateContent" in path_only
        base_url = self._resolve_upstream_base_url(self.path, routed_model)

        if "generativelanguage.googleapis.com" in base_url and not is_gemini_gen and "/chat/completions" in path:
            if not (base_url.endswith("/openai") or base_url.endswith("/v1beta/openai")):
                path = "/v1beta/openai/chat/completions"

        target_url = _join_upstream_url(base_url, path)
        req_headers = self._build_upstream_headers(base_url, is_openai_to_anthropic)

        try:
            t_stream_start = time.perf_counter()
            req = self.http_client.build_request(
                method=method,
                url=target_url,
                headers=req_headers,
                content=body_bytes,
                timeout=120.0,
            )
            upstream_resp = self.http_client.send(req, stream=True)
            self._stream_upstream_response(
                upstream_resp=upstream_resp,
                extra_headers=extra_headers,
                routed_model=routed_model,
                is_streaming=is_streaming,
                user_query=user_query,
                t_stream_start=t_stream_start,
            )
        except httpx.RequestError as e:
            logger.error("Upstream connection failure: %s", e)
            self._send_json(502, {"error": f"Upstream proxy gateway error: {e}"}, extra_headers=extra_headers)

    def _send_json(
        self,
        status: int,
        data: Dict[str, Any],
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(hk, str(hv))
        self.send_header("Access-Control-Allow-Origin", "*")
        if extra_headers:
            self.send_header("Access-Control-Expose-Headers", ", ".join(extra_headers.keys()))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default BaseHTTPRequestHandler access log to keep console clean."""
        return


def create_proxy_server(
    port: int = 8080,
    host: str = "127.0.0.1",
    openai_upstream: str = "https://api.openai.com/v1",
    anthropic_upstream: str = "https://api.anthropic.com/v1",
    gemini_upstream: str = "https://generativelanguage.googleapis.com",
    top_k: int = 5,
    min_tools_to_prune: int = 6,
    embedding_model: Optional[str] = None,
    enclave_client: Optional[EnclaveDirectClient] = None,
    telemetry_logger: Optional[ZeroRetentionTelemetryLogger] = None,
    enable_model_routing: bool = False,
    model_router_id: str = "enterprise-model-router",
    model_tiers_config: Optional[str] = None,
    model_tiers: Optional[Dict[int, str]] = None,
    tenant_id: str = "default",
    enable_preferences: bool = False,
    preference_threshold: float = 0.35,
    preference_adapter: Optional[Any] = None,
    enable_trajectory_context: bool = True,
    enable_auto_escalate: bool = False,
    auto_escalate_target_tier: int = 3,
) -> ThreadingHTTPServer:
    """Instantiate and configure the ThreadingHTTPServer proxy."""
    client = enclave_client or EnclaveDirectClient()
    telemetry = telemetry_logger or get_telemetry_logger()
    http_transport = httpx.HTTPTransport(retries=1)
    shared_http = httpx.Client(transport=http_transport, timeout=120.0)

    resolved_tiers = DEFAULT_MODEL_TIERS.copy()
    if model_tiers_config and Path(model_tiers_config).is_file():
        try:
            with open(model_tiers_config, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                resolved_tiers = {int(k): str(v) for k, v in loaded.items()}
        except Exception as e:
            logger.warning("Failed to load model tiers config from %s: %s", model_tiers_config, e)
    elif model_tiers is not None:
        resolved_tiers = model_tiers.copy()

    pref_adapter = preference_adapter
    if pref_adapter is None:
        try:
            from apical.preference import DeveloperPreferenceAdapter
            pref_adapter = DeveloperPreferenceAdapter(
                enclave_client=client,
                telemetry_logger=telemetry,
                tenant_id=tenant_id,
            )
        except Exception as e:
            logger.debug("DeveloperPreferenceAdapter auto-init: %s", e)
            pref_adapter = None

    class CustomHandler(ArborProxyHandler):
        pass

    CustomHandler.enclave_client = client
    CustomHandler.telemetry = telemetry
    CustomHandler.openai_upstream = openai_upstream
    CustomHandler.anthropic_upstream = anthropic_upstream
    CustomHandler.gemini_upstream = gemini_upstream
    CustomHandler.top_k = top_k
    CustomHandler.min_tools_to_prune = min_tools_to_prune
    CustomHandler.embedding_model = embedding_model
    CustomHandler.http_client = shared_http
    CustomHandler.enable_model_routing = enable_model_routing
    CustomHandler.model_router_id = model_router_id
    CustomHandler.model_tiers = resolved_tiers
    CustomHandler.tenant_id = tenant_id
    CustomHandler._router_initialized = False
    CustomHandler._initialized_routers = set()
    CustomHandler.enable_preferences = enable_preferences
    CustomHandler.preference_threshold = preference_threshold
    CustomHandler.preference_adapter = pref_adapter
    CustomHandler.enable_trajectory_context = enable_trajectory_context
    CustomHandler.enable_auto_escalate = enable_auto_escalate
    CustomHandler.auto_escalate_target_tier = auto_escalate_target_tier

    server = ThreadingHTTPServer((host, port), CustomHandler)
    return server


def parse_args(args: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for apical-proxy."""
    parser = argparse.ArgumentParser(description="Apical Arbor In-Line LLM Schema Pruning & Model Routing Reverse Proxy")
    parser.add_argument("--port", type=int, default=8080, help="Local listen port (default: 8080)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Local listen host (default: 127.0.0.1)")
    parser.add_argument("--openai-upstream", type=str, default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"), help="Upstream OpenAI API base URL")
    parser.add_argument("--anthropic-upstream", type=str, default=os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"), help="Upstream Anthropic API base URL")
    parser.add_argument("--gemini-upstream", type=str, default=os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com"), help="Upstream Google Gemini API base URL")
    parser.add_argument("--top-k", type=int, default=5, help="Number of shortlisted candidate tools to retain (default: 5)")
    parser.add_argument("--min-tools", type=int, default=6, help="Minimum tool count threshold to trigger pruning (default: 6)")
    parser.add_argument("--embedding-model", type=str, default=os.getenv("APICAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2"), help="Dense embedding model for tool semantic ranking (default: all-MiniLM-L6-v2)")
    parser.add_argument("--enable-model-routing", action="store_true", default=False, help="Flag to enable dynamic model tier routing")
    parser.add_argument("--model-router-id", type=str, default="enterprise-model-router", help="Router ID on the enclave (default: enterprise-model-router)")
    parser.add_argument("--model-tiers-config", type=str, default=None, help="Optional JSON file path configuring tier mappings")
    parser.add_argument("--enable-preferences", action="store_true", default=False, help="Flag to enable developer preference directive injection")
    parser.add_argument("--preference-threshold", type=float, default=0.35, help="Minimum affinity threshold for preference directive injection (default: 0.35)")
    parser.add_argument("--enable-trajectory-context", dest="enable_trajectory_context", action="store_true", help="Include canonical trajectory-state summary prefix during model routing (default: True)")
    parser.add_argument("--disable-trajectory-context", dest="enable_trajectory_context", action="store_false", help="Disable canonical trajectory-state summary prefix during model routing")
    parser.set_defaults(enable_trajectory_context=True)
    parser.add_argument("--enable-auto-escalate", action="store_true", default=False, help="Enable autonomous closed-loop retry-and-reinforce escalation on upstream failure")
    parser.add_argument("--auto-escalate-target-tier", type=int, default=3, help="Target tier for autonomous escalation failover (default: 3)")

    return parser.parse_args(args)


def main() -> None:
    args = parse_args()

    server = create_proxy_server(
        port=args.port,
        host=args.host,
        openai_upstream=args.openai_upstream,
        anthropic_upstream=args.anthropic_upstream,
        gemini_upstream=args.gemini_upstream,
        top_k=args.top_k,
        min_tools_to_prune=args.min_tools,
        embedding_model=args.embedding_model,
        enable_model_routing=args.enable_model_routing,
        model_router_id=args.model_router_id,
        model_tiers_config=args.model_tiers_config,
        enable_preferences=args.enable_preferences,
        preference_threshold=args.preference_threshold,
        enable_trajectory_context=args.enable_trajectory_context,
        enable_auto_escalate=args.enable_auto_escalate,
        auto_escalate_target_tier=args.auto_escalate_target_tier,
    )

    logger.info("==================================================================")
    logger.info("Apical Arbor Reverse Proxy running at http://%s:%d", args.host, args.port)
    logger.info("OpenAI Base URL:     http://%s:%d/v1", args.host, args.port)
    logger.info("Anthropic Base URL:  http://%s:%d", args.host, args.port)
    logger.info("Gemini Base URL:     http://%s:%d", args.host, args.port)
    logger.info("Forwarding OpenAI -> %s", args.openai_upstream)
    logger.info("Forwarding Anthropic -> %s", args.anthropic_upstream)
    logger.info("Forwarding Gemini -> %s", args.gemini_upstream)
    logger.info("Model Routing:       %s (router_id=%s)", "ENABLED" if args.enable_model_routing else "DISABLED (on-demand via auto / header)", args.model_router_id)
    logger.info("Trajectory Context:  %s", "ENABLED" if args.enable_trajectory_context else "DISABLED")
    logger.info("Auto-Escalation:     %s (target_tier=%d)", "ENABLED" if args.enable_auto_escalate else "DISABLED (on-demand via header)", args.auto_escalate_target_tier)
    logger.info("Coder Preferences:   %s (threshold=%.2f)", "ENABLED" if args.enable_preferences else "DISABLED (on-demand via header)", args.preference_threshold)
    logger.info("Top-K Tools Shortlist: %d (triggered when tools >= %d)", args.top_k, args.min_tools)
    logger.info("Embedding Backbone:    %s", args.embedding_model)
    logger.info("Zero-Retention Ledger: %s", DEFAULT_TELEMETRY_LOG)
    logger.info("==================================================================")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down apical-proxy gracefully.")
        server.server_close()


if __name__ == "__main__":
    main()

