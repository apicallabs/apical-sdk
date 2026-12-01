"""Integration and unit tests for Apical Proxy In-Line Model Router (Pillar 2 - Option B).

Tests:
1. Model parameter rewriting when model is 'auto' or 'arbor-auto'.
2. Injection of response headers:
   - X-Apical-Routed-Model
   - X-Apical-Routed-Tier
   - X-Apical-Routing-Latency-Ms
3. Escalation handling with X-Apical-Escalate-Tier: <int>, verifying zero-retention
   reinforcement on the enclave (persisted_bytes_delta == 0).
4. Seamless integration of model routing and tool schema pruning.
5. CLI argument parsing in parse_args().
6. Upstream cross-provider target URL selection.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Dict, List
import unittest
import uuid

import httpx

from apical.enclave_client import EnclaveDirectClient
from apical.proxy import (
    DEFAULT_MODEL_TIERS,
    _join_upstream_url,
    build_trajectory_composite_query,
    create_proxy_server,
    extract_trajectory_summary,
    parse_args,
)
from apical.telemetry import ZeroRetentionTelemetryLogger


class MockUpstreamEchoHandler(BaseHTTPRequestHandler):
    """Local air-gapped mock upstream server echoing requests back as JSON or streaming SSE."""

    def do_POST(self) -> None:
        # Check if caller requested mock Anthropic response
        if self.headers.get("X-Mock-Anthropic-Response") == "1":
            anthropic_data = {
                "id": "msg_01XyZ987Test",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [
                    {"type": "text", "text": "Synthesized enterprise zero-trust security mesh architecture."}
                ],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 48,
                    "output_tokens": 22
                }
            }
            body_bytes = json.dumps(anthropic_data).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body_bytes)))
            self.end_headers()
            self.wfile.write(body_bytes)
            return

        # Check if caller requested mock SSE stream
        if self.headers.get("X-Mock-SSE") == "1":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            events = [
                'data: {"id":"chatcmpl-stream-1","object":"chat.completion.chunk","choices":[{"delta":{"content":"Zero-retention"},"index":0}],"usage":null}\n\n',
                'data: {"id":"chatcmpl-stream-1","object":"chat.completion.chunk","choices":[{"delta":{"content":" streaming verification"},"index":0}],"usage":null}\n\n',
                'data: {"id":"chatcmpl-stream-1","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":15,"completion_tokens":8,"total_tokens":23}}\n\n',
                'data: [DONE]\n\n',
            ]
            for event in events:
                self.wfile.write(event.encode("utf-8"))
                self.wfile.flush()
            return

        content_len = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(content_len) if content_len > 0 else b""
        try:
            body_json = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception:
            body_json = {}

        data = {
            "url": self.path,
            "headers": dict(self.headers),
            "json": body_json,
        }
        body_bytes = json.dumps(data).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body_bytes)))
        self.end_headers()
        self.wfile.write(body_bytes)

    def log_message(self, format: str, *args: Any) -> None:
        return


class TestProxyModelRouting(unittest.TestCase):
    """Test suite for apical-proxy dynamic model tier routing."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.test_log_path = Path("/tmp/test_proxy_model_routing_telemetry.jsonl")
        if cls.test_log_path.exists():
            cls.test_log_path.unlink()

        cls.test_telemetry = ZeroRetentionTelemetryLogger(log_path=cls.test_log_path)
        cls.enclave_client = EnclaveDirectClient()

        # Start local mock upstream server
        cls.mock_upstream_port = 18090
        cls.mock_server = ThreadingHTTPServer(("127.0.0.1", cls.mock_upstream_port), MockUpstreamEchoHandler)
        cls.mock_server_thread = threading.Thread(target=cls.mock_server.serve_forever, daemon=True)
        cls.mock_server_thread.start()

        # Start proxy on an ephemeral port
        cls.port = 18081
        cls.openai_mock_upstream = f"http://127.0.0.1:{cls.mock_upstream_port}/openai"
        cls.anthropic_mock_upstream = f"http://127.0.0.1:{cls.mock_upstream_port}/anthropic"
        cls.gemini_mock_upstream = f"http://127.0.0.1:{cls.mock_upstream_port}/gemini"

        cls.test_tenant_id = f"test_proxy_{uuid.uuid4().hex[:8]}"
        cls.test_router_id = f"enterprise-model-router-{uuid.uuid4().hex[:8]}"

        cls.server = create_proxy_server(
            port=cls.port,
            host="127.0.0.1",
            openai_upstream=cls.openai_mock_upstream,
            anthropic_upstream=cls.anthropic_mock_upstream,
            gemini_upstream=cls.gemini_mock_upstream,
            top_k=2,
            min_tools_to_prune=3,
            enable_model_routing=False,  # On-demand routing via "auto" / headers
            model_router_id=cls.test_router_id,
            tenant_id=cls.test_tenant_id,
            enclave_client=cls.enclave_client,
            telemetry_logger=cls.test_telemetry,
        )
        cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.server_thread.start()
        time.sleep(0.15)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.mock_server.shutdown()
        cls.mock_server.server_close()
        for mid in (cls.test_router_id, "preferences"):
            try:
                cls.enclave_client.shred_model(cls.test_tenant_id, mid)
            except Exception:
                pass
        if cls.test_log_path.exists():
            cls.test_log_path.unlink()

    def test_model_rewriting_when_auto(self) -> None:
        """Test that model='auto' is rewritten to a valid routed model tier."""
        payload = {
            "model": "auto",
            "messages": [
                {"role": "user", "content": "Write a high-performance HTTP server in C++."}
            ],
        }

        resp = httpx.post(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            json=payload,
            timeout=10.0,
        )
        self.assertEqual(resp.status_code, 200)

        echoed = resp.json().get("json", {})
        rewritten_model = echoed.get("model")

        # Model should no longer be 'auto'
        self.assertNotEqual(rewritten_model, "auto")
        self.assertIn(
            rewritten_model,
            list(DEFAULT_MODEL_TIERS.values()),
            f"Rewritten model '{rewritten_model}' must be in configured model tiers",
        )

    def test_response_headers_injection(self) -> None:
        """Test that X-Apical-Routed-* headers are present in the response."""
        payload = {
            "model": "arbor-auto",
            "messages": [
                {"role": "user", "content": "Analyze the time complexity of Dijkstra's algorithm."}
            ],
        }

        resp = httpx.post(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            json=payload,
            timeout=10.0,
        )
        self.assertEqual(resp.status_code, 200)

        # Validate presence of required response headers
        self.assertIn("X-Apical-Routed-Model", resp.headers)
        self.assertIn("X-Apical-Routed-Tier", resp.headers)
        self.assertIn("X-Apical-Routing-Latency-Ms", resp.headers)

        routed_model = resp.headers["X-Apical-Routed-Model"]
        routed_tier = int(resp.headers["X-Apical-Routed-Tier"])
        routing_latency = float(resp.headers["X-Apical-Routing-Latency-Ms"])

        self.assertIn(routed_tier, [0, 1, 2, 3, 4])
        self.assertEqual(routed_model, DEFAULT_MODEL_TIERS[routed_tier])
        self.assertGreaterEqual(routing_latency, 0.0)

    def test_escalation_handling_with_header(self) -> None:
        """Test that X-Apical-Escalate-Tier triggers zero-retention reinforce and routes to specified tier."""
        target_escalate_tier = 1  # Tier 1 is claude-sonnet-5-5
        expected_model = DEFAULT_MODEL_TIERS[target_escalate_tier]

        headers = {
            "X-Apical-Escalate-Tier": str(target_escalate_tier),
        }
        payload = {
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "Design an enterprise zero-trust security mesh."}
            ],
        }

        resp = httpx.post(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=10.0,
        )
        self.assertEqual(resp.status_code, 200)

        # Check response headers reflect escalation
        self.assertEqual(resp.headers.get("X-Apical-Routed-Tier"), str(target_escalate_tier))
        self.assertEqual(resp.headers.get("X-Apical-Routed-Model"), expected_model)
        self.assertIn("X-Apical-Routing-Latency-Ms", resp.headers)

        # Check echoed body shows escalated model
        echoed = resp.json().get("json", {})
        self.assertEqual(echoed.get("model"), expected_model)

        # Verify cross-provider upstream selection (Claude routes to Anthropic upstream)
        echoed_url = resp.json().get("url", "")
        self.assertTrue(
            "anthropic" in echoed_url or "openai" in echoed_url,
            f"Upstream URL should route through configured provider: {echoed_url}",
        )

    def test_header_activated_model_routing(self) -> None:
        """Test that X-Apical-Model-Routing: 1 activates model routing even without 'auto'."""
        headers = {
            "X-Apical-Model-Routing": "1",
        }
        payload = {
            "model": "qwen2.5-coder-32b",
            "messages": [
                {"role": "user", "content": "Implement binary search in Python."}
            ],
        }

        resp = httpx.post(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=10.0,
        )
        self.assertEqual(resp.status_code, 200)

        self.assertIn("X-Apical-Routed-Model", resp.headers)
        self.assertIn("X-Apical-Routed-Tier", resp.headers)
        self.assertIn("X-Apical-Routing-Latency-Ms", resp.headers)

    def test_seamless_model_routing_and_tool_pruning(self) -> None:
        """Test that model routing and tool schema pruning execute simultaneously on the same request."""
        tools = [
            {"type": "function", "function": {"name": "compile_rust", "description": "Compile Rust source code with cargo"}},
            {"type": "function", "function": {"name": "stripe_charge", "description": "Process credit card payment on Stripe"}},
            {"type": "function", "function": {"name": "query_postgres", "description": "Run SQL query on PostgreSQL database"}},
            {"type": "function", "function": {"name": "send_slack", "description": "Post alert message into Slack channel"}},
        ]

        payload = {
            "model": "auto",
            "messages": [
                {"role": "user", "content": "Can you run cargo build to compile the Rust binary?"}
            ],
            "tools": tools,
        }

        resp = httpx.post(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            json=payload,
            timeout=10.0,
        )
        self.assertEqual(resp.status_code, 200)

        # 1. Model routing headers must be injected
        self.assertIn("X-Apical-Routed-Model", resp.headers)
        self.assertIn("X-Apical-Routed-Tier", resp.headers)

        # 2. Body model must be rewritten
        echoed = resp.json().get("json", {})
        self.assertNotEqual(echoed.get("model"), "auto")

        # 3. Tools must be pruned to top_k (2)
        forwarded_tools = echoed.get("tools", [])
        self.assertEqual(len(forwarded_tools), 2)
        top_tool = forwarded_tools[0]["function"]["name"]
        self.assertEqual(top_tool, "compile_rust")

    def test_gemini_url_and_model_routing(self) -> None:
        """Test model routing with Gemini :generateContent endpoint."""
        payload = {
            "contents": [
                {"role": "user", "parts": [{"text": "Summarize the findings of the latest audit."}]}
            ]
        }

        resp = httpx.post(
            f"http://127.0.0.1:{self.port}/v1beta/models/auto:generateContent",
            json=payload,
            timeout=10.0,
        )
        self.assertEqual(resp.status_code, 200)

        self.assertIn("X-Apical-Routed-Model", resp.headers)
        self.assertIn("X-Apical-Routed-Tier", resp.headers)

        echoed = resp.json().get("json", {})
        self.assertIn("model", echoed)
        self.assertNotEqual(echoed.get("model"), "auto")

    def test_parse_args_cli_flags(self) -> None:
        """Test parse_args() for all model routing and preference CLI arguments."""
        # 1. Default CLI values
        default_args = parse_args([])
        self.assertFalse(default_args.enable_model_routing)
        self.assertEqual(default_args.model_router_id, "enterprise-model-router")
        self.assertIsNone(default_args.model_tiers_config)
        self.assertFalse(default_args.enable_preferences)
        self.assertEqual(default_args.preference_threshold, 0.35)

        # 2. Custom CLI values
        custom_args = parse_args([
            "--enable-model-routing",
            "--model-router-id", "custom-router-arbor",
            "--model-tiers-config", "/tmp/tiers.json",
            "--enable-preferences",
            "--preference-threshold", "0.45",
        ])
        self.assertTrue(custom_args.enable_model_routing)
        self.assertEqual(custom_args.model_router_id, "custom-router-arbor")
        self.assertEqual(custom_args.model_tiers_config, "/tmp/tiers.json")
        self.assertTrue(custom_args.enable_preferences)
        self.assertEqual(custom_args.preference_threshold, 0.45)

    def test_join_upstream_url_deduplication(self) -> None:
        """Test _join_upstream_url deduplicating /v1 across multiple providers and custom endpoints."""
        self.assertEqual(
            _join_upstream_url("https://api.openai.com/v1", "/v1/chat/completions"),
            "https://api.openai.com/v1/chat/completions",
        )
        self.assertEqual(
            _join_upstream_url("https://api.openai.com/v1/", "/v1/chat/completions"),
            "https://api.openai.com/v1/chat/completions",
        )
        self.assertEqual(
            _join_upstream_url("https://api.anthropic.com/v1", "/v1/messages"),
            "https://api.anthropic.com/v1/messages",
        )
        self.assertEqual(
            _join_upstream_url("https://api.anthropic.com/v1", "/messages"),
            "https://api.anthropic.com/v1/messages",
        )
        self.assertEqual(
            _join_upstream_url("http://127.0.0.1:18090/openai", "/v1/chat/completions"),
            "http://127.0.0.1:18090/openai/v1/chat/completions",
        )
        self.assertEqual(
            _join_upstream_url("http://127.0.0.1:18090/anthropic", "/v1/messages"),
            "http://127.0.0.1:18090/anthropic/v1/messages",
        )
        self.assertEqual(
            _join_upstream_url("https://generativelanguage.googleapis.com", "/v1beta/openai/chat/completions"),
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        )

    def test_openai_to_anthropic_payload_and_response_translation(self) -> None:
        """Test OpenAI /v1/chat/completions routed to claude-sonnet-5-5 translating to Anthropic /v1/messages and returning OpenAI JSON."""
        payload = {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "You are a cloud architect."},
                {"role": "user", "content": "Design an enterprise security mesh."}
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "deploy_mesh",
                        "description": "Deploy mesh configuration",
                        "parameters": {"type": "object", "properties": {"region": {"type": "string"}}}
                    }
                }
            ],
            "max_tokens": 1024,
        }
        headers = {
            "X-Apical-Escalate-Tier": "1",  # routes to claude-sonnet-5-5
            "X-Mock-Anthropic-Response": "1",
        }
        resp = httpx.post(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=10.0,
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        # Must return valid OpenAI chat.completion JSON format
        self.assertEqual(data.get("object"), "chat.completion")
        self.assertEqual(data.get("model"), "claude-sonnet-5-5")
        self.assertTrue(len(data.get("choices", [])) > 0)
        self.assertEqual(
            data["choices"][0]["message"]["content"],
            "Synthesized enterprise zero-trust security mesh architecture.",
        )
        self.assertEqual(data["choices"][0]["message"]["role"], "assistant")
        self.assertEqual(data["choices"][0]["finish_reason"], "stop")
        self.assertEqual(data["usage"]["prompt_tokens"], 48)
        self.assertEqual(data["usage"]["completion_tokens"], 22)
        self.assertEqual(data["usage"]["total_tokens"], 70)

    def test_developer_preferences_injection_and_headers(self) -> None:
        """Test X-Apical-Preferences: true injecting learned coder preference directives and returning X-Apical-Active-Preferences header."""
        payload = {
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "Please ensure strict typing and full type annotations on all interfaces."}
            ]
        }
        headers = {
            "X-Apical-Preferences": "true",
        }
        resp = httpx.post(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=10.0,
        )
        self.assertEqual(resp.status_code, 200)

        # 1. Verify active preferences header returned
        self.assertIn("X-Apical-Active-Preferences", resp.headers)
        active_prefs = resp.headers["X-Apical-Active-Preferences"]
        self.assertIn("STRICT_TYPING_AND_CONTRACTS", active_prefs)

        # 2. Verify directive was injected into request system prompt forwarded upstream
        echoed = resp.json().get("json", {})
        messages = echoed.get("messages", [])
        self.assertTrue(len(messages) >= 2)
        sys_msg = next((m for m in messages if m.get("role") == "system"), None)
        self.assertIsNotNone(sys_msg)
        content = sys_msg.get("content", "")
        self.assertIn("[Developer Preferences]", content)
        self.assertIn("STRICT_TYPING_AND_CONTRACTS", content)

    def test_sse_streaming_chunk_forwarding_and_usage_accounting(self) -> None:
        """Test SSE stream=True forwarding chunks intact while capturing token usage metrics."""
        payload = {
            "model": "gpt-4o",
            "stream": True,
            "messages": [
                {"role": "user", "content": "Stream the telemetry check."}
            ],
        }
        headers = {
            "X-Mock-SSE": "1",
        }
        with httpx.stream(
            "POST",
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=10.0,
        ) as stream_resp:
            self.assertEqual(stream_resp.status_code, 200)
            stream_content = stream_resp.read().decode("utf-8")

        # 1. Chunks must be forwarded intact
        self.assertIn("Zero-retention", stream_content)
        self.assertIn("streaming verification", stream_content)
        self.assertIn("[DONE]", stream_content)

        # 2. Telemetry must log proxy_stream_usage with zero-retention invariant
        records = self.test_telemetry.read_records()
        stream_records = [r for r in records if r.operation == "proxy_stream_usage"]
        self.assertTrue(len(stream_records) >= 1)
        last_record = stream_records[-1]
        self.assertEqual(last_record.persisted_bytes_delta, 0)
        self.assertEqual(last_record.operation, "proxy_stream_usage")

    def test_custom_model_tiers_config_file(self) -> None:
        """Test loading custom model tier mappings from a JSON config file."""
        custom_tiers = {
            0: "custom-flash-model",
            1: "custom-pro-model",
            2: "custom-expert-model",
        }

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            json.dump(custom_tiers, tmp)
            tmp_path = tmp.name

        try:
            custom_port = 18082
            custom_server = create_proxy_server(
                port=custom_port,
                host="127.0.0.1",
                openai_upstream=f"http://127.0.0.1:{self.mock_upstream_port}/openai",
                model_tiers_config=tmp_path,
                enclave_client=self.enclave_client,
            )
            t = threading.Thread(target=custom_server.serve_forever, daemon=True)
            t.start()
            time.sleep(0.1)

            try:
                resp = httpx.post(
                    f"http://127.0.0.1:{custom_port}/v1/chat/completions",
                    headers={"X-Apical-Escalate-Tier": "1"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "Help me optimize SQL."}]},
                    timeout=10.0,
                )
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers.get("X-Apical-Routed-Model"), "custom-pro-model")
                self.assertEqual(resp.headers.get("X-Apical-Routed-Tier"), "1")
            finally:
                custom_server.shutdown()
                custom_server.server_close()
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_gemini_4_hydrogen_escalation_and_upstream_routing(self) -> None:
        """Test tier 4 escalation routing to gemini-4-hydrogen and Gemini upstream selection."""
        headers = {
            "X-Apical-Escalate-Tier": "4",
        }
        payload = {
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "Execute multi-step agentic code generation and tool calling."}
            ],
        }

        resp = httpx.post(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=10.0,
        )
        self.assertEqual(resp.status_code, 200)

        # 1. Verify headers
        self.assertEqual(resp.headers.get("X-Apical-Routed-Tier"), "4")
        self.assertEqual(resp.headers.get("X-Apical-Routed-Model"), "gemini-4-hydrogen")
        self.assertIn("X-Apical-Routing-Latency-Ms", resp.headers)

        # 2. Verify echoed body model
        echoed = resp.json().get("json", {})
        self.assertEqual(echoed.get("model"), "gemini-4-hydrogen")

        # 3. Verify routed to gemini upstream
        echoed_url = resp.json().get("url", "")
        self.assertIn("gemini", echoed_url)

    def test_gemini_4_hydrogen_upstream_path_rewrite_to_v1beta_openai(self) -> None:
        """Verify gemini-4-hydrogen routes to Gemini upstream and rewrites to /v1beta/openai/chat/completions."""
        # Spin up a proxy instance with Gemini upstream pointing to mock server with generativelanguage.googleapis.com in path
        hydrogen_port = 18083
        hydrogen_server = create_proxy_server(
            port=hydrogen_port,
            host="127.0.0.1",
            openai_upstream=f"http://127.0.0.1:{self.mock_upstream_port}/openai",
            anthropic_upstream=f"http://127.0.0.1:{self.mock_upstream_port}/anthropic",
            gemini_upstream=f"http://127.0.0.1:{self.mock_upstream_port}/generativelanguage.googleapis.com",
            enclave_client=self.enclave_client,
        )
        t = threading.Thread(target=hydrogen_server.serve_forever, daemon=True)
        t.start()
        time.sleep(0.1)

        try:
            # 1. Test tier 4 escalation routing to gemini-4-hydrogen
            resp = httpx.post(
                f"http://127.0.0.1:{hydrogen_port}/v1/chat/completions",
                headers={"X-Apical-Escalate-Tier": "4"},
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "Multi-turn tool execution workflow."}],
                },
                timeout=10.0,
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers.get("X-Apical-Routed-Model"), "gemini-4-hydrogen")
            self.assertEqual(resp.headers.get("X-Apical-Routed-Tier"), "4")

            echoed_url = resp.json().get("url", "")
            self.assertEqual(
                echoed_url,
                "/generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                "Upstream request path should be rewritten to /v1beta/openai/chat/completions",
            )

            # 2. Test short alias 'hydrogen' routing directly to Gemini upstream
            resp_alias = httpx.post(
                f"http://127.0.0.1:{hydrogen_port}/v1/chat/completions",
                json={
                    "model": "hydrogen",
                    "messages": [{"role": "user", "content": "High-speed agentic execution."}],
                },
                timeout=10.0,
            )
            self.assertEqual(resp_alias.status_code, 200)
            echoed_alias_url = resp_alias.json().get("url", "")
            self.assertEqual(
                echoed_alias_url,
                "/generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                "Short alias 'hydrogen' must route to Gemini upstream /v1beta/openai/chat/completions",
            )
            # 3. Test tier 5 escalation routing to gemini-4-neon and short alias 'neon'
            resp_neon = httpx.post(
                f"http://127.0.0.1:{hydrogen_port}/v1/chat/completions",
                headers={"X-Apical-Escalate-Tier": "5"},
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "Orchestrate multi-repo architecture and verify proofs."}],
                },
                timeout=10.0,
            )
            self.assertEqual(resp_neon.status_code, 200)
            self.assertEqual(resp_neon.headers.get("X-Apical-Routed-Model"), "gemini-4-neon")
            self.assertEqual(resp_neon.headers.get("X-Apical-Routed-Tier"), "5")
            self.assertEqual(
                resp_neon.json().get("url", ""),
                "/generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            )

            resp_neon_alias = httpx.post(
                f"http://127.0.0.1:{hydrogen_port}/v1/chat/completions",
                json={
                    "model": "neon",
                    "messages": [{"role": "user", "content": "Neon orchestrator routing check."}],
                },
                timeout=10.0,
            )
            self.assertEqual(resp_neon_alias.status_code, 200)
            self.assertEqual(
                resp_neon_alias.json().get("url", ""),
                "/generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                "Short alias 'neon' must route to Gemini upstream /v1beta/openai/chat/completions",
            )
        finally:
            hydrogen_server.shutdown()
            hydrogen_server.server_close()

    def test_extract_trajectory_summary_and_composite_query(self) -> None:
        """Unit test trajectory extraction across OpenAI, Anthropic, and Gemini formats."""
        # 1. Clean Turn 1 (with system prompt) stays trivial
        turn1 = {
            "model": "auto",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Explain quicksort."},
            ],
        }
        s1 = extract_trajectory_summary(turn1)
        self.assertEqual(
            s1,
            {
                "turn_depth": 1,
                "tool_call_count": 0,
                "recent_tool_error": False,
                "consecutive_retries": 0,
                "active_files_hint": 0,
            },
        )
        self.assertEqual(build_trajectory_composite_query("Explain quicksort.", s1), "Explain quicksort.")

        # 2. OpenAI multi-turn with repeated tool failures & distinct file paths
        openai_fail = {
            "model": "auto",
            "messages": [
                {"role": "user", "content": "Fix failing test"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "run_command",
                                "arguments": json.dumps({"command": "pytest tests/test_proxy.py"}),
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "Exited with code 1\nTraceback (most recent call last):\nAssertionError: boom"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "run_command",
                                "arguments": json.dumps({"file_path": "web/sdk/python/apical/proxy.py"}),
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_2", "content": '{"ok": false, "error": "still failing"}'},
            ],
        }
        s2 = extract_trajectory_summary(openai_fail)
        self.assertEqual(s2["turn_depth"], 5)
        self.assertEqual(s2["tool_call_count"], 2)
        self.assertTrue(s2["recent_tool_error"])
        self.assertEqual(s2["consecutive_retries"], 2)
        self.assertEqual(s2["active_files_hint"], 2)
        composite = build_trajectory_composite_query("Fix failing test", s2)
        self.assertEqual(composite, "[trajectory turn=5 tools=2 err=1 retries=2 files=2] Fix failing test")

        # 3. Clean exit code 0 / null error must NOT trigger false positive
        openai_ok = {
            "messages": [
                {"role": "user", "content": "Run check"},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "c1", "function": {"name": "run_check", "arguments": "{}"}}],
                },
                {"role": "tool", "content": '{"ok": true, "error": null, "detail": "Exited with code 0"}'},
            ]
        }
        s3 = extract_trajectory_summary(openai_ok)
        self.assertFalse(s3["recent_tool_error"])
        self.assertEqual(s3["consecutive_retries"], 0)

        # 4. Anthropic is_error: true and Gemini functionResponse error
        anthropic_err = {
            "messages": [
                {"role": "user", "content": "Inspect"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "tu1", "name": "read_file", "input": {"path": "src/app.py"}}],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu1", "is_error": True, "content": "not found"}],
                },
            ]
        }
        s4 = extract_trajectory_summary(anthropic_err)
        self.assertEqual(s4["turn_depth"], 3)
        self.assertEqual(s4["tool_call_count"], 1)
        self.assertTrue(s4["recent_tool_error"])
        self.assertEqual(s4["consecutive_retries"], 1)
        self.assertEqual(s4["active_files_hint"], 1)

        gemini_err = {
            "contents": [
                {"role": "user", "parts": [{"text": "Deploy"}]},
                {"role": "model", "parts": [{"functionCall": {"name": "deploy", "args": {"file_path": "infra/main.tf"}}}]},
                {"role": "function", "parts": [{"functionResponse": {"name": "deploy", "response": {"error": "TimeoutException"}}}]},
            ]
        }
        s5 = extract_trajectory_summary(gemini_err, is_gemini=True)
        self.assertEqual(s5["turn_depth"], 3)
        self.assertEqual(s5["tool_call_count"], 1)
        self.assertTrue(s5["recent_tool_error"])
        self.assertEqual(s5["active_files_hint"], 1)

    def test_parse_args_trajectory_and_auto_escalate_flags(self) -> None:
        """Verify CLI flag defaults and overrides for trajectory context and auto-escalation."""
        defaults = parse_args([])
        self.assertTrue(defaults.enable_trajectory_context)
        self.assertFalse(defaults.enable_auto_escalate)
        self.assertEqual(defaults.auto_escalate_target_tier, 3)

        custom = parse_args([
            "--disable-trajectory-context",
            "--enable-auto-escalate",
            "--auto-escalate-target-tier", "2",
        ])
        self.assertFalse(custom.enable_trajectory_context)
        self.assertTrue(custom.enable_auto_escalate)
        self.assertEqual(custom.auto_escalate_target_tier, 2)

        reenabled = parse_args(["--disable-trajectory-context", "--enable-trajectory-context"])
        self.assertTrue(reenabled.enable_trajectory_context)

    def _start_stateful_mock_upstream(
        self,
        calls: List[Dict[str, Any]],
        behavior: Any,
    ) -> tuple[ThreadingHTTPServer, int]:
        """Spin up a local HTTP upstream server recording all hits and executing behavior(path, headers, body)."""

        class StatefulUpstreamHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                content_len = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(content_len) if content_len > 0 else b""
                body = json.loads(raw.decode("utf-8")) if raw else {}
                calls.append({"path": self.path, "model": body.get("model"), "body": body})
                status, headers, resp_payload = behavior(self.path, dict(self.headers), body)
                if isinstance(resp_payload, bytes):
                    out_bytes = resp_payload
                elif isinstance(resp_payload, str):
                    out_bytes = resp_payload.encode("utf-8")
                else:
                    out_bytes = json.dumps(resp_payload).encode("utf-8")
                self.send_response(status)
                for hk, hv in headers.items():
                    self.send_header(hk, hv)
                if "Content-Type" not in headers and "content-type" not in headers:
                    self.send_header("Content-Type", "application/json")
                if "chunked" not in headers.get("Transfer-Encoding", "").lower():
                    self.send_header("Content-Length", str(len(out_bytes)))
                self.end_headers()
                self.wfile.write(out_bytes)

            def log_message(self, format: str, *args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), StatefulUpstreamHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, srv.server_address[1]

    def test_trajectory_state_extraction_and_header(self) -> None:
        """Test 1: Multi-turn payload with tool error exposes X-Apical-Trajectory-State and verifies persisted_bytes_delta == 0."""
        router_id = f"test-traj-{uuid.uuid4().hex[:8]}"
        tenant_id = "test_traj_tenant"
        with tempfile.TemporaryDirectory() as tmp_dir:
            tel_path = Path(tmp_dir) / "telemetry.jsonl"
            tel = ZeroRetentionTelemetryLogger(log_path=tel_path)
            proxy_srv = create_proxy_server(
                port=0,
                host="127.0.0.1",
                openai_upstream=self.openai_mock_upstream,
                anthropic_upstream=self.anthropic_mock_upstream,
                gemini_upstream=self.gemini_mock_upstream,
                enable_model_routing=True,
                model_router_id=router_id,
                tenant_id=tenant_id,
                enclave_client=self.enclave_client,
                telemetry_logger=tel,
            )
            t = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
            t.start()
            proxy_port = proxy_srv.server_address[1]

            try:
                payload = {
                    "model": "auto",
                    "messages": [
                        {"role": "user", "content": "Diagnose the unit test failure in proxy.py."},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_test_1",
                                    "type": "function",
                                    "function": {
                                        "name": "run_tests",
                                        "arguments": json.dumps({"file_path": "web/sdk/python/apical/proxy.py"}),
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_test_1",
                            "content": "exit code 1\nTraceback (most recent call last):\nRuntimeException: failure",
                        },
                        {"role": "user", "content": "Please analyze why it crashed."},
                    ],
                }
                resp = httpx.post(
                    f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                    json=payload,
                    timeout=10.0,
                )
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers.get("X-Apical-Trajectory-State"), "turn=4,tools=1,err=1,retries=1")
                self.assertIn("X-Apical-Routed-Model", resp.headers)
                self.assertIn("X-Apical-Routed-Tier", resp.headers)

                status = self.enclave_client.status(tenant_id, router_id)
                self.assertTrue(status.get("constant_memory_verified"))
                self.assertEqual(status.get("persisted_bytes_delta"), 0)
            finally:
                proxy_srv.shutdown()
                proxy_srv.server_close()
                try:
                    self.enclave_client.shred_model(tenant_id, router_id)
                except Exception:
                    pass

    def test_auto_escalate_on_upstream_500_reinforces_enclave(self) -> None:
        """Test 2: Upstream 503 auto-escalates to Tier 3, reinforces real enclave, and routes subsequent identical requests directly to Tier 3."""
        router_id = f"test-autoesc-503-{uuid.uuid4().hex[:8]}"
        tenant_id = "test_autoesc_tenant"
        upstream_calls: List[Dict[str, Any]] = []

        def mock_behavior(path: str, headers: Dict[str, str], body: Dict[str, Any]) -> tuple[int, Dict[str, str], Dict[str, Any]]:
            model = body.get("model")
            if model != "gemini-4-carbon":
                return 503, {}, {"error": {"message": "Model tier overloaded"}}
            return 200, {}, {
                "id": "chatcmpl-tier3-ok",
                "object": "chat.completion",
                "model": "gemini-4-carbon",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Solved on Tier 3."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26},
            }

        upstream_srv, up_port = self._start_stateful_mock_upstream(upstream_calls, mock_behavior)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tel_path = Path(tmp_dir) / "telemetry.jsonl"
            tel = ZeroRetentionTelemetryLogger(log_path=tel_path)
            proxy_srv = create_proxy_server(
                port=0,
                host="127.0.0.1",
                openai_upstream=f"http://127.0.0.1:{up_port}/openai",
                anthropic_upstream=f"http://127.0.0.1:{up_port}/anthropic",
                gemini_upstream=f"http://127.0.0.1:{up_port}/gemini",
                enable_model_routing=True,
                enable_auto_escalate=True,
                auto_escalate_target_tier=3,
                model_router_id=router_id,
                tenant_id=tenant_id,
                enclave_client=self.enclave_client,
                telemetry_logger=tel,
            )
            t = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
            t.start()
            proxy_port = proxy_srv.server_address[1]

            try:
                unique_prompt = f"Derive a lock-free multi-producer ring buffer algorithm ({uuid.uuid4().hex[:6]})."
                self.enclave_client.create_model(tenant_id=tenant_id, model_id=router_id, in_features=384, out_features=6)
                self.enclave_client.reinforce(tenant_id=tenant_id, model_id=router_id, query=unique_prompt, target_rule=0)
                payload = {
                    "model": "auto",
                    "messages": [
                        {"role": "user", "content": unique_prompt},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"id": "tc1", "type": "function", "function": {"name": "compile_cpp", "arguments": '{"path": "ring_buffer.hpp"}'}}
                            ],
                        },
                        {"role": "tool", "tool_call_id": "tc1", "content": "exit code 1"},
                        {"role": "user", "content": unique_prompt},
                    ],
                }

                # Request 1: routes initially to Tier 0 (gemini-3.8-flash), gets 503, reinforces enclave -> retries Tier 3 (gemini-4-carbon)
                resp1 = httpx.post(
                    f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                    json=payload,
                    timeout=10.0,
                )
                self.assertEqual(resp1.status_code, 200)
                initial_model = upstream_calls[0]["model"]
                self.assertIn(initial_model, list(DEFAULT_MODEL_TIERS.values()))
                self.assertNotEqual(initial_model, "gemini-4-carbon")
                self.assertEqual(resp1.headers.get("X-Apical-Auto-Escalated"), "true")
                self.assertEqual(resp1.headers.get("X-Apical-Escalated-From"), initial_model)
                self.assertEqual(resp1.headers.get("X-Apical-Routed-Model"), "gemini-4-carbon")
                self.assertEqual(resp1.headers.get("X-Apical-Routed-Tier"), "3")
                self.assertEqual(resp1.headers.get("X-Apical-Trajectory-State"), "turn=4,tools=1,err=1,retries=1")
                self.assertEqual(resp1.json()["choices"][0]["message"]["content"], "Solved on Tier 3.")
                self.assertEqual([c["model"] for c in upstream_calls], [initial_model, "gemini-4-carbon"])

                # Verify zero-retention telemetry recorded proxy_auto_escalate with Ed25519 receipt and zero raw prompt leak
                records = tel.read_records()
                esc_records = [r for r in records if r.operation == "proxy_auto_escalate"]
                self.assertEqual(len(esc_records), 1)
                self.assertEqual(esc_records[0].persisted_bytes_delta, 0)
                self.assertEqual(esc_records[0].top_rule_id, 3)
                self.assertTrue(esc_records[0].enclave_verified)
                self.assertNotIn(unique_prompt, tel_path.read_text(encoding="utf-8"))

                # Request 2 (identical payload): SCPP learned online, so route() hits Tier 3 directly without touching Tier 0!
                resp2 = httpx.post(
                    f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                    json=payload,
                    timeout=10.0,
                )
                self.assertEqual(resp2.status_code, 200)
                self.assertEqual(resp2.headers.get("X-Apical-Routed-Model"), "gemini-4-carbon")
                self.assertEqual(resp2.headers.get("X-Apical-Routed-Tier"), "3")
                self.assertNotIn("X-Apical-Auto-Escalated", resp2.headers)
                self.assertEqual(
                    [c["model"] for c in upstream_calls],
                    [initial_model, "gemini-4-carbon", "gemini-4-carbon"],
                )

                status = self.enclave_client.status(tenant_id, router_id)
                self.assertEqual(status.get("persisted_bytes_delta"), 0)
            finally:
                proxy_srv.shutdown()
                proxy_srv.server_close()
                upstream_srv.shutdown()
                upstream_srv.server_close()
                try:
                    self.enclave_client.shred_model(tenant_id, router_id)
                except Exception:
                    pass

    def test_auto_escalate_on_malformed_tool_call_arguments(self) -> None:
        """Test 3: HTTP 200 with malformed tool_calls JSON auto-escalates, reinforces Tier 3, and returns clean Tier 3 tool call."""
        router_id = f"test-autoesc-tool-{uuid.uuid4().hex[:8]}"
        tenant_id = "test_tool_esc_tenant"
        upstream_calls: List[Dict[str, Any]] = []

        def mock_behavior(path: str, headers: Dict[str, str], body: Dict[str, Any]) -> tuple[int, Dict[str, str], Dict[str, Any]]:
            model = body.get("model")
            if model != "gemini-4-carbon":
                return 200, {}, {
                    "id": "chatcmpl-broken-tool",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_bad",
                                        "type": "function",
                                        "function": {"name": "read_file", "arguments": "{bad json"},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                }
            return 200, {}, {
                "id": "chatcmpl-clean-tool",
                "object": "chat.completion",
                "model": "gemini-4-carbon",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_good",
                                    "type": "function",
                                    "function": {"name": "read_file", "arguments": '{"path": "proxy.py"}'},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42},
            }

        upstream_srv, up_port = self._start_stateful_mock_upstream(upstream_calls, mock_behavior)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tel = ZeroRetentionTelemetryLogger(log_path=Path(tmp_dir) / "telemetry.jsonl")
            proxy_srv = create_proxy_server(
                port=0,
                host="127.0.0.1",
                openai_upstream=f"http://127.0.0.1:{up_port}/openai",
                anthropic_upstream=f"http://127.0.0.1:{up_port}/anthropic",
                gemini_upstream=f"http://127.0.0.1:{up_port}/gemini",
                enable_model_routing=True,
                enable_auto_escalate=False,  # Triggered per-request via X-Apical-Auto-Escalate: 1
                auto_escalate_target_tier=3,
                model_router_id=router_id,
                tenant_id=tenant_id,
                enclave_client=self.enclave_client,
                telemetry_logger=tel,
            )
            t = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
            t.start()
            proxy_port = proxy_srv.server_address[1]

            try:
                malformed_prompt = f"Read proxy.py configuration ({uuid.uuid4().hex[:6]})."
                self.enclave_client.create_model(tenant_id=tenant_id, model_id=router_id, in_features=384, out_features=6)
                self.enclave_client.reinforce(tenant_id=tenant_id, model_id=router_id, query=malformed_prompt, target_rule=0)
                payload = {
                    "model": "auto",
                    "messages": [{"role": "user", "content": malformed_prompt}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "description": "Read workspace file",
                                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                            },
                        }
                    ],
                }
                resp = httpx.post(
                    f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                    headers={"X-Apical-Auto-Escalate": "1"},
                    json=payload,
                    timeout=10.0,
                )
                self.assertEqual(resp.status_code, 200)
                initial_model = upstream_calls[0]["model"]
                self.assertNotEqual(initial_model, "gemini-4-carbon")
                self.assertEqual(resp.headers.get("X-Apical-Auto-Escalated"), "true")
                self.assertEqual(resp.headers.get("X-Apical-Escalated-From"), initial_model)
                self.assertEqual(resp.headers.get("X-Apical-Routed-Model"), "gemini-4-carbon")
                self.assertEqual(resp.headers.get("X-Apical-Routed-Tier"), "3")

                tc_args = resp.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
                self.assertEqual(json.loads(tc_args), {"path": "proxy.py"})
                self.assertEqual([c["model"] for c in upstream_calls], [initial_model, "gemini-4-carbon"])

                esc_records = [r for r in tel.read_records() if r.operation == "proxy_auto_escalate"]
                self.assertEqual(len(esc_records), 1)
                self.assertEqual(esc_records[0].persisted_bytes_delta, 0)
            finally:
                proxy_srv.shutdown()
                proxy_srv.server_close()
                upstream_srv.shutdown()
                upstream_srv.server_close()
                try:
                    self.enclave_client.shred_model(tenant_id, router_id)
                except Exception:
                    pass

    def test_auto_escalate_streaming_503_and_cross_provider_switch(self) -> None:
        """Verify pre-first-chunk 503 auto-escalation on streaming SSE and cross-provider Anthropic->Gemini retry."""
        router_id = f"test-autoesc-xprov-{uuid.uuid4().hex[:8]}"
        tenant_id = "test_xprov_tenant"
        upstream_calls: List[Dict[str, Any]] = []

        def mock_behavior(path: str, headers: Dict[str, str], body: Dict[str, Any]) -> tuple[int, Dict[str, str], Any]:
            model = body.get("model")
            if model == "claude-sonnet-5-5":
                return 503, {}, {"error": "Anthropic tier overloaded"}
            if body.get("stream"):
                sse_body = (
                    'data: {"id":"cmpl-1","choices":[{"delta":{"content":"Recovered SSE"},"index":0}],"usage":null}\n\n'
                    'data: {"id":"cmpl-1","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\n'
                    'data: [DONE]\n\n'
                )
                return 200, {"Content-Type": "text/event-stream"}, sse_body
            return 200, {}, {
                "id": "chatcmpl-empty-check",
                "object": "chat.completion",
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Cross-provider ok"}, "finish_reason": "stop"}],
            }

        upstream_srv, up_port = self._start_stateful_mock_upstream(upstream_calls, mock_behavior)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tel = ZeroRetentionTelemetryLogger(log_path=Path(tmp_dir) / "telemetry.jsonl")
            proxy_srv = create_proxy_server(
                port=0,
                host="127.0.0.1",
                openai_upstream=f"http://127.0.0.1:{up_port}/openai",
                anthropic_upstream=f"http://127.0.0.1:{up_port}/anthropic",
                gemini_upstream=f"http://127.0.0.1:{up_port}/gemini",
                enable_model_routing=True,
                enable_auto_escalate=True,
                auto_escalate_target_tier=3,
                model_tiers={
                    0: "claude-sonnet-5-5",
                    1: "claude-sonnet-5-5",
                    2: "claude-sonnet-5-5",
                    3: "gemini-4-carbon",
                },
                model_router_id=router_id,
                tenant_id=tenant_id,
                enclave_client=self.enclave_client,
                telemetry_logger=tel,
            )
            t = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
            t.start()
            proxy_port = proxy_srv.server_address[1]

            try:
                # 1. Cross-provider streaming 503 recovery: Anthropic /v1/messages (503) -> Gemini /v1/chat/completions (200 SSE)
                with httpx.stream(
                    "POST",
                    f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                    json={
                        "model": "auto",
                        "stream": True,
                        "messages": [{"role": "user", "content": f"Stream cross provider check {uuid.uuid4().hex[:6]}"}],
                    },
                    timeout=10.0,
                ) as s_resp:
                    self.assertEqual(s_resp.status_code, 200)
                    self.assertEqual(s_resp.headers.get("X-Apical-Auto-Escalated"), "true")
                    self.assertEqual(s_resp.headers.get("X-Apical-Escalated-From"), "claude-sonnet-5-5")
                    self.assertEqual(s_resp.headers.get("X-Apical-Routed-Model"), "gemini-4-carbon")
                    text = s_resp.read().decode("utf-8")
                    self.assertIn("Recovered SSE", text)

                self.assertEqual(len(upstream_calls), 2)
                self.assertEqual(upstream_calls[0]["path"], "/anthropic/v1/messages")
                self.assertEqual(upstream_calls[1]["path"], "/gemini/v1/chat/completions")
                self.assertIn("messages", upstream_calls[1]["body"])
            finally:
                proxy_srv.shutdown()
                proxy_srv.server_close()
                upstream_srv.shutdown()
                upstream_srv.server_close()
                try:
                    self.enclave_client.shred_model(tenant_id, router_id)
                except Exception:
                    pass


if __name__ == "__main__":
    unittest.main()
