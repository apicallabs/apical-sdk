"""Unit tests for Apical ModelRouter and related DTOs."""

from __future__ import annotations

import json
import time
import unittest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import httpx
import numpy as np

from apical import (
    ApicalClient,
    EscalationReceipt,
    FixedByteInvariantError,
    ModelRouteDecision,
    ModelRouter,
    ModelSpec,
    VerificationError,
)
from apical.model_router import DEFAULT_MODEL_REGISTRY


class TestModelRouterDTOs(unittest.TestCase):
    """Test strongly typed DTOs and dataclasses."""

    def test_model_spec_defaults_and_custom(self) -> None:
        spec = ModelSpec(name="test-model", provider="test-provider")
        self.assertEqual(spec.name, "test-model")
        self.assertEqual(spec.provider, "test-provider")
        self.assertEqual(spec.cost_tier, "standard")
        self.assertEqual(spec.cost_per_m, 0.0)
        self.assertEqual(spec.description, "")

        custom = ModelSpec(
            name="claude-3-5-sonnet",
            provider="anthropic",
            cost_tier="advanced",
            cost_per_m=3.0,
            description="Reasoning model",
        )
        self.assertEqual(custom.cost_tier, "advanced")
        self.assertEqual(custom.cost_per_m, 3.0)
        self.assertEqual(custom.description, "Reasoning model")

    def test_model_route_decision(self) -> None:
        decision = ModelRouteDecision(
            model_name="gpt-4o-mini",
            tier=1,
            provider="openai",
            confidence=0.92,
            latency_ms=0.08,
            vector=[0.1, 0.2, 0.3],
            receipt={"receipt_id": "rcpt_123"},
        )
        self.assertEqual(decision.model_name, "gpt-4o-mini")
        self.assertEqual(decision.tier, 1)
        self.assertEqual(decision.provider, "openai")
        self.assertAlmostEqual(decision.confidence, 0.92)
        self.assertAlmostEqual(decision.latency_ms, 0.08)
        self.assertEqual(decision.vector, [0.1, 0.2, 0.3])
        self.assertEqual(decision.receipt["receipt_id"], "rcpt_123")

    def test_escalation_receipt(self) -> None:
        receipt = EscalationReceipt(
            status="updated",
            target_tier=2,
            persisted_bytes_delta=0,
            ed25519_signature="deadbeef" * 8,
            timestamp_ns=1700000000000000,
        )
        self.assertEqual(receipt.status, "updated")
        self.assertEqual(receipt.target_tier, 2)
        self.assertEqual(receipt.persisted_bytes_delta, 0)
        self.assertEqual(receipt.ed25519_signature, "deadbeef" * 8)
        self.assertEqual(receipt.signature, "deadbeef" * 8)
        self.assertEqual(receipt.timestamp_ns, 1700000000000000)


class TestModelRouterLifecycle(unittest.TestCase):
    """Test full ModelRouter lifecycle: create, route_prompt, reinforce_escalation."""

    def setUp(self) -> None:
        self.privkey = Ed25519PrivateKey.generate()
        self.pubkey_hex = self.privkey.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        ).hex()
        self.recorded_requests: list[dict] = []

    def _make_signed_receipt(self, op: str, persisted_bytes_delta: int = 0) -> dict:
        raw = {
            "receipt_version": "1.0",
            "receipt_id": f"rcpt_{op}_{int(time.time_ns())}",
            "tenant_id": "tnt_test",
            "model_id": "router_test",
            "operation": op,
            "timestamp_ns": time.time_ns(),
            "input_sha256_digest": "0" * 64,
            "input_buffer_zeroed": True,
            "scrubbed_at_unix_ns": time.time_ns(),
            "persisted_bytes_delta": persisted_bytes_delta,
            "state_sha256_before": "a" * 64,
            "state_sha256_after": "b" * 64,
            "enclave_pcr0": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "enclave_public_key_hex": self.pubkey_hex,
        }
        canonical_bytes = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode("utf-8")
        sig = self.privkey.sign(canonical_bytes)
        raw["ed25519_signature"] = sig.hex()
        return raw

    def _create_mock_client(self, persisted_bytes_delta: int = 0) -> ApicalClient:
        def handler(request: httpx.Request) -> httpx.Response:
            url_path = request.url.path
            body = json.loads(request.content.decode("utf-8")) if request.content else {}
            self.recorded_requests.append({"path": url_path, "body": body})

            if url_path == "/api/v1/models":
                receipt = self._make_signed_receipt("create")
                return httpx.Response(201, json={"ok": True, "data": {"status": "created", "receipt": receipt}})

            elif url_path == "/api/v1/route":
                receipt = self._make_signed_receipt("route")
                return httpx.Response(200, json={
                    "ok": True,
                    "data": {
                        "routes": [
                            {"rule_id": 2, "affinity": 0.94},
                            {"rule_id": 1, "affinity": 0.31},
                        ],
                        "top_rule_id": 2,
                        "receipt": receipt,
                    },
                })

            elif url_path == "/api/v1/reinforce":
                receipt = self._make_signed_receipt("reinforce", persisted_bytes_delta=persisted_bytes_delta)
                return httpx.Response(200, json={
                    "ok": True,
                    "data": {
                        "status": "updated",
                        "target_class": body.get("target_rule", 2),
                        "confidence": 0.96,
                        "update_count": 4,
                        "persisted_bytes_delta": persisted_bytes_delta,
                        "receipt": receipt,
                    },
                })

            elif url_path == "/api/v1/embeddings":
                return httpx.Response(200, json={
                    "ok": True,
                    "data": [{"embedding": [0.05] * 384}],
                })

            return httpx.Response(404, json={"ok": False, "error": f"Path not found: {url_path}"})

        transport = httpx.MockTransport(handler)
        return ApicalClient(api_key="apk_test_123", transport=transport)

    def test_model_router_create(self) -> None:
        client = self._create_mock_client()
        router = client.arbor.model_router("llm_gateway")
        res = router.create(num_tiers=4, in_features=384)

        self.assertEqual(res["status"], "created")
        self.assertEqual(len(self.recorded_requests), 1)
        self.assertEqual(self.recorded_requests[0]["path"], "/api/v1/models")
        self.assertEqual(self.recorded_requests[0]["body"]["model_id"], "llm_gateway")
        self.assertEqual(self.recorded_requests[0]["body"]["in_features"], 384)
        self.assertEqual(self.recorded_requests[0]["body"]["out_features"], 4)

    def test_route_prompt_with_vector(self) -> None:
        client = self._create_mock_client()
        router = client.arbor.model_router("llm_gateway")

        dummy_vector = [0.1] * 384
        decision = router.route_prompt(dummy_vector)

        self.assertIsInstance(decision, ModelRouteDecision)
        self.assertEqual(decision.tier, 2)
        # Tier 2 in default registry is gemini-4-argon
        self.assertEqual(decision.model_name, "gemini-4-argon")
        self.assertEqual(decision.provider, "google")
        self.assertAlmostEqual(decision.confidence, 0.94)
        self.assertGreater(decision.latency_ms, 0.0)
        self.assertEqual(len(decision.vector), 384)
        # Vector should be normalized
        norm = np.linalg.norm(decision.vector)
        self.assertAlmostEqual(float(norm), 1.0, places=4)
        self.assertIn("ed25519_signature", decision.receipt)

    def test_route_prompt_with_numpy_array(self) -> None:
        client = self._create_mock_client()
        router = client.arbor.model_router("llm_gateway")

        arr = np.ones(384, dtype=np.float32)
        decision = router.route_prompt(arr)
        self.assertEqual(decision.tier, 2)
        self.assertEqual(decision.model_name, "gemini-4-argon")

    def test_route_prompt_with_custom_registry(self) -> None:
        custom_registry = {
            0: ModelSpec(name="local-llama", provider="ollama", cost_tier="free"),
            2: ModelSpec(name="deepseek-r1", provider="deepseek", cost_tier="standard"),
        }
        client = self._create_mock_client()
        router = client.model_router("custom_gw", registry=custom_registry)

        decision = router.route_prompt([0.5] * 384)
        self.assertEqual(decision.tier, 2)
        self.assertEqual(decision.model_name, "deepseek-r1")
        self.assertEqual(decision.provider, "deepseek")

    def test_route_prompt_with_fallback_registry(self) -> None:
        # Registry has only tier 0, but route returns tier 2
        partial_registry = {
            0: ModelSpec(name="fallback-model", provider="local", cost_tier="free"),
        }
        client = self._create_mock_client()
        router = client.arbor.model_router("fallback_gw", registry=partial_registry, default_tier=0)

        decision = router.route_prompt([0.1] * 384)
        # Tier is still 2, but resolves to fallback default tier model
        self.assertEqual(decision.tier, 2)
        self.assertEqual(decision.model_name, "fallback-model")
        self.assertEqual(decision.provider, "local")

    def test_route_prompt_with_text_using_sentence_transformers(self) -> None:
        client = self._create_mock_client()
        router = client.arbor.model_router("llm_gateway", embedding_model="all-MiniLM-L6-v2")

        # Route actual string prompt
        decision = router.route_prompt("Solve the Riemann Hypothesis using differential geometry")
        self.assertEqual(decision.tier, 2)
        self.assertEqual(decision.model_name, "gemini-4-argon")
        self.assertEqual(len(decision.vector), 384)
        norm = np.linalg.norm(decision.vector)
        self.assertAlmostEqual(float(norm), 1.0, places=4)

    def test_route_prompt_with_custom_callable_embedder(self) -> None:
        def custom_embedder(text: str) -> list[float]:
            return [0.42] * 384

        client = self._create_mock_client()
        router = client.arbor.model_router("llm_gateway", embedding_model=custom_embedder)

        decision = router.route_prompt("Summarize this document")
        self.assertEqual(decision.tier, 2)
        self.assertEqual(len(decision.vector), 384)

    def test_route_prompt_with_client_http_fallback(self) -> None:
        client = self._create_mock_client()
        # Set invalid model name so SentenceTransformer fails and falls back to client HTTP embeddings
        router = client.arbor.model_router("llm_gateway", embedding_model="non_existent_local_model_xyz")

        decision = router.route_prompt("Translate to French")
        self.assertEqual(decision.tier, 2)
        self.assertEqual(len(decision.vector), 384)
        # Ensure /api/v1/embeddings was called
        paths = [r["path"] for r in self.recorded_requests]
        self.assertIn("/api/v1/embeddings", paths)

    def test_reinforce_escalation_success(self) -> None:
        client = self._create_mock_client(persisted_bytes_delta=0)
        router = client.arbor.model_router("llm_gateway")

        receipt = router.reinforce_escalation("Complex reasoning query", fallback_tier=3)
        self.assertIsInstance(receipt, EscalationReceipt)
        self.assertEqual(receipt.status, "updated")
        self.assertEqual(receipt.target_tier, 3)
        self.assertEqual(receipt.persisted_bytes_delta, 0)
        self.assertTrue(len(receipt.ed25519_signature) > 0)
        self.assertGreater(receipt.timestamp_ns, 0)

        # Check request sent to server
        reinforce_req = [r for r in self.recorded_requests if r["path"] == "/api/v1/reinforce"]
        self.assertEqual(len(reinforce_req), 1)
        self.assertEqual(reinforce_req[0]["body"]["target_rule"], 3)
        self.assertEqual(len(reinforce_req[0]["body"]["vector"]), 384)

    def test_reinforce_escalation_invariant_violation(self) -> None:
        # If server returns persisted_bytes_delta != 0, raise FixedByteInvariantError
        client = self._create_mock_client(persisted_bytes_delta=1024)
        router = client.arbor.model_router("llm_gateway")

        with self.assertRaises(FixedByteInvariantError):
            router.reinforce_escalation([0.1] * 384, fallback_tier=2)

    def test_tampered_receipt_verification(self) -> None:
        # If receipt signature is tampered with, route_prompt should raise VerificationError
        def handler(request: httpx.Request) -> httpx.Response:
            receipt = self._make_signed_receipt("route")
            receipt["ed25519_signature"] = "0" * 128  # tampered signature
            return httpx.Response(200, json={
                "ok": True,
                "data": {
                    "routes": [{"rule_id": 0, "affinity": 0.99}],
                    "top_rule_id": 0,
                    "receipt": receipt,
                },
            })

        transport = httpx.MockTransport(handler)
        client = ApicalClient(api_key="apk_test_123", transport=transport)
        router = client.arbor.model_router("llm_gateway")

        with self.assertRaises(VerificationError):
            router.route_prompt([0.1] * 384, verify_receipt=True)

    def test_gemini_4_hydrogen_routing_and_spec(self) -> None:
        """Verify gemini-4-hydrogen spec in DEFAULT_MODEL_REGISTRY and routing resolution."""
        spec = DEFAULT_MODEL_REGISTRY[4]
        self.assertEqual(spec.name, "gemini-4-hydrogen")
        self.assertEqual(spec.provider, "google")
        self.assertEqual(spec.cost_tier, "workhorse")
        self.assertEqual(spec.cost_per_m, 1.50)
        self.assertIn("workhorse", spec.description.lower())

        # Verify routing to tier 4 resolves to gemini-4-hydrogen
        def handler(request: httpx.Request) -> httpx.Response:
            receipt = self._make_signed_receipt("route")
            return httpx.Response(200, json={
                "ok": True,
                "data": {
                    "routes": [
                        {"rule_id": 4, "affinity": 0.98},
                        {"rule_id": 0, "affinity": 0.12},
                    ],
                    "top_rule_id": 4,
                    "receipt": receipt,
                },
            })

        transport = httpx.MockTransport(handler)
        client = ApicalClient(api_key="apk_test_123", transport=transport)
        router = client.arbor.model_router("llm_gateway")

        decision = router.route_prompt([0.2] * 384)
        self.assertEqual(decision.tier, 4)
        self.assertEqual(decision.model_name, "gemini-4-hydrogen")
        self.assertEqual(decision.provider, "google")
        self.assertAlmostEqual(decision.confidence, 0.98)

    def test_gemini_4_neon_routing_and_spec(self) -> None:
        """Verify gemini-4-neon spec in DEFAULT_MODEL_REGISTRY and Tier 5 routing resolution."""
        spec = DEFAULT_MODEL_REGISTRY[5]
        self.assertEqual(spec.name, "gemini-4-neon")
        self.assertEqual(spec.provider, "google")
        self.assertEqual(spec.cost_tier, "orchestrator")
        self.assertEqual(spec.cost_per_m, 3.00)
        self.assertIn("orchestrator", spec.description.lower())

        def handler(request: httpx.Request) -> httpx.Response:
            receipt = self._make_signed_receipt("route")
            return httpx.Response(200, json={
                "ok": True,
                "data": {
                    "routes": [
                        {"rule_id": 5, "affinity": 0.96},
                        {"rule_id": 4, "affinity": 0.31},
                    ],
                    "top_rule_id": 5,
                    "receipt": receipt,
                },
            })

        transport = httpx.MockTransport(handler)
        client = ApicalClient(api_key="apk_test_123", transport=transport)
        router = client.arbor.model_router("llm_gateway")

        decision = router.route_prompt([0.3] * 384)
        self.assertEqual(decision.tier, 5)
        self.assertEqual(decision.model_name, "gemini-4-neon")
        self.assertEqual(decision.provider, "google")
        self.assertAlmostEqual(decision.confidence, 0.96)


if __name__ == "__main__":
    unittest.main()
