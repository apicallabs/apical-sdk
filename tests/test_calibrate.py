"""Unit and integration tests for Pillar 3 Baseline Seeding & Calibration."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List
import unittest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import httpx

from apical import (
    ApicalClient,
    CalibrationResult,
    DEFAULT_TIER_EXEMPLARS,
    FixedByteInvariantError,
    ModelRouter,
    calibrate_model_router,
)
from apical.calibrate import parse_args


class TestCalibrate(unittest.TestCase):
    """Test suite for apical.calibrate module and calibration workflow."""

    def setUp(self) -> None:
        self.privkey = Ed25519PrivateKey.generate()
        self.pubkey_hex = self.privkey.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        ).hex()
        self.recorded_requests: List[Dict[str, Any]] = []

    def _make_signed_receipt(self, op: str, persisted_bytes_delta: int = 0) -> Dict[str, Any]:
        raw = {
            "receipt_version": "1.0",
            "receipt_id": f"rcpt_{op}_{int(time.time_ns())}",
            "tenant_id": "tnt_test",
            "model_id": "test_router",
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

    def _create_mock_client(self, delta: int = 0) -> ApicalClient:
        def handler(request: httpx.Request) -> httpx.Response:
            url_path = request.url.path
            body = json.loads(request.content.decode("utf-8")) if request.content else {}
            self.recorded_requests.append({"path": url_path, "body": body})

            if url_path == "/api/v1/models":
                receipt = self._make_signed_receipt("create")
                return httpx.Response(201, json={"ok": True, "data": {"status": "created", "receipt": receipt}})

            elif url_path == "/api/v1/reinforce":
                receipt = self._make_signed_receipt("reinforce", persisted_bytes_delta=delta)
                return httpx.Response(200, json={
                    "ok": True,
                    "data": {
                        "status": "updated",
                        "target_class": body.get("target_rule", 0),
                        "confidence": 0.95,
                        "update_count": len(self.recorded_requests),
                        "persisted_bytes_delta": delta,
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

    def test_default_tier_exemplars_diversity_and_depth(self) -> None:
        """Verify canonical anchor exemplars across all 4 tiers (Tiers 0-3)."""
        self.assertIn(0, DEFAULT_TIER_EXEMPLARS)
        self.assertIn(1, DEFAULT_TIER_EXEMPLARS)
        self.assertIn(2, DEFAULT_TIER_EXEMPLARS)
        self.assertIn(3, DEFAULT_TIER_EXEMPLARS)

        for tier in (0, 1, 2, 3):
            exemplars = DEFAULT_TIER_EXEMPLARS[tier]
            self.assertGreaterEqual(len(exemplars), 20, f"Tier {tier} should have at least 20 diverse exemplars")
            for prompt in exemplars:
                self.assertIsInstance(prompt, str)
                self.assertGreater(len(prompt.strip()), 10)

    def test_calibration_result_dto(self) -> None:
        """Test CalibrationResult dataclass properties."""
        res = CalibrationResult(
            router_id="enterprise-model-router",
            exemplars_count=100,
            tiers_calibrated=[0, 1, 2, 3],
            duration_ms=45.2,
            persisted_bytes_delta=0,
            ed25519_signatures_verified=100,
            receipts=[{"status": "updated"}],
        )
        self.assertEqual(res.router_id, "enterprise-model-router")
        self.assertEqual(res.exemplars_count, 100)
        self.assertEqual(res.tiers_calibrated, [0, 1, 2, 3])
        self.assertEqual(res.persisted_bytes_delta, 0)
        self.assertEqual(res.ed25519_signatures_verified, 100)

    def test_calibrate_model_router_execution(self) -> None:
        """Test calibrate_model_router single-pass online realignment."""
        client = self._create_mock_client(delta=0)
        custom_exemplars = {
            0: ["Quick summary of this document.", "Hello there!"],
            1: ["Prove that the square root of 2 is irrational."],
            2: ["Refactor this Go mutex race condition."],
            3: ["Audit this EHR for HIPAA compliance."],
        }

        result = calibrate_model_router(
            client=client,
            router_id="unit-test-router",
            exemplars=custom_exemplars,
            verify_receipts=True,
        )

        self.assertIsInstance(result, CalibrationResult)
        self.assertEqual(result.router_id, "unit-test-router")
        self.assertEqual(result.exemplars_count, 5)
        self.assertEqual(result.tiers_calibrated, [0, 1, 2, 3])
        self.assertEqual(result.persisted_bytes_delta, 0)
        self.assertEqual(result.ed25519_signatures_verified, 5)
        self.assertGreater(result.duration_ms, 0.0)

        # Check recorded HTTP requests
        # First call was /api/v1/models (container pre-allocation)
        self.assertEqual(self.recorded_requests[0]["path"], "/api/v1/models")
        self.assertEqual(self.recorded_requests[0]["body"]["model_id"], "unit-test-router")
        # Remaining 5 calls were /api/v1/reinforce
        reinforce_requests = [r for r in self.recorded_requests if r["path"] == "/api/v1/reinforce"]
        self.assertEqual(len(reinforce_requests), 5)

    def test_model_router_calibrate_defaults_convenience(self) -> None:
        """Test router.calibrate_defaults() method on ModelRouter instance."""
        client = self._create_mock_client(delta=0)
        router = client.arbor.model_router("convenience-router")

        custom_exemplars = {
            0: ["Summarize paragraph."],
            1: ["Evaluate architectural tradeoffs between Paxos and Raft."],
        }
        res = router.calibrate_defaults(exemplars=custom_exemplars)
        self.assertIsInstance(res, CalibrationResult)
        self.assertEqual(res.exemplars_count, 2)
        self.assertEqual(res.persisted_bytes_delta, 0)
        self.assertEqual(res.ed25519_signatures_verified, 2)

    def test_zero_retention_invariant_enforcement(self) -> None:
        """Test that non-zero persisted_bytes_delta raises FixedByteInvariantError."""
        client = self._create_mock_client(delta=128)
        custom_exemplars = {0: ["Test prompt"]}

        with self.assertRaises(FixedByteInvariantError):
            calibrate_model_router(
                client=client,
                router_id="leak-test-router",
                exemplars=custom_exemplars,
            )

    def test_cli_parse_args(self) -> None:
        """Test CLI arguments parsing in apical.calibrate."""
        args = parse_args([
            "--router-id", "custom-router",
            "--tenant-id", "tnt_acme",
            "--tcp-port", "9999",
            "--exemplars-file", "/tmp/custom_exemplars.json",
        ])
        self.assertEqual(args.router_id, "custom-router")
        self.assertEqual(args.tenant_id, "tnt_acme")
        self.assertEqual(args.tcp_port, 9999)
        self.assertEqual(args.embedding_model, "all-MiniLM-L6-v2")
        self.assertEqual(args.exemplars_file, "/tmp/custom_exemplars.json")


if __name__ == "__main__":
    unittest.main()
