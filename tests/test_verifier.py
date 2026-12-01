"""Test suite for Offline Zero-Retention Receipt Verifier."""

from __future__ import annotations

import json
import time
import unittest

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from apical.exceptions import FixedByteInvariantError, VerificationError
from apical.verifier import verify_receipt_chain, verify_zero_retention_receipt


class TestReceiptVerifier(unittest.TestCase):
    """Verify cryptographic and zero-retention invariant checks."""

    def setUp(self) -> None:
        self.privkey = Ed25519PrivateKey.generate()
        self.pubkey = self.privkey.public_key()
        self.pubkey_hex = self.pubkey.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        ).hex()

    def _sign_receipt(self, receipt_dict: dict) -> dict:
        signing_dict = {k: v for k, v in receipt_dict.items() if k != "ed25519_signature"}
        canonical_bytes = json.dumps(signing_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
        sig = self.privkey.sign(canonical_bytes)
        signed = dict(receipt_dict)
        signed["ed25519_signature"] = sig.hex()
        return signed

    def test_verify_valid_receipt(self) -> None:
        raw_receipt = {
            "receipt_version": "1.0",
            "receipt_id": "rcpt_valid_001",
            "tenant_id": "tnt_acme",
            "model_id": "model_1",
            "operation": "learn",
            "timestamp_ns": time.time_ns(),
            "input_sha256_digest": "a" * 64,
            "input_buffer_zeroed": True,
            "scrubbed_at_unix_ns": time.time_ns(),
            "persisted_bytes_delta": 0,
            "state_sha256_before": "1" * 64,
            "state_sha256_after": "2" * 64,
            "enclave_pcr0": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "enclave_public_key_hex": self.pubkey_hex,
        }
        signed = self._sign_receipt(raw_receipt)
        self.assertTrue(verify_zero_retention_receipt(signed))
        self.assertTrue(verify_zero_retention_receipt(signed, public_key_hex=self.pubkey_hex))

    def test_verify_rejects_nonzero_persisted_bytes_delta(self) -> None:
        raw_receipt = {
            "receipt_id": "rcpt_invalid_delta",
            "input_buffer_zeroed": True,
            "persisted_bytes_delta": 64,  # Violation!
            "enclave_public_key_hex": self.pubkey_hex,
        }
        signed = self._sign_receipt(raw_receipt)
        with self.assertRaises(FixedByteInvariantError):
            verify_zero_retention_receipt(signed)

    def test_verify_rejects_unzeroed_ram_buffer(self) -> None:
        raw_receipt = {
            "receipt_id": "rcpt_unzeroed",
            "input_buffer_zeroed": False,  # Violation!
            "persisted_bytes_delta": 0,
            "enclave_public_key_hex": self.pubkey_hex,
        }
        signed = self._sign_receipt(raw_receipt)
        with self.assertRaises(VerificationError):
            verify_zero_retention_receipt(signed)

    def test_verify_rejects_tampered_payload(self) -> None:
        raw_receipt = {
            "receipt_id": "rcpt_tampered",
            "operation": "predict",
            "input_buffer_zeroed": True,
            "persisted_bytes_delta": 0,
            "enclave_public_key_hex": self.pubkey_hex,
        }
        signed = self._sign_receipt(raw_receipt)

        # Alter field after signing
        signed["operation"] = "learn"
        with self.assertRaises(VerificationError):
            verify_zero_retention_receipt(signed)

    def test_verify_with_keyring_list(self) -> None:
        raw_receipt = {
            "receipt_id": "rcpt_keyring_001",
            "operation": "route",
            "input_buffer_zeroed": True,
            "persisted_bytes_delta": 0,
            "enclave_public_key_hex": self.pubkey_hex,
        }
        signed = self._sign_receipt(raw_receipt)
        other_key = "00" * 32
        keyring = [other_key, self.pubkey_hex]
        self.assertTrue(verify_zero_retention_receipt(signed, public_key_hex=keyring))

    def test_verify_rejects_key_not_in_keyring(self) -> None:
        raw_receipt = {
            "receipt_id": "rcpt_keyring_untrusted",
            "operation": "route",
            "input_buffer_zeroed": True,
            "persisted_bytes_delta": 0,
            "enclave_public_key_hex": self.pubkey_hex,
        }
        signed = self._sign_receipt(raw_receipt)
        untrusted_keyring = ["11" * 32, "22" * 32]
        with self.assertRaises(VerificationError) as ctx:
            verify_zero_retention_receipt(signed, public_key_hex=untrusted_keyring)
        self.assertIn("not present in the authorized keyring", str(ctx.exception))

    def test_verify_expected_pcr0_pinning(self) -> None:
        pcr0 = "ab" * 48
        raw_receipt = {
            "receipt_version": "1.0",
            "receipt_id": "rcpt_nitro_001",
            "tenant_id": "tnt_acme",
            "model_id": "model_1",
            "operation": "learn",
            "timestamp_ns": time.time_ns(),
            "input_sha256_digest": "a" * 64,
            "input_buffer_zeroed": True,
            "scrubbed_at_unix_ns": time.time_ns(),
            "persisted_bytes_delta": 0,
            "state_sha256_before": "1" * 64,
            "state_sha256_after": "2" * 64,
            "attestation_mode": "aws_nitro_tee",
            "enclave_pcr0": pcr0,
            "enclave_public_key_hex": self.pubkey_hex,
        }
        signed = self._sign_receipt(raw_receipt)
        self.assertTrue(
            verify_zero_retention_receipt(signed, public_key_hex=self.pubkey_hex, expected_pcr0=pcr0)
        )

        # Wrong PCR0 must fail
        with self.assertRaises(VerificationError) as ctx_bad_pcr:
            verify_zero_retention_receipt(signed, public_key_hex=self.pubkey_hex, expected_pcr0="cd" * 48)
        self.assertIn("PCR0 mismatch", str(ctx_bad_pcr.exception))

        # Software-isolated mode must fail when PCR0 pinning is requested
        sw_receipt = dict(raw_receipt)
        sw_receipt["attestation_mode"] = "ed25519_software_isolated"
        sw_signed = self._sign_receipt(sw_receipt)
        with self.assertRaises(VerificationError) as ctx_bad_mode:
            verify_zero_retention_receipt(sw_signed, public_key_hex=self.pubkey_hex, expected_pcr0=pcr0)
        self.assertIn("aws_nitro_tee", str(ctx_bad_mode.exception))


class TestReceiptChainVerifier(unittest.TestCase):
    """Verify hash-chain continuity, tenant/model pinning, and tamper detection."""

    def setUp(self) -> None:
        self.privkey = Ed25519PrivateKey.generate()
        self.pubkey_hex = self.privkey.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        ).hex()

    def _make_receipt(
        self,
        op: str,
        before_hash: str,
        after_hash: str,
        tenant_id: str = "tnt_acme",
        model_id: str = "model_1",
        pcr0: str | None = None,
        privkey: Ed25519PrivateKey | None = None,
    ) -> dict:
        signer = privkey or self.privkey
        pubkey_hex = signer.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        ).hex()
        payload = {
            "receipt_version": "1.0",
            "receipt_id": f"rcpt_{op}_{before_hash[:6]}",
            "tenant_id": tenant_id,
            "model_id": model_id,
            "operation": op,
            "timestamp_ns": time.time_ns(),
            "input_sha256_digest": "f" * 64,
            "input_buffer_zeroed": True,
            "scrubbed_at_unix_ns": time.time_ns(),
            "persisted_bytes_delta": 0,
            "state_sha256_before": before_hash,
            "state_sha256_after": after_hash,
            "attestation_mode": "aws_nitro_tee" if pcr0 else "ed25519_software_isolated",
            "enclave_public_key_hex": pubkey_hex,
        }
        if pcr0 is not None:
            payload["enclave_pcr0"] = pcr0
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        payload["ed25519_signature"] = signer.sign(canonical).hex()
        return payload

    def _valid_lifecycle_chain(self, pcr0: str | None = None) -> list[dict]:
        h0 = "0" * 64
        h1 = "1" * 64
        h2 = "2" * 64
        h3 = "3" * 64
        return [
            self._make_receipt("create", h0, h1, pcr0=pcr0),
            self._make_receipt("learn", h1, h2, pcr0=pcr0),
            self._make_receipt("predict", h2, h2, pcr0=pcr0),
            self._make_receipt("erase_class", h2, h3, pcr0=pcr0),
            self._make_receipt("rollback_snapshot", h3, h2, pcr0=pcr0),
        ]

    def test_verify_valid_lifecycle_chain(self) -> None:
        chain = self._valid_lifecycle_chain()
        summary = verify_receipt_chain(chain, public_key_hex=self.pubkey_hex)
        self.assertTrue(summary["verified"])
        self.assertEqual(summary["chain_length"], 5)
        self.assertEqual(summary["tenant_id"], "tnt_acme")
        self.assertEqual(summary["model_id"], "model_1")
        self.assertEqual(summary["initial_state_sha256"], "0" * 64)
        self.assertEqual(summary["final_state_sha256"], "2" * 64)

    def test_verify_valid_chain_with_pcr0_pinning(self) -> None:
        pcr0 = "de" * 48
        chain = self._valid_lifecycle_chain(pcr0=pcr0)
        summary = verify_receipt_chain(chain, public_key_hex=self.pubkey_hex, expected_pcr0=pcr0)
        self.assertTrue(summary["verified"])
        self.assertEqual(summary["chain_length"], 5)

    def test_rejects_empty_chain(self) -> None:
        with self.assertRaises(VerificationError):
            verify_receipt_chain([], public_key_hex=self.pubkey_hex)

    def test_rejects_broken_hash_link_and_dropped_intermediate(self) -> None:
        chain = self._valid_lifecycle_chain()
        # Drop the 'learn' receipt (index 1: h1 -> h2), leaving create (h0->h1) -> predict (h2->h2)
        dropped = [chain[0], chain[2], chain[3], chain[4]]
        with self.assertRaises(VerificationError) as ctx:
            verify_receipt_chain(dropped, public_key_hex=self.pubkey_hex)
        self.assertIn("0 -> 1", str(ctx.exception))

    def test_rejects_reordered_chain(self) -> None:
        chain = self._valid_lifecycle_chain()
        reordered = [chain[0], chain[3], chain[1], chain[2], chain[4]]
        with self.assertRaises(VerificationError) as ctx:
            verify_receipt_chain(reordered, public_key_hex=self.pubkey_hex)
        self.assertIn("0 -> 1", str(ctx.exception))

    def test_rejects_mismatched_tenant_id(self) -> None:
        h0, h1, h2 = "0" * 64, "1" * 64, "2" * 64
        chain = [
            self._make_receipt("create", h0, h1, tenant_id="tnt_a"),
            self._make_receipt("learn", h1, h2, tenant_id="tnt_b"),
        ]
        with self.assertRaises(VerificationError) as ctx:
            verify_receipt_chain(chain, public_key_hex=self.pubkey_hex)
        self.assertIn("tenant_id mismatch", str(ctx.exception))

    def test_rejects_mismatched_model_id(self) -> None:
        h0, h1, h2 = "0" * 64, "1" * 64, "2" * 64
        chain = [
            self._make_receipt("create", h0, h1, model_id="mdl_a"),
            self._make_receipt("learn", h1, h2, model_id="mdl_b"),
        ]
        with self.assertRaises(VerificationError) as ctx:
            verify_receipt_chain(chain, public_key_hex=self.pubkey_hex)
        self.assertIn("model_id mismatch", str(ctx.exception))

    def test_rejects_untrusted_public_key_in_chain(self) -> None:
        rogue_key = Ed25519PrivateKey.generate()
        h0, h1, h2 = "0" * 64, "1" * 64, "2" * 64
        chain = [
            self._make_receipt("create", h0, h1),
            self._make_receipt("learn", h1, h2, privkey=rogue_key),
        ]
        with self.assertRaises(VerificationError):
            verify_receipt_chain(chain, public_key_hex=self.pubkey_hex)

    def test_rejects_wrong_pcr0_in_chain(self) -> None:
        pcr0 = "aa" * 48
        chain = self._valid_lifecycle_chain(pcr0=pcr0)
        with self.assertRaises(VerificationError):
            verify_receipt_chain(chain, public_key_hex=self.pubkey_hex, expected_pcr0="bb" * 48)


if __name__ == "__main__":
    unittest.main()
