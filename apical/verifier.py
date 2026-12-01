"""Offline Cryptographic Zero-Retention Receipt Verifier.

Allows developers, compliance officers, and automated auditors to verify
the Ed25519 signature and zero-retention storage invariants offline without
making any network calls.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Sequence, Union

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from apical.exceptions import FixedByteInvariantError, VerificationError


def verify_zero_retention_receipt(
    receipt: Dict[str, Any],
    public_key_hex: Optional[Union[str, Sequence[str]]] = None,
    expected_pcr0: Optional[str] = None,
) -> bool:
    """Cryptographically verify an Apical Labs Zero-Retention Receipt.

    Checks:
    1. persisted_bytes_delta == 0 (Pigeonhole proof of zero replay buffer)
    2. input_buffer_zeroed == True (RAM scrubbing proof)
    3. Optional Nitro Enclave PCR0 & attestation_mode pinning
    4. Ed25519 signature over canonical JSON payload

    Args:
        receipt: The receipt dictionary returned by predict/learn/route/reinforce/unlearn.
        public_key_hex: Optional 64-char hex string (or keyring sequence) of the enclave's public key.
                        If omitted, falls back to receipt["enclave_public_key_hex"].
        expected_pcr0: Optional expected AWS Nitro Enclave PCR0 hex measurement. If provided,
                       requires attestation_mode == "aws_nitro_tee" and enclave_pcr0 == expected_pcr0.

    Returns:
        True if the signature and all zero-retention invariants are verified.

    Raises:
        FixedByteInvariantError: If persisted_bytes_delta != 0.
        VerificationError: If the signature is invalid, PCR0 check fails, or receipt is malformed.
    """
    if not isinstance(receipt, dict):
        raise VerificationError(f"Receipt must be a dictionary, got {type(receipt).__name__}")

    # 1. Assert Storage-Level Zero-Retention Invariant
    delta = receipt.get("persisted_bytes_delta")
    if delta is None:
        raise VerificationError("Missing 'persisted_bytes_delta' in receipt")
    if delta != 0:
        raise FixedByteInvariantError(
            f"Zero-Retention Invariant Violated! persisted_bytes_delta is {delta} != 0."
        )

    # 2. Assert RAM Input Buffer Scrubbing Invariant
    if not receipt.get("input_buffer_zeroed", False):
        raise VerificationError("Receipt indicates input buffer was NOT zeroed in RAM")

    # 3. Assert optional AWS Nitro Enclave PCR0 attestation pinning
    if expected_pcr0 is not None:
        if not expected_pcr0:
            raise VerificationError("expected_pcr0 must be a non-empty hex measurement when provided")
        att_mode = receipt.get("attestation_mode")
        if att_mode != "aws_nitro_tee":
            raise VerificationError(
                f"Expected attestation_mode 'aws_nitro_tee' for PCR0 pinning, got {att_mode!r}"
            )
        actual_pcr0 = receipt.get("enclave_pcr0")
        if actual_pcr0 != expected_pcr0:
            raise VerificationError(
                f"Enclave PCR0 mismatch: expected {expected_pcr0!r}, got {actual_pcr0!r}"
            )

    # 4. Extract signature
    sig_hex = receipt.get("ed25519_signature")
    if not sig_hex:
        raise VerificationError("Missing 'ed25519_signature' in receipt")

    try:
        sig_bytes = bytes.fromhex(sig_hex)
    except ValueError as e:
        raise VerificationError(f"Malformed signature hex: {e}") from e

    # 5. Resolve public key
    receipt_key = receipt.get("enclave_public_key_hex")
    if isinstance(public_key_hex, (list, tuple, set)):
        if receipt_key and receipt_key not in public_key_hex:
            raise VerificationError(
                f"Receipt public key '{receipt_key}' is not present in the authorized keyring"
            )
        key_hex = receipt_key or (next(iter(public_key_hex)) if public_key_hex else None)
    else:
        key_hex = public_key_hex or receipt_key

    if not key_hex:
        raise VerificationError("No public key provided or present in receipt")

    try:
        pubkey_bytes = bytes.fromhex(key_hex)
        verifier = Ed25519PublicKey.from_public_bytes(pubkey_bytes)
    except Exception as e:
        raise VerificationError(f"Invalid public key: {e}") from e

    # 6. Canonical JSON reconstruction (keys sorted, no extra whitespace)
    signing_dict = {k: v for k, v in receipt.items() if k != "ed25519_signature"}
    canonical_bytes = json.dumps(signing_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")

    # 7. Verify cryptographic signature
    try:
        verifier.verify(sig_bytes, canonical_bytes)
        return True
    except InvalidSignature as e:
        raise VerificationError("Cryptographic signature verification failed") from e


def verify_receipt_chain(
    receipts: Sequence[Dict[str, Any]],
    public_key_hex: Optional[Union[str, Sequence[str]]] = None,
    expected_pcr0: Optional[str] = None,
) -> Dict[str, Any]:
    """Cryptographically verify an unbroken hash-chained sequence of Zero-Retention Receipts.

    Verifies:
    1. Non-empty receipt sequence.
    2. Every individual receipt passes `verify_zero_retention_receipt` (zero-retention
       invariants, optional PCR0 attestation pinning, and Ed25519 signature).
    3. Uniform `tenant_id` and `model_id` across every receipt in the chain.
    4. Contiguous state hash-chain continuity (`receipts[i]["state_sha256_after"] ==
       receipts[i + 1]["state_sha256_before"]` for all `i` in `0 .. len(receipts) - 2`).

    Args:
        receipts: Ordered sequence of receipt dictionaries from model lifecycle operations.
        public_key_hex: Optional 64-char hex string or keyring sequence of authorized enclave keys.
        expected_pcr0: Optional expected AWS Nitro Enclave PCR0 hex measurement.

    Returns:
        Summary dictionary confirming chain verification and initial/final state SHA-256 digests.

    Raises:
        FixedByteInvariantError: If any receipt reports persisted_bytes_delta != 0.
        VerificationError: If the chain is empty, malformed, fails signature/PCR0 checks,
                           crosses tenants/models, or has a broken state hash link.
    """
    if isinstance(receipts, (str, bytes, dict)) or not isinstance(receipts, Sequence):
        raise VerificationError(
            f"Receipt chain must be a sequence of receipt dicts, got {type(receipts).__name__}"
        )
    if len(receipts) == 0:
        raise VerificationError("Receipt chain must not be empty")

    for idx, rcpt in enumerate(receipts):
        verify_zero_retention_receipt(
            rcpt,
            public_key_hex=public_key_hex,
            expected_pcr0=expected_pcr0,
        )
        if not rcpt.get("state_sha256_before") or not rcpt.get("state_sha256_after"):
            raise VerificationError(
                f"Receipt at index {idx} is missing required 'state_sha256_before'/'state_sha256_after' fields"
            )

    expected_tenant = receipts[0].get("tenant_id")
    expected_model = receipts[0].get("model_id")
    if not expected_tenant or not expected_model:
        raise VerificationError("Receipt at index 0 is missing 'tenant_id' or 'model_id'")

    for idx, rcpt in enumerate(receipts[1:], start=1):
        if rcpt.get("tenant_id") != expected_tenant:
            raise VerificationError(
                f"Chain tenant_id mismatch at index {idx}: expected {expected_tenant!r}, "
                f"got {rcpt.get('tenant_id')!r}"
            )
        if rcpt.get("model_id") != expected_model:
            raise VerificationError(
                f"Chain model_id mismatch at index {idx}: expected {expected_model!r}, "
                f"got {rcpt.get('model_id')!r}"
            )

    for i in range(len(receipts) - 1):
        after_hash = receipts[i]["state_sha256_after"]
        next_before_hash = receipts[i + 1]["state_sha256_before"]
        if after_hash != next_before_hash:
            raise VerificationError(
                f"Broken receipt hash-chain continuity at link {i} -> {i + 1}: "
                f"state_sha256_after ({after_hash}) != next state_sha256_before ({next_before_hash})"
            )

    return {
        "verified": True,
        "chain_length": len(receipts),
        "tenant_id": expected_tenant,
        "model_id": expected_model,
        "initial_state_sha256": receipts[0]["state_sha256_before"],
        "final_state_sha256": receipts[-1]["state_sha256_after"],
    }
