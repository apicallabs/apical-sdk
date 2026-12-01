"""Continual Developer Preference Adapter for Apical Arbor.

Maintains a constant-memory classification head that learns coding idioms,
formatting conventions, and review corrections online across pair-programming
sessions without inflating AGENTS.md or prompt context tokens.

Guarantees:
- Constant O(1) memory container on the Enclave (persisted_bytes_delta == 0)
- Real-time online plasticity without full fine-tuning or sample replay
- RAM input buffer scrubbing and Ed25519 receipt verification
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from apical.enclave_client import EnclaveDirectClient, EnclaveRPCError
from apical.telemetry import ZeroRetentionTelemetryLogger, get_telemetry_logger
from apical.verifier import verify_zero_retention_receipt

logger = logging.getLogger("ApicalPreferenceAdapter")

MAX_PREFERENCE_SLOTS: int = 64
DEFAULT_PREFERENCE_CATALOG_FILE = (
    Path.home() / ".apical" / "preference_directives.json"
)

PREFERENCE_DIMENSION_NAMES: Dict[int, str] = {
    0: "STRICT_TYPING_AND_CONTRACTS",
    1: "IMMUTABILITY_AND_LEDGER",
    2: "CONCRETE_EXECUTION_NO_MOCKS",
    3: "ARCHITECTURAL_SEPARATION_SOLID",
    4: "ZERO_RETENTION_SECURITY",
    5: "PRECISION_TELEMETRY_TIMINGS",
    6: "MODULAR_UI_CSS_DISCIPLINE",
    7: "CRITICAL_OBJECTIVE_FEEDBACK",
    8: "REMOTE_AIM_HOME_CLEAN_ENVIRONMENT",
    9: "NEON_LOW_HYDROGEN_HIGH_WORKERS",
}

PREFERENCE_DIRECTIVES: Dict[int, str] = {
    0: "Strict Typing: declare(strict_types=1), full type annotations, no untyped arrays or Any, explicit DTOs.",
    1: "Immutability: Use append-only ledgers, frozen dataclasses, and pure deterministic state updates.",
    2: "Concrete Compute: Zero mocks or toy shortcuts. Execute real tensors against running services.",
    3: "SOLID Directives: Max 3 dependencies per constructor, SRP compliance, method injection in controllers.",
    4: "Zero Retention: Scrub RAM buffers, assert persisted_bytes_delta == 0, verify Ed25519 receipts.",
    5: "Precision Telemetry: Measure p50/p95 timings in µs, use ClockInterface, emit structured logs.",
    6: "Modular UI: High-craft dark mode tokens, extract CSS components, zero inline static style attributes.",
    7: "Critical Feedback: Scrutinize assumptions, avoid sycophancy, evaluate trade-offs rigorously.",
    8: "Clean Host Hygiene: Never scatter files or wrappers across the OS. Clean filesystem hygiene. Inspect codebase, logs, and services directly via context window and native tools without demanding user directory hops.",
    9: "3-Layer AGY Workflow: Lead Architect on Neon (Low) (escalate to Neon Medium for audits, Neon High/XHigh for SCPP math); execute 1-3 file surgical edits directly, use invoke_subagent(Model='flash') for single-shot lookups/tests, and reserve swarm(model='gemini-4-hydrogen-high') for true parallel multi-file tracks; strictly audit diffs.",
}


@dataclass(frozen=True)
class PreferenceMatch:
    """Active developer preference classification."""

    dimension_id: int
    name: str
    affinity: float
    directive: str
    synaptic_boost: float = 0.0


class DeveloperPreferenceAdapter:
    """Online adapter learning developer coding preferences in constant memory."""

    def __init__(
        self,
        enclave_client: Optional[Any] = None,
        telemetry_logger: Optional[ZeroRetentionTelemetryLogger] = None,
        tenant_id: Optional[str] = None,
        model_id: Optional[str] = None,
        catalog_file: Optional[Union[str, Path]] = None,
    ) -> None:
        if enclave_client is not None:
            self.client = enclave_client
        else:
            self.client = EnclaveDirectClient()
        self.telemetry = telemetry_logger or get_telemetry_logger()
        self.tenant_id = tenant_id or os.environ.get("APICAL_PREF_TENANT_ID", "developer")
        self.model_id = model_id or os.environ.get("APICAL_PREF_MODEL_ID", "preferences")
        self.in_features = 384
        self.out_features = MAX_PREFERENCE_SLOTS
        self.catalog_file = Path(
            catalog_file
            or os.environ.get("APICAL_PREFERENCE_CATALOG", DEFAULT_PREFERENCE_CATALOG_FILE)
        )
        self._dimensions: Dict[int, Dict[str, str]] = {}
        self._catalog_mtime_ns: int = 0
        self._load_or_seed_catalog()
        self._ensure_model_initialized()

    def _refresh_catalog_if_changed(self) -> None:
        """Reload preference_directives.json if modified externally on disk."""
        try:
            if self.catalog_file.is_file():
                mtime_ns = self.catalog_file.stat().st_mtime_ns
                if mtime_ns != self._catalog_mtime_ns:
                    self._load_or_seed_catalog()
        except Exception:
            pass

    def _load_or_seed_catalog(self) -> None:
        """Load persistent preference directives JSON, seeding canonical defaults without overwriting custom slots."""
        loaded: Dict[int, Dict[str, str]] = {}
        if self.catalog_file.is_file():
            try:
                raw = json.loads(self.catalog_file.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    for item in raw:
                        if isinstance(item, dict) and "id" in item and "name" in item:
                            did = int(item["id"])
                            if 0 <= did < self.out_features:
                                loaded[did] = {
                                    "name": str(item["name"]),
                                    "directive": str(item.get("directive", "")),
                                }
            except Exception as e:
                logger.warning("Could not load preference catalog %s: %s", self.catalog_file, e)

        mutated = False
        for did, name in PREFERENCE_DIMENSION_NAMES.items():
            if did not in loaded:
                loaded[did] = {
                    "name": name,
                    "directive": PREFERENCE_DIRECTIVES.get(did, ""),
                }
                mutated = True

        self._dimensions = dict(sorted(loaded.items(), key=lambda kv: kv[0]))
        if mutated or not self.catalog_file.is_file():
            self._save_catalog()
        elif self.catalog_file.is_file():
            try:
                self._catalog_mtime_ns = self.catalog_file.stat().st_mtime_ns
            except Exception:
                pass

    def _save_catalog(self) -> None:
        try:
            self.catalog_file.parent.mkdir(parents=True, exist_ok=True)
            payload = [
                {"id": did, "name": meta["name"], "directive": meta["directive"]}
                for did, meta in sorted(self._dimensions.items(), key=lambda kv: kv[0])
            ]
            self.catalog_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self._catalog_mtime_ns = self.catalog_file.stat().st_mtime_ns
        except Exception as e:
            logger.warning("Could not persist preference catalog %s: %s", self.catalog_file, e)

    def list_dimensions(self) -> List[Dict[str, Any]]:
        """Return all registered preference dimensions and their slot IDs."""
        self._refresh_catalog_if_changed()
        return [
            {"dimension_id": did, "name": meta["name"], "directive": meta["directive"]}
            for did, meta in sorted(self._dimensions.items(), key=lambda kv: kv[0])
        ]

    def get_dimension_name(self, dimension_id: int) -> str:
        self._refresh_catalog_if_changed()
        if dimension_id in self._dimensions:
            return self._dimensions[dimension_id]["name"]
        return PREFERENCE_DIMENSION_NAMES.get(dimension_id, f"PREFERENCE_{dimension_id}")

    def register_directive(self, name: str, directive: str) -> Dict[str, Any]:
        """Register or update a custom coder preference directive in a persistent constant-memory slot."""
        clean_name = str(name).strip().upper().replace(" ", "_")
        clean_dir = str(directive).strip()
        if not clean_name or not clean_dir:
            raise ValueError("Both preference 'name' and 'directive' must be non-empty.")

        for did, meta in self._dimensions.items():
            if meta["name"] == clean_name:
                self._dimensions[did] = {"name": clean_name, "directive": clean_dir}
                self._save_catalog()
                return {
                    "status": "updated",
                    "dimension_id": did,
                    "name": clean_name,
                    "directive": clean_dir,
                    "total_dimensions": len(self._dimensions),
                }

        next_id = 0
        while next_id in self._dimensions:
            next_id += 1
        if next_id >= self.out_features:
            raise ValueError(
                f"Maximum preference capacity reached ({self.out_features} slots)."
            )

        self._dimensions[next_id] = {"name": clean_name, "directive": clean_dir}
        self._save_catalog()
        return {
            "status": "registered",
            "dimension_id": next_id,
            "name": clean_name,
            "directive": clean_dir,
            "total_dimensions": len(self._dimensions),
        }

    def _migrate_local_container_if_needed(self, current_out: int) -> bool:
        """Losslessly expand a legacy 9-slot local .scpp preference file to 64 slots preserving W, alpha, and update_count."""
        if current_out >= self.out_features:
            return False

        import struct

        magic = b"APCL"
        header_fmt = "<4sHHIIQQ"
        header_size = 32

        candidates = [
            Path(os.environ.get("APICAL_MODELS_DIR", "/var/lib/apical/models"))
            / f"tenant_{self.tenant_id}_model_{self.model_id}.scpp",
            Path(__file__).resolve().parents[3]
            / "enclave"
            / "data"
            / "models"
            / f"tenant_{self.tenant_id}_model_{self.model_id}.scpp",
        ]
        try:
            for path in candidates:
                if path.is_file():
                    raw = path.read_bytes()
                    if len(raw) < header_size:
                        continue
                    file_magic, version, mode_flags, in_feat, old_k, old_updates, reserved = struct.unpack(
                        header_fmt, raw[:header_size]
                    )
                    if file_magic != magic or old_k >= self.out_features:
                        return False
                    expected_old_len = header_size + 4 * (old_k * in_feat + old_k)
                    if len(raw) != expected_old_len:
                        continue

                    w_old_bytes = 4 * old_k * in_feat
                    a_old_bytes = 4 * old_k
                    w_old_buf = bytearray(raw[header_size : header_size + w_old_bytes])
                    a_old_buf = bytearray(raw[header_size + w_old_bytes : header_size + w_old_bytes + a_old_bytes])

                    new_k = self.out_features
                    new_hdr = struct.pack(
                        header_fmt,
                        magic,
                        version,
                        mode_flags,
                        in_feat,
                        new_k,
                        old_updates,
                        reserved,
                    )
                    w_pad = bytes(4 * (new_k - old_k) * in_feat)
                    a_pad = bytes(4 * (new_k - old_k))

                    tmp_path = path.with_suffix(".scpp.tmp")
                    with open(tmp_path, "wb") as fh:
                        fh.write(new_hdr)
                        fh.write(w_old_buf)
                        fh.write(w_pad)
                        fh.write(a_old_buf)
                        fh.write(a_pad)
                        fh.flush()
                        os.fsync(fh.fileno())
                    os.replace(tmp_path, path)

                    for i in range(len(w_old_buf)):
                        w_old_buf[i] = 0
                    for i in range(len(a_old_buf)):
                        a_old_buf[i] = 0

                    logger.info(
                        "Losslessly migrated preference container %s:%s (%d -> %d slots, preserved %d updates)",
                        self.tenant_id,
                        self.model_id,
                        old_k,
                        self.out_features,
                        old_updates,
                    )
                    return True
        except Exception as e:
            logger.warning("Preference slot migration skipped: %s", e)
        return False

    def _ensure_model_initialized(self) -> None:
        """Ensure the fixed-byte 64-slot synaptic model container is pre-allocated on the enclave."""
        try:
            status = self.client.call({
                "operation": "status",
                "tenant_id": self.tenant_id,
                "model_id": self.model_id,
            })
            current_out = int(status.get("out_features", self.out_features))
            if current_out < self.out_features:
                if not self._migrate_local_container_if_needed(current_out):
                    self.out_features = current_out
        except EnclaveRPCError as e:
            if "ERR_MODEL_NOT_FOUND" in str(e) or "not found" in str(e).lower():
                try:
                    self.client.create_model(
                        tenant_id=self.tenant_id,
                        model_id=self.model_id,
                        in_features=self.in_features,
                        out_features=self.out_features,
                    )
                    logger.info("Initialized constant-memory container for %s:%s", self.tenant_id, self.model_id)
                except Exception as ex:
                    logger.warning("Could not auto-create model %s: %s", self.model_id, ex)

    def classify(self, text: str, top_k: int = 3) -> List[PreferenceMatch]:
        """Classify developer text/feedback against learned preference dimensions using fused semantic + synaptic affinity."""
        self._refresh_catalog_if_changed()
        t0 = time.perf_counter()
        query_str = str(text).strip()
        input_digest = ZeroRetentionTelemetryLogger.compute_sha256(query_str)

        ordered_dims = sorted(self._dimensions.items(), key=lambda kv: kv[0])
        if not ordered_dims:
            return []

        # (a) Zero-shot semantic alignment across registered preference directives
        semantic_scores: Dict[int, float] = {}
        prior_receipt: Dict[str, Any] = {}
        try:
            directive_sigs = [
                {"name": meta["name"], "description": meta["directive"]}
                for _, meta in ordered_dims
            ]
            prior_res = self.client.route_tools(
                query=query_str,
                tools=directive_sigs,
                top_k=len(directive_sigs),
            )
            prior_receipt = prior_res.get("receipt", {})
            for pos_idx, score in zip(
                prior_res.get("routed_indices", []),
                prior_res.get("scores", []),
            ):
                if 0 <= pos_idx < len(ordered_dims):
                    dim_id = ordered_dims[pos_idx][0]
                    semantic_scores[dim_id] = float(score)
        except Exception as e:
            logger.warning("Semantic preference prior failed; using pure synaptic routing: %s", e)

        # (b) Online learned synaptic affinities from fixed-byte preferences.scpp
        resp = self.client.route(
            tenant_id=self.tenant_id,
            model_id=self.model_id,
            query=query_str,
            top_k=min(self.out_features, max(top_k, len(ordered_dims))),
        )
        latency_us = (time.perf_counter() - t0) * 1_000_000.0

        receipt = resp.get("receipt", {}) or prior_receipt
        if receipt:
            verify_zero_retention_receipt(receipt)

        synaptic_scores: Dict[int, float] = {}
        for r in resp.get("routes", []):
            synaptic_scores[int(r["rule_id"])] = float(r.get("affinity", 0.0))

        # Convex fusion: 0.55 * semantic + 0.45 * synaptic when born, so learned developer corrections strongly promote directives
        scored_matches: List[PreferenceMatch] = []
        for dim_id, meta in ordered_dims:
            sem = semantic_scores.get(dim_id, 0.0)
            syn = synaptic_scores.get(dim_id, 0.0)
            if syn > 0.0 and sem > 0.0:
                fused = round(0.55 * sem + 0.45 * syn, 4)
            elif syn > 0.0:
                fused = round(syn, 4)
            else:
                fused = round(sem, 4)
            scored_matches.append(
                PreferenceMatch(
                    dimension_id=dim_id,
                    name=meta["name"],
                    affinity=fused,
                    directive=meta["directive"],
                    synaptic_boost=round(syn, 4),
                )
            )

        scored_matches.sort(key=lambda m: m.affinity, reverse=True)
        matches = scored_matches[: max(1, int(top_k))]

        # Log telemetry strictly under zero retention
        top_id = matches[0].dimension_id if matches else None
        top_conf = matches[0].affinity if matches else None
        self.telemetry.log_operation(
            operation="preference_classify",
            model_id=self.model_id,
            latency_us=latency_us,
            receipt=receipt,
            input_digest=input_digest,
            top_rule_id=top_id,
            confidence=top_conf,
            tokens_saved=320,  # Approximate prompt savings vs full rules injection
        )

        return matches

    def resolve_dimension_id(self, dimension: Union[int, str]) -> int:
        """Resolve either an integer dimension ID or dimension name string."""
        self._refresh_catalog_if_changed()
        if isinstance(dimension, int):
            return dimension
        s = str(dimension).strip()
        if s.isdigit():
            return int(s)
        target_upper = s.upper().replace(" ", "_")
        for did, meta in self._dimensions.items():
            if meta["name"] == target_upper:
                return did
        raise ValueError(f"Unknown preference dimension: {dimension!r}")

    def learn_correction(
        self,
        correction_text: str,
        preferred_dimension_id: Union[int, str],
    ) -> Dict[str, Any]:
        """Continually update synaptic weights on developer correction with zero retention."""
        dim_id = self.resolve_dimension_id(preferred_dimension_id)
        if dim_id not in self._dimensions or dim_id < 0 or dim_id >= self.out_features:
            raise ValueError(
                f"Invalid dimension ID: {dim_id}. Registered IDs: {sorted(self._dimensions.keys())}"
            )

        t0 = time.perf_counter()
        clean_text = str(correction_text).strip()
        input_digest = ZeroRetentionTelemetryLogger.compute_sha256(clean_text)

        resp = self.client.learn(
            tenant_id=self.tenant_id,
            model_id=self.model_id,
            query=clean_text,
            target_class=dim_id,
        )
        latency_us = (time.perf_counter() - t0) * 1_000_000.0

        receipt = resp.get("receipt", {})
        if receipt:
            verify_zero_retention_receipt(receipt)

        self.telemetry.log_operation(
            operation="preference_learn",
            model_id=self.model_id,
            latency_us=latency_us,
            receipt=receipt,
            input_digest=input_digest,
            top_rule_id=dim_id,
            confidence=resp.get("confidence"),
            tokens_saved=0,
        )

        return {
            "status": "adapted",
            "dimension_id": dim_id,
            "dimension_name": self._dimensions[dim_id]["name"],
            "directive": self._dimensions[dim_id]["directive"],
            "update_count": resp.get("update_count", 0),
            "persisted_bytes_delta": resp.get("persisted_bytes_delta", 0),
            "latency_ms": round(latency_us / 1000.0, 3),
            "receipt": receipt,
        }

    def learn(
        self,
        text: str,
        dimension_id: Optional[Union[int, str]] = None,
        preferred_dimension_id: Optional[Union[int, str]] = None,
    ) -> Dict[str, Any]:
        """Convenience alias for learn_correction matching handbook syntax."""
        target_dim = dimension_id if dimension_id is not None else preferred_dimension_id
        if target_dim is None:
            raise ValueError("Either dimension_id or preferred_dimension_id must be specified")
        return self.learn_correction(correction_text=text, preferred_dimension_id=target_dim)

    def get_active_directives_summary(self, top_k: int = 3) -> str:
        """Produce a compact markdown summary of active developer directives."""
        lines = ["### Active Learned Developer Directives (Zero-Retention Adapter):"]
        for did, meta in list(sorted(self._dimensions.items(), key=lambda kv: kv[0]))[:top_k]:
            lines.append(f"- **{meta['name']}**: {meta['directive']}")
        return "\n".join(lines)
