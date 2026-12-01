<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/apical-labs-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo/apical-labs.svg" />
    <img src="assets/logo/apical-labs-dark.svg" alt="Apical Labs — Apical Arbor (SCPP v1)" width="380" />
  </picture>
</p>

# `apical` — Official Python SDK for Apical Arbor (`v0.6.0`)

[![PyPI version](https://img.shields.io/pypi/v/apical.svg)](https://pypi.org/project/apical/)
[![Python Versions](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://pypi.org/project/apical/)
[![GitHub](https://img.shields.io/badge/GitHub-apicallabs%2Fapical--sdk-blue?logo=github)](https://github.com/apicallabs/apical-sdk)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Official Python thin client for **Apical Labs** (applied research laboratory in **Deep R&D Mode**), providing **Apical Arbor (`SCPP v1`)** — a single-layer zero-retention hyperspherical prototype adapter for continual readout classification, semantic tool and LLM model routing, deterministic GDPR Article 17 machine unlearning, and zero-downtime cross-backbone Procrustes migration (`arbor.bridge`).

* **Homepage:** [apical-labs.com](https://apical-labs.com)
* **Documentation & Specs:** [apical-labs.com/docs](https://apical-labs.com/docs)
* **Developer Console:** [apical-labs.com/console](https://apical-labs.com/console)
* **GitHub Repository:** [github.com/apicallabs/apical-sdk](https://github.com/apicallabs/apical-sdk)

---

## Core Architectural Invariants

- **Strict Zero Data Retention (`persisted_bytes_delta == 0`):** Every online update (`learn`, `reinforce`, `unlearn`, `bridge`) operates in **constant $O(1)$ memory** (`O(CD)` fixed-byte synaptic tensor container). No replay buffers, no historical vectors, and no raw text are ever written to disk, logs, or databases.
- **Sub-Millisecond CPU Plasticity:** Single-pass directional synaptic realignment executes in **`< 0.10 ms`** on standard CPU hardware without backpropagation or GPU fine-tuning queues.
- **Client-Side Keyed Privacy Blindness:** Optionally blind input vectors on your own infrastructure via a deterministic client-held secret key (`OrthogonalPrivacyProjector`) before they ever leave your servers.
- **Offline Cryptographic Attestation (`Ed25519`):** Every API and enclave operation returns a canonical JSON receipt signed by the enclave's `Ed25519` keypair, verifiable offline via `verify_zero_retention_receipt()` and `verify_receipt_chain()`.
- **Deterministic Machine Unlearning (`< 1 ms`):** Purge any class or routing coordinate back to quiescent baseline in a single step to satisfy **GDPR / UK GDPR Article 17** right-to-be-forgotten mandates without retraining.
- **Zero-Downtime Cross-Backbone Migration (`< 20 ms`):** Upgrade foundation embedding encoders (e.g., `MiniLM-384D` $\rightarrow$ `BGE-512D`) via `arbor.bridge` using public anchor pairs with zero stored customer training data.
- **Bare-Metal C99 `Q15` Edge Microkernel (`arbor_edge`):** Standalone ANSI C99 fixed-point readout kernel (`apical_edge.h`) with zero heap allocation, zero `<math.h>` dependency, static SRAM footprint, hardware `read_only` latch, `CRC32` snapshot rollback, and deterministic class erasure.

---

## Installation

```bash
pip install apical
```

**Minimal Dependencies:** `numpy>=1.24.0`, `httpx>=0.25.0`, `cryptography>=41.0.0`.
*Requires **ZERO PyTorch** and **ZERO heavy ML framework dependencies**.*

**CLI Entrypoints Installed Automatically:**
- `apical` — Top-level CLI (`apical proxy`, `apical calibrate`, `apical telemetry`)
- `apical-proxy` — Local HTTP zero-retention schema-pruning and model-routing reverse proxy

---

## Quickstarts: Apical Arbor (`client.arbor`)

### 1. Continual Classifier & Instant Machine Unlearning (`Classifier`)

```python
from apical import ApicalClient

# Initialize client (optionally pass privacy_secret for client-side vector blinding)
client = ApicalClient(
    api_key="apk_live_...",
    privacy_secret="my-customer-held-secret-key",
)

# Provision a fixed-byte model container (384-D input embedding, 10 output classes)
classifier = client.arbor.create_model(
    model_id="support-ticket-triage-v1",
    in_features=384,
    num_classes=10,
)

# Single-pass online plasticity update (zero data retention: persisted_bytes_delta == 0)
embedding = [0.05] * 384
learn_res = classifier.learn(embedding, target_class=2)
print(f"Status: {learn_res.status} | Delta Bytes: {learn_res.persisted_bytes_delta}")

# Sub-millisecond inference
pred = classifier.predict(embedding)
print(f"Predicted Class: {pred.prediction} (Confidence: {pred.confidence:.4f})")

# Instant GDPR Article 17 Machine Unlearning (< 1 ms)
unlearn_res = classifier.unlearn(class_id=2)
print(f"Erased Class 2 | Status: {unlearn_res.status} | Delta Bytes: {unlearn_res.persisted_bytes_delta}")
```

---

### 2. Real-Time Dynamic Memory Router (`MemoryRouter`)

```python
from apical import ApicalClient

client = ApicalClient(api_key="apk_live_...")

# Bind to a 512-D embedding router across 64 destination rules/endpoints
router = client.arbor.memory_router(
    router_id="microservice-gateway",
    embedding_dim=512,
    num_rules=64,
)

# Route incoming query embedding to Top-3 matching rules in < 0.10 ms
query_embedding = [0.12] * 512
route_res = router.route(query_embedding, top_k=3)
for item in route_res.routes:
    print(f"Rule ID: {item.rule_id} | Affinity: {item.affinity:.4f}")

# Reinforce winning destination rule online with zero token retention
router.reinforce(query_embedding, target_rule=5)
```

---

### 3. Semantic Model Tier Router & Escalation (`ModelRouter`)

```python
from apical import ApicalClient
from apical.model_router import ModelSpec

client = ApicalClient(api_key="apk_live_...")

# Initialize ModelRouter with default multi-tier registry (or pass custom Dict[int, ModelSpec])
router = client.arbor.model_router(
    router_id="enterprise-model-router",
    embedding_model="all-MiniLM-L6-v2",
    default_tier=0,
)

# Seed baseline anchors across tiers (< 50 ms total, persisted_bytes_delta == 0)
cal_res = router.calibrate_defaults()
assert cal_res.persisted_bytes_delta == 0

# Route prompt to optimal model tier on CPU
prompt = "Summarize this bug report into two sentences."
decision = router.route_prompt(prompt)
print(f"Model: {decision.model_name} | Tier: {decision.tier} | Latency: {decision.latency_ms:.2f} ms")

# Zero-retention escalation reinforcement upon failure or complex follow-up
escalation_receipt = router.reinforce_escalation(
    prompt="Formally prove that L = {a^n b^n c^n | n >= 0} is not context-free.",
    fallback_tier=3,
)
assert escalation_receipt.persisted_bytes_delta == 0
```

#### Custom Model Registries & `apical-proxy`

```bash
# 1. Seed baseline anchors with optional custom exemplars
python3 -B -m apical.calibrate \
  --router-id my-custom-router \
  --exemplars-file /etc/apical/custom_exemplars.json

# 2. Launch zero-retention HTTP reverse proxy with model routing & coder preferences
python3 -B -m apical.proxy \
  --port 8080 \
  --enable-model-routing \
  --enable-preferences \
  --model-router-id my-custom-router \
  --model-tiers-config /etc/apical/custom_model_tiers.json
```

On every routed request, `apical-proxy` injects transparent routing headers (`X-Apical-Routed-Model`, `X-Apical-Routed-Tier`, `X-Apical-Routing-Latency-Ms`, `X-Apical-Active-Preferences`) and supports closed-loop escalation via `X-Apical-Escalate-Tier: <int>` with `persisted_bytes_delta == 0`.

---

### 4. Zero-Downtime Cross-Backbone Migration (`arbor.bridge`)

```python
# Migrate a trained classifier across embedding revisions using public anchor pairs
migration = client.arbor.bridge(
    model_id="support-ticket-triage-v1",
    public_anchors={
        "source": [[0.05] * 384 for _ in range(32)],
        "target": [[0.08] * 384 for _ in range(32)],
    },
)
print(f"Status: {migration.status} | Alignment: {migration.alignment_score:.4f} | Signature: {migration.signature[:16]}...")
```

---

### 5. Continual 64-Slot Developer Preference Adapter (`DeveloperPreferenceAdapter`)

```python
from apical import DeveloperPreferenceAdapter

adapter = DeveloperPreferenceAdapter(tenant_id="developer", model_id="preferences")

# Classify prompt or code review diff against learned architectural preferences (up to 64 slots)
matches = adapter.classify("Enforce declare(strict_types=1) and immutable DTO boundaries", top_k=2)
for m in matches:
    print(f"[{m.name}] Affinity={m.affinity:.4f} (Boost=+{m.synaptic_boost:.2f}) -> {m.directive}")

# Reinforce an existing preference dimension online with persisted_bytes_delta == 0
adapter.learn_correction("Use constructor injection with cohesive collaborators", preferred_dimension_id=3)
```

---

## Offline `Ed25519` Zero-Retention Receipt Verification

Every operation returns a signed `Ed25519` cryptographic receipt certifying:
1. `persisted_bytes_delta == 0` (proof that zero raw vector or text bytes were appended to storage)
2. `input_buffer_zeroed == True` (transient RAM buffer scrubbed prior to return)
3. Canonical JSON signature verified against the enclave's `Ed25519` public key

```python
from apical import verify_zero_retention_receipt

# Verify receipt completely offline without network calls
is_valid = verify_zero_retention_receipt(learn_res.receipt)
assert is_valid is True
```

---

## Exported SDK Reference

| Symbol | Module | Description |
| :--- | :--- | :--- |
| `ApicalClient` (`Client`) | `apical.client` | Primary HTTP/2 & local Unix-socket client (`.local()`) with `.arbor` namespace |
| `Classifier` | `apical.classifier` | Apical Arbor continual linear readout head (`.predict`, `.learn`, `.unlearn`) |
| `MemoryRouter` | `apical.router` | Apical Arbor embedding router (`.route`, `.reinforce`) |
| `ModelRouter` | `apical.model_router` | High-level semantic LLM model tier router (`.route_prompt`, `.reinforce_escalation`, `.calibrate_defaults`) |
| `ModelSpec` | `apical.model_router` | Specification dataclass for model endpoints and capability tiers |
| `ModelRouteDecision` | `apical.model_router` | Routing decision output dataclass with model name, tier, latency, and receipt |
| `EscalationReceipt` | `apical.model_router` | Ed25519 attestation receipt for zero-retention escalation updates |
| `calibrate_model_router` | `apical.calibrate` | Baseline anchor seeding engine across model tiers |
| `CalibrationResult` | `apical.calibrate` | Summary dataclass for baseline calibration operations |
| `DeveloperPreferenceAdapter` | `apical.preference` | Continual 64-slot developer coding preference adapter (`.classify`, `.learn_correction`, `.register_directive`) |
| `OrthogonalPrivacyProjector` | `apical.orthogonal` | Client-side keyed isometric privacy projector (`.project`) |
| `EnclaveDirectClient` | `apical.enclave_client` | Low-latency Unix domain socket / TCP JSON-RPC client (`.calibrate_unsupervised`, `.set_plasticity_mode`, `.create_snapshot`, `.rollback_snapshot`) |
| `DynamicToolRegistry` | `apical.catalog` | Dynamic tool schema registry and prompt token savings calculator |
| `ZeroRetentionTelemetryLogger` | `apical.telemetry` | Append-only SHA-256 blinded telemetry logger (`.log_operation`, `.compute_summary`, `.wipe`) |
| `ArborProxyHandler` | `apical.proxy` | HTTP reverse proxy handler for schema pruning, model routing, and preference injection |
| `verify_zero_retention_receipt` | `apical.verifier` | Offline `Ed25519` signature and `persisted_bytes_delta == 0` invariant verifier |

---

## License

Apache-2.0. Copyright &copy; 2026 Apical Labs Ltd. All rights reserved.
