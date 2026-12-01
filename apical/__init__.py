"""Apical Labs — Zero-Retention Continual Memory & Embedding Router.

Client SDK providing:
- ApicalClient: Main client connection pool
- Classifier: Continual classification with instant GDPR Art. 17 unlearning
- MemoryRouter: Real-time dynamic embedding routing and reinforcement
- OrthogonalPrivacyProjector: Client-side mathematical input de-identification
- verify_zero_retention_receipt: Offline Ed25519 receipt verification
"""

from __future__ import annotations

from apical.classifier import (
    Classifier,
    LearnResult,
    ModelStatus,
    PredictionResult,
    UnlearnResult,
)
from apical.client import ApicalClient, ArborNamespace, BridgeResult

# Backward-compatible convenience alias
Client = ApicalClient
from apical.exceptions import (
    APIError,
    ApicalError,
    AuthenticationError,
    FixedByteInvariantError,
    ModelNotFoundError,
    ProductNotEntitledError,
    RateLimitError,
    SparseProbeError,
    SweepDetectedError,
    VerificationError,
)
from apical.orthogonal import OrthogonalPrivacyProjector
from apical.router import (
    MemoryRouter,
    ReinforceResult,
    RouteItem,
    RouteResult,
)
from apical.catalog import (
    CANONICAL_TOOL_CATALOG,
    TOOL_CATALOG_BY_ID,
    DynamicToolRegistry,
    ToolDefinition,
    calculate_token_savings,
    get_default_registry,
    get_tool_by_id,
)
from apical.enclave_client import (
    EnclaveConnectionError,
    EnclaveDirectClient,
    EnclaveRPCError,
    EnclaveTransport,
)
from apical.preference import (
    DeveloperPreferenceAdapter,
    PreferenceMatch,
)
from apical.telemetry import (
    DEFAULT_TELEMETRY_LOG,
    TelemetryRecord,
    ZeroRetentionTelemetryLogger,
    get_telemetry_logger,
)
from apical.proxy import (
    ArborProxyHandler,
    create_proxy_server,
)
from apical.verifier import verify_receipt_chain, verify_zero_retention_receipt
from apical.model_router import (
    DEFAULT_MODEL_REGISTRY,
    HYDROGEN_MODEL_SPEC,
    NEON_MODEL_SPEC,
    EscalationReceipt,
    ModelRouteDecision,
    ModelRouter,
    ModelSpec,
)
from apical.calibrate import (
    CalibrationResult,
    DEFAULT_TIER_EXEMPLARS,
    calibrate_model_router,
)


__version__ = "0.6.0"

__all__ = [
    "APIError",
    "ApicalClient",
    "ApicalError",
    "ArborNamespace",
    "AuthenticationError",
    "BridgeResult",
    "CalibrationResult",
    "Classifier",
    "Client",
    "DEFAULT_MODEL_REGISTRY",
    "DEFAULT_TIER_EXEMPLARS",
    "EnclaveConnectionError",
    "EnclaveDirectClient",
    "EnclaveRPCError",
    "EnclaveTransport",
    "EscalationReceipt",
    "FixedByteInvariantError",
    "HYDROGEN_MODEL_SPEC",
    "LearnResult",
    "MemoryRouter",
    "ModelNotFoundError",
    "ModelRouteDecision",
    "ModelRouter",
    "ModelSpec",
    "ModelStatus",
    "NEON_MODEL_SPEC",
    "OrthogonalPrivacyProjector",
    "PredictionResult",
    "ProductNotEntitledError",
    "RateLimitError",
    "ReinforceResult",
    "RouteItem",
    "RouteResult",
    "SparseProbeError",
    "SweepDetectedError",
    "ArborProxyHandler",
    "CANONICAL_TOOL_CATALOG",
    "calculate_token_savings",
    "calibrate_model_router",
    "create_proxy_server",
    "DeveloperPreferenceAdapter",
    "DynamicToolRegistry",
    "get_default_registry",
    "get_telemetry_logger",
    "PreferenceMatch",
    "TelemetryRecord",
    "ToolDefinition",
    "UnlearnResult",
    "VerificationError",
    "verify_receipt_chain",
    "verify_zero_retention_receipt",
    "ZeroRetentionTelemetryLogger",
]

