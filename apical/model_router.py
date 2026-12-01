"""ModelRouter for Apical Labs — High-level semantic LLM routing and zero-retention escalation."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np

from apical.exceptions import FixedByteInvariantError
from apical.router import MemoryRouter
from apical.verifier import verify_zero_retention_receipt


@dataclass
class ModelSpec:
    """Specification of an LLM endpoint or model tier."""
    name: str
    provider: str
    cost_tier: str = "standard"
    cost_per_m: float = 0.0
    description: str = ""


@dataclass
class ModelRouteDecision:
    """Decision output from a ModelRouter routing pass."""
    model_name: str
    tier: int
    provider: str
    confidence: float
    latency_ms: float
    vector: List[float]
    receipt: Dict[str, Any]


@dataclass
class EscalationReceipt:
    """Cryptographic attestation receipt for a zero-retention escalation update."""
    status: str
    target_tier: int
    persisted_bytes_delta: int
    ed25519_signature: str
    timestamp_ns: int

    @property
    def signature(self) -> str:
        """Alias for ed25519_signature."""
        return self.ed25519_signature


HYDROGEN_MODEL_SPEC = ModelSpec(
    name="gemini-4-hydrogen",
    provider="google",
    cost_tier="workhorse",
    cost_per_m=1.50,
    description="High-speed frontier workhorse tier for agentic coding, tool execution, and multi-step workflows",
)

NEON_MODEL_SPEC = ModelSpec(
    name="gemini-4-neon",
    provider="google",
    cost_tier="orchestrator",
    cost_per_m=3.00,
    description="High-efficiency frontier coding orchestrator and scientific reasoning tier distilled from Carbon",
)


DEFAULT_MODEL_REGISTRY: Dict[int, ModelSpec] = {
    0: ModelSpec(
        name="gemini-3.8-flash",
        provider="google",
        cost_tier="nano",
        cost_per_m=0.50,
        description="High-speed lightweight tier for deterministic tasks and low-complexity queries",
    ),
    1: ModelSpec(
        name="claude-sonnet-5-5",
        provider="anthropic",
        cost_tier="standard",
        cost_per_m=3.00,
        description="Cost-efficient standard tier for general conversational and classification workloads",
    ),
    2: ModelSpec(
        name="gemini-4-argon",
        provider="google",
        cost_tier="advanced",
        cost_per_m=2.00,
        description="High-reasoning advanced tier for code generation, multi-step planning, and synthesis",
    ),
    3: ModelSpec(
        name="gemini-4-carbon",
        provider="google",
        cost_tier="frontier",
        cost_per_m=4.00,
        description="Deep reasoning frontier tier for complex algorithmic proofs and novel problem solving",
    ),
    4: HYDROGEN_MODEL_SPEC,
    5: NEON_MODEL_SPEC,
}



class ModelRouter:
    """High-level semantic LLM ModelRouter backed by Apical MemoryRouter.

    Provides sub-millisecond semantic routing across LLM model tiers with
    zero prompt token retention (GDPR Art. 17 / HIPAA compliant) and
    instant continual escalation reinforcement.
    """

    def __init__(
        self,
        client: Any,
        router_id: str,
        registry: Optional[Dict[int, ModelSpec]] = None,
        embedding_model: Optional[Union[str, Any]] = "all-MiniLM-L6-v2",
        default_tier: int = 0,
    ) -> None:
        self.client = client
        self.router_id = router_id
        self.registry: Dict[int, ModelSpec] = (
            dict(registry) if registry is not None else dict(DEFAULT_MODEL_REGISTRY)
        )
        self.embedding_model = embedding_model
        self.default_tier = default_tier

        # Resolve or instantiate underlying MemoryRouter
        if hasattr(client, "arbor") and hasattr(client.arbor, "memory_router"):
            self._memory_router: MemoryRouter = client.arbor.memory_router(router_id=self.router_id)
        elif hasattr(client, "memory_router"):
            self._memory_router = client.memory_router(router_id=self.router_id)
        else:
            self._memory_router = MemoryRouter(client=client, router_id=self.router_id)

        self._local_embedder: Optional[Any] = None

    def _get_embedder(self) -> Any:
        """Lazily load or return local embedding model."""
        if self._local_embedder is not None:
            return self._local_embedder

        if self.embedding_model is None:
            return None

        # If a model name string is provided, try SentenceTransformer
        if isinstance(self.embedding_model, str):
            try:
                from sentence_transformers import SentenceTransformer
                self._local_embedder = SentenceTransformer(self.embedding_model)
                return self._local_embedder
            except Exception:
                return None

        # If embedding_model is a custom object or callable with encode or __call__
        if callable(self.embedding_model) or hasattr(self.embedding_model, "encode"):
            self._local_embedder = self.embedding_model
            return self._local_embedder

        return None

    def _embed(self, prompt: Union[str, Sequence[float], np.ndarray]) -> List[float]:
        """Convert string or sequence to a normalized float vector."""
        if isinstance(prompt, (list, tuple, np.ndarray)):
            arr = np.asarray(prompt, dtype=np.float32).ravel()
            norm = float(np.linalg.norm(arr))
            if norm > 1e-12:
                arr = arr / norm
            return arr.tolist()

        if isinstance(prompt, str):
            # 1. Try local SentenceTransformer or custom embedder
            embedder = self._get_embedder()
            if embedder is not None:
                vec = None
                if hasattr(embedder, "encode"):
                    try:
                        vec = embedder.encode(prompt, normalize_embeddings=True)
                    except TypeError:
                        vec = embedder.encode(prompt)
                elif callable(embedder):
                    vec = embedder(prompt)

                if vec is not None:
                    arr = np.asarray(vec, dtype=np.float32).ravel()
                    norm = float(np.linalg.norm(arr))
                    if norm > 1e-12:
                        arr = arr / norm
                    return arr.tolist()

            # 2. Try client HTTP embedding endpoint fallback
            if hasattr(self.client, "request"):
                try:
                    payload: Dict[str, Any] = {"input": prompt}
                    if isinstance(self.embedding_model, str):
                        payload["model"] = self.embedding_model
                    resp = self.client.request("POST", "/api/v1/embeddings", payload)
                    data = resp.get("data", resp)
                    raw_vec = None
                    if isinstance(data, list) and len(data) > 0:
                        raw_vec = data[0].get("embedding", data[0])
                    elif isinstance(data, dict):
                        raw_vec = data.get("embedding", data.get("vector"))

                    if raw_vec is not None:
                        arr = np.asarray(raw_vec, dtype=np.float32).ravel()
                        norm = float(np.linalg.norm(arr))
                        if norm > 1e-12:
                            arr = arr / norm
                        return arr.tolist()
                except Exception:
                    pass

            raise ValueError(
                f"Unable to encode prompt string to embedding vector. Local embedder for '{self.embedding_model}' "
                "is unavailable and client HTTP embeddings request failed. Provide a pre-computed vector or install sentence-transformers."
            )

        raise TypeError(f"Unsupported prompt type: {type(prompt)}. Expected str, Sequence[float], or np.ndarray.")

    def create(self, num_tiers: int = 4, in_features: int = 384) -> Dict[str, Any]:
        """Pre-allocate constant-memory container in the enclave."""
        return self._memory_router.create(embedding_dim=in_features, num_rules=num_tiers)

    def route_prompt(
        self,
        prompt: Union[str, Sequence[float], np.ndarray],
        top_k: int = 1,
        verify_receipt: bool = True,
    ) -> ModelRouteDecision:
        """Route prompt embedding to optimal model tier in sub-millisecond CPU time."""
        vector = self._embed(prompt)
        t0 = time.perf_counter()

        route_res = self._memory_router.route(
            embedding=vector,
            top_k=top_k,
            verify_receipt=verify_receipt,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if route_res.top_rule_id is not None:
            tier = int(route_res.top_rule_id)
        elif route_res.routes:
            tier = int(route_res.routes[0].rule_id)
        else:
            tier = self.default_tier

        # Determine confidence
        confidence = 1.0
        for item in route_res.routes:
            if item.rule_id == tier:
                confidence = float(item.affinity)
                break
        else:
            if route_res.routes:
                confidence = float(route_res.routes[0].affinity)

        # Resolve model specification from registry
        if tier in self.registry:
            spec = self.registry[tier]
            model_name = spec.name
            provider = spec.provider
        elif self.default_tier in self.registry:
            spec = self.registry[self.default_tier]
            model_name = spec.name
            provider = spec.provider
        else:
            model_name = f"tier-{tier}"
            provider = "custom"

        return ModelRouteDecision(
            model_name=model_name,
            tier=tier,
            provider=provider,
            confidence=confidence,
            latency_ms=latency_ms,
            vector=vector,
            receipt=route_res.receipt,
        )

    def reinforce_escalation(
        self,
        prompt: Union[str, Sequence[float], np.ndarray],
        fallback_tier: int,
        verify_receipt: bool = True,
    ) -> EscalationReceipt:
        """Reinforce escalation routing pathway under zero retention (persisted_bytes_delta == 0)."""
        vector = self._embed(prompt)

        reinforce_res = self._memory_router.reinforce(
            embedding=vector,
            target_rule=fallback_tier,
            verify_receipt=verify_receipt,
        )

        receipt = reinforce_res.receipt or {}
        if reinforce_res.persisted_bytes_delta != 0:
            raise FixedByteInvariantError(
                f"Zero-retention invariant violated: persisted_bytes_delta={reinforce_res.persisted_bytes_delta}"
            )

        sig = str(receipt.get("ed25519_signature", receipt.get("signature", "")))
        timestamp_ns = int(receipt.get("timestamp_ns", time.time_ns()))

        return EscalationReceipt(
            status=reinforce_res.status,
            target_tier=fallback_tier,
            persisted_bytes_delta=reinforce_res.persisted_bytes_delta,
            ed25519_signature=sig,
            timestamp_ns=timestamp_ns,
        )

    def calibrate_defaults(self, exemplars: Optional[Dict[int, List[str]]] = None) -> Any:
        """Calibrate router with canonical baseline exemplars across tiers 0-3."""
        from apical.calibrate import calibrate_model_router

        return calibrate_model_router(
            client=self,
            router_id=self.router_id,
            embedding_model=self.embedding_model if isinstance(self.embedding_model, str) else "all-MiniLM-L6-v2",
            exemplars=exemplars,
        )
