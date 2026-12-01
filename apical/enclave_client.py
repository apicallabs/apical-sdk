"""High-Performance Line-Delimited JSON-RPC Client for Apical Enclave.

Provides direct local transport to the air-gapped Apical Enclave worker via:
1. Primary UNIX Domain Socket (/run/apical-enclave/enclave.sock)
2. Fallback UNIX Domain Socket (/tmp/apical-enclave.sock)
3. TCP Loopback (127.0.0.1:8765) to bypass systemd PrivateTmp isolation

Air-Gapped Invariants:
- Zero external HTTP/network egress
- Constant O(1) memory verification (persisted_bytes_delta == 0)
- Ed25519 cryptographic receipt attestation
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import socket
import time
from typing import Any, Dict, List, Optional, Sequence, Union

logger = logging.getLogger("ApicalEnclaveClient")

DEFAULT_PRIMARY_SOCKET = "/run/apical-enclave/enclave.sock"
DEFAULT_FALLBACK_SOCKET = "/tmp/apical-enclave.sock"
DEFAULT_TCP_HOST = "127.0.0.1"
DEFAULT_TCP_PORT = 8765
DEFAULT_TIMEOUT_SECONDS = 30.0


class EnclaveConnectionError(Exception):
    """Raised when connection to the air-gapped enclave fails across all transports."""


class EnclaveRPCError(Exception):
    """Raised when the enclave returns an error response."""

    def __init__(self, message: str, code: str = "ERR_ENCLAVE_RPC", details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.details = details or {}


class EnclaveDirectClient:
    """Direct, synchronous socket RPC client connecting to the running Apical Enclave."""

    def __init__(
        self,
        socket_path: Optional[str] = None,
        tcp_port: int = DEFAULT_TCP_PORT,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.socket_path = socket_path or os.environ.get("APICAL_ENCLAVE_SOCK", DEFAULT_PRIMARY_SOCKET)
        self.tcp_port = tcp_port
        self.timeout = timeout

    def _open_connection(self) -> socket.socket:
        """Establish connection trying primary UNIX socket, fallback UNIX socket, and loopback TCP."""
        # 1. Try configured socket path if exists
        sock_candidates = []
        if self.socket_path and self.socket_path != DEFAULT_FALLBACK_SOCKET:
            sock_candidates.append(self.socket_path)
        sock_candidates.append(DEFAULT_FALLBACK_SOCKET)

        for sock_file in sock_candidates:
            if os.path.exists(sock_file):
                try:
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.settimeout(self.timeout)
                    s.connect(sock_file)
                    return s
                except (OSError, ConnectionRefusedError):
                    s.close()

        # 2. Try TCP loopback fallback (bypasses systemd PrivateTmp isolation)
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(self.timeout)
            s.connect((DEFAULT_TCP_HOST, self.tcp_port))
            return s
        except (OSError, ConnectionRefusedError) as e:
            s.close()
            raise EnclaveConnectionError(
                f"Cannot connect to Apical Enclave via UNIX sockets {sock_candidates} "
                f"or TCP loopback ({DEFAULT_TCP_HOST}:{self.tcp_port}). "
                "Ensure the Apical Enclave daemon is running."
            ) from e

    def call(self, request_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch a single JSON-RPC payload to the enclave and parse response."""
        s = self._open_connection()
        try:
            payload_bytes = json.dumps(request_payload).encode("utf-8") + b"\n"
            s.sendall(payload_bytes)

            raw_buffer = bytearray()
            while True:
                chunk = s.recv(16384)
                if not chunk:
                    break
                raw_buffer.extend(chunk)
                if b"\n" in chunk:
                    break

            if not raw_buffer:
                raise EnclaveRPCError("Enclave returned empty or prematurely closed socket response")

            line = raw_buffer.decode("utf-8").strip()
            response = json.loads(line)

            if not response.get("ok", False):
                err_msg = response.get("error", "Unknown enclave error")
                err_code = response.get("code", "ERR_ENCLAVE_DISPATCH")
                raise EnclaveRPCError(err_msg, code=err_code, details=response)

            return response.get("data", response)
        finally:
            s.close()

    def ping(self) -> Dict[str, Any]:
        """Ping the enclave to verify readiness, PCR0, and Ed25519 public key."""
        return self.call({"operation": "ping"})

    def sandbox_route_query(self, query: str, top_k: int = 3, tier: int = 0) -> Dict[str, Any]:
        """Route natural language query using real all-MiniLM-L6-v2 embeddings on the enclave."""
        return self.call({
            "operation": "sandbox_route_query",
            "query": str(query),
            "top_k": int(top_k),
            "tier": int(tier),
        })

    def route_tools(
        self,
        query: str,
        tools: List[Dict[str, Any]],
        top_k: int = 3,
        tier: int = 0,
        embedding_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Route natural language query across arbitrary tool definitions on the enclave."""
        payload: Dict[str, Any] = {
            "operation": "route_tools",
            "query": str(query),
            "tools": tools,
            "top_k": int(top_k),
            "tier": int(tier),
        }
        if embedding_model:
            payload["embedding_model"] = str(embedding_model)
        return self.call(payload)

    def route(
        self,
        tenant_id: str,
        model_id: str,
        query: Optional[str] = None,
        vector: Optional[Sequence[float]] = None,
        top_k: int = 3,
        tier: int = 0,
    ) -> Dict[str, Any]:
        """Route natural language query or feature vector through fixed-byte synaptic model."""
        payload: Dict[str, Any] = {
            "operation": "route",
            "tenant_id": tenant_id,
            "model_id": model_id,
            "top_k": int(top_k),
            "tier": int(tier),
        }
        if query is not None:
            payload["query"] = str(query)
        elif vector is not None:
            payload["vector"] = list(vector)
        else:
            raise ValueError("Either 'query' or 'vector' must be provided to route()")
        return self.call(payload)

    def reinforce(
        self,
        tenant_id: str,
        model_id: str,
        query: Optional[str] = None,
        vector: Optional[Sequence[float]] = None,
        target_rule: int = 0,
        tier: int = 0,
    ) -> Dict[str, Any]:
        """Reinforce a target routing pathway under zero retention (persisted_bytes_delta == 0)."""
        payload: Dict[str, Any] = {
            "operation": "reinforce",
            "tenant_id": tenant_id,
            "model_id": model_id,
            "target_rule": int(target_rule),
            "tier": int(tier),
        }
        if query is not None:
            payload["query"] = str(query)
        elif vector is not None:
            payload["vector"] = list(vector)
        else:
            raise ValueError("Either 'query' or 'vector' must be provided to reinforce()")
        return self.call(payload)

    def learn(
        self,
        tenant_id: str,
        model_id: str,
        query: Optional[str] = None,
        vector: Optional[Sequence[float]] = None,
        target_class: int = 0,
        tier: int = 0,
    ) -> Dict[str, Any]:
        """Execute continual learning update on synaptic weights with Ed25519 attestation."""
        payload: Dict[str, Any] = {
            "operation": "learn",
            "tenant_id": tenant_id,
            "model_id": model_id,
            "target_class": int(target_class),
            "tier": int(tier),
        }
        if query is not None:
            payload["query"] = str(query)
        elif vector is not None:
            payload["vector"] = list(vector)
        else:
            raise ValueError("Either 'query' or 'vector' must be provided to learn()")
        return self.call(payload)

    def create_model(
        self,
        tenant_id: str,
        model_id: str,
        in_features: int,
        out_features: int,
    ) -> Dict[str, Any]:
        """Pre-allocate fixed-byte Apical Arbor model container."""
        return self.call({
            "operation": "create",
            "tenant_id": tenant_id,
            "model_id": model_id,
            "in_features": int(in_features),
            "out_features": int(out_features),
        })

    def predict(
        self,
        tenant_id: str,
        model_id: str,
        query: Optional[str] = None,
        vector: Optional[Sequence[float]] = None,
        tier: int = 0,
    ) -> Dict[str, Any]:
        """Perform sub-millisecond inference over synaptic model."""
        payload: Dict[str, Any] = {
            "operation": "predict",
            "tenant_id": tenant_id,
            "model_id": model_id,
            "tier": int(tier),
        }
        if query is not None:
            payload["query"] = str(query)
        elif vector is not None:
            payload["vector"] = list(vector)
        else:
            raise ValueError("Either 'query' or 'vector' must be provided to predict()")
        return self.call(payload)

    def calibrate_unsupervised(
        self,
        tenant_id: str,
        model_id: str,
        query: Optional[str] = None,
        vector: Optional[Sequence[float]] = None,
        vigilance: float = 0.65,
        tier: int = 0,
    ) -> Dict[str, Any]:
        """Calibrate normal operating manifold without labels for anomaly detection."""
        payload: Dict[str, Any] = {
            "operation": "calibrate_unsupervised",
            "tenant_id": tenant_id,
            "model_id": model_id,
            "vigilance": float(vigilance),
            "tier": int(tier),
        }
        if query is not None:
            payload["query"] = str(query)
        elif vector is not None:
            payload["vector"] = list(vector)
        else:
            raise ValueError("Either 'query' or 'vector' must be provided to calibrate_unsupervised()")
        return self.call(payload)

    def erase_class(
        self,
        tenant_id: str,
        model_id: str,
        class_id: int,
        tier: int = 0,
    ) -> Dict[str, Any]:
        """Execute surgical class unlearning."""
        return self.call({
            "operation": "erase_class",
            "tenant_id": tenant_id,
            "model_id": model_id,
            "class_id": int(class_id),
            "tier": int(tier),
        })

    def bridge(
        self,
        tenant_id: str,
        model_id: str,
        source_anchors: Any,
        target_anchors: Any,
        tier: int = 0,
    ) -> Dict[str, Any]:
        """Execute zero-downtime cross-backbone model migration."""
        return self.call({
            "operation": "bridge",
            "tenant_id": tenant_id,
            "model_id": model_id,
            "source_anchors": source_anchors,
            "target_anchors": target_anchors,
            "tier": int(tier),
        })

    def status(
        self,
        tenant_id: str,
        model_id: str,
    ) -> Dict[str, Any]:
        """Get model status."""
        return self.call({
            "operation": "status",
            "tenant_id": tenant_id,
            "model_id": model_id,
        })

    def shred_model(
        self,
        tenant_id: str,
        model_id: str,
    ) -> Dict[str, Any]:
        """Cryptographically shred an allocated model container on the enclave."""
        return self.call({
            "operation": "shred_model",
            "tenant_id": tenant_id,
            "model_id": model_id,
        })

    def set_plasticity_mode(
        self,
        tenant_id: str,
        model_id: str,
        read_only: bool,
    ) -> Dict[str, Any]:
        """Freeze (read_only=True) or unfreeze (read_only=False) Arbor model plasticity."""
        return self.call({
            "operation": "set_plasticity_mode",
            "tenant_id": tenant_id,
            "model_id": model_id,
            "read_only": bool(read_only),
        })

    def create_snapshot(
        self,
        tenant_id: str,
        model_id: str,
        snapshot_id: str,
    ) -> Dict[str, Any]:
        """Create an atomic signed checkpoint of an Arbor model container."""
        return self.call({
            "operation": "create_snapshot",
            "tenant_id": tenant_id,
            "model_id": model_id,
            "snapshot_id": snapshot_id,
        })

    def rollback_snapshot(
        self,
        tenant_id: str,
        model_id: str,
        snapshot_id: str,
    ) -> Dict[str, Any]:
        """Atomically restore an Arbor model container from a verified snapshot."""
        return self.call({
            "operation": "rollback_snapshot",
            "tenant_id": tenant_id,
            "model_id": model_id,
            "snapshot_id": snapshot_id,
        })


class EnclaveTransport:
    """Stateless HTTP transport routing ApicalClient API requests directly to local Enclave."""

    def __init__(
        self,
        enclave_client: Optional[EnclaveDirectClient] = None,
        tenant_id: str = "default",
    ) -> None:
        import httpx
        self._httpx = httpx
        self.enclave_client = enclave_client or EnclaveDirectClient()
        self.tenant_id = tenant_id

    def handle_request(self, request: Any) -> Any:
        """Map standard Apical HTTP API endpoints directly to Enclave RPC calls."""
        httpx = self._httpx
        path = request.url.path
        body: Dict[str, Any] = {}
        if request.content:
            try:
                body = json.loads(request.content.decode("utf-8"))
            except Exception:
                body = {}

        tenant = self.tenant_id or request.headers.get("X-Apical-Tenant-Id", "default")
        model_id = body.get("model_id", "default")

        try:
            # v1 Models
            if path == "/api/v1/models" and request.method == "POST":
                in_features = int(body.get("in_features", 384))
                out_features = int(body.get("out_features", 4))
                try:
                    res = self.enclave_client.create_model(
                        tenant_id=tenant,
                        model_id=model_id,
                        in_features=in_features,
                        out_features=out_features,
                    )
                    return httpx.Response(201, json={"ok": True, "data": res})
                except EnclaveRPCError as e:
                    if "already exists" in str(e).lower() or e.code == "ERR_MODEL_ALREADY_EXISTS":
                        return httpx.Response(200, json={"ok": True, "data": {"status": "exists", "model_id": model_id}})
                    raise

            # v1 Predict
            elif path == "/api/v1/predict" and request.method == "POST":
                vector = body.get("vector")
                query = body.get("query")
                tier = int(body.get("tier", 0))
                res = self.enclave_client.predict(
                    tenant_id=tenant,
                    model_id=model_id,
                    query=query,
                    vector=vector,
                    tier=tier,
                )
                return httpx.Response(200, json={"ok": True, "data": res})

            # v1 Route
            elif path == "/api/v1/route" and request.method == "POST":
                vector = body.get("vector")
                query = body.get("query")
                top_k = int(body.get("top_k", 3))
                tier = int(body.get("tier", 0))
                res = self.enclave_client.route(
                    tenant_id=tenant,
                    model_id=model_id,
                    query=query,
                    vector=vector,
                    top_k=top_k,
                    tier=tier,
                )
                return httpx.Response(200, json={"ok": True, "data": res})

            # v1 Reinforce
            elif path == "/api/v1/reinforce" and request.method == "POST":
                vector = body.get("vector")
                query = body.get("query")
                target_rule = int(body.get("target_rule", body.get("target_class", 0)))
                tier = int(body.get("tier", 0))
                res = self.enclave_client.reinforce(
                    tenant_id=tenant,
                    model_id=model_id,
                    query=query,
                    vector=vector,
                    target_rule=target_rule,
                    tier=tier,
                )
                return httpx.Response(200, json={"ok": True, "data": res})

            # v1 Learn
            elif path == "/api/v1/learn" and request.method == "POST":
                vector = body.get("vector")
                query = body.get("query")
                target_class = int(body.get("target_class", 0))
                tier = int(body.get("tier", 0))
                res = self.enclave_client.learn(
                    tenant_id=tenant,
                    model_id=model_id,
                    query=query,
                    vector=vector,
                    target_class=target_class,
                    tier=tier,
                )
                return httpx.Response(200, json={"ok": True, "data": res})

            # v1 Unlearn
            elif path == "/api/v1/unlearn" and request.method == "POST":
                class_id = int(body.get("class_id", 0))
                tier = int(body.get("tier", 0))
                res = self.enclave_client.erase_class(
                    tenant_id=tenant,
                    model_id=model_id,
                    class_id=class_id,
                    tier=tier,
                )
                return httpx.Response(200, json={"ok": True, "data": res})

            # v1 Bridge
            elif path == "/api/v1/bridge" and request.method == "POST":
                source_anchors = body.get("source_anchors")
                target_anchors = body.get("target_anchors")
                tier = int(body.get("tier", 0))
                res = self.enclave_client.bridge(
                    tenant_id=tenant,
                    model_id=model_id,
                    source_anchors=source_anchors,
                    target_anchors=target_anchors,
                    tier=tier,
                )
                return httpx.Response(200, json={"ok": True, "data": res})

            # v1 Status
            elif path == "/api/v1/status" and request.method == "GET":
                mid = model_id
                if hasattr(request.url, "params"):
                    mid = request.url.params.get("model_id", model_id)
                res = self.enclave_client.status(tenant_id=tenant, model_id=mid)
                return httpx.Response(200, json={"ok": True, "data": res})

            # Well-known and Health/Ping
            elif path in ("/.well-known/apical-enclave-pubkey.json", "/api/v1/enclave-pubkey") and request.method == "GET":
                ping = self.enclave_client.ping()
                return httpx.Response(200, json={"public_key_hex": ping.get("enclave_public_key_hex", "")})

            elif path in ("/health", "/ping", "/api/v1/ping") and request.method == "GET":
                ping = self.enclave_client.ping()
                return httpx.Response(200, json={"status": "ok", "enclave": ping, "data": ping})

            return httpx.Response(404, json={"ok": False, "error": f"Endpoint not found in EnclaveTransport: {path}"})
        except EnclaveRPCError as e:
            status_code = 400
            if e.code == "ERR_MODEL_NOT_FOUND":
                status_code = 404
            elif e.code in ("ERR_ORACLE_SPARSE_PROBE", "ERR_ORACLE_SWEEP_DETECTED"):
                status_code = 403
            elif e.code == "ERR_MODEL_FROZEN":
                status_code = 423
            return httpx.Response(status_code, json={"ok": False, "error": str(e), "code": e.code})
        except Exception as e:
            return httpx.Response(500, json={"ok": False, "error": str(e)})

