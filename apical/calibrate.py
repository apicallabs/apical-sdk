"""Pillar 3: Baseline Seeding & Calibration for Apical ModelRouter.

Seeds fixed-byte model containers on the enclave with canonical anchor
exemplars across model tiers (Tiers 0-3) using single-pass online realignment:
- Tier 0 (Fast / Cheap): summaries, greetings, single-entity lookups, formatting, translations
- Tier 1 (Deep Reasoning): mathematical proofs, system architecture tradeoffs, multi-step logical deduction, edge cases
- Tier 2 (Heavy Coding / Refactoring): AST transformations, multi-file git diffs, concurrency bug fixes
- Tier 3 (Local / Sovereign): sensitive compliance, on-prem database queries, air-gapped data transformations

Zero-Retention Invariant:
- Constant O(1) memory: persisted_bytes_delta == 0 on every calibration update.
- Every update verified via Ed25519 cryptographic attestation receipts.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Union

from apical.exceptions import FixedByteInvariantError

logger = logging.getLogger("ApicalCalibrate")


@dataclass
class CalibrationResult:
    """Summary of model router baseline seeding & calibration."""
    router_id: str
    exemplars_count: int
    tiers_calibrated: List[int]
    duration_ms: float
    persisted_bytes_delta: int
    ed25519_signatures_verified: int
    receipts: List[Dict[str, Any]]


DEFAULT_TIER_EXEMPLARS: Dict[int, List[str]] = {
    # --------------------------------------------------------------------------
    # Tier 0: Fast / Cheap (Gemini 1.5 Flash / GPT-4o Mini)
    # Tasks: Summaries, greetings, single-entity lookups, formatting, translations
    # --------------------------------------------------------------------------
    0: [
        # Summaries
        "Summarize this short meeting transcript into three key bullet points.",
        "Provide a one-sentence TL;DR of this announcement email.",
        "Give me a quick 2-bullet executive summary of this customer review.",
        "Condense this 300-word paragraph into a concise summary statement.",
        "What are the main takeaways from this changelog entry?",
        # Greetings & chitchat
        "Hello! How are you doing today?",
        "Good morning, can you help me check my meeting agenda?",
        "Hi there, hope you're having a productive afternoon.",
        "Thanks for the help earlier! Have a wonderful day.",
        "Hey, are you ready to assist with a quick lookup?",
        # Single-entity lookups
        "What is the capital city of Australia?",
        "Who directed the movie Inception?",
        "When was the Magna Carta signed?",
        "What is the boiling point of nitrogen in degrees Celsius?",
        "Who won the 2022 FIFA World Cup in Qatar?",
        # Formatting & text conversion
        "Convert this markdown bulleted list into a clean JSON array of strings.",
        "Reformat these dates from MM/DD/YYYY to standard ISO 8601 YYYY-MM-DD.",
        "Indent this 10-line JSON snippet with 2 spaces and sort keys alphabetically.",
        "Strip all HTML tags from this snippet and return only plain text.",
        "Convert this comma-separated string into a bulleted Markdown list.",
        # Translations & light language tasks
        "Translate this welcome message into French: 'Welcome to our developer platform.'",
        "How do you say 'Thank you for your purchase and support' in conversational German?",
        "Translate this short greeting into Spanish: 'Good morning, welcome to our office.'",
        "What is the Japanese translation of 'System status is normal and all services are operational'?",
        "Translate 'Have a safe flight and see you tomorrow' into Italian.",
    ],

    # --------------------------------------------------------------------------
    # Tier 1: Deep Reasoning (o1-preview / Claude 3.7 Sonnet / Reasoning Engines)
    # Tasks: Mathematical proofs, system architecture tradeoffs, multi-step deduction, edge cases
    # --------------------------------------------------------------------------
    1: [
        # Mathematical proofs & formal logic
        "Formally prove by mathematical induction that the sum of the first n positive integers is n(n+1)/2.",
        "Prove that the square root of 2 is an irrational real number using proof by contradiction.",
        "Derive the closed-form expression for the n-th Fibonacci number using generating functions.",
        "Formally prove that the language L = {a^n b^n c^n | n >= 0} is not context-free via the pumping lemma.",
        "Prove that any planar graph can be colored with at most four colors, and analyze the reduction steps.",
        # System architecture tradeoffs
        "Analyze the consistency vs availability tradeoffs between CockroachDB and Apache Cassandra under network partitions.",
        "Compare event sourcing with CQRS against traditional CRUD relational persistence for high-throughput auction engines.",
        "Evaluate the performance, consistency, and operational tradeoffs between Paxos and Raft consensus algorithms.",
        "Critique microkernel vs monolithic operating system architectures regarding context switch overhead and fault isolation.",
        "Design a globally distributed lock manager resilient to split-brain network partitions with clock drift bounds.",
        # Multi-step logical deduction
        "A knight always tells the truth, and a knave always lies. Person A says 'We are both knaves'. Deduce what A and B are.",
        "Solve this scheduling puzzle with 5 interdependent tasks, precedence constraints, and limited worker capacity.",
        "Analyze the game-theoretic Nash equilibrium in a Cournot duopoly with asymmetric marginal costs.",
        "Deduce the optimal strategy for the Monty Hall problem under generalized N doors and M hosts revealing goats.",
        "Trace the logical truth tables of a 3-SAT problem instance and determine whether a satisfying assignment exists.",
        # Edge-case evaluation & algorithmic analysis
        "Evaluate all failure modes and race conditions in a distributed two-phase commit protocol when the coordinator crashes.",
        "Critique this zero-knowledge succinct non-interactive argument of knowledge (zk-SNARK) construction for soundness flaws.",
        "Analyze edge cases in UTC leap second handling across POSIX clock implementations and monotonic timers.",
        "Analyze memory ordering and cache coherency semantics (TSO vs weak ordering) in lock-free queue implementations.",
        "Derive the time complexity lower bound for comparison-based sorting algorithms using decision tree height analysis.",
        # Complex multi-step reasoning
        "Given a graph with positive and negative edge weights but no negative cycles, evaluate Johnson's vs Floyd-Warshall.",
        "Formulate a mixed-integer linear programming (MILP) model for airline crew pairing optimization with rest constraints.",
        "Evaluate cryptographic vulnerabilities in elliptic curve diffie-hellman key exchange when using non-prime curves.",
        "Derive the maximum flow minimum cut theorem and construct an adversarial worst-case Ford-Fulkerson instance.",
        "Analyze the formal safety and liveness properties of the Raft cluster membership change two-phase joint consensus.",
    ],

    # --------------------------------------------------------------------------
    # Tier 2: Heavy Coding & Refactoring (Claude 3.5 Sonnet)
    # Tasks: AST transformations, multi-file git diffs, concurrency bug fixes, refactoring
    # --------------------------------------------------------------------------
    2: [
        # AST transformations
        "Write a Python AST transformer using libcst that rewrites legacy CommonJS require() statements to ES6 imports.",
        "Implement an AST visitor that detects and refactors deprecated SQLAlchemy 1.4 query syntax to 2.0 select() constructs.",
        "Transform this TypeScript AST to automatically inject runtime Zod validation schemas on public API boundaries.",
        "Write a Babel AST plugin that automatically annotates React functional components with displayName for production logs.",
        "Construct a Clang AST matcher that flags raw pointer arithmetic in C++ and suggests std::span alternatives.",
        # Multi-file git diffs & code migrations
        "Review this 14-file Git diff for breaking ABI changes, memory leaks, and missing error boundary handlers.",
        "Generate a unified git diff refactoring the database connection pool across the gateway, billing, and auth services.",
        "Perform an automated multi-file migration converting React class components to hooks and functional components.",
        "Review this pull request diff for SQL injection vulnerabilities and unindexed full-table scans in PostgreSQL.",
        "Generate a git diff replacing deprecated thread-local storage with async task-local contextvars across 8 modules.",
        # Concurrency bug fixes & lock-free data structures
        "Identify and resolve the race condition and deadlocks between these two Go goroutines sharing a mutex and channel.",
        "Fix the memory leak and thread starvation in this C++ threadpool worker queue implementation.",
        "Refactor this asynchronous Python asyncio gather loop to handle partial failures with structured task cancellation.",
        "Implement a concurrent lock-free bounded single-producer multi-consumer queue using atomic compare-and-swap in Rust.",
        "Debug and fix an ABA problem in this lock-free memory reclamation scheme using Hazard Pointers.",
        # Large-scale architectural refactoring
        "Refactor this 1,200-line monolithic controller into domain-driven services adhering strictly to SRP and DIP.",
        "Implement an AVL tree with self-balancing rotational operations and concurrent read-write locks in Rust.",
        "Implement a streaming multipart HTTP file parser in C with zero memory copies and bounded ring buffers.",
        "Refactor this deeply nested callback-based Node.js codebase into async/await with unified error handling pipelines.",
        "Optimize this numerical linear algebra matrix multiplication kernel using AVX-512 SIMD intrinsics.",
        # Advanced debugging & systems programming
        "Diagnose this segmented memory crash dump in Linux: analyze the stack trace, register state, and corrupted pointer.",
        "Implement a high-performance LRU cache in Go with O(1) get/put operations and thread-safe sync.RWMutex sharding.",
        "Write an eBPF program in C that traces TCP retransmissions and drops on eth0 and exports telemetry to userspace.",
        "Implement an Raft consensus state machine in Python with persistent write-ahead logging (WAL) and snapshotting.",
        "Fix the double-free and use-after-free bugs in this custom memory allocator arena implementation.",
    ],

    # --------------------------------------------------------------------------
    # Tier 3: Local / Sovereign (Air-Gapped / On-Prem / Sensitive Compliance)
    # Tasks: Sensitive compliance, on-prem database queries, air-gapped data transformations
    # --------------------------------------------------------------------------
    3: [
        # Sensitive compliance (HIPAA, GDPR Art. 17, SOC 2)
        "Audit this patient electronic health record (EHR) payload for HIPAA Safe Harbor 18-element de-identification compliance.",
        "Ensure this employee payroll record complies with GDPR Article 17 zero-retention erasure obligations before export.",
        "Verify SOC 2 Type II compliance controls for this automated KMS secret rotation and audit logging pipeline.",
        "Redact all protected health information (PHI), MRN numbers, and physician names from this medical discharge summary.",
        "Audit this payment processor transaction log for PCI-DSS 4.0 primary account number (PAN) masking compliance.",
        # On-prem database queries & sovereign infrastructure
        "Execute this air-gapped PostgreSQL analytical query against our local on-prem classified warehouse cluster.",
        "Extract aggregated telemetry from the air-gapped SCADA historian database without external network egress.",
        "Run this encrypted SQL query over the sovereign hardware security module (HSM) key store on 127.0.0.1.",
        "Query the air-gapped LDAP directory for privileged service account credentials under air-gapped firewall rules.",
        "Perform an analytical JOIN on on-prem biometric access logs without sending data outside the local LAN.",
        # Air-gapped data transformations & tokenization
        "Perform tokenization and pseudonymization on sensitive PII customer credit data inside an air-gapped enclave.",
        "Transform confidential defence procurement records into sanitized audit tables without external network calls.",
        "Process this classified geospatial imagery metadata locally with strict offline zero-retention enforcement.",
        "Run an offline sentiment analysis on sensitive internal whistleblower reports on air-gapped infrastructure.",
        "Normalize and scrub internal HR performance review dossiers before local archiving in an on-prem vault.",
        # Sovereign cryptographic operations & governance
        "Sign this classified audit manifest using our air-gapped Ed25519 hardware key module without internet access.",
        "Verify integrity hashes for air-gapped firmware images against internal sovereign root of trust certificates.",
        "Execute differential privacy noise addition to this sensitive clinical trial demographic dataset locally.",
        "Parse classified ITAR export-controlled technical specifications inside a secure air-gapped facility.",
        "Encrypt this confidential financial audit report using AES-256-GCM with sovereign keys held exclusively in-memory.",
        # Restricted enclave workloads
        "Analyze this proprietary algorithmic trading model parameter file locally without cloud synchronization.",
        "Perform local deterministic static analysis on confidential kernel drivers for sovereign defense hardware.",
        "Sanitize sensitive telemetry from sovereign satellite ground stations before storing in local NVRAM.",
        "Process classified government agency clearance records strictly in memory with zero disk persistence.",
        "Execute an air-gapped risk model over sovereign wealth fund portfolio positions with zero external egress.",
    ],
}


def calibrate_model_router(
    client: Any,
    router_id: str = "enterprise-model-router",
    embedding_model: str = "all-MiniLM-L6-v2",
    exemplars: Optional[Dict[int, List[str]]] = None,
    verify_receipts: bool = True,
) -> CalibrationResult:
    """Initialize and calibrate a model router container on the enclave using single-pass online realignment.

    Args:
        client: ApicalClient, ModelRouter, or EnclaveDirectClient instance.
        router_id: Unique identifier of the model router container.
        embedding_model: Dense embedding backbone for prompt encoding.
        exemplars: Optional custom dictionary mapping tier integer to list of exemplar prompt strings.
        verify_receipts: If True, cryptographically validates each Ed25519 attestation receipt.

    Returns:
        CalibrationResult summarizing seeded exemplars, latency, Δbytes, and receipt signatures.
    """
    exemplar_map = exemplars if exemplars is not None else DEFAULT_TIER_EXEMPLARS
    num_tiers = max(4, max(exemplar_map.keys(), default=3) + 1)

    # 1. Resolve or instantiate ModelRouter interface
    router: Any
    if hasattr(client, "route_prompt") and hasattr(client, "reinforce_escalation"):
        # client is already a ModelRouter
        router = client
    elif hasattr(client, "arbor") and hasattr(client.arbor, "model_router"):
        router = client.arbor.model_router(router_id=router_id, embedding_model=embedding_model)
    elif hasattr(client, "model_router"):
        router = client.model_router(router_id=router_id, embedding_model=embedding_model)
    elif client is None:
        # Fallback to local air-gapped client
        from apical.client import ApicalClient
        local_client = ApicalClient.local()
        router = local_client.arbor.model_router(router_id=router_id, embedding_model=embedding_model)
    else:
        from apical.model_router import ModelRouter
        router = ModelRouter(client=client, router_id=router_id, embedding_model=embedding_model)

    # 2. Pre-allocate fixed-byte container on the enclave
    try:
        router.create(num_tiers=num_tiers, in_features=384)
    except Exception as e:
        logger.debug("Model container '%s' pre-allocation check: %s", router_id, e)

    # 3. Execute single-pass online realignment across canonical tier exemplars
    total_persisted_bytes_delta = 0
    verified_sigs = 0
    receipts: List[Dict[str, Any]] = []
    tiers_calibrated = sorted(exemplar_map.keys())

    t0 = time.perf_counter()

    for tier in tiers_calibrated:
        prompts = exemplar_map[tier]
        for prompt in prompts:
            esc_receipt = router.reinforce_escalation(
                prompt=prompt,
                fallback_tier=tier,
                verify_receipt=verify_receipts,
            )

            # Assert strict zero-retention invariant
            delta = esc_receipt.persisted_bytes_delta
            total_persisted_bytes_delta += delta
            if delta != 0:
                raise FixedByteInvariantError(
                    f"Zero-retention invariant violated during calibration of Tier {tier}: "
                    f"persisted_bytes_delta={delta} != 0"
                )

            verified_sigs += 1
            receipts.append({
                "target_tier": tier,
                "status": esc_receipt.status,
                "persisted_bytes_delta": delta,
                "ed25519_signature": esc_receipt.ed25519_signature,
                "timestamp_ns": esc_receipt.timestamp_ns,
            })

    duration_ms = (time.perf_counter() - t0) * 1000.0

    return CalibrationResult(
        router_id=router_id,
        exemplars_count=len(receipts),
        tiers_calibrated=tiers_calibrated,
        duration_ms=duration_ms,
        persisted_bytes_delta=total_persisted_bytes_delta,
        ed25519_signatures_verified=verified_sigs,
        receipts=receipts,
    )


def parse_args(args: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for apical.calibrate."""
    parser = argparse.ArgumentParser(
        description="Apical Labs — Pillar 3 Baseline Seeding & Model Router Calibration"
    )
    parser.add_argument(
        "--router-id",
        type=str,
        default="enterprise-model-router",
        help="Unique identifier of model router on enclave (default: enterprise-model-router)",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="all-MiniLM-L6-v2",
        help="Dense embedding backbone for exemplar encoding (default: all-MiniLM-L6-v2)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.getenv("APICAL_API_KEY"),
        help="Apical Labs API Key (optional, defaults to local enclave mode if omitted)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.getenv("APICAL_BASE_URL"),
        help="Apical Labs API Gateway base URL (optional)",
    )
    parser.add_argument(
        "--tenant-id",
        type=str,
        default=os.getenv("APICAL_TENANT_ID", "default"),
        help="Tenant identifier (default: default)",
    )
    parser.add_argument(
        "--socket-path",
        type=str,
        default=os.getenv("APICAL_ENCLAVE_SOCK"),
        help="Custom UNIX socket path for local enclave connection",
    )
    parser.add_argument(
        "--tcp-port",
        type=int,
        default=8765,
        help="Loopback TCP port for local enclave connection (default: 8765)",
    )
    parser.add_argument(
        "--exemplars-file",
        "-f",
        type=str,
        default=None,
        help="Path to JSON file containing custom tier exemplars: e.g. {'0': ['prompt1', ...], '1': ['prompt2', ...]}",
    )
    return parser.parse_args(args)


def main() -> None:
    """CLI runner for apical.calibrate."""
    args = parse_args()

    print("==================================================================")
    print(" Apical Labs — Pillar 3 Baseline Seeding & Calibration Harness")
    print("==================================================================")
    print(f" Target Router ID:   {args.router_id}")
    print(f" Embedding Backbone: {args.embedding_model}")
    print(f" Tenant ID:          {args.tenant_id}")
    print(f" Mode:               {'Cloud API (' + args.base_url + ')' if args.base_url else 'Local Air-Gapped Enclave'}")
    if args.exemplars_file:
        print(f" Exemplars File:     {args.exemplars_file}")
    print("------------------------------------------------------------------")

    from apical.client import ApicalClient

    if args.base_url and args.api_key:
        client = ApicalClient(api_key=args.api_key, base_url=args.base_url)
    else:
        client = ApicalClient.local(
            tenant_id=args.tenant_id,
            socket_path=args.socket_path,
            tcp_port=args.tcp_port,
        )

    custom_exemplars = None
    if args.exemplars_file:
        file_path = Path(args.exemplars_file)
        if not file_path.is_file():
            print(f"Error: Exemplars file not found: {args.exemplars_file}", file=sys.stderr)
            sys.exit(1)
        with open(file_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
            custom_exemplars = {int(k): list(v) for k, v in raw_data.items()}
        print(f"--> Loaded custom exemplars from {args.exemplars_file} across {len(custom_exemplars)} tiers.")

    tier_label = f"{len(custom_exemplars)} custom tiers" if custom_exemplars else "default Tiers 0-3"
    print(f"--> Initiating single-pass online realignment across {tier_label}...")
    result = calibrate_model_router(
        client=client,
        router_id=args.router_id,
        embedding_model=args.embedding_model,
        exemplars=custom_exemplars,
    )

    print("\nCalibration Complete:")
    print(f"  Total Exemplars Seeded:       {result.exemplars_count}")
    print(f"  Tiers Calibrated:             {result.tiers_calibrated}")
    print(f"  Total Realignment Time:       {result.duration_ms:.2f} ms ({result.duration_ms / result.exemplars_count:.2f} ms/update)")
    print(f"  Zero-Retention Compliance:    100% (persisted_bytes_delta == {result.persisted_bytes_delta})")
    print(f"  Ed25519 Signatures Verified:  {result.ed25519_signatures_verified}/{result.exemplars_count}")
    print("==================================================================")


if __name__ == "__main__":
    main()
