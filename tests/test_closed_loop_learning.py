"""Deterministic Unit and Integration Tests for Apical Arbor Closed-Loop Learning.

Verifies:
1. Monotonic tool ID persistence across registry reloads (`DynamicToolRegistry`).
2. Online closed-loop synaptic pathway on Apical Arbor: reinforcing a tool slot strictly increases affinity.
3. Custom developer preference registration, zero-retention online learning, and fused affinity boost (`DeveloperPreferenceAdapter`).
4. Zero-retention attestation (`persisted_bytes_delta == 0`) with offline Ed25519 receipt verification.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from apical.catalog import DynamicToolRegistry
from apical.enclave_client import EnclaveDirectClient
from apical.preference import DeveloperPreferenceAdapter
from apical.telemetry import ZeroRetentionTelemetryLogger
from apical.verifier import verify_zero_retention_receipt


class TestArborClosedLoopLearning(unittest.TestCase):
    """Test suite validating Apical Arbor closed-loop synaptic routing and coder preferences."""

    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp_dir.name)
        self.test_router_model_id = "test_arbor_closed_loop_router"
        self.test_pref_model_id = "test_arbor_closed_loop_prefs"

        self.client = EnclaveDirectClient()
        self.telemetry = ZeroRetentionTelemetryLogger(log_path=self.tmp_path / "telemetry.jsonl")
        self.registry = DynamicToolRegistry(
            registry_file=self.tmp_path / "tool_registry.json",
            auto_discover=False,
        )
        # Clean isolated test containers BEFORE initializing adapter/router
        for tenant, mid in (("sandbox", self.test_router_model_id), ("developer", self.test_pref_model_id)):
            try:
                self.client.shred_model(tenant, mid)
            except Exception:
                pass

        self.client.create_model(
            tenant_id="sandbox",
            model_id=self.test_router_model_id,
            in_features=384,
            out_features=64,
        )
        self.pref_adapter = DeveloperPreferenceAdapter(
            enclave_client=self.client,
            telemetry_logger=self.telemetry,
            tenant_id="developer",
            model_id=self.test_pref_model_id,
            catalog_file=self.tmp_path / "preference_directives.json",
        )

    def tearDown(self) -> None:
        for tenant, mid in (("sandbox", self.test_router_model_id), ("developer", self.test_pref_model_id)):
            try:
                self.client.shred_model(tenant, mid)
            except Exception:
                pass
        self._tmp_dir.cleanup()

    def test_monotonic_tool_ids_preserved_across_reload(self) -> None:
        """Verify runtime-registered tools retain stable monotonic IDs across disk reloads."""
        runtime_tool = self.registry.register_tool(
            name="view_file",
            description="Auto-recorded workspace tool: view_file",
            category="agent-runtime",
        )
        original_id = runtime_tool.id
        self.registry.auto_discover()
        reloaded = DynamicToolRegistry(
            registry_file=self.tmp_path / "tool_registry.json",
            auto_discover=False,
        )
        persisted_tool = reloaded.get_tool("view_file")
        self.assertIsNotNone(persisted_tool)
        assert persisted_tool is not None
        self.assertEqual(persisted_tool.id, original_id)

    def test_closed_loop_arbor_reinforcement_boost(self) -> None:
        """Verify that Arbor reinforce strictly increases a tool slot's routed affinity with ΔBytes == 0."""
        query = "read python source code and view file contents"
        tool_def = self.registry.register_tool(
            name="read_file_content",
            description="View and read file contents from local workspace disk.",
            category="filesystem",
        )
        tool_id = tool_def.id

        prior_res = self.client.route(
            tenant_id="sandbox",
            model_id=self.test_router_model_id,
            query=query,
            top_k=64,
        )
        prior_map = {int(r["rule_id"]): float(r.get("affinity", 0.0)) for r in prior_res.get("routes", [])}
        prior_affinity = prior_map.get(tool_id, 0.0)

        reinf_res = self.client.reinforce(
            tenant_id="sandbox",
            model_id=self.test_router_model_id,
            query=query,
            target_rule=tool_id,
        )
        self.assertEqual(reinf_res.get("persisted_bytes_delta"), 0)
        self.assertTrue(verify_zero_retention_receipt(reinf_res["receipt"]))

        post_res = self.client.route(
            tenant_id="sandbox",
            model_id=self.test_router_model_id,
            query=query,
            top_k=64,
        )
        post_map = {int(r["rule_id"]): float(r.get("affinity", 0.0)) for r in post_res.get("routes", [])}
        post_affinity = post_map.get(tool_id, 0.0)

        self.assertGreater(
            post_affinity,
            prior_affinity,
            f"Expected post_affinity ({post_affinity}) > prior_affinity ({prior_affinity})",
        )

    def test_developer_preference_register_and_zero_retention_learn(self) -> None:
        """Verify custom coder preference registration and zero-retention synaptic adaptation."""
        reg_res = self.pref_adapter.register_directive(
            name="NO_UNESCAPED_DOLLAR_MATH",
            directive="Always escape literal dollar signs (\\$) in markdown so KaTeX never corrupts prose.",
        )
        self.assertEqual(reg_res["status"], "registered")

        prompt = "summarize monthly SaaS pricing tiers in USD and GBP markdown tables"
        prior_matches = {m.name: m for m in self.pref_adapter.classify(prompt, top_k=20)}
        prior_aff = prior_matches["NO_UNESCAPED_DOLLAR_MATH"].affinity

        learn_res = self.pref_adapter.learn_correction(
            correction_text=prompt,
            preferred_dimension_id="NO_UNESCAPED_DOLLAR_MATH",
        )
        self.assertEqual(learn_res["status"], "adapted")
        self.assertEqual(learn_res["persisted_bytes_delta"], 0)
        self.assertTrue(verify_zero_retention_receipt(learn_res["receipt"]))

        post_matches = {m.name: m for m in self.pref_adapter.classify(prompt, top_k=20)}
        post_aff = post_matches["NO_UNESCAPED_DOLLAR_MATH"].affinity
        self.assertGreater(post_aff, prior_aff)
        self.assertGreater(post_matches["NO_UNESCAPED_DOLLAR_MATH"].synaptic_boost, 0.0)


if __name__ == "__main__":
    unittest.main()
