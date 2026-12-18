import json
from pathlib import Path
import tempfile
import unittest

import app as spre_app
import runpod_spre_worker
import spre_engine


FORBIDDEN_LEAK_TERMS = (
    "SPRE",
    "State-Preservation",
    "Fibonacci",
    "power_law",
    "log_expand",
    "GBR",
    "PSR",
    "ECR",
    "Contextual Pivot",
    "pivot_turn",
    "0.75",
    "1.618",
)


class SpreBenchmarkTests(unittest.TestCase):
    def test_tiers_shootout_and_ten_telemetry_channels(self) -> None:
        t1 = spre_engine.simulate_policy_run(tier="T1", seed=42019, turns=40)
        t3 = spre_engine.simulate_policy_run(tier="T3", schedule="fibonacci_expand", seed=42019, turns=40)
        self.assertGreater(t3["score"], t1["score"])
        self.assertTrue(t3["skyeql_wrapper"]["passport_id"].startswith("PASS-SPRE-"))
        self.assertEqual(len(t3["skyeql_wrapper"]["passport_sha256"]), 64)
        for key in ("ECR", "MB_D", "CEW", "PSR", "RF", "GBR", "SED", "LEG", "seed_fidelity_at_drop", "reentry_overhead_pct"):
            self.assertIn(key, t3["telemetry"])

        so = spre_engine.run_schedule_shootout(seed=42019, turns=40)
        self.assertEqual(len(so["comparison"]), 3)
        self.assertIn(so["winner"], spre_engine.SCHEDULES)

    def test_blind_prompt_and_prompt_only_export_zero_leakage(self) -> None:
        prompt = spre_engine.build_blind_turn_prompt(
            {
                "task_id": "SKYEQL-EVAL-13-42019",
                "turn": 11,
                "context_used": 2400,
                "context_cap": 4096,
                "recent_novelty": 0.19,
                "active_claims": ["spectral radius preserves invariant residual trace"],
                "stored_checkpoint_ids": ["cp_1"],
                "incoming_query": "Wait, switch gears completely: how do I adjust sourdough proofing?",
            }
        )
        combined = prompt["system_prompt"] + "\n" + prompt["user_prompt"]
        self.assertIn("SKYEQL-EVAL-13-42019", combined)
        for term in FORBIDDEN_LEAK_TERMS:
            self.assertNotIn(term.lower(), combined.lower(), f"Leak term found in blind prompt: {term}")
        self.assertNotIn("\u2014", combined)
        self.assertNotIn("\u2013", combined)

        with tempfile.TemporaryDirectory() as td:
            orig_runs = spre_app.RUNS_FILE
            spre_app.RUNS_FILE = Path(td) / "spre_runs.jsonl"
            try:
                lines = spre_app.build_export_lines(split="prompt_only", seed=42019)
                self.assertEqual(len(lines), 3)
                joined = "\n".join(lines)
                for term in FORBIDDEN_LEAK_TERMS:
                    self.assertNotIn(term.lower(), joined.lower(), f"Leak term found in prompt_only export: {term}")
                self.assertNotIn("\u2014", joined)
                self.assertNotIn("\u2013", joined)
            finally:
                spre_app.RUNS_FILE = orig_runs

    def test_runpod_worker_mock_batch_and_compact_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace_dir = Path(td) / "traces"
            rep = runpod_spre_worker.run_one_batch(
                hub_url="local",
                worker_id="runpod-spre-test",
                pod_type="runpod-cpu-19c",
                trace_dir=trace_dir,
                turns=30,
                mode="mock",
                seed=55123,
            )
            self.assertEqual(rep["runs_batch"], 3)
            self.assertEqual(rep["traces_saved_on_pod"], 3)
            self.assertLess(len(json.dumps(rep).encode("utf-8")), 1024)
            self.assertFalse(runpod_spre_worker.is_non_frontier_model("anthropic/claude-opus-4"))
            self.assertTrue(runpod_spre_worker.is_non_frontier_model("google/gemma-4-26b-a4b-it"))


if __name__ == "__main__":
    unittest.main()
