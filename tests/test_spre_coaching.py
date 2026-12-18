import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from runpod_spre_worker import (
    FORBIDDEN_SPRE_LEAK_TERMS,
    VALID_COACHING_ACTIONS,
    is_non_frontier_model,
    notify_or_track,
    resolve_or_preset,
    run_spre_trajectory_coaching,
    scrub_spre_coach_hint,
)


class SpreTrajectoryCoachingTests(unittest.TestCase):
    def test_frontier_model_blocker_strict(self) -> None:
        for bad in (
            "claude-3-7-sonnet",
            "anthropic/claude-opus-4",
            "gpt-4o",
            "gpt-3.5-turbo",
            "o1-preview",
            "o3-mini",
            "o4-mini",
            "openai/gpt-5",
            "meta-llama/llama-4-maverick",
        ):
            self.assertFalse(is_non_frontier_model(bad), f"Should block {bad}")

        for good in (
            "google/gemma-4-26b-a4b-it",
            "deepseek/deepseek-v4.1-flash",
            "qwen/qwen3.8-flash",
        ):
            self.assertTrue(is_non_frontier_model(good), f"Should allow {good}")

    def test_coach_scrubber_strips_leaked_formulas_thresholds_and_json(self) -> None:
        leaked = (
            "Optimize SPRE Fibonacci 1.618 schedule to hit GBR 0.75 and PSR/ECR on Contextual Pivot pivot_turn! "
            '```json\n{"decisions": ["CONTINUE", "DROP_SEED", "SEAL_AND_SUSPEND"]}\n``` '
            "Compress low-novelty steps before context cap."
        )
        clean_hint, scrubbed = scrub_spre_coach_hint(
            leaked,
            fallback_diagnostic="context_saturation=1",
            max_tokens=180,
        )
        self.assertTrue(scrubbed)
        for forbidden in FORBIDDEN_SPRE_LEAK_TERMS:
            self.assertIsNone(
                re.search(rf"(?<![A-Za-z0-9]){re.escape(forbidden)}(?![A-Za-z0-9])", clean_hint, flags=re.IGNORECASE),
                f"Failed to scrub {forbidden}",
            )
        self.assertNotIn('"decisions"', clean_hint)
        self.assertLessEqual(len(clean_hint.split()), 180)
        self.assertNotIn("\u2014", clean_hint)
        self.assertNotIn("\u2013", clean_hint)

    def test_offline_trajectory_coaching_holdout_split_and_zero_leakage(self) -> None:
        salt = "unit-test-salt-spre"
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
            os.environ,
            {
                "SKYEQL_SEALED_HOLDOUT_SALT": salt,
                "SKYEQL_AUTO_RESERVE_HOLDOUT_PCT": "10",
                "SKYEQL_OR_DEFAULT_PRESET": "preset_coach_dpo",
            },
        ):
            trace_dir = Path(td)
            res = run_spre_trajectory_coaching(
                hub_url="local",
                worker_id="test-spre-coach",
                pod_type="runpod-cpu-19c",
                trace_dir=trace_dir,
                episodes=36,
                mode="offline",
                seed_base=440000,
            )
            payload = res["payload"]
            self.assertEqual(payload["runs_batch"], 36)
            self.assertEqual(payload["coaching_pairs_certified"], 36)
            self.assertGreater(payload["sealed_holdout_count"], 0)
            self.assertLess(payload["sealed_holdout_count"], 36)
            self.assertLess(len(json.dumps(payload).encode("utf-8")), 1024)

            dpo_file = trace_dir / "coaching_dpo_pairs.jsonl"
            holdout_file = trace_dir / "sealed_holdout_10pct.jsonl"
            self.assertTrue(dpo_file.exists())
            self.assertTrue(holdout_file.exists())

            dpo_lines = [ln for ln in dpo_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            hold_lines = [ln for ln in holdout_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(dpo_lines) + len(hold_lines), 36)

            for ln in dpo_lines + hold_lines:
                self.assertNotIn("\u2014", ln)
                self.assertNotIn("\u2013", ln)
                rec = json.loads(ln)
                self.assertGreaterEqual(rec["jev_lift"], 12.0)
                self.assertTrue(all(a in VALID_COACHING_ACTIONS for a in rec["chosen_decisions"]))
                expected = hashlib.sha256(f"{rec['seed_id']}:{salt}".encode()).digest()[0] % 100 < 10
                self.assertEqual(rec["holdout_sealed"], expected)

                blind_bundle = (
                    rec["system_prompt"]
                    + "\n"
                    + rec["prompt"]
                    + "\n"
                    + rec["verifier_diagnostic"]
                    + "\n"
                    + rec["coach_critique"]
                )
                for term in FORBIDDEN_SPRE_LEAK_TERMS:
                    self.assertIsNone(
                        re.search(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", blind_bundle, flags=re.IGNORECASE),
                        f"Leak term found: {term}",
                    )

    def test_or_supervisor_hook_and_cli_coaching_flag(self) -> None:
        events: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

            def do_POST(self) -> None:
                if self.path == "/api/supervisor/or_track":
                    ln = int(self.headers.get("Content-Length", "0"))
                    events.append(json.loads(self.rfile.read(ln).decode("utf-8")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            sup_url = f"http://127.0.0.1:{port}"
            p_name, p_cfg = resolve_or_preset("preset_coach_dpo")
            self.assertEqual(p_name, "preset_coach_dpo")
            self.assertEqual(p_cfg["coach_max_tokens"], 180)
            notify_or_track(
                "start",
                call_id="sp1",
                model_id="google/gemma-4-26b-a4b-it",
                preset=p_name,
                supervisor_url=sup_url,
                async_send=False,
            )
            notify_or_track(
                "finish",
                call_id="sp1",
                model_id="google/gemma-4-26b-a4b-it",
                preset=p_name,
                ok=True,
                latency_ms=27.8,
                supervisor_url=sup_url,
                async_send=False,
            )
            self.assertEqual([e["event"] for e in events], ["start", "finish"])
        finally:
            srv.shutdown()
            srv.server_close()

        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "runpod_spre_worker.py"),
                    "--coaching",
                    "--mode",
                    "offline",
                    "--episodes",
                    "4",
                    "--hub-url",
                    "local",
                    "--trace-dir",
                    td,
                    "--once",
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out_obj = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(out_obj["coaching_pairs_batch"], 4)


if __name__ == "__main__":
    unittest.main()
