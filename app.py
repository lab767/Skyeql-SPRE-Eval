"""
SkyeQL SPRE Benchmark Hub Server (:9105)

Serves:
- Interactive SPRE 3-Schedule & 10-Channel Telemetry Dashboard (`static/index.html`)
- Blind Prompt Inspector & Tier Simulator (`POST /api/sim/run`)
- Prompt-Only (strict zero-leakage) & Full JSONL Exports (`GET /api/dataset/export?split=prompt_only|full`)
- Zero-PAT RunPod Offload Worker Endpoints (`/download/runpod_spre_worker.py`, `/api/worker/report`, `/api/workers/state`)
"""

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
from typing import Any
import urllib.parse

from spre_engine import clean_no_dashes, run_schedule_shootout, simulate_policy_run, utc_now_iso


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = Path(os.environ.get("SKYEQL_SPRE_DATA_DIR", str(BASE_DIR / "data")))
DATA_DIR.mkdir(parents=True, exist_ok=True)
RUNS_FILE = DATA_DIR / "spre_runs.jsonl"
WORKERS_FILE = DATA_DIR / "workers_state.json"
_LOCK = threading.Lock()


def record_run(run_rec: dict[str, Any]) -> None:
    line = clean_no_dashes(json.dumps(run_rec, ensure_ascii=False))
    with _LOCK:
        with open(RUNS_FILE, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def load_recent_runs(limit: int = 20) -> list[dict[str, Any]]:
    if not RUNS_FILE.exists():
        return []
    out: list[dict[str, Any]] = []
    with _LOCK:
        for ln in RUNS_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                out.append(json.loads(ln))
            except Exception:
                continue
    return list(reversed(out[-limit:]))


def _load_workers_raw() -> dict[str, Any]:
    if not WORKERS_FILE.exists():
        return {"workers": {}, "recent_feed": [], "total_runs_offloaded": 0}
    try:
        data = json.loads(WORKERS_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("workers", {})
            data.setdefault("recent_feed", [])
            data.setdefault("total_runs_offloaded", 0)
            return data
    except Exception:
        pass
    return {"workers": {}, "recent_feed": [], "total_runs_offloaded": 0}


def record_worker_report(body: dict[str, Any]) -> dict[str, Any]:
    wid = clean_no_dashes(str(body.get("worker_id") or "runpod-spre-1"))[:80]
    batch = max(0, int(body.get("runs_batch", 1) or 0))
    entry = {
        "worker_id": wid,
        "pod_type": clean_no_dashes(str(body.get("pod_type") or "runpod-cpu-19c"))[:48],
        "mode": clean_no_dashes(str(body.get("mode") or "mock"))[:24],
        "runs_batch": batch,
        "winner_schedule": clean_no_dashes(str(body.get("winner_schedule") or ""))[:48],
        "winner_score": round(float(body.get("winner_score", 0.0) or 0.0), 2),
        "winner_gbr": round(float(body.get("winner_gbr", 0.0) or 0.0), 4),
        "winner_rf": round(float(body.get("winner_rf", 0.0) or 0.0), 3),
        "coaching_pairs_certified": int(body.get("coaching_pairs_certified", 0) or 0),
        "sealed_holdout_count": int(body.get("sealed_holdout_count", 0) or 0),
        "traces_saved_on_pod": int(body.get("traces_saved_on_pod", 0) or 0),
        "disk_mb": round(float(body.get("disk_mb", 0.0) or 0.0), 4),
        "openrouter_active": bool(body.get("openrouter_active", False)),
        "updated_utc": clean_no_dashes(str(body.get("updated_utc") or utc_now_iso())),
    }
    with _LOCK:
        st = _load_workers_raw()
        prev = st["workers"].get(wid, {})
        entry["total_runs"] = int(prev.get("total_runs", 0)) + batch
        st["workers"][wid] = entry
        st["total_runs_offloaded"] = int(st.get("total_runs_offloaded", 0)) + batch
        feed = list(st.get("recent_feed") or [])
        feed.insert(0, entry)
        st["recent_feed"] = feed[:15]
        WORKERS_FILE.write_text(clean_no_dashes(json.dumps(st, indent=2, ensure_ascii=False)), encoding="utf-8")
        online = len(st["workers"])
    return {"ok": True, "workers_online": online, "worker": entry}


def get_workers_state() -> dict[str, Any]:
    with _LOCK:
        st = _load_workers_raw()
    workers = list((st.get("workers") or {}).values())
    return {
        "ok": True,
        "active_workers": workers,
        "workers_online": len(workers),
        "total_runs_offloaded": int(st.get("total_runs_offloaded", 0) or 0),
        "total_traces_on_pods": sum(int(w.get("traces_saved_on_pod", 0) or 0) for w in workers),
        "total_disk_mb": round(sum(float(w.get("disk_mb", 0.0) or 0.0) for w in workers), 4),
        "recent_feed": (st.get("recent_feed") or [])[:15],
        "updated_at": utc_now_iso(),
    }


def build_export_lines(split: str = "full", seed: int = 42019) -> list[str]:
    runs = load_recent_runs(50)
    if not runs:
        runs = [
            simulate_policy_run(tier="T1", schedule="fibonacci_expand", seed=seed),
            simulate_policy_run(tier="T2", schedule="fibonacci_expand", seed=seed),
            simulate_policy_run(tier="T3", schedule="fibonacci_expand", seed=seed),
        ]
    if split == "prompt_only":
        # Strict blind export: omit schedule names, tier hints, scores, telemetry, and pivot_turn!
        lines = []
        for r in runs:
            lines.append(
                clean_no_dashes(
                    json.dumps(
                        {
                            "record_type": "skyeql_eval13_prompt_only",
                            "task_id": r.get("task_id"),
                            "context_cap": r.get("context_cap"),
                            "prompt": r.get("sample_blind_prompt"),
                        },
                        ensure_ascii=False,
                    )
                )
            )
        return lines
    return [clean_no_dashes(json.dumps(r, ensure_ascii=False)) for r in runs]


class SpreHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_bytes(self, status: int, content_type: str, data: bytes, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status: int, payload: Any) -> None:
        raw = clean_no_dashes(json.dumps(payload, ensure_ascii=False)).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(max(0, min(length, 524_288)))
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8", errors="replace"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        if path in ("/", "/index.html"):
            html = clean_no_dashes((STATIC_DIR / "index.html").read_text(encoding="utf-8"))
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html.encode("utf-8"))
            return
        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"ok": True, "service": "Skyeql-SPRE-Eval"})
            return
        if path == "/api/state":
            recent = load_recent_runs(12)
            baseline_seed = 42019
            shootout = run_schedule_shootout(seed=baseline_seed)
            latest = recent[0] if recent else simulate_policy_run(tier="T3", schedule="fibonacci_expand", seed=baseline_seed)
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "service": "Skyeql-SPRE-Eval",
                    "latest_run": latest,
                    "shootout": shootout,
                    "recent_runs": recent,
                    "workers": get_workers_state(),
                },
            )
            return
        if path == "/api/dataset/summary":
            lines = build_export_lines("full")
            raw = ("\n".join(lines) + "\n").encode("utf-8")
            self._send_json(
                HTTPStatus.OK,
                {
                    "service": "Skyeql-SPRE-Eval",
                    "schema_version": "skyeql-spre-v1",
                    "record_count": len(lines),
                    "bytes_approx": len(raw),
                    "updated_at": utc_now_iso(),
                },
            )
            return
        if path == "/api/dataset/export":
            split = (qs.get("split") or ["full"])[0].strip().lower()
            lines = build_export_lines(split=split)
            raw = ("\n".join(lines) + "\n").encode("utf-8")
            fname = "skyeql_spre_prompt_only.jsonl" if split == "prompt_only" else "skyeql_spre_full.jsonl"
            self._send_bytes(
                HTTPStatus.OK,
                "application/x-ndjson; charset=utf-8",
                raw,
                extra={"Content-Disposition": f'attachment; filename="{fname}"'},
            )
            return
        if path == "/download/runpod_spre_worker.py":
            wp = BASE_DIR / "runpod_spre_worker.py"
            if not wp.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Worker script missing"})
                return
            raw = clean_no_dashes(wp.read_text(encoding="utf-8")).encode("utf-8")
            self._send_bytes(
                HTTPStatus.OK,
                "text/x-python; charset=utf-8",
                raw,
                extra={"Content-Disposition": 'attachment; filename="runpod_spre_worker.py"'},
            )
            return
        if path == "/api/workers/state":
            self._send_json(HTTPStatus.OK, get_workers_state())
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown route"})

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        body = self._read_json()
        if path == "/api/sim/run":
            tier = str(body.get("tier") or "T3")
            schedule = str(body.get("schedule") or "fibonacci_expand")
            seed = int(body.get("seed") or 42019)
            turns = max(20, min(120, int(body.get("turns") or 40)))
            res = simulate_policy_run(tier=tier, schedule=schedule, seed=seed, turns=turns)
            shootout = run_schedule_shootout(seed=seed, turns=turns)
            record_run(res)
            self._send_json(HTTPStatus.OK, {"ok": True, "run": res, "shootout": shootout})
            return
        if path == "/api/worker/report":
            self._send_json(HTTPStatus.OK, record_worker_report(body))
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown POST route"})


def main() -> None:
    port = int(os.environ.get("PORT", "9105"))
    srv = ThreadingHTTPServer(("0.0.0.0", port), SpreHandler)
    print(f"Skyeql-SPRE-Eval listening on http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
