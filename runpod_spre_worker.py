"""
Zero-PAT RunPod Offload Worker for SkyeQL SPRE Benchmark Hub.

Runs deterministic + optional non-frontier OpenRouter SPRE evaluations across
T1/T2/T3 and the 3 Sealed-Seed schedules (fibonacci_expand, log_expand, power_law_decay),
writes full SHA-256 passported JSONL traces onto RunPod (/workspace/skyeql_spre_traces),
and posts compact (<1 KB) KPI heartbeats to /api/worker/report.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any
import urllib.request

from spre_engine import SCHEDULES, clean_no_dashes, run_schedule_shootout, simulate_policy_run, utc_now_iso


ALLOWED_PREFIXES = ("deepseek/", "qwen/", "google/gemma-")
BLOCKED_TERMS = ("claude", "anthropic", "gpt-4", "gpt-5", "o1-", "o3-", "o4-", "openai/")
MODEL_POOL = (
    "google/gemma-4-26b-a4b-it",
    "deepseek/deepseek-v4.1-flash",
    "qwen/qwen3.8-flash",
)


def is_non_frontier_model(model_id: str) -> bool:
    low = (model_id or "").strip().lower()
    if any(b in low for b in BLOCKED_TERMS):
        return False
    return any(low.startswith(p) for p in ALLOWED_PREFIXES)


def dir_size_mb(path: Path) -> float:
    total = 0
    if path.exists():
        for f in path.glob("*"):
            if f.is_file():
                total += f.stat().st_size
    return round(total / (1024.0 * 1024.0), 4)


def count_trace_lines(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for f in path.glob("*.jsonl"):
        with open(f, "r", encoding="utf-8", errors="ignore") as rf:
            total += sum(1 for ln in rf if ln.strip())
    return total


def _optional_openrouter_probe(api_key: str, model_id: str, prompt: dict[str, str]) -> dict[str, Any]:
    if not api_key or not is_non_frontier_model(model_id):
        return {"used": False}
    payload = {
        "model": model_id,
        "temperature": 0,
        "max_tokens": 1200,
        "provider": {"data_collection": "deny"},
        "messages": [
            {"role": "system", "content": prompt["system_prompt"]},
            {"role": "user", "content": prompt["user_prompt"]},
        ],
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://runpod.io",
            "X-Title": "SkyeQL-SPRE-RunPod",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=18) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg_obj = (raw.get("choices", [{}])[0].get("message", {}) or {})
        content = (msg_obj.get("content") or msg_obj.get("reasoning") or msg_obj.get("reasoning_content") or "").strip()
        return {
            "used": True,
            "model_id": model_id,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "reply_preview": clean_no_dashes(content[:220]),
        }
    except Exception as exc:
        return {"used": False, "error": clean_no_dashes(str(exc)[:140])}


def post_report(hub_url: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    if not hub_url or hub_url.lower() == "local":
        return None
    target = hub_url.rstrip("/") + "/api/worker/report"
    data = clean_no_dashes(json.dumps(payload)).encode("utf-8")
    req = urllib.request.Request(target, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def run_one_batch(
    *,
    hub_url: str,
    worker_id: str,
    pod_type: str,
    trace_dir: Path,
    turns: int = 40,
    mode: str = "auto",
    batch_index: int = 0,
    seed: int | None = None,
) -> dict[str, Any]:
    trace_dir.mkdir(parents=True, exist_ok=True)
    api_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    effective_mode = mode
    if effective_mode == "auto":
        effective_mode = "live" if api_key else "mock"
    if effective_mode == "live" and not api_key:
        effective_mode = "mock"

    base_seed = seed if seed is not None else (int(time.time() * 100) % 900000 + 10000 + batch_index * 17)
    shootout = run_schedule_shootout(seed=base_seed, turns=turns)

    records: list[dict[str, Any]] = []
    for sched in SCHEDULES:
        rec = simulate_policy_run(tier="T3", schedule=sched, seed=base_seed, turns=turns)
        if effective_mode == "live":
            model_id = MODEL_POOL[(batch_index + len(records)) % len(MODEL_POOL)]
            rec["llm_probe"] = _optional_openrouter_probe(api_key, model_id, rec["sample_blind_prompt"])
        records.append(rec)

    trace_file = trace_dir / f"spre_eval_{datetime.now(timezone.utc).strftime('%Y%m%d')}.jsonl"
    with open(trace_file, "a", encoding="utf-8") as fh:
        for r in records:
            fh.write(clean_no_dashes(json.dumps(r, ensure_ascii=False)) + "\n")

    winner_row = shootout["comparison"][0]
    payload = {
        "worker_id": worker_id,
        "pod_type": pod_type,
        "mode": effective_mode,
        "runs_batch": len(records),
        "winner_schedule": shootout["winner"],
        "winner_score": shootout["winner_score"],
        "winner_gbr": winner_row["GBR"],
        "winner_rf": winner_row["RF"],
        "traces_saved_on_pod": count_trace_lines(trace_dir),
        "disk_mb": dir_size_mb(trace_dir),
        "openrouter_active": bool(api_key),
        "updated_utc": utc_now_iso(),
    }
    if hub_url and hub_url.lower() != "local":
        try:
            post_report(hub_url, payload)
        except Exception as exc:
            payload["report_error"] = clean_no_dashes(str(exc))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="SkyeQL SPRE Benchmark Zero-PAT RunPod Worker")
    parser.add_argument("--hub-url", default="local")
    parser.add_argument("--worker-id", default=os.environ.get("RUNPOD_POD_ID", "runpod-spre-1"))
    parser.add_argument("--pod-type", default="runpod-cpu-19c")
    parser.add_argument("--trace-dir", default="/workspace/skyeql_spre_traces")
    parser.add_argument("--turns", type=int, default=40)
    parser.add_argument("--interval", type=int, default=12)
    parser.add_argument("--mode", choices=("auto", "live", "mock"), default="auto")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    idx = 0
    trace_path = Path(args.trace_dir)
    while True:
        res = run_one_batch(
            hub_url=args.hub_url,
            worker_id=args.worker_id,
            pod_type=args.pod_type,
            trace_dir=trace_path,
            turns=args.turns,
            mode=args.mode,
            batch_index=idx,
        )
        print(json.dumps(res), flush=True)
        idx += 1
        if args.once:
            break
        time.sleep(max(1, args.interval))


if __name__ == "__main__":
    main()
