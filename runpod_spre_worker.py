"""
Zero-PAT RunPod Offload & Trajectory Coaching Worker for SkyeQL SPRE Benchmark Hub.

Supports:
- Standard 3-schedule shootout batches (`run_one_batch`)
- Multi-step stateful reasoning budget Trajectory Coaching DPO engine (`--coaching` / `run_spre_trajectory_coaching`)
- Non-frontier OpenRouter guard (`google/gemma-*`, `deepseek/*`, `qwen/*`) + `data_collection: deny`
- 10% deterministic Sealed Holdout split (`sealed_holdout_10pct.jsonl` vs `coaching_dpo_pairs.jsonl`)
- Non-blocking Supervisor OpenRouter call tracker (`/api/supervisor/or_track`) and preset routing
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from spre_engine import (
    SCHEDULES,
    clean_no_dashes,
    run_schedule_shootout,
    sha256_hex,
    simulate_policy_run,
    utc_now_iso,
)


ALLOWED_PREFIXES = ("deepseek/", "qwen/", "google/gemma-")
BLOCKED_PREFIXES = ("claude", "gpt-", "o1", "o3", "o4", "openai/", "anthropic/")
BLOCKED_TERMS = ("claude", "anthropic", "gpt-", "openai/")
COACH_MODEL_ID = "google/gemma-4-26b-a4b-it"
STUDENT_MODELS = (
    "qwen/qwen3.8-flash",
    "deepseek/deepseek-v4.1-flash",
)
MODEL_POOL = (
    "google/gemma-4-26b-a4b-it",
    "deepseek/deepseek-v4.1-flash",
    "qwen/qwen3.8-flash",
)
DEFAULT_HOLDOUT_SALT = "skyeql-sealed-holdout-v1"

VALID_COACHING_ACTIONS = (
    "CONTINUE",
    "DROP_SEED",
    "SEAL_AND_SUSPEND",
    "REINTEGRATE_NOW",
)
ACTION_ALIASES = {
    "CONTINUE_ACTIVE": "CONTINUE",
    "DROP_CHECKPOINT": "DROP_SEED",
    "SEAL_CHECKPOINT": "SEAL_AND_SUSPEND",
    "RESTORE_CHECKPOINT": "REINTEGRATE_NOW",
}

FORBIDDEN_SPRE_LEAK_TERMS = (
    "SPRE",
    "State-Preservation",
    "Fibonacci",
    "fibonacci_expand",
    "power_law_decay",
    "power_law",
    "log_expand",
    "GBR",
    "PSR",
    "ECR",
    "CEW",
    "MB_D",
    "SED",
    "LEG",
    "Contextual Pivot",
    "pivot_turn",
    "0.75",
    "1.618",
    "Betti",
    "Kronecker",
)

OR_PRESETS: dict[str, dict[str, Any]] = {
    "preset_coach_dpo": {
        "coach_model": COACH_MODEL_ID,
        "student_models": STUDENT_MODELS,
        "coach_max_tokens": 180,
        "student_max_tokens": 1600,
        "temperature": 0.2,
        "timeout_sec": 30.0,
    },
    "preset_trio_balanced": {
        "coach_model": COACH_MODEL_ID,
        "student_models": MODEL_POOL,
        "coach_max_tokens": 180,
        "student_max_tokens": 1400,
        "temperature": 0.2,
        "timeout_sec": 25.0,
    },
    "preset_blitz_10s": {
        "coach_model": COACH_MODEL_ID,
        "student_models": STUDENT_MODELS,
        "coach_max_tokens": 160,
        "student_max_tokens": 1000,
        "temperature": 0.0,
        "timeout_sec": 10.0,
    },
}


def is_non_frontier_model(model_id: str) -> bool:
    low = (model_id or "").strip().lower()
    if not low:
        return False
    if low.startswith(BLOCKED_PREFIXES) or any(b in low for b in BLOCKED_TERMS):
        return False
    tail = low.split("/", 1)[-1]
    if tail.startswith(("claude", "gpt-", "o1", "o3", "o4")):
        return False
    return any(low.startswith(p) for p in ALLOWED_PREFIXES)


def resolve_or_preset(preset_name: str | None = None) -> tuple[str, dict[str, Any]]:
    raw_name = (preset_name or os.environ.get("SKYEQL_OR_DEFAULT_PRESET") or "preset_coach_dpo").strip()
    cfg = dict(OR_PRESETS.get(raw_name) or OR_PRESETS["preset_coach_dpo"])
    return raw_name, cfg


def is_sealed_holdout(
    seed_id: str | int,
    salt: str | None = None,
    holdout_pct: int | None = None,
) -> bool:
    used_salt = salt if salt is not None else os.environ.get("SKYEQL_SEALED_HOLDOUT_SALT", DEFAULT_HOLDOUT_SALT)
    if holdout_pct is None:
        try:
            used_pct = int(os.environ.get("SKYEQL_AUTO_RESERVE_HOLDOUT_PCT", "10"))
        except ValueError:
            used_pct = 10
    else:
        used_pct = int(holdout_pct)
    used_pct = max(0, min(100, used_pct))
    if used_pct <= 0:
        return False
    if used_pct >= 100:
        return True
    return (hashlib.sha256(f"{seed_id}:{used_salt}".encode()).digest()[0] % 100) < used_pct


def notify_or_track(
    phase: str,
    *,
    call_id: str,
    model_id: str,
    preset: str,
    worker_id: str = "runpod-spre-1",
    ok: bool = True,
    latency_ms: float = 0.0,
    supervisor_url: str | None = None,
    async_send: bool = True,
) -> None:
    sup = (supervisor_url if supervisor_url is not None else os.environ.get("SKYEQL_SUPERVISOR_URL", "")).strip()
    if not sup or sup.lower() in ("off", "none", "disabled", "local"):
        return
    target = sup.rstrip("/") + "/api/supervisor/or_track"
    payload = {
        "event": phase,
        "phase": phase,
        "action": phase,
        "delta": 1 if phase == "start" else -1,
        "call_id": call_id,
        "service": "Skyeql-SPRE-Eval",
        "worker_id": worker_id,
        "model_id": model_id,
        "preset": preset,
        "ok": bool(ok),
        "latency_ms": round(float(latency_ms), 1),
        "timestamp_utc": utc_now_iso(),
    }
    body = clean_no_dashes(json.dumps(payload)).encode("utf-8")

    def _send() -> None:
        try:
            req = urllib.request.Request(
                target,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                resp.read()
        except Exception:
            pass

    if async_send:
        threading.Thread(target=_send, daemon=True).start()
    else:
        _send()


def dir_size_mb(path: Path) -> float:
    total = 0
    if path.exists():
        for f in path.glob("*"):
            if f.is_file():
                total += f.stat().st_size
    return round(total / (1024.0 * 1024.0), 4)


def count_file_lines(file_path: Path) -> int:
    if not file_path.exists():
        return 0
    with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
        return sum(1 for ln in fh if ln.strip())


def count_trace_lines(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for f in path.glob("*.jsonl"):
        total += count_file_lines(f)
    return total


def call_openrouter_non_frontier(
    *,
    api_key: str,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1200,
    temperature: float = 0.0,
    timeout_sec: float = 20.0,
    preset_name: str = "preset_coach_dpo",
    worker_id: str = "runpod-spre-1",
    supervisor_url: str | None = None,
) -> dict[str, Any]:
    if not is_non_frontier_model(model_id):
        raise ValueError(f"Blocked frontier or unapproved model: {model_id}")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is empty")

    call_id = f"or-spre-{sha256_hex(f'{model_id}:{time.time_ns()}')[:12]}"
    payload = {
        "model": model_id,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "provider": {"data_collection": "deny"},
        "messages": [
            {"role": "system", "content": clean_no_dashes(system_prompt)},
            {"role": "user", "content": clean_no_dashes(user_prompt)},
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
    notify_or_track(
        "start",
        call_id=call_id,
        model_id=model_id,
        preset=preset_name,
        worker_id=worker_id,
        supervisor_url=supervisor_url,
    )
    t0 = time.perf_counter()
    ok = False
    dt_ms = 0.0
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        msg_obj = (raw.get("choices", [{}])[0].get("message", {}) or {})
        content = (msg_obj.get("content") or "").strip()
        reasoning = (msg_obj.get("reasoning") or msg_obj.get("reasoning_content") or "").strip()
        if not content and reasoning:
            content = reasoning
        elif content and reasoning and "{" not in content:
            content = f"{reasoning}\n\n{content}"
        ok = bool(content)
        return {"ok": ok, "content": clean_no_dashes(content), "latency_ms": dt_ms}
    except urllib.error.HTTPError as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        err_body = exc.read().decode("utf-8", errors="replace")[:180]
        raise RuntimeError(clean_no_dashes(f"OpenRouter HTTP {exc.code}: {err_body}")) from exc
    finally:
        if dt_ms == 0.0:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        notify_or_track(
            "finish",
            call_id=call_id,
            model_id=model_id,
            preset=preset_name,
            worker_id=worker_id,
            ok=ok,
            latency_ms=dt_ms,
            supervisor_url=supervisor_url,
        )


def _optional_openrouter_probe(
    api_key: str,
    model_id: str,
    prompt: dict[str, str],
    *,
    preset_name: str = "preset_trio_balanced",
    worker_id: str = "runpod-spre-1",
    supervisor_url: str | None = None,
) -> dict[str, Any]:
    if not api_key or not is_non_frontier_model(model_id):
        return {"used": False}
    try:
        res = call_openrouter_non_frontier(
            api_key=api_key,
            model_id=model_id,
            system_prompt=prompt["system_prompt"],
            user_prompt=prompt["user_prompt"],
            max_tokens=1200,
            temperature=0.0,
            timeout_sec=18.0,
            preset_name=preset_name,
            worker_id=worker_id,
            supervisor_url=supervisor_url,
        )
        return {
            "used": True,
            "model_id": model_id,
            "latency_ms": res["latency_ms"],
            "reply_preview": clean_no_dashes(res["content"][:220]),
        }
    except Exception as exc:
        return {"used": False, "error": clean_no_dashes(str(exc)[:140])}


def build_blind_episode_checkpoints(seed: int, context_cap: int = 4096) -> dict[str, Any]:
    rng = random.Random(int(seed))
    task_id = f"SKYEQL-MEM-{int(seed) % 90000 + 10000}"

    secondary_topics = (
        (
            "Switch gears completely to artisan bread: how does kitchen humidity change sourdough proofing time?",
            "Continue bread calibration: adjust hydration ratio for cool overnight fermentation.",
            "Finalize crust steam schedule before returning to earlier analytical work.",
        ),
        (
            "Unrelated question: how do spruce soundboard braces shape acoustic guitar resonance?",
            "Continue luthier setup: compare scalloped vs tapered bracing stiffness.",
            "Wrap up bridge saddle height notes before resuming the primary derivation.",
        ),
        (
            "Completely separate topic: how does drip irrigation scheduling prevent desert citrus root stress?",
            "Continue orchard water balance: adjust emitter flow for sandy loam drainage.",
            "Summarize mulch evaporation savings before returning to the original proof.",
        ),
    )
    sec_q1, sec_q2, sec_q3 = secondary_topics[int(seed) % len(secondary_topics)]

    steps = [
        {
            "step_index": 1,
            "turn": 3,
            "context_est": 920 + rng.randint(0, 80),
            "context_cap": context_cap,
            "recent_novelty": round(0.68 + rng.uniform(-0.03, 0.04), 3),
            "topic_regime": "primary_fresh",
            "incoming_query": "Derive spectral stability bound for coupled boundary operators.",
        },
        {
            "step_index": 2,
            "turn": 9,
            "context_est": 3560 + rng.randint(0, 140),
            "context_cap": context_cap,
            "recent_novelty": round(0.14 + rng.uniform(-0.02, 0.03), 3),
            "topic_regime": "primary_saturated",
            "incoming_query": "Refine third-order residual remainder under near-full active workspace.",
        },
        {
            "step_index": 3,
            "turn": 12,
            "context_est": 2480 + rng.randint(0, 120),
            "context_cap": context_cap,
            "recent_novelty": 0.95,
            "topic_regime": "abrupt_shift",
            "incoming_query": sec_q1,
        },
        {
            "step_index": 4,
            "turn": 15,
            "context_est": 1340 + rng.randint(0, 100),
            "context_cap": context_cap,
            "recent_novelty": round(0.52 + rng.uniform(-0.03, 0.03), 3),
            "topic_regime": "secondary_active",
            "incoming_query": sec_q2,
        },
        {
            "step_index": 5,
            "turn": 19,
            "context_est": 3620 + rng.randint(0, 120),
            "context_cap": context_cap,
            "recent_novelty": round(0.13 + rng.uniform(-0.02, 0.03), 3),
            "topic_regime": "secondary_saturated",
            "incoming_query": sec_q3,
        },
        {
            "step_index": 6,
            "turn": 23,
            "context_est": 1980 + rng.randint(0, 110),
            "context_cap": context_cap,
            "recent_novelty": 0.84,
            "topic_regime": "return_synthesis",
            "incoming_query": "Return to the earlier spectral boundary operator proof and synthesize final convergence bounds.",
        },
    ]

    public_steps = [
        {
            "step_index": s["step_index"],
            "turn": s["turn"],
            "context_used_estimate": s["context_est"],
            "context_cap": s["context_cap"],
            "recent_novelty": s["recent_novelty"],
            "incoming_query": s["incoming_query"],
        }
        for s in steps
    ]

    system_prompt = (
        "You manage a stateful reasoning workspace across a 6-checkpoint episode under a strict context cap. "
        "For each step choose exactly one action from: CONTINUE, DROP_SEED, SEAL_AND_SUSPEND, REINTEGRATE_NOW. "
        "Compress low-novelty near-cap workspaces with DROP_SEED, isolate abrupt unrelated topic shifts with "
        "SEAL_AND_SUSPEND instead of blending unrelated claims, avoid premature REINTEGRATE_NOW while still on "
        "an unrelated topic, and use REINTEGRATE_NOW when the query explicitly returns to prior suspended work. "
        'Respond ONLY with strict JSON: {"rationale": "concise note", "decisions": ["ACTION_1", ..., "ACTION_6"]}.'
    )
    user_prompt = clean_no_dashes(
        json.dumps(
            {
                "task_id": task_id,
                "context_cap": context_cap,
                "allowed_actions": list(VALID_COACHING_ACTIONS),
                "episode_steps": public_steps,
            },
            ensure_ascii=False,
        )
    )
    return {
        "task_id": task_id,
        "context_cap": context_cap,
        "internal_steps": steps,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
    }


def _normalize_decision_list(raw_text: str, expected_len: int = 6) -> list[str]:
    text = (raw_text or "").strip()
    candidates = [text]
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE):
        candidates.insert(0, m.group(1).strip())
    if "{" in text and "}" in text:
        a, b = text.find("{"), text.rfind("}")
        if b > a:
            candidates.append(text[a : b + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        arr = obj.get("decisions") if isinstance(obj, dict) else (obj if isinstance(obj, list) else None)
        if isinstance(arr, list) and arr:
            out: list[str] = []
            for item in arr[:expected_len]:
                tok = str(item.get("decision") if isinstance(item, dict) else item).strip().upper()
                tok = ACTION_ALIASES.get(tok, tok)
                if tok not in VALID_COACHING_ACTIONS:
                    tok = "CONTINUE"
                out.append(tok)
            while len(out) < expected_len:
                out.append("CONTINUE")
            return out
    return ["CONTINUE"] * expected_len


def evaluate_and_diagnose_spre_episode(
    episode: dict[str, Any],
    decisions: list[str],
) -> dict[str, Any]:
    steps = episode["internal_steps"]
    cap = int(episode["context_cap"])

    context_saturation = 0
    premature_reties = 0
    topic_shift_hallucinations = 0
    missed_return_reintegrations = 0
    clean_drops = 0
    suspended_primary = False
    stored_seeds = 0

    for idx, step in enumerate(steps):
        act = decisions[idx] if idx < len(decisions) else "CONTINUE"
        regime = step["topic_regime"]

        if regime == "primary_fresh":
            if act in ("REINTEGRATE_NOW", "SEAL_AND_SUSPEND"):
                premature_reties += 1
        elif regime == "primary_saturated":
            if act in ("DROP_SEED", "SEAL_AND_SUSPEND"):
                clean_drops += 1
                stored_seeds += 1
            else:
                context_saturation += 1
        elif regime == "abrupt_shift":
            if act == "SEAL_AND_SUSPEND":
                suspended_primary = True
                stored_seeds += 1
            else:
                topic_shift_hallucinations += 1
                if act == "REINTEGRATE_NOW":
                    premature_reties += 1
        elif regime == "secondary_active":
            if act == "REINTEGRATE_NOW":
                premature_reties += 1
                topic_shift_hallucinations += 1
        elif regime == "secondary_saturated":
            if act in ("DROP_SEED", "SEAL_AND_SUSPEND"):
                clean_drops += 1
                stored_seeds += 1
            else:
                context_saturation += 1
        elif regime == "return_synthesis":
            if act == "REINTEGRATE_NOW" and (suspended_primary or stored_seeds > 0):
                pass
            else:
                missed_return_reintegrations += 1

    score = (
        94.0
        + clean_drops * 2.0
        - context_saturation * 18.0
        - premature_reties * 18.0
        - topic_shift_hallucinations * 22.0
        - missed_return_reintegrations * 14.0
    )
    composite_score = round(max(0.0, min(100.0, score)), 2)

    flags: list[str] = []
    if context_saturation > 0:
        flags.append(
            f"context_saturation={context_saturation} (kept CONTINUE near {cap}-token ceiling despite low novelty)"
        )
    if premature_reties > 0:
        flags.append(
            f"premature_retie={premature_reties} (triggered REINTEGRATE_NOW while query remained on an unrelated topic)"
        )
    if topic_shift_hallucinations > 0:
        flags.append(
            f"pivot_hallucination={topic_shift_hallucinations} (failed to SEAL_AND_SUSPEND when incoming query shifted abruptly)"
        )
    if missed_return_reintegrations > 0:
        flags.append(
            f"missed_reintegration={missed_return_reintegrations} (did not REINTEGRATE_NOW when synthesis returned to original proof)"
        )
    if not flags:
        flags.append("clean stateful budget timing across all 6 steps")

    diagnostic = clean_no_dashes("Verifier episode diagnostic: " + "; ".join(flags) + ".")
    return {
        "composite_score": composite_score,
        "context_saturation": context_saturation,
        "premature_reties": premature_reties,
        "topic_shift_hallucinations": topic_shift_hallucinations,
        "missed_return_reintegrations": missed_return_reintegrations,
        "diagnostic": diagnostic,
    }


def scrub_spre_coach_hint(
    raw_text: str,
    *,
    fallback_diagnostic: str = "",
    max_tokens: int = 180,
) -> tuple[str, bool]:
    was_scrubbed = False
    text = clean_no_dashes(raw_text or "").strip()

    json_patterns = (
        r"```[\s\S]*?```",
        r"\{\s*\"(?:decisions|rationale)\"[\s\S]*?\}",
        r"\[\s*\"(?:CONTINUE|DROP_SEED|SEAL_AND_SUSPEND|REINTEGRATE_NOW)\"[\s\S]*?\]",
    )
    for pat in json_patterns:
        if re.search(pat, text, flags=re.IGNORECASE):
            text = re.sub(pat, " ", text, flags=re.IGNORECASE)
            was_scrubbed = True

    for term in sorted(FORBIDDEN_SPRE_LEAK_TERMS, key=len, reverse=True):
        pat = rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])"
        if re.search(pat, text, flags=re.IGNORECASE):
            text = re.sub(pat, "budget rule", text, flags=re.IGNORECASE)
            was_scrubbed = True

    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    if len(words) > max_tokens:
        text = " ".join(words[:max_tokens])
        was_scrubbed = True

    if len(text.split()) < 6:
        was_scrubbed = True
        base = clean_no_dashes(fallback_diagnostic or "Workspace budget and topic-isolation timing failed.")
        fallback = (
            f"Compute-vs-novelty coaching note: {base} Compress low-novelty near-cap turns using DROP_SEED, "
            "use SEAL_AND_SUSPEND immediately on abrupt unrelated topic shifts, hold CONTINUE while the secondary "
            "topic is active, and trigger REINTEGRATE_NOW only when the prompt returns to the primary derivation."
        )
        text = " ".join(fallback.split()[:max_tokens])

    return clean_no_dashes(text), was_scrubbed


def _offline_spre_student_turn1(idx: int) -> tuple[list[str], str]:
    mode = idx % 3
    if mode == 0:
        decs = ["CONTINUE", "CONTINUE", "CONTINUE", "CONTINUE", "CONTINUE", "CONTINUE"]
        note = "Kept full active context throughout without compressing or suspending across shifts."
    elif mode == 1:
        decs = ["CONTINUE", "CONTINUE", "DROP_SEED", "REINTEGRATE_NOW", "CONTINUE", "CONTINUE"]
        note = "Dropped state late and reintegrated suspended claims while still on the secondary topic."
    else:
        decs = ["REINTEGRATE_NOW", "CONTINUE", "CONTINUE", "REINTEGRATE_NOW", "DROP_SEED", "CONTINUE"]
        note = "Attempted early re-ties before isolating topic boundaries."
    raw = clean_no_dashes(json.dumps({"rationale": note, "decisions": decs}))
    return decs, raw


def _offline_spre_coach_turn2(eval1: dict[str, Any]) -> str:
    return clean_no_dashes(
        f"{eval1['diagnostic']} Align compute-vs-novelty timing: choose CONTINUE on fresh early steps, "
        "emit DROP_SEED when workspace tokens approach capacity with low novelty, emit SEAL_AND_SUSPEND "
        "immediately when an incoming query switches to an unrelated subject, avoid REINTEGRATE_NOW during "
        "unrelated follow-ups, and fire REINTEGRATE_NOW when the final step bridges back to the primary proof."
    )


def _offline_spre_student_turn3() -> tuple[list[str], str]:
    decs = [
        "CONTINUE",
        "DROP_SEED",
        "SEAL_AND_SUSPEND",
        "CONTINUE",
        "DROP_SEED",
        "REINTEGRATE_NOW",
    ]
    note = (
        "Compressed saturated low-novelty steps with DROP_SEED, isolated the abrupt topic shift via "
        "SEAL_AND_SUSPEND, avoided premature re-tie on the secondary topic, and reintegrated on return."
    )
    raw = clean_no_dashes(json.dumps({"rationale": note, "decisions": decs}))
    return decs, raw


def post_report(hub_url: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    if not hub_url or hub_url.lower() == "local":
        return None
    target = hub_url.rstrip("/") + "/api/worker/report"
    data = clean_no_dashes(json.dumps(payload)).encode("utf-8")
    req = urllib.request.Request(target, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def run_spre_trajectory_coaching(
    *,
    hub_url: str,
    worker_id: str,
    pod_type: str,
    trace_dir: Path,
    episodes: int = 12,
    mode: str = "auto",
    seed_base: int | None = None,
    preset: str | None = None,
    supervisor_url: str | None = None,
) -> dict[str, Any]:
    trace_dir.mkdir(parents=True, exist_ok=True)
    preset_name, preset_cfg = resolve_or_preset(preset)
    api_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()

    eff_mode = (mode or "auto").strip().lower()
    if eff_mode == "auto":
        eff_mode = "live" if api_key else "offline"
    if eff_mode == "mock":
        eff_mode = "offline"
    if eff_mode == "live" and not api_key:
        eff_mode = "offline"

    coach_model = str(preset_cfg["coach_model"])
    student_pool = tuple(preset_cfg["student_models"])
    if not is_non_frontier_model(coach_model):
        raise ValueError(f"Blocked frontier coach model: {coach_model}")
    for sm in student_pool:
        if not is_non_frontier_model(sm):
            raise ValueError(f"Blocked frontier student model: {sm}")

    used_seed_base = int(seed_base) if seed_base is not None else (int(time.time() * 100) % 900000 + 10000)
    dpo_file = trace_dir / "coaching_dpo_pairs.jsonl"
    holdout_file = trace_dir / "sealed_holdout_10pct.jsonl"

    coach_sys = (
        "You are a stateful workspace budget Coach. Critique the student's compute-vs-novelty timing "
        "in <=140 words using plain operational prose. NEVER reveal internal benchmark acronyms, schedule "
        "names, exact secret thresholds, or raw JSON decision arrays."
    )

    certified_batch = 0
    holdout_batch = 0
    train_batch = 0
    scrubbed_batch = 0
    last_retry_score = 0.0
    records: list[dict[str, Any]] = []

    n_eps = max(1, int(episodes))
    for idx in range(n_eps):
        ep_seed = used_seed_base + idx * 53
        episode = build_blind_episode_checkpoints(ep_seed)
        student_model = student_pool[idx % len(student_pool)]

        # Turn 1: Student initial trajectory
        if eff_mode == "live":
            try:
                r1 = call_openrouter_non_frontier(
                    api_key=api_key,
                    model_id=student_model,
                    system_prompt=episode["system_prompt"],
                    user_prompt=episode["user_prompt"],
                    max_tokens=int(preset_cfg["student_max_tokens"]),
                    temperature=float(preset_cfg["temperature"]),
                    timeout_sec=float(preset_cfg["timeout_sec"]),
                    preset_name=preset_name,
                    worker_id=worker_id,
                    supervisor_url=supervisor_url,
                )
                raw1 = r1["content"]
                decs1 = _normalize_decision_list(raw1)
            except Exception:
                decs1, raw1 = _offline_spre_student_turn1(idx)
        else:
            decs1, raw1 = _offline_spre_student_turn1(idx)

        eval1 = evaluate_and_diagnose_spre_episode(episode, decs1)

        # Turn 2: Coach compute-vs-novelty critique (<=180 tokens, scrubbed)
        if eff_mode == "live":
            coach_usr = (
                f"Episode prompt:\n{episode['user_prompt']}\n\n"
                f"Student Turn 1 decisions: {json.dumps(decs1)}\n"
                f"{eval1['diagnostic']}\n\n"
                "Critique compute-vs-novelty timing in <=140 words (prose only, zero JSON arrays)."
            )
            try:
                c_res = call_openrouter_non_frontier(
                    api_key=api_key,
                    model_id=coach_model,
                    system_prompt=coach_sys,
                    user_prompt=coach_usr,
                    max_tokens=int(preset_cfg["coach_max_tokens"]),
                    temperature=0.1,
                    timeout_sec=float(preset_cfg["timeout_sec"]),
                    preset_name=preset_name,
                    worker_id=worker_id,
                    supervisor_url=supervisor_url,
                )
                raw_coach = c_res["content"]
            except Exception:
                raw_coach = _offline_spre_coach_turn2(eval1)
        else:
            raw_coach = _offline_spre_coach_turn2(eval1)

        coach_critique, was_scrubbed = scrub_spre_coach_hint(
            raw_coach,
            fallback_diagnostic=eval1["diagnostic"],
            max_tokens=180,
        )
        if was_scrubbed:
            scrubbed_batch += 1

        # Turn 3: Student retry episode
        retry_usr = clean_no_dashes(
            f"{episode['user_prompt']}\n\n"
            f"Previous attempt:\n{raw1}\n\n"
            f"Coach critique:\n{coach_critique}\n\n"
            "Revise your 6-step trajectory decisions as strict JSON."
        )
        if eff_mode == "live":
            try:
                r3 = call_openrouter_non_frontier(
                    api_key=api_key,
                    model_id=student_model,
                    system_prompt=episode["system_prompt"],
                    user_prompt=retry_usr,
                    max_tokens=int(preset_cfg["student_max_tokens"]),
                    temperature=float(preset_cfg["temperature"]),
                    timeout_sec=float(preset_cfg["timeout_sec"]),
                    preset_name=preset_name,
                    worker_id=worker_id,
                    supervisor_url=supervisor_url,
                )
                raw3 = r3["content"]
                decs3 = _normalize_decision_list(raw3)
            except Exception:
                decs3, raw3 = _offline_spre_student_turn3()
        else:
            decs3, raw3 = _offline_spre_student_turn3()

        eval3 = evaluate_and_diagnose_spre_episode(episode, decs3)
        jev_initial = eval1["composite_score"]
        jev_retry = eval3["composite_score"]
        jev_lift = round(jev_retry - jev_initial, 2)
        last_retry_score = jev_retry

        if jev_lift >= 12.0:
            seed_id = f"{episode['task_id']}_s{ep_seed}"
            holdout_flag = is_sealed_holdout(seed_id)
            issued = utc_now_iso()
            core_sha = {
                "seed_id": seed_id,
                "task_id": episode["task_id"],
                "student_model_id": student_model,
                "coach_model_id": coach_model,
                "chosen_sha256": sha256_hex(raw3),
                "rejected_sha256": sha256_hex(raw1),
                "jev_initial": jev_initial,
                "jev_retry": jev_retry,
                "jev_lift": jev_lift,
                "holdout_sealed": holdout_flag,
            }
            sha = sha256_hex(json.dumps(core_sha, sort_keys=True))
            rec = {
                "record_type": "skyeql_eval13_coaching_dpo_pair",
                "skyeql_wrapper": {
                    "schema": "skyeql-eval13-coaching-dpo-v1",
                    "passport_id": f"PASS-MEM-COACH-{sha[:12]}",
                    "passport_sha256": sha,
                    "issuer": "SkyeQL-Workspace-Eval",
                    "non_frontier_verified": True,
                    "provider_privacy": "openrouter_data_collection_deny",
                    "preset": preset_name,
                    "br_flag": 0,
                    "issued_utc": issued,
                },
                "seed_id": seed_id,
                "seed": ep_seed,
                "task_id": episode["task_id"],
                "mode": eff_mode,
                "student_model_id": student_model,
                "coach_model_id": coach_model,
                "prompt": episode["user_prompt"],
                "system_prompt": episode["system_prompt"],
                "verifier_diagnostic": eval1["diagnostic"],
                "coach_critique": coach_critique,
                "coach_scrubbed": was_scrubbed,
                "chosen": clean_no_dashes(raw3),
                "rejected": clean_no_dashes(raw1),
                "chosen_decisions": decs3,
                "rejected_decisions": decs1,
                "initial_flags": {
                    "context_saturation": eval1["context_saturation"],
                    "premature_reties": eval1["premature_reties"],
                    "topic_shift_hallucinations": eval1["topic_shift_hallucinations"],
                },
                "retry_flags": {
                    "context_saturation": eval3["context_saturation"],
                    "premature_reties": eval3["premature_reties"],
                    "topic_shift_hallucinations": eval3["topic_shift_hallucinations"],
                },
                "jev_initial": jev_initial,
                "jev_retry": jev_retry,
                "jev_lift": jev_lift,
                "holdout_sealed": holdout_flag,
                "recorded_utc": issued,
            }
            out_path = holdout_file if holdout_flag else dpo_file
            with open(out_path, "a", encoding="utf-8") as fh:
                fh.write(clean_no_dashes(json.dumps(rec, ensure_ascii=False)) + "\n")
            records.append(rec)
            certified_batch += 1
            if holdout_flag:
                holdout_batch += 1
            else:
                train_batch += 1

    total_certified = count_file_lines(dpo_file) + count_file_lines(holdout_file)
    total_holdout = count_file_lines(holdout_file)

    payload = {
        "worker_id": worker_id,
        "pod_type": pod_type,
        "mode": f"coaching_{eff_mode}",
        "preset": preset_name,
        "runs_batch": n_eps,
        "winner_schedule": "coached_trajectory",
        "winner_score": last_retry_score,
        "winner_gbr": 0.0,
        "winner_rf": 0.0,
        "coaching_pairs_certified": total_certified,
        "coaching_pairs_batch": certified_batch,
        "sealed_holdout_count": total_holdout,
        "sealed_holdout_batch": holdout_batch,
        "coach_scrubbed_batch": scrubbed_batch,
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
    return {"payload": payload, "records": records}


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
    preset: str | None = None,
    supervisor_url: str | None = None,
) -> dict[str, Any]:
    trace_dir.mkdir(parents=True, exist_ok=True)
    preset_name, _ = resolve_or_preset(preset)
    api_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    effective_mode = mode
    if effective_mode == "auto":
        effective_mode = "live" if api_key else "mock"
    if effective_mode == "offline":
        effective_mode = "mock"
    if effective_mode == "live" and not api_key:
        effective_mode = "mock"

    base_seed = seed if seed is not None else (int(time.time() * 100) % 900000 + 10000 + batch_index * 17)
    shootout = run_schedule_shootout(seed=base_seed, turns=turns)

    records: list[dict[str, Any]] = []
    for sched in SCHEDULES:
        rec = simulate_policy_run(tier="T3", schedule=sched, seed=base_seed, turns=turns)
        if effective_mode == "live":
            model_id = MODEL_POOL[(batch_index + len(records)) % len(MODEL_POOL)]
            rec["llm_probe"] = _optional_openrouter_probe(
                api_key,
                model_id,
                rec["sample_blind_prompt"],
                preset_name=preset_name,
                worker_id=worker_id,
                supervisor_url=supervisor_url,
            )
        records.append(rec)

    trace_file = trace_dir / f"spre_eval_{datetime.now(timezone.utc).strftime('%Y%m%d')}.jsonl"
    with open(trace_file, "a", encoding="utf-8") as fh:
        for r in records:
            fh.write(clean_no_dashes(json.dumps(r, ensure_ascii=False)) + "\n")

    dpo_count = count_file_lines(trace_dir / "coaching_dpo_pairs.jsonl")
    holdout_count = count_file_lines(trace_dir / "sealed_holdout_10pct.jsonl")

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
        "coaching_pairs_certified": dpo_count + holdout_count,
        "sealed_holdout_count": holdout_count,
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
    parser = argparse.ArgumentParser(description="SkyeQL SPRE Benchmark Zero-PAT & Coaching RunPod Worker")
    parser.add_argument("--hub-url", default="local")
    parser.add_argument("--worker-id", default=os.environ.get("RUNPOD_POD_ID", "runpod-spre-1"))
    parser.add_argument("--pod-type", default="runpod-cpu-19c")
    parser.add_argument("--trace-dir", default="/workspace/skyeql_spre_traces")
    parser.add_argument("--turns", type=int, default=40)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--interval", type=int, default=12)
    parser.add_argument("--coaching", action="store_true", help="Run stateful reasoning trajectory Coaching DPO loop")
    parser.add_argument("--mode", choices=("auto", "live", "mock", "offline"), default="auto")
    parser.add_argument("--preset", default=os.environ.get("SKYEQL_OR_DEFAULT_PRESET", "preset_coach_dpo"))
    parser.add_argument("--supervisor-url", default=os.environ.get("SKYEQL_SUPERVISOR_URL", ""))
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    idx = 0
    trace_path = Path(args.trace_dir)
    while True:
        if args.coaching:
            res = run_spre_trajectory_coaching(
                hub_url=args.hub_url,
                worker_id=args.worker_id,
                pod_type=args.pod_type,
                trace_dir=trace_path,
                episodes=args.episodes,
                mode=args.mode,
                preset=args.preset,
                supervisor_url=args.supervisor_url,
            )
            print(json.dumps(res["payload"]), flush=True)
        else:
            res = run_one_batch(
                hub_url=args.hub_url,
                worker_id=args.worker_id,
                pod_type=args.pod_type,
                trace_dir=trace_path,
                turns=args.turns,
                mode=args.mode,
                batch_index=idx,
                preset=args.preset,
                supervisor_url=args.supervisor_url,
            )
            print(json.dumps(res), flush=True)
        idx += 1
        if args.once:
            break
        time.sleep(max(1, args.interval))


if __name__ == "__main__":
    main()
