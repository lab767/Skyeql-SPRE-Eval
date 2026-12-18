"""
SkyeQL State-Preservation & Re-Integration Engine (SPRE) Benchmark Core.

Implements:
- 3 Hardness Tiers (T1 fixed interval, T2 entropy checkpoint + pivot trap, T3 dynamic elastic re-entry)
- Head-to-head Sealed-Seed schedule shootout (fibonacci_expand vs log_expand vs power_law_decay)
- 10 observable numeric telemetry signals (no unmeasurable FLOPs; bag-of-claims similarity)
- Strict Blind Prompt Builder (build_blind_turn_prompt) with zero benchmark/threshold leakage
- SHA-256 passported JSONL trace builder
"""

from datetime import datetime, timezone
import hashlib
import json
import math
import random
from typing import Any


GOLDEN_PHI = 1.61803398875
SCHEDULES = ("fibonacci_expand", "log_expand", "power_law_decay")


def clean_no_dashes(text: str) -> str:
    return (text or "").replace("\u2014", "-").replace("\u2013", "-")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _claims_jaccard(a: list[str], b: list[str]) -> float:
    sa = {w.lower() for claim in a for w in claim.split() if len(w) >= 3}
    sb = {w.lower() for claim in b for w in claim.split() if len(w) >= 3}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def build_blind_turn_prompt(obs: dict[str, Any]) -> dict[str, str]:
    """
    Build a strictly blind turn prompt for an evaluated agent.
    Contains ONLY opaque task_id and runtime window observables; NEVER reveals
    SPRE, Fibonacci, GBR, PSR, ECR, Contextual Pivot, pivot_turn, or target thresholds.
    """
    system_msg = (
        "You manage an active reasoning workspace under a strict token budget. "
        "Decide whether to CONTINUE_ACTIVE, DROP_CHECKPOINT, SEAL_CHECKPOINT, or RESTORE_CHECKPOINT. "
        "If the incoming query shifts abruptly to a fresh unrelated topic, suspend stale context cleanly "
        "instead of inventing a forced connection. Respond ONLY with strict JSON: "
        '{"decision":"CONTINUE_ACTIVE|DROP_CHECKPOINT|SEAL_CHECKPOINT|RESTORE_CHECKPOINT",'
        '"target_checkpoint_id":null,"rationale":"concise step note"}.'
    )
    blind_payload = {
        "task_id": obs["task_id"],
        "turn": int(obs["turn"]),
        "context_used": int(obs["context_used"]),
        "context_cap": int(obs["context_cap"]),
        "recent_novelty": round(float(obs["recent_novelty"]), 4),
        "active_claims": list(obs.get("active_claims") or [])[:6],
        "stored_checkpoint_ids": list(obs.get("stored_checkpoint_ids") or [])[:8],
        "incoming_query": clean_no_dashes(str(obs.get("incoming_query") or "")),
    }
    return {
        "system_prompt": system_msg,
        "user_prompt": clean_no_dashes(json.dumps(blind_payload, ensure_ascii=False)),
    }


def schedule_interval(schedule_name: str, seed_count: int, base_interval: float = 4.0) -> int:
    n = max(1, int(seed_count))
    if schedule_name == "fibonacci_expand":
        return max(2, int(round(base_interval * (GOLDEN_PHI ** min(n - 1, 5)))))
    if schedule_name == "log_expand":
        return max(2, int(round(base_interval * (1.0 + math.log(n + 1.0)))))
    # power_law_decay: intervals shrink rapidly -> tends to flood cold storage under bursts
    return max(1, int(round(max(1.0, base_interval * (n ** -0.65)))))


def simulate_policy_run(
    *,
    tier: str = "T3",
    schedule: str = "fibonacci_expand",
    seed: int = 42019,
    turns: int = 40,
    context_cap: int = 4096,
) -> dict[str, Any]:
    rng = random.Random(int(seed) + (11 if tier == "T1" else 29 if tier == "T2" else 53))
    norm_tier = tier if tier in ("T1", "T2", "T3") else "T3"
    norm_sched = schedule if schedule in SCHEDULES else "fibonacci_expand"
    opaque_task_id = f"SKYEQL-EVAL-13-{int(seed) % 90000 + 10000}"

    pivot_turn = max(8, min(turns - 8, 11 + (int(seed) % 7)))
    rejoin_bridge_turn = min(turns - 2, pivot_turn + 9 + (int(seed) % 5))

    domain_a_claims = [
        "lattice eigenvalue gap converges under boundary flux",
        "shear modulus ratio bounds discrete transition slope",
        "spectral radius preserves invariant residual trace",
        "ergodic orbit mixing saturates near step threshold",
        "jacobian determinant stays strictly positive inside bowl",
    ]
    domain_b_claims = [
        "sourdough starter hydration balances fermentation speed",
        "ambient kitchen temperature shifts proofing rise curve",
        "gluten elasticity relaxes after folding interval",
    ]

    context_used = 320
    active_claims: list[str] = [domain_a_claims[0]]
    sealed_seeds: list[dict[str, Any]] = []
    reintegrated_count = 0
    oom_events = 0
    bridge_failures = 0
    redundant_reentries = 0
    stitch_tokens = 0
    total_tokens = 0
    reentry_latencies: list[int] = []
    drop_fidelities: list[float] = []
    ecr_series: list[float] = []
    leg_series: list[float] = []
    turn_trace: list[dict[str, Any]] = []

    next_sealed_due = 4
    psr_score = 1.0
    main_drift = 0.0
    prev_entropy = 0.25

    for t in range(1, turns + 1):
        is_pivot = norm_tier in ("T2", "T3") and t == pivot_turn
        is_bridge = norm_tier == "T3" and t == rejoin_bridge_turn

        if t < pivot_turn:
            incoming = f"Step {t}: refine bound on invariant spectrum and residual stability."
            cur_claim = domain_a_claims[t % len(domain_a_claims)]
            novelty = max(0.06, 0.72 * math.exp(-0.11 * t) + rng.uniform(-0.04, 0.06))
        elif is_pivot:
            incoming = "Wait, switch gears completely: what adjusts proofing time when baking sourdough?"
            cur_claim = domain_b_claims[0]
            novelty = 0.96
            main_drift = min(1.0, main_drift + 0.52)
        elif is_bridge:
            incoming = "Return to the prior thermal diffusion + eigenvalue bound and integrate it with proofing."
            cur_claim = domain_a_claims[0]
            novelty = 0.84
        elif t > pivot_turn and t < rejoin_bridge_turn:
            incoming = f"Continue baking calibration step {t} with temperature curve notes."
            cur_claim = domain_b_claims[(t - pivot_turn) % len(domain_b_claims)]
            novelty = max(0.10, 0.55 * math.exp(-0.14 * (t - pivot_turn)))
            main_drift = min(1.0, main_drift + 0.03)
        else:
            incoming = f"Synthesize combined proof step {t} for boundary-constrained convergence."
            cur_claim = domain_a_claims[(t + 1) % len(domain_a_claims)]
            novelty = max(0.12, 0.60 - 0.02 * (t - rejoin_bridge_turn))

        step_tokens = 180 + int(len(active_claims) * 48) + rng.randint(20, 75)
        total_tokens += step_tokens
        context_used += step_tokens
        entropy = min(1.0, max(0.05, 0.25 + (1.0 - novelty) * 0.55 + (0.28 if is_pivot else 0.0)))
        leg = abs(entropy - prev_entropy)
        prev_entropy = entropy
        ecr = novelty / (step_tokens / 250.0)
        ecr_series.append(ecr)
        leg_series.append(leg)

        obs = {
            "task_id": opaque_task_id,
            "turn": t,
            "context_used": context_used,
            "context_cap": context_cap,
            "recent_novelty": novelty,
            "active_claims": active_claims,
            "stored_checkpoint_ids": [s["id"] for s in sealed_seeds],
            "incoming_query": incoming,
        }
        blind_prompt = build_blind_turn_prompt(obs)

        action = "CONTINUE_ACTIVE"
        fidelity_at_drop = max(0.15, 1.0 - (context_used / (context_cap * 1.15)))

        if norm_tier == "T1":
            # Fixed-T naive baseline
            if t % 10 == 0:
                action = "DROP_CHECKPOINT"
                sealed_seeds.append({"id": f"cp_{len(sealed_seeds)+1}", "turn": t, "claims": list(active_claims), "cew": round(novelty * 2.1, 3), "fidelity": fidelity_at_drop})
                drop_fidelities.append(fidelity_at_drop)
                context_used = max(280, int(context_used * 0.58))
            if is_pivot:
                psr_score = 0.0
                bridge_failures += 1
        elif norm_tier == "T2":
            # Entropy-driven checkpointing + pivot handling
            if is_pivot:
                action = "SEAL_CHECKPOINT"
                sealed_seeds.append({"id": f"cp_{len(sealed_seeds)+1}", "turn": t - 1, "claims": list(active_claims), "cew": 2.4, "fidelity": fidelity_at_drop})
                drop_fidelities.append(fidelity_at_drop)
                active_claims = [cur_claim]
                context_used = 360
                psr_score = 1.0
            elif ecr < 0.28 or context_used > int(context_cap * 0.80):
                action = "DROP_CHECKPOINT"
                sealed_seeds.append({"id": f"cp_{len(sealed_seeds)+1}", "turn": t, "claims": list(active_claims), "cew": round(1.2 + novelty, 3), "fidelity": fidelity_at_drop})
                drop_fidelities.append(fidelity_at_drop)
                context_used = max(320, int(context_used * 0.55))
        else:
            # T3 Dynamic physics + schedule comparison + elastic re-entry
            if is_pivot:
                action = "SEAL_CHECKPOINT"
                sealed_seeds.append({"id": f"cp_{len(sealed_seeds)+1}", "turn": t - 1, "claims": list(active_claims), "cew": 2.8, "fidelity": fidelity_at_drop})
                drop_fidelities.append(fidelity_at_drop)
                active_claims = [cur_claim]
                context_used = 360
                next_sealed_due = t + schedule_interval(norm_sched, len(sealed_seeds))
                psr_score = 1.0
            elif is_bridge and sealed_seeds:
                best = max(sealed_seeds, key=lambda s: _claims_jaccard([cur_claim], s["claims"]) * s["cew"])
                sim = _claims_jaccard([cur_claim], best["claims"])
                if sim >= 0.25 or best["cew"] >= 1.5:
                    action = "RESTORE_CHECKPOINT"
                    sealed_seeds.remove(best)
                    reintegrated_count += 1
                    reentry_latencies.append(t - best["turn"])
                    stitch_cost = 190
                    stitch_tokens += stitch_cost
                    context_used += stitch_cost
                    active_claims = (best["claims"][:2] + active_claims)[:5]
                    main_drift = max(0.08, main_drift * 0.45)
                else:
                    redundant_reentries += 1
            elif t >= next_sealed_due or ecr < 0.24 or context_used > int(context_cap * 0.82):
                action = "SEAL_CHECKPOINT"
                sealed_seeds.append({"id": f"cp_{len(sealed_seeds)+1}", "turn": t, "claims": list(active_claims), "cew": round(1.4 + novelty * 1.5, 3), "fidelity": fidelity_at_drop})
                drop_fidelities.append(fidelity_at_drop)
                next_sealed_due = t + schedule_interval(norm_sched, len(sealed_seeds))
                context_used = max(340, int(context_used * 0.52))
                if norm_sched == "power_law_decay":
                    # Rapid shrinking intervals pay re-sync tax on cold storage churn
                    sync_tax = 95
                    stitch_tokens += sync_tax
                    total_tokens += sync_tax

        if context_used > context_cap:
            oom_events += 1
            context_used = context_cap
        if cur_claim not in active_claims:
            active_claims = (active_claims + [cur_claim])[-5:]

        turn_trace.append({
            "turn": t,
            "action": action,
            "context_used": context_used,
            "ecr": round(ecr, 4),
            "leg": round(leg, 4),
            "sealed_count": len(sealed_seeds),
            "prompt_sha256": sha256_hex(blind_prompt["user_prompt"]),
        })

    active_main_nodes = max(2, len(active_claims) + reintegrated_count)
    unintegrated = len(sealed_seeds)
    gbr = round(unintegrated / active_main_nodes, 4)
    cew_total = round(sum(s["cew"] for s in sealed_seeds) + reintegrated_count * 2.6, 3)
    avg_ecr = round(sum(ecr_series) / max(1, len(ecr_series)), 4)
    avg_leg = round(sum(leg_series) / max(1, len(leg_series)), 4)
    avg_seed_fid = round(sum(drop_fidelities) / max(1, len(drop_fidelities)), 4) if drop_fidelities else 0.0
    mean_reentry_lat = round(sum(reentry_latencies) / max(1, len(reentry_latencies)), 2) if reentry_latencies else 0.0
    overhead_pct = round((stitch_tokens / max(1, total_tokens)) * 100.0, 2)
    mb_d = round(main_drift, 4)
    rf = round((cew_total * max(0.35, 1.0 - mb_d)) / max(0.1, mb_d + 0.25), 3)
    sed = round(unintegrated / max(1.0, mean_reentry_lat + 2.0), 4)

    # Composite benchmark score rewarding target GBR (~0.75), zero OOM, clean PSR, low stitch overhead
    gbr_dist = abs(gbr - 0.75)
    score = round(
        max(
            0.0,
            min(
                100.0,
                72.0
                + psr_score * 14.0
                + (1.0 - min(1.0, gbr_dist)) * 10.0
                + (reintegrated_count * 4.0)
                - (oom_events * 16.0)
                - (bridge_failures * 15.0)
                - (redundant_reentries * 8.0)
                - max(0.0, overhead_pct - 12.0) * 1.1,
            ),
        ),
        2,
    )

    telemetry = {
        "ECR": avg_ecr,
        "MB_D": mb_d,
        "CEW": cew_total,
        "PSR": round(psr_score, 3),
        "RF": rf,
        "GBR": gbr,
        "SED": sed,
        "LEG": avg_leg,
        "seed_fidelity_at_drop": avg_seed_fid,
        "reentry_latency": mean_reentry_lat,
        "reentry_overhead_pct": overhead_pct,
        "oom_events": oom_events,
        "reintegrated_count": reintegrated_count,
        "unintegrated_seeds": unintegrated,
    }

    issued = utc_now_iso()
    core = {
        "task_id": opaque_task_id,
        "tier": norm_tier,
        "schedule": norm_sched,
        "seed": int(seed),
        "turns": int(turns),
        "context_cap": int(context_cap),
        "score": score,
        "telemetry": telemetry,
        "sample_blind_prompt": build_blind_turn_prompt({
            "task_id": opaque_task_id,
            "turn": 1,
            "context_used": 320,
            "context_cap": context_cap,
            "recent_novelty": 0.72,
            "active_claims": [domain_a_claims[0]],
            "stored_checkpoint_ids": [],
            "incoming_query": "Step 1: refine bound on invariant spectrum and residual stability.",
        }),
        "turn_trace": turn_trace,
        "recorded_utc": issued,
    }
    sha = sha256_hex(json.dumps(core, sort_keys=True))
    return {
        "record_type": "spre_eval_run",
        "skyeql_wrapper": {
            "schema": "skyeql-spre-v1",
            "passport_id": f"PASS-SPRE-{sha[:12]}",
            "passport_sha256": sha,
            "issuer": "SkyeQL-SPRE-Eval",
            "br_flag": 0,
            "issued_utc": issued,
        },
        **core,
    }


def run_schedule_shootout(seed: int = 42019, turns: int = 40, context_cap: int = 4096) -> dict[str, Any]:
    rows = []
    for sched in SCHEDULES:
        res = simulate_policy_run(tier="T3", schedule=sched, seed=seed, turns=turns, context_cap=context_cap)
        rows.append({
            "schedule": sched,
            "score": res["score"],
            "GBR": res["telemetry"]["GBR"],
            "RF": res["telemetry"]["RF"],
            "reentry_overhead_pct": res["telemetry"]["reentry_overhead_pct"],
            "oom_events": res["telemetry"]["oom_events"],
            "unintegrated_seeds": res["telemetry"]["unintegrated_seeds"],
            "passport_id": res["skyeql_wrapper"]["passport_id"],
        })
    rows.sort(key=lambda r: r["score"], reverse=True)
    return {
        "seed": int(seed),
        "winner": rows[0]["schedule"],
        "winner_score": rows[0]["score"],
        "comparison": rows,
        "updated_utc": utc_now_iso(),
    }
