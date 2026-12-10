"""Run a full simulation: every resident decides every week, in parallel; the world engine
costs out each choice.

    uv run python simulate.py          # run once, save to runs/, print the report
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import random

from residents import REFLECT_EVERY, decide, reflect, remember
from world import Resident, apply_choice, get_scenario, load_population

RUNS = Path("runs")
MAX_PARALLEL = 12
NEIGHBORS_PER_RESIDENT = 2   # who hears your message next week (same neighborhood, fixed per run)
MAX_INBOX = 2
FARE_ELASTICITY = -0.3  # commonly cited rule of thumb for transit; real riders barely react to small hikes


def yardstick_change_pct(before_fare: float, after_fare: float) -> float | None:
    """Ridership change a constant fare elasticity predicts: (after/before) ** elasticity - 1.

    Better than elasticity x %change for big moves. Undefined for a free fare (a price of 0
    is outside what an elasticity can say), so it returns None there."""
    if before_fare <= 0 or after_fare <= 0:
        return None
    return round(100 * ((after_fare / before_fare) ** FARE_ELASTICITY - 1), 1)


def neighbor_graph(residents: list[Resident], seed: int = 7) -> dict[str, list[Resident]]:
    """Each resident talks to a few fixed people from their own neighborhood."""
    rng, graph = random.Random(seed), {}
    for r in residents:
        same = [o for o in residents if o.profile["neighborhood"] == r.profile["neighborhood"] and o is not r]
        graph[r.id] = rng.sample(same, k=min(NEIGHBORS_PER_RESIDENT, len(same)))
    return graph


def run(scenario_key: str = "jan-2026-hike", on_progress=None, save: bool = True) -> dict:
    """scenario_key: a preset from world.SCENARIOS, or 'custom-<fare>' (e.g. 'custom-4.25')."""
    scenario = get_scenario(scenario_key)
    residents = load_population()
    graph = neighbor_graph(residents)
    outcomes, decisions, reflections, t0 = [], [], [], time.time()

    for week in range(1, scenario.total_weeks + 1):
        policy = scenario.policy_for(week)

        # 1. Everyone decides at once (parallel fan-out, fresh call per resident)
        with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
            results = list(pool.map(lambda r: decide(r, week, scenario), residents))

        # 2. The world engine costs out each choice; residents write a memory note
        for r, (choice, usage) in zip(residents, results):
            outcome = apply_choice(r, {k: v for k, v in choice.items() if k not in ("error", "guardrail")},
                                   policy, week)
            outcomes.append(outcome)
            decisions.append({"week": week, "resident_id": r.id, "neighborhood": r.profile["neighborhood"],
                              "heard": list(r.inbox), **choice, "usage": usage})
            remember(r, week, choice, outcome)

        # 3. Messages reach neighbors' inboxes for next week
        for r, (choice, _) in zip(residents, results):
            msg = (choice.get("message_to_neighbor") or "").strip()
            if msg:
                for n in graph[r.id]:
                    if len(n.inbox) < MAX_INBOX:
                        n.inbox.append(msg)

        # 4. Every few weeks, older notes are summarized into a reflection
        if week % REFLECT_EVERY == 0:
            with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
                usages = list(pool.map(reflect, residents))
            reflections += [{"week": week, "resident_id": r.id, "reflection": r.reflection, "usage": u}
                            for r, u in zip(residents, usages) if u]

        if on_progress:
            on_progress(week, scenario.total_weeks)
        print(f"week {week} ({policy.name}) done, {time.time() - t0:.0f}s")

    from residents import SHOW_COSTS
    record = {
        "scenario": scenario_key, "variant": "show-costs" if SHOW_COSTS else "baseline", "outcomes": outcomes, "decisions": decisions,
        "reflections": reflections,
        "residents": [{"id": r.id, "profile": r.profile, "notes": r.notes, "reflection": r.reflection,
                       "neighbors": [n.id for n in graph[r.id]]} for r in residents],
        "seconds": round(time.time() - t0, 1),
    }
    if save:
        RUNS.mkdir(exist_ok=True)
        path = RUNS / f"{scenario_key}{'-show-costs' if SHOW_COSTS else ''}-{time.strftime('%Y%m%d-%H%M%S')}-{random.randint(0, 999):03d}.json"
        path.write_text(json.dumps(record, indent=2))
        print(f"\nSaved {path}")
    return record


def summarize(record: dict) -> dict:
    """The numbers that matter from one run, as plain JSON-friendly data."""
    scenario = get_scenario(record["scenario"])
    period = lambda w: "before" if w <= scenario.weeks_before else "after"
    out = pd.DataFrame(record["outcomes"])
    dec = pd.DataFrame(record["decisions"])
    out["period"], dec["period"] = out["week"].map(period), dec["week"].map(period)
    if "opinion" not in dec:
        dec["opinion"] = None

    per_week = out.groupby(["neighborhood", "period"])["transit_trips"].sum().unstack()
    per_week["before"] /= scenario.weeks_before
    per_week["after"] /= scenario.weeks_after

    opinion = dec.groupby(["neighborhood", "period"])["opinion"].mean().unstack()

    fare_change = scenario.after.base_fare / scenario.before.base_fare - 1
    usage = [d["usage"] for d in record["decisions"] + record.get("reflections", []) if d.get("usage")]
    tokens = {k: int(sum(u.get(k, 0) for u in usage)) for k in ("prompt_tokens", "completion_tokens", "cached_tokens")}

    # Prompt size per decision by week: grows with memory, flattens after each reflection
    prompt_by_week = {int(w): int(g.mean()) for w, g in
                      dec.assign(p=dec["usage"].map(lambda u: (u or {}).get("prompt_tokens")))
                         .dropna(subset=["p"]).groupby("week")["p"]}

    guard = [d["guardrail"] for d in record["decisions"] if isinstance(d.get("guardrail"), dict)]

    return {
        "scenario": scenario.name,
        "trips": [{"neighborhood": nb,
                   "before": round(float(row["before"]), 1),
                   "after": round(float(row["after"]), 1),
                   "change_pct": round(100 * (row["after"] / row["before"] - 1), 1) if row["before"] else None}
                  for nb, row in per_week.iterrows()],
        "total_change_pct": round(100 * (per_week["after"].sum() / per_week["before"].sum() - 1), 1),
        "yardstick_change_pct": yardstick_change_pct(scenario.before.base_fare, scenario.after.base_fare),
        "fare_change_pct": round(100 * fare_change, 1) if scenario.before.base_fare else None,
        "opinion": [{"neighborhood": nb, "before": round(float(row["before"]), 2),
                     "after": round(float(row["after"]), 2)} for nb, row in opinion.iterrows()],
        "calls": len(dec),
        "errors": int(dec["error"].notna().sum()) if "error" in dec else 0,
        "violations": int(sum(len(v) for v in out["violations"])),
        "guardrail_retries": len(guard),
        "guardrail_still_bad": sum(1 for g in guard if g["after_retry"]),
        "reflections": len(record.get("reflections", [])),
        "messages_sent": int((dec.get("message_to_neighbor", pd.Series(dtype=str)).fillna("").str.strip() != "").sum()),
        "prompt_tokens_by_week": prompt_by_week,
        "seconds": record["seconds"],
        "tokens": tokens,
    }


def report(record: dict):
    s = summarize(record)
    pd.set_option("display.width", 200)
    print("\nTransit trips per week:")
    print(pd.DataFrame(s["trips"]).to_string(index=False))
    y = s["yardstick_change_pct"]
    print(f"\nAll neighborhoods: {s['total_change_pct']:+}%   |   yardstick (elasticity {FARE_ELASTICITY}, "
          f"fare {s['fare_change_pct']:+}%): {'n/a for a free fare' if y is None else f'{y:+}%'}   |   habit-only: 0.0%")
    print("\nAverage opinion of fares (-2 against .. +2 in favor):")
    print(pd.DataFrame(s["opinion"]).to_string(index=False))
    t = s["tokens"]
    print(f"\nDecisions: {s['calls']}  errors: {s['errors']}  rule violations: {s['violations']}  "
          f"time: {s['seconds']}s")
    print(f"Guardrail: {s['guardrail_retries']} decisions retried, {s['guardrail_still_bad']} still bad after retry")
    print(f"Social: {s['messages_sent']} neighbor messages   Memory: {s['reflections']} reflections")
    print(f"Avg prompt tokens per decision by week: {s['prompt_tokens_by_week']}")
    print(f"Tokens: {t['prompt_tokens']:,} prompt, {t['completion_tokens']:,} completion, {t['cached_tokens']:,} cached")


if __name__ == "__main__":
    import sys
    report(run(sys.argv[1] if len(sys.argv) > 1 else "jan-2026-hike"))
