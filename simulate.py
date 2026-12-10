"""Run a full simulation: every resident decides every week, in parallel; the world engine
costs out each choice. Saves the run to runs/ and prints how it compares to the yardsticks.

    uv run python simulate.py
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from residents import decide
from world import SCENARIOS, apply_choice, load_population

RUNS = Path("runs")
MAX_PARALLEL = 16
FARE_ELASTICITY = -0.3  # commonly cited rule of thumb for transit; real riders barely react to small hikes


def run(scenario_key: str = "jan-2026-hike") -> dict:
    scenario = SCENARIOS[scenario_key]
    residents = load_population()
    outcomes, decisions, t0 = [], [], time.time()

    for week in range(1, scenario.total_weeks + 1):
        policy = scenario.policy_for(week)
        with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
            results = list(pool.map(lambda r: decide(r, week, scenario), residents))
        for r, (choice, usage) in zip(residents, results):
            outcome = apply_choice(r, {k: v for k, v in choice.items() if k != "error"}, policy, week)
            outcomes.append(outcome)
            decisions.append({"week": week, "resident_id": r.id, **choice, "usage": usage})
        print(f"week {week} ({policy.name}) done, {time.time() - t0:.0f}s")

    record = {"scenario": scenario_key, "outcomes": outcomes, "decisions": decisions,
              "seconds": round(time.time() - t0, 1)}
    RUNS.mkdir(exist_ok=True)
    path = RUNS / f"{scenario_key}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"\nSaved {path}")
    return record


def report(record: dict):
    scenario = SCENARIOS[record["scenario"]]
    out = pd.DataFrame(record["outcomes"])
    dec = pd.DataFrame(record["decisions"])
    out["period"] = out["week"].map(lambda w: "before" if w <= scenario.weeks_before else "after")
    pd.set_option("display.width", 200)

    # Ridership change: average weekly transit trips, after vs before
    per_week = out.groupby(["neighborhood", "period"])["transit_trips"].sum().unstack()
    per_week["before"] /= scenario.weeks_before
    per_week["after"] /= scenario.weeks_after
    per_week["change_%"] = (100 * (per_week["after"] / per_week["before"] - 1)).round(1)

    fare_change = scenario.after.base_fare / scenario.before.base_fare - 1
    expected = round(100 * FARE_ELASTICITY * fare_change, 1)
    total_change = round(100 * (per_week["after"].sum() / per_week["before"].sum() - 1), 1)

    print("\nTransit trips per week:")
    print(per_week.round(1).to_string())
    print(f"\nAll neighborhoods: {total_change:+}%   |   yardstick (elasticity {FARE_ELASTICITY} "
          f"x {100 * fare_change:.1f}% fare rise): {expected:+}%   |   habit-only: 0.0%")

    dec["period"] = dec["week"].map(lambda w: "before" if w <= scenario.weeks_before else "after")
    print("\nAverage opinion of fares (-2 against .. +2 in favor):")
    print(dec.merge(out[["week", "resident_id", "neighborhood"]], on=["week", "resident_id"])
             .groupby(["neighborhood", "period"])["opinion"].mean().unstack().round(2).to_string())

    usage = pd.DataFrame([d["usage"] for d in record["decisions"] if d["usage"]])
    errors = dec["error"].notna().sum() if "error" in dec else 0
    violations = sum(len(v) for v in out["violations"])
    print(f"\nCalls: {len(dec)}  errors: {errors}  rule violations: {violations}  "
          f"time: {record['seconds']}s")
    print(f"Tokens: {usage['prompt_tokens'].sum():,} prompt, {usage['completion_tokens'].sum():,} "
          f"completion, {usage['cached_tokens'].sum():,} cached")


if __name__ == "__main__":
    report(run())