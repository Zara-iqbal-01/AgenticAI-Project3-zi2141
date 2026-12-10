"""Run a full simulation: every resident decides every week, in parallel; the world engine
costs out each choice.

    uv run python simulate.py          # run once, save to runs/, print the report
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


def run(scenario_key: str = "jan-2026-hike", on_progress=None, save: bool = True) -> dict:
    scenario = SCENARIOS[scenario_key]
    residents = load_population()
    outcomes, decisions, t0 = [], [], time.time()

    for week in range(1, scenario.total_weeks + 1):
        policy = scenario.policy_for(week)
        with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
            results = list(pool.map(lambda r: decide(r, week, scenario), residents))
        for r, (choice, usage) in zip(residents, results):
            outcomes.append(apply_choice(r, {k: v for k, v in choice.items() if k != "error"}, policy, week))
            decisions.append({"week": week, "resident_id": r.id, **choice, "usage": usage})
        if on_progress:
            on_progress(week, scenario.total_weeks)
        print(f"week {week} ({policy.name}) done, {time.time() - t0:.0f}s")

    record = {"scenario": scenario_key, "outcomes": outcomes, "decisions": decisions,
              "seconds": round(time.time() - t0, 1)}
    if save:
        RUNS.mkdir(exist_ok=True)
        path = RUNS / f"{scenario_key}-{time.strftime('%Y%m%d-%H%M%S')}.json"
        path.write_text(json.dumps(record, indent=2))
        print(f"\nSaved {path}")
    return record


def summarize(record: dict) -> dict:
    """The numbers that matter from one run, as plain JSON-friendly data."""
    scenario = SCENARIOS[record["scenario"]]
    period = lambda w: "before" if w <= scenario.weeks_before else "after"
    out = pd.DataFrame(record["outcomes"])
    dec = pd.DataFrame(record["decisions"])
    out["period"], dec["period"] = out["week"].map(period), dec["week"].map(period)
    if "opinion" not in dec:
        dec["opinion"] = None

    per_week = out.groupby(["neighborhood", "period"])["transit_trips"].sum().unstack()
    per_week["before"] /= scenario.weeks_before
    per_week["after"] /= scenario.weeks_after

    opinion = (dec.merge(out[["week", "resident_id", "neighborhood"]], on=["week", "resident_id"])
                  .groupby(["neighborhood", "period"])["opinion"].mean().unstack())

    fare_change = scenario.after.base_fare / scenario.before.base_fare - 1
    usage = [d["usage"] for d in record["decisions"] if d.get("usage")]
    tokens = {k: int(sum(u.get(k, 0) for u in usage)) for k in ("prompt_tokens", "completion_tokens", "cached_tokens")}

    return {
        "scenario": scenario.name,
        "trips": [{"neighborhood": nb,
                   "before": round(float(row["before"]), 1),
                   "after": round(float(row["after"]), 1),
                   "change_pct": round(100 * (row["after"] / row["before"] - 1), 1) if row["before"] else None}
                  for nb, row in per_week.iterrows()],
        "total_change_pct": round(100 * (per_week["after"].sum() / per_week["before"].sum() - 1), 1),
        "yardstick_change_pct": round(100 * FARE_ELASTICITY * fare_change, 1),
        "fare_change_pct": round(100 * fare_change, 1),
        "opinion": [{"neighborhood": nb, "before": round(float(row["before"]), 2),
                     "after": round(float(row["after"]), 2)} for nb, row in opinion.iterrows()],
        "calls": len(dec),
        "errors": int(dec["error"].notna().sum()) if "error" in dec else 0,
        "violations": int(sum(len(v) for v in out["violations"])),
        "seconds": record["seconds"],
        "tokens": tokens,
    }


def report(record: dict):
    s = summarize(record)
    pd.set_option("display.width", 200)
    print("\nTransit trips per week:")
    print(pd.DataFrame(s["trips"]).to_string(index=False))
    print(f"\nAll neighborhoods: {s['total_change_pct']:+}%   |   yardstick (elasticity {FARE_ELASTICITY} "
          f"x {s['fare_change_pct']}% fare rise): {s['yardstick_change_pct']:+}%   |   habit-only: 0.0%")
    print("\nAverage opinion of fares (-2 against .. +2 in favor):")
    print(pd.DataFrame(s["opinion"]).to_string(index=False))
    t = s["tokens"]
    print(f"\nCalls: {s['calls']}  errors: {s['errors']}  rule violations: {s['violations']}  time: {s['seconds']}s")
    print(f"Tokens: {t['prompt_tokens']:,} prompt, {t['completion_tokens']:,} completion, {t['cached_tokens']:,} cached")


if __name__ == "__main__":
    report(run())
