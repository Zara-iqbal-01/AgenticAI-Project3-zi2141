"""Is a finding real, or did one run get lucky? Run the whole simulation k times and check
which claims hold in every run (pass^k) versus only some (pass@k).

    uv run python -m evals.stability            # k = 5 fresh runs (~4 min, ~2M tokens)
    uv run python -m evals.stability --k 3
"""
import argparse
import json
import statistics as st
import time
from pathlib import Path

import simulate

RESULTS = Path("evals/results")


def opinion_drop(summary: dict) -> dict[str, float]:
    return {o["neighborhood"]: round(o["before"] - o["after"], 3) for o in summary["opinion"]}


# Claims we'd like to make in the presentation. Each takes one run's summary -> True/False.
CLAIMS = {
    "ridership moves less than 2% either way": lambda s: abs(s["total_change_pct"]) < 2,
    "opinion falls in every neighborhood": lambda s: all(v > 0 for v in opinion_drop(s).values()),
    "Mott Haven's opinion falls more than the Upper West Side's":
        lambda s: opinion_drop(s)["Mott Haven"] > opinion_drop(s)["Upper West Side"],
    "Mott Haven's opinion falls the most of all four":
        lambda s: max(opinion_drop(s), key=opinion_drop(s).get) == "Mott Haven",
    "lower-income neighborhoods (Mott Haven, Jackson Heights) fall more than higher-income ones (UWS, Bay Ridge)":
        lambda s: (opinion_drop(s)["Mott Haven"] + opinion_drop(s)["Jackson Heights"])
                  > (opinion_drop(s)["Upper West Side"] + opinion_drop(s)["Bay Ridge"]),
    "no failed agent calls": lambda s: s["errors"] == 0,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--scenario", default="jan-2026-hike")
    args = ap.parse_args()

    summaries = []
    for i in range(args.k):
        print(f"\n--- run {i + 1}/{args.k} ---")
        summaries.append(simulate.summarize(simulate.run(args.scenario, save=True)))

    print("\nOpinion drop after the hike, per run (positive = less favorable):")
    hoods = [o["neighborhood"] for o in summaries[0]["opinion"]]
    for h in hoods:
        vals = [opinion_drop(s)[h] for s in summaries]
        print(f"  {h:16} " + "  ".join(f"{v:+.2f}" for v in vals) +
              f"   mean {st.mean(vals):+.2f}  sd {st.stdev(vals) if len(vals) > 1 else 0:.2f}")
    changes = [s["total_change_pct"] for s in summaries]
    print(f"  {'ridership %':16} " + "  ".join(f"{v:+.1f}" for v in changes))

    print(f"\nClaims (pass@{args.k} = held in at least one run, pass^{args.k} = held in every run):")
    claims = {}
    for name, test in CLAIMS.items():
        held = [bool(test(s)) for s in summaries]
        claims[name] = {"held": sum(held), "of": len(held), "pass_at_k": any(held), "pass_hat_k": all(held)}
        print(f"  {'✓' if all(held) else ('~' if any(held) else '✗')} {sum(held)}/{len(held)}  {name}")

    tokens = [s["tokens"]["prompt_tokens"] + s["tokens"]["completion_tokens"] for s in summaries]
    secs = [s["seconds"] for s in summaries]
    print(f"\nPer run: {st.mean(tokens):,.0f} tokens, {st.mean(secs):.0f}s on average")

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"stability-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"k": args.k, "claims": claims, "summaries": summaries}, indent=2))
    print(f"Details: {path}")


if __name__ == "__main__":
    main()
