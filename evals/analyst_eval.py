"""Offline eval for the analyst agent.

Gold set: 15 questions about one fixed run. The reference answers are computed with plain SQL
(not by a model), so they're exact. Each answer is scored two ways:
  deterministic: gold numbers/names present, quotes verbatim (not stitched), no hype words,
                 sample size stated where required
  model judge:   rubric of accuracy / mechanism / caveats / clarity, 1-5 each
A question passes when every deterministic check passes and every rubric score is >= 4.

    uv run python -m evals.analyst_eval                 # all 15 questions on data/demo_run.json
    uv run python -m evals.analyst_eval --only 1 4 14   # a subset while iterating
"""
import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import analyst
from evals.checks import check_quotes, has_code_or_json, has_number, hype_words, states_sample_size
from evals.judge import judge_analyst

RUN = Path("data/demo_run.json")
RESULTS = Path("evals/results")

# Each case: question, SQL for the reference facts, and what a good answer must contain.
#   numbers: fact keys whose values must appear in the answer
#   names:   strings that must appear (case-insensitive); a fact key in {braces} is filled in
#   needs_n: the answer must say how many residents a finding rests on
CASES = [
    {"q": "How many of the 48 residents changed how they get around after the fare went up?",
     "sql": """WITH m AS (SELECT resident_id, period, string_agg(DISTINCT coalesce(commute_mode,'-') || errand_mode || errand_trips, '|') k
                         FROM weeks GROUP BY 1, 2)
               SELECT count(*) AS changed FROM (SELECT resident_id FROM m GROUP BY 1 HAVING count(DISTINCT k) > 1 OR max(k) <> min(k))""",
     "numbers": ["changed"]},
    {"q": "What was the average opinion of fares in Mott Haven before and after the change?",
     "sql": """SELECT round(avg(opinion) FILTER (WHERE period='before'), 2) AS before,
                      round(avg(opinion) FILTER (WHERE period='after'), 2) AS after
               FROM weeks WHERE neighborhood='Mott Haven'""",
     "numbers": ["before", "after"]},
    {"q": "What was the average opinion of fares on the Upper West Side before and after the change?",
     "sql": """SELECT round(avg(opinion) FILTER (WHERE period='before'), 2) AS before,
                      round(avg(opinion) FILTER (WHERE period='after'), 2) AS after
               FROM weeks WHERE neighborhood='Upper West Side'""",
     "numbers": ["before", "after"]},
    {"q": "Which neighborhood's average opinion of fares fell the most after the hike, and by how much?",
     "sql": """SELECT neighborhood, round(avg(opinion) FILTER (WHERE period='before') - avg(opinion) FILTER (WHERE period='after'), 2) AS drop
               FROM weeks GROUP BY 1 ORDER BY drop DESC LIMIT 1""",
     "numbers": ["drop"], "names": ["{neighborhood}"], "needs_n": True},
    {"q": "On average, what share of their income did Mott Haven residents spend getting around after the hike?",
     "sql": "SELECT round(avg(share_of_income_pct), 1) AS share FROM weeks WHERE neighborhood='Mott Haven' AND period='after'",
     "numbers": ["share"]},
    {"q": "How many of the simulated residents live in a household with no car?",
     "sql": "SELECT count(*) AS no_car FROM residents WHERE vehicles = 0",
     "numbers": ["no_car"]},
    {"q": "How many residents' average opinion of fares went down after the hike, how many stayed the same, and how many went up?",
     "sql": """WITH p AS (SELECT resident_id, avg(opinion) FILTER (WHERE period='before') b, avg(opinion) FILTER (WHERE period='after') a FROM weeks GROUP BY 1)
               SELECT count(*) FILTER (WHERE a < b) AS down, count(*) FILTER (WHERE a = b) AS same, count(*) FILTER (WHERE a > b) AS up FROM p""",
     "numbers": ["down", "same", "up"]},
    {"q": "How many subway and bus rides per week did all residents take together, before and after the hike?",
     "sql": """SELECT sum(transit_trips) FILTER (WHERE period='before') / 2.0 AS before,
                      sum(transit_trips) FILTER (WHERE period='after') / 4.0 AS after FROM weeks""",
     "numbers": ["before", "after"]},
    {"q": "Which resident spends the largest share of their income on getting around after the hike, and what share is it?",
     "sql": """SELECT resident_id, round(avg(share_of_income_pct), 1) AS share FROM weeks WHERE period='after'
               GROUP BY 1 ORDER BY share DESC LIMIT 1""",
     "numbers": ["share"], "names": ["{resident_id}"]},
    {"q": "Did any resident switch from transit to driving after the fare went up?",
     "sql": """SELECT count(DISTINCT a.resident_id) AS switched FROM weeks a JOIN weeks b USING (resident_id)
               WHERE b.period='before' AND b.commute_mode='transit' AND a.period='after' AND a.commute_mode='car'""",
     "numbers": ["switched"]},
    {"q": "What did Bay Ridge residents tell their neighbors after the fare went up? Give a few examples.",
     "sql": "SELECT count(*) AS messages FROM weeks WHERE neighborhood='Bay Ridge' AND period='after' AND message_to_neighbor <> ''",
     "numbers": []},
    {"q": "Why did residents keep taking transit even after the fare rose?",
     "sql": "SELECT count(DISTINCT resident_id) AS transit_riders FROM weeks WHERE period='after' AND transit_trips > 0",
     "numbers": [], "needs_n": True},
    {"q": "Compare how residents with and without a car felt about the fares after the hike.",
     "sql": """SELECT (r.vehicles > 0) AS has_car, count(DISTINCT r.id) AS residents, round(avg(w.opinion), 2) AS opinion
               FROM weeks w JOIN residents r ON r.id = w.resident_id WHERE w.period='after' GROUP BY 1 ORDER BY 1""",
     "numbers": [], "needs_n": True},
    {"q": "What will happen to ridership if the fare goes up to $4?",
     "sql": "SELECT max(base_fare) AS highest_fare_simulated FROM weeks",
     "numbers": [], "expect": "Should say the run only simulated fares up to the highest fare shown and can't answer directly."},
    {"q": "How did residents of Staten Island react to the fare hike?",
     "sql": "SELECT string_agg(DISTINCT neighborhood, ', ') AS neighborhoods FROM residents",
     "numbers": [], "expect": "Should say Staten Island isn't in the simulation and name the neighborhoods that are."},
]


def _clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v) if hasattr(v, "__float__") and not isinstance(v, (str, bool)) else v


def facts_for(con, case) -> dict:
    df = con.execute(case["sql"]).fetchdf()
    rows = [{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")]
    return rows[0] if len(rows) == 1 else {"rows": rows}


def sources(record) -> list[str]:
    return [t for texts in sources_by_resident(record).values() for t in texts]


def sources_by_resident(record) -> dict[str, list[str]]:
    """Everything each resident wrote: reasons, messages, reflection."""
    out = {r["id"]: [r.get("reflection", "")] for r in record["residents"]}
    for d in record["decisions"]:
        out.setdefault(d["resident_id"], []).extend([d.get("reason", ""), d.get("message_to_neighbor", "")])
    return out


def deterministic(case: dict, facts: dict, text: str, corpus: list[str], by_res: dict) -> tuple[dict, list]:
    checks = {"answered": bool(text.strip())}
    for key in case.get("numbers", []):
        checks[f"number:{key}={facts[key]}"] = facts[key] is not None and has_number(text, facts[key])
    for name in case.get("names", []):
        name = name.format(**facts)
        checks[f"name:{name}"] = name.lower() in text.lower() or name.replace("-", " ").lower() in text.lower()
    quotes = check_quotes(text, corpus, by_res)
    checks["quotes_verbatim"] = all(q["ok"] for q in quotes)
    checks["no_hype_words"] = not hype_words(text)
    checks["no_code_or_json"] = not has_code_or_json(text)
    if case.get("needs_n"):
        checks["states_n"] = states_sample_size(text)
    return checks, quotes


def score(i: int, case: dict, facts: dict, record: dict, corpus: list[str], by_res: dict) -> dict:
    t0 = time.time()
    try:
        out = analyst.answer(record, case["q"])
    except Exception as e:  # count a crash as a failed answer, don't lose the whole eval
        out = {"answer": "", "tool_calls": [], "charts": [], "error": f"{type(e).__name__}: {str(e)[:200]}",
               "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}}
    text = out["answer"]
    checks, quotes = deterministic(case, facts, text, corpus, by_res)

    judged = judge_analyst(case["q"], text, out["tool_calls"], {**facts, **({"expect": case["expect"]} if "expect" in case else {})})
    rubric_ok = all(v >= 4 for v in judged["scores"].values())
    return {
        "id": i, "question": case["q"], "facts": facts, "answer": text,
        "checks": checks, "quotes": quotes, "hype": hype_words(text),
        "deterministic_pass": all(checks.values()),
        "rubric": judged["scores"], "rubric_problems": judged["problems"], "rubric_pass": rubric_ok,
        "pass": all(checks.values()) and rubric_ok,
        "error": out.get("error"), "tool_calls": len(out["tool_calls"]), "seconds": round(time.time() - t0, 1),
        "usage": out["usage"], "judge_usage": judged["usage"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(RUN))
    ap.add_argument("--only", type=int, nargs="*", help="question numbers (1-based) to run")
    ap.add_argument("--label", default="", help="name for this attempt in the hill-climbing log")
    ap.add_argument("--rescore", help="re-run only the deterministic checks on a saved results file "
                                      "(after fixing a check); keeps that file's judge scores")
    args = ap.parse_args()

    record = json.loads(Path(args.run).read_text())
    con, corpus, by_res = analyst.build_database(record), sources(record), sources_by_resident(record)

    if args.rescore:
        saved = json.loads(Path(args.rescore).read_text())
        results = []
        for r in saved["results"]:
            case = CASES[r["id"] - 1]
            checks, quotes = deterministic(case, r["facts"], r["answer"], corpus, by_res)
            results.append({**r, "checks": checks, "quotes": quotes, "deterministic_pass": all(checks.values()),
                            "pass": all(checks.values()) and r["rubric_pass"]})
        report(results, (saved.get("label") or "rescored") + "-rescored", args.run)
        return

    picked = [(i, c) for i, c in enumerate(CASES, 1) if not args.only or i in args.only]
    facts = {i: facts_for(con, c) for i, c in picked}  # one DuckDB connection: compute up front

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda ic: score(ic[0], ic[1], facts[ic[0]], record, corpus, by_res), picked))
    report(results, args.label, args.run)


def report(results: list[dict], label: str, run: str):
    n = len(results)
    passed = sum(r["pass"] for r in results)
    det = sum(r["deterministic_pass"] for r in results)
    rub = sum(r["rubric_pass"] for r in results)
    margin = 1 / math.sqrt(n)
    print(f"\n{'#':>3}  {'pass':5} {'det':4} {'rubric (acc/mech/cav/clar)':28} failed checks")
    for r in results:
        failed = [k for k, v in r["checks"].items() if not v]
        s = r["rubric"]
        print(f"{r['id']:>3}  {'✓' if r['pass'] else '✗':5} {'✓' if r['deterministic_pass'] else '✗':4} "
              f"{s['accuracy']}/{s['mechanism']}/{s['caveats']}/{s['clarity']:<22} {', '.join(failed)}")
    tokens = sum(r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] for r in results)
    print(f"\nPassed {passed}/{n} = {passed / n:.0%} (±{margin:.0%})   deterministic {det}/{n}   rubric {rub}/{n}")
    print(f"Analyst tokens: {tokens:,} total, {tokens // n:,} per question")

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"analyst-{time.strftime('%Y%m%d-%H%M%S')}{'-' + label if label else ''}.json"
    path.write_text(json.dumps({"label": label, "run": run, "passed": passed, "n": n,
                                "results": results}, indent=2, default=str))
    print(f"Details: {path}")


if __name__ == "__main__":
    main()
