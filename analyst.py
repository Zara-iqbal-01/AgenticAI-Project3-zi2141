"""Analyst agent: answers questions about a finished simulation by writing SQL over it.

A run is loaded into an in-memory DuckDB database (three tables, described in SCHEMA). The
agent has two tools: run_sql (look at the data) and make_chart (draw it). Same harness
loop as Project 2: call the model, run any tools it asks for, repeat until it answers.
"""
import json
import re

import duckdb
import pandas as pd

from llm import MODEL_SMART, complete, usage_of
from world import get_scenario

MAX_ROUNDS = 8
MAX_ROWS = 100

SCHEMA = """Tables (DuckDB SQL):

residents  -- one row per simulated resident (sampled from 2023 Census microdata)
  id TEXT, neighborhood TEXT ('Mott Haven','Jackson Heights','Bay Ridge','Upper West Side'),
  age INT, sex TEXT, employment TEXT, census_commute_mode TEXT (how the Census record commutes;
  NULL = doesn't commute), commute_minutes INT, household_income INT (dollars/year),
  household_size INT, vehicles INT, education TEXT,
  final_reflection TEXT (the resident's own summary of the weeks, written by the resident agent)

weeks  -- one row per resident per week
  week INT, resident_id TEXT, neighborhood TEXT, period TEXT ('before' or 'after' the fare change),
  base_fare DOUBLE, commute_mode TEXT, errand_mode TEXT
  (modes: 'transit','car','walk_bike','taxi','other'), errand_trips INT,
  transit_trips INT (subway/bus rides that week), transit_cost DOUBLE, total_cost DOUBLE
  (all getting-around costs), share_of_income_pct DOUBLE (total_cost / weekly household income
  per person), opinion INT (-2 strongly against current fares .. +2 strongly in favor),
  reason TEXT (resident's own words), message_to_neighbor TEXT, heard TEXT (what neighbors told
  them that week, ' / '-separated)

Join weeks.resident_id = residents.id."""

TOOLS = [
    {"type": "function", "function": {
        "name": "run_sql",
        "description": "Run one read-only DuckDB SELECT query against the simulation tables and "
                       f"get up to {MAX_ROWS} rows back as JSON. Use it to look before you claim.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "A single SELECT (or WITH ... SELECT) statement."}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "make_chart",
        "description": "Draw a chart for the user from a SELECT query. The first column is the x "
                       "axis; every other numeric column becomes a series. Use it when a picture "
                       "answers the question better than a sentence (comparisons, change over weeks).",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "SELECT returning x in column 1, numbers after."},
            "chart_type": {"type": "string", "enum": ["bar", "line"]},
            "title": {"type": "string"},
            "y_label": {"type": "string"}},
            "required": ["query", "chart_type", "title"]}}},
]

BLOCKED = re.compile(r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|export|import|"
                     r"install|load|pragma|set|call|read_\w+|glob)\b", re.I)


def build_database(record: dict) -> duckdb.DuckDBPyConnection:
    """Load one simulation run into an in-memory database. No files, no network."""
    scenario = get_scenario(record["scenario"])
    residents = pd.DataFrame([{
        "id": r["id"], **{k: r["profile"].get(k) for k in
                          ("neighborhood", "age", "sex", "employment", "commute_minutes",
                           "household_income", "household_size", "vehicles", "education")},
        "census_commute_mode": r["profile"].get("commute_mode"),
        "final_reflection": r.get("reflection", ""),
    } for r in record["residents"]])

    out = pd.DataFrame(record["outcomes"]).drop(columns=["violations", "policy"], errors="ignore")
    dec = pd.DataFrame(record["decisions"])
    for col in ("opinion", "reason", "message_to_neighbor", "heard"):
        if col not in dec:
            dec[col] = None
    dec["heard"] = dec["heard"].map(lambda h: " / ".join(h) if isinstance(h, list) else (h or ""))
    weeks = out.merge(dec[["week", "resident_id", "opinion", "reason", "message_to_neighbor", "heard"]],
                      on=["week", "resident_id"], how="left")
    weeks["period"] = weeks["week"].map(lambda w: "before" if w <= scenario.weeks_before else "after")

    con = duckdb.connect(":memory:")
    con.register("residents_df", residents)
    con.register("weeks_df", weeks)
    con.execute("CREATE TABLE residents AS SELECT * FROM residents_df")
    con.execute("CREATE TABLE weeks AS SELECT * FROM weeks_df")
    con.execute("SET enable_external_access = false")  # no reading files or URLs from SQL
    return con


def safe_query(con, query: str) -> pd.DataFrame:
    q = query.strip().rstrip(";")
    if ";" in q:
        raise ValueError("Only one statement at a time.")
    if not re.match(r"^\s*(select|with)\b", q, re.I) or BLOCKED.search(q):
        raise ValueError("Only read-only SELECT queries are allowed.")
    return con.execute(q).fetchdf().head(MAX_ROWS)


def to_json_rows(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


def system_prompt(record: dict) -> str:
    s = get_scenario(record["scenario"])
    return f"""You are the analyst for a simulation of New York City residents living through a
transit fare change: {s.name}. Weeks 1-{s.weeks_before} at {s.before.name} (${s.before.base_fare:.2f} a
ride, ${s.before.weekly_cap:.0f} weekly cap); weeks {s.weeks_before + 1}-{s.total_weeks} at {s.after.name}
(${s.after.base_fare:.2f}, ${s.after.weekly_cap:.0f} cap). 48 residents, 12 per neighborhood, each an
LLM agent playing a real anonymized Census record.

How the simulation works (get this right when you explain results):
- The residents choose how to travel each week. The engine only prices their choices and
  rejects options they don't have (e.g. a car they don't own). If behavior didn't change,
  that's because the residents chose not to change it, not because the engine held it fixed.
- opinion is one integer per resident per week. Averages over weeks or people are not whole
  numbers: say "averaged" when you report one.

{SCHEMA}

How to work:
- Look at the data with run_sql before making any claim. Never guess a number.
- Use make_chart when a comparison or a trend is the answer.
- Quote at least one resident's own words (reason or message_to_neighbor) when explaining why.
- With 12 residents per neighborhood, one person moves a neighborhood a lot: always say how
  many residents a finding rests on, and flag it when it's one or two.
- This is a simulation of LLM agents, not a survey of real people. Report what the agents did
  in measured language ("in this run", "the simulated residents"); no words like "collapse" or
  "plummeted" for small changes, and no policy verdicts beyond what the numbers show.
- If the question is about a fare, place, policy or time that isn't in the run, your FIRST
  sentence says so (e.g. "This run only simulated fares up to $3.00, so it can't tell us what
  happens at $4."). You may then describe what the run does show, clearly labeled as such.
- Never use these words: massive, dramatic, drastic, collapse, plummet, skyrocket, crisis,
  devastating, unsustainable, catastrophic. Small effects get small words.
- Quotes: copy them exactly from a single reason or message_to_neighbor you saw in a tool
  result, from the resident you attribute them to. Don't join pieces with "..." and don't
  paraphrase inside quotation marks.
- Charts only through make_chart. Never put chart specs, JSON or code in your answer.
- Answer in a few short paragraphs, plain language, for a policy audience."""


def answer(record: dict, question: str, history: list[dict] | None = None) -> dict:
    """Returns {"answer", "tool_calls", "charts", "usage"}."""
    con = build_database(record)
    messages = [{"role": "system", "content": system_prompt(record)}, *(history or []),
                {"role": "user", "content": question}]
    tool_calls, charts, usage = [], [], {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}

    def run_tool(name: str, args: dict) -> str:
        try:
            df = safe_query(con, args.get("query", ""))
            if name == "run_sql":
                return json.dumps(to_json_rows(df))
            if name == "make_chart":
                if df.shape[1] < 2:
                    raise ValueError("A chart needs an x column and at least one numeric column.")
                x, ys = df.columns[0], [c for c in df.columns[1:] if pd.api.types.is_numeric_dtype(df[c])]
                if not ys:
                    raise ValueError("No numeric columns to plot after the first column.")
                charts.append({"type": args.get("chart_type", "bar"), "title": args.get("title", ""),
                               "y_label": args.get("y_label", ""), "labels": df[x].astype(str).tolist(),
                               "series": [{"name": y, "values": df[y].round(2).tolist()} for y in ys]})
                return json.dumps({"chart": len(charts), "rows": len(df), "shown_to_user": True})
            return json.dumps({"error": f"Unknown tool {name}"})
        except Exception as e:
            return json.dumps({"error": f"{type(e).__name__}: {str(e)[:300]}",
                               "hint": "Check table and column names against the schema."})

    for _ in range(MAX_ROUNDS):
        resp = complete(MODEL_SMART, messages, tools=TOOLS)
        for k, v in usage_of(resp).items():
            usage[k] += v
        reply = resp.choices[0].message
        messages.append(reply.model_dump())
        if not reply.tool_calls:
            if (reply.content or "").strip():
                return {"answer": reply.content, "tool_calls": tool_calls, "charts": charts, "usage": usage}
            # Gemini sometimes ends its turn after tool calls without writing anything: ask once more.
            messages.append({"role": "user", "content": "Please write your answer to the question now."})
            continue
        for call in reply.tool_calls:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = run_tool(call.function.name, args)
            tool_calls.append({"agent": "analyst", "name": call.function.name, "args": args, "result": result[:8000]})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    messages.append({"role": "user", "content": "You're out of tool calls. Answer now with what you have."})
    resp = complete(MODEL_SMART, messages)
    return {"answer": resp.choices[0].message.content or "", "tool_calls": tool_calls, "charts": charts, "usage": usage}


if __name__ == "__main__":
    import sys
    from pathlib import Path

    run_file = sorted(Path("runs").glob("*.json"))[-1]
    record = json.loads(run_file.read_text())
    question = " ".join(sys.argv[1:]) or "Who was hit hardest by the fare change, and how did they respond?"
    print(f"Run: {run_file}\nQ: {question}\n")
    out = answer(record, question)
    for c in out["tool_calls"]:
        print(f"[{c['name']}] {c['args'].get('query', '')[:200]}")
    print("\n" + out["answer"])
    print(f"\nCharts: {[c['title'] for c in out['charts']]}   Tokens: {out['usage']}")
