# Fare Hike Simulator

**Live app:** https://agenticai-project3-zi2141-794759227353.us-central1.run.app

What happens to New Yorkers when the subway fare changes? This app simulates it. 48 residents,
sampled from real 2023 Census records in four neighborhoods (Mott Haven, Jackson Heights, Bay Ridge,
Upper West Side), each played by an LLM agent with a budget, a commute, a memory and neighbors to talk
to, live through a fare change week by week. A deterministic engine prices every choice they make.
You can watch them in an illustrated neighborhood, stop anyone to interview them, and ask an analyst
agent (Text2SQL) what happened.

Scenarios: the real January 2026 hike ($2.90 → $3.00), what-ifs ($5, $2, free) and any fare you type.

## Three tasks to try

Every task below uses a **saved run** that loads instantly. Running a brand-new simulation (task 3)
calls the model ~400 times and takes 2–5 minutes.

### 1. Watch a $5 fare hit the Bronx, then interview someone
1. Open the live app. You land on the **Neighborhoods** tab with **Mott Haven** selected.
2. In the dropdown pick **"What if the fare rose to $5?"** and click **Show saved run**.
3. Drag the week slider to **3**.
   **You should see** an orange "Fare is now $5.00 a ride" banner, the fare sign at the 138 St station
   change to $5.00, and the dots above residents' heads turn orange/red with ▼ marks (opinion dropping),
   while people keep walking into the station (ridership didn't change; see Findings).
4. Click any resident.
   **You should see** them stop, and a side panel with their Census profile, what they did that week
   and why (their own words), and a week-by-week opinion chart with the fare change marked.
5. Type *"How are the fares treating you?"* and press **Ask**.
   **You should see**, in 5–15 seconds, an in-character answer that cites their actual spending and
   weeks, also shown as a speech bubble on the street. Click **Let them go ▸** to resume.

### 2. Ask the analyst what happened
1. Pick **"January 2026 fare hike"**, click **Show saved run**, open the **Ask the analyst** tab.
2. Click the suggestion **"Who was hit hardest by the fare change, and how did they respond?"**
   **You should see**, in 20–60 seconds, a short answer with numbers, how many residents each
   finding rests on, and verbatim resident quotes. Expand **"tool calls"** to see the SQL it ran.
3. Ask **"What would happen at a $4 fare?"**
   **You should see** the first sentence say this run only simulated fares up to $3.00, so it
   can't answer directly.

### 3. Test a fare of your own
1. In the dropdown pick **"Try any fare…"**, type **4.00**, click **Run a new simulation**.
   **You should see** "48 residents deciding… week N of 6" count up. It takes 2–5 minutes.
2. When it finishes, open **Overview**.
   **You should see** the ridership change next to the typical real-world response for that fare
   (a −0.3 fare elasticity: about −8% at $4), and opinion before vs after by neighborhood.
   The Neighborhoods tab now animates your run.

## Concepts used

| Group | Concept | Where |
|---|---|---|
| Tools & harnesses | **Structured output**: every resident decision is schema-checked JSON | `residents.py` (`DECISION_SCHEMA`), `llm.py` (`complete_json`) |
| Tools & harnesses | **Guardrails**: decisions validated, one retry with feedback, bad text blanked; engine rejects options a resident doesn't have; read-only SQL | `residents.py` (`check_decision`), `world.py` (`apply_choice`), `analyst.py` (`safe_query`) |
| Tools & harnesses | **RunContext / state**: world engine holds each resident's state, history and memory | `world.py` (`Resident`, `Scenario`) |
| Multi-agent | **Parallel fan-out**: 48 residents decide at once each week | `simulate.py` (`run`) |
| Multi-agent | **Inbox + background agents**: simulations run in a background thread, the page polls; residents' messages land in neighbors' inboxes | `app.py`, `simulate.py` |
| Memory & context | **Context trimming + summarization**: last 2 weeks verbatim, older weeks folded into a reflection every 3 weeks | `residents.py` (`remember`, `reflect`) |
| Text2SQL | **Text2SQL** over each run in DuckDB, with a written schema | `analyst.py` |
| Text2SQL | **Permissions on data access**: single SELECTs only, file/network access off inside DuckDB | `analyst.py` (`safe_query`, `build_database`) |
| Text2SQL | **Generating charts** via a `make_chart` tool | `analyst.py`, `index.html` |
| Evaluation | **Offline eval suite**: 15 gold questions, SQL-computed answers, deterministic checks | `evals/analyst_eval.py`, `evals/checks.py` |
| Evaluation | **Model-as-judge with rubric** (analyst and interviews) | `evals/judge.py` |
| Evaluation | **pass@k / pass^k**: which findings hold across 5 independent runs | `evals/stability.py` |
| Evaluation | **Hill-climbing write-up** | `evals/hillclimb.md` |

## How it works

```
Census PUMS (2023) ──build_population.py──> data/population.json   (48 residents, stratified sample)
                                                      │
          ┌───────────────── each week ───────────────┴──────────────────┐
          │  world.py: observation (fare, last week's costs)             │
          │  residents.py: 48 LLM decisions in parallel (flash-lite),    │
          │      schema + guardrail, memory notes, reflections           │
          │  world.py: engine prices every choice, rejects impossible    │
          │  simulate.py: messages delivered to neighbors' inboxes       │
          └──────────────────────────────────────────────────────────────┘
                                                      │
                     run record (decisions, costs, messages, memory)
                 ┌────────────────────┼────────────────────┐
           index.html            analyst.py             interview.py
        neighborhoods        Text2SQL + charts      talk to any resident
         + overview          (DuckDB, flash)        (from their own log)
```

## Findings so far

- A 10-cent hike changes nobody's travel (5 of 5 runs) and lowers opinion of fares a little.
- Lower-income neighborhoods sour more than higher-income ones in 4 of 5 runs; "Mott Haven sours
  more than the Upper West Side" holds in only 3 of 5, so we don't claim it.
- At a **$5 fare, opinion falls sharply everywhere, yet ridership doesn't move** (0% vs about −14% for
  real riders). Free transit raises ridership 17%. The agents get angry, not mobile.

Details: `evals/hillclimb.md`.

## Run it locally

```bash
gcloud auth application-default login          # Vertex AI access
uv run python app.py                           # http://localhost:8000
uv run python simulate.py hike-to-5            # one simulation in the terminal
SHOW_COSTS=1 uv run python simulate.py hike-to-5   # experiment: residents see a priced menu of options
uv run python -m evals.analyst_eval            # analyst eval (15 questions)
uv run python -m evals.interview_eval          # interview hallucination probes
uv run python -m evals.stability               # 5 runs, pass^k on findings
```

Rebuild the population from Census data (only needed once): download `csv_pny.zip` and `csv_hny.zip`
(2023 ACS 1-year PUMS, New York) into `data/raw/`, unzip, run `uv run python build_population.py`.
