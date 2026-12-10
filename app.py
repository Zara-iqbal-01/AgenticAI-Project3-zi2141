"""Web app: run simulations in the background, then explore a run three ways:
an overview, an analyst agent that writes SQL over it, and interviews with any resident."""
import json
import os
import threading
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import analyst
import interview
import simulate
from world import MAX_FARE, MIN_FARE, SCENARIOS, get_scenario

app = FastAPI()
HERE = Path(__file__).parent

# job_id -> status, and job_id -> the full run (every decision, memory, message).
# In memory, so Cloud Run runs a single instance (--max-instances=1).
jobs: dict[str, dict] = {}
records: dict[str, dict] = {}

# Finished runs ship with the app (data/demo_run*.json), so visitors can explore right away.
# Job id "demo-<scenario>"; plain "demo" stays the January 2026 hike.
for _path in sorted((HERE / "data").glob("demo_run*.json")):
    _demo = json.loads(_path.read_text())
    _weeks = get_scenario(_demo["scenario"]).total_weeks
    _summary = simulate.summarize(_demo)
    for _id in {f"demo-{_demo['scenario']}", *(["demo"] if _demo["scenario"] == "jan-2026-hike" else [])}:
        records[_id] = _demo
        jobs[_id] = {"status": "done", "week": _weeks, "total_weeks": _weeks, "summary": _summary,
                     "error": None, "scenario": _demo["scenario"]}


class SimulationRequest(BaseModel):
    scenario: str = "jan-2026-hike"


class AskRequest(BaseModel):
    question: str
    history: list[dict] = []


class InterviewRequest(BaseModel):
    resident_id: str
    message: str
    history: list[dict] = []


def _record(job_id: str) -> dict:
    if job_id not in records:
        raise HTTPException(404, "No finished run with that id. Use 'demo' or start a new simulation.")
    return records[job_id]


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


def _fare(p) -> str:
    return "free" if p.base_fare == 0 else f"${p.base_fare:.2f} (cap ${p.weekly_cap:.0f})"


@app.get("/api/scenarios")
def scenarios():
    """Preset scenarios, which have a saved demo run, plus the range allowed for custom fares."""
    return {"presets": [{"key": k, "name": s.name, "before": _fare(s.before), "after": _fare(s.after),
                         "demo": f"demo-{k}" if f"demo-{k}" in records else None}
                        for k, s in SCENARIOS.items()],
            "custom": {"min_fare": MIN_FARE, "max_fare": MAX_FARE, "key_format": "custom-<fare>"}}


@app.post("/api/simulations")
def start_simulation(req: SimulationRequest):
    try:
        scenario = get_scenario(req.scenario)
    except KeyError:
        raise HTTPException(404, f"Unknown scenario {req.scenario!r}. Use one of {list(SCENARIOS)} "
                                 f"or 'custom-<fare>' with a fare from ${MIN_FARE:.0f} to ${MAX_FARE:.0f}.")
    job_id = uuid.uuid4().hex[:8]
    job = jobs[job_id] = {"status": "running", "week": 0, "total_weeks": scenario.total_weeks,
                          "summary": None, "error": None, "scenario": req.scenario}

    def work():
        try:
            record = simulate.run(req.scenario, on_progress=lambda w, _: job.update(week=w), save=False)
            records[job_id] = record
            job.update(status="done", summary=simulate.summarize(record))
        except Exception as e:
            job.update(status="failed", error=f"{type(e).__name__}: {str(e)[:300]}")

    threading.Thread(target=work, daemon=True).start()  # background agent: the page polls
    return {"job_id": job_id, **job}


@app.get("/api/simulations/{job_id}")
def simulation_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Unknown job. The server may have restarted; start a new simulation.")
    return {"job_id": job_id, **jobs[job_id]}


@app.get("/api/simulations/{job_id}/residents")
def residents(job_id: str):
    record = _record(job_id)
    by_res: dict[str, list] = {}
    for d in record["decisions"]:
        by_res.setdefault(d["resident_id"], []).append(d)
    out = []
    for r in record["residents"]:
        p, ds = r["profile"], sorted(by_res.get(r["id"], []), key=lambda d: d["week"])
        out.append({
            "id": r["id"], "neighborhood": p["neighborhood"], "age": p["age"], "sex": p["sex"],
            "employment": p["employment"], "household_income": p["household_income"],
            "household_size": p["household_size"], "vehicles": p["vehicles"],
            "opinion_start": ds[0].get("opinion") if ds else None,
            "opinion_end": ds[-1].get("opinion") if ds else None,
            "last_reason": ds[-1].get("reason", "") if ds else "",
            "reflection": r.get("reflection", ""),
        })
    return out


@app.get("/api/simulations/{job_id}/timeline")
def timeline(job_id: str):
    """Everything the neighborhood view animates: each resident's profile and, week by week,
    what they chose, paid, felt and said."""
    record = _record(job_id)
    scenario = get_scenario(record["scenario"])
    outcomes = {(o["resident_id"], o["week"]): o for o in record["outcomes"]}
    weeks_by_res: dict[str, list] = {}
    for d in sorted(record["decisions"], key=lambda d: d["week"]):
        o = outcomes.get((d["resident_id"], d["week"]), {})
        weeks_by_res.setdefault(d["resident_id"], []).append({
            "week": d["week"], "base_fare": o.get("base_fare"),
            "commute_mode": o.get("commute_mode"), "errand_mode": o.get("errand_mode"),
            "errand_trips": o.get("errand_trips"), "transit_trips": o.get("transit_trips"),
            "total_cost": o.get("total_cost"), "share_of_income_pct": o.get("share_of_income_pct"),
            "opinion": d.get("opinion"), "reason": d.get("reason", ""),
            "message": d.get("message_to_neighbor", ""), "heard": d.get("heard", []),
        })
    return {
        "scenario": scenario.name, "weeks_before": scenario.weeks_before, "total_weeks": scenario.total_weeks,
        "fares": [scenario.policy_for(w).base_fare for w in range(1, scenario.total_weeks + 1)],
        "residents": [{"id": r["id"], **{k: r["profile"].get(k) for k in
                                         ("neighborhood", "age", "sex", "employment", "household_income",
                                          "household_size", "vehicles", "education", "commute_minutes")},
                       "reflection": r.get("reflection", ""), "neighbors": r.get("neighbors", []),
                       "weeks": weeks_by_res.get(r["id"], [])}
                      for r in record["residents"]],
    }


@app.post("/api/simulations/{job_id}/ask")
def ask(job_id: str, req: AskRequest):
    return analyst.answer(_record(job_id), req.question, req.history)


@app.post("/api/simulations/{job_id}/interview")
def interview_resident(job_id: str, req: InterviewRequest):
    try:
        return interview.reply(_record(job_id), req.resident_id, req.message, req.history)
    except KeyError:
        raise HTTPException(404, f"No resident {req.resident_id!r} in this run.")


if __name__ == "__main__":
    # Cloud Run sets PORT and needs 0.0.0.0; locally this is http://localhost:8000
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
