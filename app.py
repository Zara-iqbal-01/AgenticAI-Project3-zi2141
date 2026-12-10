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
from world import SCENARIOS

app = FastAPI()
HERE = Path(__file__).parent

# job_id -> status, and job_id -> the full run (every decision, memory, message).
# In memory, so Cloud Run runs a single instance (--max-instances=1).
jobs: dict[str, dict] = {}
records: dict[str, dict] = {}

# A finished run ships with the app, so visitors can explore right away without waiting.
DEMO = HERE / "data" / "demo_run.json"
if DEMO.exists():
    _demo = json.loads(DEMO.read_text())
    records["demo"] = _demo
    _weeks = SCENARIOS[_demo["scenario"]].total_weeks
    jobs["demo"] = {"status": "done", "week": _weeks, "total_weeks": _weeks,
                    "summary": simulate.summarize(_demo), "error": None}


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


@app.get("/api/scenarios")
def scenarios():
    return [{"key": k, "name": s.name,
             "before": f"${s.before.base_fare:.2f} (cap ${s.before.weekly_cap:.0f})",
             "after": f"${s.after.base_fare:.2f} (cap ${s.after.weekly_cap:.0f})"}
            for k, s in SCENARIOS.items()]


@app.post("/api/simulations")
def start_simulation(req: SimulationRequest):
    if req.scenario not in SCENARIOS:
        raise HTTPException(404, f"Unknown scenario {req.scenario!r}. Options: {list(SCENARIOS)}")
    job_id = uuid.uuid4().hex[:8]
    job = jobs[job_id] = {"status": "running", "week": 0,
                          "total_weeks": SCENARIOS[req.scenario].total_weeks,
                          "summary": None, "error": None}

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
