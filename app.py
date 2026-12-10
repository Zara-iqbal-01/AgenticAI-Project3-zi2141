"""Web app: start a simulation in the background, poll its progress, show the results."""
import os
import threading
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import simulate
from world import SCENARIOS

app = FastAPI()

# job_id -> status, and job_id -> the full run (every decision, memory, message).
# In memory, so Cloud Run runs a single instance (--max-instances=1).
jobs: dict[str, dict] = {}
records: dict[str, dict] = {}


class SimulationRequest(BaseModel):
    scenario: str = "jan-2026-hike"


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")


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


if __name__ == "__main__":
    # Cloud Run sets PORT and needs 0.0.0.0; locally this is http://localhost:8000
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
