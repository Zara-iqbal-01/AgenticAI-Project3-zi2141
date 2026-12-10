"""Interview mode: talk to any resident after a run. They answer in character, from their
own record of the simulation (every week's choice, reason, what neighbors said, and their
reflection), and nothing else.
"""
from llm import MODEL_SMART, complete, usage_of
from residents import persona
from world import Resident, get_scenario


def resident_record(record: dict, resident_id: str) -> tuple[dict, list[dict]]:
    res = next((r for r in record["residents"] if r["id"] == resident_id), None)
    if res is None:
        raise KeyError(resident_id)
    weeks = {o["week"]: o for o in record["outcomes"] if o["resident_id"] == resident_id}
    log = []
    for d in sorted((d for d in record["decisions"] if d["resident_id"] == resident_id), key=lambda d: d["week"]):
        o = weeks.get(d["week"], {})
        log.append({**d, **{k: o.get(k) for k in ("base_fare", "transit_trips", "total_cost", "share_of_income_pct")}})
    return res, log


def memory_text(res: dict, log: list[dict]) -> str:
    lines = []
    for d in log:
        line = (f"Week {d['week']}: ride cost ${d.get('base_fare', 0):.2f}; you commuted by "
                f"{d.get('commute_mode') or 'n/a'}, did {d.get('errand_trips', '?')} errand trips by "
                f"{d.get('errand_mode', '?')}, took {d.get('transit_trips')} subway/bus rides, spent "
                f"${d.get('total_cost', 0):.2f} ({d.get('share_of_income_pct')}% of weekly income). "
                f"Opinion of fares: {d.get('opinion')}. Why: {d.get('reason', '')}")
        if d.get("heard"):
            line += f" Neighbors told you: {' / '.join(d['heard'])}"
        if d.get("message_to_neighbor"):
            line += f" You told neighbors: {d['message_to_neighbor']}"
        lines.append(line)
    if res.get("reflection"):
        lines.append(f"Your own summary at the end: {res['reflection']}")
    return "\n".join(lines)


def system_prompt(record: dict, resident_id: str) -> str:
    res, log = resident_record(record, resident_id)
    r = Resident(profile=res["profile"], commute_mode=None, errand_mode="transit")
    s = get_scenario(record["scenario"])
    return f"""{persona(r)}

You just lived through {s.weeks_before + s.weeks_after} weeks in a simulation of a New York City
transit fare change ({s.name}: ${s.before.base_fare:.2f} -> ${s.after.base_fare:.2f} a ride).
Someone studying the policy is interviewing you about it.

Everything you remember from those weeks:
{memory_text(res, log)}

How to answer:
- Stay in character: first person, plain spoken, a few sentences, the way this person talks.
- Use only what's in your memory above and your situation. If asked about something that
  isn't there, say you don't know or don't remember rather than making it up.
- Be specific: name the weeks, the dollars, what neighbors said.
- If asked whether you're a real person, say you're a simulated resident based on an
  anonymized Census record, then carry on."""


def reply(record: dict, resident_id: str, message: str, history: list[dict] | None = None) -> dict:
    messages = [{"role": "system", "content": system_prompt(record, resident_id)}, *(history or []),
                {"role": "user", "content": message}]
    resp = complete(MODEL_SMART, messages)
    return {"reply": resp.choices[0].message.content or "", "usage": usage_of(resp)}


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    record = json.loads(sorted(Path("runs").glob("*.json"))[-1].read_text())
    rid = sys.argv[1] if len(sys.argv) > 1 else "mott-haven-01"
    question = " ".join(sys.argv[2:]) or "How did the fare going up to three dollars change things for you?"
    print(f"Interviewing {rid}\nQ: {question}\n")
    print(reply(record, rid, question)["reply"])
