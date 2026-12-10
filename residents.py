"""Resident agents: an LLM plays each Census-based resident, one decision per week.

Prompt layout is cache-aware: RULES is identical for every resident and every week, so it
goes first; the persona, memory and this week's observation (the parts that differ) go last.

Memory per resident (fields on world.Resident):
  notes       last few weeks in their own words, kept verbatim (trimmed to MAX_NOTES)
  reflection  a running summary of everything older, rewritten every REFLECT_EVERY weeks
  inbox       what neighbors said last week, read at the start of this week
"""
import os
import re

from llm import MODEL_FAST, complete_json
from world import ERRAND_TRIPS_PER_WEEK, MAX_ERRAND_TRIPS, MODES, Resident, Scenario, cost_menu, observation

# Experiment switch: SHOW_COSTS=1 gives each resident an engine-priced menu of what every
# option would cost them this week. Baseline runs leave it off.
SHOW_COSTS = os.environ.get("SHOW_COSTS", "0") == "1"

MAX_NOTES = 2          # context trimming: only the latest weeks stay word for word
REFLECT_EVERY = 3      # context summarization: fold older notes into the reflection
MAX_MESSAGE_CHARS = 220

RULES = f"""You are role-playing one real New York City resident in a simulation of how people
respond to transit fare policy. The resident is based on an anonymized U.S. Census record.

Each week you decide how this person gets around:
- commute_mode: how they get to work this week (null if they don't commute).
- errand_mode: how they make other trips (groceries, appointments, visits).
- errand_trips: how many errand trips they make this week (0 to {MAX_ERRAND_TRIPS}; most
  people make about {ERRAND_TRIPS_PER_WEEK}).
Only choose from the options listed for this person. Modes: {", ".join(MODES)}.

Also report:
- opinion: what this person thinks of the current subway/bus fares, from -2 (strongly
  against) to 2 (strongly in favor). 0 means they don't care much either way.
- message_to_neighbor: one short thing they might say to a neighbor about getting around
  this week, in their own voice, or an empty string if nothing comes up. Plain sentences,
  under {MAX_MESSAGE_CHARS} characters.
- reason: one or two sentences, first person, on why they chose what they chose.
  Write the reason first, then the choices.

You may be shown what you remember from earlier weeks and what neighbors told you.
Neighbors are people like you; their views can matter to you or not.

Decide as this specific person realistically would, given their money, job and habits."""

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "commute_mode": {"type": "string", "enum": list(MODES), "nullable": True},
        "errand_mode": {"type": "string", "enum": list(MODES)},
        "errand_trips": {"type": "integer"},
        "opinion": {"type": "integer"},
        "message_to_neighbor": {"type": "string"},
    },
    "required": ["reason", "commute_mode", "errand_mode", "errand_trips", "opinion", "message_to_neighbor"],
}

REFLECTION_SCHEMA = {"type": "object", "properties": {"reflection": {"type": "string"}},
                     "required": ["reflection"]}


# --- Prompt pieces ---

def persona(r: Resident) -> str:
    p = r.profile
    job = p["employment"]
    if r.commutes:
        job += f", commutes about {p['commute_minutes']} minutes each way"
    elif p.get("commute_mode") == "works from home":
        job += ", works from home"
    car = f"{p['vehicles']} vehicle(s) in the household" if r.has_car else "no car in the household"
    return (f"You are a {p['age']}-year-old {p['sex']} living in {p['neighborhood']}, New York City. "
            f"Employment: {job}. Education: {p['education']}. "
            f"Household of {p['household_size']} with a combined income of ${p['household_income']:,} a year; "
            f"{car}.")


def current_habits(r: Resident) -> str:
    return (f"Your current habits: commute by {r.commute_mode or 'n/a'}, errands by {r.errand_mode}, "
            f"{r.errand_trips} errand trips a week.")


def memory_block(r: Resident) -> str:
    parts = []
    if r.reflection:
        parts.append(f"What you've come to think so far: {r.reflection}")
    if r.notes:
        parts.append("Recent weeks:\n" + "\n".join(f"- {n}" for n in r.notes))
    if r.inbox:
        parts.append("What neighbors told you last week:\n" + "\n".join(f'- "{m}"' for m in r.inbox))
    return "\n\n".join(parts)


# --- Guardrail: check a decision before it enters the world ---

def check_decision(d: dict) -> list[str]:
    """Problems with a decision the schema can't catch. Empty list = OK.

    The JSON schema guarantees shape; this catches bad content: out-of-range numbers and
    degenerate text (flash-lite sometimes glues words or trails into junk mid-sentence).
    """
    problems = []
    if not isinstance(d.get("opinion"), int) or not -2 <= d["opinion"] <= 2:
        problems.append(f"opinion must be an integer from -2 to 2, got {d.get('opinion')!r}")
    if not isinstance(d.get("errand_trips"), int) or not 0 <= d["errand_trips"] <= MAX_ERRAND_TRIPS:
        problems.append(f"errand_trips must be 0-{MAX_ERRAND_TRIPS}, got {d.get('errand_trips')!r}")
    for field in ("message_to_neighbor", "reason"):
        text = d.get(field) or ""
        if len(text) > MAX_MESSAGE_CHARS * 2 or (field == "message_to_neighbor" and len(text) > MAX_MESSAGE_CHARS):
            problems.append(f"{field} is too long ({len(text)} characters)")
        if re.search(r"[.,;:!?]{2,}", text.replace("...", "")) or re.search(r"\b\w{25,}\b", text):
            problems.append(f"{field} looks garbled: {text[:80]!r}")
    return problems


# --- Agent calls ---

def decide(r: Resident, week: int, scenario: Scenario) -> tuple[dict, dict]:
    """One weekly decision. Returns (choice, usage).

    If the guardrail finds problems, the model gets one retry with the problems spelled out.
    If it still fails, bad numbers are dropped (the engine keeps last week's habits) and bad
    text is blanked, so one broken answer never crashes the run or spreads to neighbors.
    """
    opts = r.options()
    user = "\n\n".join(filter(None, [
        persona(r),
        current_habits(r),
        memory_block(r),
        observation(r, week, scenario),
        ("What your options would cost you this week (walking or biking costs nothing but takes "
         "longer and isn't practical for every trip or every person):\n" + "\n".join(f"- {line}" for line in
            cost_menu(r, scenario.policy_for(week)))) if SHOW_COSTS else "",
        f"Your options this week: commute_mode {opts['commute_modes']}, "
        f"errand_mode {opts['errand_modes']}, errand_trips 0-{MAX_ERRAND_TRIPS}.",
    ]))
    messages = [{"role": "system", "content": RULES}, {"role": "user", "content": user}]
    usage_total = {}
    try:
        choice, usage = complete_json(MODEL_FAST, messages, DECISION_SCHEMA)
        usage_total = usage
        problems = check_decision(choice)
        if problems:
            retry = messages + [{"role": "assistant", "content": str(choice)},
                                {"role": "user", "content": "Your answer had problems: " + "; ".join(problems)
                                 + ". Answer again with valid values and plain, readable sentences."}]
            choice, usage = complete_json(MODEL_FAST, retry, DECISION_SCHEMA)
            usage_total = {k: usage_total.get(k, 0) + usage.get(k, 0) for k in usage}
            still = check_decision(choice)
            choice["guardrail"] = {"first_try": problems, "after_retry": still}
            if still:
                for field in ("opinion", "errand_trips"):
                    if any(p.startswith(field) for p in still):
                        choice.pop(field, None)
                for field in ("message_to_neighbor", "reason"):
                    if any(p.startswith(field) for p in still):
                        choice[field] = ""
        return choice, usage_total
    except Exception as e:  # a failed call shouldn't crash 48 residents
        return {"error": f"{type(e).__name__}: {str(e)[:200]}"}, usage_total


def remember(r: Resident, week: int, choice: dict, outcome: dict):
    """After the week: write a note in the resident's own words, clear the inbox."""
    note = f"Week {week}: paid ${outcome['base_fare']:.2f} a ride, spent ${outcome['total_cost']:.2f} getting around."
    if choice.get("reason"):
        note += f" {choice['reason']}"
    if r.inbox:
        note += f" (Neighbors said: {' / '.join(r.inbox)})"
    r.notes.append(note)
    r.inbox = []


def reflect(r: Resident) -> dict:
    """Context summarization: fold notes into the running reflection, keep the latest few.

    Returns usage. Without this, prompts grow every week; with it they stay roughly flat.
    """
    if len(r.notes) <= MAX_NOTES:
        return {}
    older, r.notes = r.notes[:-MAX_NOTES], r.notes[-MAX_NOTES:]
    prompt = (f"{persona(r)}\n\nYour summary so far: {r.reflection or '(none yet)'}\n\n"
              "Older weeks to fold in:\n" + "\n".join(f"- {n}" for n in older) +
              "\n\nRewrite your summary in 2-3 first-person sentences: what you've noticed about "
              "fares, what it costs you, what neighbors think, and how you've been getting around. "
              "Keep concrete numbers. Don't invent anything that isn't above.")
    try:
        out, usage = complete_json(MODEL_FAST, [{"role": "user", "content": prompt}], REFLECTION_SCHEMA)
        r.reflection = out.get("reflection", r.reflection)[:600]
        return usage
    except Exception:
        r.notes = older + r.notes  # keep everything; try again next time
        return {}


if __name__ == "__main__":
    # Smoke test: two residents decide in week 3 (the first week at the new fare)
    from world import SCENARIOS, load_population

    scenario = SCENARIOS["jan-2026-hike"]
    residents = load_population()
    for r in (residents[0], residents[-1]):  # one from Mott Haven, one from the Upper West Side
        r.inbox = ["Did you see the fare went up again? Ten cents here, ten cents there."]
        print("=" * 80)
        print(persona(r))
        print(memory_block(r))
        print(observation(r, 3, scenario))
        choice, usage = decide(r, 3, scenario)
        print("\nDecision:", choice)
        print("Tokens:", usage)
