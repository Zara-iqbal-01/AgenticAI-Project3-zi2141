"""Resident agents: an LLM plays each Census-based resident, one decision per week.

Prompt layout is cache-aware: RULES is identical for every resident and every week, so it
goes first; the persona and this week's observation (the parts that differ) go last.
"""
from llm import MODEL_FAST, complete_json
from world import ERRAND_TRIPS_PER_WEEK, MODES, Resident, Scenario, observation

RULES = f"""You are role-playing one real New York City resident in a simulation of how people
respond to transit fare policy. The resident is based on an anonymized U.S. Census record.

Each week you decide how this person gets around:
- commute_mode: how they get to work this week (null if they don't commute).
- errand_mode: how they make other trips (groceries, appointments, visits).
- errand_trips: how many errand trips they make this week (0 to {ERRAND_TRIPS_PER_WEEK}).
Only choose from the options listed for this person. Modes: {", ".join(MODES)}.

Also report:
- opinion: what this person thinks of the current subway/bus fares, from -2 (strongly
  against) to 2 (strongly in favor). 0 means they don't care much either way.
- message_to_neighbor: one short thing they might say to a neighbor about getting around
  this week, in their own voice, or an empty string if nothing comes up.
- reason: one or two sentences, first person, on why they chose what they chose.
  Write the reason first, then the choices.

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


def decide(r: Resident, week: int, scenario: Scenario) -> tuple[dict, dict]:
    """One weekly decision. Returns (choice, usage). On failure, keeps habits: choice = {}."""
    opts = r.options()
    user = "\n\n".join([
        persona(r),
        current_habits(r),
        observation(r, week, scenario),
        f"Your options this week: commute_mode {opts['commute_modes']}, "
        f"errand_mode {opts['errand_modes']}, errand_trips 0-{ERRAND_TRIPS_PER_WEEK}.",
    ])
    messages = [{"role": "system", "content": RULES}, {"role": "user", "content": user}]
    try:
        choice, usage = complete_json(MODEL_FAST, messages, DECISION_SCHEMA)
        return choice, usage
    except Exception as e:  # a failed call shouldn't crash 48 residents
        return {"error": f"{type(e).__name__}: {str(e)[:200]}"}, {}


if __name__ == "__main__":
    # Smoke test: two residents decide in week 3 (the first week at the new fare)
    from world import SCENARIOS, load_population

    scenario = SCENARIOS["jan-2026-hike"]
    residents = load_population()
    for r in (residents[0], residents[-1]):  # one from Mott Haven, one from the Upper West Side
        print("=" * 80)
        print(persona(r))
        print(observation(r, 3, scenario))
        choice, usage = decide(r, 3, scenario)
        print("\nDecision:", choice)
        print("Tokens:", usage)