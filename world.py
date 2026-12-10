"""World engine: the deterministic half of the simulation.

LLM residents only choose what to do each week. This module knows the rules and does the
math: what the fare policy is, which options each resident actually has, what their choices
cost, and how big that cost is next to their income. Same inputs -> same outputs, no model.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

POPULATION = Path(__file__).parent / "data" / "population.json"

# --- Assumptions (rough NYC estimates; listed so DESIGN.md can state them) ---
CAR_COST_PER_TRIP = 9.00       # gas + parking/tolls for a typical trip
TAXI_COST_PER_TRIP = 22.00     # yellow cab / rideshare
COMMUTE_TRIPS_PER_WEEK = 10    # 5 workdays x round trip
ERRAND_TRIPS_PER_WEEK = 4      # usual errand trips: groceries, appointments, visits
MAX_ERRAND_TRIPS = 6           # room to ride MORE when fares fall, not only less when they rise
SHORT_COMMUTE_MINUTES = 25     # at or under this, walking/biking is realistic

MODES = ("transit", "car", "walk_bike", "taxi", "other")

# Census commute mode -> simulation mode
CENSUS_TO_MODE = {"subway": "transit", "bus": "transit", "light rail": "transit",
                  "car": "car", "motorcycle": "car", "walk": "walk_bike", "bike": "walk_bike",
                  "taxi": "taxi", "ferry": "other", "commuter rail": "other", "other": "other"}


# --- Policy ---

@dataclass(frozen=True)
class Policy:
    name: str
    base_fare: float
    weekly_cap: float  # OMNY: you never pay more than this in 7 days

    def transit_cost(self, trips: int) -> float:
        return round(min(trips * self.base_fare, self.weekly_cap), 2)


@dataclass(frozen=True)
class Scenario:
    name: str
    before: Policy
    after: Policy
    weeks_before: int = 2
    weeks_after: int = 4

    def policy_for(self, week: int) -> Policy:  # weeks start at 1
        return self.before if week <= self.weeks_before else self.after

    @property
    def total_weeks(self) -> int:
        return self.weeks_before + self.weeks_after


CURRENT = Policy("2026 fares", base_fare=3.00, weekly_cap=35.00)
CAP_RIDES = CURRENT.weekly_cap / CURRENT.base_fare  # the cap is worth ~11.7 rides; keep that ratio


def fare_policy(fare: float, name: str | None = None) -> Policy:
    return Policy(name or f"${fare:.2f} fare", base_fare=round(fare, 2), weekly_cap=round(fare * CAP_RIDES))


SCENARIOS = {
    "jan-2026-hike": Scenario(
        "January 2026 fare hike",
        before=Policy("2023 fares", base_fare=2.90, weekly_cap=34.00),
        after=CURRENT,
    ),
    "hike-to-5": Scenario("What if the fare rose to $5?", before=CURRENT, after=fare_policy(5.00)),
    "cut-to-2": Scenario("What if the fare fell to $2?", before=CURRENT, after=fare_policy(2.00)),
    "free-transit": Scenario("What if subways and buses were free?", before=CURRENT,
                             after=fare_policy(0.00, "free transit")),
}

MIN_FARE, MAX_FARE = 0.0, 10.0


def get_scenario(key: str) -> Scenario:
    """A preset scenario, or 'custom-4.25' for any fare from today's $3.00 to $4.25."""
    if key in SCENARIOS:
        return SCENARIOS[key]
    if key.startswith("custom-"):
        try:
            fare = float(key.removeprefix("custom-"))
        except ValueError:
            raise KeyError(key)
        if MIN_FARE <= fare <= MAX_FARE:
            return Scenario(f"What if the fare were ${fare:.2f}?", before=CURRENT, after=fare_policy(fare))
    raise KeyError(key)


# --- Residents ---

@dataclass
class Resident:
    profile: dict                 # one record from population.json
    commute_mode: str | None      # current choice (one of MODES), None = no commute
    errand_mode: str
    errand_trips: int = ERRAND_TRIPS_PER_WEEK
    history: list = field(default_factory=list)  # one outcome dict per week
    # Memory (filled by residents.py): recent weekly notes, a running summary of older
    # weeks, and messages from neighbors waiting to be read next week.
    notes: list = field(default_factory=list)
    reflection: str = ""
    inbox: list = field(default_factory=list)

    @property
    def id(self) -> str:
        return self.profile["id"]

    @property
    def has_car(self) -> bool:
        return (self.profile.get("vehicles") or 0) > 0

    @property
    def commutes(self) -> bool:
        return self.profile.get("commute_mode") not in (None, "works from home")

    @property
    def weekly_income(self) -> float:
        """Household income per person, per week. Personal income misleads for people who
        earn little themselves but live in a well-off household (students, spouses, retirees)."""
        p = self.profile
        yearly = (p.get("household_income") or 0) / max(p.get("household_size") or 1, 1)
        return max(yearly / 52, 1.0)

    def options(self) -> dict:
        """What this resident can actually choose. The LLM sees this; the engine enforces it."""
        def allowed(short: bool) -> list[str]:
            modes = ["transit", "taxi"]
            if self.has_car:
                modes.append("car")
            if short:
                modes.append("walk_bike")
            return modes

        minutes = self.profile.get("commute_minutes") or 99
        commute = None
        if self.commutes:
            commute = allowed(short=minutes <= SHORT_COMMUTE_MINUTES or self.commute_mode == "walk_bike")
            if self.commute_mode == "other":
                commute.append("other")
        return {"commute_modes": commute, "errand_modes": allowed(short=True),
                "errand_trips": [0, MAX_ERRAND_TRIPS]}


def load_population() -> list[Resident]:
    residents = []
    for p in json.loads(POPULATION.read_text()):
        commute = CENSUS_TO_MODE.get(p.get("commute_mode")) if p.get("commute_mode") not in (None, "works from home") else None
        has_car = (p.get("vehicles") or 0) > 0
        errand = "car" if has_car and commute == "car" else "transit"
        residents.append(Resident(profile=p, commute_mode=commute, errand_mode=errand))
    return residents


# --- One week ---

def price_week(commute: str | None, errand: str, trips: int, policy: Policy) -> tuple[dict, dict, float]:
    """Pure pricing: trips by mode, cost by mode, total for one week. No side effects."""
    by_mode = {m: 0 for m in MODES}
    if commute:
        by_mode[commute] += COMMUTE_TRIPS_PER_WEEK
    by_mode[errand] += trips
    cost = {
        "transit": policy.transit_cost(by_mode["transit"]),
        "car": by_mode["car"] * CAR_COST_PER_TRIP,
        "taxi": by_mode["taxi"] * TAXI_COST_PER_TRIP,
    }
    return by_mode, cost, round(sum(cost.values()), 2)


def cost_menu(r: Resident, policy: Policy) -> list[str]:
    """What each realistic choice would cost this resident this week, priced by the engine.
    Used by the SHOW_COSTS experiment: do agents change behavior once the trade-offs are explicit?"""
    opts, lines = r.options(), []
    commutes = opts["commute_modes"] or [None]
    for c in commutes:
        for e in opts["errand_modes"]:
            for t in sorted({0, r.errand_trips, ERRAND_TRIPS_PER_WEEK}):
                if e != r.errand_mode and t == 0:
                    continue
                _, _, total = price_week(c, e, t, policy)
                label = (f"commute by {c}, " if c else "") + (f"{t} errand trips by {e}" if t else "skip errands")
                lines.append((total, f"{label}: ${total:.2f}/week ({100 * total / r.weekly_income:.1f}% of your income)"))
    lines.sort()
    seen, out = set(), []
    for total, text in lines:
        if text not in seen:
            seen.add(text); out.append(text)
    return out[:8]


def apply_choice(r: Resident, choice: dict, policy: Policy, week: int) -> dict:
    """Validate a resident's choice against their options, then cost it out.

    Invalid picks (a car they don't own, a mode that doesn't exist) are rejected and the
    resident keeps last week's choice. Every rejection is logged: it's a guardrail metric.
    """
    opts, violations = r.options(), []

    commute = choice.get("commute_mode", r.commute_mode)
    if opts["commute_modes"] is None:
        commute = None
    elif commute not in opts["commute_modes"]:
        violations.append(f"commute_mode {commute!r} not in {opts['commute_modes']}")
        commute = r.commute_mode

    errand = choice.get("errand_mode", r.errand_mode)
    if errand not in opts["errand_modes"]:
        violations.append(f"errand_mode {errand!r} not in {opts['errand_modes']}")
        errand = r.errand_mode

    trips = choice.get("errand_trips", r.errand_trips)
    if not isinstance(trips, int) or not 0 <= trips <= MAX_ERRAND_TRIPS:
        violations.append(f"errand_trips {trips!r} out of range")
        trips = r.errand_trips

    r.commute_mode, r.errand_mode, r.errand_trips = commute, errand, trips
    by_mode, cost, total = price_week(commute, errand, trips, policy)
    outcome = {
        "week": week, "resident_id": r.id, "neighborhood": r.profile["neighborhood"],
        "policy": policy.name, "base_fare": policy.base_fare,
        "commute_mode": commute, "errand_mode": errand, "errand_trips": trips,
        "transit_trips": by_mode["transit"], "transit_cost": cost["transit"],
        "total_cost": total, "share_of_income_pct": round(100 * total / r.weekly_income, 1),
        "violations": violations,
    }
    r.history.append(outcome)
    return outcome


def observation(r: Resident, week: int, scenario: Scenario) -> str:
    """What a resident 'sees' at the start of a week, in plain words for the LLM."""
    policy, last = scenario.policy_for(week), (r.history[-1] if r.history else None)
    if policy.base_fare == 0:
        lines = [f"It is week {week}. Subway and bus rides are free."]
    else:
        lines = [f"It is week {week}. A subway or bus ride costs ${policy.base_fare:.2f}; "
                 f"you never pay more than ${policy.weekly_cap:.2f} for rides in a week."]
    prev = scenario.policy_for(week - 1) if week > 1 else policy
    if prev.base_fare != policy.base_fare:
        lines.append(f"This is new: last week a ride cost ${prev.base_fare:.2f}.")
    if last:
        lines.append(f"Last week you took {last['transit_trips']} subway/bus rides and spent "
                     f"${last['total_cost']:.2f} getting around "
                     f"({last['share_of_income_pct']}% of your weekly income).")
    return " ".join(lines)


# --- Sanity check: everyone keeps their habits, no LLM ---

if __name__ == "__main__":
    import pandas as pd

    scenario = SCENARIOS["jan-2026-hike"]
    residents = load_population()
    rows = []
    for week in range(1, scenario.total_weeks + 1):
        for r in residents:
            rows.append(apply_choice(r, {}, scenario.policy_for(week), week))  # {} = same as before

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("Habit-only run (nobody reacts):\n")
    print(df.groupby(["neighborhood", "policy"]).agg(
        avg_transit_cost=("transit_cost", "median"),
        avg_total_cost=("total_cost", "median"),
        avg_share_of_income_pct=("share_of_income_pct", "median"),
    ).round(2).to_string())
    print("\nSample observation an LLM resident would get in week 3:\n")
    print(observation(residents[0], 3, scenario))