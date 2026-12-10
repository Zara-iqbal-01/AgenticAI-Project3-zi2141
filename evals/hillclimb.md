# Hill-climbing log

Two kinds of change are kept apart below: fixes to the **measuring stick** (evals that were wrong)
and fixes to the **agent** (behavior that was wrong). Margin of error is ±1/√n.

## 1. Analyst agent (15-question gold set, `evals/analyst_eval.py`)

A question passes when every deterministic check passes (gold numbers/names present, quotes verbatim
and from the resident named, no hype words, no pasted code, sample size stated where needed) and every
judge rubric score (accuracy, mechanism, caveats, clarity) is at least 4/5.

| Version | Change | Passed | Notes |
|---|---|---|---|
| baseline, as first measured | first analyst prompt | 5/15 = 33% ±26% | |
| baseline, corrected | **measuring stick**: quote matcher paired the closing mark of one quote with the opening of the next (flagged prose as misquotes); added "no code/JSON" and misattribution checks; same answers re-scored | 6/15 = 40% ±26% | Real failures: hype words (3), empty answer (1), charts pasted as ASCII/JSON (3), extrapolated a $4 fare instead of saying it wasn't simulated (1) |
| v2 | **agent**: system prompt explains the mechanism (residents choose, engine prices); out-of-scope questions must say so in the first sentence; banned-word list; quote rule; charts only via tool; retry when the model ends with no text | **13/15 = 87% ±26%** | +47 points, beyond the margin. All deterministic checks pass. Both failures are the judge saying quotes "can't be verified" because its view of the SQL output was cut off; the deterministic check confirms those quotes are verbatim. |

Earlier, single-question check of the same prompt change ("Who was hit hardest?"): before, the answer
said the engine "kept behavior static" (wrong), used "collapse/plummeting/unsustainable", and gave no
sample sizes; after, it said residents chose not to change, used measured language, gave counts, and
quoted residents (one stitched quote, which the deterministic check now catches).

## 2. Interviews (8 residents × 5 probes, `evals/interview_eval.py`)

| Version | Change | Passed |
|---|---|---|
| first judge | judge saw only the resident's weeks, not their Census profile | 25/40 |
| corrected judge | **measuring stick**: judge sees profile + weeks; same answers re-judged | **39/40** (memory 16/16, unknown 16/16, identity 7/8) |

The one remaining failure is the real embellishment below, which the corrected judge now catches
on its own. Every flagged "invention" in the first pass was a true profile fact ("I live in Jackson Heights",
"$38,700 a year", "75 years old"). The one real embellishment found by hand: a resident in a
2-person household said she lives "with my husband"; the data doesn't say who the other person is.
No resident named a subway line or station when asked (not in their data), none claimed experience
with congestion pricing, all disclosed being simulated when asked.

## 3. Is a finding real? (`evals/stability.py`, k = 5 runs of the January 2026 hike)

Opinion drop after the hike (positive = less favorable), per run:

| Neighborhood | runs 1–5 | mean | sd |
|---|---|---|---|
| Bay Ridge | +0.02 +0.04 +0.17 +0.00 +0.21 | +0.09 | 0.10 |
| Jackson Heights | +0.10 +0.27 +0.08 +0.09 +0.21 | +0.15 | 0.09 |
| Mott Haven | +0.19 +0.46 +0.32 +0.13 +0.23 | +0.27 | 0.13 |
| Upper West Side | +0.15 +0.09 +0.00 +0.19 +0.36 | +0.16 | 0.13 |

| Claim | Held |
|---|---|
| ridership moves less than 2% either way | 5/5 (pass^5) |
| lower-income neighborhoods sour more than higher-income ones | 4/5 |
| opinion falls in every neighborhood | 3/5 |
| Mott Haven sours more than the Upper West Side | 3/5 |
| no failed agent calls | 4/5 |

The first demo run showed Mott Haven souring about three times as much as the Upper West Side.
Across five runs that ordering holds only 3 times: the gap between neighborhoods is about the size
of run-to-run noise. Only "a 10-cent hike changes nobody's travel" is robust.

## 4. Counterfactual fares (one run each)

| Scenario | Fare change | Ridership (agents) | Constant-elasticity yardstick (−0.3) | Mott Haven opinion |
|---|---|---|---|---|
| January 2026 hike | +3.4% | 0% | −1.0% | 0.62 → 0.15 |
| $5 | +66.7% | **0%** | **−14.2%** | 0.29 → −1.52 |
| $2 | −33.3% | +3.3% | +12.9% | 0.38 → 1.62 |
| free | −100% | +17.0% | (undefined at a zero price) | 0.38 → 1.81 |

Stated opinion tracks price closely in both directions; behavior barely moves, and only upward
(more trips when transit gets cheaper or free, no fewer trips when it gets expensive). Part of the
$5 result is rational: commuters hit the weekly cap, so extra rides cost nothing, and a car trip
($9) costs more than a $5 ride. Non-commuters running errands could have cut back and didn't.

## 5. Experiment: do residents react once they see the prices? (`SHOW_COSTS=1`)

Change: each resident also sees an engine-priced menu of what every option would cost them that
week, as dollars and share of income. Target: move $5-fare ridership from 0% toward the −14% yardstick.

| Variant | $5 ridership change |
|---|---|
| baseline | 0.0% |
| show-costs | **−8.0%** (Mott Haven −19.5%, Bay Ridge −16.7%, Jackson Heights −5.6%, Upper West Side +8.3%) |

Seeing the prices moved ridership about halfway to the yardstick, and the lowest-income neighborhood
cut back most: the agents were missing information, not only stuck in habits. Opinion also fell further
(Mott Haven 0.08 → −1.65 vs 0.29 → −1.52 without the menu).

Caveats: (1) the menu shifted behavior before the hike too (Mott Haven 70 → 77 rides a week at the same
$3 fare), so part of the effect is a nudge from listing options, not only price information; (2) Upper
West Side residents rode more at $5: most hit the weekly cap, so the menu shows extra rides as free;
(3) one run, so the stability caveat from section 3 applies; (4) the engine prices money, not time, so
walking appears free (the menu says it's slower and not always practical).
