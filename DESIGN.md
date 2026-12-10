# Fare Hike Simulator

## User Story

I moved to New york in August of 2025, and early on one of the first things I heard was the subway prices going up from $2.90 to $3.00 along with the closure of the omny cards.
It made no sense to me, how an increase of 10 cents could even be beneficial.
Recently I was talking to my roommate who is studying economics at Columbia and she told me about how they have to monitor policy changes on ground and see how it affects people in real time and run experiments about it.
While thinking about the final project, I wanted to test these ideas as a project. Which is how the Fare Hike Simulator was born.

## Design

I chose a subset population of 48 residents - 12 from 4 different neighbourhoods: Mott Haven, Jackson Heights, Bay Ridge and Upper West Side, sampled from the 2023 census microdata.

For the agents, it is split into two.

1. World.py is a deterministic engine with no LLM. It just knows the plain facts, weekly caps and options that each resident has.
2. Residents.py only gets to choose between multiple options
   1. Each resident gets an observation: this week's fare, last week's spending as a share of income, their memory, and what neighbors told them.
   2. All 48 decide in parallel and return structured JSON: a reason, commute mode, errand mode and trips, an opinion of fares from −2 to 2, and a message to a neighbor.
   3. A guardrail checks the decision (ranges, garbled text); one retry with feedback, then bad text is blanked.
   4. The engine prices the choice and rejects impossible ones.
   5. The resident writes a memory note; messages go to two fixed neighbors' inboxes for next week.
   6. Every three weeks, older notes are summarized into a reflection, keeping only the last two verbatim.

## Evaluation

The user story needs the right analyst numbers, non-fabricating residents, and results that didn't just luck out on one run.

**Analyst.** 15 gold questions regarding a deterministic run, with reference answers calculated in SQL. Deterministic tests: having the right numbers and names, verbatim quotes from the relevant residents with nothing fabricated, no hype words, no code copy-pasting, and sample sizes specified where necessary. The LLM judge grades for accuracy, mechanism, caveats, and clarity. Baseline: 40%; post-revision: 87% (±26%). The two outstanding failures involve the judge catching truncation of SQL output.

**Interviews.** 8 residents × 5 probes, including ones where the resident can't know the answer (their subway line, congestion pricing). Fail rate: 1 out of 40; the one failure involved fabricating a husband.

**Stability.** Five deterministically run repetitions of the January hike scenario, testing which claims stand true on all five (pass^k).

**Realism.** I compare the ridership elasticity to the −0.3 benchmark. Next would be MTA ridership data.

## Token Cost

| Task | Model | Tokens |
|---|---|---|
| One simulation (288 decisions + 96 reflections) | flash-lite | ~390K (~340K in, ~50K out) |
| One analyst question | flash | ~31K, several SQL rounds |
| One interview reply | flash | a few thousand |

## Metrics

- Cost and latency per run. Runs took 40 seconds usually and 3-8 minutes when rate limited.
- Catch guardrail retry and failure rates. Catch model degradations.
- Pass rate on the analyst evaluation of an expanding set of questions, including quotation check failures.
- Fictitious details created per 100 interviews.
- Distance from realism benchmark for each scenario.
- Stability of each result published for each run.

## Risks

**Would agents react strongly to 10 cents?** I expected them to. This proved the opposite: no change in behavior, and slight drop in opinion.

**At $5 they reacted strongly – by getting mad, not mobile.** Opinion dropped hard (Mott Haven 0.29 → −1.52), but there were still 0% of riders against a baseline of −14%. Since free transit increased ridership by 17%, behavior went up. After providing them with a menu of how much each option would cost them weekly, their ridership dropped 8% and Mott Haven scaled back the most. The agents lacked information, not just willpower. In addition, the menu changed behavior even before the fare hike, so some of this is nudge.

**Was the headline true?** In the initial run Mott Haven expressed negative opinions three times as strongly as the Upper West Side. In five runs this occurred only three times, and the difference is about the size of the noise. The only finding that appears completely robust is that 10-cent hike affects no one's behavior.

**Are my evaluations correct?** The two times I made a mistake, it was in the grader – a quote matcher which flagged quotes, and judge which couldn't see resident
