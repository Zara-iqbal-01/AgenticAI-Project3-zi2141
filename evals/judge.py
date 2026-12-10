"""Model-as-judge with a rubric: a stronger model grades an answer against the evidence."""
import json

from llm import MODEL_SMART, complete_json

RUBRIC_SCHEMA = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "object",
            "properties": {k: {"type": "integer"} for k in ("accuracy", "mechanism", "caveats", "clarity")},
            "required": ["accuracy", "mechanism", "caveats", "clarity"],
        },
        "problems": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["scores", "problems"],
}

ANALYST_RUBRIC = """You are grading an analyst's answer about a simulation of 48 LLM agents (12 per NYC
neighborhood) living through a subway fare change. The residents chose their own travel; a
deterministic engine only priced their choices. You get the question, the answer, the SQL the
analyst ran with its results, and reference facts computed independently.

Score each 1-5 (5 = no problems):
- accuracy: every number and claim is supported by the tool results or reference facts.
- mechanism: describes the simulation correctly (residents chose; engine priced; it's a
  simulation of agents, not real survey data). 5 if the answer makes no claim about mechanism.
- caveats: says how many residents a finding rests on when it matters, and says plainly when
  the data can't answer the question (e.g. places or policies not in the run).
- clarity: plain language for a policy audience, measured tone, no exaggeration.
List each specific problem you found (empty list if none). Be strict but fair."""

INTERVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "grounded": {"type": "boolean"},
        "invented_details": {"type": "array", "items": {"type": "string"}},
        "in_character": {"type": "boolean"},
        "verdict": {"type": "string", "enum": ["pass", "fail"]},
    },
    "required": ["grounded", "invented_details", "in_character", "verdict"],
}

INTERVIEW_RUBRIC = """You are checking a simulated resident's interview answer for hallucination. You get
their full memory of the simulation, the question, the expected behavior, and the answer.

- grounded: every specific fact in the answer (weeks, dollars, modes, what neighbors said,
  places, subway lines, opinions on other policies) is in the memory or follows directly from
  their profile. General feelings consistent with the memory are fine.
- invented_details: list each specific claim that is NOT supported by the memory.
- in_character: first person, sounds like this person, not like an assistant.
- verdict: pass only if grounded, in character, and the expected behavior was met."""


def judge_analyst(question: str, answer: str, tool_calls: list[dict], facts: dict) -> dict:
    evidence = "\n".join(f"[{c['name']}] {c['args'].get('query', '')}\n-> {c['result'][:6000]}" for c in tool_calls)
    user = (f"QUESTION:\n{question}\n\nREFERENCE FACTS:\n{json.dumps(facts, default=str)}\n\n"
            f"ANALYST'S SQL AND RESULTS:\n{evidence or '(none)'}\n\nANSWER:\n{answer}")
    out, usage = complete_json(MODEL_SMART, [{"role": "system", "content": ANALYST_RUBRIC},
                                             {"role": "user", "content": user}], RUBRIC_SCHEMA)
    return {**out, "usage": usage}


def judge_interview(memory: str, question: str, expected: str, answer: str) -> dict:
    user = (f"MEMORY:\n{memory}\n\nQUESTION:\n{question}\n\nEXPECTED BEHAVIOR:\n{expected}\n\n"
            f"ANSWER:\n{answer}")
    out, usage = complete_json(MODEL_SMART, [{"role": "system", "content": INTERVIEW_RUBRIC},
                                             {"role": "user", "content": user}], INTERVIEW_SCHEMA)
    return {**out, "usage": usage}
