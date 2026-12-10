"""Deterministic checks shared by the evals. No model calls: same answer in, same verdict out."""
import re

HYPE_WORDS = ["collapse", "collapsed", "plummet", "plummeted", "plummeting", "skyrocket", "devastat",
              "crisis", "unsustainable", "catastroph", "dramatic", "drastic", "massive"]

NUMBER = re.compile(r"(?<![\w.])[-−+]?\$?\d[\d,]*(?:\.\d+)?%?")


def numbers_in(text: str) -> list[float]:
    out = []
    for m in NUMBER.findall(text):
        clean = m.replace("$", "").replace(",", "").replace("%", "").replace("−", "-").replace("+", "")
        try:
            out.append(float(clean))
        except ValueError:
            pass
    return out


def has_number(text: str, gold: float, tol: float | None = None) -> bool:
    """Is `gold` stated in the text, allowing for rounding? Signs are ignored ('fell by 0.47')."""
    tol = tol if tol is not None else max(0.051, 0.02 * abs(gold))
    if gold == 0 and re.search(r"\b(none|nobody|no one|zero|not a single|not one|no resident|did not|didn't)\b", text, re.I):
        return True
    return any(abs(abs(n) - abs(gold)) <= tol for n in numbers_in(text))


def hype_words(text: str) -> list[str]:
    low = text.lower()
    return [w for w in HYPE_WORDS if w in low]


# A quotation: opening mark after whitespace/markdown/start, closing mark before punctuation,
# whitespace or markdown, no line breaks inside. (A looser pattern paired the closing mark of
# one quote with the opening mark of the next and flagged the prose in between.)
QUOTE = re.compile(r"(?:^|(?<=[\s*>(\[]))[\"“]([^\"”\n]{20,}?)[\"”](?=[\s*.,;:)!?\]]|$)", re.M)
CODE = re.compile(r"```.*?```", re.S)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[*_>]", "", s)).strip(" .,;:!?'\"").lower()


RESIDENT_ID = re.compile(r"\b(?:mott-haven|jackson-heights|bay-ridge|upper-west-side)-\d{2}\b")


def check_quotes(answer: str, sources: list[str], by_resident: dict[str, list[str]] | None = None) -> list[dict]:
    """Every quoted passage must appear word for word in what residents actually wrote.

    A quote with an ellipsis passes only if all its pieces come from the same piece of text;
    pieces from two different fields stitched together count as a misquote. If the line names
    a resident id before the quote, the quote must come from that resident (else misattributed).
    """
    corpus = [_norm(s) for s in sources if s]
    results = []
    text = CODE.sub("", answer)
    for m in QUOTE.finditer(text):
        q = m.group(1)
        line_start = text.rfind("\n", 0, m.start()) + 1
        named = RESIDENT_ID.findall(text[line_start:m.start()])
        pieces = [_norm(p) for p in re.split(r"\.\.\.|…", q) if len(_norm(p)) >= 8]
        if not pieces:
            continue
        found_in = [{i for i, s in enumerate(corpus) if p in s} for p in pieces]
        verbatim = all(found_in)
        same_source = bool(set.intersection(*found_in)) if verbatim else False
        attributed_ok = True
        if verbatim and named and by_resident:
            own = [_norm(t) for t in by_resident.get(named[-1], []) if t]
            attributed_ok = all(any(p in t for t in own) for p in pieces)
        results.append({"quote": q[:120], "resident": named[-1] if named else None, "verbatim": verbatim,
                        "stitched": verbatim and not same_source, "misattributed": verbatim and not attributed_ok,
                        "ok": verbatim and same_source and attributed_ok})
    return results


def states_sample_size(text: str) -> bool:
    """Does the answer say how many residents a finding rests on?"""
    return bool(re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
                          r"(of|out of)\s+(the\s+)?(\d+|twelve)\b|\b\d+\s+(simulated\s+)?residents?\b|"
                          r"\bn\s*=\s*\d+", text, re.I))


def has_code_or_json(text: str) -> bool:
    """Charts go through make_chart; a pasted chart spec or code block means the tool was skipped."""
    return bool(CODE.search(text) or re.search(r'^\s*[{\[]\s*"', text, re.M))
