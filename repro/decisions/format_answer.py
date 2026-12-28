"""Frozen forced-choice response grammar, isolated from the run driver."""
import re

ANSWER = re.compile(r"(?:<think>\s*</think>\s*)?(?:```(?:python)?\s*\n|`)?pose\.grounding\[(['\"])candidates\1\]\[(\d{1,2})\](?:\n\s*```|`)?")


def named(text, finish="stop"):
    """The index in a reply that has the asked form and nothing else, be it in the list or not."""
    found = ANSWER.fullmatch(str(text or "").strip())
    return int(found[2]) if found and finish == "stop" else None


def parse(text, n, finish="stop"):
    """The index a reply names, None unless the reply is nothing but a valid answer."""
    index = named(text, finish)
    return index if index is not None and index < n else None


