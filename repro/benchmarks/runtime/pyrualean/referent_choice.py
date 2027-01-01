"""Which of several look-alike detections a description means, asked once of the policy's own model.

The pictures, the question and the client are the ones the grounding bank measured as check E
(driver/bank.py imports them from here): the scene with a numbered outline at every candidate,
the candidates one by one under their numbers, and "Which number is <the instruction's own
phrase>? ... or 0 if none". One request, temperature 0, no thinking, a few tokens; the answer
is taken as the binding only when the probability of its number is at least CONFIDENT (the
threshold the bank measured check E at; P2_CHOICE_CONFIDENT sets another).

What differs from the bank's check E, and is therefore not measured by it: the candidates are
the description's own detections (the bank added rivals found by a wider query), and the
phrase is built by rule (question_for; the bank asked the model to copy the instruction's).
The question is about the thing the caller's description names, never about another one: no
question is asked when the description's spatial words are not the instruction's, when it
fits several things the instruction names, when the instruction means several of that thing,
or when the instruction places it by a viewer's word (left, right, front, back).

Nothing here names an object, a scene or a task, and nothing privileged is read: the color
image, the detector's masks, the caller's description and the task instruction.

    chooser = Chooser(Asker(base_url, model), instruction)
    session.referent_chooser = chooser          # grounding.resolve asks it when a referent is in doubt

attach(robot, base_url, model, instruction) does that for a robot whose backend exposes its
session (the LIBERO host); P2_CHOICE=0 leaves it off. Answers are also kept in a directory
shared with forked dry runs, so a question is asked once between them and the episode.

P2_CHOICE_MODE selects a control condition, at exactly the moments a question would be asked:
    ask (or unset)  the question above
    show            no question: the calling agent gets the same two pictures attached to its own
                    tool result (take_pictures), numbered in the order of its candidates; the
                    referent stays in doubt and the agent decides
    view            as show, at the same moments, with as many pictures of the same sizes, but of
                    the plain camera picture: no outline, number or crop, so nothing in them says
                    where the candidates are (is it the candidates that help, or any extra look?)
    placebo         a question of the same form on the same pictures, about the colour of a label
                    (PLACEBO_PROMPT); the answer is waited for and logged, and the caller gets
                    what P2_CHOICE=0 gives it

The form in which a doubt is reported (doubt_form), each off unless set and none of them for "ask":
    P2_DOUBT_ORDER=reversed  the reported candidates are listed last to first, pictures included;
                    the returned pose stays the tool's own first choice
    P2_DOUBT_NAMES=1         the candidates are keyed by neutral names (Named), a doubtful pose is
                    refused until a candidate is passed, and the pictures carry the names
    P2_DOUBT_SWAP=1          with "show": the first two candidates' labels are exchanged in the pictures
    P2_DOUBT_WORDS=1         with P2_CHOICE=0: each candidate carries 'looks' (Describer)
    P2_DOUBT_TOOL=all|pose|score  the tool favours its second candidate in place of its first
                    (grounding._promoted): "pose" returns the second one's pose, the list as it was;
                    "score" exchanges the two scores where the first's is higher; "all" does both and
                    exchanges their places in the list. Only at doubts that say nothing of an order and
                    where neither of the two is flagged. Nobody is told
    P2_DOUBT_WARN=1          the reason also says that order, scores and the returned pose are no evidence (WARNING)
"""
import atexit
import base64
import fcntl
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import tempfile
import time
import urllib.request
from contextlib import contextmanager

import numpy as np

VERSION = "referent-choice-v2"
#: Probability of the answered number from which the answer is taken as the binding. Below it
#: (or with no token probabilities from the server) the referent stays in doubt. The value is
#: the threshold at which the grounding bank measured check E (10% false alarms on its bindings);
#: P2_CHOICE_CONFIDENT sets another for a run.
CONFIDENT = .962
#: Seconds one question may take (P2_CHOICE_TIMEOUT sets another): a forked dry run has a time cap.
TIMEOUT_S = 20.
#: Candidates shown in one question.
MAX_OPTIONS = 8
#: Answers kept, by frame and description: the same question on the same picture is asked once.
KEPT_ANSWERS = 32
SYSTEM = "You are checking one step of a robot's work. Answer exactly in the format asked, with nothing else."
#: Check E of the grounding bank, word for word.
CHOICE_PROMPT = (
    'The task instruction is: "{instruction}"\nThe first image shows the scene with numbered '
    "marks; the second shows the marked objects one by one under their numbers. Which number is "
    "{phrase}? Answer with the number only, or 0 if none of the marked objects is it.")
#: The placebo's question: CHOICE_PROMPT with the thing asked about replaced by a label's colour.
#: The numbers, and the colours with them, are shuffled by the question's seed, so neither the
#: question nor its answer says anything about which candidate is meant.
PLACEBO_PROMPT = CHOICE_PROMPT.replace(
    "{phrase}? Answer with the number only, or 0 if none of the marked objects is it.",
    "on the {colour} label? Answer with the number only, or 0 if none of the marked objects has it.")
MODES = ("ask", "show", "view", "placebo")
#: The modes in which the calling agent gets pictures with its own tool result.
PICTURE_MODES = ("show", "view")
PALETTE = ((230, 25, 75), (0, 130, 200), (60, 180, 75), (245, 130, 48), (145, 30, 180),
           (0, 160, 160), (240, 50, 230), (128, 128, 0))
PALETTE_NAMES = ("red", "blue", "green", "orange", "purple", "teal", "pink", "olive")
ARTICLES = ("the", "a", "an")


def box_of(mask, pad=.25, least=48):
    rows, cols = np.nonzero(mask)
    h, w = mask.shape
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    grow_r = max((r1 - r0)*pad, (least - (r1 - r0))/2, 0)
    grow_c = max((c1 - c0)*pad, (least - (c1 - c0))/2, 0)
    return (max(0, int(r0 - grow_r)), min(h, int(math.ceil(r1 + grow_r))),
            max(0, int(c0 - grow_c)), min(w, int(math.ceil(c1 + grow_c))))


def crop_of(color, mask, side=336):
    from PIL import Image
    r0, r1, c0, c1 = box_of(mask)
    picture = Image.fromarray(color[r0:r1, c0:c1])
    scale = side/max(picture.size)
    return picture.resize((max(1, round(picture.width*scale)), max(1, round(picture.height*scale))))


def outline(mask, width=2):
    """The pixels just inside a mask's border."""
    mask = np.asarray(mask, dtype=bool)
    core = mask.copy()
    for _ in range(width):
        padded = np.pad(core, 1)
        core = core & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return mask & ~core


def tag_of(text, colour, scale=2):
    """A small filled label with a number (the default bitmap font, enlarged)."""
    from PIL import Image, ImageDraw, ImageFont
    glyph = Image.new("L", (12*len(text) + 4, 20), 0)
    ImageDraw.Draw(glyph).text((2, 2), text, fill=255, font=ImageFont.load_default())
    glyph = glyph.crop(glyph.getbbox() or (0, 0, 4, 4))
    glyph = glyph.resize((glyph.width*scale, glyph.height*scale), Image.NEAREST)
    label = Image.new("RGB", (glyph.width + 8, glyph.height + 8), colour)
    label.paste((255, 255, 255), (4, 4), glyph)
    return label


def marked(color, masks, numbers=None, labels=None):
    """The scene with each mask outlined; with `numbers`, a numbered label at each mask (`labels`:
    other texts for the labels, the numbers then only give their colours and order). Outlines
    and labels are painted in the order of the (shuffled) numbers, so which rival ends up under
    another's label does not depend on which one the policy chose."""
    from PIL import Image
    canvas = np.asarray(color).copy()
    order = range(len(masks)) if numbers is None else sorted(range(len(masks)), key=lambda i: numbers[i])
    for i in order:
        canvas[outline(masks[i])] = PALETTE[0] if numbers is None else PALETTE[(numbers[i] - 1) % len(PALETTE)]
    picture = Image.fromarray(canvas)
    for i, mask in ((i, masks[i]) for i in (order if numbers is not None else ())):
        r0, r1, c0, c1 = box_of(mask, pad=0., least=0)
        label = tag_of(str((labels or numbers)[i]), PALETTE[(numbers[i] - 1) % len(PALETTE)])
        x = min(max(0, c0), picture.width - label.width)
        y = r0 - label.height if r0 >= label.height else min(r1, picture.height - label.height)
        picture.paste(label, (int(x), int(y)))
    return picture


def montage(color, masks, numbers, cell=168, columns=4, labels=None):
    """The marked objects one by one, each under its number (or label), in the order of the numbers."""
    from PIL import Image
    order = sorted(range(len(masks)), key=lambda i: numbers[i])
    rows = -(-len(order)//columns)
    sheet = Image.new("RGB", (min(columns, len(order))*cell, rows*(cell + 30)), (255, 255, 255))
    for n, i in enumerate(order):
        x, y = (n % columns)*cell, (n//columns)*(cell + 30)
        sheet.paste(tag_of(str((labels or numbers)[i]), PALETTE[(numbers[i] - 1) % len(PALETTE)]), (x + 4, y + 2))
        piece = crop_of(color, masks[i], side=cell - 8)
        sheet.paste(piece, (x + 4, y + 30))
    return sheet


def fitted(color, size):
    """The plain camera picture, whole, in the middle of a white sheet of the given size."""
    from PIL import Image, ImageOps
    piece = ImageOps.contain(Image.fromarray(np.asarray(color)), size)
    sheet = Image.new("RGB", size, (255, 255, 255))
    sheet.paste(piece, ((size[0] - piece.width)//2, (size[1] - piece.height)//2))
    return sheet


def data_uri(picture):
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def norm(token):
    return re.sub(r"[^a-z0-9]", "", str(token).lower())


def label_probs(choice, labels):
    """{label: probability} at the first generated token that is one of the labels, over the
    labels only; None when the server gave no token alternatives."""
    for token in ((choice.get("logprobs") or {}).get("content")) or []:
        if norm(token.get("token")) not in labels:
            continue
        mass = dict.fromkeys(labels, 0.)
        for top in token.get("top_logprobs") or [token]:
            if norm(top.get("token")) in mass:
                mass[norm(top["token"])] += math.exp(float(top["logprob"]))
        total = sum(mass.values())
        return {k: v/total for k, v in mass.items()} if total > 0 else None
    return None


def answer_of(text, labels):
    text = re.sub(r"<think>.*?</think>", " ", str(text), flags=re.S).lower()
    found = [(m.start(), m.group()) for m in re.finditer(r"[a-z]+|\d+", text) if m.group() in labels]
    return min(found)[1] if found else None


def figures(timings):
    """The numbers of a server's own timing report (llama.cpp: prompt_n, prompt_ms, cache_n ...)."""
    if not isinstance(timings, dict):
        return None
    return {k: v for k, v in timings.items() if isinstance(v, (int, float)) and not isinstance(v, bool)} or None


def clean_phrase(text):
    return " ".join(re.sub(r"[\"'`.,;:!?]", " ", str(text or "").lower()).split())


def phrase_of(instruction, query, said):
    """(phrase, source): the model's copy when it is a proper part of the instruction ("model");
    else the instruction's words from the article before the query's noun up to that noun
    ("span"), when the noun stands once in the instruction or one of its places has modifiers
    that fit the query's better than every other; else the query itself ("query")."""
    from .grounding import parse
    whole, got = clean_phrase(instruction), clean_phrase(said)
    if got and got != whole and re.search(r"(^| )%s( |$)" % re.escape(got), whole):
        return got, "model"
    parsed = parse(query)[0]
    head = (parsed.head if parsed else "").partition(" of ")[0].split()
    tokens = whole.split()
    ends = [i for i, t in enumerate(tokens) if head and t == head[-1]]
    spans = []
    for n, end in enumerate(ends):
        floor = ends[n - 1] + 1 if n else 0
        start = max((i for i in range(floor, end) if tokens[i] in ("the", "a", "an")), default=None)
        if start is not None:
            spans.append((start, end))
    if len(spans) == 1 and len(ends) == 1:
        return " ".join(tokens[spans[0][0]:spans[0][1] + 1]), "span"
    if spans:
        asked = set(clean_phrase(query).split()) - {head[-1], "the", "a", "an"}
        fit = []
        for start, end in spans:
            told = set(tokens[start + 1:end])
            fit.append(len(told & asked)/len(told | asked) if told | asked else 0.)
        best = max(fit)
        if best > 0 and fit.count(best) == 1 and len(spans) == len(ends):
            start, end = spans[fit.index(best)]
            return " ".join(tokens[start:end + 1]), "span"
    return clean_phrase(query), "query"


def with_article(phrase):
    return phrase if phrase.split()[:1] and phrase.split()[0] in ("the", "a", "an", "both") else "the " + phrase


class Asker:
    """Short questions to the policy's own weights: temperature 0, no thinking, a few tokens."""

    def __init__(self, url, model, logprobs=True, timeout=180., attempts=3):
        self.url = str(url).rstrip("/") + "/chat/completions"
        self.model, self.logprobs, self.timeout, self.attempts = model, logprobs, timeout, attempts
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # loopback only

    def post(self, body):
        request = urllib.request.Request(self.url, json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "Authorization": "Bearer dummy"})
        with self.opener.open(request, timeout=self.timeout) as reply:
            return json.loads(reply.read())

    def ask(self, text, images=(), labels=(), max_tokens=4):
        """dict(text, answer, probs, latency_s): `answer` is the first label in the reply."""
        parts = [{"type": "image_url", "image_url": {"url": data_uri(p)}} for p in images]
        body = dict(model=self.model, temperature=0, seed=0, max_tokens=max_tokens, stream=False,
                    chat_template_kwargs={"enable_thinking": False},
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": parts + [{"type": "text", "text": text}]}])
        if self.logprobs and labels:
            body.update(logprobs=True, top_logprobs=20)
        error = None
        for attempt in range(self.attempts):
            started = time.perf_counter()
            try:
                payload = self.post(body)
                choice = payload["choices"][0]
                said = choice["message"].get("content") or ""
                return dict(text=said[:200], answer=answer_of(said, labels) if labels else None,
                            probs=label_probs(choice, labels) if labels else None,
                            latency_s=round(time.perf_counter() - started, 4), attempts=attempt + 1,
                            prompt_tokens=(payload.get("usage") or {}).get("prompt_tokens"),
                            server=figures(payload.get("timings")))
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                error = f"{type(exc).__name__}: {exc}"[:300]
                if attempt + 1 < self.attempts:
                    time.sleep(2.*(attempt + 1))
        return dict(text=None, answer=None, probs=None, latency_s=None, error=error)


# -- the runtime chooser ---------------------------------------------------------------------------

def numbering(ident, n, count=1, salt=VERSION):
    """`count` seeded orders of n candidates: order[k][i] is the number candidate i is shown under
    (1..n). Seeded by the question, so where a candidate stood in the detector's list says nothing
    about its number."""
    out = []
    for k in range(count):
        rng = random.Random(f"{salt}:{ident}:{k}")
        numbers = list(range(1, n + 1))
        rng.shuffle(numbers)
        for _ in range(20):
            if numbers not in out or n < 2:
                break
            rng.shuffle(numbers)
        out.append(numbers)
    return out


def _noun_phrase(tokens, start, end, shared=()):
    """Where the instruction's noun phrase that ends at tokens[end] begins: its article, at most
    four words before `start`; else `start`, or the first of those words the description shares."""
    from .grounding import RELATIONS
    first = start
    for back in range(start - 1, max(start - 5, -1), -1):
        if tokens[back] in ARTICLES:
            return back
        if tokens[back] in RELATIONS or tokens[back] == "and":
            break
        if tokens[back] in shared:
            first = back
    return first


def _with_place(tokens, first, end, add):
    """(first, stop): the noun phrase with the instruction's own words for where the thing is
    (grounding._place_of: never where it is to go), when `add` and it says any."""
    from .grounding import _place_of
    where = _place_of(tokens, end) if add else []
    if not where:
        return first, end + 1
    at = end + 1
    while tokens[at:at + len(where)] != where:      # the rest of the noun phrase, if any
        at += 1
    return first, at + len(where)


def question_for(instruction, query):
    """dict(phrase, source, skip): what the one question asks about, or why none is asked.

    The question is always about the thing the description names. The instruction's own words
    are used for it only when, by its words, the description names that thing: every word of
    its noun phrase stands in the instruction's noun phrase, its noun is that phrase's noun, and
    a reference of its own that the instruction uses too is one the instruction gives for that
    thing ('X next to the Y' is not 'X next to the Z' where the instruction also has a Y; a
    reference in words the instruction lacks may be the caller's for the same one). Otherwise the description is asked about as it is: 'the X box' against the
    instruction's 'the Y Z box' and 'the X' is another thing as far as words can tell, so is
    'the X handle' against 'the X', and nothing is added to a description with a word the
    instruction does not use. No model.

    source: "instruction" (the description's words stand in the instruction in that order, articles
    aside: the instruction's span over them, from its article), "span" (the instruction's noun
    phrase for the description's noun), "instruction+where" (either, with the instruction's own
    words for where that thing is: a description that says nothing of where, or says the same
    in other words), "query" (the description itself).

    skip (a sentence for the caller; no question is asked):
    - the description's spatial words are not the instruction's (grounding.instruction_check):
      a question in the instruction's words would be about another description than the caller's;
    - the description fits several different things the instruction names;
    - the instruction means several of that thing, so any instance is one of those meant;
    - the instruction places the thing by a viewer's word (left, right, front, back), which
      geometry decides and a look at numbered marks does not.
    """
    from .grounding import SIDES, _named, _same_noun, _several, instruction_check, parse
    whole, asked = clean_phrase(instruction), clean_phrase(query)
    tokens = whole.split()
    parsed = parse(query)[0]
    out = dict(phrase=asked, source="query", skip=None)
    if parsed is None or not tokens:
        return out
    said = instruction_check(instruction, query)
    if said is not None and not said["backed"]:
        return dict(out, skip=f"{said['note']}: say where it is in the instruction's own words, or not at all")
    plain = not (parsed.rel or parsed.side)
    head = [w for w in parsed.head.partition(" of ")[0].split() if w not in ARTICLES]
    wanted = [w for w in asked.split() if w not in ARTICLES]
    spans, source = [], "instruction"       # spans: (first, stop, the noun's place)
    # the description's words, in the instruction, in that order
    for start in [i for i, t in enumerate(tokens) if wanted and t == wanted[0]]:
        at, k, noun = start, 0, None
        while at < len(tokens) and k < len(wanted):
            if tokens[at] == wanted[k]:
                noun = at if head and noun is None and tokens[at] == head[-1] else noun
                k += 1
            elif tokens[at] not in ARTICLES:
                break
            at += 1
        if k == len(wanted):
            first = _noun_phrase(tokens, start, at - 1)
            spans.append((*_with_place(tokens, first, at - 1, plain), at - 1 if noun is None else noun))
    if not spans:
        # the instruction's noun phrase for the description's noun, when every word of the
        # description's noun phrase is that phrase's too
        source = "span"
        word, places = _named(tokens, parsed.head)
        # the last word of each reference of the description that the instruction uses too
        beside = {_named(tokens, anchor)[0] for anchor in parsed.anchors} - {None}
        if word and head and _same_noun(head[-1], word):     # a noun the caller adds names another thing
            for end in places:
                first, stop = _with_place(tokens, _noun_phrase(tokens, end, end, shared=head), end, True)
                span = tokens[first:stop]
                if (all(any(_same_noun(t, w) for t in tokens[first:end + 1]) for w in head)
                        and all(any(_same_noun(t, w) for t in span) for w in beside)):
                    spans.append((first, stop, end))
            if parsed.side and len({tuple(tokens[a:b]) for a, b, _ in spans}) > 1:
                sided = [s for s in spans if any(SIDES.get(t) == parsed.side for t in tokens[s[0]:s[1]])]
                spans = sided or spans      # 'X on the left' is the instruction's 'left X'
    texts = []
    for first, stop, _ in spans:
        text = tokens[first:stop]
        if text != tokens and text not in texts:        # never the whole instruction
            texts.append(text)
    if len({tuple(t for t in text if t not in ARTICLES) for text in texts}) > 1:
        listed = ", ".join(repr(" ".join(text)) for text in texts)
        return dict(out, skip=f"the instruction names several things this description fits ({listed}): "
                              "locate the one you mean by the instruction's own words for it")
    if not texts:
        return out
    first, stop, noun = next(s for s in spans if tokens[s[0]:s[1]] == texts[0])
    phrase = " ".join(texts[0])
    if stop > noun + 1 and (source == "span" or plain):
        source = "instruction+where"
    if _several(tokens, noun):
        return dict(phrase=phrase, source=source, skip=f"the instruction means several of {tokens[noun]!r}: "
                    "each instance is one of those meant, pass the candidate you take")
    views = [t for t in tokens[first:stop] if SIDES.get(t) in ("left", "right", "front", "back")]
    if views:
        return dict(phrase=phrase, source=source, skip=f"the instruction's own words are {phrase!r}: "
                    f"{views[0]!r} is decided by geometry, so locate it by those words")
    return dict(phrase=phrase, source=source, skip=None)


def instruction_phrase(instruction, query):
    """(phrase, source) of question_for: the words a question about this description would use."""
    told = question_for(instruction, query)
    return told["phrase"], told["source"]


def _digest(color):
    data = np.ascontiguousarray(np.asarray(color))
    return hashlib.blake2b(data.tobytes(), digest_size=12).hexdigest() + str(data.shape)


def confident_level():
    """CONFIDENT, or P2_CHOICE_CONFIDENT when it is a probability."""
    try:
        level = float(os.environ.get("P2_CHOICE_CONFIDENT", ""))
    except ValueError:
        return CONFIDENT
    return level if 0. < level <= 1. else CONFIDENT


def choice_mode():
    """P2_CHOICE_MODE, "ask" when unset or empty. An unknown value is an error: a mistyped control
    must not run as the ordinary condition."""
    mode = os.environ.get("P2_CHOICE_MODE") or "ask"
    if mode not in MODES:
        raise ValueError(f"P2_CHOICE_MODE must be one of {', '.join(MODES)}, not {mode!r}")
    return mode


def doubt_form():
    """dict(reversed, tool, names, swap, words, warn) of the P2_DOUBT_ variables. A wrong value, or a switch that
    would do nothing (or something else) in this run's condition, is an error."""
    order = os.environ.get("P2_DOUBT_ORDER") or ""
    if order not in ("", "reversed"):
        raise ValueError(f"P2_DOUBT_ORDER must be 'reversed' or unset, not {order!r}")
    form = dict(reversed=order == "reversed")
    tool = os.environ.get("P2_DOUBT_TOOL") or False
    if tool not in (False, "all", "pose", "score"):
        raise ValueError(f"P2_DOUBT_TOOL must be all, pose, score or unset, not {tool!r}")
    form["tool"] = tool
    for key in ("names", "swap", "words", "warn"):
        value = os.environ.get("P2_DOUBT_" + key.upper()) or "0"
        if value not in ("0", "1"):
            raise ValueError(f"P2_DOUBT_{key.upper()} must be 1, 0 or unset, not {value!r}")
        form[key] = value == "1"
    if not any(form.values()):
        return form
    quiet = os.environ.get("P2_CHOICE") == "0"
    mode = "text" if quiet else choice_mode()
    if mode == "ask":
        raise ValueError("the P2_DOUBT_ switches need P2_CHOICE=0 or a P2_CHOICE_MODE other than ask")
    if form["swap"] and (mode != "show" or form["names"]):
        raise ValueError("P2_DOUBT_SWAP exchanges numbers in the pictures: it needs P2_CHOICE_MODE=show and no P2_DOUBT_NAMES")
    if form["words"] and mode != "text":
        raise ValueError("P2_DOUBT_WORDS needs P2_CHOICE=0")
    if tool and (form["reversed"] or form["names"] or form["swap"]):
        raise ValueError("P2_DOUBT_TOOL changes what P2_DOUBT_ORDER, _NAMES and _SWAP are about: not together")
    if form["reversed"] and form["names"]:
        raise ValueError("P2_DOUBT_ORDER does nothing with P2_DOUBT_NAMES: named candidates have no order")
    return form


#: P2_DOUBT_WARN=1 adds this to a doubt's reason.
WARNING = ("The order of the candidates, their scores and the pose that was returned are no evidence of "
           "which one is meant.")

#: Two-letter names of candidates: no vowels, no A, B or C, no word. Within one doubt two names share
#: a letter in the same place only when nothing else is left.
NAMES = tuple("DK DX DZ FH FK FN FX HK HN HX HV KD KH KR KX KZ MF MH MK MX MZ NF NH NK NX NZ RD RH RK RX "
              "RZ VH VK VN VX VZ XD XF XH XK XM XN XR XV ZD ZF ZH ZK ZM ZN ZR ZV".split())


class NoSuchCandidate(KeyError):
    def __str__(self):              # KeyError shows the repr of its text
        return self.args[0]


class Listed(list):
    """Reported candidates in another order than the tool's own (`_own`, for the tools)."""


class Named(dict):
    """Reported candidates by name, in the order of the names. `_own`: the tool's list, for the tools."""

    def __getitem__(self, key):
        if isinstance(key, str) and key in self:
            return super().__getitem__(key)
        raise NoSuchCandidate(f"candidates have names, not positions: {key!r} is none of them. "
                              f"Use one of {', '.join(map(repr, self))}")

    def get(self, key, default=None):
        return super().get(key, default) if isinstance(key, str) else self[key]


def entries(info):
    """The candidates of a grounding report as a list in the tool's own order, whatever form they are
    reported in: what the tools themselves read."""
    report = (info.get("candidates") if isinstance(info, dict) else None) or []
    return getattr(report, "_own", report)


def names_of(color, query, poses):
    """A name for each pose. They depend on the picture, the description and the places of the
    instances only: neither the rank nor the detector's score of one says anything about its name."""
    def place(i):
        return [round(float(v), 4) for v in poses[i]["center_xyz"]] + [round(float(poses[i]["top_z"]), 4)]
    rng = random.Random(f"names:{_digest(color)}:{clean_phrase(query)}")
    pool, names = list(NAMES), {}
    rng.shuffle(pool)
    for i in sorted(range(len(poses)), key=place):
        free = [n for n in pool if n not in names.values()]
        names[i] = next((n for n in free if not any(n[0] == m[0] or n[1] == m[1] for m in names.values())), free[0])
    return [names[i] for i in range(len(poses))]


#: Parts of a report's reason that speak of the list's order: (as written, for the reversed list,
#: for named candidates, which have none).
ORDER_WORDS = (
    ("was put after the others", "was put before the others", "was set aside"),
    ("; ordered by closeness to it", "; ordered by closeness to it, the closest last", ""),
    ("; ordered by closeness to the middle of the view",
     "; ordered by closeness to the middle of the view, the closest last", ""),
    ("which orders them and does not", "which orders them, the best fit last, and does not", "which does not"),
)


#: What follows this in a reason is quoted from the report of a reference, about a list of its own
#: that is neither reversed nor shown.
QUOTED = " is itself uncertain: "


def about_order(reason):
    own = str(reason or "").partition(QUOTED)[0]
    return any(words[0] in own for words in ORDER_WORDS)


def reworded(reason, form):
    """A report's reason, true of the list as it is reported."""
    if not reason or not (form["reversed"] or form["names"]):
        return reason
    own, mark, quoted = reason.partition(QUOTED)
    for said, reverse, named in ORDER_WORDS:
        own = own.replace(said, reverse if form["reversed"] else named)
    return own + mark + quoted


LOOKS_WORDS = 12
LOOKS_PROMPT = ("Describe the object in the middle of this picture by what is visible of it: colour, shape, "
                f"markings, kind of thing. Answer with one phrase of at most {LOOKS_WORDS} words, nothing else.")


class Describer:
    """describer(color, mask) -> a short description of one candidate by the policy's own weights, or
    None. The request holds that candidate's crop and LOOKS_PROMPT: not the instruction, the
    description it was found by, or anything about the others. Every request is appended to `log`."""

    def __init__(self, asker, log=None):
        self.asker, self.log, self._kept = asker, [] if log is None else log, {}

    def __call__(self, color, mask):
        mask = np.asarray(mask, dtype=bool)
        key = _digest(color), _digest(mask)
        if key in self._kept:
            return self._kept[key]
        try:
            said = self.asker.ask(LOOKS_PROMPT, [crop_of(np.asarray(color), mask)], max_tokens=48)
            text = re.sub(r"<think>.*?(</think>|$)", " ", str(said.get("text") or ""), flags=re.S)
            words = text.replace('"', " ").strip(" .\n").split()
            looks, error = " ".join(words[:LOOKS_WORDS]) or None, said.get("error")
        except Exception as exc:        # the picture or the server failed: the entry goes without it
            said, words, looks, error = {}, [], None, f"{type(exc).__name__}: {exc}"[:200]
        self.log.append(dict(looks=looks, words=len(words), error=error or (None if looks else "empty answer"),
                             latency_s=said.get("latency_s"), prompt_tokens=said.get("prompt_tokens")))
        if looks:                       # a failure is asked again next time
            self._kept[key] = looks
            while len(self._kept) > KEPT_ANSWERS:
                self._kept.pop(next(iter(self._kept)))
        return looks


class Chooser:
    """One comparative question per doubtful locate: which numbered candidate is the phrase?

    chooser(color, masks, query) returns a record: phrase and its source, numbers (the number
    each mask was shown under), answer, probability (of that number; None when the server gave
    no token probabilities), probs per mask and for "none", choice (the index of the named
    mask, None for "none" or no answer), accepted (the answer names a mask with probability at
    least `confident`), none (the answer is 0 with that probability), latency_s, error. A
    record with asked False and a `skipped` sentence is a question that was not asked
    (question_for). Every record is appended to `log` (the episode's evidence).

    shared: a directory the answers are also kept in. A process forked from this one (a dry
    run) asks through it: of several processes with the same question one asks and the others
    read its answer, and the episode's own locate afterwards reads it too. A request that
    failed is no answer: it counts for those that were waiting for it (they do not wait
    through the same timeout one after another), and whoever comes later asks again.
    collect() brings the questions the forks asked into `log` (asked_in "fork").

    mode: MODES. Every record has `trigger`: True where "ask" asks its question, whatever this
    mode does there. "placebo" logs its own question's answer and never accepts one. "show" makes
    no request; show() queues the pictures for the tool result and lists them in `shown`. "view"
    does the same with plain camera pictures of the same sizes.
    """

    def __init__(self, asker, instruction, confident=None, log=None, shared=None, mode="ask"):
        self.asker, self.instruction = asker, str(instruction or "")
        self.confident = confident_level() if confident is None else float(confident)
        self.log = [] if log is None else log
        self.shared = shared
        self._answers, self._logged, self._pid = {}, set(), os.getpid()
        self.mode, self.shown, self._pending = mode, [], {}

    def _path(self, key):
        name = hashlib.blake2b(repr((key, self.confident)).encode(), digest_size=12).hexdigest()
        return os.path.join(self.shared, name + ".json")

    def _keep(self, key, record):
        self._answers[key] = record
        while len(self._answers) > KEPT_ANSWERS:
            self._answers.pop(next(iter(self._answers)))

    def collect(self):
        """Bring into `log` the questions that forked processes asked (each once)."""
        if not self.shared or os.getpid() != self._pid:
            return
        try:
            names = sorted(os.listdir(self.shared))
        except OSError:
            return
        for name in names:
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.shared, name)) as kept:
                    record = json.load(kept)
            except (OSError, ValueError):
                continue                # being written, or left empty by a fork that was stopped
            self._note(name, record)

    def _note(self, name, record):
        """Put a request another process made into `log`, once."""
        if (name, record.get("ended")) not in self._logged:
            self._logged.add((name, record.get("ended")))
            self.log.append(dict(record, asked_in="fork"))

    def show(self, color, masks, numbers, query, camera, step=None, labels=None):
        """Queue the two pictures of a question for the tool result being made (take_pictures);
        the same doubt met again before that result is out adds nothing. `step`: the simulator's
        step count at this locate, by which take_pictures says what is older than the result."""
        masks = [np.asarray(m, dtype=bool) for m in masks][:MAX_OPTIONS]
        key = (_digest(color), clean_phrase(query), tuple(int(m.sum()) for m in masks))
        if key in self._pending:        # the very same picture: it is of this moment as well
            self._pending[key] = (*self._pending[key][:2], step, *self._pending[key][3:])
        else:
            pictures = marked(color, masks, numbers, labels), montage(color, masks, numbers, labels=labels)
            if self.mode == "view":
                pictures = tuple(fitted(color, p.size) for p in pictures)
            self._pending[key] = (str(query), camera, step, *pictures)
            self.shown.append(dict(query=str(query), camera=camera, step=step, options=len(masks),
                                   labels=list(labels or numbers),
                                   sizes=[list(p.size) for p in pictures]))

    def failed(self, query, exc):
        """Keep a trigger that could not be carried out on record."""
        self.log.append(dict(query=str(query), trigger=True, asked=False, accepted=False,
                             error=f"{type(exc).__name__}: {exc}"[:200]))

    def _placebo(self, color, masks, query, told, key):
        ident = f"{clean_phrase(self.instruction)}|{key[1]}|{len(masks)}"
        numbers = numbering(ident, len(masks))[0]       # the very pictures the question would have
        pictures = [marked(color, masks, numbers), montage(color, masks, numbers)]
        labels = tuple(str(i) for i in range(len(masks) + 1))
        expected = random.Random("placebo:" + ident).randint(1, len(masks))
        text = PLACEBO_PROMPT.format(colour=PALETTE_NAMES[expected - 1], instruction=self.instruction)
        since = time.perf_counter()
        said = self.asker.ask(text, pictures, labels)
        answer, probs = said.get("answer"), said.get("probs")
        return dict(
            query=str(query), phrase=told["phrase"], phrase_source=told["source"], trigger=True, asked=True,
            placebo=True, numbers=numbers, answer=answer, expected=str(expected),
            probability=None if probs is None or answer is None else round(float(probs.get(answer, 0.)), 6),
            choice=None, accepted=False, none=False, latency_s=said.get("latency_s"),
            waited_s=round(time.perf_counter() - since, 4), prompt_tokens=said.get("prompt_tokens"),
            error=said.get("error"), options=len(masks), ended=time.monotonic())

    def _shown(self, color, masks, query, told, key):
        return dict(query=str(query), phrase=told["phrase"], phrase_source=told["source"], trigger=True,
                    asked=False, answer=None, probability=None, choice=None, accepted=False, none=False,
                    latency_s=None, prompt_tokens=None, error=None, options=len(masks), ended=time.monotonic())

    def _ask(self, color, masks, query, told, key):
        if self.mode != "ask":
            return (self._placebo if self.mode == "placebo" else self._shown)(color, masks, query, told, key)
        numbers = numbering(f"{clean_phrase(self.instruction)}|{key[1]}|{len(masks)}", len(masks))[0]
        pictures = [marked(color, masks, numbers), montage(color, masks, numbers)]
        labels = tuple(str(i) for i in range(len(masks) + 1))
        since = time.perf_counter()
        said = self.asker.ask(CHOICE_PROMPT.format(phrase=with_article(told["phrase"]), instruction=self.instruction),
                              pictures, labels)
        answer, probs = said.get("answer"), said.get("probs")
        choice = numbers.index(int(answer)) if answer not in (None, "0") else None
        probability = None if probs is None or answer is None else round(float(probs.get(answer, 0.)), 6)
        sure = probability is not None and probability >= self.confident
        return dict(
            query=str(query), phrase=told["phrase"], phrase_source=told["source"], trigger=True, asked=True,
            numbers=numbers,
            answer=answer, probability=probability, confident=self.confident, choice=choice,
            probs=None if probs is None else [round(float(probs.get(str(n), 0.)), 6) for n in numbers],
            none_probability=None if probs is None else round(float(probs.get("0", 0.)), 6),
            accepted=bool(sure and choice is not None), none=bool(sure and answer == "0"),
            latency_s=said.get("latency_s"), error=said.get("error"), options=len(masks),
            waited_s=round(time.perf_counter() - since, 4), prompt_tokens=said.get("prompt_tokens"),
            ended=time.monotonic())         # one clock for this process and those forked from it

    def __call__(self, color, masks, query):
        masks = [np.asarray(m, dtype=bool) for m in masks][:MAX_OPTIONS]
        key = (_digest(color), clean_phrase(query), tuple(int(m.sum()) for m in masks))
        if key in self._answers:
            return dict(self._answers[key], cached=True)
        told = question_for(self.instruction, query)
        if told["skip"]:
            record = dict(query=str(query), phrase=told["phrase"], phrase_source=told["source"], trigger=False,
                          asked=False, skipped=told["skip"], accepted=False, none=False, choice=None, probability=None,
                          probs=None, error=None, options=len(masks))
            self.log.append(record)
            self._keep(key, record)
            return record
        kept = None
        if self.shared:
            since = time.monotonic()
            try:
                kept = open(self._path(key), "a+")
                fcntl.flock(kept, fcntl.LOCK_EX)        # waits while another process asks this
                kept.seek(0)
                found = kept.read()
                if found:
                    record = json.loads(found)
                    self._note(os.path.basename(kept.name), record)
                    if not record.get("error"):
                        self._keep(key, record)
                    if not record.get("error") or record.get("ended", 0.) >= since:
                        kept.close()
                        return dict(record, cached=True)
            except (OSError, ValueError):
                pass                    # no shared answer: ask
        try:
            record = self._ask(color, masks, query, told, key)
            self.log.append(record)
            if not record.get("error"):         # an outage is not an answer: ask again next time
                self._keep(key, record)
            if kept is not None:
                self._logged.add((os.path.basename(kept.name), record["ended"]))
                try:
                    kept.seek(0)
                    kept.truncate()
                    json.dump(record, kept)
                    kept.flush()
                except (OSError, ValueError):
                    pass
            return record
        finally:
            if kept is not None:
                kept.close()            # and the lock with it


def session_of(robot):
    """The host session a robot's read-only tools run on, or None (a backend that has none)."""
    toolkit = getattr(getattr(robot, "_backend", None), "toolkit", None)
    return getattr(toolkit, "session", None)


def step_of(session):
    """The simulator's step count, or None for a session that has none."""
    return getattr(getattr(session, "scene", None), "steps", None)


def is_candidate_picture(name):
    """Whether an attached image, by its name, is one of take_pictures' (PICTURE_MODES)."""
    return re.fullmatch(r"candidates_\d+_(marked|crops)(\.\w+)?|camera_view_\d+_[ab](\.\w+)?", str(name)) is not None


def take_pictures(robot):
    """(images, lines) for the tool result being made, and forget them: [(name, picture)] of every
    doubt shown since the last result (P2_CHOICE_MODE=show), and one sentence for each. Where the
    robot has moved since the picture, or the pictures are of several moments, the sentence says
    so. The toolkits call this where they attach what robo.show and display asked for."""
    session = session_of(robot)
    chooser = getattr(session, "referent_chooser", None)
    pending = getattr(chooser, "_pending", None)
    images, lines = [], []
    if pending:
        now = step_of(session)
        moments = sorted({step for _, _, step, _, _ in pending.values() if step is not None})
        for n, (query, camera, step, scene, pieces) in enumerate(pending.values(), 1):
            names = f"candidates_{n}_marked", f"candidates_{n}_crops"
            text = (f"{names[0]} and {names[1]} show the candidates of locate({query!r}, camera={camera!r}): "
                    "number n is grounding['candidates'][n-1]")
            if doubt_form()["names"]:
                text = text.replace("number n is grounding['candidates'][n-1]",
                                    "the letters at each are its name in grounding['candidates']")
            if chooser.mode == "view":
                names = f"camera_view_{n}_a", f"camera_view_{n}_b"
                text = f"{names[0]} and {names[1]} show the camera's picture of locate({query!r}, camera={camera!r})"
            images += zip(names, (scene, pieces))
            lines.append(text + _when(step, now, moments) + ".")
        pending.clear()
    return images, lines


def is_candidates(lines):
    """Whether take_pictures' sentences are of candidates ("show") or of plain pictures ("view")."""
    return lines[0].startswith("candidates_")


def _when(step, now, moments):
    """Which moment a picture is of; nothing when all are of one moment and it is the present."""
    if step is None or now is None or moments == [now]:
        return ""
    which = f" of that locate, moment {moments.index(step) + 1} of {len(moments)} in this cell" if len(moments) > 1 else ""
    return which + ("; the scene as it is now" if step == now else "; taken before the robot's later motion, "
                    "the scene may differ now")


@contextmanager
def paused(robot):
    """No comparative question while the tools look for something again themselves (the placement
    check, a pull's own re-measurement): those read every candidate and bind nothing."""
    session = session_of(robot)
    before = getattr(session, "choice_paused", False)
    if session is not None:
        session.choice_paused = True
    try:
        yield
    finally:
        if session is not None:
            session.choice_paused = before


def _timeout(given):
    if given is not None:
        return given
    try:
        return float(os.environ.get("P2_CHOICE_TIMEOUT", ""))
    except ValueError:
        return TIMEOUT_S


def attach(robot, base_url, model, instruction, log=None, timeout=None):
    """Give the robot's session the chooser, unless P2_CHOICE=0. Returns the Chooser or None.

    One attempt per question with a short timeout (TIMEOUT_S, or P2_CHOICE_TIMEOUT): a model
    server that does not answer leaves the referent in doubt, as it was before; it never stops
    a locate. The answers are also kept in a directory of this process's own (removed when it
    exits), which processes forked from it share. P2_CHOICE_MODE: choice_mode(). With
    P2_DOUBT_WORDS=1 (and P2_CHOICE=0) the session gets a Describer instead."""
    session = session_of(robot)
    form = doubt_form()
    if session is not None and base_url and form["words"]:
        session.describer = Describer(Asker(base_url, model, timeout=_timeout(timeout), attempts=1))
    if session is None or not base_url or os.environ.get("P2_CHOICE") == "0":
        return None
    mode, timeout = choice_mode(), _timeout(timeout)
    owner, memory = os.getpid(), "/dev/shm"     # memory first: a network disk may not support locks
    try:
        shared = tempfile.mkdtemp(prefix="p2choice_", dir=memory if os.access(memory, os.W_OK) else None)
        atexit.register(lambda: os.getpid() == owner and shutil.rmtree(shared, ignore_errors=True))
    except OSError:
        shared = None                   # no room for it: each process asks for itself
    session.instruction = instruction
    session.referent_chooser = Chooser(Asker(base_url, model, timeout=timeout, attempts=1), instruction,
                                       log=log, shared=shared, mode=mode)
    return session.referent_chooser
