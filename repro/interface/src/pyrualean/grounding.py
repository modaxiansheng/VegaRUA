# Modified for the anonymous study and offline replay. See NOTICE and SOURCES.json.
# SPDX-License-Identifier: Apache-2.0
"""General open-vocabulary grounding and release tracking.

Uses only the caller's description, RGB-D and public robot state. Nothing here
names an object, a scene or a task: a description is backed off word by word,
every instance is measured in 3-D, and spatial qualifiers are decided by depth
geometry among the instances. Lengths are metres in the robot's frame.

left / right / front / back are the viewer's words: they are decided along the
image axes of the camera the query is made in (its calibrated pose), so they
mean what the picture shows whichever way the camera faces. A host that gives
no camera pose, or P2_SPATIAL_FRAME=robot, decides them in the robot's frame.
"""
import copy
import dataclasses
import itertools
import math
import os
import re
from collections import namedtuple
from types import MethodType

from . import scoring
from .referent_choice import WARNING, Listed, Named, about_order, doubt_form, entries, names_of, reworded

VERSION = "general-v3"
FRAME = "robot frame: right=+x, left=-x, back/behind=+y (away from the robot), front=-y, top=+z"
GUIDE = """
Optional helper tools on this robot. Use them or the low-level API as you see fit.
robo.locate(description) measures an object in 3-D from an open-vocabulary detection.
An undetected phrase is retried without leading modifiers down to the noun. A
spatial qualifier in the description (between
A and B, next to, on, in, under, left/right of, in front of, behind, or
left/right/front/back/center/top/bottom) is decided by depth geometry among all
detected instances. left/right/front/back are as the camera of the query shows
them: left and right as in its picture, front nearer that camera, back/behind
farther from it; pose.grounding.frame gives these directions in robot
coordinates. The reference may carry its own qualifier ("in the top <part> of
the <thing>"): it is located first, the same way.
pose.grounding reports the query used, any fallback, whether the qualifier was
satisfied (None: it could not be checked) or ambiguous, and every candidate with
its measurements. Spatial words that are not the instruction's own settle
nothing (instruction_check); a doubt may be settled by sight (choice). If
nothing is found, try a more common noun for it.
robo.transfer(item, destination) locates both, picks the item and releases it on
the destination; each argument is a description, a pose from locate, or one
candidate. It returns a dict with a reason on failure. An ambiguous description
is not acted on: refine it or pass the candidate you choose. A reached pose or an
open hand does not prove the task is solved: look at robo.show('cam_head').
"""

Query = namedtuple("Query", "head rel anchors side")
ARTICLES = ("the", "a", "an")
# English closed-class spatial words -> geometric predicate.
RELATIONS = {
    "between": "between",
    "next to": "near", "beside": "near", "near": "near", "close to": "near", "closest to": "near",
    "nearest to": "near", "by": "near", "at": "near", "from": "near", "to": "near", "toward": "near",
    "far from": "far", "farthest from": "far", "furthest from": "far",
    "on top of": "on", "on": "on", "atop": "on", "above": "above", "over": "above",
    "inside of": "in", "inside": "in", "in": "in", "within": "in",
    "under": "under", "below": "under", "beneath": "under", "underneath": "under",
    "behind": "behind",
}
SIDES = {
    "left": "left", "leftmost": "left", "right": "right", "rightmost": "right",
    "front": "front", "frontmost": "front", "back": "back", "rear": "back", "rearmost": "back",
    "center": "center", "centre": "center", "central": "center", "middle": "center",
    "top": "top", "upper": "top", "uppermost": "top", "highest": "top",
    "bottom": "bottom", "lower": "bottom", "lowest": "bottom",
}
# Nouns that name a region of the reference rather than a thing ('the left side of X').
PARTS = frozenset("part side half edge end area region section corner portion".split())
_SPLIT = re.compile(r"(.+?)\s+(%s)\s+(.+)" % "|".join(
    re.escape(k) for k in sorted(RELATIONS, key=len, reverse=True)))
# 'X left of Y', 'the top of Y': a side word (and a part noun) directly before 'of'.
_SIDE_OF = re.compile(r"(?:(.+?)\s+)?(?:the\s+)?(%s)(?:\s+(?:%s))?\s+of\s+(.+)" % (
    "|".join(sorted(SIDES, key=len, reverse=True)), "|".join(sorted(PARTS))))
MAX_INSTANCES = 8   # instances measured per query
WEAK = .55          # ignore detections scoring below this fraction of the best one
OVERSIZE = 2.       # a mask this many times larger than its siblings merged with something
#: A sibling whose every measured side is under this is a speck, and a speck is no measure of
#: the others: a part beside one is not thereby a merged mask. Otherwise the rule is as it
#: was. On the development seed's logged reports this lifts 11 of 210 demotions (a control bar
#: beside a 1.4 x 1.8 cm speck), none in an episode that passed; a 1.1 x 2.0 cm speck there
#: still counts, so the value is not a wide margin.
SPECK_M = .02
#: Nouns tried for a reference that is not detected by its own name, only with
#: P2_GENERIC_STAND_IN=1 (what the detector returns for them is not known for any scene).
GENERIC_REFERENCES = ("object", "container")
SAME_MASK = .5      # two masks with this intersection over union are one thing
OPEN_HAND = .6      # gripper reading above which a closing hand is starting a grasp
KEPT = 12           # located descriptions remembered for tracking


def off(name):
    """Whether one general-v3 change is switched off (P2_V3_OFF=name,name,...): for ablations.

    Names: choice, candidate_doubt, stand_in, instruction, demotion, placement, moved, release,
    carry, heading, slot. With none named, everything described in this module is on, except
    what has its own opt-in (P2_GENERIC_STAND_IN=1).
    """
    return name in {n.strip() for n in os.environ.get("P2_V3_OFF", "").split(",")}


def clean(text):
    text = " ".join(str(text).lower().replace("_", " ").strip(" .,\n").split())
    return re.sub(r"^(?:%s)\s+" % "|".join(ARTICLES), "", text)


def _bare(words):
    return " ".join(w for w in words if w not in ARTICLES)


def parse(text):
    """(Query, dropped): 'noun phrase [spatial words [reference]]', and any reference left unused.

    After a preposition a side word is a direction only when no thing is named
    after it ('on the left', 'in the top part of X', 'at the X centre'); before
    a noun it belongs to the reference, which keeps its whole phrase ('on the
    left plate', 'in the top drawer of X') and is located with its own
    qualifier. Without a preposition, '<side> of X' is a direction from X.
    """
    head, rel, anchors, side, dropped = clean(text), None, (), None, None
    if not head:
        return None, None
    m = _SPLIT.fullmatch(head)
    if m:
        head, rel, rest = m[1], RELATIONS[m[2]], clean(m[3])
        part, _, whole = rest.partition(" of ")
        words = part.split()
        named = [w for w in words if w in SIDES]
        thing = named and [w for w in words[words.index(named[0]) + 1:] if w not in SIDES and w not in PARTS]
        if rel == "between":
            anchors = tuple(clean(a) for a in rest.split(" and ", 1))
            if len(anchors) != 2:
                rel = "near"
        elif rel == "behind":
            rel, side, anchors = None, "back", (rest,)
        elif named and not thing:
            # 'on the left', 'in front of X', 'at the X center', 'in the top part of X'
            side = SIDES[named[0]]
            anchor = clean(whole) or _bare(words[:words.index(named[0])])
            anchors = (anchor,) if anchor else ()
            if side not in ("top", "bottom") or not anchors:
                rel = None
        else:
            anchors = (rest,)   # 'on the left plate': the side word is the reference's own
    of = _SIDE_OF.fullmatch(head)
    if of and (of[1] is None or of[1].split()[-1] not in RELATIONS):
        if m:
            head, dropped = of[1] or clean(of[3]), clean(of[3])     # a second reference: not used
        elif of[1]:
            head, side, anchors = of[1], SIDES[of[2]], (clean(of[3]),)   # 'X left of Y'
        else:
            head, side = clean(of[3]), SIDES[of[2]]                 # 'top of Y': that end of Y
    words = head.split()
    for word in words[:-1]:
        side = side or SIDES.get(word)
    head = " ".join(w for i, w in enumerate(words) if w not in SIDES or i == len(words) - 1)
    return Query(head, rel, anchors, side), dropped


def relation(text):
    """Parse 'noun phrase [spatial words [reference]]' into a Query (None if empty)."""
    return parse(text)[0]


def _tokens(text):
    return re.sub(r"[^a-z0-9 ]", " ", str(text or "").lower()).split()


def _same_noun(a, b):
    return a == b or a + "s" == b or a == b + "s"


def _where(tokens):
    """The words right after a noun that say where it is, up to the next 'and' or 'then'
    ('between A and B' keeps its 'and'); [] when the next words say no such thing."""
    text = " ".join(tokens)
    lead = next((k for k in sorted(RELATIONS, key=len, reverse=True) if text == k or text.startswith(k + " ")), None)
    if lead is None and not (tokens[:1] and tokens[0] in SIDES and "of" in tokens[1:3]):
        return []
    keep, skip = [], 1 if lead == "between" else 0
    for word in tokens:
        if word == "then" or (word == "and" and not skip):
            break
        skip -= word == "and"
        keep.append(word)
    return keep


# verbs whose object is followed by where it is to go, not by where it is ('put the X on the Y')
TRANSFER = frozenset("put place set stack move lay drop insert bring stow store slide push pour load "
                     "hang throw toss return transfer position arrange deposit tuck".split())
SEVERAL = frozenset("both all two three four each every".split())


def _to_go(tokens, i):
    """Whether the thing named at tokens[i] is the object of a verb of moving something: the
    spatial words after it then say where it is to go. A side word of its own noun phrase ('put
    the left X on ...') is passed over; one that stands for a place ('left of the X') is not."""
    for k in range(i - 1, -1, -1):
        word = tokens[k]
        if word in TRANSFER:
            return True
        if word in RELATIONS or (word in SIDES and tokens[k + 1] in ("of", *PARTS)):
            return False
    return False


def _several(tokens, i):
    """Whether the instruction means more than one of the thing named at tokens[i]: a plural, or
    'both', 'all', a number inside its noun phrase ('both X', 'two black X'). 'both the X and
    the Y' is one X and one Y: a word before the article counts for nothing here."""
    word = tokens[i]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return True
    for back in tokens[max(0, i - 4):i][::-1]:
        if back in ARTICLES or back in RELATIONS or back == "and":
            return False
        if back in SEVERAL:
            return True
    return False


def _place_of(tokens, i):
    """The instruction's words for where the thing named at tokens[i] is: the spatial words that
    follow it, at most three more words of its noun phrase on ('the black <noun> next to ...').
    [] when they say where it is to go (_to_go)."""
    if _to_go(tokens, i):
        return []
    j = i + 1
    for _ in range(3):
        if j >= len(tokens) or tokens[j] in ("and", "then") or _where(tokens[j:]):
            break
        j += 1
    return _where(tokens[j:]) if j < len(tokens) else []


def _named(tokens, head):
    """(word, places): the last word of a description's noun phrase that the instruction uses too
    (a caller may add a class noun of its own after it), and where it stands in the instruction."""
    for word in reversed(head.partition(" of ")[0].split()):
        if word in SIDES or word in ARTICLES:
            continue
        places = [i for i, t in enumerate(tokens) if _same_noun(t, word)]
        if places:
            return word, places
    return None, []


def instruction_check(instruction, text):
    """How a description's spatial words compare with the task instruction's for the same noun.

    None when there is nothing to compare: no instruction, no spatial word in the description,
    or its noun is not in the instruction. Else dict(noun, query, instruction, backed, note):
    `query` the description's spatial words, `instruction` the instruction's own words after
    that noun (None when it says nothing about where), `backed` whether the description's
    relation and side are the instruction's (the relation after the same noun; a side word in
    that noun's own phrase or place), or the instruction means several of that noun (`several`: the
    caller's words then choose among things that are all meant). Words that say where the noun is
    to go ('put the X on the Y') are not where it is. Words only: no object, scene or task is
    known here.
    """
    query = relation(text) if instruction else None
    if query is None or not (query.rel or query.side) or off("instruction"):
        return None
    tokens = _tokens(instruction)
    noun, places = _named(tokens, query.head)
    if not places:
        return None
    said, backed = None, False
    if any(_several(tokens, i) for i in places):
        return dict(noun=noun, query=_words(query), instruction=None, backed=True, note=None, several=True)
    for i in places:
        where = _place_of(tokens, i)
        if where and said is None:
            said = " ".join(where)
        theirs = relation(noun + " " + " ".join(where)) if where else None
        rel_ok = query.rel is None or (theirs is not None and theirs.rel == query.rel)
        sides = {SIDES[t] for t in tokens[max(0, i - 4):i] + where if t in SIDES}
        if said is None and not where and sides:
            said = " ".join(t for t in tokens[max(0, i - 4):i] if t in SIDES)
        side_ok = query.side is None or query.side in sides or (theirs is not None and theirs.side == query.side)
        backed = backed or (rel_ok and side_ok)
    mine = _words(query)
    note = None if backed else (
        f"the task instruction says {noun!r} {said!r}; this description says {mine!r}" if said else
        f"the task instruction gives no place for {noun!r}; {mine!r} is this description's own")
    return dict(noun=noun, query=mine, instruction=said, backed=backed, note=note)


def variants(phrase):
    """(query, fallback note): the phrase, then fewer leading modifiers; without and with an article."""
    core, of, rest = phrase.partition(" of ")
    words = core.split()
    options = [(phrase, None)]
    if of:
        options.append((core, "dropped %r" % (of + rest).strip()))
    options += [(" ".join(words[i:]), "dropped %r" % " ".join(words[:i])) for i in range(1, len(words))]
    for query, note in options:
        yield query, note
        yield "the " + query, note or "added article"


def _get(pose, key):
    return pose.get(key) if isinstance(pose, dict) else getattr(pose, key, None)


def _xy(pose):
    return tuple(_get(pose, "center_xyz")[:2])


def usable(pose):
    return bool(pose is not None and _get(pose, "found") is not False
                and _get(pose, "center_xyz") is not None and _get(pose, "top_z") is not None)


def inside(pose, xy, margin=0.):
    """Whether xy lies in the measured footprint rectangle of pose, grown by margin."""
    width = _get(pose, "width_m")
    if not usable(pose) or not width:
        return False
    length = _get(pose, "length_m") or width
    a = math.radians(_get(pose, "long_axis_deg") or 0.)
    cx, cy = _xy(pose)
    dx, dy = xy[0] - cx, xy[1] - cy
    return (abs(dx*math.cos(a) + dy*math.sin(a)) <= length/2 + margin
            and abs(dy*math.cos(a) - dx*math.sin(a)) <= width/2 + margin)


def _same(a, b):
    """Two measurements of one object: same place, same top."""
    return (math.dist(_xy(a), _xy(b)) <= (a.get("width_m") or 0)/2
            and abs(a["top_z"] - b["top_z"]) <= .25 * (a.get("height_m") or b.get("height_m") or 0))


def _points(session, camera, hit):
    """Finite world points under a mask, or None when the host exposes no depth map."""
    world = getattr(session, "world", None)
    if world is None or getattr(hit, "mask", None) is None:
        return None
    import numpy as np
    points = np.asarray(world(camera))[np.asarray(hit.mask, dtype=bool)]
    points = points[np.isfinite(points).all(axis=1)]
    return points if len(points) >= 20 else None


def _from_depth(session, camera, hit, pose):
    """Measure a mask the host could not (e.g. a flat region) from its own depth points."""
    points = _points(session, camera, hit)
    if points is None:
        return pose
    import numpy as np
    low, mid, high = np.percentile(points, [5, 50, 95], axis=0)
    flat = points[:, :2] - mid[:2]
    major = np.linalg.eigh(np.cov(flat.T))[1][:, 1]
    spans = [float(np.ptp(np.percentile(flat @ axis, [2, 98])))
             for axis in (major, np.array([-major[1], major[0]]))]
    angle = (math.degrees(math.atan2(major[1], major[0])) + 90) % 180 - 90
    pose = {k: v for k, v in pose.items() if k != "geometry_error"}
    return dict(pose, center_xyz=[round(float(mid[0]), 4), round(float(mid[1]), 4),
                                  round(float(low[2] + high[2])/2, 4)],
                top_z=round(float(high[2]), 4), height_m=round(float(high[2] - low[2]), 4),
                length_m=round(spans[0], 4), width_m=round(spans[1], 4),
                long_axis_deg=round(angle, 1), measure_note="measured from the mask's depth points")


def _axis(session, camera, hit):
    """Principal 3-D direction of a mask's depth points (unit vector) or None."""
    points = _points(session, camera, hit)
    if points is None:
        return None
    import numpy as np
    axis = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][0]
    return [round(float(v), 3) for v in axis]


def _instances(session, camera, text, phrase, threshold, measure, tried):
    """All measurable instances of a phrase, backing off until something is detected."""
    client = getattr(session.sam3_client, "inner", session.sam3_client)
    color = session.views()[camera]["color"]
    for query, note in variants(phrase):
        tried.append(query)
        if hasattr(client, "segment_many"):
            hits = client.segment_many(color, text_prompt=query, min_score=float(threshold))
        else:
            hit = client.segment(color, text_prompt=query, min_score=float(threshold))
            hits = [hit] if hit.found else []
        poses = []
        for hit in hits[:MAX_INSTANCES]:
            if hit.score < WEAK * hits[0].score:
                break
            pose = measure(session, camera, text, hit)
            if not usable(pose):
                pose = _from_depth(session, camera, hit, pose)
            if usable(pose) and not any(_same(pose, p) for p in poses):
                poses.append(dict(pose, _hit=hit))
        if poses:
            _flag_oversized(poses)
            return poses, query, note
    return [], None, None


def _speck(pose):
    sides = [pose[k] for k in ("length_m", "height_m") if isinstance(pose.get(k), (int, float))]
    return bool(sides) and max(sides) < SPECK_M


def _flag_oversized(poses):
    """Label (never remove) an instance much larger than its siblings: it is ranked, but demoted."""
    for pose in poses:
        for key in ("length_m", "height_m"):
            sizes = sorted(p[key] for p in poses if p is not pose and p.get(key)
                           and (off("demotion") or not _speck(p)))
            if not sizes or not pose.get(key):
                continue
            median = sizes[len(sizes)//2]
            if pose[key] > OVERSIZE * median:
                pose["demoted"] = (f"{key} {pose[key]:.3f} is over {OVERSIZE:g}x the other "
                                   "instances (mask merged with a support or the hand?)")


def workspace_of(station):
    """What the embodiment description says about reach, as locate's workspace test needs it.

    station: a harness.Station, its to_json() dict, or the dict this returns.
    Returns dict(bases=[(x, y, z), ...], radius_m, floor_z) or None when the
    description gives no reach. radius_m is the furthest horizontal distance
    from an arm's base that the description states for the grasp point (over
    all its pitches and heights); floor_z is the support plane less the
    clearance the fingertips are kept above it. No constant of this module.
    """
    if station is None:
        return None
    if isinstance(station, dict) and "radius_m" in station:
        return station
    try:
        bases, reach = _get(station, "bases"), _get(station, "reach")
        rows = reach.get("y_m", reach)
        bases = [tuple(float(v) for v in b) for b in (bases.values() if hasattr(bases, "values") else bases)]
        far = max(float(y) for row in rows.values() for y in row if y is not None)
        radius = max(far - b[1] for b in bases)
        floor = _get(station, "table_top_z")
        if floor is not None:
            floor = float(floor) - float(_get(station, "tip_keep_m") or 0.)
    except (AttributeError, TypeError, ValueError, KeyError):
        return None
    return dict(bases=bases, radius_m=round(radius, 4), floor_z=floor) if radius > 0 else None


def _flag_unreachable(poses, space):
    """Label an instance the arm cannot get to, by the embodiment's own figures. Returns those labelled."""
    if not space:
        return []
    out = []
    for pose in poses:
        x, y = _xy(pose)
        gap = min(math.hypot(x - b[0], y - b[1]) for b in space["bases"])
        half = (pose.get("length_m") or pose.get("width_m") or 0.) / 2
        why = None
        if gap - half > space["radius_m"]:
            why = (f"outside reach: {gap:.2f} m from the arm's base; the embodiment description "
                   f"gives {space['radius_m']:.2f} m")
        elif space.get("floor_z") is not None and pose["top_z"] < space["floor_z"]:
            why = f"outside reach: its top z={pose['top_z']:.3f} is below the support plane"
        if why:
            pose["outside_reach"] = why
            out.append(pose)
    return out


ROBOT_AXES = ((1., 0.), (0., 1.))   # (right, back) in the robot's frame


def view_axes(session, camera):
    """(right, back) unit vectors on the ground plane for the viewer's words, and their frame.

    From the camera's calibrated pose (camera-to-world, looking down its -z
    with +x to the image's right and +y up): right is the image's right, back
    is away from the camera (the image's top for a camera that looks down).
    Without a usable pose, or with P2_SPATIAL_FRAME=robot: the robot's frame.
    """
    try:
        pose = None if os.environ.get("P2_SPATIAL_FRAME") == "robot" else session.views()[camera].get(
            "extrinsic_matrix")
        right = (float(pose[0][0]), float(pose[1][0]))
        away = (float(pose[0][1]) - float(pose[0][2]), float(pose[1][1]) - float(pose[1][2]))
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        return ROBOT_AXES, FRAME
    if min(math.hypot(*right), math.hypot(*away)) < .3:   # looking along its own image x axis
        return ROBOT_AXES, FRAME
    right = tuple(v / math.hypot(*right) + 0. for v in right)
    turn = 1. if -right[1]*away[0] + right[0]*away[1] > 0 else -1.
    away = (-turn*right[1] + 0., turn*right[0] + 0.)   # square to it, on the far side (+ 0.: no -0.)
    text = ("view of %s: left/right as in its image, front = nearer the camera; in robot coordinates "
            "right=(%+.2f, %+.2f), back=(%+.2f, %+.2f), top=+z" % (camera, *right, *away))
    return (right, away), text


def _spread(poses):
    """(origin, unit axis, median) of the instances along the direction they are most spread in 3-D."""
    import numpy as np
    points = np.array([(*_xy(p), p["top_z"]) for p in poses], dtype=float)
    origin = points.mean(axis=0)
    axis = np.linalg.svd(points - origin, full_matrices=False)[2][0]
    return origin, axis, float(np.median((points - origin) @ axis))


def _value(query, pose, anchors, center, axes=ROBOT_AXES, line=None):
    """(satisfied, value): how well one candidate fits the qualifier. Larger is better, metres."""
    x, y = _xy(pose)
    half = (pose.get("width_m") or 0) / 2
    best = (False, -math.inf)
    if query.rel == "between":
        for a, b in itertools.product(*anchors):
            if _same(pose, a) or _same(pose, b):
                continue
            (ax, ay), (bx, by) = _xy(a), _xy(b)
            length = math.hypot(bx - ax, by - ay)
            if not length:
                continue
            along = ((x-ax)*(bx-ax) + (y-ay)*(by-ay)) / length**2
            lateral = abs((x-ax)*(by-ay) - (y-ay)*(bx-ax)) / length
            best = max(best, (0 < along < 1 and lateral < length/2,
                              -math.dist((x, y), ((ax+bx)/2, (ay+by)/2))))
        return best
    for anchor in (anchors[0] if anchors else [None]):
        ok, ref, gap = True, center, 0.
        if anchor is not None:
            if _same(pose, anchor):
                continue
            ref = _xy(anchor)
            gap = math.dist((x, y), ref)
            over, higher = inside(anchor, (x, y), half), pose["top_z"] > anchor["top_z"]
            ok = {"on": over and higher, "above": over and higher,
                  "in": over and not higher, "under": over and not higher}.get(query.rel, True)
        value = gap if query.rel == "far" else -gap
        if query.side:
            (rx, ry), (bx, by) = axes
            dx, dy = (x - ref[0])*rx + (y - ref[1])*ry, (x - ref[0])*bx + (y - ref[1])*by
            toward = dict(left=-dx, right=dx, front=-dy, back=dy, top=pose["top_z"],
                          bottom=-pose["top_z"],
                          center=-math.dist((x, y, pose["top_z"])[:len(ref)], ref))[query.side]
            if line is not None and anchor is None and query.side == "center":
                origin, axis, median = line     # the middle one of a row, whichever way the row runs
                toward = -abs(sum((v - o)*a for v, o, a in zip((x, y, pose["top_z"]), origin, axis)) - median)
            if anchor is None or query.side in ("top", "bottom", "center"):
                value = toward                  # the extreme instance in that direction
            else:
                ok = ok and toward > 0          # on that side of the reference, nearest first
        best = max(best, (ok, value))
    return best


def _rank(query, poses, anchors, center, axes=ROBOT_AXES, line=None):
    """Order candidates by the qualifier. Returns (ordered, satisfied, tied).

    Every candidate is ranked, a demoted one too; among equals the one that is
    not demoted and then the better detection comes first.
    """
    scored = sorted(((*_value(query, p, anchors, center, axes, line), not p.get("demoted"), -i)
                     for i, p in enumerate(poses)), reverse=True)
    ordered = [poses[-row[3]] for row in scored]
    tied = (len(scored) > 1 and scored[0][0] == scored[1][0]
            and scored[0][1] - scored[1][1] < (ordered[0].get("width_m") or 0)/2)
    return ordered, scored[0][0], tied


def _brief(pose):
    keys = ("center_xyz", "top_z", "height_m", "length_m", "width_m", "long_axis_deg",
            "grasp_yaw", "score", "centroid_rc", "demoted", "outside_reach",
            # what the grasp and the release height read besides the size (a candidate passed to
            # pick must behave as the best pose does)
            "support_z", "elevation_m", "hollow_m")
    return dict({k: pose[k] for k in keys if pose.get(k) is not None}, found=True)


def _words(query):
    return " ".join(filter(None, (query.side, query.rel, " and ".join(query.anchors))))


def _reference(session, camera, text, phrase, threshold, measure):
    """(instances, note) of a reference phrase; one with its own qualifier is located by it."""
    query = relation(phrase)
    if query is None or not (query.rel or query.side):
        return _instances(session, camera, text, phrase, threshold, measure, [])[0], None
    # a reference is not the binding: no question by sight is asked about it (its own doubt is
    # reported with the qualifier it was to check)
    before = getattr(session, "choice_paused", False)
    try:
        session.choice_paused = True
    except AttributeError:
        pass
    try:
        found = resolve(session, camera, phrase, threshold, measure)
    finally:
        try:
            session.choice_paused = before
        except AttributeError:
            pass
    if not usable(found):
        return [], None
    info = found["grounding"]
    doubt = info.get("ambiguous") or info.get("satisfied") is not True
    return [found], (f"the reference {phrase!r} is itself uncertain: "
                     f"{info.get('reason') or 'several candidates'}" if doubt else None)


def _overlap(a, b):
    """Intersection over union of two instances' masks; None without both masks. (Not the share
    of the smaller one: a thing standing on its reference lies inside the reference's outline.)"""
    ma, mb = getattr(a.get("_hit"), "mask", None), getattr(b.get("_hit"), "mask", None)
    if ma is None or mb is None:
        return None
    import numpy as np
    ma, mb = np.asarray(ma, dtype=bool), np.asarray(mb, dtype=bool)
    union = int((ma | mb).sum())
    return float((ma & mb).sum()) / union if union else 0.


def _is_one_of(pose, others):
    """The instance is one of `others` again: the same masks, or (without masks) the same place."""
    for other in others:
        share = _overlap(pose, other)
        if (share is not None and share >= SAME_MASK) or (share is None and (_same(pose, other) or _same(other, pose))):
            return True
    return False


def _stand_in(session, camera, text, phrase, threshold, measure, exclude):
    """(instances, note) for a reference that was not detected by its own words.

    '<part> of X': X itself, located the same way. With P2_GENERIC_STAND_IN=1 also the nouns
    of GENERIC_REFERENCES. The item's own instances and the other references (`exclude`) never
    stand in. What is found this way is a stand-in: it is not the thing the description
    names, so resolve() orders the candidates by it and never takes the qualifier as
    established.
    """
    if off("stand_in"):
        return [], None
    whole = phrase.partition(" of ")[2]
    if whole:
        found = [p for p in _reference(session, camera, text, clean(whole), threshold, measure)[0]
                 if not _is_one_of(p, exclude)]
        if found:
            return found, f"{phrase!r} was not detected: the whole {clean(whole)!r} stands in for it"
    for noun in GENERIC_REFERENCES if os.environ.get("P2_GENERIC_STAND_IN") == "1" else ():
        found = [p for p in _instances(session, camera, text, noun, threshold, measure, [])[0]
                 if not p.get("demoted") and not _is_one_of(p, exclude)]
        if found:
            return found, (f"{phrase!r} was not detected by name: {len(found)} other thing(s) found as "
                           f"{noun!r} stand in for it")
    return [], None


def _labels(session, camera, text, poses):
    """(names or None, poses) in the order in which a doubt lists them (referent_choice.doubt_form)."""
    form = doubt_form()
    if form["names"]:
        names = names_of(session.views()[camera]["color"], text, poses)
        order = sorted(range(len(poses)), key=lambda i: names[i])
        return [names[i] for i in order], [poses[i] for i in order]
    return None, poses[::-1] if form["reversed"] else poses


def _promoted(session, info, kept, far, ranked=False):
    """(candidates, returned one, the tool's own first two or None) under P2_DOUBT_TOOL.

    The two are named in every condition, at the doubts where the switch does something: a doubt that
    says nothing of an order, over a list that no qualifier ranked (its order would be an answer about
    the scene, and the switch a wrong one), with two candidates to offer of which neither is flagged."""
    if (ranked or len(kept) < 2 or getattr(session, "choice_paused", False)
            or any(p.get(f) for p in kept[:2] for f in ("demoted", "outside_reach"))
            or about_order(info.get("reason"))
            or referent_doubt(dict(grounding=dict(info, candidates=[_brief(p) for p in kept + far]))) is None):
        return kept, None, None
    a, b = two = kept[:2]
    tool = doubt_form()["tool"]
    if tool in ("all", "score"):
        scores = sorted((a.get("score") or 0., b.get("score") or 0.))
        a, b = dict(a, score=scores[0]), dict(b, score=scores[1])
    kept = ([b, a] if tool == "all" else [a, b]) + kept[2:]
    return kept, b if tool == "pose" else None, two


def _report(session, camera, text, info, poses, pictures=None, two=None):
    """The candidates of a report. Where the referent is in doubt: in the form this run gives a
    doubt, the reason worded to fit, and the doubt noted for the evaluation (scoring; the caller
    gets nothing of it, nor of `pictures`). A tool's own look (choice_paused) is reported plainly."""
    own = [dict(_brief(p), query=info.get("query")) for p in poses]
    if (getattr(session, "choice_paused", False)
            or referent_doubt(dict(grounding=dict(info, candidates=own))) is None):
        return own
    describer = getattr(session, "describer", None)
    for brief, pose in zip(own, poses) if describer is not None else ():
        mask = getattr(pose["_hit"], "mask", None)
        looks = describer(session.views()[camera]["color"], mask) if mask is not None else None
        if looks:
            brief["looks"] = looks
    names, listed = _labels(session, camera, text, poses)
    order = [next(i for i, p in enumerate(poses) if p is q) for q in listed]
    out, form = own, doubt_form()
    if names:
        out = Named((n, own[i]) for n, i in zip(names, order))
    elif form["reversed"]:
        out = Listed(own[i] for i in order)
    if out is not own:
        out._own = own
    from . import decision
    decision.queue(session, text, camera, out, WARNING if form["warn"] and two else None)
    scoring.doubt(session, camera, text, info, out, own, order, names, pictures, two)
    if info.get("reason"):
        info["reason"] = reworded(info["reason"], form)
    if form["warn"] and two:                # where the switch above would act, and nowhere else
        info["reason"] = str(info.get("reason") or "several candidates fit the description.") + " " + WARNING
    return out


def _options(info, kept):
    """The outlined candidates a question by sight is about; none where the referent is not in doubt."""
    if referent_doubt(dict(grounding=dict(info, candidates=[_brief(p) for p in kept]))) is None:
        return []
    return [p for p in kept if getattr(p["_hit"], "mask", None) is not None][:8]


def _settle(session, camera, text, info, kept, far=None):
    """Ask the session's chooser which candidate is meant when the referent is in doubt.

    One comparative question (referent_choice.Chooser: numbered outlines, crops, the
    instruction's own phrase, 0 for none). A confident answer makes that candidate the binding
    and clears the doubt; the record is kept in info['choice'] either way. Without a confident
    answer the candidates are ordered by the answer's probabilities, never left in the order
    of the detector's scores as if that were a choice. Returns the candidates, reordered.
    Under the control modes "show", "view" and "placebo" (P2_CHOICE_MODE) nothing is settled or reordered.
    far: the instances reported after `kept` (the pictures' numbers are places in the whole list).
    """
    chooser = getattr(session, "referent_chooser", None)
    far = far or []
    if chooser is None or getattr(session, "choice_paused", False) or off("choice"):
        return kept
    options = _options(info, kept)
    if len(options) < 2:
        return kept
    mode = getattr(chooser, "mode", "ask")
    if mode == "placebo":       # the time and the cost of a question; the doubt stays word for word
        try:
            chooser(session.views()[camera]["color"], [p["_hit"].mask for p in options], text)
        except Exception as exc:
            chooser.failed(text, exc)
        return kept
    try:
        said = dict(chooser(session.views()[camera]["color"], [p["_hit"].mask for p in options], text))
        if mode in ("show", "view") and not said.get("skipped"):
            # the caller sees what the question would have shown, numbered as its candidates are
            # listed, and decides; the report stays as locate left it
            labels, listed = _labels(session, camera, text, kept + far)
            places = [next(i for i, p in enumerate(listed, 1) if p is q) for q in options]
            if doubt_form()["swap"] and {1, 2} <= set(places):
                places = [{1: 2, 2: 1}.get(n, n) for n in places]
            chooser.show(session.views()[camera]["color"], [p["_hit"].mask for p in options], places, text, camera,
                         step=getattr(getattr(session, "scene", None), "steps", None),
                         labels=labels and [labels[n - 1] for n in places])
            return kept
    except Exception as exc:  # the model server or the picture failed: the doubt stays as it was
        info["choice"] = dict(accepted=False, error=f"{type(exc).__name__}: {exc}"[:200])
        return kept
    if said.get("skipped") and mode in ("show", "view"):
        return kept
    if said.get("skipped"):
        # no question fits (several things it could name, several meant, a viewer's word): the
        # doubt stays, with what the caller can do about it
        info["choice"] = dict(asked=False, accepted=False, skipped=said["skipped"])
        info["reason"] = str(info.get("reason") or "several candidates fit the description.") + " " + said["skipped"] + "."
        return kept
    # the report carries what the caller can use; the whole record is in the chooser's own log
    info["choice"] = {k: said[k] for k in ("phrase", "options", "probability", "accepted", "none", "error")
                      if said.get(k) is not None}
    why = str(info.get("reason") or "several candidates fit the description.")
    if said.get("accepted") and said.get("choice") is not None and said["choice"] < len(options):
        chosen = options[said["choice"]]
        info.update(ambiguous=False, reason=(
            f"settled by sight: of {len(options)} numbered candidates the model named this one as "
            f"{said.get('phrase')!r} (probability {said.get('probability')}). Asked because: {why}"))
        return [chosen] + [p for p in kept if p is not chosen]
    probs = said.get("probs")
    if said.get("none"):
        info["reason"] = why + (f" Asked by sight, none of the {len(options)} candidates was named as "
                                f"{said.get('phrase')!r}: describe it by the instruction's own words.")
    elif probs and len(probs) == len(options):
        order = sorted(range(len(options)), key=lambda i: -probs[i])
        ranked = [options[i] for i in order]
        kept = ranked + [p for p in kept if not any(p is q for q in ranked)]
        info["choice"]["order"] = "candidates ordered by the answer's probabilities"
        info["reason"] = why + (f" A question by sight did not settle it (best probability "
                                f"{max(probs):.2f} for {said.get('phrase')!r}).")
    return kept


def resolve(session, camera, text, threshold, measure, workspace=None):
    """The locate tool: back off, measure every instance, decide qualifiers geometrically.

    workspace: the embodiment's reach (a harness.Station, its JSON, or
    workspace_of(...) of either); when omitted, session.workspace is used if the
    host set it. Without one no reach test is made.

    No instance is removed. One much larger than its siblings is 'demoted' and
    one the arm cannot get to is 'outside_reach': both stay in the candidates,
    labelled. ambiguous=True means the referent was not established: several
    instances and nothing in the description that separates them, a qualifier
    that none or two of them fit, or a best fit that is a demoted mask. It never
    comes with satisfied=True. A qualifier that could not be checked (satisfied
    None) is ambiguous only among instances that are neither demoted nor out of
    reach; a better-scoring detection out of reach makes the result ambiguous.
    """
    query, dropped = parse(text)
    miss = dict(found=False, camera=camera, text_prompt=text)
    if query is None:
        return dict(miss, geometry_error="empty description")
    tried = []
    poses, used, note = _instances(session, camera, text, query.head, threshold, measure, tried)
    if not poses:
        reason = (f"no instance of {query.head!r} detected (tried {tried}). Try a more "
                  "common noun for it, then its visible colour or shape.")
        return dict(miss, geometry_error=reason, grounding=dict(tried=tried, reason=reason))
    space = workspace_of(workspace if workspace is not None else getattr(session, "workspace", None))
    far = _flag_unreachable(poses, space)
    near = [p for p in poses if not p.get("outside_reach")]
    if not near:
        near, far = poses, []           # nothing else to offer: they stay labelled
    clear = [p for p in near if not p.get("demoted")]
    aside = [p for p in near if p.get("demoted")]
    kept = clear + aside                # detection order, demoted ones last
    several = ("Add a visible qualifier or the instruction's own spatial words, or pass the candidate "
               "you choose.")
    info = dict(query=used, fallback=note, instances=len(poses), ambiguous=False)
    anchors, missing, doubts, stood = [], None, [], []
    for phrase in query.anchors:
        found, doubt = _reference(session, camera, text, phrase, threshold, measure)
        # a 'reference' that is one of the item's own instances again is not a reference
        found = found if off("stand_in") else [p for p in found if not _is_one_of(p, poses)] or (
            found if not any(getattr(p.get("_hit"), "mask", None) is not None for p in found) else [])
        if not found:
            found, doubt = _stand_in(session, camera, text, phrase, threshold, measure,
                                     poses + [a for group in anchors for a in group])
            stood += [doubt] if found else []
        if not found:
            missing = phrase
            break
        anchors.append(found)
        doubts += [doubt] if doubt and doubt not in stood else []
    axes, frame = view_axes(session, camera)
    ranked = False
    if query.rel or query.side:
        info.update(relation=_words(query), frame=frame)
    if missing:
        info.update(satisfied=None, ambiguous=len(clear or kept) > 1,
                    reason=f"reference {missing!r} was not detected, so the qualifier was not "
                           "checked. Describe the reference by what is visible.")
    elif query.rel or query.side:
        basis = clear or near
        center = [sum(v)/len(basis) for v in zip(*((*_xy(p), p["top_z"]) for p in basis))]
        # 'middle' is the middle one of a row of three or more, along the direction the row runs.
        ordinal = query.side == "center" and not anchors
        line = _spread(basis) if ordinal and len(basis) >= 3 else None
        world = getattr(session, "world", None)
        if ordinal and line is None and world is not None:
            import numpy as np      # too few for a middle one: order them by the middle of the view
            center = np.nanmedian(np.asarray(world(camera)).reshape(-1, 3)[:, :2], axis=0).tolist()
        kept, satisfied, tied = _rank(query, near, anchors, center, axes, line)
        ranked = True
        info.update(satisfied=satisfied, ambiguous=tied or (not satisfied and len(kept) > 1))
        if ordinal and line is None:
            info.update(satisfied=None, ambiguous=len(kept) > 1,
                        reason=f"{_words(query)!r} needs three or more instances to have a middle one "
                               f"and {len(basis)} of {used!r} {'was' if len(basis) == 1 else 'were'} "
                               "detected; ordered by closeness to the middle of the view.")
        elif not satisfied:
            info["reason"] = f"no candidate satisfies {_words(query)!r}; ordered by closeness to it."
        elif tied:
            info["reason"] = f"two candidates fit {_words(query)!r} almost equally."
        elif kept[0].get("demoted") and len(kept) > 1:
            info.update(ambiguous=True, reason=f"the candidate that fits {_words(query)!r} best has an "
                        "oversized mask, so its measurement may include something else. " + several)
        elif doubts:
            info.update(satisfied=None, ambiguous=len(kept) > 1, reason=doubts[0])
        if stood:
            # a stand-in is not the reference the description names: the predicate checked against
            # it is another one, so it orders the candidates and establishes nothing
            fits = [p for p in near if _value(query, p, anchors, center, axes, line)[0]]
            info["reference_stand_in"] = stood
            more = len(clear or kept) > 1
            if not more:
                kept = clear + aside    # one instance to offer: as when the reference is not found
            info.update(satisfied=None, ambiguous=more, reason=stood[0] + (
                f"; {len(fits)} of {len(near)} candidates fit {_words(query)!r} against it, which orders "
                "them and does not establish which one is meant" if len(near) > 1 else
                f"; one instance of {used!r}, so {_words(query)!r} was not checked"))
    elif aside and near[0].get("demoted"):
        info.update(ambiguous=True, reason=f"the best detection of {used!r} has an oversized mask and "
                    "was put after the others; it may still be the object. " + several)
    elif len(clear) > 1:
        only = "only " if note and note.startswith("dropped") else ""
        info.update(ambiguous=True, reason=f"{only}{used!r} was detected and it has {len(clear)} "
                    "instances that the description does not separate. " + several)
    if dropped:
        # A reference that was read but not used must not pass for a checked qualifier.
        info.update(satisfied=None, ambiguous=len(clear or kept) > 1,
                    reason=f"the reference {dropped!r} was not used: give one spatial relation per "
                           "description, or locate both and compare their positions.")
    said = instruction_check(getattr(session, "instruction", None), text)
    if said is not None:
        info["instruction_check"] = said
        if not said["backed"] and len(clear or kept) > 1:
            # the caller's own spatial words: they order the candidates, they do not establish one
            info.update(satisfied=None, ambiguous=True, reason=said["note"] + ". With "
                        f"{len(clear or kept)} instances that does not establish which one is meant: "
                        "use the instruction's own words, or pass the candidate you choose.")
    if info["ambiguous"] and info.get("satisfied"):
        info["satisfied"] = None        # not established: never 'satisfied' and 'ambiguous' at once
    kept, returned, two = _promoted(session, info, kept, far, ranked)
    pictures = scoring.due(session, text, _options(info, kept))
    kept = _settle(session, camera, text, info, kept, far)
    best = kept[0] if returned is None else returned
    beyond = [p for p in far if (p.get("score") or 0.) > (best.get("score") or 0.)]
    if beyond and not info["ambiguous"]:
        # the better detection was set aside only for where it is: the caller must see that
        info.update(ambiguous=True, reason=f"a better-scoring detection of {used!r} lies outside the "
                    "arm's reach and was put after the others; the one returned may be another "
                    "instance. " + several)
        if info.get("satisfied"):
            info["satisfied"] = None
    axis = _axis(session, camera, best["_hit"])
    if axis:
        info["axis_xyz"] = axis
    info["candidates"] = _report(session, camera, text, info, kept + far, pictures, two)
    return dict({k: v for k, v in best.items() if k != "_hit"}, text_prompt=text, grounding=info)


def referent_doubt(pose):
    """A short reason when a pose's own grounding says the referent was not established, else None.

    Doubt: ambiguous=True, or a qualifier that was not satisfied (False) with
    more than one instance detected, or not checked (None) with more than one
    instance that is neither demoted nor out of reach. None for a pose
    without a grounding report (a candidate taken from pose.grounding
    ['candidates'], a hand-made dict, a description) and for one marked as the
    caller's explicit choice (grounding['chosen'] is True, see mark_chosen).
    """
    info = None if pose is None or isinstance(pose, str) else _get(pose, "grounding")
    if not isinstance(info, dict) or info.get("chosen") is True:
        return None
    if isinstance(info.get("choice"), dict) and info["choice"].get("accepted") is True and not info.get("ambiguous"):
        return None                     # settled by one comparative question (see _settle)
    if info.get("ambiguous"):
        return str(info.get("reason") or "several candidates fit the description.")
    if "satisfied" not in info or info["satisfied"] is True:
        return None
    report = entries(info)
    count = info.get("instances") or len(report)
    if info["satisfied"] is None and report:
        # A qualifier that could not be checked leaves the referent open only among instances
        # that could be meant: a mask set aside as oversized or out of reach is not a second one.
        clear = sum(1 for c in report if not (_get(c, "demoted") or _get(c, "outside_reach")
                                              or _get(c, "rejected")))    # 'rejected': a report of general-v1
        count = min(count, clear) if clear else count
    if count > 1:
        return str(info.get("reason") or "several candidates fit the description.")
    return None


def identity_doubt(pose):
    """Why the identity of a pose was never established by a tool, or None.

    referent_doubt(pose), and also the doubt a candidate inherits: one the caller took out of a
    locate result whose qualifier was not checked or not satisfied, or which a question by
    sight named another candidate than (mark_chosen keeps that reason as
    grounding['unestablished']). Such a candidate is acted on without a refusal, but a release
    of it is not confirmed as the item. A candidate of a plain noun with several instances (no
    qualifier) is the caller's own choice as before and inherits nothing, whether or not a
    question by sight was asked and left open.
    """
    doubt = referent_doubt(pose)
    if doubt is None and pose is not None and not isinstance(pose, str):
        info = _get(pose, "grounding")
        doubt = info.get("unestablished") if isinstance(info, dict) else None
    return doubt or None


def _inherited(robot, pose):
    """The doubt of the locate result a bare candidate was taken from, when that doubt is one the
    caller's pick does not settle: a qualifier that was not checked or not satisfied, or a
    question by sight that named another candidate than this with confidence."""
    if off("candidate_doubt") or isinstance(_get(pose, "grounding"), dict):
        return None
    for seen in reversed(list(getattr(robot, "_seen", {}).values())):
        info = _get(seen, "grounding")
        if not isinstance(info, dict):
            continue
        report = entries(info)
        if not any(found is pose or (usable(found) and usable(pose) and _same_spot(found, pose)) for found in report):
            continue
        choice = info.get("choice") if isinstance(info.get("choice"), dict) else None
        if choice is not None and choice.get("accepted") is True:
            if usable(seen) and _same_spot(seen, pose):
                return None             # the tool's own binding, settled by sight
            return "this is another candidate than the one the question by sight named"
        # a qualifier is there when the report has 'relation'; a plain noun with several instances
        # is the caller's to choose among, and that choice can be confirmed
        if info.get("relation") and info.get("satisfied") is not True:
            return referent_doubt(seen) or (str(info["reason"]) if choice is not None and info.get("reason") else None)
        return None
    return None


# -- robot side: locate with feedback, tracked picks and releases ---------------------------------

_TYPES = {}


def _attach(pose, info):
    """The pose with a visible 'grounding' field."""
    if not dataclasses.is_dataclass(pose):
        pose.grounding = info
        return pose
    cls = type(pose)
    if cls not in _TYPES:
        _TYPES[cls] = dataclasses.make_dataclass(
            cls.__name__, [("grounding", dict, None)], bases=(cls,), frozen=True)
    return _TYPES[cls](**{f.name: getattr(pose, f.name) for f in dataclasses.fields(pose)},
                       grounding=info)


def _remember(self, label, pose):
    self._seen.pop(label, None)
    self._seen[label] = pose
    while len(self._seen) > KEPT:
        self._seen.pop(next(iter(self._seen)))


def _locate(self, text_prompt, camera="cam_head", min_score=.2):
    payload = {}
    base = getattr(type(self), "_readonly", None)
    if base is not None:
        # Keep the tool's own answer: the pose type has no field for the grounding report.
        def tap(tool, kwargs, **options):
            out = base(self, tool, kwargs, **options)
            payload.update(out)
            return out
        self._readonly = tap
    try:
        pose = self._plain_locate(text_prompt, camera, min_score)
    finally:
        self.__dict__.pop("_readonly", None)
    if payload.get("grounding"):
        pose = _attach(pose, payload["grounding"])
    label = clean(text_prompt)
    self._last_query = label
    _note_sightings(self, pose, camera)
    # A re-measurement of the carried item (hidden by the hand) must not replace its source.
    if usable(pose) and _get(pose, "width_m") and (self._carried is None or self._carried["item"] != label):
        _remember(self, label, pose)
    return pose


#: Sightings kept per detector query (camera and place of every instance a locate reported).
SIGHTINGS = 96


def _note_sightings(self, pose, camera):
    """Keep where every instance of a detector query was seen, per camera, for the placement
    check: a look-alike seen before a pick is not the picked item when it is seen again."""
    info = _get(pose, "grounding") or {}
    query = info.get("query")
    if not query or not usable(pose):
        return
    kept = self.__dict__.setdefault("_sightings", {}).setdefault(query, [])
    for found in entries(info) or [pose]:
        if usable(found):
            kept.append((camera, tuple(round(float(v), 4) for v in _xy(found))))
    del kept[:-SIGHTINGS]


def sightings(robot, pose):
    """(camera, xy) of every instance seen so far of the detector query a pose was found with."""
    query = (_get(pose, "grounding") or {}).get("query") or _get(pose, "query")
    return list((getattr(robot, "_sightings", None) or {}).get(query, ())) if query else []


def _area(pose):
    return (_get(pose, "length_m") or 0) * _get(pose, "width_m")


def _under(self, xy, skip=None):
    """The (label, pose) whose footprint holds xy; the smallest if several.

    Among measurements of that same object (same place and top) the caller's
    explicit choice comes first (mark_chosen, note_passed), then a locate
    result whose referent was established, then one that carries doubt (the
    newer first), then the other candidates a report lists: a hand that goes
    to a candidate other than the best one acts on that candidate, and the
    release is tracked from its measurement.
    """
    hits = [(_area(p), (-1, 0), q, p) for q, p in getattr(self, "_chosen", ()) if q != skip and inside(p, xy)]
    for age, (label, pose) in enumerate(reversed(list(self._seen.items()))):
        if label == skip:
            continue
        if inside(pose, xy):
            # of two measurements of one object: the one whose referent was established, then the newer
            hits.append((_area(pose), (0 if referent_doubt(pose) is None else 1, age), label, pose))
        for found in entries(_get(pose, "grounding")):
            if usable(found) and inside(found, xy):
                hits.append((_area(found), (2, age), label, found))
    if not hits:
        return None
    smallest = min(hits, key=lambda h: h[:2])
    # The smallest footprint names the object (an item standing in a container, not the container).
    # Measurements of that same object differ by noise, so its size does not choose among them.
    same = [h for h in hits if h[0] <= OVERSIZE * smallest[0]
            and (_same_spot(h[3], smallest[3]) or _same_spot(smallest[3], h[3]))]
    return min(same, key=lambda h: h[1])[2:]


def _report_sightings(self, label):
    """The sightings of the locate result remembered under a label (a candidate carries no query)."""
    seen = self._seen.get(label)
    return sightings(self, seen) if seen is not None else []


def _label(self, pose, role="item"):
    """The description a pose or candidate was located with."""
    info = _get(pose, "grounding") or {}
    for label, seen in self._seen.items():
        if seen is pose or any(found is pose or (usable(found) and usable(pose) and _same_spot(found, pose))
                               for found in entries(_get(seen, "grounding"))):
            return label
    return clean(_get(pose, "query") or info.get("query") or self._last_query or role)


def _same_spot(a, b):
    return (math.dist(_xy(a), _xy(b)) <= (_get(a, "width_m") or 0)/2
            and abs(_get(a, "top_z") - _get(b, "top_z")) <= .25 * (_get(a, "height_m") or _get(b, "height_m") or 0))


def mark_chosen(robot, pose):
    """Record that the caller chose this pose or candidate itself; returns it marked.

    The returned pose has grounding['chosen']=True, so referent_doubt() is None
    for it, and a grasp at that place is tracked from it rather than from the
    doubtful locate result. For tools that accept an explicitly passed
    candidate (transfer does this itself). The argument is not modified.
    """
    info = dict(_get(pose, "grounding") or {}, chosen=True)
    inherited = _inherited(robot, pose)
    if inherited:
        info["unestablished"] = inherited
    label = _label(robot, pose)
    if isinstance(pose, dict):
        marked = dict(pose, grounding=info)
    elif dataclasses.is_dataclass(pose) and any(f.name == "grounding" for f in dataclasses.fields(pose)):
        marked = dataclasses.replace(pose, grounding=info)
    elif dataclasses.is_dataclass(pose):
        marked = _attach(pose, info)
    else:
        marked = copy.copy(pose)
        marked.grounding = info
    robot._chosen = [c for c in getattr(robot, "_chosen", []) if not _same_spot(c[1], marked)][1 - KEPT:]
    robot._chosen.append((label, marked))
    return marked


def note_passed(robot, pose):
    """Record a remembered locate result the caller passed to a tool itself, unchanged.

    A grasp at that place is then tracked from this pose and not from another
    measurement of the same object (an earlier, doubtful one for instance).
    """
    robot._chosen = [c for c in getattr(robot, "_chosen", []) if not _same_spot(c[1], pose)][1 - KEPT:]
    robot._chosen.append((_label(robot, pose), pose))
    return pose


def doubt_key(pose):
    """Where a pose is, as the key under which its referent doubt was shown to the caller."""
    return tuple(round(float(v), 3) for v in (*_xy(pose), _get(pose, "top_z")))


def doubt_refusal(robot, pose, role="object"):
    """A repeated, unresolved measurement is never an explicit choice."""
    from . import decision
    why = referent_doubt(pose)
    if not why and not decision.waiting(robot):
        return None
    decision.refuse(robot, role)
    return dict(released=False,holding=False,refused="referent",
                candidates=(_get(pose,"grounding") or {}).get("candidates"),
                reason=f"{role} not executed. Choose from the report or refine the description.")


def by_name(pose):
    """What a refusal says where candidates have names."""
    names = _get(pose, "grounding").get("candidates") or ()
    return ("Pass the candidate you choose by its name (pose.grounding['candidates'][name], name one of "
            f"{', '.join(map(repr, names))})")


def _hand(self, kwargs):
    return getattr(self.state(), kwargs.get("arm") or "right")


def _stateful(self, tool, kwargs, build):
    """Bind a CLOSE to the located object under the fingers and an OPEN to where it was let go.

    Nothing is refused here. The record is what the placement check works from,
    whoever commanded the gripper: a helper tool or the caller's own code.
    """
    command = kwargs.get("gripper", 0)
    if not self._tracking or command not in (self.CLOSE, self.OPEN):
        return self._plain_stateful(tool, kwargs, build)
    target = None
    if command == self.CLOSE and tool == "grip" and self._carried is None:
        hand = _hand(self, kwargs)
        tcp = hand.tcp_pos
        target = _under(self, tcp[:2]) if hand.gripper > OPEN_HAND else None
    result = self._plain_stateful(tool, kwargs, build)
    if target and getattr(result, "holding", False):
        label, pose = target
        cx, cy = _xy(pose)
        self._carried = dict(item=label, source=pose, offset=(tcp[0]-cx, tcp[1]-cy),
                             before=sightings(self, pose) or _report_sightings(self, label))
        self._chosen = [c for c in getattr(self, "_chosen", []) if c[1] is not pose]   # it left that place
        # A release of this same object is superseded by picking it up again.
        self._releases[:] = [r for r in self._releases
                             if not (r["item"] == label and inside(pose, r["drop_xy"]))]
    elif command == self.OPEN and self._carried is not None:
        carried, self._carried = self._carried, None
        tcp = _hand(self, kwargs).tcp_pos
        drop = (tcp[0] - carried["offset"][0], tcp[1] - carried["offset"][1])
        under = _under(self, drop, skip=carried["item"])
        self._releases.append(dict(item=carried["item"], source=carried["source"], drop_xy=drop,
                                   before=carried.get("before"),
                                   destination=under and under[0],
                                   destination_pose=under and under[1]))
    return result


def _target(self, what, role):
    """(pose, refusal): a description is located; a pose or candidate dict passes through."""
    pose = self.locate(what) if isinstance(what, str) else what
    info = _get(pose, "grounding") or {}
    if not usable(pose) or not _get(pose, "width_m"):
        return pose, dict(released=False, grounding=info, reason=f"{role}: " + (
            _get(pose, "note") or info.get("reason") or "no 3-D measurement"))
    doubt = referent_doubt(pose)
    if isinstance(what, str) and doubt:
        from . import decision
        decision.refuse(self, role)
        if role == "item":
            scoring.pick(self, pose, refused=True, tool="transfer")
        return pose, dict(released=False, refused="referent", candidates=info.get("candidates"),
                          reason=f"ambiguous {role}: {doubt} Refine the description or pass one candidate.")
    if not isinstance(what, str):
        refusal = doubt_refusal(self, pose, role)
        if refusal:
            if role == "item":
                scoring.pick(self, pose, refused=True, tool="transfer")
            return pose, refusal
        if any(p is pose for p in self._seen.values()):
            return pose, None
        if doubt is None:
            return mark_chosen(self, pose), None      # a candidate the caller picked out
        _remember(self, _label(self, pose, role), pose)
    return pose, None


def transfer(self, item, destination):
    """Locate both, pick the item and release it on the destination.

    Each argument is a description, a pose from locate, or one candidate from
    pose.grounding. An ambiguous description is refused with its candidates.
    Uses the robot's own pick and place_at tools when it has them.
    """
    from .grasp_motion import grasp, place
    from .release_spot import free_spot
    onto, refusal = _target(self, destination, "destination")   # before the hand can hide it
    if refusal is None:
        pose, refusal = _target(self, item, "item")
    if refusal:
        return refusal
    held = self.pick(pose) if hasattr(self, "pick") else grasp(self, pose)
    if not held.get("holding"):
        return dict(released=False, reason=held.get("reason"), grasp=held)
    used = [r["drop_xy"] for r in self._releases if inside(onto, r["drop_xy"])]
    spot = free_spot(onto, _get(pose, "width_m"), used)
    placed = self.place_at(spot, held) if hasattr(self, "place_at") else place(self, spot, held)
    return dict(placed, grasp=held)


def install(robo, language=None):
    """Add the tools to a robot. Every instruction is treated alike: its text is only compared
    with the spatial words of the caller's own descriptions (instruction_check) and shown, whole,
    in the one question that settles a doubt among look-alikes (referent_choice)."""
    from . import decision
    decision.reset(robo)
    robo.candidate = MethodType(decision.candidate, robo)
    robo._seen, robo._releases = {}, []
    robo._instruction = language
    host = getattr(getattr(getattr(robo, "_backend", None), "toolkit", None), "session", None)
    if host is not None and language:
        host.instruction = language
    robo._chosen, robo._refused = [], set()
    robo._carried = robo._last_query = None
    robo._tracking = True
    robo._plain_stateful, robo._plain_locate = robo._stateful, robo.locate
    robo._stateful = MethodType(_stateful, robo)
    robo.locate = MethodType(_locate, robo)
    robo.transfer = MethodType(transfer, robo)
    robo.SUMMARY_KEYS = (*robo.SUMMARY_KEYS, "grounding", "geometry_error")
