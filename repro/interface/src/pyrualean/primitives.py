# Modified for the anonymous study and offline replay. See NOTICE and SOURCES.json.
# SPDX-License-Identifier: Apache-2.0
"""Pick and place on measured geometry, from public observations and commands only.

pick(pose) and place_at(target) take poses that are ALREADY located, so naming
an object and handling it are separate steps: a destination that cannot be
found does not stop a pick. Every choice is made from measurements: the
located footprint and height, the gripper readings, and the free space the
depth camera sees around a point. No object, scene or task is named here.

install(robo) adds robo.pick, robo.place_at, robo.pick_handle and robo.budget
and binds the CLOSE check to a pick handle (see close_refusal).
"""
import math
from contextlib import contextmanager
from types import MethodType

from . import scoring
from .grasp_motion import (FULL_JAW_M, _field, _geometry, _why, close_slack, descent_floor, grasp, measured,
                           place, release, wrist_heading)

VERSION = "primitives-v1"
GUIDE_PRIMITIVES = """
Pick and place primitives. They take poses you have ALREADY located, so find
each thing first and check that it is the one you mean. Query the
instruction's own noun phrase first; add visual words only to separate
returned instances:
  obj = robo.locate("<its noun phrase>"); dst = robo.locate("<the destination>")
  held = robo.pick(obj); print(held)
  if held["holding"]: print(robo.place_at(dst))
If locate reports several unresolved candidates, motion pauses until you see
the report. Choose by the instruction. Pass robo.candidate(group, number)
from the report, or pose.grounding["candidates"][number-1], to the action
in the next cell. Do not pass the unresolved pose again. A refused action
did not run. Check every requested action before declaring success.
robo.pick(pose) chooses the grasp from the measured size: a centre grasp from
above when the object fits between the fingers, a pinch on the rim when it is
wider, the depth from its measured height. When the space above is closed it
comes in level from the freest measured side. approach="top" or "side" forces
one. It returns a dict: holding (True only after a lift with the load still in
the fingers), reason, approach, variant (a repeated pick takes another
grasp), steps_left.
robo.place_at(target) carries what the last pick holds to a located pose (set
down on its top or into its hollow, clear of earlier releases) or to an
[x, y, z] point of a surface, releases and withdraws. It returns released,
withdrawn, reason, steps_left.
holding False after a close is a hard stop: nothing is carried, the hand is
reopened and raised; locate the object again first. wedged True: the load is stuck between the fingers; it was set
down and is not lifted; read reason.
After a blocked move the hand goes back the way it came. A move stopped twice
at the same place is refused the third time from the same starting point: come
from another one. move_error is what the move tool said.
To grasp by hand, call robo.pick_handle(pose) for the object, move over it
with the gripper open, descend into its height and then
robo.set_gripper(arm, robo.CLOSE). A refused CLOSE names the condition that
failed and the height or position that passes. Without a handle, a CLOSE of the open hand
is checked only while the grasp point is over a located object and within
0.20 m of its top; beside it or elsewhere it is not judged. To close there for
another reason (to push with a closed hand, to take something not located),
call robo.pick_handle(False): the next CLOSE is not checked.
robo.budget() returns step, step_limit and steps_left (native actions). Keep
enough of them to check the result and to finish.
"""

#: The fingers open to 77 mm (grasp_motion.FULL_JAW_M); a centre grasp needs clearance for a pad
#: on each side.
USABLE_JAW_M = .071
#: Two measurements within this of each other (or half a width) are of one object.
SAME_PLACE_M = .03
#: Room the hand takes above its grasp point when it points down, and when it is level.
HAND_ABOVE_M = .12
HAND_LEVEL_M = .04
#: A level entry starts this far outside the object (or the release point).
STANDOFF_M = .08
#: The approach height of grasp(): where a vertical retreat ends.
APPROACH_M = .055
#: A destination measured hollow by at least this much is entered: the load is lowered until it is
#: no more than DROP_M above the measured floor of the hollow (or contact), not let go at the rim.
HOLLOW_ENTER_M = .05
#: How far inside a destination's measured footprint a shifted release keeps the load's edge.
SLOT_MARGIN_M = .01
DROP_M = .03
#: The load is carried this far above the highest surface seen along its straight path; a carry
#: is raised by at most CARRY_RAISE_MAX_M over the height it would have had.
CARRY_CLEAR_M = .02
CARRY_RAISE_MAX_M = .15
#: A footprint this many times longer than wide has a heading; a long load is turned to the long
#: axis of a long destination it does not fit across.
LONG = 1.4
#: A hand at least this open that closes is starting a grasp.
OPEN_HAND = .6
#: An open hand that closes over a located footprint, no higher than this above its top (and not
#: under its support), is taken to be grasping that object. Beside it, or higher, it is not judged.
NEAR_ABOVE_M = .20
NEAR_BELOW_M = .02


def _hand(robo, arm):
    state = robo.state()
    return state.arm(arm) if hasattr(state, "arm") else getattr(state, arm)


def _pose_like(value, what):
    if isinstance(value, str):
        raise ValueError(f"{what} takes a pose returned by robo.locate(...), not a name: locate it first")
    return value


def _doubt(pose):
    """grounding.referent_doubt(pose): why the referent was not established, or None."""
    try:
        from . import grounding
        check = getattr(grounding, "referent_doubt", None)
        return (check(pose) or None) if check else None
    except Exception:  # a pose the check cannot read is not refused
        return None


def referent_refusal(robo, pose, role):
    """Require a delivered observation and an explicit action for ambiguous poses."""
    from . import decision
    if not _doubt(pose) and not decision.waiting(robo):
        return None
    decision.refuse(robo, role)
    return f"{role} not executed. Choose a candidate from the report or refine the description."


def _own_choice(robo, pose):
    """A candidate the caller picked out itself, marked so (grounding.mark_chosen); else the pose as is.

    A pose that carries no referent doubt and is not a remembered locate result
    was chosen by the caller: marked, its grasp or release is tracked from it
    and not from the doubtful locate result it was taken from.
    """
    try:
        from . import grounding
        if (isinstance(pose, (str, list, tuple)) or grounding.referent_doubt(pose) is not None
                or not grounding.usable(pose) or not _field(pose, "width_m")):
            return pose
        if any(p is pose for p in getattr(robo, "_seen", {}).values()):
            # a locate result without doubt, passed as it is: the grasp is tracked from it, not
            # from an older measurement of the same object whose referent was left open
            return grounding.note_passed(robo, pose)
        info = _field(pose, "grounding")
        if isinstance(info, dict) and info.get("chosen") is True:
            return pose
        return grounding.mark_chosen(robo, pose)
    except Exception:  # a robot without the tracking layer, or a pose it cannot label
        return pose


def _candidates(pose):
    info = _field(pose, "grounding")
    return (info.get("candidates") if isinstance(info, dict) else None) or []


KEPT_DOUBTS = 12


@contextmanager
def _primitive(robo):
    """The primitive positions the hand itself: the manual CLOSE checks stand aside."""
    saved = getattr(robo, "_in_primitive", False), getattr(robo, "_transferring", None)
    robo._in_primitive = True
    if saved[1] is not None:
        robo._transferring = True
    try:
        yield
    finally:
        robo._in_primitive = saved[0]
        if saved[1] is not None:
            robo._transferring = saved[1]


def budget(robo):
    """Native actions taken, the episode's limit and what is left (None when not reported)."""
    out = dict(step=None, step_limit=None, steps_left=None)
    try:
        reported = robo._readonly(robo.STATE_TOOL, {"step": -1}).get("budget") or {}
    except Exception:  # a host that reports no budget
        reported = {}
    out.update({k: reported[k] for k in out if reported.get(k) is not None})
    return out


def _done(robo, result):
    return dict(result, steps_left=budget(robo)["steps_left"])


def _clearance(robo, xyz, **options):
    """The host's free-space measurement around xyz, or None where there is none."""
    try:
        found = robo._readonly("clearance", dict(xyz=[float(v) for v in xyz], **options))
    except Exception:  # no such tool on this host, or no depth
        return None
    return found if isinstance(found, dict) and "sides" in found else None


def _go(robo, arm, xyz, **options):
    """move_to that reports a refusal by a motion guard as a move not made."""
    try:
        move = robo.move_to(list(xyz), arm=arm, **options)
    except ValueError:
        return False, None
    return bool(move.reached and not move.truncated), move


def _back(robo, arm, move, fallback=None):
    """After a blocked move: return along the reverse of the incoming path."""
    start = getattr(move, "start_xyz", None) or fallback
    if start is not None and not getattr(move, "truncated", False):
        _go(robo, arm, start, path="line")


def _free_sides(free, need, origin, hand_xy):
    """Sides with a free corridor of the needed length, the one nearest the hand first."""
    sides = [s for s in free["sides"] if s["free_m"] >= min(need(s), free.get("reach_m", math.inf))]

    def travel(side):
        ux, uy = side["direction"]
        return math.dist(hand_xy, (origin[0] + ux * need(side), origin[1] + uy * need(side)))

    return sorted(sides, key=travel)


# ---------------------------------------------------------------------------
# pick
# ---------------------------------------------------------------------------


def _empty_close(robo, arm, back_to, result, where):
    """holding False after CLOSE: reopen, go back the way the hand came, carry nothing."""
    hand = _hand(robo, arm)
    opened = release(robo, arm, hand.tcp_pos, set_down=False)
    if not opened["truncated"]:
        _go(robo, arm, back_to, path="line")
    return dict(result, holding=False, reason=(
        f"closed on nothing at z={hand.tcp_pos[2]:.3f} ({where}): holding is False, so nothing is "
        "carried. The hand is open again and withdrawn. Locate the object again before another pick"))


#: Reasons of a grasp that closed and did not keep the object: another grasp is due next time.
LOST = ("empty or interrupted close", "slipped on lift", "slipping on lift", "edge pinch")


def _variants(pose):
    """The grasps from above this measurement allows, best first: (name, grasp options).

    A footprint that fits the usable span is enclosed across its short side,
    then (if the long side fits too) across the long one. One that only passes
    the full opening is pinched at the rim or enclosed with no pad clearance,
    the pinch first unless its measured hollow is too shallow to pinch. A wider
    one is pinched at the near rim, then at another place of the rim.
    """
    width = _field(pose, "width_m")
    length = _field(pose, "length_m") or width
    if width <= USABLE_JAW_M:
        turned = [("centre-turned", dict(rim=False, turn_deg=90.))] if length <= USABLE_JAW_M else []
        return [("centre", dict(rim=False)), *turned]
    pinch, other = ("rim", dict(rim=True)), ("rim-other", dict(rim=True, other=True))
    if width > FULL_JAW_M:
        return [pinch, other]
    top, center_z = _field(pose, "top_z"), _field(pose, "center_xyz")[2]
    height = _field(pose, "height_m") or 2 * (top - center_z)
    hollow = measured(pose, "hollow_m")
    wide = ("centre-wide", dict(rim=False))
    solid = hollow is not None and hollow < min(.015, .30 * height)
    return [wide, pinch, other] if solid else [pinch, wide, other]


def _same_object(pose, memo):
    """Whether pose is the object a remembered attempt was made on: it moved less than its size."""
    width = _field(pose, "width_m")
    size = max(width, _field(pose, "length_m") or width)
    return (math.dist(_field(pose, "center_xyz")[:2], memo["xy"]) <= max(size, memo["size"])
            and min(size, memo["size"]) >= .5 * max(size, memo["size"]))


def _failed_grasps(robo, pose):
    """Names of the grasps that closed on this object and lost it (kept between picks)."""
    memo = getattr(robo, "_grasp_memo", None)
    return list(memo["failed"]) if memo and _same_object(pose, memo) else []


def _note_grasp(robo, pose, name, lost, holding):
    """Remember a grasp that lost the object. A hold forgets it; a way in that was closed changes nothing."""
    failed = [n for n in _failed_grasps(robo, pose) if n != name]
    if holding:
        if getattr(robo, "_grasp_memo", None) and _same_object(pose, robo._grasp_memo):
            robo._grasp_memo = None
    elif lost:
        width = _field(pose, "width_m")
        robo._grasp_memo = dict(xy=tuple(_field(pose, "center_xyz")[:2]),
                                size=max(width, _field(pose, "length_m") or width), failed=failed + [name])


def _other_side(robo, pose, arm):
    """A place of the rim other than the one nearest the hand (where the first pinch goes):
    a quarter turn on from it on a round footprint, the opposite wall of a long one."""
    x, y = _field(pose, "center_xyz")[:2]
    width = _field(pose, "width_m")
    hand = _hand(robo, arm)
    vx, vy = hand.tcp_pos[0] - x, hand.tcp_pos[1] - y
    if (_field(pose, "length_m") or width) <= 1.12 * width:
        return 90. * round(math.degrees(math.atan2(vy, vx)) / 90) + 90.
    yaw = _field(pose, "grasp_yaw") or 0.
    axis = math.radians(yaw)
    return (yaw if vx * math.cos(axis) + vy * math.sin(axis) >= 0 else yaw + 180.) + 180.


NEXT = ". Nothing is carried and the hand is open. Locate the object again; the next pick of it takes another grasp"


def _one_grasp(robo, pose, arm, geometry, options):
    """One grasp from above and its recovery: the hand ends open and clear unless it holds.

    Returns (result, lost): lost when the fingers closed and did not keep the object.
    """
    x, y, _, top = geometry
    options = dict(options)
    if options.pop("other", False):
        options["side_deg"] = _other_side(robo, pose, arm)
    held = grasp(robo, pose, arm=arm, jaw_span=USABLE_JAW_M, contact=True, **options)
    held["approach"] = "top"
    if held["holding"] or robo.state().truncated:
        return held, False
    reason = held["reason"]
    dx, dy = held.get("offset_xy", (0., 0.))
    above = [x + dx, y + dy, top + APPROACH_M]
    if reason == "empty or interrupted close":
        return _empty_close(robo, arm, above, held, "rim pinch" if held.get("rim") else "centre grasp"), True
    if reason == "edge pinch":
        at = tuple(_hand(robo, arm).tcp_pos)
        if not release(robo, arm, at, set_down=False)["truncated"]:
            _go(robo, arm, above, path="line")
        return dict(held, reason=(
            f"edge pinch at z={at[2]:.3f}, the lowest height the arm may take here: the fingers "
            f"closed to {held['grip_width_m']:.3f} m on a side measured {_field(pose, 'width_m'):.3f} m, so "
            "they have its edge, not the object" + NEXT)), True
    if reason == "slipped on lift":
        release(robo, arm, _hand(robo, arm).tcp_pos, set_down=False)
        return dict(held, reason="lost on the lift: the fingers closed fully while rising" + NEXT), True
    if reason == "slipping on lift":
        # still between the fingers: lower it to where it was taken before letting go
        now = _hand(robo, arm).tcp_pos
        low = top - (_field(pose, "height_m") or 2 * (top - geometry[2]))
        _go(robo, arm, [now[0], now[1], low + held["height"] + .005], path="line")
        if not release(robo, arm, _hand(robo, arm).tcp_pos, set_down=False)["truncated"]:
            _go(robo, arm, above, path="line")
        return dict(held, reason=(
            f"slipping on the lift: the opening fell from {held['close_opening']:.2f} to "
            f"{held['lift_opening']:.2f} while rising, so the load was set down again" + NEXT)), True
    if reason == "descent":
        _go(robo, arm, above, path="line")  # the descent was vertical: its reverse is straight up
        held["blocked"] = True
    return held, False


def _top_pick(robo, pose, arm, geometry):
    """Grasp from above with the first grasp that has not already lost this object.

    A descent stopped by contact is tried once more with the next grasp (the
    fingers turned, or another place of the rim) before the caller goes to the
    side. A grasp that closed and lost the object is remembered: the next pick
    of the same object starts with another one.
    """
    variants = _variants(pose)
    failed = _failed_grasps(robo, pose)
    order = [v for v in variants if v[0] not in failed] or variants   # every one lost it: start over
    for name, options in order[:2]:
        held, lost = _one_grasp(robo, pose, arm, geometry, options)
        held.setdefault("variant", name)
        _note_grasp(robo, pose, name, lost, held["holding"])
        if held["holding"] or not held.get("blocked") or robo.state().truncated:
            break
    return held


def _side_pick(robo, pose, arm, geometry):
    x, y, center_z, top = geometry
    width = _field(pose, "width_m")
    length = _field(pose, "length_m") or width
    height = _field(pose, "height_m") or 2 * (top - center_z)
    result = dict(arm=arm, holding=False, reason=None, approach="side", rim=False, offset_xy=[0., 0.])
    # The level fingers need the support under them and the object's top over them.
    z = max(center_z, top - height + .02)
    if z > top - .008:
        return dict(result, reason="too low for a level grasp from the side")
    axis = math.radians(_field(pose, "long_axis_deg") or 0.)

    def spans(side):
        """(what the fingers must span, the object's depth) for an entry from this side."""
        ux, uy = side["direction"]
        along = abs(ux * math.cos(axis) + uy * math.sin(axis))
        return along * width + (1 - along) * length, along * length + (1 - along) * width

    free = _clearance(robo, [x, y, z], below_m=min(.02, z - (top - height) - .005), skip_m=length / 2 + .01)
    if free is None:
        return dict(result, reason="no free-space measurement for a side approach")
    hand = _hand(robo, arm)
    sides = [s for s in _free_sides(free, lambda s: spans(s)[1] / 2 + STANDOFF_M, (x, y), hand.tcp_pos[:2])
             if spans(s)[0] <= USABLE_JAW_M]
    if not sides:
        return dict(result, reason="no free side from which the object fits between the fingers")
    side = sides[0]
    ux, uy = side["direction"]
    out = spans(side)[1] / 2 + STANDOFF_M
    for pitch in (0., 30.):  # level, else tilted down into the opening
        c, s = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
        before = [x + ux * out * c, y + uy * out * c, z + out * s]
        ok, move = _go(robo, arm, before, pitch=pitch, yaw=side["entry_yaw"], gripper=robo.OPEN)
        if ok:
            break
        if move is not None and (move.truncated or move.blocked):
            _back(robo, arm, move)
            return dict(result, reason="blocked on the way to the side approach", **_why(move))
    else:
        return dict(result, reason="side approach out of reach", **_why(move))
    result.update(pitch=pitch, yaw=side["entry_yaw"], entry=[-ux, -uy], height=z - (top - height))
    ok, move = _go(robo, arm, [x, y, z], path="line")
    if not ok:
        _back(robo, arm, move, before)
        return dict(result, blocked=True, reason="side entry blocked", **_why(move))
    closed = robo.set_gripper(arm, robo.CLOSE)
    result.update(close_holding=closed.holding, close_opening=closed.opening)
    if closed.truncated:
        return dict(result, reason="budget")
    if not closed.holding:
        return _empty_close(robo, arm, before, result, "side grasp")
    # Leave by the reverse of the way in, just clear of the support.
    ok, move = _go(robo, arm, [before[0], before[1], before[2] + .01], path="line")
    opening = _hand(robo, arm).gripper
    result.update(lift_opening=opening)
    if opening <= .01:
        release(robo, arm, _hand(robo, arm).tcp_pos, set_down=False)
        return dict(result, reason="lost on the way out: nothing is carried and the hand is open")
    if not ok:
        return dict(result, reason="withdrawal with the object was stopped")
    return dict(result, holding=True)


def pick(robo, pose, *, arm="right", approach=None):
    """Grasp an already-located object and lift it clear.

    pose is a robo.locate result (or a dict of its fields). The grasp follows
    the measurement: a centre grasp from above when the width fits the usable
    jaw span, a pinch on the rim when it is wider, the depth from the height.
    When the depth image shows the space above closed, or the descent is
    stopped, the hand comes in level from the freest measured side instead.
    approach="top" or "side" forces one. Returns a dict with holding, reason,
    approach and steps_left; pass it to place_at (robo.place_at uses the last).
    """
    if approach not in (None, "top", "side"):
        raise ValueError("approach must be None, 'top' or 'side'")
    pose = _pose_like(pose, "pick")
    result = dict(arm=arm, holding=False, reason=None, approach=None)
    geometry = _geometry(pose)
    width = _field(pose, "width_m")
    if geometry is None or width is None or not math.isfinite(width) or width <= 0:
        return _done(robo, dict(result, reason="missing geometry: pick needs a located pose with "
                                               "center_xyz, top_z and width_m"))
    x, y, _, top = geometry
    doubt = referent_refusal(robo, pose, "pick")
    noted = scoring.pick(robo, pose, refused=bool(doubt))       # evaluation only: nothing of it comes back
    if doubt:
        return _done(robo, dict(result, reason=doubt, refused="referent", candidates=_candidates(pose)))
    pose = _own_choice(robo, pose)
    with _primitive(robo):
        order = [approach] if approach else ["top", "side"]
        if approach is None:
            free = _clearance(robo, [x, y, top])
            if free is not None and free["above_m"] is not None and free["above_m"] < HAND_ABOVE_M:
                order = ["side"]  # something is seen where the hand would come down
        tried = []
        for way in order:
            held = (_top_pick if way == "top" else _side_pick)(robo, pose, arm, geometry)
            tried.append(f"{way}: {held['reason']}")
            # Only a way in that was closed, never a failed grasp, is a reason to try another.
            if held["holding"] or not (held.get("blocked") or held["reason"] == "approach"):
                break
            if robo.state().truncated:
                break
        if not held["holding"] and len(tried) > 1:
            held["reason"] = "; ".join(tried)
    scoring.held(noted, held["holding"])
    if held["holding"]:
        length = _field(pose, "length_m") or width
        held["size_m"] = max(width, length, _field(pose, "height_m") or 0.)
        # what a release reads of the load: its footprint, its heading and the wrist's at the grasp
        held.update(width_m=min(width, length), length_m=max(width, length),
                    axis_deg=_field(pose, "long_axis_deg"), hand_yaw=wrist_heading(_hand(robo, arm)))
        robo._pick_handle = None
    robo._held = held if held["holding"] else None
    return _done(robo, held)


# ---------------------------------------------------------------------------
# place
# ---------------------------------------------------------------------------


def _side_place(robo, tcp, held, free):
    arm = held["arm"]
    result = dict(released=False, withdrawn=False, reason=None, approach="side")
    level = held.get("approach") == "side"
    room = free["above_m"]
    needed = HAND_LEVEL_M if level else HAND_ABOVE_M
    if room is not None and room < needed:
        fits = (held.get("width_m") or 0.) <= USABLE_JAW_M      # what a pick from the side requires
        advice = ("pick the object from the side to bring it in level" if fits else
                  "the object is too wide for a grasp from the side, so release it at a point of the "
                  "destination with nothing above it (pass that [x, y, z])")
        return dict(result, reason=f"only {room:.2f} m of room above the release point, the hand needs "
                                   f"{needed:.2f}: {advice}"
                    if not level else f"only {room:.2f} m of room above the release point")
    hand = _hand(robo, arm)
    if hand.gripper <= .01:
        return dict(result, reason="grasp lost")
    sides = _free_sides(free, lambda s: STANDOFF_M, tcp, hand.tcp_pos[:2])
    if not sides:
        return dict(result, reason="no free side to bring the object in from")
    side = sides[0]
    ux, uy = side["direction"]
    before = [tcp[0] + ux * STANDOFF_M, tcp[1] + uy * STANDOFF_M, tcp[2]]
    # A level grasp turns with the entry; a grasp from above keeps the wrist as it is.
    turn = dict(pitch=held.get("pitch", 0.), yaw=side["entry_yaw"]) if level else {}
    high = max(hand.tcp_pos[2], tcp[2])
    for stage, goal, options in (("clearance", [*hand.tcp_pos[:2], high], dict(path="line")),
                                 ("transfer", [before[0], before[1], high], turn),
                                 ("lowering beside the destination", before, dict(path="line")),
                                 ("entry", tcp, dict(path="line"))):
        if math.dist(goal, _hand(robo, arm).tcp_pos) < .005:
            continue
        ok, move = _go(robo, arm, goal, **options)
        if _hand(robo, arm).gripper <= .01:
            return dict(result, reason="slipped during " + stage)
        if not ok:
            _back(robo, arm, move)
            return dict(result, blocked=True, reason=stage + " blocked", **_why(move))
    opened = release(robo, arm, tcp)
    result.update(wedged=opened["wedged"], openings=opened["openings"])
    if not opened["released"]:
        return dict(result, reason="budget" if opened["truncated"] else "wedged")
    if opened["truncated"]:
        return dict(result, released=True, reason="budget")
    ok, _ = _go(robo, arm, before, path="line")  # out by the reverse of the way in
    return dict(result, released=True, withdrawn=ok, reason=None if ok else "withdrawal")


WEDGED = ("the fingers did not open fully: the load is wedged between them. It was set down on the "
          "support and is not lifted. Open again or free the fingers before moving away")


def place_at(robo, target, held=None, *, approach=None):
    """Carry the held object to a located target, release it and withdraw.

    target is a robo.locate result (the object is set down on its top) or an
    [x, y, z] point of a surface. held is the dict pick returned (default: the
    last pick). The hand comes down vertically when the depth image shows the
    space above the release point free, else level from the freest measured
    side; approach="top" or "side" forces one. Returns a dict with released,
    withdrawn, reason and steps_left. A release is not proof of the task.
    """
    if approach not in (None, "top", "side"):
        raise ValueError("approach must be None, 'top' or 'side'")
    target = target0 = _pose_like(target, "place_at")
    held = held if held is not None else getattr(robo, "_held", None)
    result = dict(released=False, withdrawn=False, reason=None, approach=None)
    if not held or not held.get("holding"):
        return _done(robo, dict(result, reason="nothing is held: robo.pick must return holding True first"))
    if isinstance(target, (list, tuple)):
        if len(target) != 3:
            raise ValueError("a target point is [x, y, z]")
        target = dict(center_xyz=[float(v) for v in target], top_z=float(target[2]))
    geometry = _geometry(target)
    if geometry is None:
        return _done(robo, dict(result, reason="missing destination geometry: the object is still held; "
                                               "locate the destination and call place_at again"))
    x, y, _, top = geometry
    doubt = referent_refusal(robo, target, "place_at")
    if doubt:
        return _done(robo, dict(result, reason=doubt + ". The object is still held", refused="referent",
                                candidates=_candidates(target)))
    target = _own_choice(robo, target)
    arm = held["arm"]
    dx, dy = held["offset_xy"]
    level = held.get("approach") == "side"
    notes = {}
    with _primitive(robo):
        hand = _hand(robo, arm)
        ignore = dict(ignore_xyz=list(hand.tcp_pos), ignore_m=held.get("size_m", .08) + .03)
        need = (HAND_LEVEL_M if level else HAND_ABOVE_M) + .05

        def column(xy):
            return _clearance(robo, [xy[0] + dx, xy[1] + dy, top + held["height"] + .002],
                              below_m=max(0., held["height"] - .005), **ignore)

        def closed(found):
            return found is not None and found["above_m"] is not None and found["above_m"] < need

        spot = _slot(robo, target, held, (x, y))
        free = column(spot)
        if spot != (x, y) and closed(free) and not closed(column((x, y))):
            spot, free = (x, y), column((x, y))    # the slot beside the occupant is the closed one
        if closed(free) and approach is None:
            # something is over the release point: another point of the same footprint with nothing
            # over it is used instead, before the way in from the side is tried
            for other in ([] if _walled(target) else _slots(target, held, (x, y))):
                again = column(other) if other != spot else None
                if again is not None and not closed(again):
                    spot, free = other, again
                    break
        if spot != (x, y):
            notes["shifted_xy"] = [round(spot[0], 4), round(spot[1], 4)]
            target = dict(center_xyz=[spot[0], spot[1], _geometry(target)[2]], top_z=top,
                          **({"grounding": _field(target, "grounding")} if _field(target, "grounding") else {}))
            x, y = spot
        tcp = [x + dx, y + dy, top + held["height"] + .002]
        order = [approach] if approach else ["top", "side"]
        if approach is None and closed(free):
            order = ["side"]
        for way in order:
            if way == "top":
                options = _release_options(robo, target0, held, tcp, hand, ignore)
                notes.update(options.pop("notes"))
                placed = dict(place(robo, target, held, recover=True, **options), approach="top")
                if placed["reason"] == "placement descent" and not robo.state().truncated:
                    # stopped well above the destination: back up the vertical line it came down
                    now = _hand(robo, arm).tcp_pos
                    _go(robo, arm, [now[0], now[1], max(now[2], tcp[2] + .04)], path="line")
                    placed["blocked"] = True
            elif free is None:
                placed = dict(result, approach="side", reason="no free-space measurement for a side approach")
            else:
                placed = _side_place(robo, tcp, held, free)
            if placed["released"] or not placed.get("blocked") or robo.state().truncated:
                break
    if placed["reason"] == "wedged":
        placed["reason"] = WEDGED
    if placed["released"]:
        robo._held = None
    return _done(robo, dict(placed, **notes))


def _off(name):
    try:
        from .grounding import off
        return off(name)
    except Exception:  # the switch is read from the environment only
        return False


def _footprint(target):
    """(width, length, axis in radians) of a located destination, or None for a bare point."""
    width = _field(target, "width_m") if not isinstance(target, (list, tuple)) else None
    if not width or not math.isfinite(width):
        return None
    return width, _field(target, "length_m") or width, math.radians(_field(target, "long_axis_deg") or 0.)


def _extent(held):
    """The load's longer horizontal side: how much room it needs whichever way it is turned."""
    sides = [v for v in (held.get("length_m"), held.get("width_m")) if v]
    return max(sides) if sides else held.get("size_m") or 0.


def _slots(target, held, centre):
    """Release points on a located destination's footprint, nearest its centre first: the centre,
    then half-way and all the way to where the load, whichever way it is turned, still lies
    SLOT_MARGIN_M inside the footprint, along both axes of the footprint. Only the centre for a
    bare point, and for a load that leaves no such room."""
    shape = _footprint(target)
    if shape is None or _off("slot"):
        return [tuple(centre)]
    width, length, a = shape
    item = _extent(held)
    reach = [max(0., side / 2 - item / 2 - SLOT_MARGIN_M) for side in (length, width)]
    out = [tuple(centre)]
    for t in (.5, 1.):
        for sign in (1, -1):
            for u, v in ((sign * t * reach[0], 0.), (0., sign * t * reach[1])):
                if u or v:
                    out.append((centre[0] + u * math.cos(a) - v * math.sin(a),
                                centre[1] + u * math.sin(a) + v * math.cos(a)))
    return out


def _walled(target):
    """Whether a destination was measured hollow: its footprint is then the outside of its walls,
    and what is released over its middle stays inside it."""
    hollow = None if isinstance(target, (list, tuple)) else measured(target, "hollow_m")
    return isinstance(hollow, (int, float)) and hollow >= HOLLOW_ENTER_M


def _slot(robo, target, held, centre):
    """Where on a located destination the load goes: its centre, or, when earlier releases landed
    on that footprint, the nearest point of it that is the load's longer side clear of every one
    of them and keeps the load inside the footprint. The centre when there is no such point (a
    release is never moved toward an edge for want of room), and for a hollow destination."""
    shape = _footprint(target)
    releases = getattr(robo, "_releases", None) or ()
    if shape is None or not releases or _off("slot") or _walled(target):
        return tuple(centre)
    try:
        from .grounding import inside
        used = [tuple(r["drop_xy"]) for r in releases if r.get("drop_xy") and inside(target, r["drop_xy"])]
    except Exception:  # a robot without the tracking layer
        used = []
    if not used:
        return tuple(centre)
    item = _extent(held)
    clear = [p for p in _slots(target, held, centre) if min(math.dist(p, q) for q in used) >= item]
    return clear[0] if clear else tuple(centre)


def _aligned_yaw(target, held, hand):
    """The wrist heading that lays a long load along a long destination it does not fit across,
    or None. Only for a load enclosed from above at its centre (the wrist turns about it)."""
    shape = _footprint(target)
    heading = wrist_heading(hand)   # the jaw line: a hand that points down reads no steady yaw
    if (shape is None or _off("heading") or held.get("approach") != "top" or held.get("rim")
            or held.get("axis_deg") is None or held.get("hand_yaw") is None or heading is None):
        return None
    width, length, axis = shape
    short, long_ = min(width, length), max(width, length)
    item_long, item_short = held.get("length_m") or 0., held.get("width_m") or 0.
    if not (long_ >= LONG * short and item_long >= LONG * item_short and item_long > short >= item_short):
        return None
    now = held["axis_deg"] + (heading - held["hand_yaw"])           # the load's heading as it hangs
    turn = (math.degrees(axis) - now + 90.) % 180. - 90.           # a long thing has no front: the nearer way
    return None if abs(turn) < 10. else heading + turn


def _release_options(robo, target, held, tcp, hand, ignore):
    """Keyword arguments for grasp_motion.place that depend on what the depth image shows:
    carry_z (over the highest surface on the straight path), yaw (a long load along a long
    destination), lower_m (into a destination measured hollow). 'notes' says which were used."""
    out, notes = {}, {}
    if not _off("carry"):
        try:
            seen = robo._readonly("corridor_top", dict(start_xyz=[float(v) for v in hand.tcp_pos],
                                                      end_xyz=[float(v) for v in tcp], **ignore))
        except Exception:  # no such tool on this host, or no depth
            seen = None
        top = seen.get("top_z") if isinstance(seen, dict) else None
        if top is not None:
            carry = top + held["height"] + CARRY_CLEAR_M
            usual = max(hand.tcp_pos[2], tcp[2] + .04)
            if carry > usual + 1e-6:
                out["carry_z"] = min(carry, usual + CARRY_RAISE_MAX_M)   # place() reports the height taken
    yaw = _aligned_yaw(target, held, hand)
    if yaw is not None:
        out["yaw"] = yaw
        notes["aligned_yaw"] = round(yaw, 1)
    hollow = None if isinstance(target, (list, tuple)) or _off("release") else measured(target, "hollow_m")
    if isinstance(hollow, (int, float)) and hollow >= HOLLOW_ENTER_M:
        out["lower_m"] = hollow - DROP_M
        notes["lowered_into_m"] = round(out["lower_m"], 4)
    return dict(out, notes=notes)


# ---------------------------------------------------------------------------
# the CLOSE check, bound to a pick handle
# ---------------------------------------------------------------------------


def _outside(pose, xy):
    """How far xy lies outside the pose's footprint (with the pads' margin), 0 inside."""
    cx, cy = _field(pose, "center_xyz")[:2]
    width = _field(pose, "width_m")
    length = _field(pose, "length_m") or width
    axis = math.radians(_field(pose, "long_axis_deg") or 0.)
    px, py = xy[0] - cx, xy[1] - cy
    along = abs(px * math.cos(axis) + py * math.sin(axis)) - (length * .55 + .009)
    across = abs(py * math.cos(axis) - px * math.sin(axis)) - (width * .55 + .009)
    return math.hypot(max(along, 0.), max(across, 0.))


def _measured(pose):
    width = _field(pose, "width_m") if pose is not None else None
    return _geometry(pose) is not None and width is not None and math.isfinite(width) and width > 0


def _band(pose):
    """(support z, top z, the tolerance above the top) of a located pose."""
    _, _, center_z, top = _geometry(pose)
    height = _field(pose, "height_m") or 2 * (top - center_z)
    return top - height, top, close_slack(height)


def _approached(robo, xyz):
    """The located object the open hand is at, or None.

    Only a footprint that holds the grasp point counts, and only from just
    under its support to NEAR_ABOVE_M over its top. Of several (an item on or
    in another located thing) the one whose height holds the grasp point, then
    the smallest footprint: never the order in which they were located.
    """
    x, y, z = xyz
    over = []
    for pose in getattr(robo, "_located", ()):
        if _outside(pose, (x, y)) > 0:
            continue
        low, top, slack = _band(pose)
        if low - NEAR_BELOW_M <= z <= top + NEAR_ABOVE_M:
            area = _field(pose, "width_m") * (_field(pose, "length_m") or _field(pose, "width_m"))
            over.append((not low - .005 <= z <= top + slack, area, len(over), pose))
    return min(over)[3] if over else None


BYPASS = ". If this close is not a grasp of it, call robo.pick_handle(False) first"


def _grasp_height(robo, arm, xyz, low, top, slack):
    """The height to close at, as a sentence: the centre-grasp depth, or the lowest one admitted."""
    plan = top - min(.035, .48 * (top - low))
    floor = descent_floor(robo, arm, [xyz[0], xyz[1], plan], top + slack, start=list(xyz), path="auto")
    if floor is None or floor["admitted_z"] is None or floor["admitted_z"] <= plan + 1e-6:
        if floor is not None and floor["admitted_z"] is None:
            return (f"the arm cannot take any height down to there with this orientation "
                    f"({floor.get('ik_error') or 'refused'}): come at another pitch or from the side")
        return f"z={plan:.3f} holds it at a centre grasp"
    return (f"z={floor['admitted_z']:.3f} is the lowest height the arm may take here (z={plan:.3f} "
            "would be refused): close there")


def close_refusal(robo, arm="right"):
    """Why closing the open hand now would not grasp the pick handle, or None.

    The handle is the pose named with robo.pick_handle(pose), else the located
    object the hand is over (_approached). Locating anything else changes
    neither. Readiness is geometry only: the open hand's grasp point inside the
    handle's footprint and within its height, with a tolerance that grows with
    the height. How the hand got there (a stopped descent, a small move up)
    does not matter. A close beside or away from every located object is not a
    grasp and is not judged; nor is the close after robo.pick_handle(False).
    """
    hand = _hand(robo, arm)
    named = getattr(robo, "_pick_handle", None)
    if hand.gripper <= OPEN_HAND or named is False:
        return None
    x, y, z = hand.tcp_pos
    handle = named or _approached(robo, (x, y, z))
    if handle is None:
        return None
    cx, cy = _geometry(handle)[:2]
    low, top, slack = _band(handle)
    gap = _outside(handle, (x, y))
    if gap > 0:
        return (f"CLOSE refused: the grasp point is {gap:.3f} m outside the footprint of the pick handle "
                f"(centre x={cx:.3f}, y={cy:.3f}). Move over it with the gripper open, then descend" + BYPASS)
    if z > top + slack:
        return (f"CLOSE refused: the grasp point is at z={z:.3f}, {z - top:.3f} m above the top of the pick "
                f"handle (top_z={top:.3f}). Descend to z <= {top + slack:.3f} before closing; "
                + _grasp_height(robo, arm, (x, y, z), low, top, slack) + BYPASS)
    if z < low - .005:
        return (f"CLOSE refused: the grasp point is at z={z:.3f}, below the pick handle's support "
                f"(z={low:.3f}). Measure the object again" + BYPASS)
    return None


def pick_handle(robo, pose=None):
    """Name the located pose the next manual CLOSE is for.

    None clears it (the check then goes by the located object the hand is
    over); False says the next CLOSE is not a grasp of a located object and is
    not to be checked.
    """
    if pose is False:
        robo._pick_handle = False
        return None
    if pose is not None and not _measured(_pose_like(pose, "pick_handle")):
        raise ValueError("a pick handle needs a located pose with center_xyz, top_z and width_m")
    robo._pick_handle = pose
    return pose


def _remember(robo, pose):
    """Keep a clean measurement of each located object for the CLOSE check.

    A new measurement of an object replaces the old one unless the hand is over
    it: a view the hand hides or touches does not become the reference. The
    same object is one at the same place with the same top: an item resting on
    or in another located thing and its support are kept side by side.
    """
    if not _measured(pose):
        return
    xy, (low, top, _) = _field(pose, "center_xyz")[:2], _band(pose)
    hand = _hand(robo, "right")
    hidden = _outside(pose, hand.tcp_pos[:2]) <= .05 and hand.tcp_pos[2] < top + .15

    def same(p):
        other_low, other_top, _ = _band(p)
        if math.dist(xy, _field(p, "center_xyz")[:2]) > max(.03, _field(p, "width_m") / 2):
            return False
        # under the hand the top is not to be trusted: the place alone decides
        return hidden or abs(top - other_top) <= max(.01, .25 * max(top - low, other_top - other_low))

    same = [p for p in robo._located if same(p)]
    if same and hidden:
        return
    robo._located = [p for p in robo._located if not any(p is q for q in same)][-11:] + [pose]


def _locate(self, *args, **kwargs):
    pose = self._primitives_locate(*args, **kwargs)
    _remember(self, pose)
    return pose


def _stateful(self, tool, kwargs, build):
    from . import decision
    decision.guard(self)
    closing = kwargs.get("gripper", 0) == self.CLOSE
    arm = kwargs.get("arm", "right")
    judged = closing and not self._in_primitive and not getattr(self, "_transferring", False)
    if judged and self._pick_handle is False:
        # robo.pick_handle(False): this one close is not a grasp of a located object
        judged, self._pick_handle = False, None
    if judged:
        why = close_refusal(self, arm)
        if why is None and tool != "grip" and _hand(self, arm).gripper > OPEN_HAND and (
                self._pick_handle or _approached(self, _hand(self, arm).tcp_pos)):
            why = ("CLOSE refused: close on the pick handle with robo.set_gripper at the grasp height, "
                   "not during a move" + BYPASS)
        if why:
            raise ValueError(why)
    grasped = _approached(self, _hand(self, arm).tcp_pos) if judged and tool == "grip" else None
    result = self._primitives_stateful(tool, kwargs, build)
    if judged and tool == "grip" and getattr(result, "holding", False):
        # The grasped object moves with the hand: its measurement and the handle are spent.
        self._located = [p for p in self._located if p is not grasped and p is not self._pick_handle]
        self._pick_handle = None
    return result


def install(robo):
    """Register robo.pick, robo.place_at, robo.pick_handle and robo.budget.

    Call it after the other tool layers. The CLOSE check bound to a pick
    handle replaces the one bound to the most recent locate (grounding.py).
    """
    robo._located = []
    robo._pick_handle = None
    robo._held = None
    robo._doubted = []
    robo._grasp_memo = None
    robo._in_primitive = False
    if hasattr(robo, "_guard_pick"):
        robo._guard_pick = False
    robo._primitives_stateful = robo._stateful
    robo._stateful = MethodType(_stateful, robo)
    robo._primitives_locate = robo.locate
    robo.locate = MethodType(_locate, robo)
    robo.pick = MethodType(pick, robo)
    robo.place_at = MethodType(place_at, robo)
    robo.pick_handle = MethodType(pick_handle, robo)
    robo.budget = MethodType(budget, robo)
    robo.SUMMARY_KEYS = (*robo.SUMMARY_KEYS, "steps_left")
    return robo
