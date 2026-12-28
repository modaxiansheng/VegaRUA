# Modified for the anonymous study and offline replay. See NOTICE and SOURCES.json.
# SPDX-License-Identifier: Apache-2.0
"""Top-down pick and placement using only public PyRUA observations and commands.

Locations are robo.locate results or dictionaries using those fields, in metres.
Use a destination measured before picking if the hand may occlude it. Neither
the gripper reading nor a successful release proves the task was solved.
"""
import math

#: An OPEN reading at or above this has let go; one that stops below it is held by something.
RELEASED = .8
#: The widest thing the open fingers pass over (the embodiment's full opening).
FULL_JAW_M = .077
#: Heights tried between a refused grasp height and the highest one that still holds the object.
PROBES = 8
#: After a straight transfer line the arm cannot follow: how far the load is raised before a swing.
RETRACT_M = .068


def _field(loc, key, default=None):
    return loc.get(key, default) if isinstance(loc, dict) else getattr(loc, key, default)


def _geometry(loc):
    center = _field(loc, "center_xyz")
    top = _field(loc, "top_z")
    if not _field(loc, "found", True) or center is None or top is None:
        return None
    if len(center) != 3 or not all(math.isfinite(v) for v in (*center, top)):
        return None
    return (*center, top)


def _stop_z(move):
    """Where a move that was stopped by contact came to rest, else None."""
    stop = getattr(move, "final_xyz", None)
    return stop[2] if getattr(move, "blocked", False) and stop is not None else None


def _why(move):
    """What the move tool itself said about a move that did not arrive, as a result field."""
    text = getattr(move, "ik_error", None) or getattr(move, "blocked", None)
    return dict(move_error=text) if isinstance(text, str) and text else {}


def wrist_heading(hand):
    """The heading of the line the fingers close along, as the yaw of a hand that points straight
    down with roll 0 (degrees), or None when the state gives no angles.

    A hand that points almost straight down reads an arbitrary yaw (yaw and roll then turn about
    the same axis, and only within a degree of vertical is their difference reported as yaw):
    the jaw line itself, from all three angles (Rz(90 + yaw) Ry(pitch) Rx(roll) applied to +y),
    has no such jump. For a hand exactly down, or level with roll 0, it is the yaw.
    """
    yaw, pitch, roll = (getattr(hand, k, None) for k in ("yaw", "pitch", "roll"))
    if not isinstance(yaw, (int, float)) or not math.isfinite(yaw):
        return None
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (pitch, roll)):
        return float(yaw)
    a, p, r = math.radians(90. + yaw), math.radians(pitch), math.radians(roll)
    jx = math.cos(a) * math.sin(p) * math.sin(r) - math.sin(a) * math.cos(r)
    jy = math.sin(a) * math.sin(p) * math.sin(r) + math.cos(a) * math.cos(r)
    if math.hypot(jx, jy) < 1e-6:
        return float(yaw)
    return math.degrees(math.atan2(-jy, -jx))


def close_slack(height):
    """How far above an object's measured top a grasp point may be and still close on it."""
    return min(.02, max(.004, .25 * height))


def measured(loc, key):
    """A measurement of loc: its own field, else the one its grounding report carries."""
    value = _field(loc, key)
    if value is None:
        info = _field(loc, "grounding")
        extra = info.get("measured") if isinstance(info, dict) else None
        value = extra.get(key) if isinstance(extra, dict) else None
    return value


def _refused(move):
    """A move the motion guard did not start (out of reach, into the support): nothing moved."""
    return bool(not move.reached and not move.truncated and isinstance(getattr(move, "ik_error", None), str)
                and move.ik_error and not getattr(move, "blocked", False))


def descent_floor(robo, arm, xyz, limit_z, *, start=None, pitch=None, yaw=None, path="line"):
    """The lowest height from xyz up to limit_z the motion guard admits, asked without moving.

    Returns the host's answer (admitted_z: that height, None when none is
    admitted up to the limit), or None on a host that has no such question.
    """
    try:
        found = robo._readonly("descent_floor", dict(
            xyz=[float(v) for v in xyz], arm=arm, up_m=max(0., float(limit_z) - float(xyz[2])),
            from_xyz=None if start is None else [float(v) for v in start], pitch=pitch, yaw=yaw, path=path))
    except Exception:  # no such tool on this host
        return None
    return found if isinstance(found, dict) and "admitted_z" in found else None


def release(robo, arm, xyz, *, set_down=True):
    """Open at xyz. A stalled OPEN means the load is wedged between the fingers.

    Then lower it onto its support (unless set_down=False: it already rests
    there), open again and report. Nothing is carried and nothing is lifted.
    """
    opened = robo.set_gripper(arm, robo.OPEN)
    out = dict(released=opened.opening >= RELEASED, wedged=False, openings=[opened.opening],
               truncated=opened.truncated)
    if out["released"] or opened.truncated:
        return out
    out["wedged"] = True
    if set_down:
        # Contact is the intended end of this move, so its outcome is not judged.
        out["truncated"] = robo.move_to([xyz[0], xyz[1], xyz[2] - .015], arm=arm, path="line").truncated
    for _ in range(2):
        if out["truncated"]:
            break
        opened = robo.set_gripper(arm, robo.OPEN)
        out["openings"].append(opened.opening)
        out.update(released=opened.opening >= RELEASED, truncated=opened.truncated)
        if out["released"]:
            break
    return out


def grasp(robo, loc, *, arm="right", rim=None, side_deg=None, jaw_span=.077, lift=.068, contact=False,
          turn_deg=0.):
    """Close on a measured object, lift vertically and check for slip.

    For an open vessel too wide to enclose, pinch one wall. Set rim=False
    to forbid that assumption for a solid object, or rim=True to force it.
    Left to itself a footprint wider than jaw_span is pinched at the rim,
    unless it still passes the full opening and its measured hollow (hollow_m,
    when the measurement has one) is shallower than a rim pinch reaches.
    side_deg selects the rim direction from +x, defaulting to the near side;
    turn_deg turns a centre grasp about the vertical (90: across the long side).
    contact=True also closes where the descent was stopped by contact, if the
    pads are by then far enough below the measured top. A grasp height the
    motion guard does not admit is raised to the lowest one it does, as long
    as the pads still close on the object (clamped_z); a close there that ends
    far narrower than the measured side is an edge pinch, not a hold. An opening
    that halves during the lift is a slipping load for a centre grasp; for a rim
    pinch it is the pads settling on the wall (settled=True, still holding).
    Pass the returned dict to place() without rotating the wrist in between.
    """
    result = dict(arm=arm, holding=False, reason=None)
    geometry = _geometry(loc)
    width = _field(loc, "width_m")
    if geometry is None or width is None or not math.isfinite(width) or width <= 0:
        return dict(result, reason="missing geometry")
    x, y, center_z, top = geometry
    # PyRUA measures center_z halfway between the support and observed top.
    height = _field(loc, "height_m") or 2 * (top - center_z)
    if not math.isfinite(height) or height <= .012:
        return dict(result, reason="insufficient vertical clearance")
    rim_depth = min(.015, height * .30)
    if rim is None:
        rim = width > jaw_span
        hollow = measured(loc, "hollow_m")
        if rim and width <= FULL_JAW_M and hollow is not None and hollow < rim_depth:
            rim = False     # no wall to pinch, and it passes the open fingers: enclose it
    if width > max(jaw_span, FULL_JAW_M) and not rim:
        return dict(result, reason="wider than jaws")
    state = robo.state()
    if state.truncated:
        return dict(result, reason="budget")
    hand = state.arm(arm)
    dx, dy = 0., 0.
    yaw = (_field(loc, "grasp_yaw") or 0.) + (0. if rim else turn_deg)
    span = width if rim or not turn_deg else (_field(loc, "length_m") or width)
    if rim:
        if side_deg is None:
            # A nearly circular footprint has a noisy minor axis. Prefer the
            # nearest cardinal edge, otherwise approach across the short side.
            vx, vy = hand.tcp_pos[0] - x, hand.tcp_pos[1] - y
            if (_field(loc, "length_m") or width) <= 1.12 * width:
                side_deg = 90 * round(math.degrees(math.atan2(vy, vx)) / 90)
            else:
                axis = math.radians(yaw)
                side_deg = yaw if vx * math.cos(axis) + vy * math.sin(axis) >= 0 else yaw + 180
        angle = math.radians(side_deg)
        radius = .435 * width  # slightly inside the outer edge, leaving pad clearance
        dx, dy = radius * math.cos(angle), radius * math.sin(angle)
        yaw = side_deg
    # For the open gripper, yaw and yaw + 180 close along the same line.
    yaw = (yaw + 180 * round((hand.yaw - yaw) / 180) + 180) % 360 - 180
    z = top - (rim_depth if rim else min(.035, height * .48))
    px, py = x + dx, y + dy
    variant = f"rim@{side_deg % 360:.0f}" if rim else (
        "centre-turned" if turn_deg else "centre-wide" if width > jaw_span else "centre")
    result.update(offset_xy=[dx, dy], height=height - (top - z), rim=rim, variant=variant)
    # The guard's own answer, asked before moving: the lowest height it admits for this grasp.
    limit = top + close_slack(height)
    floor = descent_floor(robo, arm, [px, py, z], limit, start=[px, py, top + .055], pitch=90, yaw=yaw)
    clamped = False
    if floor is not None and floor["admitted_z"] is not None and floor["admitted_z"] > z + 1e-6:
        z, clamped = min(float(floor["admitted_z"]), limit), True
    above = robo.move_to([px, py, top + .055], arm=arm, pitch=90, yaw=yaw, gripper=robo.OPEN)
    if not above.reached or above.truncated:
        return dict(result, reason="approach", **_why(above))
    down = robo.move_to([px, py, z], arm=arm, path="line")
    if floor is None and _refused(down):
        # A host that cannot be asked: step up to the first height it does not refuse.
        for k in range(1, PROBES + 1):
            higher = z + (limit - z) * k / PROBES
            again = robo.move_to([px, py, higher], arm=arm, path="line")
            if not _refused(again):
                z, down, clamped = higher, again, True
                break
    if clamped:
        result.update(height=height - (top - z), clamped_z=round(z, 4))
    if not down.reached and not down.truncated and contact:
        stop = _stop_z(down)
        if stop is not None and stop <= top - .4 * (top - z):
            z = stop
            result.update(height=height - (top - z), contact=True)
            down = None
    if down is not None and (not down.reached or down.truncated):
        return dict(result, reason="descent", **_why(down))
    closed = robo.set_gripper(arm, robo.CLOSE)
    result.update(close_holding=closed.holding, close_opening=closed.opening)
    if not closed.holding or closed.truncated:
        return dict(result, reason="empty or interrupted close")
    grip_width = getattr(closed, "width_m", None)
    if grip_width is not None:
        result["grip_width_m"] = grip_width
        # Pads held up at the top of the object that close to a fraction of its side have its
        # edge, not its body. With the planned depth a narrow close is a neck: that is a hold.
        if clamped and not rim and grip_width < .5 * span:
            return dict(result, reason="edge pinch")
    up = robo.move_to([px, py, z + lift], arm=arm, path="line")
    opening = robo.state().arm(arm).gripper
    result.update(lift_opening=opening)
    if up.truncated or not up.reached:
        return dict(result, reason="lift")
    if opening <= .01:
        return dict(result, reason="slipped on lift")
    if opening < .5 * closed.opening:
        # The fingers kept closing while rising. Around a body they enclose, the load is sliding
        # out of them. On a pinched wall it is how the pads settle onto the wall (the reading
        # right after CLOSE is taken before they have): reported, and only a closed hand is a loss.
        if not rim:
            return dict(result, reason="slipping on lift")
        result["settled"] = True
    return dict(result, holding=True)


def place(robo, loc, held, *, recover=False, carry_z=None, yaw=None, lower_m=0.):
    """Translate the grasp offset to the destination, lower, release and withdraw.

    recover=True releases where the load meets the destination when contact
    stops the descent just above the planned height, and handles a wedged
    load (see release). A load that stays wedged is reported, not lifted.
    carry_z: a height to carry the load at when it is above the usual one (the
    usual one is used when the arm does not take it). yaw: the wrist heading
    to arrive with over the destination (a load held from above at its centre).
    lower_m: how much farther to lower the load after the planned height, into
    a hollow destination; contact on that stretch is where it is let go.
    """
    result = dict(released=False, withdrawn=False, reason=None)
    if not held.get("holding"):
        return dict(result, reason="no verified grasp")
    geometry = _geometry(loc)
    if geometry is None:
        return dict(result, reason="missing destination")
    x, y, _, top = geometry
    arm = held["arm"]
    dx, dy = held["offset_xy"]
    px, py, z = x + dx, y + dy, top + held["height"] + .002
    state = robo.state()
    hand = state.arm(arm)
    if state.truncated or hand.gripper <= .01:
        return dict(result, reason="grasp lost or budget exhausted")
    travel = usual = max(hand.tcp_pos[2], z + .04)
    if carry_z is not None and carry_z > usual:
        # over what the depth image shows on the way: asked first, kept only if the arm takes it
        up = robo.move_to([*hand.tcp_pos[:2], carry_z], arm=arm, path="line")
        if up.truncated or robo.state().arm(arm).gripper <= .01:
            return dict(result, reason="clearance", **_why(up))
        hand = robo.state().arm(arm)
        travel = max(hand.tcp_pos[2], usual) if not _refused(up) else usual
        if travel > usual + 1e-6:
            result["carry_z"] = round(travel, 4)
    if travel > hand.tcp_pos[2]:
        up = robo.move_to([*hand.tcp_pos[:2], travel], arm=arm, path="line")
        if _refused(up):    # the straight lift leaves the arm's reach: let it swing there
            up = robo.move_to([*hand.tcp_pos[:2], travel], arm=arm, path="auto")
            result["swung"] = True
        if not up.reached or up.truncated or robo.state().arm(arm).gripper <= .01:
            return dict(result, reason="clearance", **_why(up))
    turn = {} if yaw is None else dict(pitch=90, yaw=yaw)
    across = robo.move_to([px, py, travel], arm=arm, path="line", **turn)
    if turn and _refused(across):
        across = robo.move_to([px, py, travel], arm=arm, path="line")   # not with that heading: as it is
        result["yaw_refused"] = True
    if _refused(across):
        # The straight line leaves the arm's reach although its end is reachable: raise the
        # load clear of what stands around, then let the arm swing to the release point.
        now = robo.state().arm(arm).tcp_pos
        waypoint = [now[0], now[1], max(now[2], travel) + RETRACT_M]
        raised = robo.move_to(waypoint, arm=arm, path="line")
        if raised.truncated or robo.state().arm(arm).gripper <= .01:
            return dict(result, reason="transfer", **_why(across))
        across = robo.move_to([px, py, travel], arm=arm, path="auto")
        result["swung"] = True
        if across.truncated or not across.reached:
            return dict(result, reason="transfer", **_why(across),
                        waypoint=[round(v, 3) for v in (waypoint if raised.reached else now)])
    if across.truncated or (not across.reached and (across.ik_error or across.dist_to_target_m > .015)):
        return dict(result, reason="transfer", **_why(across))
    if robo.state().arm(arm).gripper <= .01:
        return dict(result, reason="slipped in transit")
    down = robo.move_to([px, py, z], arm=arm, path="line")
    resting = False
    if recover and not down.reached and not down.truncated:
        stop = _stop_z(down)
        resting = stop is not None and stop - z <= .02
        if resting:
            z = stop
    if not (down.reached or resting) or down.truncated or robo.state().arm(arm).gripper <= .01:
        return dict(result, reason="placement descent", **_why(down))
    if lower_m and lower_m > 0 and not resting:
        # into the hollow: wherever this stretch ends (its floor, or contact above it) is the release
        deeper = robo.move_to([px, py, z - lower_m], arm=arm, path="line")
        if deeper.truncated or robo.state().arm(arm).gripper <= .01:
            return dict(result, reason="placement descent", **_why(deeper))
        resting = not deeper.reached
        z = robo.state().arm(arm).tcp_pos[2]
        result["release_z"] = round(z, 4)
    if recover:
        opened = release(robo, arm, [px, py, z], set_down=not resting)
        result.update(wedged=opened["wedged"], openings=opened["openings"])
        if not opened["released"]:
            return dict(result, reason="budget" if opened["truncated"] else "wedged")
        if opened["truncated"]:
            return dict(result, released=True, reason="budget")
    else:
        opened = robo.set_gripper(arm, robo.OPEN)
        if opened.opening < RELEASED:
            return dict(result, reason="release")
        if opened.truncated:
            return dict(result, released=True, reason="budget")
    retreat = robo.move_to([px, py, z + .068], arm=arm, path="line")
    return dict(result, released=True, withdrawn=retreat.reached,
                reason=None if retreat.reached else "withdrawal")
