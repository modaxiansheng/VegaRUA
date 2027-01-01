"""Turn a graspable knob, dial or bar about the vertical through its centre.

General articulated-object primitive, the rotary counterpart of pull_motion: the part comes from
an open-vocabulary locate, the hand comes down on it from above, closes across its short side
and turns the wrist in small steps until the angle is made or the arm stalls. Public RGB-D and
arm calls only; nothing names a part, a scene or a task.
"""
import math

from .referent_choice import entries

# Embodiment parameters of a parallel-jaw hand, not of any scene.
APPROACH_M = .055   # the height over the part the hand comes to before it descends
STEP_DEG = 15.      # wrist turn between stall checks
DEPTH_M = .02       # how far below the part's top the pads close, at most
MIN_DEPTH_M = .004  # a descent stopped by contact at least this far below the top still closes
LONG = 1.4          # a footprint this many times longer than wide has a heading that can be read again


def _get(pose, key):
    return pose.get(key) if isinstance(pose, dict) else getattr(pose, key, None)


def _wrap(angle):
    return (angle + 180.) % 360. - 180.


def _heading(pose):
    """The heading of a part's long side (degrees, modulo 180), or None for a round one."""
    width, length, axis = _get(pose, "width_m"), _get(pose, "length_m"), _get(pose, "long_axis_deg")
    if not width or not length or axis is None or max(width, length) < LONG * min(width, length):
        return None
    return float(axis)


def _refusal(robot, pose):
    try:
        from .primitives import referent_refusal
        return referent_refusal(robot, pose, "turn")
    except Exception:  # a robot without the pick and place layer
        return None


def turn(robot, part, angle_deg, *, arm="right"):
    """Grasp a located part from above and turn it angle_deg about the vertical.

    part is a description, a pose from locate or one candidate. The sign is move_to's yaw
    (positive: counter-clockwise seen from above). Returns dict(success, turned_deg,
    part_turned_deg, reason, steps, ...): turned_deg is how far the closed hand turned,
    part_turned_deg the change of the part's long side when it is long enough to have one and
    is seen again. success is False when the hand turned less than half the angle or the part
    is seen to have turned less than half of it, True when it is seen to have turned at least
    half, None when its heading cannot be read (a round knob, or not seen again).
    """
    info = dict(success=None, turned_deg=0., part_turned_deg=None, steps=0, reason=None)

    def stop(reason, **more):
        return dict(info, reason=reason, **more)

    pose = robot.locate(part) if isinstance(part, str) else part
    centre, top = (_get(pose, "center_xyz"), _get(pose, "top_z")) if pose is not None else (None, None)
    if pose is None or _get(pose, "found") is False or centre is None or top is None:
        return stop(_get(pose, "note") or "part not found: describe it by what is visible")
    try:
        angle = float(angle_deg)
    except (TypeError, ValueError):
        return stop("angle_deg must be a number of degrees")
    if not math.isfinite(angle) or angle == 0:
        return stop("angle_deg must be a non-zero number of degrees")
    doubt = _refusal(robot, pose)
    if doubt:
        return stop(doubt, refused="referent", candidates=(_get(pose, "grounding") or {}).get("candidates") or [])
    x, y = float(centre[0]), float(centre[1])
    height = _get(pose, "height_m") or 2 * (top - float(centre[2]))
    from .grasp_motion import wrist_heading
    hand = robot.state().arm(arm)
    yaw = float(_get(pose, "grasp_yaw") or 0.)
    now = wrist_heading(hand)
    if now is not None:
        yaw = _wrap(yaw + 180 * round((now - yaw) / 180))   # the open hand closes along the same line
    z = top - min(DEPTH_M, .6 * max(height, 0.))
    info.update(part_xyz=[round(x, 4), round(y, 4), round(float(top), 4)], grasp_yaw=round(yaw, 1))

    def move(stage, xyz, command, at, path="line"):
        result = robot.move_to(xyz, arm=arm, gripper=command, pitch=90, yaw=at, path=path)
        info["steps"] += result.steps_used
        info["stage"] = stage
        return result

    def arrived(result):
        return result.reached and not (result.blocked or result.truncated or result.ik_error)

    above = [x, y, top + APPROACH_M]
    if not arrived(move("approach", above, robot.OPEN, yaw, "auto")):
        return stop("approach interrupted before closing: nothing was turned", success=False)
    down = move("descend", [x, y, z], robot.OPEN, yaw)
    if not arrived(down):
        low = (getattr(down, "final_xyz", None) or above)[2]
        if down.truncated or down.ik_error or low > top - MIN_DEPTH_M:
            if not down.truncated:
                move("withdraw", above, robot.OPEN, yaw)
            return stop("descent onto the part interrupted before closing: nothing was turned", success=False)
        z = low                                     # stopped on the part's base: close there
    grip = robot.set_gripper(arm, robot.CLOSE)
    info.update(steps=info["steps"] + grip.steps_used, stage="grasp", width_m=getattr(grip, "width_m", None))
    if not grip.holding or grip.truncated:
        robot.set_gripper(arm, robot.OPEN)
        return stop("nothing held after closing on the part: nothing was turned", success=False)
    sign = 1. if angle > 0 else -1.
    while info["turned_deg"] < abs(angle) - 1e-6:
        goal = min(abs(angle), info["turned_deg"] + STEP_DEG)
        step = move("turn", [x, y, z], robot.CLOSE, yaw + sign * goal)
        made = goal if arrived(step) else info["turned_deg"]
        if not arrived(step):
            seen = wrist_heading(robot.state().arm(arm))     # the jaw line, not the yaw reading
            if seen is not None:
                made = min(goal, max(made, sign * _wrap(seen - yaw)))
        stalled = not arrived(step) or made < info["turned_deg"] + STEP_DEG / 3
        info["turned_deg"] = round(max(info["turned_deg"], made), 1)
        if stalled:
            info["stalled"] = getattr(step, "ik_error", None) or "the wrist stopped turning"
            break
    release = robot.set_gripper(arm, robot.OPEN)
    info.update(steps=info["steps"] + release.steps_used, stage="release")
    tcp = robot.state().arm(arm).tcp_pos
    back = move("withdraw", [tcp[0], tcp[1], top + APPROACH_M], robot.OPEN, yaw + sign * info["turned_deg"])
    short = info["turned_deg"] < abs(angle) / 2
    if short:
        info["success"] = False     # the hand itself did not turn half the way
    if release.truncated or not arrived(back):
        return stop("release or withdrawal interrupted" + (
            f"; the hand turned only {info['turned_deg']:.0f} of {abs(angle):.0f} degrees" if short else ""))
    before, query = _heading(pose), None
    if not isinstance(part, str):
        query = _get(pose, "query") or (_get(pose, "grounding") or {}).get("query") or _get(pose, "text_prompt")
    else:
        query = part
    after = None
    if before is not None and query:
        try:
            from .pull_motion import _quiet
            with _quiet(robot):
                again = robot.locate(query, _get(pose, "camera") or "cam_head")
            found = [c for c in (entries(_get(again, "grounding")) or [again])
                     if _get(c, "center_xyz") is not None
                     and math.dist(_get(c, "center_xyz")[:2], (x, y)) <= max(_get(pose, "length_m") or 0., .03)]
            after = _heading(found[0]) if found else None
        except (RuntimeError, ValueError):
            after = None
    if after is None:
        return stop((f"the hand turned only {info['turned_deg']:.0f} of {abs(angle):.0f} degrees" if short else
                     "the hand turned the angle") + "; the part's own heading could not be read again "
                    "(round, hidden, or no description to find it by)")
    moved = abs((after - before + 90.) % 180. - 90.)    # a bar has no front: the change modulo 180
    info.update(stage="verify", part_turned_deg=round(moved, 1),
                success=bool(not short and moved >= min(abs(angle), 90.) / 2))
    if info["success"]:
        return stop("part re-located after the motion, its long side turned")
    return stop(f"the hand turned only {info['turned_deg']:.0f} of {abs(angle):.0f} degrees" if short else
                "the part's long side turned less than half the requested angle")
