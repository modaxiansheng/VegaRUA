"""Pull or push a graspable handle, bar or knob along its outward horizontal normal.

General articulated-object primitive. The handle comes from an open-vocabulary
locate, its direction from the depth points of its mask, the outward side from
the camera position, and the travel from the caller. Public RGB-D and arm
calls only.
"""
import math

from .referent_choice import entries

# Embodiment parameters of a parallel-jaw hand, not of any scene.
STANDOFF_M = .06    # open-hand clearance in front of a handle before entering
STEP_M = .03        # travel between stall checks
PAD_M = .01         # how far the finger pads reach past the grasp point
ALTERNATIVE_PITCH = 30.     # the tilt tried when the asked approach is refused (0 when that was tilted)


def _get(pose, key):
    return pose.get(key) if isinstance(pose, dict) else getattr(pose, key, None)


def _unit(vector):
    norm = math.sqrt(sum(v*v for v in vector))
    return [v/norm for v in vector] if norm > 1e-6 else None


def geometry(pose, surface, eye):
    """(outward unit vector, roll): how to face a handle seen at 'surface' from 'eye'.

    A mostly horizontal bar is pulled across its own axis with the fingers
    closing vertically (roll 90). An upright bar or a knob is pulled straight
    toward the viewer's side with the fingers closing horizontally (roll 0).
    """
    view = [eye[0] - surface[0], eye[1] - surface[1], 0.]
    axis = (_get(pose, "grounding") or {}).get("axis_xyz")
    if axis is None and _get(pose, "long_axis_deg") is not None and (
            (_get(pose, "length_m") or 0) > 2 * (_get(pose, "width_m") or math.inf)):
        a = math.radians(_get(pose, "long_axis_deg"))
        axis = [math.cos(a), math.sin(a), 0.]
    flat = _unit([axis[0], axis[1], 0.]) if axis and abs(axis[2]) < .7 else None
    if flat is None:
        return _unit(view), 0.
    outward = [flat[1], -flat[0], 0.]
    if outward[0]*view[0] + outward[1]*view[1] < 0:
        outward = [-v for v in outward]
    return outward, 90.


def _surface(robot, pose, camera):
    """The point of a located handle the hand goes to: what its mask's centroid shows in depth,
    else (a candidate or a hand-made pose without one) its measured centre."""
    rc = _get(pose, "centroid") or _get(pose, "centroid_rc")
    if rc is not None:
        return list(robot.back_project(int(rc[0]), int(rc[1]), camera).xyz)
    centre = _get(pose, "center_xyz")
    return [float(v) for v in centre] if centre is not None and len(centre) == 3 else None


def _query(handle, pose):
    """The description a handle can be located by again, or None."""
    if isinstance(handle, str):
        return handle
    return _get(pose, "query") or (_get(pose, "grounding") or {}).get("query") or _get(pose, "text_prompt")


def _seen_again(robot, query, camera, expected, slack, line=None):
    """Where the handle is now: of the instances the description finds, the one nearest to where
    the motion should have left it, if it lies within slack of that point. None when not seen.

    line: (origin, unit direction, lateral tolerance). The handle travelled along that line, so
    an instance farther than the tolerance from it is another part with the same description
    (a neighbour of a handle the hand now hides) and is never read as the handle."""
    if not query:
        return None
    try:
        with _quiet(robot):     # every instance is read below; nothing is bound, so nothing is asked
            again = robot.locate(query, camera)
    except (RuntimeError, ValueError):
        return None
    if again is None or _get(again, "found") is False:
        return None
    best = None
    for found in entries(_get(again, "grounding")) or [again]:
        try:
            point = _surface(robot, found, camera)
        except (RuntimeError, ValueError):
            continue
        if point is None or not all(map(math.isfinite, point)):
            continue
        gap = math.dist(point, expected)
        if line is not None:
            origin, along, lateral = line
            offset = [p - o for p, o in zip(point, origin)]
            run = sum(a*b for a, b in zip(offset, along))
            if math.sqrt(max(0., sum(v*v for v in offset) - run*run)) > lateral:
                continue
        if gap <= slack and (best is None or gap < best[0]):
            best = (gap, point)
    return best and best[1]


def _quiet(robot):
    """No question by sight while a tool looks for its own part again (referent_choice.paused)."""
    from .referent_choice import paused
    return paused(robot)


def _refusal(robot, pose):
    """The one-time refusal of a handle whose referent the grounding left open, or None."""
    try:
        from .primitives import referent_refusal
        return referent_refusal(robot, pose, "pull")
    except Exception:  # a robot without the pick and place layer
        return None


def pull(robot, handle, distance_m, *, arm="right", pitch=0.):
    """Grasp a handle and move it distance_m outward (negative pushes it inward).

    handle is a description, a pose from locate or one candidate. The travel
    stops early when the arm stalls. Returns dict(success, moved_m,
    travelled_m, reason, ...): travelled_m is how far the closed hand went,
    moved_m the handle's displacement measured by locating it again. success
    is False when the hand went less than half the distance or the handle is
    seen to have moved less than half of it, True when it is seen to have
    moved at least half, None when it could not be seen again (an instance of
    the description away from the line of the pull is not the handle).
    """
    info = dict(success=None, moved_m=None, travelled_m=0., steps=0, reason=None)

    def stop(reason):
        return dict(info, reason=reason)

    pose = robot.locate(handle) if isinstance(handle, str) else handle
    if pose is None or _get(pose, "found") is False:
        return stop(_get(pose, "note") or "handle not found: describe it by what is visible")
    try:
        distance = float(distance_m)
    except (TypeError, ValueError):
        return stop("distance_m must be a number of metres")
    if not math.isfinite(distance) or distance == 0:
        return stop("distance_m must be a non-zero number of metres")
    camera = _get(pose, "camera") or "cam_head"
    surface = _surface(robot, pose, camera)
    if surface is None:
        return stop(_get(pose, "note") or "handle not found: describe it by what is visible")
    doubt = _refusal(robot, pose)
    if doubt:
        return dict(stop(doubt), refused="referent",
                    candidates=(_get(pose, "grounding") or {}).get("candidates") or [])
    eye = [row[3] for row in robot.camera_meta(camera)["extrinsic_matrix"]][:3]
    outward, roll = geometry(pose, surface, eye)
    if outward is None or not all(map(math.isfinite, surface)):
        return stop("no outward direction: the handle is straight below the camera or has no depth")
    yaw = math.degrees(math.atan2(outward[0], -outward[1]))    # the hand points against 'outward'
    depth = min((_get(pose, "width_m") or 0.) / 2, PAD_M)
    info.update(handle_xyz=[round(v, 4) for v in surface], outward=[round(v, 3) for v in outward])
    tilt = [float(pitch)]

    def at(offset):
        return [s + offset*o for s, o in zip(surface, outward)]

    def move(stage, xyz, command, path="line"):
        result = robot.move_to(xyz, arm=arm, gripper=command, pitch=tilt[0], yaw=yaw, roll=roll, path=path)
        info["steps"] += result.steps_used
        info["stage"] = stage
        return result

    def arrived(result):
        return result.reached and not (result.blocked or result.truncated or result.ik_error)

    near = move("approach", at(STANDOFF_M), robot.OPEN, "auto")
    if not arrived(near) and near.ik_error and not (near.blocked or near.truncated):
        # refused, nothing moved: the same approach with the hand tilted the other way
        tilt[0] = ALTERNATIVE_PITCH if abs(tilt[0]) < ALTERNATIVE_PITCH / 2 else 0.
        info["pitch"] = tilt[0]
        near = move("approach", at(STANDOFF_M), robot.OPEN, "auto")
    if not arrived(near) or not arrived(move("enter", at(-depth), robot.OPEN)):
        return dict(stop("approach interrupted before closing: nothing was pulled. Free the path or "
                         "come at another pitch. pull moves a part in a straight line: one that turns "
                         "(a knob, a dial) is turned with robo.turn"), success=False)
    grip = robot.set_gripper(arm, robot.CLOSE)
    info.update(steps=info["steps"] + grip.steps_used, stage="grasp", width_m=grip.width_m)
    if not grip.holding or grip.truncated:
        robot.set_gripper(arm, robot.OPEN)
        return dict(stop("nothing held after closing on the handle: nothing was pulled"), success=False)
    sign = 1. if distance > 0 else -1.
    while info["travelled_m"] < abs(distance) - 1e-6:
        goal = min(abs(distance), info["travelled_m"] + STEP_M)
        step = move("travel", at(sign*goal - depth), robot.CLOSE)
        progress = sign * (sum((f - s)*o for f, s, o in zip(step.final_xyz, surface, outward)) + depth)
        stalled = not arrived(step) or progress < info["travelled_m"] + STEP_M/3
        info["travelled_m"] = round(max(info["travelled_m"], progress), 4)
        if stalled:
            break
    release = robot.set_gripper(arm, robot.OPEN)
    info.update(steps=info["steps"] + release.steps_used, stage="release")
    tcp = robot.state().arm(arm).tcp_pos
    back = move("withdraw", [t + STANDOFF_M*o for t, o in zip(tcp, outward)], robot.OPEN)
    short = info["travelled_m"] < abs(distance) / 2
    if short:
        # The hand itself did not go half the way: whatever is seen next, the pull was not made.
        info["success"] = False
    if release.truncated or not arrived(back):
        return stop("release or withdrawal interrupted" + (
            f"; the hand travelled only {info['travelled_m']:.3f} m of {abs(distance):.3f}" if short else ""))
    # Always look again: the handle, by its description, nearest to where the travel left it.
    expected = at(sign * info["travelled_m"])
    # ... and on the line it was moved along: within its own short side of it (at least half the
    # standoff for measurement noise, at most the standoff), or it is a neighbour, not the handle.
    lateral = min(STANDOFF_M, max(STANDOFF_M / 2, _get(pose, "width_m") or 0.))
    now = _seen_again(robot, _query(handle, pose), camera, expected,
                      max(abs(distance), info["travelled_m"]) + STANDOFF_M, (surface, outward, lateral))
    if now is None:
        if short:
            return stop(f"the hand travelled only {info['travelled_m']:.3f} m of {abs(distance):.3f}: the "
                        "handle stalled or slipped out of the fingers, and it was not seen again")
        return stop("the hand travelled the distance but the handle was not seen again (hidden by the "
                    "arm, or no description to find it by): locate the handle again to measure it")
    moved = sum((n - s)*o for n, s, o in zip(now, surface, outward))
    info.update(stage="verify", moved_m=round(moved, 4),
                success=bool(not short and sign*moved >= abs(distance)/2))
    if info["success"]:
        return stop("handle re-located after the motion")
    return stop(f"the hand travelled only {info['travelled_m']:.3f} m of {abs(distance):.3f}" if short else
                "the handle moved less than half the requested distance")
