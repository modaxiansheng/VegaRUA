# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboDojo's tools on LIBERO's Panda: what is behind the robot ``libero_xpl``.

``move_pose``, ``grip``, ``home``, ``locate``, ``segment``, ``back_project`` and
``view_env_state`` take the arguments and give the results of :mod:`.robodojo_tools` (RoboDojo's
depth robot), so that the policy-facing class is RoboDojo's.  What LIBERO makes different, and
how each tool keeps RoboDojo's meaning:

* **One arm**, robosuite's ``"right"``.  A call that names another arm is refused, with the
  names there are.
* **The native action** is LIBERO's: offsets for robosuite's operational-space controller
  (OSC_POSE: the grip site's position and orientation, 20 Hz) and the gripper's direction.
  ``move_pose`` therefore does not command joint angles.  It plans with an inverse kinematics on
  the scene's own MuJoCo model (:class:`.libero_scene.PandaKinematics`: the same refusals as
  RoboDojo's, out of reach or into the table, with the reachable alternatives and the near-miss
  rule) and then drives the grip site with a PD law on its remaining error, in closed loop, one
  native action at a time.  ``path="line"`` follows waypoints every 2 cm / 8 degrees along the
  straight line; ``"joint"`` follows the poses of a straight joint-space swing to the solution
  (the grip site does not follow a line); ``"auto"`` takes the line and swings when the line
  leaves the arm's reach or meets the table.  The controller moves the hand; the arm's seventh
  degree of freedom (the elbow) it holds towards a posture, which the motion moves along the
  plan's joints (:meth:`.libero_scene.LiberoScene.set_posture`), so the arm takes the joints the
  plan was checked for instead of drifting into a joint limit.  The motion stops early when the
  arm is held (no progress over 6 actions while slow, or none for 20): something is in the way,
  ``blocked``.  Measured on LIBERO's scenes: arrival within 2 mm and 0.5 degrees, about 1.3 cm per
  native action at full speed; a long fast motion with a turn of the hand can carry the grip
  site up to about a centimetre past the goal and back.
* **The gripper** answers a direction: -1 opens, 1 closes, 0 holds what it was last told (a
  held object stays squeezed).  A full stroke takes about 14 native actions.  The opening is
  measured from the fingers' joints: 1.0 as at the start (open), 0.0 closed on nothing; the
  width between the pads is ``GRIP_SPAN_M`` times that.
* **``home``** drives the grip site along the poses of a straight swing back to the starting
  joints, with RoboDojo's lift first, and holds there while the controller's null space settles
  the elbow (the episode's starting joints are its rest posture); ``reached`` is RoboDojo's
  test, every joint within 0.01 rad.
* **Perception** has what LIBERO's renderer gives: colour, an exact depth image and the camera
  matrices of both cameras (640 x 480).  ``locate`` measures the mask's points above the surface
  the way RoboTwin's port does (:mod:`.robotwin_sight`), without the pixels the renderer's
  segmentation says are the robot's.
* **No task-success flag** is in any result.  LIBERO checks its predicate after every native
  action and ends the episode when it holds (:class:`.libero_scene.LiberoScene`); the tools then
  stop, and the state reports the episode over as RoboDojo's client's does (``truncated``).  Under
  the ``finish`` protocol (:mod:`pyrualean.episode_end`) the episode runs on past that action, and
  LIBERO judges the scene when the policy has finished (:meth:`LiberoToolkit.conclude`).

Everything is in the canonical frame (:mod:`.libero_scene`).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from . import robodojo_kinematics as rk
from . import robotwin_sight as sight
from .libero_scene import (
    ARM,
    CAMERAS,
    CANONICAL_TABLE_Z,
    CLOSED_GAP_M,
    PAD_INSET_M,
    LiberoScene,
    rotvec,
    site_rotation,
)
from .robodojo_native import Steps

ARMS = (ARM,)
#: RoboDojo's: arrival within this distance and turn (``Move.reached``).
ARRIVE_M = 0.01
ARRIVE_DEG = 5.0
#: RoboDojo's near-miss rule: a pose the IK misses by no more than this is taken instead.
NEAR_M = 0.02
NEAR_DEG = 8.0
#: Waypoints of a straight line, and of a joint-space swing.
LINE_STEP_M = 0.02
LINE_STEP_DEG = 8.0
JOINT_STEP_RAD = 0.15
#: The PD law (one native action at a time): the OSC goal offset of an axis is
#: (error - LEAD_S x velocity) / SPAN, clipped to [-1, 1]; full speed while far, braking in time.
LEAD_S = 0.04
SPAN_M = 0.015
SPAN_RAD = 0.15
#: The largest turn offset (of the controller's 0.5 rad).
ROT_CAP = 1.0
#: The servo has arrived when the grip site is this close to its goal and at rest.
SETTLE_M = 0.003
SETTLE_RAD = 0.02
REST_MPS = 0.03
REST_RADPS = 0.15
#: Progress and stalls.  Something holds the arm (the servo stops there, ``stopped``) when over the
#: last STALL_ACTIONS actions the error to the goal fell by less than PROGRESS_M and PROGRESS_RAD
#: while the grip site stayed slow (under SLOW_MPS and SLOW_RADPS), or when the error has not come
#: PROGRESS below its least for HELD_ACTIONS actions however the arm moves.  The window, not the
#: least so far, is what a held arm is told by: the end of a long fast motion with a turn of the
#: hand can carry the grip site past the goal by about a centimetre, and swinging back it makes no
#: new least for several actions while it is not held.
PROGRESS_M = 0.001
PROGRESS_RAD = 0.005
STALL_ACTIONS = 6
SLOW_MPS = 0.05
SLOW_RADPS = 0.5
HELD_ACTIONS = 20
#: ... or, sooner, when over the last STILL_ACTIONS actions neither error fell by PROGRESS and the
#: grip site itself ended within STILL_M of where it was then, whatever its speed in between: an
#: arm that trembles against something it cannot push away.  An arm swinging back from an
#: overshoot near its goal can pass this too; it is then within ARRIVE_M of the goal and the move
#: reports it as reached.
STILL_ACTIONS = 12
STILL_M = 0.005
#: The carrot of a path: this many waypoints beyond the one nearest to the grip site.
LOOKAHEAD = 2
#: One motion's limit of native actions (a metre at full speed is about 80).
MAX_MOTION_ACTIONS = 150
#: ``move_pose`` may take the half-turned pose (fingers swapped) only with a gripper this open.
OPEN_FOR_HALF_TURN = 0.9
#: A gripper stroke: the opening is still when it changes less than GRIP_STILL in one action.  The
#: stroke has ended after GRIP_STILL_ACTIONS still actions in a row, once the opening has left its
#: start value (by GRIP_MOVED) or GRIP_MIN_ACTIONS actions have passed.  The fingers answer a
#: command some actions late (later when they squeeze something), so stillness right after the
#: command is not the end of the stroke.  Fingers already at the commanded end need no wait.
GRIP_STILL = 0.004
GRIP_STILL_ACTIONS = 2
GRIP_MIN_ACTIONS = 6
GRIP_MOVED = 0.012
GRIP_MAX_ACTIONS = 16
#: An opening at or above this is fully open; an open command that ends below it has stalled.
GRIP_FULL_OPEN = 0.95
#: After a close, an opening above this means the fingers stopped on something (RoboDojo's
#: threshold; an empty close reads under 0.005 after its 14 actions).
HOLD_MIN_OPENING = 0.01
#: The width between the finger pads at a measured opening r: GRIP_ZERO_M + GRIP_SPAN_M x r
#: metres.  The pads' inner faces are 1 mm inside the joints' gap (measured on the model: they
#: meet at a gap of 1 mm), the scale starts at a gap of 2 mm and ends at the start's 78 mm.
GRIP_ZERO_M = CLOSED_GAP_M - PAD_INSET_M
GRIP_SPAN_M = 0.076
GRIP_MAX_M = GRIP_ZERO_M + GRIP_SPAN_M
GRIPPER_KIND = "parallel two-finger"
#: ``home``: RoboDojo's lift (a grasp point lower than this above the surface first goes straight
#: up by up to HOME_LIFT_M), action cap and tolerance.
HOME_LIFT_BELOW_TABLE = 0.235
HOME_LIFT_M = 0.06
HOME_MAX_ACTIONS = 25
HOME_TOL_RAD = 0.01
#: ``home`` has arrived when the grip site is at the start pose as a move arrives (ARRIVE_M,
#: ARRIVE_DEG) and no joint is further than that turn from its start angle: the controller's
#: null space holds the elbow to a few hundredths of a radian, not to HOME_TOL_RAD, which stays
#: the aim of the settling actions.
HOME_HOLD_RAD = math.radians(ARRIVE_DEG)
#: ``descent_floor``: the finest step of its search and the most heights it plans.
FLOOR_STEP_M = 0.001
FLOOR_PROBES = 24
#: ``open to an opening``: the fingers trail the command by about this much of a stroke (switched
#: to hold at 0.35 / 0.54 / 0.74 they came to rest at 0.49 / 0.69 / 0.90).
OPEN_LEAD = 0.15
#: A move that is stopped short twice at the same place (within BLOCK_SAME_M) on its way to the
#: same target (within BLOCK_SAME_M and BLOCK_SAME_DEG) is not started a third time.
BLOCK_SAME_M = 0.015
BLOCK_SAME_DEG = 10.0
BLOCK_REPEATS = 2
#: ``clearance``: the corridor a hand needs (half its width), how far out a side is measured, how
#: close to the point the measurement starts, and the points that make an obstacle (depth noise
#: gives single ones).
CLEAR_RADIUS_M = 0.05
CLEAR_REACH_M = 0.15
CLEAR_SKIP_M = 0.02
CLEAR_MIN_POINTS = 12
CLEAR_SIDES = 8


class Cancelled(Exception):
    """The episode was stopped while a tool was running."""


class Session:
    """What the tools are bound to: the scene, SAM3, the last gripper command, the pictures of
    the latest recorded step."""

    def __init__(self, scene: LiberoScene, sam3_client: Any = None) -> None:
        self.scene = scene
        self.sam3_client = sam3_client
        self.cancelled = threading.Event()
        #: the gripper's last direction (-1 open, 1 close; 0 none yet): what KEEP repeats
        self.grip_command = 0.0
        #: targets a move was stopped short of: ``{"target", "angles", "stop", "count"}``
        self.blocked: list[dict[str, Any]] = []
        self._views: dict[str, dict[str, Any]] = {}
        self._views_at: int | None = None

    def check_cancelled(self) -> None:
        if self.cancelled.is_set():
            raise Cancelled()

    def views(self) -> dict[str, dict[str, Any]]:
        """Both cameras now (rendered once per native-action count)."""

        if self._views_at != self.scene.steps or not self._views:
            self._views = {camera: self.scene.view(camera) for camera in CAMERAS}
            self._views_at = self.scene.steps
        return self._views

    def world(self, camera: str) -> np.ndarray:
        from .libero_scene import world_map

        view = self.views()[camera]
        if "world" not in view:
            view["world"] = world_map(view)
        return view["world"]

    def robot_pixels(self, camera: str) -> np.ndarray:
        view = self.views()[camera]
        if "robot" not in view:
            view["robot"] = self.scene.robot_pixels(camera, self.world(camera))
        return view["robot"]


# ---------------------------------------------------------------------------
# state (RoboDojo's raw keys, canonical frame)
# ---------------------------------------------------------------------------


def raw_state(scene: LiberoScene) -> dict[str, Any]:
    """The robot's state under RoboDojo's names: the hand's pose (position of the wrist flange,
    orientation of the gripper frame, ``[x, y, z, w, x, y, z]``), the grip site, the opening, the
    seven joints."""

    flange = scene.flange_pose()
    tcp = scene.tcp_pose()
    return {
        f"{ARM}_ee_pose": [float(v) for v in flange[:3, 3]] + list(rk.quat_wxyz(flange[:3, :3])),
        f"{ARM}_tcp_pos": [float(v) for v in tcp[:3, 3]],
        f"{ARM}_ee_joint_state": [round(scene.opening(), 4)],
        f"{ARM}_arm_joint_state": [float(v) for v in scene.joints()],
    }


def observation(session: Session) -> dict[str, Any]:
    """An observation in the shape :class:`.robodojo_native.Steps` records."""

    return {
        "vision": session.views(),
        "state": raw_state(session.scene),
        "instruction": session.scene.task_language,
    }


def _status(session: Session) -> dict[str, Any]:
    return session.scene.status()


def budget(scene: Any) -> dict[str, Any]:
    """The episode's native-action budget: actions taken, the limit, and what is left of it."""

    status = scene.status()
    step, limit = status.get("step"), status.get("step_limit")
    left = max(0, int(limit) - int(step)) if step is not None and limit is not None else None
    return {"step": step, "step_limit": limit, "steps_left": left}


def _arm_error(arm: Any) -> str | None:
    if arm in ARMS:
        return None
    return f"arm must be one of {ARMS} (this robot has one arm, {ARM!r}), got {arm!r}"


# ---------------------------------------------------------------------------
# the servo
# ---------------------------------------------------------------------------


def _act(session: Session, offsets: np.ndarray, grip: float, posture: np.ndarray | None = None) -> bool:
    scene = session.scene
    session.check_cancelled()
    rb = scene.base_rot
    a = np.concatenate([rb.T @ offsets[:3], rb.T @ offsets[3:], [float(grip)]])
    if grip != 0.0:
        session.grip_command = float(np.sign(grip))
    return scene.act(a, posture=posture)


def _grip_value(session: Session, command: float | None) -> float:
    """The gripper number of a native action: 1 close, -1 open, 0 holds (KEEP)."""

    if command is None or command == 0:
        return 0.0
    return 1.0 if command > 0 else -1.0


def servo(
    session: Session,
    carrots: Sequence[np.ndarray],
    grip: float,
    *,
    postures: Sequence[np.ndarray] | None = None,
    max_actions: int = MAX_MOTION_ACTIONS,
) -> tuple[int, str]:
    """Drive the grip site along ``carrots`` (canonical 4 x 4 poses, the last the goal);
    ``postures`` (the planned joints of each carrot) moves the controller's posture with the
    carrot, None keeps it.

    Returns ``(native actions, outcome)``: ``reached`` (at the goal, at rest), ``stopped`` (no
    progress over STALL_ACTIONS actions while slow, or none below the least for HELD_ACTIONS:
    something holds the arm), ``over`` (the episode ended: LIBERO's predicate or the budget) or ``limit``
    (``max_actions``).
    """

    scene = session.scene
    fr = scene.frame
    path = [(fr.point_libero(c[:3, 3]), fr.rotation_libero(site_rotation(c[:3, :3]))) for c in carrots]
    goal_p, goal_r = path[-1]
    near = 0
    least_p = least_r = math.inf
    idle = 0
    seen: list[tuple[float, float, bool]] = []  # per action: the errors to the goal, slow or not
    places: list[np.ndarray] = []  # per action: where the grip site was
    steps = 0
    while True:
        if scene.over():
            return steps, "over"
        p, r = scene.site_pose_libero()
        v, w = scene.tcp_velocity()
        e_goal_p = float(np.linalg.norm(goal_p - p))
        e_goal_r = float(np.linalg.norm(rotvec(goal_r @ r.T)))
        at_rest = float(np.linalg.norm(v)) < REST_MPS and float(np.linalg.norm(w)) < REST_RADPS
        if e_goal_p < SETTLE_M and e_goal_r < SETTLE_RAD and at_rest:
            return steps, "reached"
        idle = 0 if (e_goal_p < least_p - PROGRESS_M or e_goal_r < least_r - PROGRESS_RAD) else idle + 1
        slow = float(np.linalg.norm(v)) < SLOW_MPS and float(np.linalg.norm(w)) < SLOW_RADPS
        seen.append((e_goal_p, e_goal_r, slow))
        places.append(np.array(p, dtype=float))
        if len(seen) > STALL_ACTIONS:
            then_p, then_r, _ = seen[-1 - STALL_ACTIONS]
            held = all(was_slow for _, _, was_slow in seen[-STALL_ACTIONS:])
            if held and e_goal_p > then_p - PROGRESS_M and e_goal_r > then_r - PROGRESS_RAD:
                return steps, "stopped"
        if len(seen) > STILL_ACTIONS:
            then_p, then_r, _ = seen[-1 - STILL_ACTIONS]
            still = float(np.linalg.norm(places[-1] - places[-1 - STILL_ACTIONS])) < STILL_M
            if still and e_goal_p > then_p - PROGRESS_M and e_goal_r > then_r - PROGRESS_RAD:
                return steps, "stopped"
        if idle >= HELD_ACTIONS:
            return steps, "stopped"
        least_p, least_r = min(least_p, e_goal_p), min(least_r, e_goal_r)
        if steps >= max_actions:
            return steps, "limit"
        # the carrot: a couple of waypoints beyond the nearest one ahead
        best, best_d = near, math.inf
        for j in range(near, len(path)):
            d = float(np.linalg.norm(path[j][0] - p)) + 0.1 * float(
                np.linalg.norm(rotvec(path[j][1] @ r.T))
            )
            if d < best_d:
                best, best_d = j, d
        near = best
        ahead = min(near + LOOKAHEAD, len(path) - 1)
        cp, cr = path[ahead]
        e_p = cp - p
        e_r = rotvec(cr @ r.T)
        offsets = np.concatenate(
            [
                np.clip((e_p - LEAD_S * v) / SPAN_M, -1.0, 1.0),
                np.clip((e_r - LEAD_S * w) / SPAN_RAD, -ROT_CAP, ROT_CAP),
            ]
        )
        posture = None if postures is None else postures[ahead]
        if not _act(session, offsets, grip, posture):
            return steps, "over"
        steps += 1


def hold(session: Session, grip: float, actions: int) -> int:
    """Hold the grip site where it is for up to ``actions`` native actions (a gripper stroke)."""

    pose = session.scene.tcp_pose()
    done = 0
    for _ in range(actions):
        used, outcome = servo(session, [pose], grip, max_actions=1)
        done += used
        if outcome == "over":
            break
        if used == 0:  # already at rest there: one plain action
            if not _act(session, np.zeros(6), grip):
                break
            done += 1
    return done


# ---------------------------------------------------------------------------
# planning (the scene's own inverse kinematics)
# ---------------------------------------------------------------------------


def _pose(xyz: Sequence[float], angles: Sequence[float]) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rk.orientation(*angles)
    t[:3, 3] = [float(v) for v in xyz]
    return t


def _summary(pose: np.ndarray) -> dict[str, Any]:
    pitch, yaw, roll = rk.angles(pose[:3, :3])
    return {
        "xyz": [round(float(v), 4) for v in pose[:3, 3]],
        "pitch": round(pitch, 1),
        "yaw": round(yaw, 1),
        "roll": round(roll, 1),
    }


def _unreachable(res: Any) -> str:
    return (
        f"out of reach: the closest pose the arm can take is {res.pos_err_m:.3f} m and "
        f"{res.rot_err_deg:.0f} deg away"
    )


def _line(start: np.ndarray, goal: np.ndarray) -> list[np.ndarray]:
    """Waypoints every LINE_STEP_M / LINE_STEP_DEG on the straight line (the goal last)."""

    dist = float(np.linalg.norm(goal[:3, 3] - start[:3, 3]))
    turn = rk.rotation_error(start[:3, :3], goal[:3, :3])
    n = max(1, math.ceil(dist / LINE_STEP_M), math.ceil(turn / LINE_STEP_DEG))
    out = []
    for i in range(1, n + 1):
        t = i / n
        w = np.eye(4)
        w[:3, :3] = rk.slerp(start[:3, :3], goal[:3, :3], t)
        w[:3, 3] = start[:3, 3] + (goal[:3, 3] - start[:3, 3]) * t
        out.append(w)
    return out


Plan = tuple[list[np.ndarray], list[np.ndarray], str | None]


def _line_plan(session: Session, q: np.ndarray, start: np.ndarray, goal: np.ndarray) -> Plan:
    """The line's waypoints and their joints, or why the arm cannot follow it (a waypoint out of
    reach, or one that takes part of the arm into the table)."""

    kin = session.scene.kin
    ways = _line(start, goal)
    seed = np.asarray(q, dtype=float)
    joints = []
    for way in ways:
        res = kin.solve(way, seed, rest=session.scene.start_joints)
        if not res.ok:
            return [], [], "the straight line leaves the arm's reach"
        if kin.clearance_violations(res.q):
            return [], [], "the straight line takes part of the arm into the table"
        seed = res.q
        joints.append(res.q)
    return ways, joints, None


def _swing_plan(session: Session, q: np.ndarray, q_goal: np.ndarray) -> Plan:
    """The poses (and joints) of a straight joint-space swing from ``q`` to ``q_goal``, or why it
    hits the table."""

    kin = session.scene.kin
    a, b = np.asarray(q, dtype=float), np.asarray(q_goal, dtype=float)
    n = max(1, math.ceil(float(np.max(np.abs(b - a))) / JOINT_STEP_RAD))
    out, joints = [], []
    for i in range(1, n + 1):
        qi = a + (b - a) * (i / n)
        if kin.clearance_violations(qi):
            return [], [], "the joint-space swing to this pose passes through the table"
        out.append(kin.fk(qi))
        joints.append(qi)
    return out, joints, None


def _plan(
    session: Session, q: np.ndarray, start: np.ndarray, target: np.ndarray, path: str
) -> tuple[list[np.ndarray], list[np.ndarray], str | None, str | None, str | None, np.ndarray | None, np.ndarray]:
    """(carrots, their joints, the path taken, why nothing can be done, a note, the solution's
    joints, the goal)."""

    kin = session.scene.kin
    res = kin.best_solution(target, q, extra_seeds=[session.scene.start_joints])
    near = res.pos_err_m <= NEAR_M and res.rot_err_deg <= NEAR_DEG
    if not res.ok and not near:
        return [], [], None, _unreachable(res), None, None, target
    if res.ok and res.collides:
        return [], [], None, "every solution puts part of the arm into the table", None, None, target
    note = None
    goal = target
    if not res.ok:
        goal = kin.fk(res.q)
        note = (
            f"the exact pose is out of reach; went to the closest one, {res.pos_err_m:.3f} m "
            f"and {res.rot_err_deg:.0f} deg from it"
        )
    if path in ("line", "auto"):
        ways, joints, why = _line_plan(session, q, start, goal)
        if why is None:
            return ways, joints, "line", None, note, joints[-1], goal
        if path == "line":
            return [], [], "line", why + " (the target itself is reachable: path='auto' swings)", None, None, goal
    ways, joints, why = _swing_plan(session, q, res.q)
    if why is not None:
        return [], [], "joint", why, None, None, goal
    return ways, joints, "joint", None, note, res.q, goal


def _alternatives(session: Session, q: np.ndarray, xyz: Sequence[float], want: tuple) -> list[str]:
    """Nearby poses that ARE reachable: a less steep pitch here, or this pose higher / lower."""

    kin = session.scene.kin

    def ok(p: Sequence[float], angles: Sequence[float]) -> bool:
        res = kin.best_solution(_pose(p, angles), q, extra_seeds=[session.scene.start_joints])
        return res.ok and not res.collides

    out = []
    pitch, yaw, roll = want
    for p in (60.0, 45.0, 30.0, 0.0):
        if p < pitch - 5.0 and ok(xyz, (p, yaw, roll)):
            out.append(f"pitch={p:.0f} at this position")
            break
    for dz in (-0.03, -0.06, -0.10, 0.03, 0.06):
        z = xyz[2] + dz
        if z > CANONICAL_TABLE_Z + 0.015 and ok((xyz[0], xyz[1], z), want):
            out.append(f"z={z:.3f} with this orientation")
            break
    return out


def _same_target(entry: dict[str, Any], xyz: Sequence[float], angles: Sequence[float]) -> bool:
    turn = max(abs((a - b + 180.0) % 360.0 - 180.0) for a, b in zip(entry["angles"], angles, strict=True))
    return math.dist(entry["target"], xyz) <= BLOCK_SAME_M and turn <= BLOCK_SAME_DEG


def repeated_block(
    session: Session, xyz: Sequence[float], angles: Sequence[float], start: Sequence[float] | None = None
) -> str | None:
    """Why a move to this pose is not started again: the last BLOCK_REPEATS moves to it were
    stopped short at the same place, and this one would set out from where one of them did (or
    from where they stopped).  None when it may be tried: a move to the same target from
    somewhere else is another approach.  ``start`` None (not known) counts as the same start."""

    for entry in session.blocked:
        if entry["count"] >= BLOCK_REPEATS and _same_target(entry, xyz, angles):
            stop = entry["stop"]
            origins = [*entry.get("starts", ()), stop]
            if start is not None and all(math.dist(o, start) > BLOCK_SAME_M for o in origins):
                continue
            return (
                f"not repeated: the last {entry['count']} moves to this target were stopped at the same "
                f"place, xyz=[{stop[0]:.3f}, {stop[1]:.3f}, {stop[2]:.3f}], {math.dist(stop, xyz):.3f} m "
                "short of it: something is in the way.  Go back along the path you came in on and come "
                "from another direction (a move to this target from another starting point is "
                "accepted), or work from where the arm stopped"
            )
    return None


def note_block(
    session: Session,
    xyz: Sequence[float],
    angles: Sequence[float],
    stop: Sequence[float],
    blocked: bool,
    start: Sequence[float] | None = None,
) -> None:
    """Keep count of the moves stopped short of one target at one place (``repeated_block``), and
    of where they set out from.  A move that is not stopped forgets its target; a different
    stopping place starts the count again."""

    entry = next((e for e in session.blocked if _same_target(e, xyz, angles)), None)
    if not blocked:
        if entry is not None:
            session.blocked.remove(entry)
        return
    stop = [float(v) for v in stop]
    starts = [] if start is None else [[float(v) for v in start]]
    if entry is None:
        session.blocked.append(
            {
                "target": [float(v) for v in xyz],
                "angles": [float(v) for v in angles],
                "stop": stop,
                "count": 1,
                "starts": starts,
            }
        )
        del session.blocked[:-8]
    elif math.dist(entry["stop"], stop) <= BLOCK_SAME_M:
        entry["count"] += 1
        entry["starts"] = [*entry.get("starts", ()), *starts][-4:]
    else:
        entry.update(stop=stop, count=1, starts=starts)


# ---------------------------------------------------------------------------
# the tools
# ---------------------------------------------------------------------------


def move_pose(
    session: Session,
    xyz: Sequence[float],
    arm: str = ARM,
    gripper: float = 0,
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    path: str = "auto",
) -> dict[str, Any]:
    """Move the grasp point to ``xyz`` with an orientation (degrees; None keeps the angle): the
    tool behind ``move_to`` (module docstring)."""

    error = _arm_error(arm)
    if error:
        return {"error": error}
    if path not in ("auto", "line", "joint"):
        return {"error": "path must be 'auto', 'line' or 'joint'"}
    try:
        xyz = [float(v) for v in xyz]
    except (TypeError, ValueError):
        return {"error": "xyz must be three numbers"}
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
        return {"error": "xyz must be three finite numbers"}
    scene = session.scene
    grip = _grip_value(session, gripper)
    q = scene.joints()
    start = scene.tcp_pose()
    cur = rk.angles(start[:3, :3])
    want = tuple(float(v) if v is not None else c for v, c in zip((pitch, yaw, roll), cur, strict=True))
    target = _pose(xyz, want)
    flipped = _pose(xyz, (want[0], want[1], want[2] + 180.0))
    # the fingers are interchangeable only while they hold nothing (RoboDojo's rule): open, not told
    # to close by this call, nor (keeping the command) by the last one
    empty = (
        scene.opening() >= OPEN_FOR_HALF_TURN
        and grip <= 0.0
        and not (grip == 0.0 and session.grip_command > 0)
    )
    options = []
    # a move already stopped twice at the same place is not planned again
    start_xyz = [float(v) for v in start[:3, 3]]
    first_why: str | None = repeated_block(session, xyz, want, start_xyz)
    for t in () if first_why else ((target, flipped) if empty else (target,)):
        ways, joints, taken, why, note, q_goal, goal = _plan(session, q, start, t, path)
        if why is None:
            travel = float(np.sum(np.abs(np.asarray(q_goal) - q)))
            options.append((note is not None, travel, ways, joints, taken, t, goal, note))
        elif first_why is None or first_why.startswith("out of reach"):
            first_why = why
    result: dict[str, Any] = {
        "arm": ARM,
        "target_xyz": [round(v, 4) for v in xyz],
        "target_angles": {"pitch": round(want[0], 1), "yaw": round(want[1], 1), "roll": round(want[2], 1)},
        "start_xyz": [round(float(v), 4) for v in start[:3, 3]],
        "steps_used": 0,
        "path": None,
    }
    if not options:
        if first_why and first_why.startswith("out of reach"):
            alts = _alternatives(session, q, xyz, want)
            first_why += (
                "; reachable instead: " + ", or ".join(alts)
                if alts
                else "; nothing close is reachable either: move the object or come from another side"
            )
        now = _summary(start)
        result.update(
            final_xyz=now["xyz"],
            final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
            dist_to_target_m=round(float(np.linalg.norm(start[:3, 3] - np.asarray(xyz))), 4),
            orientation_error_deg=round(rk.rotation_error(start[:3, :3], target[:3, :3]), 1),
            reached=False,
            ik_error=first_why,
        )
        return result
    _near, _travel, ways, joints, taken, chosen, goal, note = min(options, key=lambda o: (o[0], o[1]))
    result["path"] = taken
    if chosen is flipped:
        half = (
            "took the pose turned half a turn about the pointing direction (the empty "
            "fingers are interchangeable): yaw / roll read 180 off"
        )
        note = f"{note}; {half}" if note else half
    if note:
        result["note"] = note
    steps, outcome = servo(session, ways, grip, postures=joints)
    now_pose = scene.tcp_pose()
    now = _summary(now_pose)
    dist = float(np.linalg.norm(now_pose[:3, 3] - np.asarray(xyz)))
    # measure against the orientation asked (or its half turn), not the near pose taken instead
    turn = rk.rotation_error(now_pose[:3, :3], chosen[:3, :3])
    result.update(
        final_xyz=now["xyz"],
        final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
        dist_to_target_m=round(dist, 4),
        orientation_error_deg=round(turn, 1),
        reached=bool(dist <= ARRIVE_M and turn <= ARRIVE_DEG),
        steps_used=steps,
        ik_error=None,
    )
    goal_gap = float(np.linalg.norm(now_pose[:3, 3] - goal[:3, 3]))
    if outcome in ("stopped", "limit") and (
        goal_gap > ARRIVE_M or rk.rotation_error(now_pose[:3, :3], goal[:3, :3]) > ARRIVE_DEG
    ):
        result["blocked"] = (
            f"the motion ran out of its native actions ({MAX_MOTION_ACTIONS} at most for one move) "
            f"{goal_gap:.3f} m short of where it was going"
            if outcome == "limit"
            else "the arm stopped short of the planned pose: something is in the way"
        )
    note_block(session, xyz, want, now["xyz"], outcome == "stopped" and "blocked" in result, start_xyz)
    return result


def descent_floor(
    session: Session,
    xyz: Sequence[float],
    arm: str = ARM,
    up_m: float = 0.0,
    from_xyz: Sequence[float] | None = None,
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    path: str = "line",
) -> dict[str, Any]:
    """The lowest height from ``xyz`` up to ``up_m`` above it that ``move_pose`` would accept for
    this pose, asked without moving: the planner's own answer (``_plan``: reach, the table check,
    the line or the swing), so a caller can go to a height the arm may take instead of being
    refused at one it may not.

    ``from_xyz`` is where the move would start (the same orientation; the hand's present place
    when None); the angles are ``move_pose``'s (None keeps the hand's).  The pose turned half a
    turn about the pointing direction counts too, as it does for an empty hand.  ``admitted_z`` is
    the height (``xyz[2]`` itself when that is accepted), None when none up to the limit is;
    ``ik_error`` what the planner says of ``xyz`` itself."""

    error = _arm_error(arm)
    if error:
        return {"error": error}
    if path not in ("auto", "line", "joint"):
        return {"error": "path must be 'auto', 'line' or 'joint'"}
    try:
        xyz = [float(v) for v in xyz]
        start_xyz = None if from_xyz is None else [float(v) for v in from_xyz]
        up_m = max(0.0, float(up_m))
    except (TypeError, ValueError):
        return {"error": "xyz and from_xyz must be three numbers, up_m a number"}
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz) or not math.isfinite(up_m):
        return {"error": "xyz must be three finite numbers"}
    scene = session.scene
    kin = scene.kin
    q = scene.joints()
    start = scene.tcp_pose()
    cur = rk.angles(start[:3, :3])
    want = tuple(float(v) if v is not None else c for v, c in zip((pitch, yaw, roll), cur, strict=True))
    turned = (want[0], want[1], want[2] + 180.0)

    def why_not(z: float) -> str | None:
        first: str | None = None
        for angles in (want, turned):
            q_from, pose_from = q, start
            if start_xyz is not None:
                pose_from = _pose(start_xyz, angles)
                res = kin.best_solution(pose_from, q, extra_seeds=[scene.start_joints])
                if not res.ok:
                    first = first or _unreachable(res)
                    continue
                q_from = res.q
            why = _plan(session, q_from, pose_from, _pose((xyz[0], xyz[1], z), angles), path)[3]
            if why is None:
                return None
            first = first or why
        return first

    asked = why_not(xyz[2])
    out: dict[str, Any] = {
        "arm": ARM,
        "xyz": [round(v, 4) for v in xyz],
        "admitted_z": round(xyz[2], 4) if asked is None else None,
        "ik_error": asked,
    }
    if asked is None or up_m <= 0.0:
        return out
    step = max(FLOOR_STEP_M, up_m / FLOOR_PROBES)
    for k in range(1, math.ceil(up_m / step - 1e-9) + 1):
        z = min(xyz[2] + k * step, xyz[2] + up_m)
        if why_not(z) is None:
            out["admitted_z"] = round(z, 4)
            break
    return out


def grip(session: Session, arm: str = ARM, gripper: float = 1, opening: float | None = None) -> dict[str, Any]:
    """Close (1) or open (-1) the gripper until the fingers stop; ``opening`` (0..1, with an open
    command only) opens to that reading instead of all the way."""

    error = _arm_error(arm)
    if error:
        return {"error": error}
    try:
        command = float(gripper)
    except (TypeError, ValueError):
        command = 0.0
    if command not in (1.0, -1.0):
        return {"error": "gripper must be 1 (close) or -1 (open)"}
    if opening is not None:
        try:
            opening = float(opening)
        except (TypeError, ValueError):
            return {"error": "opening must be a number between 0 and 1"}
        if command > 0 or not 0.0 < opening <= 1.0:
            return {"error": "opening is for an open command, between 0 (excluded) and 1"}
    scene = session.scene
    before = scene.opening()
    goal = 1.0 if opening is None else float(opening)
    steps = _stroke(session, command, opening)
    retried = False
    if command < 0 and not scene.over() and before < goal - OPEN_LEAD and abs(scene.opening() - before) < GRIP_MOVED:
        # the open command ended with the fingers where they were: once more
        steps += _stroke(session, command, opening)
        retried = True
    measured = scene.opening()
    if abs(measured - before) >= GRIP_MOVED:
        session.blocked.clear()  # fingers that moved change what is in the arm's way
    closing = command > 0
    stalled = bool(not closing and measured < min(goal, GRIP_FULL_OPEN) - OPEN_LEAD)
    holding = bool(closing and measured > HOLD_MIN_OPENING)
    width = GRIP_ZERO_M + GRIP_SPAN_M * measured if holding else 0.0
    status = _status(session)
    return {
        "arm": ARM,
        "gripper": "closed" if closing else "open",
        "opening": round(measured, 3),
        "opening_before": round(before, 3),
        "holding": holding,
        "width_m": round(width, 4) if closing else None,
        "steps_used": steps,
        "status": {k: status[k] for k in ("step", "step_limit") if k in status},
        # an open that ends short of the opening asked: something holds the fingers or is wedged
        # between them
        **({} if closing else {"stalled": stalled, "released": not stalled}),
        **({"retried": True} if retried else {}),
    }


def _stroke(session: Session, command: float, opening: float | None) -> int:
    """One gripper stroke at the grip site's present pose: the native actions it took (the rule
    of its end is with GRIP_STILL)."""

    scene = session.scene
    start = last = scene.opening()
    pose = scene.tcp_pose()
    partial_open = opening is not None and opening < 1.0
    value = 1.0 if command > 0 else -1.0
    # fingers already at the end of the commanded stroke have nothing to answer late
    at_end = start <= HOLD_MIN_OPENING if command > 0 else (not partial_open and start >= GRIP_FULL_OPEN)
    least = GRIP_STILL_ACTIONS if at_end else GRIP_MIN_ACTIONS
    steps = still = 0
    moved = False
    for _ in range(GRIP_MAX_ACTIONS):
        if scene.over():
            break
        if partial_open and scene.opening() >= float(opening) - OPEN_LEAD:
            value = 0.0  # hold the command: the fingers finish their way to it
        used, outcome = servo(session, [pose], value, max_actions=1)
        if used == 0 and outcome != "over":
            if not _act(session, np.zeros(6), value):
                break
            used = 1
        steps += used
        if outcome == "over":
            break
        now = scene.opening()
        still = still + 1 if abs(now - last) < GRIP_STILL else 0
        moved = moved or abs(now - start) >= GRIP_MOVED
        if still >= GRIP_STILL_ACTIONS and (moved or steps >= least):
            break
        last = now
    if value == 0.0:
        session.grip_command = -1.0  # what was last commanded was an open
    return steps


def home(session: Session, arm: str = "both") -> dict[str, Any]:
    """Back to the joints the episode started with (module docstring): the tool behind ``home``."""

    if arm not in (*ARMS, "both"):
        return {"error": f"arm must be one of {(*ARMS, 'both')} (this robot has one arm, {ARM!r}), got {arm!r}"}
    scene = session.scene
    kin = scene.kin
    q0 = np.asarray(scene.start_joints, dtype=float)
    # Open fingers are interchangeable: the start pose with the hand's last joint half a turn on
    # is the same pose of the same gripper (``move_pose`` takes it for an empty hand too).  Go to
    # whichever is nearer, and measure the error to that one.
    half_turn = False
    limits = getattr(kin, "limits", None)
    if limits is not None and scene.opening() >= OPEN_FOR_HALF_TURN and session.grip_command <= 0:
        lo, hi = (float(v) for v in limits[6])
        now7 = float(scene.joints()[6])
        for turn in (math.pi, -math.pi):
            if lo <= q0[6] + turn <= hi and abs(now7 - (q0[6] + turn)) < abs(now7 - q0[6]) - 1e-9:
                q0 = q0.copy()
                q0[6] += turn
                half_turn = True
                break
    home_pose = kin.fk(q0)

    def error_of() -> float:
        return float(np.max(np.abs(scene.joints() - q0)))

    def arrived() -> bool:
        error = error_of()
        if error <= HOME_TOL_RAD:
            return True
        if error > HOME_HOLD_RAD:
            return False
        pose = scene.tcp_pose()
        return bool(
            float(np.linalg.norm(pose[:3, 3] - home_pose[:3, 3])) <= ARRIVE_M
            and rk.rotation_error(pose[:3, :3], home_pose[:3, :3]) <= ARRIVE_DEG
        )

    steps = 0
    lifted: float | None = None
    reason: str | None = None
    if not arrived():
        pose = scene.tcp_pose()
        if pose[2, 3] < CANONICAL_TABLE_Z + HOME_LIFT_BELOW_TABLE:
            for dz in (HOME_LIFT_M, HOME_LIFT_M * 2 / 3, HOME_LIFT_M / 3):
                up = pose.copy()
                up[2, 3] += dz
                ways, joints, why = _line_plan(session, scene.joints(), pose, up)
                if why is None:
                    used, _ = servo(session, ways, 0.0, postures=joints)
                    steps += used
                    lifted = round(dz, 3)
                    break
        before = error_of()
        swing, joints, _why = _swing_plan(session, scene.joints(), q0)
        if not swing:  # the swing's poses pass the table: go straight to the start pose
            swing, joints = [home_pose], [q0]
        used, outcome = servo(session, swing, 0.0, postures=joints, max_actions=HOME_MAX_ACTIONS)
        steps += used
        if outcome == "stopped" and not arrived():
            # no progress: something holds the arm.  Say so now instead of spending the settling
            # actions against it.
            reason = (
                "the swing made no progress: something holds the arm"
                if error_of() > before - PROGRESS_RAD
                else "the swing was stopped short: something is in the way"
            )
        else:
            # at the start pose the controller's null space settles the elbow: hold there while
            # that still gains, and no longer
            least, idle = error_of(), 0
            while error_of() > HOME_TOL_RAD and used < HOME_MAX_ACTIONS and not scene.over():
                more, outcome = servo(session, [home_pose], 0.0, postures=[q0], max_actions=1)
                if more == 0:
                    if not _act(session, np.zeros(6), 0.0):
                        break
                    more = 1
                used += more
                steps += more
                if outcome == "over":
                    break
                error = error_of()
                idle = 0 if error < least - PROGRESS_RAD else idle + 1
                least = min(least, error)
                if idle >= STALL_ACTIONS and arrived():
                    break
            if not arrived() and not scene.over():
                reason = f"the swing ran its {HOME_MAX_ACTIONS} actions: call home again to go on"
    error = error_of()
    out: dict[str, Any] = {
        "arm": arm,
        "reached": arrived(),
        "max_joint_error_rad": round(error, 4),
        "steps_used": steps,
    }
    if lifted:
        out["lifted_m"] = {ARM: lifted}
    if half_turn:
        out["note"] = (
            "home with the hand turned half a turn about its pointing direction (the open fingers "
            "are interchangeable): the error is measured to that pose"
        )
    if reason and not out["reached"]:
        out["reason"] = reason
    return out


# -- perception -----------------------------------------------------------------------------------


def _camera_error(camera: Any) -> str | None:
    if camera in CAMERAS:
        return None
    return f"camera must be one of {tuple(CAMERAS)}, got {camera!r}"


def _segmented(session: Session, text_prompt: Any, camera: str, min_score: float):
    if not isinstance(text_prompt, str) or not text_prompt.strip():
        return None, {"error": "text_prompt must be a non-empty string"}
    error = _camera_error(camera)
    if error:
        return None, {"error": error}
    sam3 = session.sam3_client
    if sam3 is None:
        return None, {"error": "sam3_client not configured"}
    color = session.views()[camera]["color"]
    return sam3.segment(color, text_prompt=text_prompt, min_score=float(min_score)), None


def segment(session: Session, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2) -> dict[str, Any]:
    """Segment an object by text in the current image of ``camera`` (SAM3)."""

    res, error = _segmented(session, text_prompt, camera, min_score)
    if error is not None:
        return error
    if not res.found:
        return {"camera": camera, "found": False, "text_prompt": text_prompt}
    mask = np.asarray(res.mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    count = int(rows.size)
    return {
        "camera": camera,
        "found": True,
        "text_prompt": text_prompt,
        "score": round(float(res.score), 3) if res.score is not None else None,
        "box_px": [float(v) for v in res.box] if getattr(res, "box", None) is not None else None,
        "mask_shape": list(mask.shape),
        "mask_moments": [count, int(rows.sum()), int(cols.sum())],
        "centroid_rc": [int(rows.sum()) // count, int(cols.sum()) // count] if count else None,
    }


def back_project(session: Session, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
    """The world point a pixel shows, through the depth image (RoboDojo's depth answer)."""

    error = _camera_error(camera)
    if error:
        return {"error": error}
    view = session.views()[camera]
    depth = np.asarray(view["depth"])
    h, w = int(depth.shape[0]), int(depth.shape[1])
    row, col = int(row), int(col)
    if not (0 <= row < h and 0 <= col < w):
        return {"error": f"pixel out of range: row 0..{h - 1}, col 0..{w - 1}"}
    d = float(depth[row, col])
    if not math.isfinite(d) or d <= 0:
        return {"error": f"invalid depth at pixel: {d}"}
    xyz = session.world(camera)[row, col]
    return {
        "camera": camera,
        "pixel": [row, col],
        "depth_m": round(d, 4),
        "world_xyz": [round(float(v), 4) for v in xyz],
    }


def locate(session: Session, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2) -> dict[str, Any]:
    """Segment an object by text and measure it in 3D from the camera's depth."""

    import os
    if os.environ.get("P2_SPATIAL") == "1" and isinstance(text_prompt, str):
        from ..grounding import relation, resolve
        if relation(text_prompt):
            if _camera_error(camera):
                return {"error": _camera_error(camera)}
            found = resolve(session, camera, text_prompt, min_score, _measure_pose)
            # the pose type has no field for these: the grounding report carries them (and logs them)
            if isinstance(found.get("grounding"), dict) and isinstance(found.get("measured"), dict):
                found["grounding"]["measured"] = found["measured"]
            return found
    res, error = _segmented(session, text_prompt, camera, min_score)
    if error is not None:
        return error
    if not res.found:
        return {"camera": camera, "found": False, "text_prompt": text_prompt}
    return _measure_pose(session, camera, text_prompt, res)


def _measure_pose(session, camera, text_prompt, res):
    mask = np.asarray(res.mask, dtype=bool)
    summary = sight.mask_summary(mask)
    out: dict[str, Any] = {
        "camera": camera,
        "found": True,
        "text_prompt": text_prompt,
        "score": round(float(res.score), 3),
        "area_px": summary["area_px"],
        "centroid_rc": summary["centroid_rc"],
    }
    view = session.views()[camera]
    eye = np.asarray(view["extrinsic_matrix"], dtype=float)[:3, 3]
    # against the surface the object stands on (the table plane unless the depth around the mask
    # shows a raised one); ``measured`` is what the measurement can be audited by
    geo, info, extra = sight.measure_on_support(
        mask, session.world(camera), CANONICAL_TABLE_Z, drop=session.robot_pixels(camera), eye=eye
    )
    if info.get("robot_px_fraction"):
        out["robot_px_fraction"] = round(float(info["robot_px_fraction"]), 3)
    out["measured"] = extra
    if geo is None:
        out["geometry_error"] = info.get("error") or "too few points above the table (flat, far or hidden)"
        return out
    out.update(geo)
    for key in ("support_z", "elevation_m", "hollow_m"):
        if key in extra:
            out[key] = extra[key]
    notes = [info["note"]] if info.get("note") else []
    if "elevation_m" in extra:
        notes.append(
            f"stands on a surface {extra['elevation_m']:.3f} m above the table: height_m is measured from it"
        )
    if notes:
        out["measure_note"] = "; ".join(notes)
    return out


def clearance(
    session: Session,
    xyz: Sequence[float],
    camera: str = "cam_head",
    below_m: float = 0.01,
    skip_m: float = CLEAR_SKIP_M,
    ignore_xyz: Sequence[float] | None = None,
    ignore_m: float = 0.0,
) -> dict[str, Any]:
    """The free space around a point, from the camera's depth: what a hand has to come through.

    ``above_m`` is the height of the lowest surface seen straight above the point (in a column
    of CLEAR_RADIUS_M, from CLEAR_SKIP_M up), None when nothing is seen there.  ``sides`` gives,
    for CLEAR_SIDES headings around the point, how far a level corridor of that half-width (from
    ``below_m`` under the point to CLEAR_RADIUS_M over it, starting ``skip_m`` out) runs before
    the first surface seen, at most CLEAR_REACH_M: ``direction`` is the heading away from the
    point, ``entry_yaw`` the ``yaw`` of a gripper that comes in along it.  The robot's own pixels
    do not count, nor what is within ``ignore_m`` of ``ignore_xyz`` (what the hand holds).  A camera measures the surfaces it sees: what is hidden reads as free."""

    error = _camera_error(camera)
    if error:
        return {"error": error}
    try:
        point = np.asarray([float(v) for v in xyz], dtype=float)
    except (TypeError, ValueError):
        return {"error": "xyz must be three numbers"}
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        return {"error": "xyz must be three finite numbers"}
    world = np.asarray(session.world(camera), dtype=float)
    keep = np.all(np.isfinite(world), axis=-1) & ~np.asarray(session.robot_pixels(camera), dtype=bool)
    seen = world[keep]
    if ignore_xyz is not None and ignore_m > 0:
        seen = seen[np.linalg.norm(seen - np.asarray(ignore_xyz, dtype=float), axis=1) > float(ignore_m)]
    d = seen - point
    flat = np.hypot(d[:, 0], d[:, 1])

    def nearest(values: np.ndarray) -> float | None:
        """The distance of the nearest obstacle: the CLEAR_MIN_POINTS-th point, not a stray one."""

        if values.size < CLEAR_MIN_POINTS:
            return None
        return float(np.partition(values, CLEAR_MIN_POINTS - 1)[CLEAR_MIN_POINTS - 1])

    above = nearest(d[(flat < CLEAR_RADIUS_M) & (d[:, 2] > CLEAR_SKIP_M), 2])
    level = (d[:, 2] > -float(below_m)) & (d[:, 2] < CLEAR_RADIUS_M)
    sides = []
    for i in range(CLEAR_SIDES):
        angle = 2.0 * math.pi * i / CLEAR_SIDES
        ux, uy = math.cos(angle), math.sin(angle)
        along = d[:, 0] * ux + d[:, 1] * uy
        across = np.abs(d[:, 1] * ux - d[:, 0] * uy)
        hit = nearest(along[level & (across < CLEAR_RADIUS_M) & (along > float(skip_m)) & (along < CLEAR_REACH_M)])
        sides.append(
            {
                "direction": [round(ux, 3), round(uy, 3)],
                # a gripper pointing at the point from this side: its heading is -direction
                "entry_yaw": round(math.degrees(math.atan2(ux, -uy)), 1),
                "free_m": round(CLEAR_REACH_M if hit is None else hit, 3),
            }
        )
    return {
        "camera": camera,
        "xyz": [round(float(v), 4) for v in point],
        "above_m": None if above is None else round(above, 3),
        "sides": sides,
        "reach_m": CLEAR_REACH_M,
    }


def corridor_top(
    session: Session,
    start_xyz: Sequence[float],
    end_xyz: Sequence[float],
    camera: str = "cam_head",
    ignore_xyz: Sequence[float] | None = None,
    ignore_m: float = 0.0,
) -> dict[str, Any]:
    """The highest surface the camera's depth shows under a straight horizontal path: what a
    carried load has to pass over.

    ``top_z`` is the height of the highest surface within CLEAR_RADIUS_M of the segment from
    ``start_xyz`` to ``end_xyz`` (their heights are not used), the CLEAR_MIN_POINTS-th highest
    point, not a stray one; None when too few points are seen there.  The robot's own pixels do
    not count, nor what is within ``ignore_m`` of ``ignore_xyz`` (what the hand holds).  A camera
    measures the surfaces it sees: what is hidden is not in the answer."""

    error = _camera_error(camera)
    if error:
        return {"error": error}
    try:
        a = np.asarray([float(v) for v in start_xyz], dtype=float)
        b = np.asarray([float(v) for v in end_xyz], dtype=float)
    except (TypeError, ValueError):
        return {"error": "start_xyz and end_xyz must be three numbers each"}
    if a.shape != (3,) or b.shape != (3,) or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return {"error": "start_xyz and end_xyz must be three finite numbers each"}
    world = np.asarray(session.world(camera), dtype=float)
    keep = np.all(np.isfinite(world), axis=-1) & ~np.asarray(session.robot_pixels(camera), dtype=bool)
    seen = world[keep]
    if ignore_xyz is not None and ignore_m > 0:
        seen = seen[np.linalg.norm(seen - np.asarray(ignore_xyz, dtype=float), axis=1) > float(ignore_m)]
    run = b[:2] - a[:2]
    length = float(np.hypot(*run))
    d = seen[:, :2] - a[:2]
    if length > 1e-6:
        along = np.clip((d @ run) / length**2, 0.0, 1.0)
        d = d - along[:, None] * run
    heights = seen[np.hypot(d[:, 0], d[:, 1]) < CLEAR_RADIUS_M, 2]
    top = None
    if heights.size >= CLEAR_MIN_POINTS:
        top = float(np.partition(heights, heights.size - CLEAR_MIN_POINTS)[heights.size - CLEAR_MIN_POINTS])
    return {
        "camera": camera,
        "top_z": None if top is None else round(top, 4),
        "length_m": round(length, 4),
        "points": int(heights.size),
    }


clearance._readonly = True  # type: ignore[attr-defined]
corridor_top._readonly = True  # type: ignore[attr-defined]
descent_floor._readonly = True  # type: ignore[attr-defined]
segment._readonly = True  # type: ignore[attr-defined]
back_project._readonly = True  # type: ignore[attr-defined]
locate._readonly = True  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# the toolkit and the backend
# ---------------------------------------------------------------------------

STATEFUL = frozenset({"move_pose", "grip", "home"})


class LiberoToolkit:
    """The robot's tools over a :class:`.libero_scene.LiberoScene`, with the steps they record
    (the envelope :class:`.robodojo_native.NativeToolkit` gives RoboDojo's robot)."""

    #: Every native action of the episode, one JSON list a line (the action's 7 numbers, then the
    #: 7 joints of the controller's posture it ran with): what a fresh scene of the same cell
    #: replays to come back to this state (``replay``: the recovery from a crashed simulator).
    ACTIONS_FILE = "native_actions.jsonl"

    def __init__(
        self,
        scene: LiberoScene,
        sam3_client: Any,
        out_dir: Path,
        *,
        replay: Sequence[Sequence[float]] | None = None,
    ) -> None:
        self.scene = scene
        self.session = Session(scene, sam3_client)
        self.state = Steps(out_dir)
        self._lock = threading.Lock()
        self._actions_path = Path(out_dir) / self.ACTIONS_FILE
        if replay:
            scene.replay(replay)
        self._logged = 0
        self._log_actions()
        self._tools: dict[str, Callable[..., dict[str, Any]]] = {
            "move_pose": partial(move_pose, self.session),
            "grip": partial(grip, self.session),
            "home": partial(home, self.session),
            "locate": partial(locate, self.session),
            "back_project": partial(back_project, self.session),
            "segment": partial(segment, self.session),
            "clearance": partial(clearance, self.session),
            "corridor_top": partial(corridor_top, self.session),
            "descent_floor": partial(descent_floor, self.session),
        }
        self.state.record(observation(self.session), self._status())

    def _status(self) -> dict[str, Any]:
        return self.scene.status()

    def _log_actions(self) -> None:
        import json

        new = self.scene.actions[self._logged :]
        if new or not self._actions_path.exists():
            with self._actions_path.open("a", encoding="utf-8") as handle:
                for a in new:
                    handle.write(json.dumps([round(float(v), 9) for v in a]) + "\n")
        self._logged = len(self.scene.actions)

    def _envelope(self, step: int, tool: str | None, payload: dict[str, Any]) -> dict[str, Any]:
        index = self.state.index(step)
        record = self.state.records[index]
        return {
            "step": index,
            "task_language": record["instruction"],
            "terminated": False,
            "truncated": record["truncated"],
            "budget": budget(self.scene),
            "state": {
                "state": record["state"],
                "instruction": record["instruction"],
                "cameras": record["cameras"],
            },
            "log": {"tool": tool, "result": payload},
        }

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        """Run one tool; a state-changing one answers with the step it recorded."""

        kwargs = dict(input_dict or {})
        if name == "view_env_state":
            try:
                return self._envelope(int(kwargs.get("step", -1)), name, {})
            except IndexError as exc:
                return {"error": str(exc)}
        handler = self._tools.get(name)
        if handler is None:
            return {"error": f"this LIBERO host has no tool {name!r}"}
        with self._lock:
            try:
                payload = handler(**kwargs)
            except Cancelled:
                payload = {"interrupted": True, "code": "tool_cancelled"}
            except TypeError as exc:
                return {"error": f"{name}: {exc}"}
            if name not in STATEFUL:
                return payload
            self._log_actions()
            if "error" not in payload:
                # budget awareness: every state-changing result says what is left to act with
                left = budget(self.scene)
                payload.setdefault("steps_left", left["steps_left"])
                payload.setdefault("step_limit", left["step_limit"])
            step = self.state.record(observation(self.session), self._status())
            return self._envelope(step, name, payload)

    def solved(self) -> bool:
        return bool(self.scene.solved)

    def episode_over(self) -> bool:
        return bool(self.scene.over())

    def conclude(self) -> None:
        """The policy has finished: LIBERO judged the scene after every native action already (the
        evaluator protocol), or judges it now (``finish``: :meth:`.libero_scene.LiberoScene.conclude`)."""

        self.scene.conclude()

    def episode_record(self) -> dict[str, Any]:
        """When LIBERO's predicate first held: native actions taken then (None: never)."""

        return {"first_solved_step": self.scene.first_solved_step}

    def cancel_active_and_wait(self) -> None:
        self.session.cancelled.set()

    def close(self) -> None:
        self.session.cancelled.set()
        self.scene.close()


class LiberoBackend:
    """A :class:`LiberoToolkit` as a :class:`pyrualean.Backend`."""

    def __init__(self, toolkit: LiberoToolkit) -> None:
        self._toolkit = toolkit

    @property
    def toolkit(self) -> LiberoToolkit:
        return self._toolkit

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> Any:
        return self._toolkit.execute_tool(name, input_dict)

    def conclude(self) -> None:
        self._toolkit.conclude()

    def episode_record(self) -> dict[str, Any]:
        return self._toolkit.episode_record()

    def solved(self) -> bool:
        return self._toolkit.solved()

    def episode_over(self) -> bool:
        return self._toolkit.episode_over()

    def artifact(self, name: str, step: int = -1) -> bytes:
        return self._toolkit.state.load_bytes(name, step=step)

    def env_steps(self) -> int | None:
        return int(self._toolkit.scene.steps)

    def cancel(self) -> None:
        self._toolkit.cancel_active_and_wait()


__all__ = [
    "ARMS",
    "GRIPPER_KIND",
    "GRIP_MAX_M",
    "GRIP_SPAN_M",
    "GRIP_ZERO_M",
    "HOME_MAX_ACTIONS",
    "HOME_TOL_RAD",
    "LiberoBackend",
    "LiberoToolkit",
    "Session",
    "back_project",
    "budget",
    "clearance",
    "corridor_top",
    "descent_floor",
    "grip",
    "home",
    "locate",
    "move_pose",
    "note_block",
    "observation",
    "raw_state",
    "repeated_block",
    "segment",
    "servo",
]
