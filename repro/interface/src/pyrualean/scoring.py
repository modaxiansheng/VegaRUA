# Modified for the anonymous study and offline replay. See NOTICE and SOURCES.json.
# SPDX-License-Identifier: Apache-2.0
"""Which simulator object each pick went to: a record for the evaluation of LIBERO runs.

Simulator-privileged. play.py starts it, keeps the record under "scoring" in result.json and hands
nothing of it to anybody else: the tools only call doubt(), pick() and held(), which return nothing
the caller's result is made from, no message holds any of it, and it hangs on no object the agent's
code can reach (this module's own variable). A failure here is recorded and changes nothing. What
due() returns goes back into doubt() and nowhere else.

A scene whose goal or instruction is not that of its own BDDL file gets no record: LIBERO-PRO's parser
takes some file of libero_10 in place of one it cannot read, and says so only on stdout; its suites take
the instruction from the file's name where they fail to read the file's, and do not say so.

record:
  objects        the names of the scene's objects and fixtures; fixtures: those that are fixtures
  instruction    the task's instruction as the scene has it
  goal           the task's goal predicates as the BDDL file gives them
  goal_objects   the thing each of them is about (its first argument, a region by its owner)
  held_at_start  per predicate, whether it held before the first action (the stove that is already on)
  doubts         every locate reported to the agent as doubtful: step, query, camera, reason,
                 about_order (the reason speaks of the list's order), unplaced (goal objects whose
                 predicate does not hold yet), shown (candidates as listed: label, object, distance;
                 the label is the index or the name; the nearest body's origin names a movable
                 object reliably, a part of a large fixture less so, and it is the nearest however
                 far away: doubt_report.py sets the limits), flags (per entry as listed: "demoted",
                 "outside_reach"), tool (the labels in the tool's own order; the first is the
                 returned pose), looks (entries that carry a description), pictures ("attached";
                 "failed": they should have been; "due": this condition has none, "show" would
                 have; "skipped": the question by sight does not fit, so no condition has any;
                 "none": raised after the question, or fewer than two outlines), measured (per entry
                 as listed, see below)
                 two (since v5): the tool's own first and second candidate before P2_DOUBT_TOOL touched
                 them, [object, distance] each; None at the doubts where that switch does nothing
  picks          every pick, refused or not: step, doubts_before, tool, refused, object and distance_m (nearest
                 to the pose used), near (the three nearest), unplaced, holding (after an accepted
                 pick), and, when the pose is of a doubt: doubt (its index), label, position (in
                 the list as shown), rank (in the tool's order), default (the pose the tool
                 returned was passed, not a candidate; None: its numbers were, which are its first
                 candidate's too), matched ("same" object, "copy" of the report, or by "place").
                 A pose of a doubt that lies at none of its entries has doubt and matched "moved" only
  errors
measured, of a pose: what tells a fixture from the thing standing on it, whose origin is often the
nearer one: at (centre x, y, z and top), size (length, width, height as measured; None where the pose
has none), box (lowest and highest corner of the shapes of the object it was given, where it is now),
fixture (the fixture whose shapes come nearest to the centre, and how near; 0 is inside). None where
the scene gives no shapes. doubt_report.py decides from it; the object stays the nearest body.
"""
import json
import math
import os
from pathlib import Path
import re

VERSION = "scoring-v5"
SAME_M = .002       # a pose built from a candidate's numbers is that candidate
MOVED_M = .05       # a pose that keeps a report but was shifted less than this is still its nearest entry
FLAGS = ("demoted", "outside_reach")

_now = None


def _get(pose, key):
    return pose.get(key) if isinstance(pose, dict) else getattr(pose, key, None)


def _at(pose):
    return [float(v) for v in (*_get(pose, "center_xyz"), _get(pose, "top_z"))]


def _text(report):
    """A report's candidates by content: a copy, or one that went through JSON, reads the same."""
    return json.dumps(report, default=str)


def goal_in(file):
    """The goal predicates of a BDDL file, read apart from LIBERO's own parser."""
    text = re.sub(r";.*", "", Path(file).read_text(encoding="utf-8")).lower()
    return [found.split() for found in re.findall(r"\(([^()]+)\)", text.partition("(:goal")[2])]


def instruction_in(file):
    """The instruction of a BDDL file, None without one."""
    found = re.search(r"\(:language\s+([^)]+)\)", Path(file).read_text(encoding="utf-8"))
    return found and found[1].strip()


def _points(model, kinds, g):
    """Points that span shape g, in its own frame: a mesh's outermost vertices (along some 400
    directions, right to a millimetre), else the corners of its box. None for a kind without a size
    (a plane)."""
    import numpy as np
    kind, size = int(model.geom_type[g]), np.asarray(model.geom_size[g], dtype=float)
    if kind == int(kinds.mjGEOM_MESH):
        mesh = int(model.geom_dataid[g])
        start = int(model.mesh_vertadr[mesh])
        points = np.array(model.mesh_vert[start:start + int(model.mesh_vertnum[mesh])], dtype=float)
        k = np.arange(400) + .5
        z, turn = 1 - 2*k/400, math.pi*(1 + 5**.5)*k
        ways = np.stack([np.sqrt(1 - z*z)*np.cos(turn), np.sqrt(1 - z*z)*np.sin(turn), z])
        return points[np.unique((points @ np.concatenate([ways, np.eye(3), -np.eye(3)], axis=1)).argmax(axis=0))]
    if kind == int(kinds.mjGEOM_SPHERE):
        half = [size[0]]*3
    elif kind in (int(kinds.mjGEOM_CAPSULE), int(kinds.mjGEOM_CYLINDER)):
        half = [size[0], size[0], size[1] + size[0]*(kind == int(kinds.mjGEOM_CAPSULE))]
    elif kind in (int(kinds.mjGEOM_BOX), int(kinds.mjGEOM_ELLIPSOID)):
        half = size
    else:
        return None
    return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half


class _Scorer:
    def __init__(self, scene):
        self.scene, self.rs, self.pid = scene, scene.rs, os.getpid()
        self.bodies = {str(name): int(body) for name, body in self.rs.obj_body_id.items()}
        self.goal = [[str(v) for v in state] for state in self.rs.parsed_problem["goal_state"]]
        file = getattr(scene, "bddl", None)
        if file is not None and goal_in(file) != self.goal:
            raise ValueError(f"the scene's goal {self.goal} is not that of {Path(file).name}")
        said = getattr(scene, "task_language", None)
        if file is not None and said is not None and instruction_in(file) != said:
            raise ValueError(f"the scene's instruction {said!r} is not that of {Path(file).name}")
        self.shapes = self.shapes_of(getattr(scene, "model", None))
        self.seen = []          # per doubt: (the reported candidates, their dicts as listed)
        self.record = dict(version=VERSION, objects=sorted(self.bodies),
                           fixtures=sorted(map(str, self.rs.fixtures_dict)), instruction=said, goal=self.goal,
                           goal_objects=[self.owner(s[1]) for s in self.goal],
                           held_at_start=[bool(self.rs._eval_predicate(s)) for s in self.rs.parsed_problem["goal_state"]],
                           doubts=[], picks=[], errors=[])

    def owner(self, name):
        """The object a goal argument belongs to: itself, or the owner of a region."""
        if name in self.bodies:
            return name
        owners = [n for n in self.bodies if name.startswith(n + "_")]
        if not owners:
            raise ValueError(f"goal argument {name!r} belongs to no object")
        return max(owners, key=len)

    def unplaced(self):
        return sorted({self.owner(s[1]) for s, state in zip(self.goal, self.rs.parsed_problem["goal_state"])
                       if not self.rs._eval_predicate(state)})

    def near(self, pose, count=1):
        at = [float(v) for v in _get(pose, "center_xyz")]
        rows = sorted((math.dist(at, [float(v) for v in self.scene.frame.point(self.scene.data.xpos[body])]), name)
                      for name, body in self.bodies.items())
        return [[name, round(gap, 4)] for gap, name in rows[:count]]

    def shapes_of(self, model):
        """{object: [(its shape, the points that span it)]}, or None."""
        if model is None:
            return None
        owners, out = {body: name for name, body in self.bodies.items()}, {name: [] for name in self.bodies}
        for g in range(model.ngeom):
            body = int(model.geom_bodyid[g])
            while body and body not in owners:
                body = int(model.body_parentid[body])
            points = _points(model, self.scene.mujoco.mjtGeom, g) if body in owners else None
            if points is not None and len(points):
                out[owners[body]].append((g, points))
        return out

    def placed_shape(self, g):
        import numpy as np
        return np.asarray(self.scene.data.geom_xpos[g], dtype=float), np.asarray(self.scene.data.geom_xmat[g], dtype=float).reshape(3, 3)

    def box(self, name):
        """[lowest, highest] corner of an object's shapes in the agent's frame."""
        import numpy as np
        spots = [self.scene.frame.points(points @ rot.T + pos)
                 for g, points in self.shapes[name] for pos, rot in (self.placed_shape(g),)]
        if not spots:
            return None
        spots = np.concatenate(spots)
        return [[round(float(v), 4) for v in end] for end in (spots.min(axis=0), spots.max(axis=0))]

    def gap(self, name, at):
        """How far a point of the simulator's world is from the boxes around an object's shapes."""
        import numpy as np
        gaps = [math.inf]
        for g, points in self.shapes[name]:
            pos, rot = self.placed_shape(g)
            local = (np.asarray(at, dtype=float) - pos) @ rot
            gaps.append(float(np.linalg.norm(np.maximum(0, np.maximum(points.min(axis=0) - local, local - points.max(axis=0))))))
        return min(gaps)

    def measured(self, pose, name):
        if self.shapes is None:
            return None
        def number(key):
            value = _get(pose, key)
            return None if value is None else round(float(value), 4)
        at = [float(v) for v in _get(pose, "center_xyz")]
        inside = self.scene.frame.point_libero(at)
        gaps = sorted((self.gap(n, inside), n) for n in self.record["fixtures"] if self.shapes.get(n))
        return dict(at=[*(round(v, 4) for v in at), number("top_z")],
                    size=[number(k) for k in ("length_m", "width_m", "height_m")],
                    box=self.box(name), fixture=[gaps[0][1], round(gaps[0][0], 4)] if gaps else None)

    def doubt(self, text, camera, reason, shown, own, order, names, pictures, two=None):
        from .referent_choice import about_order
        labels = list(names) if names else list(range(len(order)))
        listed = [own[i] for i in order]
        nearest = [self.near(p)[0] for p in listed]
        self.record["doubts"].append(dict(
            step=self.scene.steps, query=str(text), camera=str(camera), reason=reason, about_order=about_order(reason),
            unplaced=self.unplaced(), shown=[[label, *near] for label, near in zip(labels, nearest)],
            measured=[self.measured(p, near[0]) for p, near in zip(listed, nearest)],
            flags=[[f for f in FLAGS if _get(p, f)] for p in listed], looks=sum(bool(p.get("looks")) for p in listed),
            pictures=pictures, two=two and [self.near(p)[0] for p in two], tool=[labels[order.index(i)] for i in range(len(order))]))
        self.seen.append((shown, listed))

    def source(self, pose):
        """Which entry of which doubt a pose is, or {}."""
        info = _get(pose, "grounding")
        doubts = [(n, *self.seen[n]) for n in reversed(range(len(self.seen)))]
        report, readable = info.get("candidates") if isinstance(info, dict) else None, True
        try:
            _text(report)
        except (ValueError, RecursionError):    # a dict the agent wrote that holds itself: only its numbers count
            readable = False
        if isinstance(info, dict) and info.get("chosen") is not True and readable:
            for how, test in (("same", lambda shown: shown is report), ("copy", lambda shown: _text(shown) == _text(report))):
                for n, shown, listed in doubts:
                    if test(shown):
                        return self.reported(n, listed, pose, how)
            return {}
        for n, _, listed in doubts:
            for i, p in enumerate(listed):
                if p is pose:
                    return self.entry(n, i, default=False, matched="same")
        for n, _, listed in doubts:
            for i, p in enumerate(listed):
                if math.dist(_at(p), _at(pose)) <= SAME_M:
                    return self.placed(n, i)
        return {}

    def reported(self, n, listed, pose, how):
        """The entry of a pose that carries doubt n's report: the tool's own pose, unless the caller
        put another candidate's numbers into it."""
        gaps = [math.dist(_at(p), _at(pose)) for p in listed]
        i = min(range(len(gaps)), key=gaps.__getitem__)
        if gaps[i] > MOVED_M:
            return dict(doubt=n, matched="moved")
        own = self.entry(n, i, default=True, matched=how)
        return own if own["rank"] == 0 else dict(own, default=False, matched="place")

    def placed(self, n, i):
        """The entry of bare numbers. The returned pose has its first candidate's: which of the two
        they were taken from cannot be told."""
        own = self.entry(n, i, default=False, matched="place")
        return dict(own, default=None) if own["rank"] == 0 else own

    def entry(self, n, i, **more):
        told = self.record["doubts"][n]
        label = told["shown"][i][0]
        return dict(doubt=n, label=label, position=i, rank=told["tool"].index(label), **more)

    def pick(self, pose, refused, tool):
        near = self.near(pose, 3)
        row = dict(step=self.scene.steps, doubts_before=len(self.record["doubts"]), tool=tool, refused=bool(refused), object=near[0][0], distance_m=near[0][1],
                   near=near, measured=self.measured(pose, near[0][0]), unplaced=self.unplaced(), holding=None, **self.source(pose))
        self.record["picks"].append(row)
        return row


def _active(scene):
    """The scorer, for the episode's own scene in the episode's own process (not a dry run's)."""
    return _now if _now is not None and _now.pid == os.getpid() and scene is _now.scene else None


def _scene_of(robot):
    from .referent_choice import session_of
    return getattr(session_of(robot), "scene", None)


def start(toolkit):
    """The live record of this process's episode; one with only `errors` where it cannot be kept."""
    global _now
    try:
        _now = _Scorer(getattr(toolkit, "scene", None) or toolkit.session.scene)
        return _now.record
    except Exception as exc:  # noqa: BLE001 - the episode runs all the same
        _now = None
        return dict(version=VERSION, errors=[f"start: {type(exc).__name__}: {exc}"[:300]])


def stop():
    global _now
    _now = None


def _guarded(scorer, what, call):
    try:
        return call()
    except Exception as exc:  # noqa: BLE001 - an evaluation record never stops a tool
        scorer.record["errors"].append(f"{what}: {type(exc).__name__}: {exc}"[:300])
        return None


def due(session, text, options):
    """Whether a question by sight (or, in its place, pictures) is due for these outlined
    candidates: "due", "skipped" or "none"; the same in every condition. None without a record."""
    scorer = _active(getattr(session, "scene", None)) if _now is not None else None
    if scorer is None:
        return None
    from .referent_choice import question_for
    said = getattr(getattr(session, "referent_chooser", None), "instruction", None) or getattr(session, "instruction", None)
    return _guarded(scorer, "due", lambda: "none" if len(options) < 2 else
                    "skipped" if question_for(said, text)["skip"] else "due")


def doubt(session, camera, text, info, shown, own, order, names, pictures, two=None):
    """A doubtful report: `shown` as the agent gets it, `own` its entries in the tool's order,
    `order` the places in `own` of the entries as listed, `names` theirs or None, `pictures` what
    due() said of it."""
    scorer = _active(getattr(session, "scene", None)) if _now is not None else None
    if scorer is not None:
        from .referent_choice import PICTURE_MODES
        if pictures == "due" and getattr(getattr(session, "referent_chooser", None), "mode", None) in PICTURE_MODES:
            pictures = "failed" if (info.get("choice") or {}).get("error") else "attached"
        _guarded(scorer, "doubt", lambda: scorer.doubt(text, camera, info.get("reason"), shown, own, order, names, pictures, two))


def pick(robot, pose, refused, tool="pick"):
    """A pick asked for with this pose; the row, for held()."""
    scorer = _active(_scene_of(robot)) if _now is not None else None
    return None if scorer is None else _guarded(scorer, "pick", lambda: scorer.pick(pose, refused, tool))


def held(row, holding):
    if row is not None:
        row["holding"] = bool(holding)
