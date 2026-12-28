"""Replay a public ambiguity using three masks and synthetic measurements."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from events import CAUSE_CELLS
from snapshots import PROFILES, ROOT, materialize, sha

CONDITIONS = CAUSE_CELLS
PROMPT = "Pick up the blue mug."
XYZ = [[-0.1, 0.0, 0.81], [0., 0., 0.81], [0.1, 0., 0.81]]
CONFIG = NS(image_transport_format="png", png_compress_level=1, jpeg_quality=92, jpeg_subsampling=None)


def synthetic(instruction, count=3):
    """One frame, three independent objects. Evaluator IDs are never inputs to resolve()."""
    from pyrualean import grounding, primitives, referent_choice as rc, scoring
    from pyrualean.arms import ArmToolkit

    color = np.full((192, 384, 3), 232, dtype=np.uint8)
    hits = []
    for i, (rgb, score) in enumerate(zip(((191, 132, 59), (31, 72, 166), (75, 134, 101)), (.9, .8, .7))):
        mask = np.zeros(color.shape[:2], dtype=bool)
        mask[64:128, 36 + 120*i:108 + 120*i] = True
        color[mask] = rgb
        hits.append(NS(score=score, mask=mask, index=i))

    def measure(host, camera, query, hit):
        return dict(found=True, center_xyz=XYZ[hit.index].copy(), top_z=.85,
                    height_m=.08, length_m=.064, width_m=.05, score=hit.score)

    def locate(text_prompt, camera, min_score):
        return grounding.resolve(host, camera, text_prompt, min_score, measure)

    rs = NS(obj_body_id={"obj0": 0, "obj1": 1, "obj2": 2}, fixtures_dict={},
            parsed_problem={"goal_state": [("placed", "obj1")]}, _eval_predicate=lambda _: False)
    scene = NS(steps=0, rs=rs, task_language=instruction, data=NS(xpos=XYZ), frame=NS(point=lambda p: p))
    host = NS(scene=scene, views=lambda: {"cam_head": {"color": color}},
              sam3_client=NS(segment_many=lambda *args, **kwargs: hits[:count]))
    if os.environ.get("P2_CHOICE_MODE") == "show":
        host.referent_chooser = rc.Chooser(None, instruction, mode="show")
    record = scoring.start(NS(session=host))
    robot = NS(SUMMARY_KEYS=(), state=lambda: NS(right=NS(tcp_pos=[0., 0., 1.2])), locate=locate, _stateful=lambda *args: None,
               _backend=NS(toolkit=NS(session=host), env_steps=lambda: scene.steps),
               _take_show_requests=lambda: [], _show_artifacts=lambda _: [], _finish_check=lambda: None)
    grounding.install(robot, instruction)
    primitives.install(robot)
    tk = ArmToolkit.__new__(ArmToolkit)
    tk.robo, tk._displayed, tk.episode_end, tk.finish, tk.turn_budget_exhausted = robot, [], "finish", None, False
    return tk, host, record


def trace(condition, *, instruction=PROMPT, fast=True, save=None):
    """Replace physical execution after acceptance. All candidate handling uses the run code."""
    from pyrualean import motion_policy, primitives, scoring
    from pyrualean.skydive.hooks import _feedback_fast

    def no_motion(*args):
        return dict(holding=False, reason="synthetic stop before motion")

    def feedback():
        return _feedback_fast(tk, {}, CONFIG) if fast else tk._feedback({})

    env = {k: v for k, v in os.environ.items() if not k.startswith("P2_")}
    env.update(CONDITIONS[condition])
    with patch.dict(os.environ, env, clear=True), patch.object(primitives, "_top_pick", no_motion):
        try:
            tk, host, record = synthetic(instruction)
            robot = tk.robo
            pose = robot.locate("mug")
            # The scripted cell discards both return values, including the first refusal.
            for _ in range(2):
                robot.pick(pose)
            reply = feedback()
            if save:
                save.mkdir(parents=True, exist_ok=True)
                for name, image in zip(reply.result.get("images", []), reply.images):
                    (save / (name + ".png")).write_bytes(image)
            choice = robot.candidate(1, 2) if hasattr(robot, "candidate") else pose["grounding"]["candidates"][1]
            robot.pick(choice)
            return dict(guide_sha256=sha(motion_policy.guide().encode()), pose=pose, feedback=reply.result,
                        png_sha256=[sha(b) for b in reply.images], next_choice=choice, scoring=record)
        finally:
            scoring.stop()


def exercise(save=None):
    rows = {}
    for condition in CONDITIONS:
        rows[condition] = trace(condition, save=save / condition if save else None)
    rows["skipped"] = trace("show", instruction="Pick up the left mug.")
    rows["plain_feedback"] = trace("show_moved", fast=False)
    return rows


def digest(rows):
    """Freeze the text, geometry and scorer trace independently of PNG encoder versions."""
    data = {k: {f: v for f, v in row.items() if f != "png_sha256"} for k, row in rows.items()}
    return sha(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--save", type=Path, help="new directory for candidate images")
    parser.add_argument("--reference", type=Path, help="optional original runtime src directory")
    args = parser.parse_args()
    if args.save:
        args.save.mkdir()
    with TemporaryDirectory() as tmp:
        source = args.reference
        if source is None:
            source = materialize(args.profile, Path(tmp) / "src").parent
        sys.path.insert(0, str(source))
        rows = exercise(args.save)
        print(json.dumps(dict(profile=args.profile, digest=digest(rows), traces=rows), indent=2, allow_nan=False))
