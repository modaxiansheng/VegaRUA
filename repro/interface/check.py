"""CPU regression suite for the three interfaces, two archived fixtures and the reset bank."""
import contextlib
import io
import json
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import bank
import events
import probe
import rebuild
from snapshots import ROOT, sha
from pyrualean import decision, grounding, primitives, scoring
from pyrualean.referent_choice import WARNING, paused

# These text-and-event digests were generated with probe.py against the complete
# archived runtime sources. PNG bytes depend on Pillow, fonts and compression.
REFERENCE = {
    "cross": "c095a19b2440feb6bc85452a479df867cd6ca08cd0742a6038fcfdd1c679639e",
    "original": "c095a19b2440feb6bc85452a479df867cd6ca08cd0742a6038fcfdd1c679639e",
    "pro": "eb493c6eff29cef801706e02b09d99ab4ab8b503367530a5503559bab9dbc447",
    "strict": "057d11cf95dce1347997bf2c129540b592bc04cb38e1474ea46d12a2c25cc4a3",
    "fresh": "057d11cf95dce1347997bf2c129540b592bc04cb38e1474ea46d12a2c25cc4a3",
}


class ArchivedRuns(unittest.TestCase):
    def test_cross_components(self):
        profiles = json.loads((ROOT / "SOURCES.json").read_bytes())
        c = profiles["cross"]
        a = profiles["original"]
        f = profiles["fresh"]
        host = {"hosts/libero_scene.py", "hosts/fresh_state.py", "hosts/canonical.json", "hosts/fresh_bank.zip"}
        self.assertEqual(c, {**a, **{k: f[k] for k in host}})
        self.assertEqual({k for k in set(c) | set(f) if c.get(k) != f.get(k)},
                         {"decision.py", "grounding.py", "arms.py", "primitives.py", "skydive/hooks.py"})

    def test_all_profiles(self):
        for profile, expected in REFERENCE.items():
            with self.subTest(profile=profile):
                raw = subprocess.check_output([sys.executable, "-B", str(ROOT / "probe.py"), profile])
                result = json.loads(raw)
                self.assertEqual(result["digest"], expected)
                rows = result["traces"]
                self.assertEqual(len({r["guide_sha256"] for r in rows.values()}), 1)
                for condition in probe.CONDITIONS:
                    row = rows[condition]
                    moved = condition.endswith("_moved")
                    report = row["pose"]["grounding"]
                    self.assertEqual(row["scoring"]["errors"], [])
                    self.assertEqual(row["scoring"]["doubts"][0]["two"], [["obj0", 0.], ["obj1", 0.]])
                    self.assertEqual(row["pose"]["center_xyz"], probe.XYZ[int(moved)])
                    self.assertEqual(report["candidates"][0]["center_xyz"], row["pose"]["center_xyz"])
                    self.assertEqual(row["next_choice"]["center_xyz"], probe.XYZ[int(not moved)])
                    self.assertEqual([p["score"] for p in report["candidates"]], [.9, .8, .7])
                    self.assertEqual(report["candidates"][2], rows["text"]["pose"]["grounding"]["candidates"][2])
                    self.assertEqual([p["refused"] for p in row["scoring"]["picks"]],
                                     [True, profile not in ("original", "cross"), False])
                    self.assertEqual(len(row["png_sha256"]), 2 if condition.startswith("show") else 0)
                    self.assertEqual(WARNING in report["reason"], condition == "text_warn")
                    self.assertEqual("decision_required" in row["feedback"], profile not in ("original", "cross"))
                    if profile not in ("original", "cross"):
                        d = row["feedback"]["decision_required"]
                        self.assertEqual(d["not_executed"], ["pick"])
                        group = d["groups"][0]
                        self.assertEqual(group.get("warning"), WARNING if profile in ("fresh", "strict") and condition == "text_warn" else None)
                        self.assertEqual([c["number"] for c in group["candidates"]], [1, 2, 3])
                    event = events.episode(row["scoring"])
                    self.assertTrue(event["picked"] and event["linked"])
                    self.assertEqual(event["two"], ["obj0", "obj1"])
                    # Original accepts the repeated pose first. Later interfaces first accept number 2.
                    selected = int(moved) if profile in ("original", "cross") else int(not moved)
                    self.assertEqual(event["object"], f"obj{selected}")
                for a, b in zip(rows["show"]["png_sha256"], rows["show_moved"]["png_sha256"]):
                    self.assertNotEqual(a, b)
                self.assertEqual(rows["plain_feedback"]["feedback"], rows["show_moved"]["feedback"])
                self.assertEqual(rows["skipped"]["png_sha256"], [])
                self.assertEqual("choice" in rows["skipped"]["pose"]["grounding"], profile not in ("fresh", "strict"))

    def test_reset_bank(self):
        counts = bank.audit()
        self.assertEqual(counts.pop("tasks"), 40)
        self.assertEqual(set(counts.values()), {960})
        for bad_label in (0, 49, 74):
            with self.assertRaises(ValueError):
                bank.fs.read("libero_spatial", 0, bad_label)

    def test_settled_serialization(self):
        changes = rebuild.files()
        self.assertEqual(set(changes), {"src/pyrualean/" + k for k in (
            "hosts/fresh_state.py", "hosts/libero_scene.py", "hosts/canonical.json")})
        fixture = json.loads((ROOT / "serialization.json").read_bytes())
        fs = bank.fs
        record = fs.read("libero_object", 2, 58)
        self.assertEqual(record["tag"], fixture["tag"])
        original = np.asarray(fixture["reference"], dtype="<f8")
        local = np.asarray(fixture["replay"], dtype="<f8")
        self.assertEqual(original.shape, (110,))
        a, b = np.round(original, 7), np.round(local, 7)
        self.assertTrue(np.array_equal(a, b))
        diff = np.flatnonzero(a.view("<u8") != b.view("<u8"))
        self.assertEqual(diff.tolist(), [42, 43, 72, 75, 96, 104, 109])
        self.assertTrue(np.all(a[diff] == 0))
        self.assertEqual(sha(a.tobytes()), record["settled"])
        self.assertNotEqual(sha(b.tobytes()), record["settled"])
        expected = json.loads(bank.CANONICAL.read_bytes())[record["settled"]]
        self.assertEqual(expected, "5f5953b2aaf1df34a82abc6959cad1e519797b17733f1d4863d1bd49bfd147a5")
        self.assertEqual(sha(np.where(b == 0, 0., b).astype("<f8").tobytes()), expected)

        def matches(arr):
            before = arr.tobytes()
            env = SimpleNamespace(get_sim_state=lambda: arr)
            with contextlib.redirect_stdout(io.StringIO()) as log:
                ok = fs.state_matches(env, record)
            self.assertEqual(arr.tobytes(), before)
            return ok, log.getvalue().strip()

        self.assertEqual(matches(original), (True, ""))
        self.assertEqual(matches(local), (True, "AUDIT_SIGNED_ZERO " + record["tag"]))
        for i in range(len(b)):
            altered = b.copy()
            altered[i] += 1e-7
            self.assertEqual(matches(altered), (False, ""), f"accepted a change at {i}")
        for x in (np.inf, -np.inf, np.nan):
            altered = b.copy()
            altered[0] = x
            self.assertEqual(matches(altered), (False, ""))

    def test_preflight_geometry(self):
        fixtures = json.loads((ROOT / "fixtures.json").read_bytes())
        self.assertEqual(set(fixtures), {"50", "73"})
        for label, fixture in fixtures.items():
            for arm, switches in probe.CONDITIONS.items():
                with self.subTest(label=label, arm=arm), patch.dict(os.environ, switches, clear=True):
                    try:
                        tk, host, _ = probe.synthetic(probe.PROMPT)
                        info = dict(query=fixture["query"], ambiguous=True, instances=3)
                        poses, _, two = grounding._promoted(host, info, fixture["measurements"], [])
                        grounding._report(host, fixture["camera"], fixture["query"], info, poses, two=two)
                        decision.refuse(tk.robo, "pick")
                        payload = tk._feedback({}).result["decision_required"]
                        del payload["instruction"]
                        warning = payload["groups"][0].pop("warning", None)
                        payload["text_warning"] = warning is not None
                        digest = sha(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
                        self.assertEqual(digest, fixture["expected"][arm])
                    finally:
                        scoring.stop()


class FeedbackBoundary(unittest.TestCase):
    def setUp(self):
        switches = patch.dict(os.environ, probe.CONDITIONS["text_moved"], clear=True)
        switches.start()
        self.addCleanup(switches.stop)
        self.addCleanup(scoring.stop)
        self.tk, self.host, self.record = probe.synthetic(probe.PROMPT)
        self.robot = self.tk.robo

    def test_pending_explicit_and_stale_choices(self):
        pose = self.robot.locate("mug")
        candidate = pose["grounding"]["candidates"][0]
        self.assertEqual(self.robot.pick(candidate)["refused"], "referent")
        with self.assertRaisesRegex(ValueError, "Motion paused"):
            self.robot._stateful("motion", {}, None)
        with self.assertRaises(ValueError):
            self.robot.candidate(1, 1)
        self.robot.locate("mug")
        report = self.tk._feedback({}).result["decision_required"]
        self.assertEqual([g["group"] for g in report["groups"]], [1, 2])
        self.assertEqual(report["not_executed"], ["pick", "motion"])
        self.assertEqual(self.tk._feedback({}).result, {})
        for pair in ((1, 0), (1, 4), (0, 1), (3, 1), (True, 1), (1, "1")):
            with self.assertRaises(ValueError):
                self.robot.candidate(*pair)
        chosen = self.robot.candidate(1, 1)
        self.assertEqual(chosen, candidate)
        chosen["center_xyz"][0] = 999
        self.assertEqual(self.robot.candidate(1, 1), candidate)
        self.assertIsNone(primitives.referent_refusal(self.robot, candidate, "pick"))
        self.assertEqual(self.robot.pick(pose)["refused"], "referent")
        self.host.scene.steps += 1
        with self.assertRaisesRegex(ValueError, "Scene changed"):
            self.robot.candidate(1, 2)

    def test_one_finish_review(self):
        self.robot.pick(self.robot.locate("mug"))
        self.tk._feedback({})
        self.assertIn("error", self.tk._finish({"status": "success"}).result)
        self.assertTrue(self.tk._finish({"status": "success"}).result["ok"])

    def test_ineligible_cases(self):
        poses = [dict(center_xyz=p, top_z=.85, score=.9-i*.1) for i, p in enumerate(probe.XYZ)]
        for args in (dict(ranked=True), dict(demoted=True), dict(outside_reach=True),
                     dict(reason="a detection was put after the others"), dict(ambiguous=False), dict(count=1)):
            with self.subTest(case=args):
                candidates = [p.copy() for p in poses[:args.get("count", 3)]]
                for flag in ("demoted", "outside_reach"):
                    if flag in args:
                        candidates[1][flag] = "flag"
                info = dict(ambiguous=args.get("ambiguous", True), reason=args.get("reason", ""))
                self.assertEqual(grounding._promoted(self.host, info, candidates, [], args.get("ranked", False)),
                                 (candidates, None, None))
        with paused(self.robot):
            self.assertEqual(self.robot.locate("mug")["center_xyz"], probe.XYZ[0])
        self.assertFalse(decision.waiting(self.robot))


if __name__ == "__main__":
    unittest.main(verbosity=2)
