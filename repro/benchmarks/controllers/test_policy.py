"""Offline tests for the public controller subset. No training or simulator needed."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import execute as agent
import policy as original
import updated200
from frozen_food import visible
from test_placement125 import *
from test_support120 import *
from test_relief import *


class PublicInputs(unittest.TestCase):
    def test_digest_and_isolation(self):
        for root, name in ((agent.POLICY, "sources.json"), (agent.RUNTIME, "files.json")):
            for key, ref in json.loads((root / name).read_bytes()).items():
                file = root / key if root == agent.POLICY else root / "pyrualean" / key
                self.assertEqual(agent.file_sha(file), ref if isinstance(ref, str) else ref["released"])
        self.assertFalse(agent.adapter.ls.privileged())
        self.assertEqual(agent.adapter.ls.SETTLE_ACTIONS, 15)
        for suite, cap in agent.LIMITS.items():
            self.assertEqual(agent.adapter.ls.suite_steps(suite), cap)
        self.assertEqual(agent.file_sha(agent.POLICY / "CHECKED.json"),
                         "0650adc611a056c2314192a33fade671794f315742e0974d00fa39a4508d26b4")

    def test_observation_key(self):
        img = np.zeros((3, 2, 3), dtype=np.uint8)
        views = {"cam_head": {"color": img}}
        before = visible("test", views)
        self.assertNotEqual(before, visible("test2", views))
        img[0, 0, 2] = 1
        self.assertNotEqual(before, visible("test", views))

    def test_no_encoder_on_nonbasket(self):
        for pro in (False, True):
            self.assertEqual(agent.prepare("close the drawer", {}, pro), {})

    def test_rules(self):
        self.assertTrue(agent.recipe.basket("put both packs in the basket"))
        self.assertEqual(agent.route(agent.fold("close the drawer")), "store")
        self.assertEqual(agent.route(agent.fold("move soup to the basket")), "basket")
        self.assertTrue(callable(original.execute))
        self.assertTrue(callable(updated200.execute))

    def test_no_visible_assignment(self):
        raw = dict(revision=agent.recipe.PRET, candidates=[], action=None, other=None)
        for pro in (False, True):
            answer = agent.assignment(raw, [], pro)
            self.assertEqual(answer["reason"], "insufficient visible candidates")

    def test_match(self):
        raw = dict(action=dict(words=["box", "basket"]),
                   other=dict(all=[[0., 3.], [5., 0.]],
                              exceptions=[dict(other=[0., 0.]), dict(other=[0., 0.])]))
        self.assertEqual(agent.recipe.match(raw)["order"], [1, 0])


if __name__ == "__main__":
    unittest.main()
