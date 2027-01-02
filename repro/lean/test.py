"""Small offline checks of score handling and the actual controller hooks."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as Obj

import numpy as np

ROOT = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(Path(name).stem, ROOT / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fails(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("invalid record was accepted")


def run():
    if not __debug__:
        raise ValueError("Run without optimization")
    replay = load("replay.py")
    rows = [r for values in replay.read_data().values() for r in values]
    metadata = json.loads((ROOT / "studies.json").read_text(encoding="utf-8"))
    assert len(rows) == 428
    assert sum(r["status"] == "technical_missing" for r in rows) == 19
    fails(replay.validate, rows[:-1], metadata)
    for key, value in [("pair", rows[1]["pair"]), ("first", "other"), ("model_seed", rows[1]["model_seed"]),
                       ("vega", "2"), ("max_calls", "41"), ("seconds", "7201"), ("method", "unknown")]:
        wrong = copy.deepcopy(rows)
        wrong[0][key] = value
        fails(replay.validate, wrong, metadata)
    wrong = copy.deepcopy(rows)
    next(r for r in wrong if r["status"] == "technical_missing")["lean"] = "0"
    fails(replay.validate, wrong, metadata)
    win = dict(rows[0], status="paired", lean="0", vega="1")
    null = dict(win, status="technical_missing", lean="", vega="")
    assert replay.summarize([win, null])[21] == "no"
    assert replay.summarize([win, win, null])[21] == "yes"
    assert replay.summarize([null])[10:13] == [""] * 3
    assert replay.sign_p(0, 0) == 1 and replay.sign_p(5, 0) == 0.0625
    assert replay.sign_p(2, 6) == replay.sign_p(6, 2)

    basic = load("methods/feedback/action_review.py")
    assert basic.reason("move_to", Obj(blocked=True))
    assert not basic.reason("move_to", Obj(blocked=True, terminated=True))
    assert basic.reason("pi0_pick", Obj())
    assert not basic.reason("move_to", Obj(reached=True))
    for method in ("compact", "motion", "completion"):
        m = load(f"methods/{method}/action_review.py")
        assert m.first_leg((0, 0, .4), (.44, 0, .3)) == (.22, 0, .4)
        assert m.first_leg((0, 0, .4), (.2, 0, .4)) is None
        assert m.first_leg((0, 0, .4), (float("nan"), 0, .4)) is None
        assert m.first_leg((0, 0, .4), (0, 0, -.3)) is None
    visual = load("methods/visual/vega_review.py")
    a = np.eye(10, dtype=bool)
    hits = [Obj(found=True, mask=a), Obj(found=True, mask=a.copy()), Obj(found=True, mask=~a)]
    kept = visual.usable(hits, a.shape)
    assert len(kept) == 2 and kept[0] is hits[0] and kept[1] is hits[2]
    fails(visual.usable, hits, (2, 2))
    print("Verified record checks, missing-data boundaries, waypoints, feedback and visual candidates.")


if __name__ == "__main__":
    run()
