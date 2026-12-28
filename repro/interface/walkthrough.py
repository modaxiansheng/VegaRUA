"""Offline example of turning an agent's displayed index into a scored physical choice.

The mock host supplies three colored objects. No simulator or model is invoked.
The action stops immediately after the tool decides whether to accept it.
"""
from copy import deepcopy
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "src"), str(HERE.parent / "closed")]
import audit
import events
import probe
from pyrualean import primitives, scoring
from pyrualean.skydive.hooks import _feedback_fast


def first(instruction, report, pictures):
    """A policy that takes the report's preferred entry."""
    return 0


def blue(instruction, report, pictures):
    """A toy policy for this fixture only. Choose the bluest crop when images are present."""
    import numpy as np
    from PIL import Image

    if not pictures:
        return 0
    # The synthetic three-object crop sheet uses one row of equally sized tiles.
    image = np.asarray(Image.open(BytesIO(pictures[-1])).convert("RGB"),dtype=np.int32)
    count = len(report["candidates"])
    assert count == 3 and image.shape[1] % count == 0
    entries = np.hsplit(image[30:], count)
    return max(range(count),key=lambda j: float((entries[j][:,:,2] - entries[j][:,:,0]).mean()))


def observed(scoring_record):
    """Convert a raw host record to fields used by the decision comparison."""
    q=events.episode(scoring_record)
    return {k:q[k] for k in ("doubt","picked","linked","skipped","two","two_right","object","right")}


def run_cell(condition, choose):
    switches = {k:v for k,v in os.environ.items() if not k.startswith("P2_")}
    switches.update(events.CAUSE_CELLS[condition])
    def stop(*args):
        return dict(holding=False,reason="test stops before physical motion")
    with patch.dict(os.environ, switches, clear=True),patch.object(primitives,"_top_pick",stop):
        try:
            toolkit, host, log = probe.synthetic(probe.PROMPT)
            pose = toolkit.robo.locate("mug")
            toolkit.robo.pick(pose)  # pending, so this request is refused
            feedback = _feedback_fast(toolkit, {}, probe.CONFIG)
            assert len(log["picks"]) == 1 and log["picks"][0]["refused"]
            # This is the policy boundary. Never pass the host, goal flags or evaluator log.
            report = deepcopy(pose["grounding"])
            choice = choose(probe.PROMPT, report, tuple(feedback.images))
            if type(choice) is not int or not 0 <= choice < len(pose["grounding"]["candidates"]):
                raise ValueError("policy must return a displayed zero-based index")
            # The robot API uses one-based group and candidate numbers.
            picked = toolkit.robo.candidate(1, choice+1)
            toolkit.robo.pick(picked)
            result = observed(log)
            assert result["picked"] and log["errors"] == []
            return dict(cell=condition, index=choice, pictures=len(feedback.images), **result)
        finally:
            scoring.stop()


def evaluate(choose):
    key=("illustration",0,0)
    table={c:{key:run_cell(c,choose)} for c in events.CAUSE_CELLS}
    common=audit.matched(table,[key])
    assert common==[key] and audit.matched(table,[key],cells=("show","text_warn"))==[key]
    summary,_=audit.effects(table,common)
    return dict(fixture=True, cells=[t[key] for t in table.values()],
                A=summary["text_effect"]["mean"], B=summary["text_minus_show"]["mean"],
                C=int(table["show"][key]["right"])-int(table["text_warn"][key]["right"]))


if __name__ == "__main__":
    a, b = evaluate(first), evaluate(blue)
    assert (a["A"],a["B"],a["C"])==(1,0,0)
    assert (b["A"],b["B"],b["C"])==(1,1,1)
    print(json.dumps(dict(fixed_first=a,blue_crop=b),indent=2,allow_nan=False))
