"""Post-review descriptive splits on already observed trajectories.

A simulator-step tie alone cannot determine the within-step order of events.
The splits condition on behavior. They do not identify a mediated effect.
"""
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired as p
import exposure


def summarize(t, keys):
    out = {"n": len(keys), "tasks": len({k[:2] for k in keys}),
           "composition": dict(sorted(Counter(f"{k[0]}/{k[1]}" for k in keys).items()))}
    for v in p.VERSIONS:
        tr = t[v]
        out[v] = {mode: sum(p.response(tr,k,mode) for k in keys) for mode in ("text","show")}
        out[v]["U"] = sum(p.gain(tr,k) for k in keys)
        out[v]["B"] = sum(p.attenuation(tr,k) for k in keys)
        out[v]["link"] = {c: sum(tr[c][k]["linked"] for k in keys) for c in p.CELLS}
    for metric in ("U", "B"):
        out["change_"+metric] = out["revised"][metric] - out["original"][metric]
    return out


def run(t):
    events = exposure.audit_trace(t)
    keys = p.strata(t, p.KEYS)["common"]
    lead = {}
    advanced = {}
    for c in ("show","show_moved"):
        ev = {k: events["original",c,k] for k in keys}
        p.check(all(r["marked"] and r["pick_step"] is not None for r in ev.values()), "missing pick or reply")
        lead[c] = {k for k,r in ev.items() if r["pick_step"] < r["reply_step"]}
        advanced[c] = {k for k,r in ev.items() if r["reply_step"] > r["doubt_step"]}
    tight = {k for k in keys if all((events[v,c,k]["gap_mm"] or 0) >= 20
                                    for v in p.VERSIONS for c in p.CELLS)}
    out = {"full": summarize(t,keys), "overlap": {
        "lead_both": len(lead["show"] & lead["show_moved"]),
        "advance_both": len(advanced["show"] & advanced["show_moved"])}}
    for label,keep in (("earlier",set.union(*lead.values())), ("advanced",set.union(*advanced.values())),
                       ("under_2cm",set(keys)-tight)):
        taken, remaining = summarize(t,keep), summarize(t,set(keys)-keep)
        for field in ("n","change_B","change_U"):
            p.check(taken[field]+remaining[field]==out["full"][field],"partition mismatch")
        out[label]={"present":taken, "absent":remaining}
    return out


if __name__ == "__main__":
    p.setup(HERE.parent)
    tables = p.collect()
    p.verify_inputs(tables)
    print(json.dumps(run(tables), indent=2, allow_nan=False))
