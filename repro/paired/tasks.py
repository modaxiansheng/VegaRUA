"""Exploratory task-level decomposition. No change to the main paired tests."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired as p


def episodes(t):
    pins = {(q["version"], q["tag"], q["cell"]): q["result"] for q in p.lines(HERE / "inputs.jsonl.gz")}
    tags = {p.tag(k): k for k in p.KEYS}
    out = {}
    for x in p.lines(HERE / "finishes.jsonl.gz"):
        v, s, c = x["version"], x["tag"], x["cell"]
        k = tags[s]
        p.check((v, c, k) not in out and pins[v, s, c] == x["result"], "unmatched stop event")
        p.check(type(x["accepted"]) is int and type(x["claimed_success"]) is bool and
                x["accepted"] >= int(t[v][c][k]["picked"]) and
                x["solved"] == t[v][c][k]["solved"] and
                (not x["solved"] or x["claimed_success"]), "inconsistent finish event")
        out[v, c, k] = x
    p.check(len(pins) == len(out) == 7680, "inventory")
    return out


def count(t, events, v, c, keys, matched):
    rows = [events[v, c, k] for k in keys]
    false = [x for x in rows if x["claimed_success"] and not x["solved"]]
    return dict(n=len(keys), solved=sum(x["solved"] for x in rows),
                false_claims=len(false), one_pick_false_claims=sum(x["accepted"] == 1 for x in false),
                two_or_more=sum(x["accepted"] >= 2 for x in rows),
                correct_given_match=sum(t[v][c][k]["right"] is True for k in matched),
                successful_given_match=sum(t[v][c][k]["solved"] for k in matched))


def analyze(t):
    ev = episodes(t)
    shared = p.strata(t, p.KEYS)["common"]
    slices = {"all": list(p.KEYS)}
    for suite in p.CAP:
        for task in range(10):
            slices[f"{suite}/{task}"] = [k for k in p.KEYS if k[:2] == (suite, task)]
    out = {}
    for label, keys in slices.items():
        eligible = [k for k in keys if k in shared]
        panel = {v: {c: count(t, ev, v, c, keys, eligible) for c in p.CELLS} for v in p.VERSIONS}
        panel["shared"] = len(eligible)
        panel["net_completion"] = sum(p.change(t, k, p.gain) for k in keys)
        panel["net_attenuation"] = sum(p.change(t, k, p.attenuation) for k in eligible)
        out[label] = panel
    # The previously reported two-mug failure case has a natural follow-up here.
    omit = [k for k in p.KEYS if k[:2] != ("libero_10", 4)]
    out["without_two_mug_task"] = p.success(t, omit)
    out["version_change_on_helpful_and_misleading"] = {}
    single = p.strata(t, p.KEYS)["single"]
    for protocol in ("helpful", "misleading", "both"):
        def succeeds(v, c, k):
            row = t[v]["text"][k]
            i = row["two_right"].index(True)
            first = c + ("_moved" if i else "")
            second = c + ("" if i else "_moved")
            labels = {"helpful": (first,), "misleading": (second,), "both": (first, second)}
            return all(t[v][arm][k]["object"] == row["two"][i] for arm in labels[protocol])
        out["version_change_on_helpful_and_misleading"][protocol] = {
            c: p.compare(single, lambda k: succeeds("revised", c, k),
                         lambda k: succeeds("original", c, k)) for c in ("text", "show")}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=p.ROOT)
    p.setup(ap.parse_args().root)
    table = p.collect()
    p.verify_inputs(table)
    print(json.dumps(analyze(table), indent=2, allow_nan=False))
