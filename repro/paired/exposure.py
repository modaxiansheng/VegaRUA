"""Descriptive checks for clock order, matching and ambiguity.

The first accepted pick can target an object unrelated to the first report.
A tie in simulator steps alone cannot resolve the order of events. No episode
is removed from the primary completion contrast based on these variables.
"""
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired as p


def audit_trace(tables, folder=HERE):
    tags = {p.tag(k): k for k in p.KEYS}
    wanted = {(v, c, k) for v, t in tables.items() for c in p.CELLS for k in p.KEYS if t[c][k]["doubt"]}
    events = {}
    for r in p.lines(folder / "exposure.jsonl.gz"):
        idx = (r["version"], r["cell"], tags[r["tag"]])
        p.check(idx in wanted and idx not in events, "unexpected trajectory event")
        v, c, k = idx
        e = tables[v][c][k]
        p.check((r["pick_step"] is not None) == e["picked"] and
                (not r["direct"] or e["linked"]), "inconsistent accepted pick")
        p.check((r["reply_step"] is not None) == (r["unresolved"] is None), "unresolved response")
        p.check(not r["marked"] or c.startswith("show"), "marked text event")
        for f in ("pick_step", "reply_step"):
            if r[f] is not None:
                p.check(r["doubt_step"] <= r[f] <= e["steps"], "step out of range")
        events[idx] = r
    p.check(events.keys() == wanted, "missing trajectory event")
    return events


def timing(rows):
    observed = [r for r in rows if r["marked"] and r["reply_step"] is not None]
    picks = [r for r in observed if r["pick_step"] is not None]
    before = sum(r["pick_step"] < r["reply_step"] for r in picks)
    tie = sum(r["pick_step"] == r["reply_step"] for r in picks)
    return dict(first_ambiguities=len(rows), marked=len(observed), marked_and_pick=len(picks),
                action_before_feedback=sum(r["reply_step"] > r["doubt_step"] for r in observed),
                pick_before=before, equal_step=tie, strictly_later=len(picks) - before - tie,
                first_report_link=sum(r["direct"] for r in picks),
                no_print=sum(r["empty"] for r in observed),
                unobserved=dict(sorted(Counter(r["unresolved"] or "unmarked" for r in rows
                                               if not r["marked"]).items())))


def trace(t, events):
    s = p.strata(t, p.KEYS)
    shared = s["common"]
    images = ("show", "show_moved")
    out = {}
    for v in p.VERSIONS:
        out[v] = {}
        for label, keys in (("all", p.KEYS), ("own", s["own"][v]), ("common", shared)):
            out[v][label] = {c: timing([events[v, c, k] for k in keys if (v, c, k) in events]) for c in images}
    per_key = {k: [events[v, c, k] for v in p.VERSIONS for c in p.CELLS] for k in shared}

    def same(rows, field):
        return rows[0][field] is not None and len({r[field] for r in rows}) == 1

    def margin(rows):
        return min((r["gap_mm"] if r["gap_mm"] is not None else -1) for r in rows)

    def restricted(rows):
        return (all(r["object_fit"] is True and r["half_radius"] is True for r in rows)
                and same(rows, "geometry") and margin(rows) >= 20)

    tests = {"same_first_geometry": lambda rows: same(rows, "geometry"),
             "all_direct": lambda rows: all(r["direct"] for r in rows),
             "all_four_visual_reports": lambda rows: sum(r["marked"] for r in rows) == 4,
             "object_fit": lambda rows: all(r["object_fit"] is True for r in rows),
             "half_radius": lambda rows: all(r["half_radius"] is True for r in rows),
             "min_gap_2cm": lambda rows: margin(rows) >= 20,
             "min_gap_3cm": lambda rows: margin(rows) >= 30,
             "combined_geometry_2cm": restricted}
    # Original text may have no report in the response. Compare code only
    # where the corresponding visual response actually identifies the cell.
    tests["same_source_four_visual"] = lambda rows: same([r for r in rows if r["cell"].startswith("show")], "source")
    out["checks"] = {label: p.mechanism(t, [k for k, rows in per_key.items() if ok(rows)])
                     for label, ok in tests.items()}
    out["support"] = s["flow"]
    return out


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=p.ROOT)
    args = parser.parse_args()
    p.setup(args.root)
    t = p.collect()
    p.verify_inputs(t)
    print(json.dumps(trace(t, audit_trace(t)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
