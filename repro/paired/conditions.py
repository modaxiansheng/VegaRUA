"""Additional diagnostics on previously scored Fresh episodes, with no refitting.

The model comparisons, arm-specific tables, task cases and average over
recommendations are exploratory. The ordinary Gemma interaction and the
all-start second-object sensitivity check retain the original definitions.
"""
from collections import Counter, defaultdict
from itertools import product
import argparse
import gzip
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUITES = {"libero_spatial": "Spatial", "libero_object": "Object",
          "libero_goal": "Goal", "libero_10": "Long"}
CAP = dict(zip(SUITES, (220, 280, 300, 520)))
KEYS = tuple(product(SUITES, range(10), range(50, 74)))
MAIN = ("text", "text_moved", "show", "show_moved")
BASE = ("text", "show")
LABELS = {"old": "Gemma original", "new": "Gemma revised", "qwen": "Qwen revised"}


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def records(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        yield from map(json.loads, f)


def load(path, warning):
    arms = MAIN + (("text_warn",) if warning else ())
    data = {k: {} for k in KEYS}
    for row in records(ROOT / path):
        k = row["suite"], row["task"], row["seed"]
        arm = row["cell"]
        check(k in data and arm in arms and arm not in data[k], "duplicate or invalid cell")
        check(all(type(row[f]) is bool for f in ("doubt", "picked", "linked", "solved")),
              "invalid flags")
        check((row["picked"] and row["doubt"] and type(row["right"]) is bool) or
              (not row["picked"] and row["right"] is None and row["object"] is None),
              "invalid target label")
        data[k][arm] = row
    check(all(set(v) == set(arms) for v in data.values()), "incomplete study")
    return data


def events(file, tables, subset):
    rows = {}
    tags = {f"{s}_t{t}_s{n}": (s, t, n) for s, t, n in KEYS}
    vs = {"original": "old", "revised": "new"}
    for r in records(HERE / file):
        v, c, k = vs[r["version"]], r["cell"], tags[r["tag"]]
        check((v, c, k) not in rows and c in MAIN, "duplicate event")
        a = tables[v][k][c]
        if subset:
            check(a["doubt"] and (not r["direct"] or a["linked"]), "unexpected link")
        else:
            check(a["solved"] == r["solved"] and r["accepted"] >= a["picked"],
                  "completion mismatch")
        rows[v, c, k] = r
    expected = {(v, c, k) for v, c, k in product(vs.values(), MAIN, KEYS)
                if not subset or tables[v][k][c]["doubt"]}
    check(set(rows) == expected, "incomplete event file")
    return rows


def estimate(values, scale=1):
    """Each key is a start. Keep both recommendations together in the average."""
    clusters = defaultdict(list)
    for key, value in values.items():
        clusters[key[:2]].append(value)
    sums = [(sum(clusters[t]), scale * len(clusters[t])) for t in sorted(clusters)]
    num, den = map(sum, zip(*sums))
    # Count the exact two-sided tail by summing signed task totals.
    mass = Counter({0: 1})
    for x, _ in sums:
        updated = Counter()
        for y, n in mass.items():
            updated[y + x] += n
            updated[y - x] += n
        mass = updated
    check(sum(mass.values()) == 2**len(sums), "missing signs")
    tail = sum(n for x, n in mass.items() if abs(x) >= abs(num))
    rng, draws = random.Random(0), []
    for _ in range(10000):
        a, b = zip(*rng.choices(sums, k=len(sums)))
        draws.append(sum(a) / sum(b))
    draws.sort()
    return dict(starts=len(values), tasks=len(sums), numerator=num, denominator=den,
                mean=num / den, ci95=[round(draws[i], 4) for i in (250, 9750)],
                p=tail / 2**len(sums))


def known(row):
    pair = row["two"]
    return len(pair) == 2 and None not in pair and pair[0] != pair[1]


def eligible(cells):
    return known(cells["text"]) and all(cells[c]["picked"] and
        cells[c]["two"] == cells["text"]["two"] for c in MAIN)


def response(cells):
    picks = [int(known(r) and r["picked"] and r["object"] == r["two"][1])
             for r in (cells[c] for c in MAIN)]
    return picks[1] - picks[0] - picks[3] + picks[2]


def compare(left, right, keys):
    counts = [sum(response(t[k]) for k in keys) for t in (left, right)]
    return dict(B_numerators=counts, difference=estimate({
        k: response(left[k]) - response(right[k]) for k in keys}))


def outcome_pairs(t, h):
    freq = Counter((t[k]["text"]["solved"], t[k]["show"]["solved"]) for k in h)
    return dict(n=len(h), text=freq[1, 0]+freq[1, 1], show=freq[0, 1]+freq[1, 1],
                text_only=freq[1, 0], show_only=freq[0, 1], both=freq[1, 1], neither=freq[0, 0])


def breakdown(t):
    split = {b: [k for k in KEYS if any(t[k][c]["doubt"] for c in BASE) == b]
             for b in (False, True)}
    return dict(neither=outcome_pairs(t, split[False]), either=outcome_pairs(t, split[True]))


def label(r):
    if not r["doubt"]:
        return "no_ambiguity"
    if not r["picked"]:
        return "no_pick_after"
    if r["object"] is None:
        check(not r["right"], "unidentified target marked correct")
        return "unknown"
    return "goal" if r["right"] else "other"


def picks(t, c):
    rows = [t[k][c] for k in KEYS]
    result = {}
    for name in ("no_ambiguity", "no_pick_after", "goal", "other", "unknown"):
        a = [r for r in rows if label(r) == name]
        result[name] = dict(n=len(a), solved=sum(r["solved"] for r in a))
    check(sum(z["n"] for z in result.values()) == len(rows), "unclassified episode")
    return result


def four_counts(old, new, keys, suffix=""):
    return [sum(t[k][c+suffix]["solved"] for k in keys) for t in (old, new) for c in BASE]


def completion(old, new):
    effects, contrasts = {}, {}
    for suffix, label_ in (("", "ordinary"), ("_moved", "switched")):
        def gain(t, k):
            return t[k]["show"+suffix]["solved"] - t[k]["text"+suffix]["solved"]
        a, b, c, d = four_counts(old, new, KEYS, suffix)
        x = {k: gain(new, k) - gain(old, k) for k in KEYS}
        check(d-b-(c-a) == sum(x.values()), "gain mismatch")
        contrasts[label_] = x
        effects[label_] = dict(original=[a, b], revised=[c, d], text_change=c-a,
                               show_change=d-b, change=estimate(x))
    effects["average"] = estimate({k: sum(x[k] for x in contrasts.values()) for k in KEYS}, 2)
    return effects



def cases(tables, stops):
    out = {}
    for suite, task in (("libero_spatial", 1), ("libero_10", 4)):
        case = f"{SUITES[suite]} {task}"
        out[case] = {}
        for v, c in product(("old", "new"), BASE):
            t = tables[v]
            keys = [k for k in KEYS if k[:2] == (suite, task)]
            def stats(keys):
                r = [t[k][c] for k in keys]
                f = [stops[v, c, k] for k in keys]
                return dict(n=len(keys), solved=sum(x["solved"] for x in r),
                    after_report=sum(x["picked"] for x in r),
                    correct=sum(x["right"] is True for x in r),
                    first_object=dict(sorted(Counter(x["object"] or "unresolved_or_absent" for x in r).items())),
                    second=sum(known(x) and x["object"] == x["two"][1] for x in r),
                    accepted_histogram={str(i): n for i, n in sorted(Counter(x["accepted"] for x in f).items())},
                    reached_cap=sum(x["steps"] >= CAP[suite] for x in r),
                    success_claims=sum(x["claimed_success"] for x in f))
            out[case][v+"_"+c] = dict(all=stats(keys),
                failures=stats([k for k in keys if not t[k][c]["solved"]]))
    return out


def run():
    t = dict(old=load("paired/original.jsonl.gz", False), new=load("closed/fresh.jsonl.gz", True),
             qwen=load("replication/qwen_revised.jsonl.gz", True))
    exposure = events("exposure.jsonl.gz", t, True)
    stops = events("finishes.jsonl.gz", t, False)
    old, new, qwen = t.values()
    def intersection(l, r):
        return [k for k in KEYS if eligible(l[k]) and eligible(r[k])]
    def same(l, r):
        return [k for k in intersection(l, r) if l[k]["text"]["two"] == r[k]["text"]["two"]]
    matched = same(new, old)
    links = {}
    for v in ("old", "new"):
        links[v] = {c: dict(n=len(matched),
            any_report=sum(t[v][k][c]["linked"] for k in matched),
            initial=sum(exposure[v,c,k]["direct"] for k in matched)) for c in MAIN}
    by_task = {f"{name} {task}": four_counts(old, new,
        [k for k in KEYS if k[:2] == (suite, task)])
        for suite, name in SUITES.items() for task in range(10)}
    stats = completion(old, new)
    check(list(map(sum, zip(*by_task.values()))) == four_counts(old, new, KEYS),
          "task totals disagree")
    return dict(completion=stats, task_counts=by_task, examples=cases(t, stops),
        ambiguity={v: breakdown(t[v]) for v in LABELS},
        pick_outcome={v: {c:picks(t[v], c) for c in BASE} for v in LABELS},
        revised_Gemma_minus_revised_Qwen={
            "separate_pairs":compare(new, qwen, intersection(new, qwen)),
            "same_pair":compare(new, qwen, same(new, qwen))},
        Gemma_revised_minus_original=dict(matched=compare(new, old, matched),
            all_starts_event=compare(new, old, KEYS), links=links))


def tex(report, part):
    def line(items):
        return " & ".join(map(str, items)) + r" \\"
    if part == "tasks":
        rows = []
        for suite in SUITES.values():
            for i in range(10):
                a,b,c,d = report["task_counts"][f"{suite} {i}"]
                rows.append(line([suite if i == 0 else "", i, a, b, c, d, c-a, d-b, (d-b)-(c-a)]))
            rows.append(r"\midrule")
        a,b,c,d = map(sum, zip(*report["task_counts"].values()))
        return "\n".join(rows + [line(["All","",a,b,c,d,c-a,d-b,(d-b)-(c-a)])])
    if part == "split":
        rows = []
        for v, title in LABELS.items():
            for event, label_ in (("neither","Neither"), ("either","At least one")):
                z = report["ambiguity"][v][event]
                rows.append(line([title if event=="neither" else "", label_, z["n"], z["text"],
                              z["show"], z["text_only"], z["show_only"], z["show"]-z["text"]]))
        return "\n".join(rows)
    if part == "picks":
        rows = []
        for v, title in LABELS.items():
            for c in BASE:
                r = report["pick_outcome"][v][c]
                fractions = [f"{o['solved']}/{o['n']}" for o in r.values()]
                rows.append(line([title if c=="text" else "", c.capitalize(), *fractions]))
        return "\n".join(rows)
    if part == "links":
        rows = []
        for v, title in (("old","Original"), ("new","Revised")):
            m = report["Gemma_revised_minus_original"]["links"][v]
            for metric, label_ in (("any_report","Any"), ("initial","Initial")):
                rows.append(line([title if metric=="any_report" else "",label_,
                                 *[m[c][metric] for c in MAIN]]))
        return "\n".join(rows)
    raise ValueError(part)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", choices=("tasks","split","picks","links"))
    args = parser.parse_args()
    report = run()
    print(tex(report, args.tex) if args.tex else json.dumps(report, indent=2, allow_nan=False))

