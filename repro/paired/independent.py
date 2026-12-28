"""Independent reconstruction of the primary and secondary contrasts.

Uses no project analysis functions. Checks an already issued paired.json.
"""
from collections import Counter, defaultdict
import gzip
from itertools import product
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
CELLS = ("text", "text_moved", "show", "show_moved")
SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")
KEYS = list(product(SUITES, range(10), range(50, 74)))


def require(x, message):
    if not x:
        raise ValueError(message)


def rows(path, revised=False):
    found = {}
    with gzip.open(path, "rt") as f:
        for r in map(json.loads, f):
            c = r["cell"]
            if revised and c == "text_warn":
                continue
            k = (r["suite"], r["task"], r["seed"])
            require((c, k) not in found, "repeated key")
            found[c, k] = r
    require(set(found) == set(product(CELLS, KEYS)), "missing or unexpected key")
    return found


def sign_distribution(sums):
    weights = Counter({0: 1})
    for v in sums:
        new = Counter()
        for val, count in weights.items():
            new[val + v] += count
            new[val - v] += count
        weights = new
    threshold = abs(sum(sums))
    tail = sum(n for x, n in weights.items() if abs(x) >= threshold)
    return tail / (2 ** len(sums))


def summary(scores):
    if not scores:
        return None
    tasks = defaultdict(list)
    for k, val in scores.items():
        tasks[k[:2]].append(val)
    groups = [tasks[task] for task in sorted(tasks)]
    totals = [sum(values) for values in groups]
    counts = [len(values) for values in groups]
    rng = random.Random(0)
    boot = []
    for _ in range(10000):
        sample = rng.choices(range(len(groups)), k=len(groups))
        boot.append(sum(totals[i] for i in sample) / sum(counts[i] for i in sample))
    boot.sort()
    return {"n": len(scores), "tasks": len(groups), "total": sum(scores.values()),
            "mean": sum(scores.values()) / len(scores), "p": sign_distribution(totals),
            "ci95": [round(boot[i], 4) for i in (250, 9750)]}


def rebuild(orig, rev, exclude):
    u, b, loose, all_starts = {}, {}, {}, {}
    for k in KEYS:
        if k[2] in exclude:
            continue
        # One row vector per start, original first. Cells T, Tm, S, Sm.
        z = [tbl[c, k] for tbl in (orig, rev) for c in CELLS]
        u[k] = sum(w * r["solved"] for w, r in zip((1, 0, -1, 0, -1, 0, 1, 0), z))
        y = [int(r["picked"] and len(r["two"]) == 2 and None not in r["two"] and
                 r["two"][0] != r["two"][1] and r["object"] == r["two"][1]) for r in z]
        all_starts[k] = sum(w * value for w, value in zip((1, -1, -1, 1, -1, 1, 1, -1), y))
        pair = z[0]["two"]
        if len(pair) == 2 and None not in pair and pair[0] != pair[1] and all(r["two"] == pair for r in z):
            loose[k] = all_starts[k]
            if all(r["picked"] for r in z):
                b[k] = all_starts[k]
    return {("success", "D_U"): summary(u), ("mechanism", "D_B"): summary(b),
            ("relaxed", "D_B"): summary(loose), ("all_start_second_event", "D_B"): summary(all_starts)}


def compare(expected, actual):
    for keys, result in expected.items():
        entry = actual[keys[0]][keys[1]]
        if result is None:
            require(entry is None, str(keys))
        else:
            require(all(entry[x] == v for x, v in result.items()), str(keys) + " differs")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=HERE.parent)
    args = ap.parse_args()
    revised = rows(args.root / "closed/fresh.jsonl.gz", True)
    original = rows(HERE / "original.jsonl.gz")
    record = json.loads((HERE / "paired.json").read_bytes())
    exclude = {x["seed"] for x in json.loads((HERE / "retries.json").read_bytes())}
    compare(rebuild(original, revised, set()), record)
    compare(rebuild(original, revised, exclude), record["without_replacements"])
    print("Independent check passed for all starts and for the analysis excluding replaced groups.")


if __name__ == "__main__":
    main()
