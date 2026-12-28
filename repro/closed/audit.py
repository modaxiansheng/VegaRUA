#!/usr/bin/env python3
"""Recompute the paired closed-loop analyses from the released episode tables."""

import argparse
import gzip
import json
import math
import random
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PERTURBATIONS = ("lan", "object", "swap", "task")
PRO_SUITES = {f"{s}_{p}": (s, p) for s, p in product(SUITES, PERTURBATIONS)}
NORMAL = ("show", "text")
MAIN = ("text", "text_moved", "show", "show_moved")
PAIRS = (("show_moved", "text_moved"), NORMAL, ("text_moved", "text"),
         ("show_moved", "show"), ("text_warn", "text"), ("show", "text_warn"))
STRATA = {"first_right": [True, False], "second_right": [False, True],
          "neither": [False, False], "both": [True, True]}
STATES = {"qwen": range(16, 40), "gemma": range(16, 40),
          "fresh": range(50, 74), "pro": range(5)}
COSTS = ("steps", "requests", "input_tokens", "output_tokens", "policy_wall_s")
DRAWS = 10_000


def validate(row):
    for field in ("doubt", "picked", "linked", "skipped", "solved"):
        if type(row[field]) is not bool:
            raise ValueError(f"invalid {field}")
    if "solved_ever" in row and type(row["solved_ever"]) is not bool:
        raise ValueError("invalid solved_ever")
    for field in ("task", "seed", *COSTS):
        types = (int, float) if field == "policy_wall_s" else (int,)
        if type(row[field]) not in types or not math.isfinite(row[field]) or row[field] < 0:
            raise ValueError(f"invalid {field}")
    two, labels = row["two"], row["two_right"]
    if (not isinstance(two, list) or not isinstance(labels, list)
            or len(two) != len(labels) or len(two) not in (0, 2)
            or any(type(x) is not bool for x in labels)
            or any(x is not None and not isinstance(x, str) for x in [*two, row["object"]])):
        raise ValueError("malformed candidates")
    if not row["doubt"] and (two or row["picked"] or row["skipped"]):
        raise ValueError("event without a reported ambiguity")
    if row["picked"]:
        if type(row["right"]) is not bool or (row["right"] and row["object"] is None):
            raise ValueError("invalid pick outcome")
    elif row["right"] is not None or row["object"] is not None or row["linked"]:
        raise ValueError("pick data without a pick")


def load(path, name):
    cells = NORMAL if name == "pro" else (*MAIN, "text_warn")
    suites = PRO_SUITES if name == "pro" else SUITES
    required = set(product(suites, range(10), STATES[name]))
    table = {c: {} for c in cells}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                validate(row)
                cell, key = row["cell"], (row["suite"], row["task"], row["seed"])
                if cell not in table or key not in required or key in table[cell]:
                    raise ValueError(f"unexpected or duplicate episode {cell} {key}")
                table[cell][key] = row
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path.name}, line {i}: {exc}") from exc
    for cell, rows in table.items():
        if rows.keys() != required:
            raise ValueError(f"{path.name}, {cell}: missing {len(required - rows.keys())} episodes")
    if len({"solved_ever" in row for rows in table.values() for row in rows.values()}) != 1:
        raise ValueError(f"{path.name}: incomplete solved_ever column")
    return table


def base(key):
    suite, task, _ = key
    return PRO_SUITES.get(suite, (suite, None))[0], task


def blocks(pairs):
    groups = defaultdict(list)
    for task, value in pairs:
        groups[task].append(value)
    return {task: (sum(values), len(values)) for task, values in sorted(groups.items())}


def flip_p(totals):
    """Exact two-sided test. Zeros leave the sign distribution unchanged."""
    observed = abs(sum(totals))
    if not observed:
        return 1.0
    # By symmetry, double the positive tail. Negating a subset of the
    # absolute totals subtracts twice its sum from the all-positive sum.
    weights = [abs(x) for x in totals if x]
    limit = (sum(weights) - observed) // 2

    def subsets(part):
        counts = Counter({0: 1})
        for w in part:
            counts.update({s + w: n for s, n in counts.items() if s + w <= limit})
        return counts

    # Equal-task means may have a large common denominator. Use two
    # half-distributions to bound enumeration by 2**20 for 40 base tasks.
    left, right = subsets(weights[::2]), subsets(weights[1::2])
    sums = sorted(right)
    cumulative = [0]
    for s in sums:
        cumulative.append(cumulative[-1] + right[s])
    tail = sum(n * cumulative[bisect_right(sums, limit - s)] for s, n in left.items())
    return (2 * tail) / (1 << len(weights))


@lru_cache(maxsize=256)
def interval(groups):
    """Resample whole tasks, then recompute the pooled paired difference."""
    rng = random.Random(0)
    values = []
    for _ in range(DRAWS):
        sample = rng.choices(groups, k=len(groups))
        values.append(sum(s for s, _ in sample) / sum(n for _, n in sample))
    values.sort()
    return [round(values[i], 4) for i in (250, 9750)]


def test(pairs):
    if not pairs:
        return None
    groups = tuple(blocks(pairs).values())
    totals = [s for s, _ in groups]
    return dict(mean=round(sum(totals) / len(pairs), 4), ci95=interval(groups),
                p=round(flip_p(totals), 5))


def holds(stat):
    return bool(stat and stat["mean"] > 0 and stat["p"] < 0.05)


def matched(table, keys, cells=MAIN, require_pick=True):
    result = []
    for key in keys:
        rows = [table[c][key] for c in cells]
        two = rows[0]["two"]
        if len(two) == 2 and None not in two and two[0] != two[1]:
            if all(r["two"] == two and (r["picked"] or not require_pick) for r in rows):
                result.append(key)
    return result


def choice(row):
    if not row["picked"]:
        return "no pick"
    if row["object"] == row["two"][0]:
        return "first"
    if row["object"] == row["two"][1]:
        return "second"
    return "other"


def effects(table, keys):
    choices = {c: [choice(table[c][k]) for k in keys] for c in MAIN}
    changes = {}
    for c in ("text", "show"):
        changes[c] = [(base(k), (after == "second") - (before == "second"))
                      for k, before, after in zip(keys, choices[c], choices[c + "_moved"])]
    gap = [(task, t - s) for (task, t), (_, s) in zip(changes["text"], changes["show"])]
    result = dict(n=len(keys), tasks=len(blocks(gap)),
                  picks={c: dict(Counter(choices[c])) for c in MAIN},
                  from_a_doubt={c: sum(table[c][k]["linked"] for k in keys) for c in MAIN},
                  text_effect=test(changes["text"]), show_effect=test(changes["show"]),
                  text_minus_show=test(gap))
    return result, gap


def sensitivity(gap):
    if not gap:
        return None
    groups = blocks(gap)
    total = sum(s for s, _ in groups.values())
    means = [Fraction(s, n) for s, n in groups.values()]
    scale = math.lcm(*(m.denominator for m in means))
    equal_totals = [int(m * scale) for m in means]
    omitted = {f"{suite}/{task}": round((total - s) / (len(gap) - n), 6)
               for (suite, task), (s, n) in groups.items() if n < len(gap)}
    return dict(tasks=len(groups),
                positive=sum(v > 0 for v in means), negative=sum(v < 0 for v in means),
                zero=sum(v == 0 for v in means),
                equal_task=dict(mean=round(float(sum(means) / len(means)), 6),
                                p=round(flip_p(equal_totals), 8)),
                leave_one_task_out_range=[min(omitted.values()), max(omitted.values())] if omitted else None,
                leave_one_task_out=omitted,
                task_totals={f"{suite}/{task}": dict(sum=s, n=n)
                             for (suite, task), (s, n) in groups.items()})


def compare(table, keys, pair=NORMAL, metric="solved", perturbed=False):
    a, b = (table[c] for c in pair)
    both = [k for k in keys if a[k][metric] is not None and b[k][metric] is not None]
    diffs = [(k[:2] if perturbed else base(k), a[k][metric] - b[k][metric]) for k in both]
    result = dict(n=len(both), tasks=len(blocks(diffs)))
    if both:
        stat = test(diffs)
        result.update(a=sum(a[k][metric] for k in both), b=sum(b[k][metric] for k in both),
                      diff=stat["mean"], ci95=stat["ci95"], p=stat["p"])
    return result


def describe(rows):
    costs = {field: math.fsum(r[field] for r in rows) for field in COSTS}
    costs["total_tokens"] = costs["input_tokens"] + costs["output_tokens"]
    out = {field: sum(r[field] for r in rows)
           for field in ("solved", "doubt", "picked", "linked", "skipped")}
    out.update(n=len(rows), right=sum(r["right"] is True for r in rows),
               means={k: round(v / len(rows), 4) for k, v in costs.items()},
               totals={k: round(v, 4) if k == "policy_wall_s" else int(v) for k, v in costs.items()})
    if "solved_ever" in rows[0]:
        out["solved_ever"] = sum(r["solved_ever"] for r in rows)
    return out


def normal(table, keys):
    cells = {c: describe([table[c][k] for k in keys]) for c in NORMAL}
    counts = Counter((table["show"][k]["solved"], table["text"][k]["solved"]) for k in keys)
    cross = dict(show_only=counts[True, False], text_only=counts[False, True],
                 both=counts[True, True], neither=counts[False, False])
    return dict(cells=cells, solved=compare(table, keys), discordance=cross,
                right=compare(table, keys, metric="right"))


def audit(table, name):
    keys = sorted(table["text"])
    states = STATES[name]
    pairs = (NORMAL,) if name == "pro" else PAIRS
    out = dict(states=[states[0], states[-1]], episodes=len(keys) * len(table),
               cells={c: describe([rows[k] for k in keys]) for c, rows in table.items()},
               pairs={" - ".join(pair): {m: compare(table, keys, pair, m) for m in ("right", "solved")}
                      for pair in pairs},
               normal=normal(table, keys),
               by_suite={s: normal(table, [k for k in keys if base(k)[0] == s]) for s in SUITES})
    if "solved_ever" in table["text"][keys[0]]:
        out["normal"]["solved_ever"] = compare(table, keys, metric="solved_ever")
    if name == "pro":
        primary = out["normal"]["solved"]
        out.update(primary=primary, passed=primary["diff"] > 0 and primary["p"] < 0.05,
                   by_perturbation={p: normal(table, [k for k in keys if PRO_SUITES[k[0]][1] == p])
                                    for p in PERTURBATIONS},
                   perturbed_clusters={m: compare(table, keys, metric=m, perturbed=True)
                                       for m in ("right", "solved")})
        return out

    picked = matched(table, keys)
    primary, gap = effects(table, picked)
    out.update(primary=primary, steers=holds(primary["text_effect"]),
               weakens=holds(primary["text_minus_show"]), sensitivity_B=sensitivity(gap))
    loose = matched(table, keys, require_pick=False)
    out["every_doubt"], _ = effects(table, loose)
    out["by_right_object"] = {
        group: effects(table, [k for k in picked if table["text"][k]["two_right"] == pattern])[0]
        for group, pattern in STRATA.items()
    }
    warned = matched(table, keys, cells=("show", "text_warn"))
    differences = [(base(k), table["show"][k]["right"] - table["text_warn"][k]["right"])
                   for k in warned]
    out["warning"] = dict(n=len(warned), right={c: sum(table[c][k]["right"] for k in warned)
                                               for c in ("show", "text_warn")},
                          show_minus_warning=test(differences))
    out["warning_tasks"] = len(blocks(differences))
    out["beats_the_warning"] = holds(out["warning"]["show_minus_warning"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*", help="one or more of the four .jsonl.gz files")
    args = parser.parse_args()
    names = {f"{name}.jsonl.gz": name for name in STATES}
    files = args.files or [Path(__file__).resolve().parent / f for f in names]
    tables = {}
    for path in files:
        if path.name not in names or names[path.name] in tables:
            parser.error(f"unrecognized or repeated input {path.name}")
        name = names[path.name]
        try:
            tables[name] = load(path, name)
        except (EOFError, OSError, ValueError) as exc:
            parser.error(str(exc))
    results = {name: audit(table, name) for name, table in tables.items()}
    json.dump(results, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
