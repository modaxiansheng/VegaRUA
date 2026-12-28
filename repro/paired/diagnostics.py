"""Exploratory analyses after the paired scores were known.

The task partitions use only distributed labels 16..39. All outcomes on
50..73 are included in each partition, even for policies with no pick.
The bounds vary only the binary outcomes in replaced groups. They are
deterministic ranges on the observed bank, not sampling intervals.
"""
import argparse
import json
import random
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired as p


def old_partition(tables, name):
    old = p.a.load(p.ROOT / ("closed/" + name + ".jsonl.gz"), name)
    keys = sorted(old["text"])
    p.check(set(keys).isdisjoint(p.KEYS), "overlap with new starts")
    eligible = set(k[:2] for k in p.a.matched(old, keys))
    p.check(len(eligible) == 16, "distributed support")
    out = {"task_list": sorted([list(k) for k in eligible])}
    for status in ("present", "absent"):
        starts = [k for k in p.KEYS if (k[:2] in eligible) == (status == "present")]
        u = p.success(tables, starts)
        b = p.mechanism(tables, starts)
        out[status] = {"completion": u, "second_event": b}
    by_task = {}
    for k in p.KEYS:
        by_task[k[:2]] = by_task.get(k[:2], 0) + p.change(tables, k, p.gain)
    a = [x for k, x in sorted(by_task.items()) if k in eligible]
    b = [x for k, x in sorted(by_task.items()) if k not in eligible]
    rng = random.Random(0)
    def diff(left, right):
        return (sum(left) / len(left) - sum(right) / len(right)) / 24
    draws = sorted(diff(rng.choices(a, k=len(a)), rng.choices(b, k=len(b))) for _ in range(10_000))
    out["gap"] = dict(mean=diff(a, b), ci95=[round(draws[i], 4) for i in (250, 9750)])
    return out


def bounded(t, retries, weights, metric):
    base = worst = best = 0
    changed = []
    for v in p.VERSIONS:
        for c in p.CELLS:
            weight = weights[v][c]
            if not weight:
                continue
            for k in p.KEYS:
                score = weight * metric(t[v][c][k])
                base += score
                if (v, c, k[-1]) in retries:
                    changed.append(score)
                    worst += min(0, weight)
                    best += max(0, weight)
                else:
                    worst += score
                    best += score
    return dict(n=len(p.KEYS), affected_terms=len(changed), observed=base,
                observed_terms=sum(changed), minimum=worst, maximum=best)


def bounds(t):
    retries = {(x["version"], x["cell"], x["seed"]) for x in json.loads((HERE / "retries.json").read_bytes())}
    def weights(first):
        return {v: {c: w * sign for c, w in zip(p.CELLS, first)}
                for v, sign in zip(p.VERSIONS, (1, -1))}
    return dict(completion=bounded(t, retries, weights([1, 0, -1, 0]), lambda x: x["solved"]),
                second_event=bounded(t, retries, weights([1, -1, -1, 1]), p.second))


def run(t):
    common = p.strata(t, p.KEYS)["common"]
    matched = set(common)
    rest = [k for k in p.KEYS if k not in matched]
    split = {}
    for label, keys in (("common", common), ("rest", rest)):
        split[label] = dict(completion=p.success(t, keys), any_time=p.success(t, keys, "solved_ever"))
    groups = p.a.blocks([(k[:2],p.change(t,k,p.attenuation)) for k in common])
    means = [s/n for s,n in groups.values()]
    rng = random.Random(0)
    draws = sorted(sum(rng.choices(means, k=len(means)))/len(means) for _ in range(10000))
    equal = {"mean": sum(means)/len(means), "ci95":[round(draws[j],4) for j in (250,9750)]}
    return {"equal_task":equal, "old_support": {name: old_partition(t, name) for name in ("gemma", "qwen")},
            "finite_bounds": bounds(t), "decomposition": split}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=p.ROOT)
    p.setup(ap.parse_args().root)
    table = p.collect()
    p.verify_inputs(table)
    print(json.dumps(run(table), allow_nan=False, indent=2))
