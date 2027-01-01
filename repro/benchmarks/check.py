"""Rebuild both five-benchmark tables from compact per-start records.

Run with Python 3.12 and NumPy, without -O. No network, policy runtime or GPU.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE / "controllers"), str(ROOT / "external")]
import native_stats as ns
import paired_stats
import program_verify

MODELS = ("gemma", "qwen")
ARMS = ("text", "show", "view")
LABEL = {"text": "T", "show": "V", "view": "P"}
BENCH = ("LIBERO", "LIBERO-PRO")
FILES = ("closed/fresh", "replication/qwen_revised", "closed/pro")
HEADER = ("benchmark", "study", "protocol", "endpoint", "n_per_arm",
          "baseline", "baseline_count", "baseline_pct", "evaluated",
          "evaluated_count", "evaluated_pct", "difference_pp", "source")
ROWS = []


def read(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return json.load(f)


def lines(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(count, n):
    return str((Decimal(count * 100) / n).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def point(benchmark, study, protocol, endpoint, source, n, arm, count, base="", old=None):
    assert 0 <= count <= n and n > 0
    assert (old is None) == (not base)
    assert (ROOT / source).is_file()
    if base:
        assert 0 <= old <= n
        old_pct, change = pct(old, n), pct(count - old, n)
    else:
        old, old_pct, change = "", "", ""
    ROWS.append([str(x) for x in (benchmark, study, protocol, endpoint, n,
                base, old, old_pct, arm, count, pct(count, n), change, source)])


def programs():
    for source, name, n, bench in zip(FILES,
            ("Gemma 4 revised", "Qwen3.8-27B revised", "Gemma 4 four perturbations"),
            (960, 960, 800), (0, 0, 1), strict=True):
        path = source + ".jsonl.gz"
        arms = defaultdict(dict)
        for a in lines(ROOT / path):
            cell = a["cell"]
            if cell not in ("text", "show"):
                continue
            k = a["suite"], a["task"], a["seed"]
            assert k not in arms[cell] and 0 <= a["solved"] <= a["solved_ever"] <= 1
            arms[cell][k] = a
        assert len(arms["show"]) == n and arms["show"].keys() == arms["text"].keys()
        for metric, endpoint in (("solved_ever", "ever"), ("solved", "finish")):
            values = {arm: sum(a[metric] for a in data.values()) for arm, data in arms.items()}
            point(BENCH[bench], "paired program", name, endpoint, path,
                  n, "show", values["show"], "text", values["text"])


def robotwin():
    directory = HERE / "robotwin"
    receipt = json.loads((directory / "receipt.json").read_bytes())
    assert len(receipt["hashes"]) == 2
    for file, sha in receipt["hashes"].items():
        assert digest(directory / file) == sha
    old = "external/records/program.json.gz"
    new = "benchmarks/robotwin/episodes.json.gz"
    previous = read(ROOT / old)
    pilot = read(ROOT / new)
    with (directory / "cases.csv").open(encoding="utf8", newline="") as f:
        cases = list(csv.DictReader(f))
    index = {(i["id"], i["model"], i["condition"]): i for i in cases}
    assert len(index) == len(cases) == len(pilot) == 300
    starts = {}
    for a in pilot:
        k, m, c = a["id"], a["model"], a["arm"]
        r = index[k, m, LABEL[c]]
        start = dict(id=k, seed=int(r["seed"]), task=r["task"])
        assert starts.setdefault(k, start) == start
        assert int(r["order"]) == a["order"] + 1
        assert int(r["model_seed"]) == a["seed"]
        assert int(r["attached_pairs"]) == a["n_attached_pairs"]
        assert r["complete_triplet_pair"] == r["valid"] == "1" and not r["technical_gap"]
        for name in ("native", "ticks", "reports"):
            assert int(r[name]) == a[name]
    program_verify.check_keys(pilot, starts.values(), expected=50)
    program_verify.verify(pilot, json.loads((directory / "summary.json").read_bytes()))
    original_starts = read(ROOT / "external/records/program_starts.json.gz")
    assert {r["seed"] for r in original_starts}.isdisjoint(s["seed"] for s in starts.values())
    assert {r["task"] for r in original_starts} == {s["task"] for s in starts.values()}
    for data, source, method, n, gaps, third in (
        (previous, old, "original route", 465, 9, 22), (pilot, new, "corrected pilot", 50, 0, 18)
    ):
        idx = {(a["id"], a["model"], a["arm"]): a for a in data}
        ids = sorted({k for k, _, _ in idx})
        assert len(idx) == len(data) and idx.keys() == set(product(ids, MODELS, ARMS))
        assert sum(not a["valid"] for a in data) == gaps
        complete = [k for k in ids if all(idx[k, m, c]["valid"] for m, c in product(MODELS, ARMS))]
        assert len(complete) == n
        count = {c: sum(idx[k, m, c]["native"] for k, m in product(complete, MODELS)) for c in ARMS}
        assert count["view"] == third
        point("RoboTwin 2.0", "paired program", method, "ever", source,
              2 * n, "show", count["show"], "text", count["text"])
    attached = [(idx[k, m, "show"], idx[k, m, "text"]) for k, m in product(complete, MODELS)
                if idx[k, m, "show"]["n_attached_pairs"]]
    assert len(attached) == 17 and sum(v["native"] for v, _ in attached) == 3
    assert all(v["native"] == t["native"] for v, t in attached)


def scaled():
    path = "scale/records.jsonl.gz"
    records = lines(ROOT / path)
    for i, n, lost, end in ((0, 2000, 0, 1021), (1, 10000, 3, 5034)):
        a = [r for r in records if (r["variant"] != "lib") == bool(i)]
        assert len({r["tag"] for r in a}) == len(a) == n
        assert sum(not r["measured"] for r in a) == lost
        assert sum(r["reused"] for r in a) == 800 * i and sum(r["at_end"] for r in a if r["measured"]) == end
        for key, name in (("native", "ever"), ("finish", "finish")):
            point(BENCH[i], "single condition", "Gemma 4", name, path, n,
                  "show", sum(r[key] for r in a))


def native(i):
    path = "benchmarks/controllers/" + ("lib", "pro")[i] + ".json.gz"
    report = read(ROOT / path)
    events = report["items"]
    assert report["comparable_rank"] is None and report["domain"] == ("lib", "pro")[i]
    for k, a in events.items():
        suite = next(s for s in ns.SUITES if k.startswith(s + "_"))
        assert a["tag"] == k and not a["missing"]
        assert a["native"] is (a["first"] is not None)
        assert type(a["terminal"]) is bool and a["terminal"] <= a["native"]
        assert 0 <= a["steps"] <= ns.LIMITS[suite]
        if a["native"]:
            assert 0 <= a["first"] <= a["steps"]
    stats = (ns.table, ns.arrange)[i](events)
    assert stats == report["summary"]
    for key, name in (("native", "ever"), ("terminal", "at_exit")):
        point(BENCH[i], "single condition", "fixed rules", name, path,
              len(events), "rule policy", stats["all"][key]["count"])


def choices():
    for file, benchmark, label, n in (("blocks", "RoboTwin 2.0", "four block tasks", 391),
            ("dtower", "RoboDojo", "ordered stack", 40), ("rcg", "RoboCasa365", "OpenDrawer", 120)):
        source = f"external/records/{file}.json.gz"
        data = read(ROOT / source)
        if file == "dtower":
            assert len(data) == 80 and not any(v["gaps"] for v in data)
            data = [v for v in data if v["task"] == "stack_blocks_by_language"]
        assert len({v["id"] for v in data}) == len(data) == n
        field = "ever" if file == "rcg" else "native"
        values = [sum(row["decisions"][m][c][field] for row in data for m in MODELS)
                  for c in ("T0", "V0", "P0")]
        assert values[2] == {"blocks": 429, "dtower": 5, "rcg": 162}[file]
        point(benchmark, "fixed action", label, "ever", source, n * 2,
              "V0", values[1], "T0", values[0])


def development(i):
    source = "benchmarks/controllers/dev_" + ("lib", "pro")[i] + ".json.gz"
    report = read(ROOT / source)
    items = report["items"]
    tasks = [f"{s}_t{t}" for s in ns.SUITES for t in range(10)]
    assert len(items) == len({r["key"] for r in items}) == 800
    expected, groups = set(), defaultdict(list)
    for s, t in product(ns.SUITES, range(10)):
        if i:
            expected.update(f"pdev-{s}_{v}-{t}-{j:03d}" for v, j in product(ns.CATEGORIES, range(6, 10)))
        else:
            expected.update(f"dev-{s}-{t}-{j:04d}" for j in range(200, 220))
    assert expected == {r["key"] for r in items}
    for r in items:
        s, t = r["task"].rsplit("_t", 1)
        head = f"pdev-{s}_{r['variant']}" if i else f"dev-{s}"
        assert r["key"].startswith(f"{head}-{t}-")
        a, b = r["before"], r["after"]
        assert max(a["steps"], b["steps"]) <= ns.LIMITS[s]
        if r["shared"]:
            assert not i and a == b
            b = a
        groups[r["task"]].append((a, b))
    if i:
        counts = Counter((r["task"], r["variant"], r["first_arm"]) for r in items)
        assert counts == Counter({k: 2 for k in product(tasks, ns.CATEGORIES, ("before", "after"))})
    stats = paired_stats.analysis([groups[task] for task in tasks])
    assert stats == report["summary"] and stats["shared"] == (300, 0)[i]
    for key, name in (("native", "ever"), ("final", "at_exit")):
        point(BENCH[i], "development", "generated layouts", name, source, len(items),
              ("revised", "v2")[i], stats[key]["after"], ("original", "v0")[i], stats[key]["before"])


def main():
    if not __debug__:
        raise RuntimeError("Assertions are required. Run without -O.")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--csv", action="store_true", help="Write the rebuilt English table to stdout")
    flags = args.parse_args()
    ROWS.clear()
    programs()
    robotwin()
    native(0)
    scaled()
    native(1)
    choices()
    development(0)
    development(1)
    assert len(ROWS) == 23 and len({tuple(r[:3]) for r in ROWS}) == 14
    assert len({r[0] for r in ROWS}) == 5
    with (HERE / "results.zh.csv").open(encoding="utf-8-sig", newline="") as f:
        original = list(csv.reader(f))[1:]
    assert len(original) == len(ROWS)
    for x, y in zip(ROWS, original, strict=True):
        assert [x[k] for k in (0, 4, 6, 7, 9, 10, 11)] == [y[k].rstrip("%") for k in (0, 4, 6, 7, 9, 10, 11)], (x, y)
        assert y[3] == {"ever": "预算内达成", "finish": "有效结束", "at_exit": "退出时满足"}[x[3]]
        assert y[14] == x[12]
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(ROWS)
    if flags.csv:
        sys.stdout.write(out.getvalue())
    else:
        assert (HERE / "results.csv").read_bytes() == out.getvalue().encode("utf8")
        print("Verified 5 benchmarks, 14 study groups and 23 endpoint rows in both result tables.")


if __name__ == "__main__":
    main()
