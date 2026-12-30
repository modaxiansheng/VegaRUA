"""Descriptive overlap with SPARK v6, Table 1. Python 3.10+, standard library."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SUITES = ("object", "goal", "spatial")
SIX = [f"libero_{suite}_{kind}" for suite in SUITES for kind in ("swap", "task")]
ALL = [f"libero_{suite}_{kind}" for suite in (*SUITES, "10")
       for kind in ("swap", "task", "lan", "object")]
ARMS = ("text", "show")
FIELDS = ("finish", "solved_at_end", "solved_within_budget")


def require(test, detail):
    if not test:
        raise ValueError(detail)


def load_rows():
    rows = {}
    with gzip.open(HERE / "episodes.csv.gz", "rt", encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            if row["panel"] != "PRO":
                require(all(row[k] == "" for k in FIELDS[1:]), "unexpected supplemental endpoint")
                continue
            key = (row["suite"], int(row["task"]), int(row["state"]), row["arm"])
            require(key not in rows, f"duplicate {key}")
            require(all(row[k] in ("0", "1") for k in FIELDS), f"missing or non-binary {key}")
            record = {k: int(row[k]) for k in FIELDS}
            require(record["finish"] <= record["solved_at_end"] <= record["solved_within_budget"],
                    f"endpoint ordering {key}")
            rows[key] = record
    expected = {(s, t, i, a) for s in ALL for t in range(10) for i in range(5) for a in ARMS}
    require(set(rows) == expected, f"unpaired PRO keys: {len(set(rows) ^ expected)}")
    return rows


def summarize(rows, arm, column):
    def count(s):
        return sum(rows[s, t, i, arm][column] for t in range(10) for i in range(5))
    n = [count(s) for s in SIX]
    return dict(counts=n, pct=[2 * x for x in n], six_successes=sum(n),
                mean_pct=round(100 * sum(n) / 300, 1), full_successes=sum(map(count, ALL)))


def audit():
    rows = load_rows()
    own = {a: {f: summarize(rows, a, f) for f in FIELDS} for a in ARMS}
    ext = json.loads((HERE / "spark_v6.json").read_text(encoding="utf8"))
    require([x["suite"] for x in ext["cells"]] == SIX, "SPARK suite order")
    reported = [x["reported_pct"] for x in ext["cells"]]
    require(all(0 <= x <= 100 for x in reported), "SPARK rate outside [0,100]")
    external_mean = round(mean(reported), 1)
    require(external_mean == ext["published_mean_pct"], "SPARK published mean")
    per_cell = ext["tasks_per_cell"] * ext["starts_per_task"]
    require(per_cell == 500, "SPARK denominator")
    return dict(order=SIX, n_per_arm=300, n_per_cell=50, full_n_per_arm=800,
                VegaRUA=own, SPARK=dict(pct=reported, mean_pct=external_mean,
                                        n_per_cell=per_cell, n=per_cell * len(SIX), source=ext["url"]))


def tex(result):
    def row(label, rule, data):
        cells = [f"{x:.1f}" for x in data["pct"] + [data["mean_pct"]]]
        print(" & ".join([label, rule] + cells) + r"\\")
    for a in ARMS:
        data = result["VegaRUA"][a]
        row("VegaRUA " + a, "Finish", data["finish"])
        row("VegaRUA " + a, "Within budget", data["solved_within_budget"])
    print(r"\midrule")
    row("SPARK", "Strict", result["SPARK"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", action="store_true", help="emit the five table rows")
    args = parser.parse_args()
    result = audit()
    if args.tex:
        tex(result)
    else:
        print(json.dumps(result, indent=2))
