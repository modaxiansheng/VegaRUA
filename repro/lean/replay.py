"""Recompute the fixed PyRUA-Lean comparisons without a simulator or model.

Run python3 -IB repro/lean/replay.py. Add --csv, --zh or --groups to print a table.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COLUMNS = (
    "study", "benchmark", "stage", "method", "group", "assigned", "paired", "technical_missing",
    "lean_success", "vega_success", "lean_pct", "vega_pct", "delta_pp", "wins", "losses", "ties",
    "worst_pp", "best_pp", "paired_p", "pair_ci_low_pp", "pair_ci_high_pp", "positive_lower_bound",
    "complete_tasks", "task_delta_pp", "task_ci_low_pp", "task_ci_high_pp", "task_sign_p",
)
CHINESE = (
    "编号", "基准", "阶段", "方法", "分组", "计划配对", "完整配对", "技术缺失",
    "PyRUA-Lean成功数", "VegaRUA成功数", "PyRUA-Lean成功率(%)", "VegaRUA成功率(%)", "配对差(百分点)",
    "VegaRUA单胜", "原版单胜", "平局", "缺失下界(百分点)", "缺失上界(百分点)", "配对双侧p值",
    "配对区间下限(百分点)", "配对区间上限(百分点)", "缺失下界严格为正",
    "五个初态齐全的任务数", "完整任务平均差(百分点)", "任务区间下限(百分点)", "任务区间上限(百分点)", "任务双侧p值",
)
SIZES = dict(c10=40, c20=200, c40=40, c70=40, c12=34, c42=34, d01=40)


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_data():
    info = json.loads((ROOT / "studies.json").read_text(encoding="utf-8"))
    require(list(info["studies"]) == list(SIZES), "Unexpected study list")
    require(digest(ROOT / "pairs.csv") == info["pairs_sha256"], "Pair file changed")
    for filename, ref in info["files"].items():
        path = (ROOT / filename).resolve()
        require((ROOT / "methods") in path.parents and digest(path) == ref, filename)
    with (ROOT / "pairs.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    validate(rows, info)
    return {key: [r for r in rows if r["study"] == key] for key in SIZES}


def validate(rows, info):
    require(Counter(r["study"] for r in rows) == SIZES, "Unexpected denominator")
    for fields in [("pair",), ("model_seed",), ("benchmark", "suite", "task", "scene_seed", "bank", "position")]:
        require(len({tuple(r[k] for k in fields) for r in rows}) == len(rows), "Duplicate key")
    for r in rows:
        key = r["study"]
        cfg = info["studies"][key]
        require(all(cfg[n] == r[n] for n in ("benchmark", "stage", "method")), "Mixed study")
        require(SIZES[key] == cfg["assigned"], "Study size mismatch")
        controller = "vega_review.py" if key == "d01" else "action_review.py"
        name = f"methods/{r['method']}/{controller}"
        require(cfg["review_sha256"] == info["files"][name], "Wrong controller")
        require(0 <= int(r["model_seed"]) < 2**32 and r["first"] in ("lean", "vega"), "Condition")
        require(int(r["seconds"]) == (5400 if key == "d01" else 7200), "Time budget")
        calls = 100 if key == "d01" or r["group"] == "composite_seen" else 40
        require(int(r["max_calls"]) == calls, "Call budget")
        if key == "d01":
            require(r["bank"] == "2" and int(r["position"]) >= 0 and not r["scene_seed"], "Dojo layout")
        else:
            require(r["scene_seed"].isdigit() and not r["position"] and not r["bank"], "Scene index")
        if r["status"] == "technical_missing":
            require(r["lean"] == r["vega"] == "", "Missing pairs cannot contain scores")
        else:
            require(r["status"] == "paired" and {r["lean"], r["vega"]} <= {"0", "1"}, "Invalid outcome")
    for k, n in SIZES.items():
        subset = [r for r in rows if r["study"] == k]
        require(Counter(r["first"] for r in subset) == {"vega": n//2, "lean": n//2}, "Order balance")
        tasks = defaultdict(list)
        for r in subset:
            tasks[(r["group"], r["suite"], r["task"])].append(r["scene_seed"])
        if k == "c20":
            require(len(tasks) == 40 and all(sorted(t) == list("01234") for t in tasks.values()), "Formal grid")
        else:
            require(len(tasks) == n, "Expected one position per pilot task")


def sign_p(w, l):
    n = w + l
    tail = sum(math.comb(n, i) for i in range(min(w, l) + 1))
    return min(1.0, 2 * tail / 2**n)


def interval(groups, denominator):
    """Integer differences, with optional resampling inside fixed task strata."""
    rng = random.Random(20270102)
    draws = sorted(sum(sum(rng.choices(xs, k=len(xs))) for xs in groups) for _ in range(20000))
    return [100 * draws[i] / denominator for i in (500, 19500)]


def task_analysis(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["group"], r["suite"], r["task"])].append(r)
    strata = defaultdict(list)
    for (family, _, _), task in groups.items():
        if len(task) == 5 and all(r["status"] == "paired" for r in task):
            strata[family].append(sum(int(r["vega"]) - int(r["lean"]) for r in task))
    nets = [x for values in strata.values() for x in values]
    if not nets:
        return [""] * 5
    denom = 5 * len(nets)
    lo, hi = interval(list(strata.values()), denom)
    return [len(nets), 100 * sum(nets) / denom, lo, hi,
            sign_p(sum(x > 0 for x in nets), sum(x < 0 for x in nets))]


def summarize(rows, group="all"):
    first = rows[0]
    ok = [r for r in rows if r["status"] == "paired"]
    n, k = len(rows), len(ok)
    missing = n - k
    lean = sum(int(r["lean"]) for r in ok)
    vega = sum(int(r["vega"]) for r in ok)
    d = [int(r["vega"]) - int(r["lean"]) for r in ok]
    w, l = d.count(1), d.count(-1)
    net = vega - lean
    require(net == w - l, "Net change")
    lo, hi = interval([d], k) if k else ("", "")
    clustered = task_analysis(rows) if first["stage"] == "formal" else [""] * 5
    rates = [100 * x / k for x in (lean, vega, net)] if k else [""] * 3
    return [first["study"], first["benchmark"], first["stage"], first["method"], group, n, k, missing,
            lean, vega, *rates, w, l, k-w-l, 100*(net-missing)/n, 100*(net+missing)/n,
            sign_p(w, l) if k else "", lo, hi, "yes" if net > missing else "no", *clustered]


def table(rows, chinese=False):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CHINESE if chinese else COLUMNS)
    for raw in rows:
        require(len(raw) == len(COLUMNS) == len(CHINESE), "Table width")
        r = list(raw)
        for i, v in enumerate(r):
            if isinstance(v, float):
                r[i] = f"{v:.9f}" if COLUMNS[i].endswith("_p") else f"{v:.4f}"
        if chinese:
            r[2] = {"pilot": "小试", "formal": "等规模验证"}[r[2]]
            r[4] = "总计" if r[4] == "all" else r[4]
            r[21] = "是" if r[21] == "yes" else "否"
        writer.writerow(r)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for name in ["csv", "zh", "groups"]:
        mode.add_argument("--" + name, action="store_true")
    a = parser.parse_args()
    data = read_data()
    overall = [summarize(rows) for rows in data.values()]
    if a.csv or a.zh:
        sys.stdout.write(table(overall, a.zh))
        return
    families = []
    for rows in data.values():
        for x in sorted({r["group"] for r in rows}):
            families.append(summarize([r for r in rows if r["group"] == x], x))
    if a.groups:
        sys.stdout.write(table(families))
        return
    for file, computed in [("results.csv", table(overall)), ("results.zh.csv", table(overall, True)),
                           ("groups.csv", table(families))]:
        require((ROOT / file).read_bytes() == computed.encode(), f"Mismatch in {file}")
    print(f"Verified {len(overall)} studies and {len(families)} group rows, "
          f"{sum(r[5] for r in overall)} assigned and {sum(r[6] for r in overall)} complete pairs.")


if __name__ == "__main__":
    main()
