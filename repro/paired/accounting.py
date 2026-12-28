"""Recheck the denominator, resource totals and paired run measurements."""
from pathlib import Path
import json
import statistics
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired as p


def compute(rows):
    p.check(len(rows) == 96 and {(x["cell"], x["seed"]) for x in rows} ==
            {(c, s) for c in p.CELLS for s in p.STATES}, "group timing inventory")
    p.check(all(x["seconds"] > 0 and 0 <= x["sum_util_pct"] <= 100*x["samples"]
                and x["samples"] > 0 for x in rows), "resource range")
    n = sum(x["samples"] for x in rows)
    elapsed = sum(x["seconds"] for x in rows)
    return dict(groups=len(rows), seconds=elapsed, gpu_hours=round(elapsed/3600, 3),
                median_minutes=round(statistics.median(x["seconds"] for x in rows)/60, 2),
                samples=n, mean_sample_util=round(sum(x["sum_util_pct"] for x in rows)/n, 2))


def main():
    protocol = p.raw_digest((HERE / "protocol.md").read_bytes())
    p.check(protocol == "0db66ceee3508fb5ed4f1f5e0bddf6aa2ba0ba40a6ef3632a1106d30476e08ce", "changed protocol")
    groups = json.loads((HERE / "utilization.json").read_bytes())
    measures = {k: compute(groups[k]) for k in p.VERSIONS}
    rows = {k: list(p.lines(HERE.parent / ("closed/" + k + ".jsonl.gz")))
            for k in ["qwen", "gemma", "pro", "fresh"]}
    rows["cross"] = list(p.lines(HERE / "original.jsonl.gz"))
    all_rows = [r for block in rows.values() for r in block]
    p.check(len(all_rows) == 19840, "episode count")
    p.check(sum(r["cell"] != "text_warn" for r in rows["fresh"]) == len(rows["cross"]) == 3840,
            "reused episodes")
    result = dict(protocol_sha256=protocol, studies={k:len(v) for k,v in rows.items()},
                  accepted_groups=len(all_rows)//40, episodes=len(all_rows),
                  requests=sum(r["requests"] for r in all_rows), steps=sum(r["steps"] for r in all_rows),
                  paired_group_wall_times=measures)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
