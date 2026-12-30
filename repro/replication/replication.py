"""Offline verification for revised Qwen, with a prespecified decision and separate sensitivity results."""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "closed"))
import audit
from correction import summarize_table
from fresh_sensitivity import exclude_retries


def check(case, message):
    if not case:
        raise ValueError(message)


def validate(table, groups):
    arms = {*audit.MAIN, "text_warn"}
    indices = set(audit.STATES["fresh"])
    got = set()
    retries = []
    for row in groups:
        k = row["seed"], row["cell"]
        check(k not in got and k[0] in indices and k[1] in arms, "bad group key")
        got.add(k)
        n = row["accepted_attempt"]
        check(n in (1, 2, 3) and len(row["excluded_reasons"]) == n - 1, "invalid attempt history")
        check(set(row["excluded_reasons"]) <= {"context"}, "unexpected failure")
        if n > 1:
            retries.append(row)
    check(len(got) == 120 and len(table) == 5, "missing group")
    for cell in table:
        check(len(table[cell]) == 960, "incomplete arm")
        for row in table[cell].values():
            check(type(row["solved_at_end"]) is bool and
                  row["solved"] <= row["solved_at_end"] <= row["solved_ever"], "endpoint order")
    return retries


def outcome(result):
    # Only A and B on four-way matched starts determine replication.
    primary = result["steers"] and result["weakens"]
    loose = result["every_doubt"]
    both = audit.holds(loose["text_effect"]) and audit.holds(loose["text_minus_show"])
    return {"A": result["steers"], "B": result["weakens"], "replicates": primary,
            "missing_pick_check": both, "supplementary_C": result["beats_the_warning"]}


def distribution(table):
    keys = sorted(table["text"])
    by_task = {}
    for i in keys:
        label = f"{i[0]}/{i[1]}"
        a = by_task.setdefault(label, [0, 0])
        for j, arm in enumerate(("text", "show")):
            a[j] += int(table[arm][i]["solved"])
    diffs = [s - t for t, s in by_task.values()]
    check(len(diffs) == 40, "missing tasks")
    return dict(text_and_show=by_task,
                positive=sum(d > 0 for d in diffs), negative=sum(d < 0 for d in diffs),
                tied=diffs.count(0), net=sum(diffs))


def run():
    # "fresh" sets the suite names, labels 50-73, and arms only. No Gemma rows are loaded.
    table = audit.load(HERE / "qwen_revised.jsonl.gz", "fresh")
    groups = json.loads((HERE / "groups.json").read_text(encoding="utf8"))
    retries = validate(table, groups)
    main = audit.audit(table, "fresh")
    secondary = exclude_retries(table, retries)
    totals = distribution(table)
    check(totals["net"] == main["cells"]["show"]["solved"] - main["cells"]["text"]["solved"],
          "task total mismatch")
    return dict(model="Qwen3.8-27B", groups=len(groups), attempts=sum(r["accepted_attempt"] for r in groups),
                accepted_attempts=dict(sorted(Counter(r["accepted_attempt"] for r in groups).items())),
                decision=outcome(main), main=main, completion_by_task=totals,
                terminal_goals={a: sum(r["solved_at_end"] for r in rows.values()) for a, rows in table.items()},
                exploratory_choices=summarize_table(table),
                excluding_retried_indices=secondary)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
