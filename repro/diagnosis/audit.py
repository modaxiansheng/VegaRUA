"""Recompute the exploratory, original-interface diagnosis from the anonymous tables."""
import collections
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
KEYS = set(itertools.product(SUITES, range(10), range(16, 40)))
ARMS = ("text", "text_moved", "show", "show_moved")
KEY_HASH = {
    "gemma": "ec8735a639b30378c6e92ba218faecfe166627dd43d95b3b0e2b092e81291ce4",
    "qwen": "28a3187d05da7a37cba751e2b11cecf97c7fcdfaa1bf6ada63bb162eea9ead0c",
    "shared": "c4e2bc3f2c964de004f04956518cbdc0af47a1ade26f5c508f1351d4968ccbe8",
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            k = x["suite"], x["task"], x["seed"]
            check(k in KEYS, "unexpected task or initial state")
            yield k, x


def closed(model):
    data = {k: {} for k in KEYS}
    for k, row in read(HERE.parent / "closed" / (model + ".jsonl.gz")):
        c = row["cell"]
        check(c not in data[k] and type(row["solved"]) is bool, "invalid closed-loop key or result")
        data[k][c] = row
    check(all(set(v) == set(ARMS) | {"text_warn"} for v in data.values()), "incomplete closed-loop table")
    return data


def membership(data):
    out = set()
    for k, cells in data.items():
        pair = cells["text"]["two"]
        if (len(pair) == 2 and len(set(pair)) == 2 and None not in pair and
                all(cells[c]["two"] == pair and cells[c]["picked"] for c in ARMS)):
            out.add((*k, *pair))
    return out


def verify_sample(name, keys):
    digest = hashlib.sha256(json.dumps(sorted(keys)).encode()).hexdigest()
    check(digest == KEY_HASH[name], "matched set differs from the original diagnostic report")
    return {"n": len(keys), "tasks": len({k[:2] for k in keys}), "ordered_keys_sha256": digest}


def read_events(tables, primary):
    expected = {(m, c, k) for m, cells in (("gemma", ("text", "show")), ("qwen", ("show",)))
                for c in cells for k in (KEYS if m == "gemma" else primary[m])}
    events = {}
    for k, x in read(HERE / "events.jsonl.gz"):
        m, c = x["model"], x["cell"]
        key = m, c, k
        check(key in expected and key not in events, "missing or repeated event key")
        row = tables[m][k][c]
        check(x["solved"] == row["solved"] and (x["source"] is not None) == row["linked"] and
              (x["doubt_step"] is not None) == row["doubt"] and (x["pick_step"] is not None) == row["picked"],
              "event and scored records disagree")
        check(type(x["accepted"]) is int and x["accepted"] >= int(row["picked"]) and
              all(type(x[f]) is bool for f in ("solved", "claimed_success", "held")), "bad event data")
        if row["picked"]:
            check(0 <= x["doubt_step"] <= x["pick_step"], "misordered decision events")
        v = x["visual"]
        if v is not None:
            check(k in primary[m] and c == "show" and 0 <= v["start"] <= x["doubt_step"] <= v["end"],
                  "feedback outside cell")
            check((x["pick_step"] < v["end"]) == (v["next_cell"] is None), "unexpected syntax coverage")
            if v["next_cell"] is not None:
                check(set(v["next_cell"]) == {"locate", "same_query", "candidates"} and
                      all(type(f) is bool for f in v["next_cell"].values()), "missing syntax indicator")
        events[key] = x
    check(set(events) == expected, "events do not cover requested episodes")
    return events


def picture_stats(events, model, keys):
    sample = [events[model, "show", k] for k in keys]
    shown = [e for e in sample if e["visual"] is not None]
    later = [e["visual"]["next_cell"] for e in shown if e["pick_step"] >= e["visual"]["end"]]
    return dict(n=len(sample), pictures=len(shown),
                earlier_pick=sum(e["pick_step"] < e["visual"]["end"] for e in shown),
                same_step_pick=sum(e["pick_step"] == e["visual"]["end"] for e in shown),
                later_pick=sum(e["pick_step"] > e["visual"]["end"] for e in shown),
                steps_after_doubt=sum(e["doubt_step"] < e["visual"]["end"] for e in shown),
                empty_stdout=sum(e["visual"]["empty_stdout"] for e in shown),
                first_source=sum(e["source"] == 0 for e in sample),
                any_source=sum(e["source"] is not None for e in sample),
                next_cells=len(later),
                next_locate=sum(e["locate"] for e in later),
                next_repeat_literal=sum(e["same_query"] for e in later),
                next_candidates_key=sum(e["candidates"] for e in later))


def partition(data, events):
    groups = collections.defaultdict(list)
    both = []
    for k, cells in data.items():
        t, s = cells["text"], cells["show"]
        if t["picked"] and s["picked"]:
            group = f'right_{int(t["right"])}{int(s["right"])}'
            both.append(k)
        elif not (s["doubt"] or t["doubt"]):
            group = "no_doubt_either"
        else:
            group = "remaining"
        groups[group].append(k)

    def solved(keys):
        a, b = [sum(data[k][c]["solved"] for k in keys) for c in ("text", "show")]
        return dict(n=len(keys), text=a, show=b, delta=b - a)

    def picks(cell):
        rows = [data[k][cell] for k in both]
        right = sum(r["right"] for r in rows)
        out = {"right": right}
        if events is not None:
            out["right_and_held"] = sum(data[k][cell]["right"] and events["gemma", cell, k]["held"] for k in both)
        return out

    table = {g: solved(v) for g, v in sorted(groups.items())}
    total = solved(KEYS)
    check(all(sum(r[f] for r in table.values()) == v for f, v in total.items()), "strata do not sum to total")
    suite = {s: solved([k for k in KEYS if k[0] == s]) for s in SUITES}
    task = {f"{s}/t{t}": solved([k for k in KEYS if k[:2] == (s, t)])
            for s, t in sorted({k[:2] for k in KEYS})}
    mugs = dict(task["libero_10/t4"])
    if events is not None:
        for c in ("text", "show"):
            selected = [events["gemma", c, k] for k in KEYS if k[:2] == ("libero_10", 4)]
            bad = [r for r in selected if r["accepted"] == 1 and r["claimed_success"] and not r["solved"]]
            mugs[c + "_one_pick_false_finish"] = len(bad)
            mugs[c + "_one_pick_false_finish_states"] = sorted(r["seed"] for r in bad)
    return dict(both_picked=solved(both), text=picks("text"), show=picks("show"), strata=table,
                all=total, by_suite=suite, two_mugs=mugs, by_task=task)


def main():
    tables = {m: closed(m) for m in ("gemma", "qwen")}
    matches = {m: membership(t) for m, t in tables.items()}
    matches["shared"] = matches["gemma"] & matches["qwen"]
    report = dict(post_hoc=True, scope="original interface", rows={m: len(t)*5 for m, t in tables.items()},
                  membership={m: verify_sample(m, k) for m, k in matches.items()})
    sample = {m: {k[:3] for k in values} for m, values in matches.items()}
    if sys.argv[1:] == ["--closed-only"]:
        events = None
        report["events_checked"] = False
    elif len(sys.argv) == 1:
        events = read_events(tables, sample)
        report.update(events_checked=True, event_rows=len(events),
                      primary={m: picture_stats(events, m, sample[m]) for m in tables},
                      shared={m: picture_stats(events, m, sample["shared"]) for m in tables})
    else:
        sys.exit("use audit.py [--closed-only]")
    report["gemma_decomposition"] = partition(tables["gemma"], events)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
