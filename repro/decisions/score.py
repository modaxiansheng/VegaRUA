"""Validate and score completed forced-choice runs. Only this side reads labels."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "history")]
import inputs
import format_answer as grammar
import check as history


def material(which):
    meta = inputs.inventory(which)
    stored = history.read("step")
    targets = {r["id"]: stored["truth"][r["id"]] for r in meta}
    for r in meta:
        t = targets[r["id"]]
        inputs.require(r["source"] == t["source"] and len(t["objects"]) == r["candidates"], "labels")
        expected = inputs.CONDITIONS if t["moves"] else ("text","show","text_plain")
        inputs.require(list(expected) == r["conditions"], "unexpected condition")
    return targets


def parse_row(r, n):
    name = grammar.named(r["text"], r["finish"])
    index = grammar.parse(r["text"], n, r["finish"])
    return (r["id"], r["condition"], r["sample"], index, name)


def completed(out):
    run = json.loads((out / "run.json").read_bytes())
    which = run["bank"]
    meta = inputs.inventory(which)
    expected = {(r["id"],c,k):r["candidates"] for r in meta for c in r["conditions"] for k in range(inputs.SAMPLES)}
    known = json.loads((HERE/"split.json").read_bytes())
    inputs.require(run["messages_sha256"] == known["message_digests"][which], "logical inputs changed")
    inputs.require(run["keys"] == len(meta) and isinstance(run["chat_template_kwargs"],dict)
                   and all(isinstance(run[x],str) and run[x].strip() for x in ("model","method","revision")),
                   "invalid run metadata")
    inputs.require(run["inventory"] == known["inventories"][which],
                   "input bank fingerprint changed")
    inputs.require(run["sampling"] == inputs.SAMPLING and run["samples"] == inputs.SAMPLES, "sampling changed")
    records = []
    for line in (out/"answers.jsonl").read_bytes().splitlines(keepends=True):
        inputs.require(line.endswith(b"\n"), "incomplete answer at end of file")
        r = json.loads(line)
        inputs.require((r["text"] is None or isinstance(r["text"],str)) and isinstance(r["finish"],str),
                       "invalid response structure")
        key = r["id"],r["condition"],r["sample"]
        inputs.require(type(key[2]) is int and key in expected, "unknown or repeated key")
        inputs.require(r["seed"] == inputs.seed_of(key[0],key[2]), "seed mismatch")
        records.append(parse_row(r, expected.pop(key)))
    inputs.require(not expected, f"missing {len(expected)} responses")
    return run, records


def summarize(targets, records, *, tests=True):
    grouped = history.responses(targets, records)
    results = {}
    for src in ("pro","libero"):
        t = {k:r for k,r in targets.items() if r["source"]==src}
        if not t:
            continue
        task = {k:history.base((r["suite"],r["task"],r["seed"])) for k,r in t.items()}
        values, counts, excluded = history.quantities(t, grouped)
        stats = {}
        for label, vals in values.items():
            if not vals:
                continue
            if tests:
                stats[label] = history.choice_test(task,label,vals)
            else:
                unit = 60 if label=="gap_parsed" else inputs.SAMPLES
                stats[label] = dict(n=len(vals),diff=sum(vals.values())/(unit*len(vals)))
        results[src] = dict(items=len(t),tests=stats,counts=counts,excluded=excluded)
    return results


def reference():
    raw = history.read("step")
    truth = material("full")
    out = {}
    for model in history.MODELS:
        rows = [r for r in raw["answers"][model] if r[0] in truth]
        inputs.require(len(rows)==9240, "reference coverage")
        out[model] = summarize(truth,rows)
    for src in ("pro","libero"):
        # These tests are exploratory and separate from the original 430-item analyses.
        tests = {m:out[m][src]["tests"] for m in history.MODELS}
        adjusted = history.adjust(tests)
        for m in history.MODELS:
            out[m][src]["holm_five"] = {q:adjusted[q][m] for q in history.HEADLINES}
    return dict(split="first cell only", items=len(truth),
                records=sum(1 for rs in raw["answers"].values() for x in rs if x[0] in truth),
                sources=dict(Counter(i["source"] for i in truth.values())),models=out)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--reference",action="store_true",help="recompute the original five models on this subset")
    group.add_argument("--run",type=Path,help="directory written by run.py")
    args=parser.parse_args()
    if args.reference:
        result = reference()
    else:
        run, rows=completed(args.run)
        result=dict(run=run, records=len(rows), results=summarize(material(run["bank"]),rows,tests=run["bank"]=="full"))
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
