"""Descriptive audit of first-cell eligibility. Does not fit a model or call a service."""
from pathlib import Path
import gzip
import json

def contrasts(source):
    here = Path(__file__).resolve().parent
    first = {r["id"] for r in json.loads((here/"split.json").read_bytes())["full"]}
    data = json.loads(gzip.decompress((here.parent/"history/step.json.gz").read_bytes()))
    eligible = {key: r["objects"] for key, r in data["truth"].items()
                if r["source"] == source and r["moves"] and None not in r["objects"][:2]
                and r["objects"][0] != r["objects"][1]}
    signs = dict(text_moved=1, text=-1, show_moved=-1, show=1)
    results = {}
    for model, replies in data["answers"].items():
        required = {(k,c,i) for k in eligible for c in signs for i in range(5)}
        values = {k:0 for k in eligible}
        for k,c,i,index,named in replies:
            if k not in eligible or c not in signs:
                continue
            required.remove((k,c,i))
            if index is None:
                continue
            position = 1-index if c.endswith("_moved") and index in (0,1) else index
            values[k] += signs[c] * (eligible[k][position]==eligible[k][1])
        if required:
            raise ValueError("incomplete eligible input")
        cells = {}
        for label, ids in [("first", first & values.keys()),("later",values.keys()-first),("all",values.keys())]:
            n = len(ids)
            total = sum(values[k] for k in ids)
            cells[label] = dict(items=n,net=total,denominator=n*5,B=total/(n*5))
        results[model] = cells
    return results

if __name__=="__main__":
    print(json.dumps({k:contrasts(k) for k in ("pro","libero")},indent=2,sort_keys=True))
