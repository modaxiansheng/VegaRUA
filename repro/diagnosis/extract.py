"""Optional read-only conversion for custodians of the original trajectory archive.

The statistical audit does not use the raw archive. See README.md.
No generated code, query, prompt, image, raw tool response or path is exported.
"""
import ast
import concurrent.futures
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys


def require(test, reason):
    if not test:
        raise ValueError(reason)


def pinned(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "source integrity failure")
    return raw


def feedback(message):
    parts = message["content"]
    if message["role"] != "user" or not isinstance(parts, list):
        return {}, []
    body = "".join(p.get("text", "") for p in parts)
    data = re.search(r"<tool_response>\s*(\{.*?\})\s*</tool_response>", body, re.S)
    names = [Path(p["image_ref"]).name for p in parts if "image_ref" in p]
    return (json.loads(data[1]) if data else {}), names


def next_syntax(source, query):
    nodes = list(ast.walk(ast.parse(source)))
    calls = [n for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    locate = [n for n in calls if n.func.attr == "locate"]
    same = any(n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == query
               for n in locate)

    def is_key(node):
        return isinstance(node, ast.Constant) and node.value == "candidates"

    access = (any(isinstance(n, ast.Subscript) and is_key(n.slice) for n in nodes)
              or any(n.func.attr == "get" and n.args and is_key(n.args[0]) for n in calls))
    return {"locate": bool(locate), "same_query": same, "candidates": access}


def timing(folder, first, pick):
    if first["pictures"] != "attached":
        return None
    messages = json.loads((folder / "messages.json").read_bytes())
    turns = json.loads((folder / "tool_turns.json").read_bytes())
    indices = [n for n, t in enumerate(turns) if t["tool"] == "python"]
    for i, message in enumerate(messages):
        body, refs = feedback(message)
        if body.get("candidate_pictures"):
            break
    else:
        raise ValueError("no visual feedback")
    require(all(any(f"candidates_1_{kind}." in r for r in refs) for kind in ("marked", "crops")),
            "missing image reference")
    cell = body["cell"]
    require(0 < cell <= len(indices), "cell out of range")
    idx = indices[cell - 1]
    start = sum(t["env_steps"] for t in turns[:idx])
    end = start + turns[idx]["env_steps"]
    require(start <= first["step"] <= end, "cell step mismatch")
    result = dict(start=start, end=end, empty_stdout=body["stdout"] == "", next_cell=None)
    if pick["step"] >= end:
        require(i + 2 < len(messages) and idx + 1 < len(turns) and
                messages[i + 1]["role"] == "assistant" and turns[idx + 1]["tool"] == "python"
                and feedback(messages[i + 2])[0].get("cell") == cell + 1 and indices[cell] == idx + 1,
                "missing next code cell")
        source = (folder / "workspace" / f"cell_{cell + 1:03d}.py").read_text()
        result["next_cell"] = next_syntax(source, first["query"])
    return result


def export(matched, runs, records):
    metadata = json.loads(pinned(records / "final_audit.json",
        "d7e834c295dc759375970762bac6457f6fb2c70cc1d5dd73990c27563a5c0fc9"))["runs"]
    ref = json.loads(pinned(records / "reference.json",
        "53f2a8e6fd8b31eedc8b3fecca0728a8f45266ad8333fef14a427ecb6f484c62"))["included_runs"]
    target = {m: {tuple(k) for k in keys} for m, keys in matched.items()}
    require(len(metadata) == len(ref) == 120 and {a["qwen"] for a in metadata} ==
            {b["folder"] for b in ref}, "archive inventory mismatch")
    batches = [("gemma", g["condition"], g["name"], g["seed"], g["rows_sha256"]) for g in metadata
               if g["condition"] in ("text", "show")]
    batches += [("qwen", "show", g["folder"], g["seed"], g["rows_sha256"]) for g in ref
                if g["cell"] == "show"]

    def collect(args):
        model, cell, name, seed, digest = args
        base = runs / name
        rows = pinned(base / "rows.jsonl", digest).splitlines()
        require(len(rows) == 40, "bad batch size")
        events = []
        for row in map(json.loads, rows):
            key = (row["suite"], row["task"], row["seed"])
            require(key[2] == seed, "reset mismatch")
            primary = cell == "show" and key in target[model]
            if model == "qwen" and not primary:
                continue
            folder = base / "duplex" / row["tag"]
            result = json.loads((folder / "result.json").read_bytes())
            require(result["sample_seed"] == row["sample_seed"] and
                    result["model"] == {"gemma": "gemma-4-31B-it", "qwen": "Qwen3.8-27B"}[model],
                    "episode identity mismatch")
            s = result["scoring"]
            picks = [p for p in s["picks"] if not p["refused"]]
            first = next((p for p in picks if p["doubts_before"]), None)
            events.append(dict(model=model, cell=cell, suite=key[0], task=key[1], seed=key[2],
                               accepted=len(picks), claimed_success=row["finish_status"] == "success",
                               solved=bool(row["finish_success"]),
                               doubt_step=s["doubts"][0]["step"] if s["doubts"] else None,
                               pick_step=first["step"] if first else None,
                               source=first.get("doubt") if first else None,
                               held=bool(first and first.get("holding")),
                               visual=timing(folder, s["doubts"][0], first) if primary else None))
        return events

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        rows = [x for batch in pool.map(collect, batches) for x in batch]
    require(len(rows) == 2168 and len({(x["model"], x["cell"], x["suite"], x["task"], x["seed"])
                                      for x in rows}) == 2168, "incomplete events")
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as out:
        for event in rows:
            out.write((json.dumps(event, separators=(",", ":")) + "\n").encode())


def prepare():
    matched = {}
    for model in ("gemma", "qwen"):
        by_key = {}
        with gzip.open(Path(__file__).resolve().parent.parent / "closed" / (model + ".jsonl.gz")) as f:
            for x in map(json.loads, f):
                if x["cell"] == "text_warn":
                    continue
                k = (x["suite"], x["task"], x["seed"])
                by_key.setdefault(k, []).append(x)
        keys = []
        for k, xs in by_key.items():
            pair = xs[0]["two"]
            if len(pair) == 2 and len(set(pair)) == 2 and None not in pair and len(xs) == 4 and all(
                    x["two"] == pair and x["picked"] for x in xs):
                keys.append(k)
        require(len(keys) == {"gemma": 201, "qwen": 248}[model], "unexpected primary sample")
        matched[model] = sorted(keys)
    source = Path(__file__).read_text().rsplit('if __name__ == "__main__":', 1)[0]
    print(source.rstrip())
    print(f"\nexport({matched!r}, Path(sys.argv[1]), Path(sys.argv[2]))")


if __name__ == "__main__":
    if sys.argv[1:] != ["--prepare"]:
        sys.exit("Use --prepare to emit a read-only extraction program.")
    prepare()
