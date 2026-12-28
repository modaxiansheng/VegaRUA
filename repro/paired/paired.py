"""Paired version by evidence contrasts for the Gemma 4 reset bank.

Use the existing revised episodes exactly once. Check the provenance of both
versions and work at the level of initial states, clustering by base task.
All contrasts are on the proportion scale, with direction revised minus original.
"""
import argparse
from collections import Counter
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VERSIONS = ("original", "revised")
CAP = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
CELLS = ("text", "text_moved", "show", "show_moved")
STATES = range(50, 74)
KEYS = tuple(sorted(product(CAP, range(10), STATES)))
FRESH_SHA = "30d204e72d3470d046fca7500acc5fc722026ce0efeabeeafc0566cdab6e617d"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def setup(root):
    global a, ROOT
    ROOT = Path(root)
    sys.path.insert(0, str(ROOT / "closed"))
    import audit as a
    check(a.MAIN == CELLS and a.DRAWS == 10000, "changed single-version definitions")


def raw_digest(x):
    return hashlib.sha256(x).hexdigest()


def digest(x):
    return raw_digest(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for row in fh:
            yield json.loads(row)


def tag(key):
    suite, task, seed = key
    return f"{suite}_t{task}_s{seed}"


def collect(folder=HERE):
    fresh = ROOT / "closed/fresh.jsonl.gz"
    check(raw_digest(fresh.read_bytes()) == FRESH_SHA, "the reused table changed")
    existing = a.load(fresh, "fresh")
    tables = {"original": {c: {} for c in CELLS}, "revised": {c: existing[c] for c in CELLS}}
    valid = set(KEYS)
    for row in lines(folder / "original.jsonl.gz"):
        a.validate(row)
        arm = row["cell"]
        k = row["suite"], row["task"], row["seed"]
        check(k in valid and arm in CELLS and k not in tables["original"][arm], "unexpected or repeated key")
        tables["original"][arm][k] = row
    for t in tables.values():
        for c in CELLS:
            check(set(t[c]) == valid and all("solved_ever" in r for r in t[c].values()), "coverage")
    return tables


def verify_inputs(tables, folder=HERE):
    metadata = json.loads((folder / "retries.json").read_bytes())
    retries = {(x["version"], x["cell"], x["seed"]): x["accepted_attempt"] for x in metadata}
    check(len(retries) == len(metadata) and
          all(v in VERSIONS and c in CELLS and s in STATES and type(n) is int and n > 1
              for (v, c, s), n in retries.items()), "retry ledger")
    check(all(len(x["excluded_reasons"]) == x["accepted_attempt"] - 1 for x in metadata), "missing exclusion")
    previous = json.loads((ROOT / "closed/fresh_retries.json").read_bytes())
    check({(c, s): n for (v, c, s), n in retries.items() if v == "revised"} ==
          {(x["cell"], x["seed"]): x["accepted_attempt"] for x in previous if x["cell"] in CELLS},
          "revised retry mismatch")
    tags = {tag(k): k for k in KEYS}
    archive = ROOT / "interface/src/pyrualean/hosts/fresh_bank.zip"
    with ZipFile(archive) as z:
        check(len(z.namelist()) == 960 and set(z.namelist()) == {s + ".json" for s in tags}, "reset archive")
        bank = {s: json.loads(z.read(s + ".json")) for s in tags}
    check(len({s["settled"] for s in bank.values()}) == 960, "repeated settled state")
    seen, inputs, prompts, cameras, options = set(), {}, {}, set(), set()
    for item in lines(folder / "inputs.jsonl.gz"):
        v, c, s = item["version"], item["cell"], item["tag"]
        check((v, c, s) not in seen and v in VERSIONS and c in CELLS and s in tags, "invalid audit key")
        seen.add((v, c, s))
        k = tags[s]
        suite, task, seed = k
        sample = 1000000 * seed + 1234 + 2000 * (10 * list(CAP).index(suite) + task)
        check(item["sample_seed"] == sample and item["cap"] == CAP[suite] and
              item["attempt"] == retries.get((v, c, seed), 1), "seed, budget or attempt mismatch")
        check(item["record"] == digest(tables[v][c][k]), "mismatched episode table")
        check(bank[s]["tag"] == s and item["cameras"] == digest(bank[s]["images"]), "initial images")
        check(inputs.setdefault(s, item["normalized"]) == item["normalized"], "initial conditions")
        check(prompts.setdefault((v, s), item["prompt"]) == item["prompt"], "guide within version")
        options.add(item["options"])
        cameras.add(item["cameras"])
    check(len(seen) == 7680 and len(options) == 1 and len(set(inputs.values())) == len(cameras) == 960,
          "nonuniform inference or incorrect number of starts")
    check(all(prompts["original", s] != prompts["revised", s] for s in tags), "missing version change")
    return dict(starts=len(inputs), episodes=len(seen), unique_camera_pairs=len(cameras),
                complete_arms=8, inference_options=sorted(options), groups_replaced=len(metadata),
                exclude_seeds=sorted({k[-1] for k in retries}))


def pair_known(r):
    two = r["two"]
    return len(two) == 2 and None not in two and two[0] != two[1]


def second(r):
    return int(pair_known(r) and r["picked"] and r["object"] == r["two"][1])


def common_key(rows, pick=True):
    ref = rows[0]
    return pair_known(ref) and all(r["two"] == ref["two"] and (r["picked"] or not pick) for r in rows)


def strata(tables, keys):
    def rows(k):
        return [tables[v][c][k] for v in VERSIONS for c in CELLS]
    loose = [k for k in keys if common_key(rows(k), False)]
    common = [k for k in loose if common_key(rows(k))]
    single = [k for k in common if len({tuple(r["two_right"]) for r in rows(k)}) == 1
              and sum(rows(k)[0]["two_right"]) == 1]
    own = {v: a.matched(tables[v], keys) for v in VERSIONS}
    both = set(own["original"]) & set(own["revised"])
    check(set(common) <= both, "shared support")
    flow = dict(n=len(keys), tasks=len({k[:2] for k in keys}),
                four_way={v: len(x) for v, x in own.items()},
                both_four_way=len(both), changed_pair=len(both) - len(common),
                shared_pair=len(loose), shared_pair_with_pick=len(common), single_correct=len(single))
    return dict(own=own, loose=loose, common=common, single=single, flow=flow)


def contrast(keys, fun, sensitivity=False):
    if not keys:
        return None
    pairs = [(a.base(k), int(fun(k))) for k in keys]
    clusters = a.blocks(pairs)
    sums = [z for z, n in clusters.values()]
    p = a.flip_p(sums)
    out = dict(n=len(keys), tasks=len(sums), total=sum(sums), mean=sum(sums) / len(keys),
               ci95=a.interval(tuple(clusters.values())), p=p,
               positive=sum(v > 0 for _, v in pairs), negative=sum(v < 0 for _, v in pairs),
               zero=sum(v == 0 for _, v in pairs))
    if sensitivity:
        out["sensitivity"] = a.sensitivity(pairs)
    return out


def compare(keys, left, right):
    if not keys:
        return None
    x = contrast(keys, lambda k: int(left(k)) - int(right(k)))
    x.update(left=sum(left(k) for k in keys), right=sum(right(k) for k in keys),
             both=sum(bool(left(k)) and bool(right(k)) for k in keys))
    check(x["left"] - x["right"] == x["total"], "count mismatch")
    return x


def gain(t, k, metric="solved", suffix=""):
    return int(t["show" + suffix][k][metric]) - int(t["text" + suffix][k][metric])


def response(t, k, c):
    return second(t[c + "_moved"][k]) - second(t[c][k])


def attenuation(t, k):
    return response(t, k, "text") - response(t, k, "show")


def change(tables, k, fun):
    return fun(tables["revised"], k) - fun(tables["original"], k)


def success(tables, keys, metric="solved", suffix="", sensitivity=False):
    out = {}
    for v, t in tables.items():
        out[v] = compare(keys, lambda k: t["show" + suffix][k][metric],
                        lambda k: t["text" + suffix][k][metric])
    for c in ("text", "show"):
        out["change_" + c] = compare(keys, lambda k: tables["revised"][c + suffix][k][metric],
                                    lambda k: tables["original"][c + suffix][k][metric])
    def score(t, k):
        return gain(t, k, metric, suffix)
    out["D_U"] = contrast(keys, lambda k: change(tables, k, score), sensitivity)
    moves = Counter((score(tables["original"], k), score(tables["revised"], k)) for k in keys)
    out["joint"] = [[moves[i, j] for j in (-1, 0, 1)] for i in (-1, 0, 1)]
    if keys:
        check(out["D_U"]["total"] == out["revised"]["total"] - out["original"]["total"] ==
              out["change_show"]["total"] - out["change_text"]["total"], "paired gain identity")
    return out


def behavior(t, keys):
    if not keys:
        return None
    out = dict(n=len(keys), selected={c: sum(second(t[c][k]) for k in keys) for c in CELLS},
               picked={c: sum(t[c][k]["picked"] for k in keys) for c in CELLS},
               correct={c: sum(t[c][k]["right"] is True for k in keys) for c in CELLS},
               linked={c: sum(t[c][k]["linked"] for k in keys) for c in CELLS})
    for c in ("text", "show"):
        out[c] = compare(keys, lambda k: second(t[c + "_moved"][k]), lambda k: second(t[c][k]))
    out["B"] = contrast(keys, lambda k: attenuation(t, k))
    check(out["B"]["total"] == out["text"]["total"] - out["show"]["total"], "attenuation identity")
    return out


def mechanism(tables, keys, sensitivity=False):
    out = {v: behavior(t, keys) for v, t in tables.items()}
    out["D_B"] = contrast(keys, lambda k: change(tables, k, attenuation), sensitivity)
    for c in ("text", "show"):
        out["change_" + c] = contrast(keys, lambda k: change(tables, k, lambda t, i: response(t, i, c)))
    if keys:
        check(out["D_B"]["total"] == out["revised"]["B"]["total"] - out["original"]["B"]["total"] ==
              out["change_text"]["total"] - out["change_show"]["total"], "cross-version identity")
    return out


def targets(tables, keys):
    # Only starts with one and the same correct candidate at all eight recorded ambiguities.
    def chooses(t, c, k, helpful):
        pos = t["text"][k]["two_right"].index(True)
        arm = c + ("_moved" if (pos == 1) == helpful else "")
        return t[arm][k]["object"] == t["text"][k]["two"][pos]
    out = {}
    for label, flags in (("misleading", (False,)), ("helpful", (True,)), ("both", (False, True))):
        def hit(t, c, k):
            return all(chooses(t, c, k, f) for f in flags)
        def diff(t, k):
            return hit(t, "show", k) - hit(t, "text", k)
        section = {v: compare(keys, lambda k: hit(t, "show", k), lambda k: hit(t, "text", k))
                   for v, t in tables.items()}
        section["change"] = contrast(keys, lambda k: change(tables, k, diff))
        out[label] = section
    return out


def passed(stat):
    return bool(stat and stat["total"] > 0 and stat["p"] < .05)


def analyze(tables, checks):
    s = strata(tables, KEYS)
    common, loose, single = s["common"], s["loose"], s["single"]
    u = success(tables, KEYS, sensitivity=True)
    b = mechanism(tables, common, True)
    first, second_pass = passed(u["D_U"]), passed(b["D_B"])
    revised_retries = set(checks["exclude_seeds"])
    keep = [k for k in KEYS if k[2] not in revised_retries]
    def kept(keys):
        return [k for k in keys if k[2] not in revised_retries]
    split = {}
    for suite in CAP:
        sub = [k for k in KEYS if k[0] == suite]
        sub_b = [k for k in common if k[0] == suite]
        split[suite] = dict(success=success(tables, sub), mechanism=mechanism(tables, sub_b))
    return dict(inputs=checks, support=s["flow"], success=u, mechanism=b,
                decision=dict(primary_positive_p_below_05=first, secondary_tested=first and bool(common),
                              secondary_passed=first and second_pass, joint=first and second_pass),
                own_support={v: behavior(tables[v], own) for v, own in s["own"].items()},
                relaxed=mechanism(tables, loose), all_start_second_event=mechanism(tables, KEYS),
                without_replacements=dict(success=success(tables, keep), mechanism=mechanism(tables, kept(common)),
                    relaxed=mechanism(tables, kept(loose)), all_start_second_event=mechanism(tables, keep)),
                target=targets(tables, single), by_suite=split,
                common_success=success(tables, common),
                other_success=success(tables, sorted(set(KEYS) - set(common))),
                moved_success=success(tables, KEYS, suffix="_moved"),
                ever=success(tables, KEYS, metric="solved_ever"),
                cells={v: {c: a.describe([t[c][k] for k in KEYS]) for c in CELLS} for v, t in tables.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    setup(args.root)
    t = collect()
    print(json.dumps(analyze(t, verify_inputs(t)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
