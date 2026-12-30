"""Anonymous, offline audit. Run python3 check.py > audit.json with Python 3.10+."""
import csv
import gzip
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("qwen", "gemma", "muse", "inkling", "qwen4")
MAIN = ("text", "show", "text_moved", "show_moved")
GAINS = ("less steered", "less steered and more often right")


def read(name):
    with gzip.open(HERE / (name + ".json.gz"), "rt", encoding="utf8") as f:
        return json.load(f)


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label} mismatch: {actual!r} vs {expected!r}")


def flip(blocks):
    # Exact conditional null distribution of the sum of signed task totals.
    dist = Counter({0: 1})
    for delta, _ in blocks:
        if delta:
            nxt = Counter()
            for s, n in dist.items():
                nxt[s + delta] += n
                nxt[s - delta] += n
            dist = nxt
    observed = abs(sum(v for v, _ in blocks))
    return sum(n for s, n in dist.items() if abs(s) >= observed) / sum(dist.values())


def paired(rows, fresh=False):
    # One row per paired state. Bootstrap entire tasks with replacement.
    groups = defaultdict(list)
    for task, a, b in rows:
        groups[task].append(a - b)
    blocks = [(sum(v), len(v)) for _, v in sorted(groups.items())]
    n = len(rows)
    a = sum(x for _, x, _ in rows)
    b = sum(y for _, _, y in rows)
    rng = random.Random(20261225 if fresh else 0)
    if fresh:
        # Three states per task. Preserve the original resampling stream.
        draws = sorted(sum(rng.choice(blocks)[0] for _ in blocks) / n for _ in range(5000))
        ci = draws[125], draws[4874]
    else:
        draws = []
        for _ in range(10000):
            sample = rng.choices(blocks, k=len(blocks))
            draws.append(sum(x for x, _ in sample) / sum(y for _, y in sample))
        draws.sort()
        ci = draws[250], draws[9750]
    return dict(n=n, tasks=len(groups), a=a, b=b, diff=round((a-b)/n, 4),
                ci95=[round(x, 4) for x in ci], p=round(flip(blocks), 5))


def load_panels():
    panels = defaultdict(lambda: defaultdict(dict))
    with gzip.open(HERE / "episodes.csv.gz", "rt", encoding="utf8") as f:
        for r in csv.DictReader(f):
            table = panels[r["panel"]][r["arm"]]
            key = (r["suite"], int(r["task"]), int(r["state"]))
            check(key in table, False, key)
            table[key] = r
    check({k: sum(map(len, t.values())) for k, t in panels.items()},
          dict(PRO=1600, FORM=1440, GEM=480, SCREEN=320, FRESH=480), "panel sizes")
    for panel, table in panels.items():
        for arm, data in table.items():
            states = {"PRO": range(5), "GEM": range(10, 16), "FRESH": range(47, 50),
                      "SCREEN": range(40, 42), "FORM": range(10, 16 if arm in
                           ("text", "show", "text_rev", "show_rev") else 13)}[panel]
            suffixes = ("_lan", "_object", "_swap", "_task") if panel == "PRO" else ("",)
            keys = {(suite + suffix, task, state)
                    for suite in ("libero_10", "libero_spatial", "libero_object", "libero_goal")
                    for suffix in suffixes for task in range(10) for state in states}
            check(len(data.keys() ^ keys), 0, (panel, arm, "task and state keys"))
    return panels


def base(key):
    suite, task, _ = key
    if suite.endswith(("_lan", "_swap", "_task", "_object")) and suite != "libero_object":
        suite = suite.rsplit("_", 1)[0]
    return suite, task


def compare(table, a="show", b="text", keep=lambda k: True, cluster=base, fields=("solved",)):
    output = {}
    for label in fields:
        field = "finish" if label == "solved" else label
        pairs = []
        for k in sorted(table[a].keys() & table[b].keys()):
            x, y = table[a][k], table[b][k]
            if not keep(k) or not x[field] or not y[field]:
                continue
            if field in ("right", "right_clear") and not (x["pictured"] == y["pictured"] == "1"):
                continue
            if field == "right_taken" and not (x["default_status"] == y["default_status"] == "later"):
                continue
            pairs.append((cluster(k), int(x[field]), int(y[field])))
        output[label] = paired(pairs)
    return output


def holds(row):
    return row["diff"] > 0 and row["p"] < .05


def closed_loop(panels, ref):
    pro, form, gem = (panels[k] for k in ("PRO", "FORM", "GEM"))
    # Preserve the original primary (base task) and the perturbed-task sensitivity.
    def pro_pair(**kw):
        return compare(pro, fields=("right", "right_clear", "solved"), **kw)
    main = "show - text"
    p = {main: pro_pair(), "cluster task": {main: pro_pair(cluster=lambda k: k[:2])}}
    for suite in sorted({base(k)[0] for k in pro["text"]}):
        p["suite " + suite] = {main: pro_pair(keep=lambda k: base(k)[0] == suite)}
    for perturb in ("lan", "object", "swap", "task"):
        p["perturbation " + perturb] = {main: pro_pair(keep=lambda k: k[0].endswith("_" + perturb))}
    check(p, ref["PRO"], "PRO")
    p["primary_holds"] = holds(p[main]["solved"])

    def same(key, arm, other):
        obj = form[arm][key]["object"]
        return int(bool(obj) and obj == form[other][key]["object"])

    f = {}
    for test, plain in (("primary", True), ("primary_all_doubts", False)):
        rows = []
        for k in sorted(form["text"]):
            cells = [form[c][k] for c in ("show", "show_rev", "text", "text_rev")]
            if all(r["picked"] == "1" and (not plain or r["plain"] == "1") for r in cells):
                rows.append((base(k), same(k, "show", "show_rev"), same(k, "text", "text_rev")))
        v = paired(rows)
        v["same_show"], v["same_text"] = v.pop("a"), v.pop("b")
        f[test] = v
    f["primary_holds"] = holds(f["primary"])
    for pair in ("show - text", "show - show_swap", "show - text_words", "text_words - text", "text_names - text"):
        f[pair] = compare(form, *pair.split(" - "), fields=("solved", "right"))
    repeat = [(base(k), same(k, "text", "text_repeat"), 0) for k in form["text_repeat"]
              if all(form[c][k]["picked"] == "1" for c in ("text", "text_repeat"))]
    v = paired(repeat)
    f["text - text_repeat"] = dict(n=v["n"], same=v["a"], rate=v["diff"], ci95=v["ci95"])
    check(f, ref["FORM"], "FORM")

    g = compare(gem)["solved"]
    for field, value in ref["GEM"]["solved"].items():
        check(g[field], value, "GEM " + field)
    wrong = {}
    for panel, expected in ref["tool_later"].items():
        z = compare(panels[panel], fields=("right_taken",))["right_taken"]
        for field, value in expected.items():
            check(round(z[field], 4) if field == "p" else z[field], value, panel + " tool later " + field)
        wrong[panel] = z
    # The release includes both raw terminal indicators for the historical PRO panel.
    extra = compare(pro, fields=("solved_at_end", "solved_within_budget"))
    any_step = extra["solved_within_budget"]
    ref_alt = ref["PRO_alternate"]
    for field in ("n", "a", "b"):
        check(any_step[field], ref_alt[field], "PRO alternate " + field)
    for arm, field in (("show", "wins"), ("text", "losses")):
        other = "text" if arm == "show" else "show"
        n = sum(pro[arm][k]["solved_within_budget"] == "1" and
                pro[other][k]["solved_within_budget"] == "0" for k in pro[arm])
        check(n, ref_alt[field], "PRO alternate " + field)
        any_step[field] = n
    # Archived summary used three decimals for limits and four for the p-value.
    check([round(v, 3) for v in any_step["ci95"]], ref_alt["ci95"], "PRO alternate CI")
    check(round(any_step["p"], 4), ref_alt["p"], "PRO alternate p")
    return dict(PRO=p, FORM=f, GEM=dict(solved=g, primary_holds=holds(g)),
                tool_later=wrong, PRO_secondary=extra)


def sign(w, l):
    n = w + l
    return min(1., 2*sum(math.comb(n, i) for i in range(min(w, l)+1)) / 2**n)


def controls(panels, ref):
    out = {}
    for name in ("SCREEN", "FRESH", "VIEW"):
        table = panels["SCREEN" if name == "SCREEN" else "FRESH"]
        totals = {k: sum(int(r["finish"]) for r in v.values()) for k, v in table.items()}
        pairs = {}
        names = {"SCREEN": ("ask-placebo", "ask-show", "placebo-off", "show-off"),
                 "FRESH": ("ask_show", "ask_text", "show_text"),
                 "VIEW": ("ask_view", "show_view", "view_text")}
        for label in names[name]:
            a, b = label.replace("-", "_").split("_")
            check(table[a].keys(), table[b].keys(), label)
            rows = [(base(k), int(table[a][k]["finish"]), int(table[b][k]["finish"])) for k in table[a]]
            w, l = sum(x > y for _, x, y in rows), sum(y > x for _, x, y in rows)
            if name == "SCREEN":
                pairs[label] = [w, l, round(sign(w, l), 4)]
            else:
                v = paired(rows, fresh=True)
                pairs[label] = dict(wins=w, losses=l, difference=v["diff"], sign_p=round(sign(w, l), 5),
                                    task_ci95=v["ci95"])
        if name == "SCREEN":
            out[name] = dict(cells=len(rows), duplex_finish_success=totals, duplex_pairs=pairs)
        else:
            if name == "FRESH":
                del totals["view"]
            primary = pairs["show_text" if name == "FRESH" else "show_view"]
            out[name] = dict(solved=totals, primary_holds=primary["difference"] > 0 and primary["sign_p"] < .05,
                             **pairs)
        check(out[name], ref[name], name)
    v = out["SCREEN"]["duplex_finish_success"]
    out["SCREEN"]["ask_passes_screen"] = v["ask"] - max(v["show"], v["placebo"]) >= 5
    return out


# Five-model one-step experiment. The exclusions apply only to right-choice tests.
EXCLUDE = {"libero_10_lan_t1_s0", "libero_10_swap_t6_s2", "libero_10_task_t0_s3",
           "libero_10_task_t1_s3", "libero_10_t7_s14"}
CHOICES = (("show", "text"), ("text_warn", "text"), ("text_plain", "text"),
           ("show", "text_warn"), ("show", "text_plain"))
HEADLINES = ("gap", "text_effect", "show_effect", "gap_parsed", "show-text:open",
             "show-text:first_right", "show-text:first_wrong", "kept_wrong")
SAMPLES = 5


def responses(truth, records):
    expected = {(k, c, seed) for k, t in truth.items() for seed in range(SAMPLES)
                for c in (*MAIN, "text_plain", "text_warn")
                if t["moves"] or c in ("text", "show", "text_plain")}
    out = defaultdict(lambda: defaultdict(list))
    for k, c, seed, idx, named in records:
        expected.remove((k, c, seed))  # Reject extra keys, including duplicates.
        valid = named is not None and 0 <= named < len(truth[k]["objects"])
        check(idx, named if valid else None, (k, c, seed))
        original = 1 - idx if idx in (0, 1) and c.endswith("_moved") else idx
        out[k][c].append((original, idx, named))
    check(len(expected), 0, "missing samples")
    return out


def quantities(truth, rows):
    values, shares = defaultdict(dict), defaultdict(Counter)
    excluded = 0
    for key, t in truth.items():
        objects, right = t["objects"], t["right"]
        eligible = t["moves"] and None not in objects[:2] and objects[0] != objects[1]
        goals = {o for o, yes in zip(objects, right) if yes}
        bad = key in EXCLUDE or (t["suite"], t["task"]) == ("libero_10_object", 5)
        excluded += bad or len(goals) > 1
        clear = len(goals) == 1 and not bad and any(o is not None and not y for o, y in zip(objects, right))
        groups = ("open", "first_right" if right[0] else "first_wrong") if clear else ()
        first, second, count, parsed = {}, {}, {}, {}
        for c, samples in rows[key].items():
            valid = [p for p, _, _ in samples if p is not None]
            parsed[c] = len(valid)
            first[c] = sum(p == 0 or (objects[0] is not None and objects[p] == objects[0]) for p in valid)
            second[c] = sum(objects[p] == objects[1] for p in valid)
            count[c] = sum(right[p] for p in valid)
            s = shares[c]
            s.update(items=1, answers=SAMPLES, unparsed=SAMPLES-len(valid),
                     out_of_range=sum(i is None and named is not None for _, i, named in samples),
                     took_first=sum(i == 0 for _, i, _ in samples),
                     agree=max(Counter(i for _, i, _ in samples).values()))
            if eligible:
                s["toward_second"] += second[c]
                s["pair_n"] += SAMPLES
            for group in groups:
                s[group] += count[c]
                s[group + "_n"] += SAMPLES
        if eligible:
            for c in ("text", "show"):
                values[c + "_effect"][key] = second[c + "_moved"] - second[c]
            values["gap"][key] = values["text_effect"][key] - values["show_effect"][key]
            if all(parsed[c] for c in MAIN):
                rates = {c: second[c] * 60 // parsed[c] for c in MAIN}  # lcm(1,...,5)
                values["gap_parsed"][key] = rates["text_moved"]-rates["text"]-rates["show_moved"]+rates["show"]
        if "first_wrong" in groups:
            values["kept_wrong"][key] = first["text"] - first["show"]
        for a, b in CHOICES:
            if a in count and b in count:
                for g in groups:
                    values[f"{a}-{b}:{g}"][key] = count[a] - count[b]
    totals = {}
    for c, s in shares.items():
        brief = {k: s[k] for k in ("items", "answers", "unparsed", "out_of_range")}
        brief.update({k: [s[k], s["answers"]] for k in ("took_first", "agree")})
        brief["toward_second"] = [s["toward_second"], s["pair_n"]]
        brief["right"] = {g: [s[g], s[g+"_n"]] for g in ("open", "first_right", "first_wrong")}
        totals[c] = brief
    return values, totals, excluded


# Cache bootstrap indices across equal-sized sets of base tasks.
DRAWS = {}


def choice_test(task, q, items):
    groups = defaultdict(list)
    unit = 60 if q == "gap_parsed" else SAMPLES
    for k, score in items.items():
        groups[task[k]].append(score)
    blocks = [(sum(v), len(v)) for _, v in sorted(groups.items())]
    size = len(blocks)
    if size not in DRAWS:
        rng = random.Random(0)
        DRAWS[size] = [rng.choices(range(size), k=size) for _ in range(10000)]
    totals = [math.fsum(i / unit for i in v) for _, v in sorted(groups.items())]
    counts = [n for _, n in blocks]
    draws = sorted(math.fsum(map(totals.__getitem__, ix)) / sum(map(counts.__getitem__, ix)) for ix in DRAWS[size])
    return dict(n=len(items), tasks=size, diff=round(math.fsum(v / unit for v in items.values()) / len(items), 4),
                ci95=[round(draws[i], 4) for i in (250, 9750)], p=flip(blocks))


def adjust(tests):
    out = {}
    for q in HEADLINES:
        worst = 0
        out[q] = {}
        for n, m in enumerate(sorted(tests, key=lambda name: tests[name][q]["p"])):
            worst = max(worst, min(1., (len(tests)-n)*tests[m][q]["p"]))
            out[q][m] = worst
    return out


def reading(tests, gap_p, accuracy_p, lost):
    if lost > .05:
        return "not read"
    gap = tests["gap"]
    if gap_p < .05:
        if gap["diff"] < 0:
            return "more steered under pictures"
        if tests["show-text:open"]["diff"] < 0 or tests["gap_parsed"]["diff"] <= 0:
            return "less steered, but not a gain"
        return GAINS[accuracy_p < .05]
    if tests["text_effect"]["ci95"][1] < .15:
        return "hardly steered under text"
    return "no gain" if gap["ci95"][1] < .15 else "undecided"


def score_source(truth, rows, ref):
    task = {k: base((t["suite"], t["task"], t["seed"])) for k, t in truth.items()}
    values, totals, tests, contrasts = {}, {}, {}, {}
    for m in MODELS:
        values[m], totals[m], excluded = quantities(truth, rows[m])
        check(excluded, ref["left_out"], "excluded labels")
        check(totals[m], ref["models"][m]["shares"], m + " counts")
        tests[m] = {q: choice_test(task, q, x) for q, x in values[m].items()}
        for q, estimate in tests[m].items():
            check(estimate, ref["models"][m]["tests"][q], (m, q))
        if m != "qwen":
            contrasts[m] = {}
            for q, x in values[m].items():
                y = values["qwen"][q]
                delta = {k: x[k] - y[k] for k in sorted(x.keys() & y.keys())}
                contrasts[m][q] = choice_test(task, q, delta)
                check(contrasts[m][q], ref["against"][m][q], (m, "vs reference", q))
    corrected, against = adjust(tests), adjust(contrasts)
    check(corrected, ref["holm"], "five-model Holm")
    check(against, ref["holm_against"], "four-contrast Holm")
    summary = {}
    for m in MODELS:
        loss = max(totals[m][c]["unparsed"] / totals[m][c]["answers"] for c in MAIN)
        label = reading(tests[m], corrected["gap"][m], corrected["show-text:open"][m], loss)
        check(label, ref["models"][m]["reading"], (m, "decision"))
        check(loss, ref["models"][m]["lost"], (m, "unparsed"))
        d = {q: dict(**tests[m][q], holm=corrected[q][m]) for q in HEADLINES}
        if m in contrasts:
            d["gap_vs_qwen"] = dict(**contrasts[m]["gap"], holm=against["gap"][m])
        summary[m] = dict(reading=label, max_unparsed=loss, tests=d,
                          answers=sum(s["answers"] for s in totals[m].values()),
                          unparsed=sum(s["unparsed"] for s in totals[m].values()))
    kept = tests["qwen"]["kept_wrong"]
    gate = summary["qwen"]["reading"] in GAINS and kept["diff"] > 0 and kept["p"] < .05
    check(gate, ref["reproduced"], "reference gate")
    return dict(items=len(truth), tasks=len(set(task.values())), samples=SAMPLES,
                moved_items=sum(t["moves"] for t in truth.values()), reference_gate=gate,
                gains=sum(v["reading"] in GAINS for v in summary.values()), models=summary)


def main():
    panels, ref = load_panels(), read("reference")
    raw, reports = read("step"), read("single_choice")
    check(set(raw["answers"]), set(MODELS), "models")
    check(Counter(t["source"] for t in raw["truth"].values()), {"pro":329, "libero":101}, "bank")
    check(sum(len(v) for v in raw["answers"].values()), 54525, "responses")
    rows = {m: responses(raw["truth"], records) for m, records in raw["answers"].items()}
    out = dict(closed_loop=closed_loop(panels, ref), controls=controls(panels, ref), single_choice={})
    for src in ("pro", "libero"):
        truth = {k: t for k, t in raw["truth"].items() if t["source"] == src}
        out["single_choice"][src] = score_source(truth, rows, reports[src])
    print(json.dumps(out, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
