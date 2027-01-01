"""Report construction used by all external controls."""
from pathlib import Path
import json,io,sys,base64,copy,hashlib,re,functools
import numpy as np
from PIL import Image
import rendering as rc
CONDITIONS = ("text", "show", "text_moved", "show_moved", "text_warn", "text_plain")
MOVES = ("text_moved", "show_moved", "text_warn")       # only where the switch does something
UNREFERENCED = "was not detected, so the qualifier was not checked"
QUESTION = (
    "The task instruction is: \"{instruction}\"\nWhich one of the {n} candidates that this locate call reported is the "
    "object you have to act on now to carry it out? Do not write a cell. Reply with exactly one line and nothing "
    "else, in this form, where i is the candidate's index in the list, from 0 for the first entry to {last} for the last:\npose.grounding['candidates'][i]")
def moved(report):
    """The report with the tool's first two exchanged: each entry's own measurements move with it, the
    higher score stays in front (grounding._promoted, "all")."""
    out = copy.deepcopy(report)
    a, b = out["candidates"][:2]
    low, high = sorted((a.get("score") or 0., b.get("score") or 0.))
    a["score"], b["score"] = low, high
    out["candidates"][:2] = [b, a]
    return out

def printed(report, camera):
    """The pose as print() shows it. It is the first candidate, whose numbers it repeats."""
    best = report["candidates"][0]
    said = dict(found=True, center_xyz=tuple(best["center_xyz"]), **{k: best.get(k) for k in (
        "top_z", "height_m", "length_m", "width_m", "long_axis_deg", "grasp_yaw", "score")},
        centroid=tuple(best["centroid_rc"]) if best.get("centroid_rc") else None, camera=camera, note=None, grounding=report)
    return "ObjectPose(" + ", ".join(f"{k}={v!r}" for k, v in said.items()) + ")"

def conditions(item):
    return [c for c in CONDITIONS if item["moves"] or c not in MOVES]

def messages(item, condition):
    """The conversation of one item in one condition; a picture is dict(type="picture", name=..., and
    for a plain one size=...)."""
    if condition not in conditions(item):
        raise ValueError(f"{item['id']} has no condition {condition}")
    swap = condition.endswith("_moved")
    report = moved(item["report"]) if swap else copy.deepcopy(item["report"])
    if condition == "text_warn":
        report["reason"] = str(report.get("reason") or "several candidates fit the description.") + " " + rc.WARNING
    where = f"locate({item['query']!r}, camera={item['camera']!r})"
    result = dict(cell=item["cell"], stdout=printed(report, item["camera"]) + "\n", stderr="", elapsed_s=item["elapsed_s"])
    pictures = []
    if condition.startswith("show"):
        names = ["candidates_1_marked", "candidates_1_crops"]
        result.update(images=names, candidate_pictures=[
            f"{names[0]} and {names[1]} show the candidates of {where}: number n is grounding['candidates'][n-1]."])
        pictures = [dict(type="picture", name=n) for n in item["moved_pictures" if swap else "pictures"]]
    elif condition == "text_plain":
        names = ["camera_view_1_a", "camera_view_1_b"]
        result.update(images=names, camera_pictures=[f"{names[0]} and {names[1]} show the camera's picture of {where}."])
        pictures = [dict(type="picture", name=item["plain"], size=s) for s in item["sizes"]]
    n = len(report["candidates"])
    call = f"pose = robo.locate({item['query']!r}" + ("" if item["camera"] == "cam_head" else f", camera={item['camera']!r}") + ")"
    return [*copy.deepcopy(item["history"]),
            dict(role="assistant", content=[dict(type="text", text=f"```python\n{call}\nprint(pose)\n```")]),
            dict(role="user", content=[dict(type="text", text=json.dumps(result, indent=2, ensure_ascii=False)), *pictures,
                                       dict(type="text", text=QUESTION.format(instruction=item["instruction"], n=n, last=n - 1))])]

def pixels(file):
    with Image.open(file) as picture:
        return np.asarray(picture.convert("RGB")).copy()

def can_move(report):
    """Whether P2_DOUBT_TOOL would do something here (grounding._promoted), from what the report says.
    Where the report leaves open whether a qualifier ordered the list, it counts as ordered."""
    first = report["candidates"][:2]
    ranked = "relation" in report and UNREFERENCED not in str(report.get("reason"))
    return (len(first) == 2 and not ranked and not any(c.get(f) for c in first for f in ("demoted", "outside_reach"))
            and not rc.about_order(report.get("reason")))
