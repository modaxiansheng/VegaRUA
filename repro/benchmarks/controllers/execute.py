"""Execute the two fixed rule controllers on an initialized LIBERO simulator.

Use one fresh simulator per process. This entry point never reads scored records.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

HERE = Path(__file__).resolve().parent
POLICY = HERE / "policy"
RUNTIME = HERE.parent / "runtime"
sys.path[:0] = [str(POLICY), str(POLICY / "prodev"), str(RUNTIME), str(HERE)]

import adapter
import p2_policy
import recipe
import rgbd
from fold_text import fold, route
from frozen_food import visible
from native_stats import LIMITS, CATEGORIES


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_encoder(weights):
    """Load a local CPU SigLIP 2 snapshot, with files checked before model creation."""
    ref = json.loads((POLICY / "CHECKED.json").read_bytes())
    if weights is None:
        raise ValueError("Basket requests need the local SigLIP 2 files listed in policy/CHECKED.json")
    for name, sha in ref["sha256"].items():
        if file_sha(weights / name) != sha:
            raise ValueError("Unexpected SigLIP 2 file: " + name)
    from compact_lex import FastSpecific
    model = FastSpecific(weights)
    assert model.revision == ref["revision"] == recipe.PRET
    return model


def assignment(raw, pieces, pro, original=False):
    """Recompute a ranked selection from the encoder output for a single observation."""
    raw_bytes = (json.dumps(raw, sort_keys=True, ensure_ascii=False, allow_nan=False,
                            separators=(",", ":")) + "\n").encode()
    fingerprint = hashlib.sha256(raw_bytes).hexdigest()
    if original:
        assert raw["revision"] == recipe.PRET and raw["candidates"] == [x.short() for x in pieces]
        return dict(**recipe.match(raw), proof=fingerprint, candidates=raw["candidates"])
    return (recipe.resolve if pro else recipe.rank)(raw, fingerprint, pieces)


def prepare(words, views, pro, weights=None, *, original=False):
    """The public observation is the only key for an optional basket assignment."""
    needed = (route(fold(words)) == "basket") if pro else recipe.basket(words)
    if not needed:
        return {}
    encoder = load_encoder(weights)
    from retrieve import parse
    request = parse(fold(words) if pro else words)
    assert request and request.dest == "basket" and len(request.targets) in (1, 2)
    pieces = rgbd.components(views["cam_head"], .765)
    action = encoder.resolve(request, views, pieces)
    raw = dict(revision=encoder.revision, candidates=[x.short() for x in pieces],
               action=action, other=encoder.notes if action is not None else None)
    return {visible(words, views): assignment(raw, pieces, pro, original)}


def act(arm, words, views, table, *, pro, original=False):
    """Only an arm adapter, the instruction, views and per-observation selection enter the policy."""
    if original:
        if pro:
            from policy import execute
            return execute(arm, words, views, table)
        import baseline200
        from frozen_food import current_menu
        token = current_menu.set(table)
        try:
            return baseline200.execute(arm, words, views)
        finally:
            current_menu.reset(token)
    if pro:
        return p2_policy.execute(arm, words, views, table)
    return recipe.apply(arm, words, views, table)


def evaluate(scene, *, pro, weights=None):
    assert not adapter.ls.privileged() and not scene.end_on_success
    assert not scene.steps and not scene.actions
    words = scene.task_language
    _, views = adapter.snapshot(scene)
    table = prepare(words, views, pro, weights)
    arm = adapter.Arm(scene)
    arm.cal = views
    act(arm, words, views, table, pro=pro)
    steps = arm.steps()
    last = bool(scene.conclude())
    first = scene.first_solved_step
    assert 0 <= steps <= scene.limit
    assert first is None or 0 <= first <= steps
    assert not last or first is not None
    return dict(native=first is not None, terminal=last, steps=steps, first=first, limit=scene.limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=LIMITS)
    parser.add_argument("task", type=int, choices=range(10))
    parser.add_argument("seed", type=int, metavar="START", help="Assigned state index 0 to 49")
    parser.add_argument("--variant", choices=CATEGORIES, help="Omit for LIBERO")
    parser.add_argument("--weights", type=Path, help="Local SigLIP 2 directory for basket requests")
    parser.add_argument("--overlay", type=Path, required=True, help="Prepared package root from overlay.py")
    args = parser.parse_args()
    if not __debug__ or not 0 <= args.seed < 50:
        parser.error("Use a valid starting state and run without -O.")
    package = args.overlay.resolve(strict=True)
    assert (package / "config/config.yaml").is_file() and (package / "liberopro/liberopro").is_dir()
    os.environ.update(P2_SIM_PRIVILEGED="0", CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void",
                      HF_HUB_OFFLINE="1", LIBGL_ALWAYS_SOFTWARE="1", LIBERO_CONFIG_PATH=str(package / "config"))
    sys.path.insert(0, str(package))
    adapter.ls.configure_rendering("cpu")
    core = adapter.ls.libero_pro()["core"]
    assert Path(core.__file__).resolve().is_relative_to(package)
    suite = args.suite + ("_" + args.variant if args.variant else "")
    scene = adapter.ls.LiberoScene(suite, args.task, args.seed, render="cpu", end_on_success=False)
    try:
        assert scene.limit == LIMITS[args.suite] and scene.task_id == args.task
        assert scene.suite_name == suite and scene.trial == scene.seed == args.seed
        score = evaluate(scene, pro=bool(args.variant), weights=args.weights)
        print(json.dumps(dict(tag=f"{suite}_t{args.task}_s{args.seed}", **score), sort_keys=True))
    finally:
        scene.close()


if __name__ == "__main__":
    main()
