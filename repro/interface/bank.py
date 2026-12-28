"""Validate the reset bank offline, or replay it using a local LIBERO-PRO installation."""
import argparse
import itertools
import json
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from snapshots import ROOT, sha

sys.path.insert(0, str(ROOT / "src"))
from pyrualean.hosts import fresh_state as fs
from pyrualean.hosts import libero_scene as scene
from pyrualean.hosts.robodojo_native import _png

ARCHIVE = Path(fs.__file__).with_name("fresh_bank.zip")
CANONICAL = ARCHIVE.with_name("canonical.json")
CAMERAS = ("cam_head", "cam_right_wrist")
CAPS = (220, 280, 300, 520)
# Free joints in the supplied states follow the nine robot coordinates. The
# optional simulator check reads the joint offsets from each model instead.
FREE_BODIES = {
    "libero_spatial": (5,) * 10,
    "libero_object": (7,) * 10,
    "libero_goal": (4,) * 10,
    "libero_10": (8, 8, 2, 2, 5, 2, 4, 5, 2, 2),
}


def keys():
    return itertools.product(fs.SUITES, range(10), range(50, 74))


def sample_seed(suite, task, label):
    fs.key(suite, task, label)
    return 1_000_000 * label + 1_234 + 2_000 * (10 * fs.SUITES.index(suite) + task)


def positions(state, count):
    """Recompute the original millimetre-rounded free-body XYZ digest."""
    qpos = state[10:10 + 7 * count].reshape(count, 7)
    fs.need(np.allclose(np.linalg.norm(qpos[:, 3:], axis=1), 1.0), "invalid free-body rotation")
    return sha(np.rint(qpos[:, :3] * 1000).astype("<i8").tobytes())


def audit():
    expected = {fs.key(*k) + ".json" for k in keys()}
    seen = {key: set() for key in ("seed", "sample_seed", "state", "positions", "settled", "images")}
    tasks = {}
    with ZipFile(ARCHIVE) as z:
        fs.need(len(z.infolist()) == len(expected) == 960 and set(z.namelist()) == expected, "coverage")
        for suite, task, label in keys():
            name = fs.key(suite, task, label)
            r = json.loads(z.read(name + ".json"))
            fs.need(r["tag"] == name and r["k"] == 0 and r["seed"] == fs.seed_for(suite, task, label), name)
            fs.need(set(r["images"]) == {cam + ".png" for cam in CAMERAS}, name)
            for value in (r["positions"], r["settled"], r["bddl"], *r["images"].values()):
                fs.need(re.fullmatch("[0-9a-f]{64}", value), name + " bad digest")
            state, pos, quat = (np.asarray(r[f], dtype="<f8") for f in ("state", "body_pos", "body_quat"))
            fs.need(state.ndim == 1 and state[0] == 0 and len(pos) > 0 and pos.shape == (len(pos), 3)
                    and quat.shape == (len(pos), 4), name + " shape")
            fs.need(all(np.isfinite(a).all() for a in (state, pos, quat)), name + " nonfinite")
            fs.need(np.allclose(np.linalg.norm(quat, axis=1), 1), name + " invalid body rotation")
            info = (r["bddl"], len(state), len(pos))
            fs.need(tasks.setdefault((suite, task), info) == info, name + " task layout")
            finger = positions(state, FREE_BODIES[suite][task])
            fs.need(finger == r["positions"], name + " position fingerprint")
            values = dict(seed=r["seed"], sample_seed=sample_seed(suite, task, label),
                          state=sha(state.tobytes()), positions=finger, settled=r["settled"],
                          images=tuple(r["images"][c + ".png"] for c in CAMERAS))
            for field, value in values.items():
                fs.need(value not in seen[field], name + " duplicate " + field)
                seen[field].add(value)
            fs.need(scene.suite_steps(suite) == CAPS[fs.SUITES.index(suite)], name + " step cap")
            if label in (50, 73):
                fs.need(fs.read(suite, task, label) == r, name + " loader")
    fs.need(len(tasks) == len({v[0] for v in tasks.values()}) == 40, "task files")
    fs.need(sha(ARCHIVE.read_bytes()) == "f08e19cb9f5a4bd926628b42a24801bd29e89e5388ca7ec1951173df05e41235",
            "archive checksum")
    raw = CANONICAL.read_bytes()
    fs.need(sha(raw) == "020c7e173f0ed707d60ad7d95fcb82081b0af887beb4dc70442196c8accaacfd",
            "signed-zero table checksum")
    table = json.loads(raw)
    fs.need(set(table) == seen["settled"], "signed-zero coverage")
    seen["canonical"] = set(table.values())
    fs.need(len(seen["canonical"]) == 960 and
            all(re.fullmatch("[0-9a-f]{64}", v) for v in seen["canonical"]), "signed-zero targets")
    return dict(tasks=len(tasks), **{k: len(v) for k, v in seen.items()})


def configure_cpu():
    """Select Mesa software EGL before importing robosuite."""
    os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", EGL_PLATFORM="surfaceless",
                      LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe",
                      __EGL_VENDOR_LIBRARY_FILENAMES=scene._MESA_VENDOR)
    if "PYRUALEAN_LIBERO_EGL_DEVICE" not in os.environ:
        import ctypes
        from mujoco.egl import egl_ext as egl
        addr = egl.eglGetProcAddress("eglQueryDeviceStringEXT")
        fs.need(addr, "Mesa EGL device query unavailable")
        query = ctypes.CFUNCTYPE(ctypes.c_char_p, egl.EGLDeviceEXT, egl.EGLint)(addr)
        devices = [i for i, dev in enumerate(egl.eglQueryDevicesEXT())
                   if b"EGL_MESA_device_software" in (query(dev, egl.EGL_EXTENSIONS) or b"").split()]
        fs.need(len(devices) == 1, "no unique Mesa software EGL device")
        os.environ["PYRUALEAN_LIBERO_EGL_DEVICE"] = str(devices[0])
    scene.configure_rendering("cpu")


def distributed():
    """Check the bank against 50 separately installed starting rows per task."""
    configure_cpu()
    lib = scene.libero_pro()
    with ZipFile(ARCHIVE) as z:
        for suite in fs.SUITES:
            bench = lib["bench"].get_benchmark(suite)()
            for task in range(10):
                old = bench.get_task_init_states(task)
                fs.need(len(old) == 50, "distributed state count")
                bddl = sha(Path(bench.get_task_bddl_file_path(task)).read_bytes())
                old_hashes = {positions(np.asarray(row), FREE_BODIES[suite][task]) for row in old}
                for label in range(50, 74):
                    name = fs.key(suite, task, label)
                    r = json.loads(z.read(name + ".json"))
                    fs.need(r["bddl"] == bddl, name + " changed task")
                    fs.need(r["positions"] not in old_hashes, name + " distributed duplicate")
    return dict(distributed_rows=40 * 50, task_matched_comparisons=960 * 50, duplicates=0)


def simulate(suite, task, label, regenerate=False):
    """Single-process CPU check. Never execute an action chosen by a policy."""
    record = fs.read(suite, task, label)
    configure_cpu()
    lib = scene.libero_pro()
    bench = lib["bench"].get_benchmark(suite)()
    old = bench.get_task_init_states(task)
    fs.need(len(old) == 50, "unexpected number of distributed states")
    restore = fs.restore

    def capture_and_restore(env, frozen):
        # The generation run captured the native reset immediately before
        # restoring it. Recheck all three arrays, with no bank writes.
        captured = fs.capture(env)
        for name, arr in captured.items():
            fs.need(np.array_equal(arr, frozen[name]), "regeneration mismatch in " + name)
        restore(env, captured)

    with patch.object(fs, "restore", capture_and_restore if regenerate else restore):
        sim = scene.LiberoScene(suite, task, label, render="cpu", end_on_success=False)
    try:
        fs.need(sim.steps == 0 and not sim.env.check_success(), "invalid initial scene")
        fs.need(np.isfinite(sim.env.get_sim_state()).all(), "nonfinite simulator state")
        fs.need(fs.finger(sim.env, record["state"]) == record["positions"], "free joints")
        fs.need(all(fs.finger(sim.env, r) != record["positions"] for r in old), "distributed duplicate")
        images = {cam + ".png": sha(_png(sim.view(cam)["color"])) for cam in CAMERAS}
        fs.need(images == record["images"], "initial PNG mismatch " + str(images))
        check = "original" if fs.settled(sim.env) == record["settled"] else "signed_zero"
        return dict(tag=record["tag"], sample_seed=sample_seed(suite, task, label), settled_check=check,
                    step_cap=sim.limit, images=images, regenerated=regenerate)
    finally:
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--distributed", action="store_true")
    group.add_argument("--simulate", nargs=3, metavar=("SUITE", "TASK", "LABEL"))
    group.add_argument("--simulate-all", action="store_true")
    parser.add_argument("--regenerate", action="store_true", help="also compare the seeded native reset")
    args = parser.parse_args()
    if args.regenerate and not (args.simulate or args.simulate_all):
        parser.error("--regenerate requires --simulate or --simulate-all")
    print(json.dumps(audit()), flush=True)
    if args.distributed:
        print(json.dumps(distributed()), flush=True)
    selected = keys() if args.simulate_all else []
    if args.simulate:
        s, t, i = args.simulate
        selected = [(s, int(t), int(i))]
    for key in selected:
        print(json.dumps(simulate(*key, regenerate=args.regenerate)), flush=True)
