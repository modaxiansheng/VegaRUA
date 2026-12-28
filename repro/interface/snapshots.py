"""Materialize and verify selected historical components without importing a model."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
PROFILES = ("fresh", "strict", "pro", "original", "cross")
PATCHES = ("fresh-to-strict.diff", "strict-to-pro.diff", "pro-to-original.diff")
HEADER = ("# Modified for the anonymous study and offline replay. See NOTICE and SOURCES.json.\n"
          "# SPDX-License-Identifier: Apache-2.0\n")
BANK = "hosts/fresh_bank.zip"
CANONICAL = "hosts/canonical.json"
CROSS_HOST = (BANK, CANONICAL, "hosts/libero_scene.py", "hosts/fresh_state.py")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def extract(name, data, profile):
    """Exact line selections in the archived input, with small import shims for excerpts."""
    if name in (BANK, CANONICAL):
        return data
    lines = data.decode("utf-8").splitlines(keepends=True)

    def take(start, end):
        return "".join(lines[start - 1:end])

    # The two earlier versions use the distributed reset branch in libero_scene.
    # Inputs without a special rule retain their complete archived source.
    body = data.decode("utf-8")
    if name == "arms.py":
        body = (take(1, 8) + take(18, 19) + take(21, 21) + take(23, 24) + take(29, 29)
                + take(31, 31) + take(36, 87) + take(107, 107)
                + '    """Feedback and finish methods only. Supply a robot in the replay harness."""\n'
                + take(211, 230 if profile in ("original", "cross") else 232)
                + take(234 if profile in ("original", "cross") else 236, 288 if profile in ("original", "cross") else 292))
    elif name == "skydive/hooks.py":
        body = (take(1, 8) + take(17, 18) + take(26, 26)
                + "from types import SimpleNamespace as DuplexConfig\nfrom ..arms import ArmResult, ArmToolkit\n"
                + "from .perception import encode_image_fast\n\n\n"
                + take(298, 361 if profile in ("original", "cross") else 363))
    elif name == "skydive/perception.py":
        body = (take(1, 8) + "from __future__ import annotations\n\nimport io\n"
                + "from typing import Any\n\nimport numpy as np\n\n\n" + take(37, 68))
    elif name == "hosts/robodojo_native.py":
        body = take(1, 8) + "import io\nfrom typing import Any\n\nimport numpy as np\n\n\n" + take(63, 68)
    elif name == "motion_policy.py":
        body = take(12, 50)  # exact helper-tool guide
    elif name == "referent_choice.py":
        body = (take(56, 57) + take(59, 63) + take(66, 66) + take(68, 72) + take(77, 77)
                + take(80, 83) + take(96, 187) + take(226, 229) + take(329, 596)
                + "\n\n" + take(633, 633)
                + '    """Offline picture path. No secondary model client is included."""\n\n'
                + take(657, 657)
                + '        if mode != "show":\n            raise ValueError("Only show mode uses a chooser in this subset")\n'
                + take(658, 719) + take(738, 743)
                + '        return self._shown(color, masks, query, told, key)\n\n' + take(767, 888))
    return (HEADER + body).encode("utf-8")


def verify(path, profile, reference=None, bank_file=None):
    """Check the shipped bytes, optionally extracting each file again from a run's src/."""
    sources = json.loads((ROOT / "SOURCES.json").read_text())[profile]
    manifest = {k: v["released"] for k, v in sources.items()}
    actual = {p.relative_to(path).as_posix(): sha(p.read_bytes()) for p in path.rglob("*")
              if p.is_file() and "__pycache__" not in p.parts}
    if actual != manifest:
        raise ValueError(f"{profile} mismatch in {sorted(k for k in set(actual) | set(manifest) if actual.get(k) != manifest.get(k))}")
    if reference is not None:
        for k, row in sources.items():
            if "archived" not in row:
                continue
            input_file = bank_file if k == BANK and bank_file else reference / "pyrualean" / k
            raw = input_file.read_bytes()
            if sha(raw) != row["archived"] or extract(k, raw, profile) != (path / k).read_bytes():
                raise ValueError(f"{profile} source mismatch in {k}")


def materialize(profile, output):
    """Write an importable pyrualean/ tree into a new directory."""
    level = PROFILES.index(profile)
    source = ROOT / "src" / "pyrualean"
    verify(source, "fresh")
    output.mkdir()
    target = output / "pyrualean"
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
    for i, patch in enumerate(PATCHES[:level], 1):
        if PROFILES[i] == "strict":
            (target / CANONICAL).unlink()
        if PROFILES[i] == "pro":
            (target / BANK).unlink()
        subprocess.run(["patch", "--batch", "--silent", "--fuzz=0", "-p1",
                        "-i", str(ROOT / "patches" / patch)], cwd=target, check=True)
        verify(target, PROFILES[i])
    if profile == "cross":
        for name in CROSS_HOST:
            shutil.copyfile(source / name, target / name)
        verify(target, "cross")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--out", type=Path, help="new directory for the selected components")
    parser.add_argument("--reference", type=Path, help="optional archived src directory")
    parser.add_argument("--bank", type=Path, help="external archived bank if stored separately from fresh src")
    args = parser.parse_args()
    if args.bank and (args.profile not in ("fresh", "strict", "cross") or not args.reference):
        parser.error("--bank requires a fresh, strict or cross --reference")
    with tempfile.TemporaryDirectory() as tmp:
        package = materialize(args.profile, args.out or Path(tmp) / "src")
        verify(package, args.profile, args.reference, args.bank)
        print(args.profile, "verified")
