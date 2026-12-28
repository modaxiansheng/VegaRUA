"""Verify the strict-to-fresh manifest transition or rebuild a provided full runtime."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from snapshots import BANK, CANONICAL, HEADER, ROOT, sha, verify

STRICT = "34e5d6b95feb08b9801a0b008b607ec19a50d55f7e484a1254ade981bf54ce8f"
FRESH = "c3997ff2c8e56ecdb51986f1c9c1cbdb132000e75052fc532c9a45d78b789554"
PREFIX = "src/pyrualean/"
CHANGED = (CANONICAL, "hosts/fresh_state.py", "hosts/libero_scene.py")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def files():
    """Recover the exact runtime bytes, excluding the added package change notices."""
    src = ROOT / PREFIX
    verify(src, "fresh")
    sources = json.loads((ROOT / "SOURCES.json").read_bytes())["fresh"]
    recovered = {}
    for key in CHANGED:
        data = (src / key).read_bytes()
        if key.endswith(".py"):
            data = data.removeprefix(HEADER.encode())
        require(sha(data) == sources[key]["archived"], "runtime bytes differ for " + key)
        recovered[PREFIX + key] = data
    return recovered


def serialize(table):
    return "".join(f"{table[k]}  {k}\n" for k in sorted(table, key=Path)).encode()


def transition(manifest):
    """Use the exact archived input checksum file before reading any of its filenames."""
    require(sha(manifest) == STRICT, "unexpected preflight manifest")
    old = {line[66:]: line[:64] for line in manifest.decode().splitlines()}
    require(serialize(old) == manifest, "preflight manifest format")
    require(old[PREFIX + BANK] == sha((ROOT / PREFIX / BANK).read_bytes()), "bank mismatch")
    replacement = files()
    new = old | {k: sha(v) for k, v in replacement.items()}
    require(sha(serialize(new)) == FRESH, "updated manifest mismatch")
    return old, replacement, new


def rebuild(source, output, source_only=False):
    """Rebuild the run from a separately held, complete preflight tree in a new directory."""
    old, changed, new = transition((source / "SHA256SUMS").read_bytes())
    if source_only:
        old = {k: v for k, v in old.items() if k.startswith("src/")}
        new = {k: v for k, v in new.items() if k.startswith("src/")}
    require(not output.exists(), "destination already exists")
    with TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "runtime"
        for name, expected in old.items():
            path = source / name
            require(path.is_file() and not path.is_symlink() and sha(path.read_bytes()) == expected,
                    "missing or modified original file " + name)
            dest = target / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(path, dest)
            shutil.copymode(path, dest)
        for name, data in changed.items():
            dest = target / name
            if dest.exists():
                dest.chmod(0o644)
            dest.write_bytes(data)
        observed = {p.relative_to(target).as_posix(): sha(p.read_bytes())
                    for p in target.rglob("*") if p.is_file()}
        require(observed == new, "rebuilt tree mismatch")
        (target / "SHA256SUMS").write_bytes(serialize(new))
        target.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preflight", type=Path, help="strict preflight root or its SHA256SUMS")
    parser.add_argument("--out", type=Path, help="optional new runtime directory")
    parser.add_argument("--source-only", action="store_true", help="only require and rebuild src/")
    args = parser.parse_args()
    if args.out:
        rebuild(args.preflight, args.out, args.source_only)
    elif args.source_only:
        parser.error("--source-only requires --out")
    else:
        path = args.preflight
        transition((path / "SHA256SUMS" if path.is_dir() else path).read_bytes())
    print("Verified runtime manifest", FRESH)
