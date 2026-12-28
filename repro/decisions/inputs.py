"""Read public task inputs without opening any answer or truth file."""
from functools import lru_cache
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, max_tokens=64)
SAMPLES = 5
CONDITIONS = ("text", "show", "text_moved", "show_moved", "text_warn", "text_plain")


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def seed_of(ident, sample):
    return int(sha(f"many-1226|{ident}|{sample}".encode())[:8], 16) & 0x7fffffff


def inventory(name):
    d = json.loads((HERE / "split.json").read_bytes())
    require(name in d["inventories"], "unknown bank")
    all_items = {i["id"]: i for i in d["full"]}
    return d["full"] if name == "full" else [all_items[key] for key in d["example"]]


class Bank:
    """Immutable logical input records, each with shared initial views and multiple reports."""
    def __init__(self, directory):
        self.directory = Path(directory)
        meta = (self.directory / "inventory.json").read_bytes()
        self.meta = json.loads(meta)
        self.name = self.meta["name"]
        digest = json.loads((HERE / "split.json").read_bytes())["inventories"].get(self.name)
        require(sha(meta) == digest, "unexpected inventory")
        require(self.meta["inventory"] == inventory(self.name), "unexpected item order")
        self.pictures = self.meta["pictures"]
        packed = (self.directory / "prompts.jsonl.gz").read_bytes()
        require(sha(packed) == self.meta["prompts_sha256"], "prompt file changed")
        rows = list(map(json.loads, gzip.decompress(packed).splitlines()))
        self.data = {r["id"]: r for r in rows}
        require(len(self.data) == len(rows) == self.meta["items"], "missing or duplicate item")
        seen = set()
        digest = hashlib.sha256()
        count = 0
        for item, expected in zip(rows, self.meta["inventory"], strict=True):
            require(all(item[k] == v for k,v in expected.items()), "item mismatch")
            require(list(item["variants"]) == expected["conditions"], "condition order")
            for condition in item["conditions"]:
                msgs = self.messages(item["id"], condition)
                require([msg["role"] for msg in msgs] == ["user", "assistant", "user"], "roles")
                for msg in msgs:
                    for part in msg["content"]:
                        require(part["type"] in ("picture", "text"), "unknown message part")
                        if part["type"] == "picture":
                            name = part["name"]
                            require(re.fullmatch("[0-9a-f]{24}", name), "image reference")
                            seen.add(name)
                digest.update(json.dumps([item["id"], condition, msgs]).encode())
                count += 1
        require(seen == set(self.pictures) and count == self.meta["variants"], "incomplete variants")
        require(digest.hexdigest() == self.meta["messages_sha256"], "input digest mismatch")

    def messages(self, ident, condition):
        row = self.data[ident]
        return [row["initial"], *row["variants"][condition]]

    def keys(self):
        for ident, item in self.data.items():
            for condition in item["conditions"]:
                for sample in range(SAMPLES):
                    yield (ident, condition, sample)

    def picture(self, name):
        require(name in self.pictures, "unregistered picture")
        path = self.directory / "pictures" / (name + ".png")
        data = path.read_bytes()
        require(sha(data) == self.pictures[name], "image changed " + name)
        return data

    def verify_pictures(self):
        for name in self.pictures:
            self.picture(name)
        return len(self.pictures)

    @lru_cache(maxsize=32)
    def uri(self, name, size=None):
        data = self.picture(name)
        if size:
            # Use the same contained-frame control as the archived input adapter.
            import numpy as np
            from PIL import Image
            sys.path.insert(0, str(HERE.parent / "interface/src"))
            from pyrualean.referent_choice import fitted
            with Image.open(io.BytesIO(data)) as picture:
                frame = fitted(np.asarray(picture.convert("RGB")).copy(), size)
            ref = json.loads((HERE / "controls.json").read_bytes())["plain"]
            key = ".".join([name, *map(str, size)])
            require(sha(frame.tobytes()) == ref[key][1], "unmarked control pixels differ " + key)
            stream = io.BytesIO()
            frame.save(stream, format="PNG")
            data = stream.getvalue()
        return "data:image/png;base64," + base64.b64encode(data).decode("ascii")

    def request(self, key, model, template):
        """Build the model request. Only the caller sees key, identifiers or variant names."""
        ident, condition, sample = key
        require(isinstance(model, str) and model.strip() and isinstance(template, dict), "model settings")
        require(type(sample) is int and 0 <= sample < SAMPLES, "sample")
        turns = []
        for msg in self.messages(ident, condition):
            parts = []
            for part in msg["content"]:
                if part["type"] == "text":
                    parts.append(dict(type="text", text=part["text"]))
                else:
                    uri = self.uri(part["name"], tuple(part["size"]) if part.get("size") else None)
                    parts.append(dict(type="image_url", image_url=dict(url=uri)))
            content = parts[0]["text"] if len(parts)==1 and parts[0]["type"]=="text" else parts
            turns.append(dict(role=msg["role"], content=content))
        return dict(model=model, messages=turns, seed=seed_of(ident, sample),
                    chat_template_kwargs=template, **SAMPLING)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=HERE / "example")
    parser.add_argument("--pixels", action="store_true", help="also render and verify unmarked controls")
    args = parser.parse_args()
    bank = Bank(args.data)
    print(bank.name, len(bank.data), "items,", bank.meta["variants"], "variants,",
          bank.verify_pictures(), "verified images,", len(list(bank.keys())), "requests per model")
    if args.pixels:
        for key in bank.keys():
            if key[1] == "text_plain" and key[2] == 0:
                bank.request(key, "offline-check", {})
        print("Verified every unmarked control against reference RGB pixels.")
