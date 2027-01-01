"""Fixed response grammar, seeds and PNG packing. No connection to an inference service."""
from pathlib import Path
import json,io,sys,base64,copy,hashlib,re,functools
import numpy as np
from PIL import Image
import rendering as rc
import many_bank as mb
SAMPLING = dict(temperature=.6, top_p=.95, top_k=20, max_tokens=64)
SEED = "many-1226"
ANSWER = re.compile(r"(?:<think>\s*</think>\s*)?(?:```(?:python)?\s*\n|`)?pose\.grounding\[(['\"])candidates\1\]\[(\d{1,2})\](?:\n\s*```|`)?")
def named(text, finish="stop"):
    """The index in a reply that has the asked form and nothing else, be it in the list or not."""
    found = ANSWER.fullmatch(str(text or "").strip())
    return int(found[2]) if found and finish == "stop" else None

def parse(text, n, finish="stop"):
    """The index a reply names, None unless the reply is nothing but a valid answer."""
    index = named(text, finish)
    return index if index is not None and index < n else None

def seed_of(ident, sample):
    return int(hashlib.sha256(f"{SEED}|{ident}|{sample}".encode()).hexdigest()[:8], 16) & 0x7fffffff

class Pictures:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.uri = functools.lru_cache(maxsize=256)(self._uri)

    def _uri(self, name, size):
        if size:
            return rc.data_uri(rc.fitted(mb.pixels(self.folder/f"{name}.png"), size))
        return "data:image/png;base64," + base64.b64encode((self.folder/f"{name}.png").read_bytes()).decode("ascii")

    def filled(self, messages):
        """The conversation as the endpoint takes it."""
        def part(p):
            if p["type"] == "text":
                return p
            return dict(type="image_url", image_url=dict(url=self.uri(p["name"], tuple(p["size"]) if p.get("size") else None)))
        return [dict(role=m["role"], content=m["content"][0]["text"] if [p["type"] for p in m["content"]] == ["text"]
                     else [part(p) for p in m["content"]]) for m in messages]
