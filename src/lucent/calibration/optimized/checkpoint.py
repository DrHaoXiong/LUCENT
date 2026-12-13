"""Atomic, content-addressed checkpoints for long shared-memory runs."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import scipy


class Checkpoint:
    def __init__(self, directory, settings, arrays):
        self.root = None
        self.saved = {}
        if directory is None:
            return
        digest = hashlib.sha256(
            json.dumps([settings, np.__version__, scipy.__version__]).encode()
        )
        for arr in arrays:
            a = np.ascontiguousarray(arr)
            digest.update(str((a.shape, a.dtype.str)).encode())
            digest.update(a.view(np.uint8))
        base = Path(__file__).resolve().parents[1]
        for path in sorted(base.rglob("*")):
            if path.suffix in {".py", ".c", ".h"}:
                digest.update(path.relative_to(base).as_posix().encode())
                digest.update(path.read_bytes())
        self.root = Path(directory) / digest.hexdigest()
        self.root.mkdir(exist_ok=True, parents=True)

    def load(self, name):
        if self.root is None:
            return {}
        path = self.root / (name + ".json")
        if not path.is_file():
            return {}
        envelope = json.loads(path.read_text(encoding="utf8"))
        data = envelope["data"]
        if self.check(name, data) != envelope["sha256"]:
            raise ValueError("Invalid NNGP checkpoint checksum")
        return data

    def check(self, name, data):
        data = json.dumps([self.root.name, name, data], allow_nan=False, sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()

    def save(self, name, **data):
        if self.root is None:
            return
        content = json.dumps(
            dict(data=data, sha256=self.check(name, data)), allow_nan=False
        )
        with tempfile.NamedTemporaryFile(
            dir=self.root, delete=False, mode="w", encoding="utf8"
        ) as fp:
            fp.write(content)
        os.replace(fp.name, self.root / (name + ".json"))
