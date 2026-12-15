"""Minimal dataset and training utilities shared by UniG2P-NAR training and distillation scripts."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "spec/spec.json"
MANIFEST = ROOT / "data/benchmarks/extended/manifest.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Packed:
    def __init__(self, root: str | Path, check_spec: bool = False, manifest_path: str | Path | None = None):
        self.root = Path(root)
        index = self.root / "index.json"
        self.info = info = json.loads(index.read_text("utf-8"))
        self.sha = digest(index)
        manifest = Path(manifest_path) if manifest_path is not None else MANIFEST
        if info["schema"] != 1 or info["manifest_sha256"] != digest(manifest):
            raise ValueError(f"Repack {root} after changing the split or manifest")
        if check_spec and info["spec_sha256"] != digest(SPEC):
            raise ValueError(f"Repack {root} after changing the spec")
        for name, expected in info["files"].items():
            if digest(self.root / (name + ".bin")) != expected:
                raise ValueError(f"Damaged {root}/{name}.bin")
        self.meta = np.fromfile(self.root / "meta.bin", dtype="<u4").reshape(-1, 5).astype(np.int64)
        self.src = np.fromfile(self.root / "source.bin", dtype="<u2").reshape(-1, 4)
        self.tgt = np.fromfile(self.root / "target.bin", dtype="<u2")
        self.weights = np.fromfile(self.root / "weight.bin", dtype="u1")
        if len(self.weights) != len(self.tgt) or (self.meta[:, 1] > 192).any() or (self.meta[:, 3] > 255).any():
            raise ValueError(f"Bad lengths at {root}")


def factor(step: int, total: int, warmup: int, floor: float, flat: float) -> float:
    if step < warmup:
        return min(1.0, (step + 1) / max(warmup, 1))
    decay_start = max(warmup, int(total * flat))
    frac = max(0.0, (step - decay_start) / max(total - decay_start, 1))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * frac))


def save_atomic(obj: object, dest: Path) -> None:
    tmp = dest.with_suffix(".part")
    torch.save(obj, tmp)
    os.replace(tmp, dest)
