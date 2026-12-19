"""Shared helpers of the ACE Music V1 Flash reference generators.

The reference is upstream's MLX backend, run from a local checkout of the
pinned code revision (see src/music/ace_flash/pins.json). Nothing here
downloads anything or runs an upstream install script.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
import types
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

CRATE = Path(__file__).resolve().parents[1]
PINS = json.loads((CRATE / "src/music/ace_flash/pins.json").read_text())


def upstream(checkout: Path, *modules: str) -> list:
    """Import upstream modules from `checkout`, refusing any other revision.

    The package `__init__` files pull in the service host (logging, process
    control), which the models do not need, so the packages are registered
    by path and only the named modules run.
    """
    run = lambda *a: subprocess.run(  # noqa: E731
        ["git", "-C", str(checkout), *a], check=True, capture_output=True, text=True
    ).stdout.strip()
    head, want = run("rev-parse", "HEAD"), PINS["code"]["revision"]
    if head != want:
        raise SystemExit(f"{checkout} is at {head}, the pin is {want}")
    if run("status", "--porcelain", "--", "acemusic"):
        raise SystemExit(f"{checkout}/acemusic has local changes")
    packages = ("", ".backend", ".backend.mlx", ".backend.pytorch", ".host", ".lm")
    for name in (f"acemusic{package}" for package in packages):
        package = types.ModuleType(name)
        package.__path__ = [str(checkout / name.replace(".", "/"))]
        sys.modules[name] = package
    return [importlib.import_module(name) for name in modules]


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 22):
            sha.update(chunk)
    return sha.hexdigest()


def verify(root: Path, prefix: str) -> None:
    """Check every pinned file under `prefix` before a real-weight run."""
    for entry in PINS["weights"]["files"]:
        if not entry["path"].startswith(prefix):
            continue
        path = root / entry["path"]
        if path.stat().st_size != entry["size"]:
            raise SystemExit(f"{path}: size differs from the pin")
        if entry["sha256"] is None:
            data = path.read_bytes()
            blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            if blob != entry["git_blob"]:
                raise SystemExit(f"{path}: git blob differs from the pin")
        elif digest(path) != entry["sha256"]:
            raise SystemExit(f"{path}: SHA-256 differs from the pin")


class Writer:
    """Writes f32/i32 `.npy` arrays plus a manifest with digests."""

    def __init__(self, out: Path):
        self.out, self.files = out, {}
        out.mkdir(parents=True, exist_ok=True)

    def array(self, name: str, value, dtype=np.float32) -> None:
        path = self.out / f"{name}.npy"
        np.save(path, np.ascontiguousarray(np.asarray(value), dtype=dtype))
        self.files[path.name] = digest(path)

    def text(self, name: str, value: str) -> None:
        (self.out / name).write_text(value)
        self.files[name] = digest(self.out / name)

    def existing(self, name: str) -> None:
        self.files[name] = digest(self.out / name)

    def manifest(self, generator: str, name: str = "manifest.json", **meta) -> None:
        versions = {}
        for package in ("mlx", "mlx-lm", "torch", "transformers"):
            try:
                versions[package] = version(package)
            except PackageNotFoundError:
                pass
        document = {
            "generator": f"tools/{generator}",
            "code_revision": PINS["code"]["revision"],
            "weights_revision": PINS["weights"]["revision"],
            "versions": versions,
            **meta,
            "files": self.files,
        }
        (self.out / name).write_text(json.dumps(document, indent=2) + "\n")
        print(f"wrote {len(self.files) + 1} files to {self.out}")
