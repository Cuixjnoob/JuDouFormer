from __future__ import annotations

import argparse
import os
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def should_skip(path: Path) -> bool:
    rel = path.relative_to(ROOT).as_posix()
    parts = set(path.parts)
    if "__pycache__" in parts or ".pytest_cache" in parts:
        return True
    if rel.startswith("outputs/") or rel.startswith("results/"):
        return True
    if path.suffix in {".pt", ".bin", ".safetensors"}:
        return True
    if path.name.endswith(".tar.gz"):
        return True
    return False


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="judou_leximemory_scrf_autodl_bundle.tar.gz")
    args = p.parse_args()
    out = ROOT.parent / args.output
    if out.exists():
        out.unlink()
    with tarfile.open(out, "w:gz") as tar:
        for path in ROOT.rglob("*"):
            if path.is_dir() or should_skip(path):
                continue
            tar.add(path, arcname=str(Path(ROOT.name) / path.relative_to(ROOT)))
    print(out)


if __name__ == "__main__":
    main()
