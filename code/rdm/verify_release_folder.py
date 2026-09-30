"""Verify a copied or extracted main_v3_R1 release folder.

Usage: python code/rdm/verify_release_folder.py PATH_TO_FOLDER
The folder must contain MANIFEST_SHA256.txt. No source checkout is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


BLOCKED_PARTS = {"matlab", "usefulfunctions"}
BLOCKED_SUFFIXES = {".m", ".mlx", ".asv", ".mat", ".mexw64"}
PRIVATE_MARKERS = (
    "c:" + "\\users\\",
    "onedrive" + " -",
    ".codex/" + "worktrees/",
    "ap_" + "codes5",
)
TEXT_SUFFIXES = {".py", ".md", ".json", ".yaml", ".yml", ".cff", ".txt", ".csv"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(folder: Path) -> dict:
    folder = folder.resolve()
    manifest = folder / "MANIFEST_SHA256.txt"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    expected: dict[str, str] = {}
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        digest, separator, relative = line.partition("  ")
        if separator != "  " or len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError(f"Malformed manifest line {number}")
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or relative in expected:
            raise ValueError(f"Unsafe or duplicate manifest path: {relative}")
        expected[relative] = digest
    actual = {path.relative_to(folder).as_posix(): path for path in folder.rglob("*") if path.is_file() and ".git" not in path.relative_to(folder).parts}
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected) - {"MANIFEST_SHA256.txt"})
    mismatched = [relative for relative, digest in expected.items() if relative in actual and sha256(actual[relative]) != digest]
    blocked = []
    private = []
    for relative, path in actual.items():
        parts = Path(relative).parts
        if any(part.lower() in BLOCKED_PARTS for part in parts) or path.suffix.lower() in BLOCKED_SUFFIXES:
            blocked.append(relative)
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in {"LICENSE", ".gitignore"}:
            content = path.read_text(encoding="utf-8", errors="replace").lower()
            if any(marker in content for marker in PRIVATE_MARKERS):
                private.append(relative)
    result = {
        "folder": str(folder),
        "expected_files": len(expected),
        "missing": missing,
        "extra": extra,
        "hash_mismatches": mismatched,
        "blocked_matlab_or_usefulfunctions": blocked,
        "private_path_markers": private,
        "manifest_sha256": sha256(manifest),
    }
    if any((missing, extra, mismatched, blocked, private)):
        raise ValueError(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(verify(parser.parse_args().folder), indent=2))
