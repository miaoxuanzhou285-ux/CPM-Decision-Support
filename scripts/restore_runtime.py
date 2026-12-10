"""Restore a trusted, locally prepared CPM runtime overlay and verify SHA-256."""
import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path, PurePosixPath


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_path(root, name):
    rel = PurePosixPath(name)
    if (not rel.parts or rel.is_absolute() or "\\" in name or ":" in name
            or any(part in ("..", ".git") for part in rel.parts)):
        raise ValueError(f"Unsafe manifest path: {name}")
    target = root.joinpath(*rel.parts)
    if not target.resolve().is_relative_to(root):
        raise ValueError(f"Path escapes destination: {name}")
    if os.name == "nt":
        # Several historical result names exceed Win32 MAX_PATH after relocation.
        absolute = str(target).replace("/", "\\")
        if absolute.startswith("\\\\"):
            return Path("\\\\?\\UNC\\" + absolute[2:])
        return Path("\\\\?\\" + absolute)
    return target


def verify(path, row):
    return (path.is_file() and path.stat().st_size == row["bytes"]
            and digest(path) == row["sha256"])


def restore(bundle, workspace, verify_only):
    bundle, workspace = bundle.resolve(), workspace.resolve()
    if bundle == workspace or bundle.is_relative_to(workspace) or workspace.is_relative_to(bundle):
        raise ValueError("Use separate bundle and workspace directories.")
    for project in ("MultistageNet-main 2", "MultistageNet-Stage1-TeacherBootstrap-share-20260827"):
        if not (workspace / project / "analysis").is_dir():
            raise ValueError(f"Start with a clean repository copy containing {project}/analysis.")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1 or not manifest["files"]:
        raise ValueError("Unsupported or empty runtime manifest.")
    copies = []
    seen = set()
    objects = set()
    for row in manifest["files"]:
        sha = row["sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError("Invalid SHA-256 in runtime manifest.")
        target = checked_path(workspace, row["path"])
        if target.resolve() in seen:
            raise ValueError(f"Duplicate destination: {target}")
        seen.add(target.resolve())
        if verify_only or target.exists():
            if not verify(target, row):
                raise ValueError(f"Missing or mismatched workspace file: {target}")
            continue
        source = checked_path(bundle, f"objects/{sha}")
        if sha not in objects and not verify(source, row):
            raise ValueError(f"Missing or mismatched bundle object: {source}")
        objects.add(sha)
        copies.append((source, target, row))
    for source, target, row in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as incoming, target.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        if not verify(target, row):
            raise ValueError(f"Restored file failed verification: {target}")
    print(f"Verified {len(seen)} paths. Restored {len(copies)} files.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundle", type=Path)
    cli.add_argument("workspace", type=Path)
    cli.add_argument("--verify-only", action="store_true")
    args = cli.parse_args()
    restore(args.bundle, args.workspace, args.verify_only)
