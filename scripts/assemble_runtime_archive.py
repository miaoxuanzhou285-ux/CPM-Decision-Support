"""Reassemble the authenticated GitHub Release download into the original ZIP."""
import argparse
import hashlib
import json
from pathlib import Path

ARCHIVE = "cpm-runtime-overlay-20261210.zip"
SHA256 = "3537aa688daa4ec4ff01366e6892a134d469260bdbec0ef9b8d4b03a8a05862e"
SIZE = 836030765
PART_NAMES = [f"{ARCHIVE}.{index:03d}" for index in range(1, 17)]


def assemble(directory):
    manifest = json.loads((directory / f"{ARCHIVE}.parts.json").read_text(encoding="utf-8"))
    parts = manifest["parts"]
    if (manifest["archive"] != ARCHIVE or manifest["size"] != SIZE
            or manifest["sha256"] != SHA256 or [part["name"] for part in parts] != PART_NAMES):
        raise ValueError("Part manifest does not describe the expected release.")
    archive = directory / ARCHIVE
    total_hash = hashlib.sha256()
    with archive.open("xb") as output:
        try:
            for part in parts:
                source = directory / part["name"]
                part_hash = hashlib.sha256()
                if source.stat().st_size != part["size"]:
                    raise ValueError(f"Incorrect size: {source.name}")
                with source.open("rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        part_hash.update(chunk)
                        total_hash.update(chunk)
                        output.write(chunk)
                if part_hash.hexdigest() != part["sha256"]:
                    raise ValueError(f"SHA-256 mismatch: {source.name}")
            if output.tell() != SIZE or total_hash.hexdigest() != SHA256:
                raise ValueError("SHA-256 or size mismatch for the assembled ZIP.")
        except BaseException:
            output.close()
            archive.unlink()
            raise
    print(f"{archive} ({SIZE} bytes, SHA-256 {SHA256})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    assemble(parser.parse_args().directory)
