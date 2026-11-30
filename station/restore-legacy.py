"""Restore retired SOARM folders to an empty staging directory."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil


def restore(archive: Path, target: Path) -> int:
    archive = archive.resolve()
    target = target.resolve()
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise ValueError("Restore target must be empty")
    manifest = archive / "legacy-manifest.jsonl"
    entries = [json.loads(line) for line in manifest.read_text().splitlines()]
    verified = set()
    links = []
    for row in entries:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError(f"Invalid archive path: {relative}")
        output = target / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        if "link" in row:
            links.append((output, row["link"]))
            continue
        digest = row["sha256"]
        if len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid object identifier")
        source = archive / "objects" / digest
        if digest not in verified:
            with source.open("rb") as stream:
                checksum = sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    checksum.update(block)
            if checksum.hexdigest() != digest:
                raise ValueError(f"Archive checksum mismatch: {digest}")
            verified.add(digest)
        shutil.copyfile(source, output)
        output.chmod(row["mode"])
        os.utime(output, ns=(row["mtime_ns"], row["mtime_ns"]))
    for output, link in links:
        output.symlink_to(link)
    return len(entries)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--archive", type=Path, default=Path(__file__).resolve().parent / "archive")
    args = parser.parse_args()
    print(f"Restored {restore(args.archive, args.target)} archive entries")
