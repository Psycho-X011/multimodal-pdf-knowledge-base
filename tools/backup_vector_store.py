"""Copy an idle local Qdrant store while holding its exclusive storage lock."""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import portalocker


def backup_vector_store(source, destination):
    source = Path(source).resolve(strict=True)
    destination = Path(destination).absolute()
    resolved = destination.resolve()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Backup destination must be fresh")
    if resolved.is_relative_to(source) or source.is_relative_to(resolved):
        raise ValueError("Backup and source must not overlap")
    lock_path = source / ".lock"
    if lock_path.is_symlink() or not lock_path.is_file():
        raise ValueError("Existing Qdrant .lock required; refusing to alter source")
    # Read-only open: acquire the same flock used by Qdrant without changing bytes.
    with lock_path.open("rb") as lock:
        try:
            portalocker.lock(lock, portalocker.LockFlags.EXCLUSIVE | portalocker.LockFlags.NON_BLOCKING)
        except portalocker.exceptions.LockException as error:
            raise RuntimeError("Qdrant store is in use; backup refused") from error
        try:
            if os.fstat(lock.fileno()).st_ino != lock_path.stat().st_ino:
                raise RuntimeError("Qdrant lock changed")
            if any(path.is_symlink() for path in source.rglob("*")):
                raise ValueError("Symlinks in Qdrant store are not supported")
            # copytree creates the destination exclusively and copies SQLite WAL files too.
            shutil.copytree(source, resolved)
        except Exception:
            # Leave any partial copy visible as incomplete; never claim success.
            raise
        finally:
            portalocker.unlock(lock)
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1] / "data/vector_db")
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(backup_vector_store(args.source, args.destination))


if __name__ == "__main__":
    main()
