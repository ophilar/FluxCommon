"""Byte identity and non-overwriting publication of local experiment artifacts."""

import hashlib
import os
from pathlib import Path


def stream_sha256(stream, *, chunk_size=1024 * 1024):
    """Hash from the current stream position without closing the stream."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(chunk_size), b""):
        digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path, *, chunk_size=1024 * 1024):
    with Path(path).open("rb") as stream:
        return stream_sha256(stream, chunk_size=chunk_size)


def publish_no_replace(source, destination):
    """Publish a closed, quiescent staged file, retaining the source name.

    A hard link is atomic and fails if the destination already exists or the
    filesystem cannot link the files. The caller owns staging and cleanup.
    POSIX directory entries are synced; Windows has no portable directory fsync.
    A sync error after linking leaves the published name for reconciliation.
    """
    source, destination = Path(source), Path(destination)
    if source.is_symlink() or not source.is_file():
        raise ValueError("Publication requires a regular staged file")
    with source.open("r+b") as stream:
        os.fsync(stream.fileno())
    os.link(source, destination)
    if os.name == "posix":
        fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
