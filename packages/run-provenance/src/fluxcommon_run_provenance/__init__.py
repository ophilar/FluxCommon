"""A portable record for an external solver run, without execution policy."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import re


@dataclass(frozen=True)
class Invocation:
    command: tuple[str, ...]
    cwd: Path
    executable_sha256: str
    timeout_seconds: float | None
    engine_revision: str | None

    def __post_init__(self) -> None:
        if not self.command or not self.command[0]:
            raise ValueError("A command with an executable is required")
        if not self.cwd.is_absolute():
            raise ValueError("Record an absolute working directory")
        if not re.fullmatch(r"[0-9a-f]{64}", self.executable_sha256):
            raise ValueError("Record a lowercase SHA-256 of the resolved executable")
        if self.timeout_seconds is not None and (
            not isfinite(self.timeout_seconds) or self.timeout_seconds <= 0
        ):
            raise ValueError("A configured timeout must be finite and positive")
        if self.engine_revision is not None and not self.engine_revision.strip():
            raise ValueError("An engine revision must be nonblank or explicitly unavailable")

    def as_record(self) -> dict[str, object]:
        return {
            "command": list(self.command),
            "cwd": str(self.cwd),
            "executable_sha256": self.executable_sha256,
            "timeout_seconds": self.timeout_seconds,
            "engine_revision": self.engine_revision,
        }


@dataclass(frozen=True)
class Completion:
    returncode: int | None
    timed_out: bool

    def __post_init__(self) -> None:
        if (self.returncode is None) != self.timed_out:
            raise ValueError("Use a return code for an exit or a timeout flag, not both")

    def as_record(self) -> dict[str, int | bool | None]:
        return {"returncode": self.returncode, "timed_out": self.timed_out}
