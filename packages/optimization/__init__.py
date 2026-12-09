"""Python transport for the canonical JavaScript optimization primitives."""
import json
from pathlib import Path
import subprocess

_BRIDGE = Path(__file__).with_name("bridge.mjs")


def _decode(value):
    if set(value) == {"$number"}:
        if value["$number"] == "Infinity":
            return float("inf")
        if value["$number"] == "-Infinity":
            return float("-inf")
        raise ValueError("Invalid nonfinite-number response")
    return value


def invoke_batch(requests, *, timeout_seconds, node="node"):
    """Execute a JSON-compatible batch using the installed shared engine.

    A request is {"operation": name, "args": [...]}. Finite input numbers are
    required; omit optional trailing arguments and unbounded interval ends.
    The Node runtime must be installed and approved by the consumer.
    Errors, timeouts and missing runtimes propagate; no alternate solver runs.
    """
    payload = json.dumps(list(requests), allow_nan=False, separators=(",", ":"))
    result = subprocess.run(
        [node, str(_BRIDGE)],
        input=payload,
        encoding="utf-8",
        capture_output=True,
        check=True,
        timeout=timeout_seconds,
    )
    return json.loads(result.stdout, object_hook=_decode)
