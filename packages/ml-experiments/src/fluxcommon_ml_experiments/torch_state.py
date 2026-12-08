"""Candidate model-state identities; optional caller-owned Torch/NumPy."""
import hashlib
import struct
from collections.abc import Mapping
from typing import Any, Dict

import numpy as np
import torch


def compute_state_hash(state_dict: Dict[str, Any]) -> str:
    """Hash model state using the existing persisted identity encoding.

    The caller must keep the state immutable for the duration of hashing.
    """
    hasher = hashlib.sha256()

    def update_chunk(value: bytes | memoryview) -> None:
        hasher.update(struct.pack(">Q", len(value)))
        hasher.update(value)

    def update_value(value: Any) -> None:
        if value is None:
            update_chunk(b"none")
        elif isinstance(value, torch.Tensor):
            tensor = value.detach().to("cpu").contiguous()
            update_chunk(b"tensor")
            update_chunk(str(tensor.dtype).encode())
            update_chunk(struct.pack(">Q", tensor.ndim))
            for dimension in tensor.shape:
                update_chunk(struct.pack(">q", dimension))
            update_chunk(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
        elif isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            update_chunk(b"ndarray")
            update_chunk(array.dtype.str.encode())
            update_chunk(struct.pack(">Q", array.ndim))
            for dimension in array.shape:
                update_chunk(struct.pack(">q", dimension))
            # Object arrays retain the legacy pointer-byte encoding.
            # Numeric and other fixed-width arrays can borrow their byte buffer.
            update_chunk(array.tobytes() if array.dtype.hasobject
                         else memoryview(array.reshape(-1).view(np.uint8)))
        elif isinstance(value, np.generic):
            update_chunk(b"numpy_scalar")
            update_value(value.item())
        elif isinstance(value, (bytes, bytearray, memoryview)):
            update_chunk(b"bytes")
            update_chunk(bytes(value))
        elif isinstance(value, Mapping):
            update_chunk(b"mapping")
            keys = list(value)
            if any(not isinstance(key, str) and type(key) is not int for key in keys):
                raise TypeError("Model state keys must be strings or integers")
            keys.sort(key=lambda key: (0, key) if isinstance(key, str) else (1, key))
            update_chunk(struct.pack(">Q", len(keys)))
            for key in keys:
                if isinstance(key, str):
                    update_chunk(key.encode())
                else:
                    update_chunk(b"integer_key")
                    update_chunk(str(key).encode())
                update_value(value[key])
        elif isinstance(value, (list, tuple)):
            update_chunk(b"list" if isinstance(value, list) else b"tuple")
            update_chunk(struct.pack(">Q", len(value)))
            for item in value:
                update_value(item)
        elif isinstance(value, bool):
            update_chunk(b"bool")
            update_chunk(b"1" if value else b"0")
        elif isinstance(value, int):
            update_chunk(b"int")
            update_chunk(str(value).encode())
        elif isinstance(value, float):
            update_chunk(b"float")
            update_chunk(struct.pack(">d", value))
        elif isinstance(value, str):
            update_chunk(b"str")
            update_chunk(value.encode())
        else:
            raise TypeError(f"Unsupported model state value: {type(value).__name__}")

    update_value(state_dict)

    return hasher.hexdigest()


def canonical_module_state_name(name: str) -> str:
    """Normalize torch.compile wrapper names without changing module identity."""
    return name.removeprefix("_orig_mod.").replace("._orig_mod.", ".")


def compute_canonical_module_state_hash(state_dict: Dict[str, Any]) -> str:
    """Hash module state independently of torch.compile wrapper placement."""
    canonical_state = {}
    for name, value in state_dict.items():
        canonical_name = canonical_module_state_name(name)
        if canonical_name in canonical_state:
            raise ValueError(f"Module state has duplicate canonical name: {canonical_name}")
        canonical_state[canonical_name] = value
    return compute_state_hash(canonical_state)
