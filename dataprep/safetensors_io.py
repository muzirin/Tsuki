"""Zero-dependency, spec-compliant Safetensors (.safetensors) reader/writer.

Binary format:
  - 8 bytes: uint64 little-endian header length N
  - N bytes: UTF-8 JSON header mapping tensor names -> {dtype, shape, data_offsets}
             plus optional "__metadata__": {str: str}
  - remaining bytes: contiguous little-endian tensor buffers
"""

from __future__ import annotations

import json
import os
import struct
from typing import Any, Dict, Optional, Tuple

import numpy as np

_NP_TO_ST_DTYPE = {
    np.dtype(np.float16): "F16",
    np.dtype(np.float32): "F32",
    np.dtype(np.float64): "F64",
    np.dtype(np.uint8): "U8",
    np.dtype(np.int32): "I32",
    np.dtype(np.int64): "I64",
    np.dtype(np.bool_): "BOOL",
}

_ST_TO_NP_DTYPE = {v: k for k, v in _NP_TO_ST_DTYPE.items()}


def save_safetensors_numpy(
    tensors: Dict[str, np.ndarray],
    path: str,
    metadata: Optional[Dict[str, str]] = None,
) -> int:
    """Save a dict of NumPy arrays to a spec-compliant .safetensors file."""
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    buffers = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        dt = np.dtype(arr.dtype)
        if dt not in _NP_TO_ST_DTYPE:
            raise TypeError(f"Unsupported dtype {dt} for tensor '{name}'")
        # Enforce little-endian on disk per Safetensors spec
        if dt.byteorder == ">":
            arr = arr.astype(dt.newbyteorder("<"), copy=False)
        raw = arr.tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": _NP_TO_ST_DTYPE[dt.newbyteorder("=")],
            "shape": list(arr.shape),
            "data_offsets": [offset, end],
        }
        buffers.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    # Pad header to 8-byte alignment with spaces (valid JSON, matches HF safetensors)
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in buffers:
            f.write(b)
    return 8 + len(header_bytes) + offset


def load_safetensors_numpy(path: str) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Load a .safetensors file into NumPy arrays + metadata dict."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        data_blob = f.read()

    metadata = header.pop("__metadata__", {})
    out: Dict[str, np.ndarray] = {}
    for name, info in header.items():
        st_dt = info["dtype"]
        if st_dt not in _ST_TO_NP_DTYPE:
            raise TypeError(f"Unsupported safetensors dtype '{st_dt}' for '{name}'")
        np_dt = _ST_TO_NP_DTYPE[st_dt].newbyteorder("<")
        start, end = info["data_offsets"]
        arr = np.frombuffer(data_blob, dtype=np_dt, offset=start, count=(end - start) // np_dt.itemsize)
        out[name] = arr.reshape(info["shape"]).copy()
    return out, metadata


def load_safetensors_torch(path: str):
    """Load a .safetensors file directly into PyTorch tensors + metadata dict."""
    import torch

    np_tensors, metadata = load_safetensors_numpy(path)
    return {k: torch.from_numpy(v) for k, v in np_tensors.items()}, metadata
