"""16 KB page-aligned F_NOCACHE safetensors I/O, streaming layer sources, and Colnb83 NVFP4 converter."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
import fcntl
import gc
import json
import math
import mmap
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
from typing import Any

import mlx.core as mx
import numpy as np

from .nvfp4 import unswizzle_block_scales_np

PAGE = 16384
ALIGN = 64
_MAX_SLAB = 1536 << 20  # 1.5 GiB cap keeps MLX uint8 slice offsets < 2 GiB (int32 limit)
_MAX_GAP_BYTES = 4 << 20  # 4 MiB max unused gap merged into a single partial-read slab
_WRITE_CHUNK_BYTES = 64 << 20
_NVFP4_GLOBAL_SCALE_FACTOR = 2688.0  # 448.0 (E4M3 max) * 6.0 (E2M1 max)
_MS_INVALIDATE = 0x0002

_ST_TO_MX_DTYPE: dict[str, mx.Dtype] = {
    "F32": mx.float32,
    "F16": mx.float16,
    "BF16": mx.bfloat16,
    "F8_E4M3": mx.uint8,
    "U8": mx.uint8,
    "I8": mx.int8,
    "U16": mx.uint16,
    "I16": mx.int16,
    "U32": mx.uint32,
    "I32": mx.int32,
    "U64": mx.uint64,
    "I64": mx.int64,
    "BOOL": mx.bool_,
    "F64": mx.float64,
}

_ST_ITEMSIZE: dict[str, int] = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "F8_E4M3": 1,
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "U32": 4,
    "I32": 4,
    "U64": 8,
    "I64": 8,
    "BOOL": 1,
    "F64": 8,
}

_ST_TO_NP_DTYPE: dict[str, np.dtype] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "F8_E4M3": np.dtype("u1"),
    "U8": np.dtype("u1"),
    "I8": np.dtype("i1"),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "U32": np.dtype("<u4"),
    "I32": np.dtype("<i4"),
    "U64": np.dtype("<u8"),
    "I64": np.dtype("<i8"),
    "BOOL": np.dtype("?"),
    "F64": np.dtype("<f8"),
}

_MX_TO_ST_DTYPE: dict[mx.Dtype, str] = {
    mx.float32: "F32",
    mx.float16: "F16",
    mx.bfloat16: "BF16",
    mx.uint8: "U8",
    mx.int8: "I8",
    mx.uint16: "U16",
    mx.int16: "I16",
    mx.uint32: "U32",
    mx.int32: "I32",
    mx.uint64: "U64",
    mx.int64: "I64",
    mx.bool_: "BOOL",
    mx.float64: "F64",
}

_NP_TO_ST_DTYPE: dict[np.dtype, str] = {
    np.dtype("float32"): "F32",
    np.dtype("float16"): "F16",
    np.dtype("uint8"): "U8",
    np.dtype("int8"): "I8",
    np.dtype("uint16"): "U16",
    np.dtype("int16"): "I16",
    np.dtype("uint32"): "U32",
    np.dtype("int32"): "I32",
    np.dtype("uint64"): "U64",
    np.dtype("int64"): "I64",
    np.dtype("bool"): "BOOL",
    np.dtype("float64"): "F64",
}

_LIBC: ctypes.CDLL | None = None


def _get_libc() -> ctypes.CDLL:
    global _LIBC
    if _LIBC is None:
        lib = ctypes.CDLL(None, use_errno=True)
        lib.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        lib.msync.restype = ctypes.c_int
        _LIBC = lib
    return _LIBC


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _enable_nocache_fd(fd: int) -> None:
    """Disable macOS unified buffer cache on ``fd`` via F_NOCACHE."""
    if sys.platform == "darwin" and hasattr(fcntl, "F_NOCACHE"):
        try:
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        except OSError:
            pass


def _open_nocache(path: str | Path, flags: int = os.O_RDONLY, mode: int = 0o644) -> int:
    fd = os.open(os.fspath(path), flags, mode)
    try:
        _enable_nocache_fd(fd)
    except Exception:
        os.close(fd)
        raise
    return fd


def _pread_exact(fd: int, nbytes: int, offset: int) -> bytes:
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    pos = 0
    while pos < nbytes:
        n = os.preadv(fd, [mv[pos:]], offset + pos)
        if n <= 0:
            raise EOFError(f"Unexpected EOF reading {nbytes} bytes at offset {offset}")
        pos += n
    return bytes(buf)


def _preadv_exact(fd: int, buf: memoryview, file_offset: int) -> int:
    total = len(buf)
    pos = 0
    chunk_limit = 128 << 20
    while pos < total:
        end = min(total, pos + chunk_limit)
        n = os.preadv(fd, [buf[pos:end]], file_offset + pos)
        if n <= 0:
            raise EOFError(
                f"Unexpected EOF in os.preadv at offset {file_offset + pos} ({pos}/{total})"
            )
        pos += n
    return pos


def _pwrite_exact(fd: int, data: bytes | bytearray | memoryview, offset: int) -> int:
    if len(data) == 0:
        return 0
    mv = memoryview(data).cast("B")
    total = len(mv)
    pos = 0
    while pos < total:
        end = min(total, pos + _WRITE_CHUNK_BYTES)
        n = os.pwrite(fd, mv[pos:end], offset + pos)
        if n <= 0:
            raise OSError(f"Short pwrite at offset {offset + pos} ({pos}/{total})")
        pos += n
    return pos


def _alloc_page_aligned_slab(nbytes: int) -> mx.array:
    """Allocate a page-aligned MLX uint8 slab of at least ``PAGE`` bytes."""
    aligned = max(PAGE, _align_up(int(nbytes), PAGE))
    slab = mx.zeros((aligned,), dtype=mx.uint8)
    mx.eval(slab)
    return slab


def _tensor_view_from_slab(
    slab: mx.array,
    rel_start: int,
    rel_end: int,
    st_dtype: str,
    shape: tuple[int, ...],
) -> mx.array:
    if st_dtype not in _ST_TO_MX_DTYPE:
        raise ValueError(f"Unsupported safetensors dtype {st_dtype!r}")
    mx_dtype = _ST_TO_MX_DTYPE[st_dtype]
    if rel_end == rel_start:
        return mx.zeros(shape, dtype=mx_dtype)
    byte_slice = slab[rel_start:rel_end]
    if mx_dtype == mx.uint8:
        return byte_slice.reshape(shape)
    return byte_slice.view(mx_dtype).reshape(shape)


def _prepare_tensor_buffer(
    value: mx.array | np.ndarray,
    st_dtype_override: str | None = None,
) -> tuple[str, tuple[int, ...], memoryview, Any]:
    """Return ``(st_dtype, shape, byte_memoryview, owner_ref)`` without unnecessary copies."""
    if isinstance(value, mx.array):
        mx.eval(value)
        st_dtype = st_dtype_override or _MX_TO_ST_DTYPE.get(value.dtype)
        if st_dtype is None:
            raise ValueError(f"Unsupported MLX dtype: {value.dtype}")
        shape = tuple(int(s) for s in value.shape)
        if value.dtype == mx.bfloat16:
            np_arr = np.array(value.view(mx.uint16), copy=False)
        else:
            np_arr = np.array(value, copy=False)
        if np_arr.size == 0:
            return st_dtype, shape, memoryview(b""), np_arr
        if not np_arr.flags.c_contiguous:
            np_arr = np.ascontiguousarray(np_arr)
        mv = memoryview(np_arr).cast("B")
        return st_dtype, shape, mv, np_arr

    np_arr = np.asarray(value)
    st_dtype = st_dtype_override or _NP_TO_ST_DTYPE.get(np_arr.dtype)
    if st_dtype is None:
        raise ValueError(f"Unsupported NumPy dtype: {np_arr.dtype}")
    shape = tuple(int(s) for s in np_arr.shape)
    if np_arr.size == 0:
        return st_dtype, shape, memoryview(b""), np_arr
    if not np_arr.flags.c_contiguous:
        np_arr = np.ascontiguousarray(np_arr)
    mv = memoryview(np_arr).cast("B")
    return st_dtype, shape, mv, np_arr


def read_header(
    path: str | Path,
    *,
    include_metadata: bool = False,
) -> tuple[dict[str, Any], int]:
    """Read safetensors header via F_NOCACHE, returning ``(tensors_meta, data_offset)``."""
    p = Path(path)
    fd = _open_nocache(p, os.O_RDONLY)
    try:
        file_size = os.fstat(fd).st_size
        if file_size < 8:
            raise ValueError(f"Invalid safetensors file (size={file_size}): {p}")
        header_len = struct.unpack("<Q", _pread_exact(fd, 8, 0))[0]
        if header_len == 0 or 8 + header_len > file_size:
            raise ValueError(f"Invalid safetensors header_len={header_len} in {p}")
        header_raw = _pread_exact(fd, header_len, 8)
    finally:
        os.close(fd)

    header = json.loads(header_raw.decode("utf-8"))
    if not include_metadata:
        header.pop("__metadata__", None)
    return header, 8 + header_len


def write_aligned(
    path: str | Path,
    tensors: Mapping[str, mx.array | np.ndarray],
    metadata: Mapping[str, str] | None = None,
    *,
    dtypes: Mapping[str, str] | None = None,
    align: int = ALIGN,
    page: int = PAGE,
) -> Path:
    """Write a 16 KB page-aligned and 64-byte tensor-aligned safetensors file via F_NOCACHE."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dtype_overrides = dtypes or {}

    prepared: list[tuple[str, str, tuple[int, ...], memoryview, Any, int]] = []
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    cur = 0
    for key in sorted(tensors.keys()):
        st_dtype, shape, mv, owner = _prepare_tensor_buffer(
            tensors[key], dtype_overrides.get(key)
        )
        nbytes = len(mv)
        start = _align_up(cur, align)
        end = start + nbytes
        header[key] = {
            "dtype": st_dtype,
            "shape": list(shape),
            "data_offsets": [start, end],
        }
        prepared.append((key, st_dtype, shape, mv, owner, start))
        cur = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    hdr_pad = (page - ((8 + len(header_bytes)) % page)) % page
    if hdr_pad:
        header_bytes += b" " * hdr_pad
    data_offset = 8 + len(header_bytes)
    tail_pad = (page - (cur % page)) % page

    fd_tmp, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.", suffix=".tmp", dir=out_path.parent
    )
    tmp_path = Path(tmp_name)
    try:
        _enable_nocache_fd(fd_tmp)
        _pwrite_exact(fd_tmp, struct.pack("<Q", len(header_bytes)), 0)
        _pwrite_exact(fd_tmp, header_bytes, 8)
        written = 0
        for _key, _st_dtype, _shape, mv, _owner, start in prepared:
            if start > written:
                _pwrite_exact(fd_tmp, b"\x00" * (start - written), data_offset + written)
                written = start
            if len(mv) > 0:
                _pwrite_exact(fd_tmp, mv, data_offset + start)
                written = start + len(mv)
        if tail_pad > 0:
            _pwrite_exact(fd_tmp, b"\x00" * tail_pad, data_offset + written)
        os.close(fd_tmp)
        fd_tmp = -1
        os.replace(tmp_path, out_path)
    finally:
        if fd_tmp >= 0:
            os.close(fd_tmp)
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return out_path


def iter_nocache(
    path: str | Path,
    *,
    keys: Sequence[str] | None = None,
    max_slab: int = _MAX_SLAB,
) -> Iterator[tuple[str, mx.array]]:
    """Stream ``(key, mx.array)`` via F_NOCACHE + os.preadv with slab size <= ``max_slab``."""
    if max_slab < PAGE:
        raise ValueError(f"max_slab ({max_slab}) must be >= PAGE ({PAGE})")
    p = Path(path)
    header, data_offset = read_header(p)
    wanted = set(keys) if keys is not None else None

    entries: list[tuple[int, int, str, str, tuple[int, ...]]] = []
    for k, info in header.items():
        if wanted is not None and k not in wanted:
            continue
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        entries.append((start, end, k, str(info["dtype"]), tuple(int(s) for s in info["shape"])))
    if wanted is not None:
        missing = wanted - {e[2] for e in entries}
        if missing:
            raise KeyError(f"Missing keys in {p}: {sorted(missing)[:5]}")
    entries.sort(key=lambda item: (item[0], item[1]))

    fd = _open_nocache(p, os.O_RDONLY)
    try:
        file_size = os.fstat(fd).st_size
        i = 0
        while i < len(entries):
            start, end, k, st_dtype, shape = entries[i]
            nbytes = end - start
            if nbytes == 0:
                yield k, mx.zeros(shape, dtype=_ST_TO_MX_DTYPE[st_dtype])
                i += 1
                continue

            if nbytes > max_slab:
                # Single oversized tensor (> max_slab, e.g. > 1.5 GiB): read directly into target array
                mx_dtype = _ST_TO_MX_DTYPE[st_dtype]
                arr = mx.zeros(shape, dtype=mx_dtype)
                mx.eval(arr)
                _preadv_exact(fd, memoryview(arr).cast("B"), data_offset + start)
                yield k, arr
                i += 1
                continue

            abs_first = data_offset + start
            read_start = (abs_first // PAGE) * PAGE
            group: list[tuple[int, int, str, str, tuple[int, ...]]] = [entries[i]]
            group_end_abs = data_offset + end
            j = i + 1
            while j < len(entries):
                n_start, n_end, _nk, _ndt, _nsh = entries[j]
                if n_end - n_start > max_slab:
                    break
                n_abs_start = data_offset + n_start
                n_abs_end = data_offset + n_end
                if n_abs_start - group_end_abs > _MAX_GAP_BYTES:
                    break
                if n_abs_end - read_start > max_slab:
                    break
                group.append(entries[j])
                if n_abs_end > group_end_abs:
                    group_end_abs = n_abs_end
                j += 1

            read_end = min(file_size, _align_up(group_end_abs, PAGE))
            read_bytes = read_end - read_start
            slab = _alloc_page_aligned_slab(read_bytes)
            mv = memoryview(slab).cast("B")
            _preadv_exact(fd, mv[:read_bytes], read_start)
            del mv

            for e_start, e_end, e_key, e_dtype, e_shape in group:
                rel_start = (data_offset + e_start) - read_start
                rel_end = (data_offset + e_end) - read_start
                yield e_key, _tensor_view_from_slab(slab, rel_start, rel_end, e_dtype, e_shape)
            del slab
            i = j
    finally:
        os.close(fd)


def load_nocache(
    path: str | Path,
    *,
    keys: Sequence[str] | None = None,
    max_slab: int = _MAX_SLAB,
) -> dict[str, mx.array]:
    """Load all (or selected) tensors from a safetensors file via F_NOCACHE."""
    out: dict[str, mx.array] = {}
    for k, v in iter_nocache(path, keys=keys, max_slab=max_slab):
        out[k] = v
    if out:
        mx.eval(*out.values())
    return out


def read_whole(path: str | Path) -> dict[str, mx.array]:
    """Read an entire safetensors file in one F_NOCACHE slab when <= _MAX_SLAB."""
    p = Path(path)
    header, data_offset = read_header(p)
    if not header:
        return {}
    max_end = max(int(info["data_offsets"][1]) for info in header.values())
    if max_end == 0:
        return {
            k: mx.zeros(tuple(int(s) for s in info["shape"]), dtype=_ST_TO_MX_DTYPE[str(info["dtype"])])
            for k, info in header.items()
        }
    if max_end > _MAX_SLAB:
        return load_nocache(p)

    fd = _open_nocache(p, os.O_RDONLY)
    try:
        file_size = os.fstat(fd).st_size
        read_start = (data_offset // PAGE) * PAGE
        abs_end = data_offset + max_end
        read_end = min(file_size, _align_up(abs_end, PAGE))
        read_bytes = read_end - read_start
        slab = _alloc_page_aligned_slab(read_bytes)
        mv = memoryview(slab).cast("B")
        _preadv_exact(fd, mv[:read_bytes], read_start)
        del mv
    finally:
        os.close(fd)

    out: dict[str, mx.array] = {}
    for k, info in header.items():
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        rel_start = (data_offset + start) - read_start
        rel_end = (data_offset + end) - read_start
        out[k] = _tensor_view_from_slab(
            slab,
            rel_start,
            rel_end,
            str(info["dtype"]),
            tuple(int(s) for s in info["shape"]),
        )
    if out:
        mx.eval(*out.values())
    return out


def realign(
    src_path: str | Path,
    dst_path: str | Path | None = None,
    *,
    align: int = ALIGN,
    page: int = PAGE,
) -> Path:
    """Re-pack an existing safetensors file with 16 KB header/tail and 64 B tensor alignment."""
    src = Path(src_path)
    dst = src if dst_path is None else Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    header, src_data_offset = read_header(src, include_metadata=True)
    metadata = header.pop("__metadata__", None)

    out_header: dict[str, Any] = {}
    if metadata:
        out_header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    copy_plan: list[tuple[int, int, int, int]] = []  # (src_start, src_end, dst_start, nbytes)
    cur = 0
    for key in sorted(header.keys()):
        info = header[key]
        src_start, src_end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        nbytes = src_end - src_start
        dst_start = _align_up(cur, align)
        dst_end = dst_start + nbytes
        out_header[key] = {
            "dtype": info["dtype"],
            "shape": list(info["shape"]),
            "data_offsets": [dst_start, dst_end],
        }
        copy_plan.append((src_start, src_end, dst_start, nbytes))
        cur = dst_end

    hb = json.dumps(out_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    hdr_pad = (page - ((8 + len(hb)) % page)) % page
    if hdr_pad:
        hb += b" " * hdr_pad
    dst_data_offset = 8 + len(hb)
    tail_pad = (page - (cur % page)) % page

    fd_in = _open_nocache(src, os.O_RDONLY)
    fd_tmp, tmp_name = tempfile.mkstemp(
        prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent
    )
    tmp_path = Path(tmp_name)
    try:
        _enable_nocache_fd(fd_tmp)
        _pwrite_exact(fd_tmp, struct.pack("<Q", len(hb)), 0)
        _pwrite_exact(fd_tmp, hb, 8)
        buf = bytearray(min(_WRITE_CHUNK_BYTES, max(PAGE, cur)))
        mv_buf = memoryview(buf)
        written = 0
        for src_start, _src_end, dst_start, nbytes in copy_plan:
            if dst_start > written:
                _pwrite_exact(fd_tmp, b"\x00" * (dst_start - written), dst_data_offset + written)
                written = dst_start
            copied = 0
            while copied < nbytes:
                step = min(len(buf), nbytes - copied)
                _preadv_exact(fd_in, mv_buf[:step], src_data_offset + src_start + copied)
                _pwrite_exact(fd_tmp, mv_buf[:step], dst_data_offset + dst_start + copied)
                copied += step
            written = dst_start + nbytes
        if tail_pad > 0:
            _pwrite_exact(fd_tmp, b"\x00" * tail_pad, dst_data_offset + written)
        os.close(fd_tmp)
        fd_tmp = -1
        os.replace(tmp_path, dst)
    finally:
        os.close(fd_in)
        if fd_tmp >= 0:
            os.close(fd_tmp)
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return dst


def read_rows_nocache(
    path: str | Path,
    key: str,
    row_indices: Sequence[int] | np.ndarray | mx.array,
) -> mx.array:
    """Read only selected rows of a tensor from a safetensors file via F_NOCACHE + os.preadv."""
    p = Path(path)
    header, data_offset = read_header(p)
    if key not in header:
        raise KeyError(f"Key {key!r} not found in {p}")
    info = header[key]
    st_dtype = str(info["dtype"])
    shape = tuple(int(s) for s in info["shape"])
    if not shape:
        raise ValueError(f"Cannot read rows from scalar tensor {key!r}")
    if st_dtype not in _ST_TO_MX_DTYPE:
        raise ValueError(f"Unsupported safetensors dtype {st_dtype!r} for {key!r}")

    mx_dtype = _ST_TO_MX_DTYPE[st_dtype]
    np_dtype = _ST_TO_NP_DTYPE[st_dtype]
    itemsize = _ST_ITEMSIZE[st_dtype]
    num_rows = shape[0]
    row_shape = shape[1:]
    row_elems = math.prod(row_shape) if row_shape else 1
    row_bytes = row_elems * itemsize

    if isinstance(row_indices, mx.array):
        mx.eval(row_indices)
        rows_np = np.array(row_indices, dtype=np.int64)
    else:
        rows_np = np.asarray(row_indices, dtype=np.int64)
    orig_idx_shape = rows_np.shape
    flat_rows = rows_np.reshape(-1)
    if flat_rows.size == 0:
        return mx.zeros((*orig_idx_shape, *row_shape), dtype=mx_dtype)

    if np.any(flat_rows < 0) or np.any(flat_rows >= num_rows):
        bad = flat_rows[(flat_rows < 0) | (flat_rows >= num_rows)][0]
        raise IndexError(f"Row index {int(bad)} out of range [0, {num_rows}) for {key!r}")

    unique_rows, inv_idx = np.unique(flat_rows, return_inverse=True)
    tensor_abs_start = data_offset + int(info["data_offsets"][0])

    # Group adjacent unique rows within 1 page so each read stays page-aligned & batched
    runs: list[tuple[int, int, int, int]] = []  # (u_start_idx, u_end_idx, row_start, row_end)
    r_i = 0
    n_u = len(unique_rows)
    while r_i < n_u:
        row0 = int(unique_rows[r_i])
        row_end = row0
        r_j = r_i + 1
        while r_j < n_u:
            cand = int(unique_rows[r_j])
            gap_bytes = (cand - row_end - 1) * row_bytes
            span_bytes = (cand - row0 + 1) * row_bytes
            if gap_bytes <= PAGE and span_bytes <= (16 << 20):
                row_end = cand
                r_j += 1
            else:
                break
        runs.append((r_i, r_j, row0, row_end))
        r_i = r_j

    unique_buf = np.empty((n_u, row_elems), dtype=np_dtype)
    fd = _open_nocache(p, os.O_RDONLY)
    try:
        file_size = os.fstat(fd).st_size
        scratch = bytearray()
        for u_s, u_e, row0, row_end in runs:
            abs_s = tensor_abs_start + row0 * row_bytes
            abs_e = tensor_abs_start + (row_end + 1) * row_bytes
            aligned_s = (abs_s // PAGE) * PAGE
            aligned_e = min(file_size, _align_up(abs_e, PAGE))
            need = aligned_e - aligned_s
            if len(scratch) < need:
                scratch = bytearray(need)
            mv = memoryview(scratch)[:need]
            _preadv_exact(fd, mv, aligned_s)
            for u_idx in range(u_s, u_e):
                row_id = int(unique_rows[u_idx])
                off = (tensor_abs_start + row_id * row_bytes) - aligned_s
                unique_buf[u_idx] = np.frombuffer(mv[off : off + row_bytes], dtype=np_dtype)
    finally:
        os.close(fd)

    if n_u == 1:
        gathered_np = np.broadcast_to(unique_buf[0:1], (flat_rows.size, row_elems)).copy()
    elif np.array_equal(inv_idx, np.arange(n_u)):
        gathered_np = unique_buf
    else:
        gathered_np = unique_buf[inv_idx]

    gathered_np = gathered_np.reshape(*orig_idx_shape, *row_shape)
    if st_dtype == "BF16":
        return mx.array(gathered_np, dtype=mx.uint16).view(mx.bfloat16)
    return mx.array(gathered_np, dtype=mx_dtype)


def drop_cache(path: str | Path) -> int:
    """Invalidate macOS UBC page cache for ``path`` without root via mmap + msync(MS_INVALIDATE)."""
    p = Path(path)
    targets = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
    libc = _get_libc()
    dropped_bytes = 0
    for target in targets:
        if not target.is_file():
            continue
        fd = os.open(os.fspath(target), os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            if size <= 0:
                continue
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            try:
                view = np.frombuffer(mm, dtype=np.uint8)
                addr = int(view.ctypes.data)
                ret = libc.msync(
                    ctypes.c_void_p(addr),
                    ctypes.c_size_t(size),
                    ctypes.c_int(_MS_INVALIDATE),
                )
                del view
                if ret == 0:
                    dropped_bytes += size
            finally:
                mm.close()
        finally:
            os.close(fd)
    return dropped_bytes


class LayerSource(ABC):
    """Abstract interface providing per-layer weight dicts for sequential execution."""

    def __init__(self, files: Sequence[str | Path]) -> None:
        self.files: list[Path] = [Path(f) for f in files]

    def __len__(self) -> int:
        return len(self.files)

    @abstractmethod
    def get(self, idx: int) -> dict[str, mx.array]:
        raise NotImplementedError

    def release(self, idx: int) -> None:
        del idx

    def prefetch(self, idx: int) -> None:
        del idx

    def close(self) -> None:
        pass

    def _resolve_index(self, idx: int) -> int:
        if idx < 0:
            idx += len(self.files)
        if idx < 0 or idx >= len(self.files):
            raise IndexError(f"Layer index {idx} out of range [0, {len(self.files)})")
        return idx

    def __getitem__(self, idx: int) -> dict[str, mx.array]:
        return self.get(idx)

    @contextmanager
    def layer(self, idx: int) -> Iterator[dict[str, mx.array]]:
        resolved = self._resolve_index(idx)
        weights = self.get(resolved)
        try:
            yield weights
        finally:
            self.release(resolved)

    def __iter__(self) -> Iterator[dict[str, mx.array]]:
        for idx in range(len(self.files)):
            with self.layer(idx) as weights:
                yield weights

    def __enter__(self) -> "LayerSource":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()


class ResidentLayerSource(LayerSource):
    """All layer files loaded once via F_NOCACHE and kept resident in memory."""

    def __init__(self, files: Sequence[str | Path]) -> None:
        super().__init__(files)
        self._layers: list[dict[str, mx.array]] = [read_whole(f) for f in self.files]

    def get(self, idx: int) -> dict[str, mx.array]:
        return self._layers[self._resolve_index(idx)]

    def close(self) -> None:
        self._layers.clear()


class _StreamSlot:
    def __init__(self, slot_id: int, slab_sizes: list[int]) -> None:
        self.slot_id = slot_id
        self.slabs: list[mx.array] = [_alloc_page_aligned_slab(sz) for sz in slab_sizes]
        self.state: str = "free"  # "free" | "loading" | "ready" | "in_use"
        self.layer_idx: int | None = None
        self.future: Future[None] | None = None
        self.error: BaseException | None = None
        self.use_seq: int = 0


class StreamedLayerSource(LayerSource):
    """Background-threaded os.preadv double/window-buffered layer streamer into MLX slabs."""

    def __init__(
        self,
        files: Sequence[str | Path],
        window: int = 2,
        *,
        drop_cache_on_close: bool = False,
        max_slab: int = _MAX_SLAB,
    ) -> None:
        super().__init__(files)
        self.window = max(1, int(window))
        self.drop_cache_on_close = drop_cache_on_close
        self.max_slab = int(max_slab)
        self._lock = threading.Condition()
        self._closed = False
        self._seq_counter = 0

        # Parse headers only (zero weight I/O) and partition each layer into <= max_slab chunks
        self._plans: list[list[tuple[int, int, list[tuple[str, str, tuple[int, ...], int, int]]]]] = []
        max_chunks = 0
        max_chunk_sizes: list[int] = []
        for path in self.files:
            header, data_offset = read_header(path)
            entries = sorted(
                (
                    (
                        int(info["data_offsets"][0]),
                        int(info["data_offsets"][1]),
                        k,
                        str(info["dtype"]),
                        tuple(int(s) for s in info["shape"]),
                    )
                    for k, info in header.items()
                ),
                key=lambda item: (item[0], item[1]),
            )
            fd = os.open(os.fspath(path), os.O_RDONLY)
            try:
                file_size = os.fstat(fd).st_size
            finally:
                os.close(fd)

            chunks: list[tuple[int, int, list[tuple[str, str, tuple[int, ...], int, int]]]] = []
            i = 0
            while i < len(entries):
                start, end, k, st_dt, shape = entries[i]
                nbytes = end - start
                if nbytes > self.max_slab:
                    raise ValueError(
                        f"Tensor {k!r} in {path} ({nbytes} bytes) exceeds max_slab={self.max_slab}"
                    )
                abs_s = data_offset + start
                read_start = (abs_s // PAGE) * PAGE
                grp: list[tuple[str, str, tuple[int, ...], int, int]] = []
                group_end_abs = data_offset + end
                j = i
                while j < len(entries):
                    e_s, e_e, e_k, e_dt, e_sh = entries[j]
                    e_abs_s = data_offset + e_s
                    e_abs_e = data_offset + e_e
                    if e_e - e_s > self.max_slab:
                        break
                    if e_abs_e - read_start > self.max_slab:
                        break
                    grp.append((e_k, e_dt, e_sh, e_abs_s - read_start, e_abs_e - read_start))
                    if e_abs_e > group_end_abs:
                        group_end_abs = e_abs_e
                    j += 1
                read_end = min(file_size, _align_up(group_end_abs, PAGE))
                read_len = max(PAGE, _align_up(read_end - read_start, PAGE))
                chunks.append((read_start, read_end - read_start, grp))
                chunk_idx = len(chunks) - 1
                if chunk_idx >= len(max_chunk_sizes):
                    max_chunk_sizes.append(read_len)
                else:
                    max_chunk_sizes[chunk_idx] = max(max_chunk_sizes[chunk_idx], read_len)
                i = j
            if not chunks:
                chunks.append((0, 0, []))
                if not max_chunk_sizes:
                    max_chunk_sizes.append(PAGE)
            max_chunks = max(max_chunks, len(chunks))
            self._plans.append(chunks)

        if self.files:
            num_slots = min(self.window, len(self.files))
            self._slots = [_StreamSlot(s, max_chunk_sizes) for s in range(num_slots)]
            self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="magi2-stfile"
            )
        else:
            self._slots = []
            self._executor = None

    def _read_layer_into_slot(self, slot: _StreamSlot, layer_idx: int) -> None:
        path = self.files[layer_idx]
        chunks = self._plans[layer_idx]
        fd = _open_nocache(path, os.O_RDONLY)
        try:
            for c_idx, (read_start, read_bytes, _grp) in enumerate(chunks):
                if read_bytes <= 0:
                    continue
                mv = memoryview(slot.slabs[c_idx]).cast("B")
                try:
                    _preadv_exact(fd, mv[:read_bytes], read_start)
                finally:
                    del mv
        finally:
            os.close(fd)

    def _on_load_done(self, slot: _StreamSlot, layer_idx: int, fut: Future[None]) -> None:
        exc = fut.exception()
        with self._lock:
            if slot.layer_idx == layer_idx and slot.state == "loading":
                slot.error = exc
                slot.state = "ready"
            self._lock.notify_all()

    def _pick_slot_locked(self, *, allow_evict_in_use: bool) -> _StreamSlot | None:
        for slot in self._slots:
            if slot.state == "free":
                return slot
        ready = [s for s in self._slots if s.state == "ready"]
        if ready:
            return min(ready, key=lambda s: s.use_seq)
        if allow_evict_in_use:
            in_use = [s for s in self._slots if s.state == "in_use"]
            if in_use:
                return min(in_use, key=lambda s: s.use_seq)
        return None

    def _schedule_locked(self, layer_idx: int, slot: _StreamSlot) -> None:
        assert self._executor is not None
        slot.state = "loading"
        slot.layer_idx = layer_idx
        slot.error = None
        self._seq_counter += 1
        slot.use_seq = self._seq_counter
        fut = self._executor.submit(self._read_layer_into_slot, slot, layer_idx)
        slot.future = fut
        fut.add_done_callback(lambda f, s=slot, li=layer_idx: self._on_load_done(s, li, f))

    def _find_slot_locked(self, layer_idx: int) -> _StreamSlot | None:
        for slot in self._slots:
            if slot.layer_idx == layer_idx and slot.state in ("loading", "ready", "in_use"):
                return slot
        return None

    def _schedule_lookahead_locked(self, base_idx: int) -> None:
        if self.window <= 1 or self._closed or self._executor is None:
            return
        for offset in range(1, self.window):
            cand = base_idx + offset
            if cand >= len(self.files):
                break
            if self._find_slot_locked(cand) is not None:
                continue
            free_slot = next((s for s in self._slots if s.state == "free"), None)
            if free_slot is None:
                break
            self._schedule_locked(cand, free_slot)

    def prefetch(self, idx: int) -> None:
        resolved = self._resolve_index(idx)
        with self._lock:
            if self._closed or not self._slots:
                return
            if self._find_slot_locked(resolved) is not None:
                return
            free_slot = self._pick_slot_locked(allow_evict_in_use=False)
            if free_slot is not None:
                self._schedule_locked(resolved, free_slot)

    def get(self, idx: int) -> dict[str, mx.array]:
        resolved = self._resolve_index(idx)
        while True:
            evicting_slot: _StreamSlot | None = None
            with self._lock:
                if self._closed:
                    raise RuntimeError("StreamedLayerSource is closed")
                slot = self._find_slot_locked(resolved)
                if slot is None:
                    slot = self._pick_slot_locked(allow_evict_in_use=True)
                    if slot is None:
                        # All slots currently loading or evicting; wait for one to finish
                        self._lock.wait()
                        continue
                    if slot.state == "in_use":
                        slot.state = "evicting"
                        evicting_slot = slot
                    else:
                        self._schedule_locked(resolved, slot)
                if evicting_slot is None:
                    while slot.state == "loading" and slot.layer_idx == resolved:
                        self._lock.wait()
                    if slot.layer_idx != resolved:
                        continue
                    if slot.error is not None:
                        err = slot.error
                        slot.state = "free"
                        slot.layer_idx = None
                        raise err
                    slot.state = "in_use"
                    self._seq_counter += 1
                    slot.use_seq = self._seq_counter
                    self._schedule_lookahead_locked(resolved)
                    chosen_slot = slot
                    break
            if evicting_slot is not None:
                mx.synchronize()
                with self._lock:
                    evicting_slot.state = "free"
                    evicting_slot.layer_idx = None
                    self._lock.notify_all()

        out: dict[str, mx.array] = {}
        chunks = self._plans[resolved]
        for c_idx, (_rs, _rb, grp) in enumerate(chunks):
            slab = chosen_slot.slabs[c_idx]
            for key, st_dtype, shape, rel_start, rel_end in grp:
                out[key] = _tensor_view_from_slab(slab, rel_start, rel_end, st_dtype, shape)
        return out

    def release(self, idx: int) -> None:
        resolved = self._resolve_index(idx)
        # Ensure GPU kernels reading from this slot have finished before slot reuse
        mx.synchronize()
        with self._lock:
            if self._closed:
                return
            for slot in self._slots:
                if slot.layer_idx == resolved and slot.state == "in_use":
                    slot.state = "free"
                    slot.layer_idx = None
            if self.window > 1 and self._executor is not None:
                for offset in range(1, self.window + 1):
                    cand = resolved + offset
                    if cand >= len(self.files):
                        break
                    if self._find_slot_locked(cand) is not None:
                        continue
                    free_slot = next((s for s in self._slots if s.state == "free"), None)
                    if free_slot is None:
                        break
                    self._schedule_locked(cand, free_slot)
            self._lock.notify_all()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            futures = [s.future for s in self._slots if s.future is not None]
            self._lock.notify_all()
        for fut in futures:
            try:
                fut.result()
            except Exception:
                pass
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        if self.drop_cache_on_close:
            for f in self.files:
                drop_cache(f)
        self._slots.clear()


class MixedLayerSource(LayerSource):
    """Hybrid source: first ``n_resident`` layers kept resident, remainder streamed."""

    def __init__(
        self,
        files: Sequence[str | Path],
        n_resident: int,
        window: int = 2,
        *,
        drop_cache_on_close: bool = False,
    ) -> None:
        super().__init__(files)
        self.n_resident = max(0, min(int(n_resident), len(self.files)))
        self.window = max(1, int(window))
        self._resident = ResidentLayerSource(self.files[: self.n_resident])
        self._streamed = StreamedLayerSource(
            self.files[self.n_resident :],
            window=self.window,
            drop_cache_on_close=drop_cache_on_close,
        )

    def get(self, idx: int) -> dict[str, mx.array]:
        resolved = self._resolve_index(idx)
        if resolved < self.n_resident:
            if resolved == self.n_resident - 1 and len(self._streamed) > 0:
                self._streamed.prefetch(0)
            return self._resident.get(resolved)
        return self._streamed.get(resolved - self.n_resident)

    def release(self, idx: int) -> None:
        resolved = self._resolve_index(idx)
        if resolved >= self.n_resident:
            self._streamed.release(resolved - self.n_resident)

    def prefetch(self, idx: int) -> None:
        resolved = self._resolve_index(idx)
        if resolved >= self.n_resident:
            self._streamed.prefetch(resolved - self.n_resident)

    def close(self) -> None:
        self._resident.close()
        self._streamed.close()


def _discover_weight_map(src_dir: Path) -> dict[str, Path]:
    index_path = src_dir / "model.safetensors.index.json"
    if index_path.is_file():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return {k: src_dir / rel for k, rel in data["weight_map"].items()}
    shards = sorted(src_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No model.safetensors.index.json or *.safetensors in {src_dir}")
    wmap: dict[str, Path] = {}
    for sp in shards:
        hdr, _ = read_header(sp)
        for k in hdr:
            wmap[k] = sp
    return wmap


def _convert_nvfp4_bank_tensors(
    raw_bank: dict[str, mx.array],
    bank_prefix: str,
) -> dict[str, mx.array]:
    """Convert one Colnb83 NVFP4 bank (W_gate/W_up/W_down) to MLX aligned tensors."""
    w_mx = raw_bank["weight"]
    ws_mx = raw_bank["weight_scale"]
    s2_mx = raw_bank["weight_scale_2"]

    w_u8 = np.array(w_mx, copy=False).astype(np.uint8, copy=False)
    E, N, half_k = w_u8.shape
    K = half_k * 2
    if K % 16 != 0:
        raise ValueError(f"{bank_prefix}: K={K} must be divisible by 16 for NVFP4")

    swapped_u8 = np.ascontiguousarray((((w_u8 & 0x0F) << 4) | (w_u8 >> 4)).astype(np.uint8))
    w_u32 = mx.array(swapped_u8.view(np.uint32))

    ws_u8 = np.array(ws_mx, copy=False).astype(np.uint8, copy=False)
    scales_plain = unswizzle_block_scales_np(ws_u8, N, K // 16)
    scales_mx = mx.array(scales_plain, dtype=mx.uint8)

    s2_f32 = np.array(s2_mx, copy=False).astype(np.float32, copy=False).reshape(E)
    weight_scale_2_mx = mx.array(s2_f32, dtype=mx.float32)
    global_scale_mx = mx.array(s2_f32 * np.float32(_NVFP4_GLOBAL_SCALE_FACTOR), dtype=mx.float32)

    return {
        f"{bank_prefix}.weight": w_u32,
        f"{bank_prefix}.scales": scales_mx,
        f"{bank_prefix}.weight_scale_2": weight_scale_2_mx,
        f"{bank_prefix}.global_scale": global_scale_mx,
    }


def convert_colinb83_to_aligned_layers(
    src_dir: str | Path,
    out_dir: str | Path,
    layers: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Convert colinb83/MAGI-2-preview-NVFP4 shards to aligned adapters + layer_00..39.safetensors.

    Preserves BOTH ``mlp.moe_mlp.router.expert_bias`` and ``mlp.moe_mlp.router.expert_bias_ema``.
    """
    src = Path(src_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wmap = _discover_weight_map(src)
    layer_filter = set(int(i) for i in layers) if layers is not None else None

    adapter_keys: list[str] = []
    by_layer: dict[int, list[str]] = defaultdict(list)
    for k in sorted(wmap.keys()):
        if k.startswith("block.layers."):
            parts = k.split(".", 3)
            l_idx = int(parts[2])
            if layer_filter is None or l_idx in layer_filter:
                by_layer[l_idx].append(k)
        else:
            adapter_keys.append(k)

    def _read_keys(keys: list[str]) -> dict[str, mx.array]:
        by_shard: dict[Path, list[str]] = defaultdict(list)
        for k in keys:
            by_shard[wmap[k]].append(k)
        loaded: dict[str, mx.array] = {}
        for shard_path in sorted(by_shard):
            loaded.update(load_nocache(shard_path, keys=by_shard[shard_path]))
        return loaded

    written_files: list[str] = []
    adapters_written = False
    if adapter_keys:
        adapter_tensors = _read_keys(adapter_keys)
        adapters_path = out / "adapters.safetensors"
        write_aligned(
            adapters_path,
            adapter_tensors,
            metadata={"format": "magi2_mlx_aligned", "role": "adapters"},
        )
        written_files.append(str(adapters_path))
        adapters_written = True
        del adapter_tensors
        mx.clear_cache()
        gc.collect()

    layers_converted: list[int] = []
    for l_idx in sorted(by_layer):
        layer_keys = by_layer[l_idx]
        prefix = f"block.layers.{l_idx}."
        # Skip .comfy_quant metadata markers, retain all weights, scales, routers & both expert biases
        read_list = [k for k in layer_keys if not k.endswith(".comfy_quant")]
        raw = _read_keys(read_list)

        out_tensors: dict[str, mx.array] = {}
        nvfp4_banks: dict[str, dict[str, mx.array]] = defaultdict(dict)
        for full_key, val in raw.items():
            attr = full_key[len(prefix) :]
            if attr.startswith("mlp.moe_mlp.W_"):
                parts = attr.split(".")
                bank = parts[2]  # W_gate / W_up / W_down
                suffix = parts[3]  # weight / weight_scale / weight_scale_2
                nvfp4_banks[bank][suffix] = val
            else:
                out_tensors[attr] = val

        for bank in ("W_gate", "W_up", "W_down"):
            if bank not in nvfp4_banks:
                continue
            b_dict = nvfp4_banks[bank]
            for req in ("weight", "weight_scale", "weight_scale_2"):
                if req not in b_dict:
                    raise KeyError(
                        f"Layer {l_idx} bank {bank} missing {req} in {src}"
                    )
            out_tensors.update(_convert_nvfp4_bank_tensors(b_dict, f"mlp.moe_mlp.{bank}"))

        # Verify critical red-line: if MoE router keys exist, both bias & bias_ema must be preserved
        if "mlp.moe_mlp.gate" in out_tensors:
            if "mlp.moe_mlp.router.expert_bias" not in out_tensors:
                raise KeyError(f"Layer {l_idx} missing mlp.moe_mlp.router.expert_bias")
            if "mlp.moe_mlp.router.expert_bias_ema" not in out_tensors:
                raise KeyError(f"Layer {l_idx} missing mlp.moe_mlp.router.expert_bias_ema")

        layer_path = out / f"layer_{l_idx:02d}.safetensors"
        write_aligned(
            layer_path,
            out_tensors,
            metadata={"format": "magi2_mlx_aligned", "layer_idx": str(l_idx)},
        )
        written_files.append(str(layer_path))
        layers_converted.append(l_idx)
        del raw, out_tensors, nvfp4_banks
        mx.clear_cache()
        gc.collect()

    return {
        "src_dir": str(src),
        "out_dir": str(out),
        "adapters_written": adapters_written,
        "layers_converted": layers_converted,
        "files": written_files,
    }


__all__ = [
    "ALIGN",
    "PAGE",
    "_MAX_SLAB",
    "LayerSource",
    "MixedLayerSource",
    "ResidentLayerSource",
    "StreamedLayerSource",
    "convert_colinb83_to_aligned_layers",
    "drop_cache",
    "iter_nocache",
    "load_nocache",
    "read_header",
    "read_rows_nocache",
    "read_whole",
    "realign",
    "write_aligned",
]
