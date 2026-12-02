"""ctypes bindings for the Zig shared library; no Python ONNX Runtime needed."""

import ctypes as ct
import os
from pathlib import Path
from threading import Lock
from typing import Literal
import weakref

PathArg = str | os.PathLike[str]
Backend = Literal["mtp_q8", "fp32"]


class NativeError(RuntimeError):
    """The native library failed to load, open an engine, or run a page."""


def _path_bytes(path: PathArg, *, absolute: bool = False) -> bytes:
    result = os.fsencode(os.path.abspath(path) if absolute else path)
    if b"\0" in result:
        raise ValueError("paths must not contain NUL bytes")
    return result


def _native_path(path: PathArg | None) -> PathArg:
    if path is not None:
        return path
    if value := os.environ.get("DOCLING_ORT_LIBRARY"):
        return value
    return Path(__file__).resolve().parents[2] / "zig-out/lib/libdocling_ort.so"


def _load(path: PathArg | None) -> ct.CDLL:
    path = _native_path(path)
    try:
        lib = ct.CDLL(_path_bytes(path, absolute=True))
        lib.docling_ort_open.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int, ct.c_int, ct.c_int]
        lib.docling_ort_open.restype = ct.c_int
        lib.docling_ort_open_mtp_q8.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int, ct.c_int]
        lib.docling_ort_open_mtp_q8.restype = ct.c_int
        lib.docling_ort_run_page.argtypes = [ct.c_int, ct.c_char_p, ct.c_char_p]
        lib.docling_ort_run_page.restype = ct.c_int
        lib.docling_ort_close.argtypes = [ct.c_int]
        lib.docling_ort_close.restype = None
        lib.docling_ort_last_error.argtypes = []
        lib.docling_ort_last_error.restype = ct.c_char_p
    except (OSError, AttributeError) as exc:
        raise NativeError(f"could not load docling-ort at {path}: {exc}") from exc
    return lib


class NativeEngine:
    """Owns loaded model sessions; use as a context manager to release them.

    For backend="mtp_q8", the second path is the models root, not the FP32
    artifact directory (the legacy default).
    """

    def __init__(
        self,
        ort_lib: PathArg,
        artifacts_dir: PathArg,
        *,
        native_lib: PathArg | None = None,
        backend: Backend = "fp32",
        intra_threads: int | None = None,
        chunk: int | None = None,
        cap: int = 1024,
    ):
        if backend not in ("mtp_q8", "fp32"):
            raise ValueError(f"unknown backend: {backend}")
        optimized = backend == "mtp_q8"
        if intra_threads is None:
            intra_threads = 4 if optimized else 8
        if chunk is None:
            chunk = 1 if optimized else 4
        for name, value, low, high in (
            ("intra_threads", intra_threads, 0, 128),
            ("chunk", chunk, 1, 1 if optimized else 64),
            ("cap", cap, 1, 4093 if optimized else 32768),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in [{low}, {high}] for {backend}")
        self._lock = Lock()
        self._lib = _load(native_lib)
        lib = _path_bytes(ort_lib, absolute=True)
        directory = _path_bytes(artifacts_dir, absolute=True)
        if optimized:
            self._handle = self._lib.docling_ort_open_mtp_q8(lib, directory, intra_threads, cap)
        else:
            self._handle = self._lib.docling_ort_open(lib, directory, intra_threads, chunk, cap)
        if self._handle <= 0:
            raise self._error(f"open {backend} engine ({ort_lib}, {artifacts_dir})")
        # Capture the library itself, not only the function pointer, so it
        # remains loaded until the handle is closed.
        self._finalize = weakref.finalize(self, _close, self._lib, self._handle)
        self._finalize.atexit = False

    def _error(self, operation: str) -> NativeError:
        detail = self._lib.docling_ort_last_error().decode("ascii") or "unknown native error"
        return NativeError(f"could not {operation}: {detail}")

    def run_page(self, page: PathArg, out_ids: PathArg) -> int:
        """Write token IDs to out_ids and return their count, even at the cap."""
        with self._lock:
            if not self._finalize.alive:
                raise NativeError("engine is closed")
            count = self._lib.docling_ort_run_page(self._handle, _path_bytes(page), _path_bytes(out_ids))
            if count < 0:
                raise self._error(f"run page {page}")
            return count

    def close(self) -> None:
        with self._lock:
            self._finalize()

    def __enter__(self) -> "NativeEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _close(lib: ct.CDLL, handle: int) -> None:
    lib.docling_ort_close(handle)
