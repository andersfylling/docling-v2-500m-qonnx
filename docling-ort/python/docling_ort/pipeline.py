"""Image-to-DocLang inference using local processor and ONNX artifacts."""

from dataclasses import dataclass
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from .native import Backend, NativeEngine, NativeError, PathArg
from .prepare import load_processor, prepare_page

EOS_TOKEN = 100257
CHECKOUT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Result:
    text: str
    token_ids: tuple[int, ...]

    @property
    def eos(self) -> bool:
        return bool(self.token_ids) and self.token_ids[-1] == EOS_TOKEN


class GenerationLimitError(RuntimeError):
    def __init__(self, result: Result):
        self.result = result
        super().__init__(f"generation reached the cap after {len(result.token_ids)} tokens without EOS")


class Pipeline:
    """Reuse the processor, tokenizer and native sessions across pages."""

    def __init__(
        self,
        *,
        ort_lib: PathArg | None = None,
        artifacts_dir: PathArg | None = None,
        models_dir: PathArg | None = None,
        native_lib: PathArg | None = None,
        backend: Backend = "mtp_q8",
        intra_threads: int | None = None,
        chunk: int | None = None,
        cap: int = 1024,
    ):
        if backend not in ("mtp_q8", "fp32"):
            raise ValueError(f"unknown backend: {backend}")
        if backend == "fp32" and models_dir is not None:
            raise ValueError("models_dir is only used by the mtp_q8 backend")
        if ort_lib is None:
            ort_lib = os.environ.get("DOCLING_ORT_RUNTIME") or _bundled_runtime()
            if not ort_lib:
                raise ValueError("specify ort_lib or set DOCLING_ORT_RUNTIME to libonnxruntime.so.1.28.0")
        if artifacts_dir is None:
            artifacts_dir = os.environ.get("DOCLING_ORT_ARTIFACTS")
        if backend == "mtp_q8":
            if models_dir is None:
                models_dir = os.environ.get("DOCLING_ORT_MODELS") or CHECKOUT_ROOT / "models"
            model_root = Path(models_dir).resolve()
        else:
            model_root = Path(artifacts_dir or "artifacts").resolve()
        processor_dir = Path(artifacts_dir).resolve() / "processor" if artifacts_dir is not None else model_root / "processor"
        self._processor = load_processor(processor_dir)
        self._tokenizer = Tokenizer.from_file(str(processor_dir / "tokenizer.json"))
        self._native = NativeEngine(
            ort_lib, model_root, native_lib=native_lib, backend=backend,
            intra_threads=intra_threads, chunk=chunk, cap=cap,
        )

    def infer(self, image: PathArg) -> Result:
        """Return decoded text and IDs; inspect eos to detect cap truncation."""
        with TemporaryDirectory(prefix="docling-ort-") as tmp:
            page = Path(tmp) / "input.page"
            output = Path(tmp) / "output.ids"
            prepare_page(image, page, self._processor)
            count = self._native.run_page(page, output)
            ids = tuple(map(int, output.read_text(encoding="ascii").split()))
        if count != len(ids) or not ids:
            raise NativeError("native token count does not match the output file")
        return Result(self._tokenizer.decode(ids, skip_special_tokens=False), ids)

    def run(self, image: PathArg) -> str:
        """Return DocLang text, raising GenerationLimitError if EOS is missing."""
        result = self.infer(image)
        if not result.eos:
            raise GenerationLimitError(result)
        return result.text

    def close(self) -> None:
        self._native.close()

    def __enter__(self) -> "Pipeline":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _bundled_runtime() -> Path | None:
    if sys.platform == "linux" and platform.machine() == "x86_64":
        path = CHECKOUT_ROOT / "runtime/linux-x64/libonnxruntime.so.1.28.0"
        if path.is_file():
            return path
    return None


def run(image: PathArg, **options) -> str:
    """Run a single image; options are the keyword arguments to Pipeline."""
    with Pipeline(**options) as pipeline:
        return pipeline.run(image)


def infer(image: PathArg, **options) -> Result:
    """Run a single image and return both DocLang text and the generated IDs."""
    with Pipeline(**options) as pipeline:
        return pipeline.infer(image)
