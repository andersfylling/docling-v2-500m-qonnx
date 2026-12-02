import os
from pathlib import Path
import struct
import subprocess

import pytest

from docling_ort import GenerationLimitError, NativeError, Pipeline, Result, infer
from docling_ort.native import NativeEngine
from docling_ort.prepare import load_processor, prepare_page

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
MODELS = Path(os.environ.get("DOCLING_ORT_MODELS", ROOT / "models"))
MTP_FILES = [MODELS / "vis_dyn_int8_clean/vision.onnx"] + [
    MODELS / "mtp_q8" / name for name in (
        "base.onnx", "base.weights", "embed.f32", "mtp0.onnx", "mtp1.onnx", "mtp2.onnx", "draft_lm_32768.onnx",
    )
]
LIBRARY = Path(os.environ.get("DOCLING_ORT_LIBRARY", PROJECT / "zig-out/lib/libdocling_ort.so"))
CLI = PROJECT / "zig-out/bin/docling-ort"
IMAGE = FIXTURES / "sample.png"
IDS = FIXTURES / "sample.ids"
IMAGE_TOKEN = 100337
TILE_BYTES = 3 * 512 * 512 * 4


def require_files(*paths):
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        pytest.skip(f"missing local fixtures or build outputs: {', '.join(missing)}")


@pytest.fixture
def ort():
    path = Path(os.environ.get("DOCLING_ORT_RUNTIME", ROOT / "runtime/linux-x64/libonnxruntime.so.1.28.0"))
    require_files(path)
    return path


@pytest.mark.integration
def test_default_image_matches_reference(ort, monkeypatch, tmp_path):
    require_files(LIBRARY, IMAGE, IDS, MODELS / "processor/tokenizer.json", *MTP_FILES)
    monkeypatch.chdir(tmp_path)
    result = infer(IMAGE, ort_lib=ort, native_lib=LIBRARY)
    assert result.eos
    assert result.token_ids == tuple(map(int, IDS.read_text().split()))
    assert all(word in result.text for word in ("ALPHA", "BRAVO"))


@pytest.mark.integration
def test_mtp_shared_thread_pool_and_cap(ort, tmp_path):
    require_files(LIBRARY, IMAGE, IDS, MODELS / "processor/tokenizer.json", *MTP_FILES)
    page = tmp_path / "sample.page"
    prepare_page(IMAGE, page, load_processor(MODELS / "processor"))
    output = tmp_path / "sample.ids"
    with NativeEngine(ort, MODELS, native_lib=LIBRARY, backend="mtp_q8", cap=3) as engine:
        with pytest.raises(NativeError, match="IncompatibleOrtThreadPool"):
            NativeEngine(ort, MODELS, native_lib=LIBRARY, backend="mtp_q8", intra_threads=1)
        assert engine.run_page(page, output) == 3
        assert output.read_bytes() == b" ".join(IDS.read_bytes().split()[:3]) + b"\n"


@pytest.mark.parametrize(
    ("header", "ids", "pixel_size", "error"),
    [
        (b"\x01", (), 0, "ShortPage"),
        (struct.pack("<II", 63, 1), (), 0, "InvalidPageDimensions"),
        (struct.pack("<II", 64, 1), (IMAGE_TOKEN,) * 63 + (133800,), 0, "TokenOutOfVocabulary"),
        (struct.pack("<II", 65, 1), (IMAGE_TOKEN, 0) + (IMAGE_TOKEN,) * 63, 0, "InvalidImagePlaceholders"),
        (struct.pack("<II", 128, 2), (IMAGE_TOKEN,) * 128, 0, "InvalidImagePlaceholders"),
        (struct.pack("<II", 64, 1), (IMAGE_TOKEN,) * 64, TILE_BYTES - 1, "ShortPage"),
        (struct.pack("<II", 64, 1), (IMAGE_TOKEN,) * 64, TILE_BYTES + 1, "TrailingPageData"),
    ],
)
def test_cli_rejects_malformed_page(tmp_path, header, ids, pixel_size, error):
    require_files(CLI)
    page = tmp_path / "malformed.page"
    with page.open("wb") as stream:
        stream.write(header)
        stream.write(struct.pack(f"<{len(ids)}q", *ids))
        stream.truncate(stream.tell() + pixel_size)
    # Page validation must complete before attempting to load any models.
    output = tmp_path / "output"
    process = subprocess.run(
        [CLI, "not-an-ort-library", "not-a-model-dir", page, output, "1", "1024"],
        capture_output=True, text=True, timeout=15,
    )
    assert process.returncode == 1
    assert f"docling-ort: {error}\n" in process.stderr
    assert not output.with_suffix(".ids").exists()


def test_mtp_rejects_prompt_past_rope_limit_before_loading(tmp_path):
    require_files(CLI)
    page = tmp_path / "long.page"
    page.write_bytes(struct.pack("<II", 3070, 1))  # 3070 + default cap 1024 + 3 > 4096
    output = tmp_path / "output"
    process = subprocess.run(
        [CLI, "not-an-ort-library", "not-a-model-dir", page, output],
        capture_output=True, text=True, timeout=15,
    )
    assert process.returncode == 1
    assert "docling-ort: InvalidPageDimensions\n" in process.stderr
    assert not output.with_suffix(".ids").exists()


def test_native_reports_loader_error(tmp_path):
    require_files(LIBRARY)
    with pytest.raises(NativeError, match="OrtLibraryNotFound"):
        NativeEngine(tmp_path / "missing.so", tmp_path, native_lib=LIBRARY)


def test_native_rejects_ctypes_integer_overflow_before_loading(tmp_path):
    with pytest.raises(ValueError, match="cap must be an integer"):
        NativeEngine("unused.so", tmp_path, cap=2**32 + 1)


def test_text_only_api_rejects_truncated_output(monkeypatch):
    result = Result("partial", (1,))
    monkeypatch.setattr(Pipeline, "infer", lambda self, image: result)
    with pytest.raises(GenerationLimitError) as exc:
        Pipeline.__new__(Pipeline).run("unused.png")
    assert exc.value.result is result
