# Granite Docling V2 500M — Quantized ONNX

Run document OCR locally on **Linux x86-64 CPU**. The bundle uses selective INT8 quantization for vision and Q8 quantization for text. It runs on ONNX Runtime 1.28.0 and uses three speculative drafts for decoding. It turns a rendered document image into DocLang with text, region coordinates, and reading order. Inference is offline.

[Python and C API usage](docling-ort/README.md)

## Quickstart

Requires Git LFS, Zig 0.17.1, and Python 3.11+ with pip. From the repository root:

```sh
git lfs install
git lfs pull                         # About 1.2 GiB, including the CPU runtime
(cd docling-ort && zig build -Doptimize=ReleaseSafe)
python -m pip install -e ./docling-ort
python -m docling_ort docling-ort/tests/fixtures/sample.png
```

Replace `sample.png` with your own PNG or JPEG. Render PDFs to images before passing them in. The engine processes one page at a time and defaults to four CPU threads (`--threads` to change it).

```python
from docling_ort import Pipeline

with Pipeline() as ocr:
    result = ocr.infer("page.png")
    print(result.text)
    print(result.eos)  # False if generation stopped at the token limit
```

The model is based on [IBM Granite Docling V2 500M](models/README.md). The quantized path does not guarantee token-for-token parity with FP32 PyTorch.

## CPU benchmark: 20 ParseBench pages

| Inference path | Completed | p50 | p75 | p95 | p99 | Accuracy proxy: DocLang agreement vs. PyTorch |
|---|---:|---:|---:|---:|---:|---|
| Hugging Face PyTorch, FP32 | 18/20 | 46.73 s | 112.32 s | 221.65 s | 287.96 s | Reference |
| ONNX (INT8 vision + Q8 text) | 17/20 | **12.20 s** | **15.80 s** | **22.48 s** | **25.94 s** | **99.56%** median similarity; 1/17 pages with identical token sequences |

Both ran on the same four CPU cores with a 2,048-token cap. Inference quantiles cover completed pages and exclude model load, rendering, and preprocessing. The quantized ONNX path was **3.48× faster** on the median paired page; p99 is close to the slowest observed run in this small sample. Agreement is measured on the 17 pages both engines completed, not against ParseBench ground truth.

See [comparison.md](comparison.md) for side-by-side images of the five pages where the outputs differed most, using higher-cap retries where available.

A full [ParseBench 2](https://github.com/run-llama/ParseBench#parsebench-2) run is underway; results are pending.
