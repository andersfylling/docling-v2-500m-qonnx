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

Replace the sample path with your own PNG or JPEG. Render PDFs to images before passing them in. The engine processes one page at a time and defaults to four CPU threads (`--threads` to change it).

```python
from docling_ort import Pipeline

with Pipeline() as ocr:
    result = ocr.infer("docling-ort/tests/fixtures/sample.png")
    print(result.text)
    print(result.eos)  # False if generation stopped at the token limit
```

The model is based on [IBM Granite Docling V2 500M](models/README.md). The quantized path does not guarantee token-for-token parity with FP32 PyTorch.

## ParseBench 2: extraction quality and CPU runtime

Both backends were evaluated on the same **4,317 cases** using the [official ParseBench 2 scorer](https://github.com/run-llama/ParseBench/tree/c9106aa76ddde61fe5ff436cf03850f8172366ea#parsebench-2) and [pinned dataset](https://huggingface.co/datasets/llamaindex/ParseBench-2/tree/1eb046be709727ed0bbd6f8e0f343049123aec60).

| Metric | Quantized ONNX | Original PyTorch BF16 | Δ (ONNX − BF16) |
|---|---:|---:|---:|
| **Overall** | **62.15%** | **62.39%** | **−0.24 pp** |
| Text | 69.72% | 70.05% | −0.33 pp |
| Formatting | 77.87% | 77.86% | 0.00 pp |
| Tables | 67.07% | 67.59% | −0.52 pp |
| ↳ Dense tables (subset) | 47.65% | 48.77% | −1.11 pp |
| Charts | 0.99% | 1.30% | −0.30 pp |
| Layout | 78.23% | 78.65% | −0.42 pp |
| Forms | 79.02% | 78.92% | +0.11 pp |

### Per-file ONNX inference time

> [!INFO]
> Hardware: Intel Core Ultra 7 165H using 6 P cores
>
> pages rendered at 144 dpi

| ONNX timing | Files timed | p50 | p75 | p95 | p99 |
|---|---:|---:|---:|---:|---:|
| Final output per file | 4,284 | 11.37 s | 15.82 s | 38.18 s | 83.42 s |

### Compare the two models on CPU for 20 ParseBench pages

| Inference path | Completed | p50 | p75 | p95 | p99 |
|---|---:|---:|---:|---:|---:|
| Hugging Face PyTorch, FP32 | 18/20 | 46.73 s | 112.32 s | 221.65 s | 287.96 s |
| ONNX (INT8 vision + Q8 text) | 17/20 | **12.20 s** | **15.80 s** | **22.48 s** | **25.94 s** |

Both ran on the same four CPU cores with a 2,048-token cap. Inference quantiles cover completed pages and exclude model load, rendering, and preprocessing. The quantized ONNX path was **3.48× faster** on the median paired page; p99 is close to the slowest observed run in this small sample.

See [comparison.md](comparison.md) for side-by-side images of the five pages where the outputs differed most.
