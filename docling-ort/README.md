# docling-ort

Zig inference engine and Python wrapper for the [Quantized ONNX model bundle](../models/README.md). Start with the [quickstart](../README.md) to fetch the models and compile the native shared library.

## Python

Use `python -m docling_ort IMAGE` to print DocLang, or reuse a pipeline across pages:

```python
from docling_ort import GenerationLimitError, Pipeline

with Pipeline(intra_threads=4, cap=1024) as ocr:
    result = ocr.infer("page.png")
    print(result.text, result.token_ids, result.eos)
    # ocr.run("page.png") returns only text and raises GenerationLimitError
    # when the model reaches the cap without emitting EOS.
```

`infer()` returns the generated prefix even at the cap; decoded text preserves special tokens. The quantized ONNX export requires `prompt_tokens + cap + 3 <= 4096`. Only coarse single-page inference is supported. Close all live engines before changing the global MTP thread count.

| Optional override | Environment variable | Default in an editable install |
|---|---|---|
| `models_dir=` | `DOCLING_ORT_MODELS` | `models/` in this checkout, including `processor/` |
| `ort_lib=` | `DOCLING_ORT_RUNTIME` | Bundled ONNX Runtime 1.28.0 on Linux x86-64 |
| `native_lib=` | `DOCLING_ORT_LIBRARY` | `docling-ort/zig-out/lib/libdocling_ort.so` |

Set all three paths if using a non-editable install or a different build layout. If a model file is still an LFS pointer, run `git lfs pull` at the repository root.

## Native CLI and C API

The Zig CLI accepts an already prepared binary `.page` input. From the repository root:

```sh
./docling-ort/zig-out/bin/docling-ort \
  runtime/linux-x64/libonnxruntime.so.1.28.0 models /path/to/input.page /tmp/page
```

Append optional `[INTRA [CAP]]` arguments to override the defaults. It writes `/tmp/page.ids` and exits `0` on EOS, `2` on reaching the cap, or `1` on error. See [`include/docling_ort.h`](include/docling_ort.h) for the C ABI. The baseline FP32 entry points require separate model files that are not shipped here.

## Tests

```sh
python -m pip install -e './docling-ort[test]'
python -m pytest docling-ort/tests
```

The smoke test runs the included synthetic page through the quantized ONNX model and checks the exact output IDs. It does not use benchmark data.
