# Granite Docling V2 500M — Quantized ONNX model bundle

These ONNX exports are derived from [IBM Granite Docling V2 500M, revision `b2c4996`](https://huggingface.co/ibm-granite/granite-docling-v2-500m/tree/b2c4996c32b9f2279bd4fd04f74804324792e016) (Apache 2.0):

- `vis_dyn_int8_clean/vision.onnx`: selective-INT8 vision. Processes one image tile per call.
- `mtp_q8/base.onnx` and `base.weights`: unified Q8 text prefill, decode, and draft verification.
- `mtp_q8/mtp0.onnx`–`mtp2.onnx` and `draft_lm_32768.onnx`: three draft layers and a shared draft head.
- `mtp_q8/embed.f32`: standalone FP32 token embedding table, not the full FP32 model.
- `processor/`: preprocessing and tokenizer settings from the pinned checkpoint.

Keep `base.weights` next to `base.onnx`. The quantized ONNX runner does not need the baseline FP32 exports.
