#ifndef DOCLING_ORT_H
#define DOCLING_ORT_H

#ifdef __cplusplus
extern "C" {
#endif

/* Loads the baseline FP32 sessions. Returns a positive handle or -1.
 * intra_threads: 0..128 (0 = ORT default), chunk: 1..64, cap: 1..32768. */
int docling_ort_open(const char *lib_path, const char *artifacts_dir,
                     int intra_threads, int chunk, int cap);

/* Loads the quantized ONNX sessions: INT8 vision and Q8 text with three MTP drafts.
 * models_dir contains vis_dyn_int8_clean/ and mtp_q8/. Vision chunk is 1.
 * Returns a positive handle or -1. The exported graphs require
 * prompt tokens + cap + 3 <= 4096. Close all live engines before changing
 * pool mode (FP32/MTP) or the MTP intra-op thread count. */
int docling_ort_open_mtp_q8(const char *lib_path, const char *models_dir,
                            int intra_threads, int cap);

/* Overwrites out_ids_path with decimal IDs and a trailing newline. Returns
 * the number of IDs written (including EOS if reached), or -1 on error.
 * Calls on this library are serialized. The input/output paths must differ. */
int docling_ort_run_page(int handle, const char *page_path, const char *out_ids_path);

/* Releases the model sessions. Closing an unknown or closed handle is a no-op. */
void docling_ort_close(int handle);

/* After a -1 return, a diagnostic name for the most recent error on this thread.
 * ONNX Runtime also writes its detailed error messages to stderr. */
const char *docling_ort_last_error(void);

#ifdef __cplusplus
}
#endif
#endif
