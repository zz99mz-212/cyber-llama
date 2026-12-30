# `tools/kv-capture` (R214)

Single owned source `kv_capture.cpp` with two build modes:

1. **Capture** (default): links a private `libllama.so` (current headers, ABI v7) and
   uses only the public llama C API:
   - loads a local GGUF with `n_gpu_layers=0`, CPU-only (`offload_kqv=false`,
     `op_offload=false`), `n_ctx=512`, `type_k/type_v=GGML_TYPE_F16`, threads=2,
   - tokenizes a fixed generic non-sensitive prompt, runs prefill + 4 greedy decode
     steps (only prompt sha256, token counts and generated-token sha256 are stored),
   - calls `llama_state_seq_get_size/get_data(ctx, seq_id=0)` and saves the raw blob
     to `<scratch>/capture/state_seq0.bin`,
   - parses the serialized KV-cache prefix (the `src/llama-kv-cache.cpp`
     `state_write`/`state_write_data` layout) into per-attention-slot float32 K/V
     matrices and writes a `KVEX0001` bundle `kv_extract.bin` plus `capture_meta.json`.
   Failures are typed `NODATA:<reason>` and written to `capture_meta.json` /
   `capture_status.txt`; raw model KV and raw prompt text are never put in receipts.

2. **Bench** (`-DR214_BENCH`): links standalone classical codec sources
   (`kv_quant_ladder`, `kv_error_compensation`, `kv_entropy_codec`,
   `kv_head_sharing`, `kv_quality_eval`) and benchmarks them plus no-compression,
   fp16, naive int8/int4 and `kv_quality_eval` baseline controls on captured
   token-row blocks and full per-layer K/V tensors. It reports actual wire bytes,
   compression ratio, relative Frobenius/MAE/cosine/max-abs, attention proxies
   (K self-key query proxy with top-k; V reference-key value-output proxy), and
   Pareto frontiers/rankings. If capture is unavailable, OBSERVED suites are empty
   with typed NODATA and the SYNTHETIC `kv_quality_eval` baseline still runs.

Run everything (bounded, private scratch `/tmp/opencode/r214`):

```bash
scripts/verify/run_kv_capture_bench.sh
```

CLI notes (R239 additive):
- `kv_capture` accepts `--model PATH`, `--out-dir DIR` (alias `--out DIR`),
  `--n-ctx N` (aliases `--context N`, `--ctx N`), `--n-decode N` (alias `--decode N`),
  `--threads N`. Defaults remain the LFM2.5-1.2B Q8_0 path, `/tmp/opencode/r214/capture`,
  `n_ctx=512`, `n_decode=4`, `threads=2`.
- `run_kv_capture_bench.sh` accepts repeatable `--model PATH`, `--models "P1;P2;..."`,
  `--model-list FILE`, `--context N`, `--timeout SEC`, `--out PATH`, `--scratch DIR`.
  With no model arguments it keeps the original single-model LFM2 behavior and receipt.
  With multiple models it runs them sequentially (one process at a time, CPU only) and
  seals a typed multi-model receipt with per-model OBSERVED/NODATA rows.
- R239 adds an `adapter_suite` to the bench: `kv_capture_adapter` KVCA per-layer-role lanes
  for ASTR (`spectral_tensor_kv`), SHARD (`shard_kv`), KVQL, outlier (`kv_outlier_codec`)
  and a raw lossless control, on decoded captured extracts with per-block metrics and
  K/V attention proxies. The existing flat and layer suites are unchanged.

The single-model script compiles both binaries into `/tmp/opencode/r214/bin`, runs one model at
a time with `CYBER_LLAMA_DEV_MODE=1` and `timeout 120`, seals the receipt to
`../cyber-harness/reports/receipts/cyber_llama_kv_compression_showdown.json`, and
verifies `payload_sha256` plus capture/extract blob hashes. Use
`--verify-receipt <file>` to re-verify an existing receipt (single or multi-model).
