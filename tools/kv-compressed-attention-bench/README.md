# `tools/kv-compressed-attention-bench` (R296)

Single owned source `kv_compressed_attention_bench.cpp`. It compares direct
compressed-domain attention/dot computation against an exact fp32 reference
and decompress-then-attend / dequant-then-dot controls on read-only R214
captured KV (OBSERVED KV with SYNTHETIC seeded queries) and explicitly
SYNTHETIC fixtures. All fixtures, hashes, shapes, aggregate metrics, op/byte
counters and typed statuses are emitted as deterministic JSON; raw KV/query
tensors and prompts are never serialized.

## Callable modules exercised

- `compressed_attention` (R267): deterministic low-rank SVD, tensor-train,
  rotated quantized blocks, KVQL wire adapter, direct attention, decompress-
  then-attend control, exact fp32 reference, deterministic bounds, layout and
  receipt SHA-256 verification, tamper rejection.
- `kv_compressed_dot` (R253): direct KVQL dot vs dequant-dot control and
  `kvdot1` receipt digest verification per row/query.
- `kv_quant_ladder`: KVQL wire encoding (rotated symmetric/asymmetric 8/4 bit).
- `kv_rot_entropy_codec` (KVRE): encode/decode-then-exact-attend control.
- `spectral_tensor_kv` (ASTR): compress/decompress-then-exact-attend control.

## What is measured

For each fixture (6 captured attention slots + 3 synthetic fixtures):

- Exact fp32 attention (`ca_attention_exact_reference`) baseline.
- Compressed-attention rows: low-rank, TT, rotated-quant 8b/4b symmetric and
  4b asymmetric, and KVQL wire 8b/4b symmetric/asymmetric via
  `kv_quant_ladder -> ca_parse_kvql_wire`. Each row reports direct attention
  (`ca_attention`) and decompress-then-attend control
  (`ca_attention_decompress_control`) on the same sealed factor layout:
  - logit L-infinity, softmax L1, output L2 and output max-abs errors vs
    exact fp32;
  - deterministic worst-case bounds and containment (with violations and
    looseness ratios), for direct and control;
  - direct-vs-control differences;
  - MAC ops, bytes touched (factor/dense/query/result/total), decompress ops,
    code unpack ops, exp ops, materialized KV values and materialization flags;
  - stored bytes / raw K+V bytes / compression ratio;
  - informational timings only (no timing thresholds or flaky gates);
  - deterministic repeat, layout seal, direct/control receipt verification,
    layout tamper rejection and result receipt tamper rejection.
- Codec decode-then-attend rows (KVRE 8b/4b and ASTR) with wire bytes,
  compression ratio, rel-Frobenius error, lossless/raw-fallback flags, codec
  wire tamper rejection, and typed `NODATA` where the codec API does not
  expose attention bounds or decompress ops.
- Direct dot rows (`kv_compressed_dot`): KVQL 8b/4b symmetric/asymmetric per
  row; direct dot vs exact fp32 dot vs `kv_dequant_dot_control`, bound
  containment, int MACs, code/meta/wire bytes, dequant values (direct vs
  control), block direct/fallback counts, deterministic repeat and verified
  `kvdot1` canonical receipt/digest.

## Typed absence / probes

- Missing capture file -> `NODATA:capture-missing-or-unreadable` (no
  fabricated OBSERVED-CAPTURED rows).
- Malformed capture / KVQL magic / checksum / truncation -> typed `RED:*` or
  `NODATA:truncated-wire` as documented by the owning module.
- Zero-norm ("no norm") query: kernel returns uniform softmax with OK status;
  norm-relative error views are typed `NODATA:zero-norm-query` (no division by
  zero).
- Non-finite query -> `RED:non-finite-input`; tampered unsealed layout ->
  `RED:seal-mismatch`.

## Fixtures and seeds

- Captured KV: read-only KVEX0001 bundle from R214
  `/tmp/opencode/r214/capture/kv_extract.bin` (LFM2.5-1.2B Q8_0, 6 attention
  slots x 22 cells x 8 KV heads x 64 dim). K/V are `OBSERVED:captured-kv`.
  Queries are 4 per slot, seeded `0x5232343051564531` (`R240QVE1`), synthetic
  vectors at positions `tokens-4..tokens-1`; provenance
  `SYNTHETIC:seeded-query`.
- Synthetic fixtures (R240 `make_synthetic_attention_input`): clustered, low-rank
  and outlier, 1 layer x 2 heads x 24 tokens x 8 dim, 4 queries, seeds
  `0x5232343053564e31..33`. Label `SYNTHETIC`.
- Block size policy for KVQL/KVRE/rotated quant: largest power of two <= 32
  dividing `dim` (64 -> 32, 8 -> 8). Low-rank rank `min(8, min(tokens, dim))`
  (rank 8 on synthetic dim 8 is full-rank and exposes memory overhead).
  TT `d1` is a divisor of tokens near sqrt(tokens), with bounded ranks.

## Run

```bash
scripts/verify/run_kv_compressed_attention_bench.sh
scripts/verify/run_kv_compressed_attention_bench.sh --verify-receipt \
  ../cyber-harness/reports/receipts/cyber_llama_kv_compressed_attention_bench.json
```

The script compiles privately into `/tmp/opencode/r296/bin` with
`g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude`, runs bounded timeouts,
seals `payload_sha256` over sorted canonical JSON, verifies canonical receipt
digests and tamper rejection, and writes
`../cyber-harness/reports/receipts/cyber_llama_kv_compressed_attention_bench.json`.
No commits, no shared build directory.

## Honest limits

- Direct compressed-domain execution does not improve accuracy over
  decompress-then-attend: both approximate the exact fp32 reference on the
  same compressed factors; direct only avoids materializing dense K/V.
- Deterministic worst-case bounds are contained but can be very loose; check
  the `*_looseness_max` fields in the receipt.
- Full-rank / tiny-block storage can expand (e.g., low-rank rank=8 on dim=8,
  or per-row KVQL wire headers on 24x8 blocks).
- Captured queries are synthetic because the public state API does not expose
  Q; no live-model quality/perplexity claim is made.
- KVRE/ASTR rows are decode-then-attend controls; their APIs do not expose
  compressed-domain attention factors.
- Timing is informational only; no threshold or speedup claim is made.
- Classical CPU numerics only; no quantum/GPU claim.
