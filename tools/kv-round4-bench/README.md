# kv-round4-bench (R342)

Unified round-4 benchmark of the completed KV codecs on read-only captured KV
(`KVEX0001`) plus one explicit SYNTHETIC fixture. It measures what the codecs
actually emit and reconstruct, end to end:

- wire bytes actually produced (headers, metadata, embedded codebooks included)
- compression ratio = raw f32 bytes / wire bytes
- relative Frobenius error, MAE, max abs error of the decoded result
- informational encode/decode time (`steady_clock`; no threshold is used)
- determinism: the encode is repeated and the wire must be bit-identical
- a SHA-256 of every wire (the wire itself is never serialized)

No raw KV tensor, query or prompt text is written to the output; only hashes,
shapes and aggregate metrics.

## Codec registry

| id | family | config |
|---|---|---|
| `kvql_8b` | kv_quant_ladder | 32-float blocks, 8-bit symmetric, Hadamard rotation |
| `kvql_4b` | kv_quant_ladder | 32-float blocks, 4-bit symmetric, Hadamard rotation |
| `kvre_8b` | kv_rot_entropy_codec | 32-float blocks, fixed 8-bit, entropy + outlier allowed |
| `kvre_adaptive` | kv_rot_entropy_codec | 32-float blocks, adaptive 2..8-bit, target rel 0.02 |
| `kvmp_default` | kv_mixed_precision_codec | 64-float tiles, max rel 0.02, allocator 0 |
| `kvmp_opt` | kv_mixed_precision_codec | same, allocator 1 (byte-saving downgrade refinement) |
| `rvq_2s_4b` | kv_rvq_codec | sub-dim 8, 8 subquantizers, 2 stages, 4-bit |
| `astr_r16` | spectral_tensor_kv | max rank 16, max rel 0.05, lossless fallback |
| `shard_r8` | shard_kv | rank 8 base, 32-float groups, 4 residual bits, max rel 0.05 |
| `lloyd_8b_shared` | kv_lloyd_max_codec | 256 levels, shared codebook, Gaussian init |
| `sptk_e8_4b` | sptk_codec | Hadamard2D + E8, base rank 2, 4 avg bits, max rel 0.05 |
| `kvch_hybrid` | kv_calibrated_hybrid | transform dim <= 64, bounded inner KVMP/KVRE grid, budget 0.02 |

A codec that fails to compile or violates its API contract is skipped with a
typed `NODATA:<reason>` row; rows are never fabricated.

## Suites

- `flat-token-row`: one captured token row (1 x cols), tokens first/mid/last.
- `layer-matrix`: a full captured attention layer-role matrix (cells x cols).
- `pooled-matrix`: all slots of one role stacked (primary capture only).
- `synthetic`: a seeded 8 x 64 mixture (heavy channels + low-rank trend),
  labelled `SYNTHETIC`; a proof obligation, not a model-quality claim.
- extra captures: `--extra-capture PATH` adds flat/layer suites named
  `<suite>@<capture-id>`, bounded to `--max-extra-slots` slots. A capture whose
  SHA-256 equals the primary's is typed `NODATA:duplicate-of-primary-capture`.

Labels: captured KV is `OBSERVED-CAPTURED`; the seeded fixture is `SYNTHETIC`.
Missing data is `NODATA:<reason>`, rejected data is `RED:<reason>`.

## Pareto views

Per suite, each codec's aggregate point is
(`total_wire_bytes` / `total_raw_bytes`, mean relative Frobenius error). Codec A
dominates B iff A has ratio >= B and error <= B with at least one strict
inequality. The frontier is the non-dominated set. Each row lists what it
dominates and what dominates it.

## Matched-error bands

For each suite and error ceiling (0.005, 0.01, 0.02, 0.05, 0.1 mean relative
Frobenius), `matched_error_bands` lists every codec under the ceiling sorted by
compression ratio (descending). This is the "matched error/bytes" view: at the
same error budget, who keeps the most bytes.

## Build and run

The supported entry point is `scripts/verify/run_kv_round4_bench.sh`; it
compiles privately (single `g++` job, never the shared build), runs, seals the
receipt over sorted canonical JSON (`payload_sha256`), verifies it, and
demonstrates tamper rejection. `--verify-receipt PATH` re-checks an existing
receipt without building.

Classical CPU numerics only. No quantum algorithm or speedup, no GPU, no
production-performance claim.
