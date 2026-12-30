# `tools/kv-attention-bench` (R279, extended R286 round 2)

Single owned source `kv_attention_bench.cpp`. It adapts completed KV codecs to
the R240 full attention-output evaluator (`cyber_llama::kvae`) and emits a raw
deterministic JSON summary (no raw KV tensors, queries, or prompts). R286 adds
round-2 adapters additively; every R279 codec and config is unchanged, so
round-2 rows are directly comparable with the sealed R279 baseline.

## What is measured

For every fixture the R240 evaluator runs exact causal attention on a seeded
query set and reports, per codec row:

- `softmax_kl`, `softmax_tv`, `softmax_js`, `topk_overlap`, `topk_retention`,
  `entropy_shift`
- `output_relative_error`, `output_cosine` (V-weighted attention output)
- `logits_relative_error`, `logits_cosine` (deterministic downstream proxy)
- `key_relative_frobenius`, `value_relative_frobenius`
- `raw_bytes`, `encoded_bytes`, `compression_ratio`
- Pareto frontier / dominance / ranking (output-error, KL, TV views)

K and V are encoded independently per attention block; `encoded_bytes` is the
sum of both wire sizes. Codecs that embed a model/dictionary (dictionary,
autoencoder) or search a stack count those bytes in the wire. Codecs that fall
back to lossless raw are reported honestly with the resulting ratio.

## Codecs

Built-in R240 controls (9): `identity_fp32` (lossless control), `fp16`,
`naive_int8`, `naive_int4`, `rotate_int8`, `rotate_int4`, `v_only_int8`,
`k_only_int8`, `kvql_sign1_int8`.

R279 adapters (15): `kvql_8b_rot`, `kvql_4b_rot` (`kv_quant_ladder`);
`kvrot_8b`, `kvrot_4b` (`kv_rot_entropy_codec`); `kvec_8b`, `kvec_4b`
(`kv_error_compensation`); `astr_rank8_e05` (`spectral_tensor_kv`);
`shard_r8_2b` (`shard_kv`); `kvlattice_e8_4b` (`kv_lattice_codec`);
`pq_4b_r1` (`kv_pq_codec`); `dict_atoms8` (`kv_dictionary_codec`, trained per
block, dictionary embedded); `tt_rank8` (`kv_tensor_train_codec`);
`ae_linear_latent` (`kv_autoencoder`, linear, trained per block, model
embedded); `outlier_k4` (`kv_outlier_codec`); `kvstack_e05`
(`kv_compression_stack`, bounded search `max_candidates=64`).

R286 round-2 adapters (8), same fixtures/seeds/normalization:

- `kvmp_8b_e005`, `kvmp_4b_e05` (`kv_mixed_precision_codec`): 64-element flat
  tiles, FWHT, Rice, raw tiles/fallback. `8b` = full `{2,3,4,5,6,8,raw32}`
  ladder with `max_rel_error=0.005`; `4b` = `{2,3,4,raw32}` ladder with
  `max_rel_error=0.05`.
- `fp8_e4m3_32`, `fp8_e5m2_32`, `fp8_e4m3_adapt` (`kv_fp8_codec`): microscaled
  block FP8, flat rows, FWHT, adaptive scale, nearest-even, clamp overflow.
  Fixed block 32 for E4M3/E5M2; `adapt` searches `{16,32,64,128}` under
  `max_rel_error=0.03`.
- `sptk_e8_4b` (`sptk_codec`): E8 lattice residual, `avg_bits=4`, group 32,
  base rank 2, H2D preconditioner, bounded search, error feedback, entropy RLE,
  `max_rel_error=0.05`, lossless fallback. Its preconditioner is defined only
  for power-of-two rows and cols, so the 22-token captured slots and 24-token
  synthetic fixtures take the exact raw fallback (ratio < 1, zero attention
  error); this is recorded honestly and no compressed SPTK row is claimed.
- `lloyd_4b_shared`, `lloyd_8b_shared` (`kv_lloyd_max_codec`): 16/256-level
  nonuniform scalar codebooks, shared scope, FWHT per row, Gaussian init,
  16 iterations, exact row fallback, unconstrained error budget. The codebook
  is carried per wire, so tiny 24x8 blocks can have ratio < 1.

## Fixtures and seeds

- Captured KV: read-only KVEX0001 bundle from R214
  `/tmp/opencode/r214/capture/kv_extract.bin` (LFM2.5-1.2B Q8_0, 6 attention
  slots x 22 cells x 8 KV heads x 64 dim). Label: `OBSERVED-CAPTURED`.
  Queries: 4 per slot, seeded `0x5232343051564531` (`R240QVE1`), positions
  `tokens-4..tokens-1` (18..21). Query provenance `SYNTHETIC:seeded-query`.
- Synthetic fixtures (R240 `make_synthetic_attention_input`): label
  `SYNTHETIC`, shape 1 layer x 2 heads x 24 tokens x 8 dim, 4 queries.
  Seeds: clustered `0x5232343053564e31`, low-rank `0x5232343053564e32`,
  outlier `0x5232343053564e33`.

Missing capture or codec failures surface as typed `NODATA:<reason>` rows;
integrity failures are `RED:<reason>`. No raw KV or query tensors are written.

## Run

```bash
# round 2 (R286): same fixtures, adds the four new codec families
scripts/verify/run_kv_attention_bench_round2.sh
# verify an existing sealed receipt:
scripts/verify/run_kv_attention_bench_round2.sh --verify-receipt \
  ../cyber-harness/reports/receipts/cyber_llama_kv_attention_bench_round2.json

# R279 baseline (sealed receipt stays untouched):
scripts/verify/run_kv_attention_bench.sh
```

Both scripts compile privately (round 2 into `/tmp/opencode/r286/bin`) with
`g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude`, run bounded timeouts,
seal the summary receipt with `payload_sha256`, verify hashes/tamper, and write
into `../cyber-harness/reports/receipts/`. The round-2 script refuses to
overwrite the R279 receipt and re-verifies the R279 payload seal as a baseline
cross-check. No commits, no shared build directory.
