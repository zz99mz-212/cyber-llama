# `tools/kv-long-context-eval` (R302)

Clean-room deterministic **long-context KV retrieval evaluation** for completed
classical CPU KV codecs through the R252 `long_context_eval` callback seam.

- Source: `kv_long_context_eval.cpp` (owned single source).
- Driver: `scripts/verify/run_kv_long_context_eval.sh`.
- Receipt: `../cyber-harness/reports/receipts/cyber_llama_kv_long_context_eval.json`.
- Classical scalar/standard-library CPU only. **No live model accuracy,
  quantum speedup, GPU, or production-performance claim.**
- Synthetic fixtures are labelled **SYNTHETIC**; optional R214 captured KV is
  read read-only and labelled **OBSERVED-CAPTURED** (raw tensors never written).
- No existing source/ABI/CMake/docs/harness receipt is edited; no commits.

## What is measured

R252 `evaluate_long_context` is the metric authority. It is driven through the
documented `Policy::kind = KvCodec` + `KvCodecCallback` seam:

- retrieval accuracy (top-1 extracted answer with probability threshold 0.25),
- evidence-token recall and evidence attention-mass preservation versus the
  lossless reference distribution,
- answer probability / reciprocal rank / retained fraction,
- K+V encoded bytes and compression ratio vs the lossless baseline,
- built-in matched truncation control at equal encoded bytes:
  `keep = floor(encoded_bytes / raw_token_bytes)` (configured side keep_suffix,
  with `matched_truncation:<policy_id>` rows).

This tool additionally computes bounded supplementary proxies from the same
task/query/keys and cross-checks every recomputed row against the sealed R252
`task_results` (mismatch count must be 0):

- `topk_overlap`: set overlap between reference top-k and compressed retained
  top-k, ties by ascending original token index; denominator k.
- `topk_evidence_recall`: evidence tokens in compressed top-k / evidence total.
- `topk_answer_hit`: whether the answer token is in compressed top-k.
- `kl_like_proxy`: forward KL over full original token support with floor
  `1e-12`: `sum_i p_ref(i) * ln(p_ref(i) / max(q_comp_mapped(i), 1e-12))`
  (nats). Evicted tokens have `q_comp_mapped(i)=0 -> floor`; this is a bounded
  proxy, not a model loss.
- Equal-byte **prefix** truncation controls per codec (`keep = floor(encoded_bytes
  / raw_token_bytes)`, keep_prefix) are reported supplementally alongside R252's
  configured-side matched suffix controls.

## R252 callback contract handling

Every codec adapter encodes K and V independently and returns
`lce::CompressedContext` with:

- `token_indices = {0, 1, ..., token_count-1}` (all rows survive numeric
  compression), strictly increasing and unique; validation is also enforced by
  R252 itself,
- reconstructed row-major finite float `keys` and `values` of the exact
  `[rows][dim]` shape,
- honest `encoded_bytes = key_wire_bytes + value_wire_bytes > 0`,
- typed statuses: codec failures map to `NODATA:<reason>` / `RED:<reason>`
  (`OK` -> `OBSERVED`), preserving specific reasons such as
  `NODATA:rotation-requires-power-of-two-row`.

Codec raw lossless fallbacks are reported honestly in `encoded_bytes`
(ratio may be < 1 or near 1 with exact reconstruction), never hidden.

## Codecs and configs

All adapters link completed sources on disk; no codec source is modified.

| Policy id | Family / source | Config |
|---|---|---|
| `lossless_fp32` | R252 control | identity, required baseline |
| `kvql_8b_rot`, `kvql_4b_rot` | `kv_quant_ladder` (KVQL) | block_size=32, 8/4-bit symmetric, FWHT rotate, flat K and V |
| `kvre_8b`, `kvre_4b` | `kv_rot_entropy_codec` (KVRE) | block_size=8, 8/4-bit symmetric fixed, rotate, entropy/outlier/raw fallback allowed |
| `kvmp_8b_e005`, `kvmp_4b_e05` | `kv_mixed_precision_codec` (KVMP) | tile_size=64 flat row, rotate, entropy/raw tiles/fallback; 8b full ladder `max_rel_error=0.005`; 4b capped `{2,3,4,raw32}` `max_rel_error=0.05` |
| `astr_rank8_e05` | `spectral_tensor_kv` (ASTR) | max_rank=8, max_rel_error=0.05, lossless fallback, block_sizes {8,16,32,64}, bit_ladder {0,2,4,8} |
| `shard_r8_2b` | `shard_kv` (SHARD) | max_rank=8, rank_energy_tail=0.01, group_size=32, target_residual_bits=2.0, rotate, lossless fallback allowed, max_rel_error=1.0 |
| `lloyd_4b_shared`, `lloyd_8b_shared` | `kv_lloyd_max_codec` (Lloyd-Max) | 16/256 levels, shared codebook, Gaussian init, max_iters=16, rotate, exact row fallback, unconstrained error budget |

## Suites and seeds

- Seed: `R302LCE1` (`0x523330324C434531`).
- **Main synthetic suite** (40 tasks): `key_dim=8`, lengths `{64, 96, 128, 257}`
  (includes non-power-of-two and non-block-aligned lengths), depths
  `{0.0, 0.25, 0.5, 0.75, 1.0}`, entities `{0, 1}`, paraphrase `{0}`.
- **Geometry synthetic suite** (9 tasks): `key_dim=12` (non-power-of-two row
  width), lengths `{64, 96, 128}`, depths `{0.0, 0.5, 1.0}`, entity `0`,
  paraphrase `0`, task ids prefixed `geom_keydim12:` to keep ids unique.
- Optional **captured suite** (read-only R214 KVEX0001, default 6 slots):
  LFM2.5-1.2B-Instruct-Q8_0 `kv_extract.bin`, 6 slots x 22 cells x 8 KV heads x
  64 dim; each slot is flattened to 22 tokens x 512 dim. Answer cell is spread
  across slots (depths ~0.095..0.905), evidence = 3 consecutive cells ending at
  the answer. Text labels/query text are synthetic scaffolding; the query is
  derived deterministically from the captured answer-row key targeting logit
  8.0. K/V rows are observed captured tensors, never written to the receipt.
- Missing capture, bad capture, or `--synthetic-only` are typed `NODATA:*`;
  no observed rows are fabricated.

## Run / verify

```bash
# bounded default run: private compile + synthetic + read-only captured KV
scripts/verify/run_kv_long_context_eval.sh

# synthetic only
scripts/verify/run_kv_long_context_eval.sh --synthetic-only

# verify an existing sealed receipt (payload hash, embedded R252 seals,
# typed statuses, matched controls, cross-checks, no raw tensor serialization)
scripts/verify/run_kv_long_context_eval.sh --verify-receipt \
  ../cyber-harness/reports/receipts/cyber_llama_kv_long_context_eval.json
```

Private compile uses `g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude`
single-job into `/tmp/opencode/r302/bin` (never the shared `build/`). The
receipt is deterministic (no wall-clock timestamp), sealed with `payload_sha256`
over sorted canonical JSON, and the sealing step self-tests metric, embedded
R252 canonical, and payload-hash tamper rejection.

## Limits / NODATA

- Planted evidence is deliberately strong, so retrieval accuracy saturates at
  1.0 for lossy codecs; this validates metric/contract wiring, not general
  long-context LLM quality.
- Lloyd-Max `rotate=true` requires power-of-two row width: the 9 geometry tasks
  with `key_dim=12` return typed
  `NODATA:rotation-requires-power-of-two-row` for both Lloyd configs (18 rows),
  excluded from their aggregates while the overall R252 report stays OBSERVED.
- Tiny per-row wires and embedded codebooks (e.g. Lloyd shared 256-level) can
  make compression ratio low (<1 or near 1); raw fallback is reported honestly.
- Captured tasks use one model/one short prompt and a key-derived query; no
  natural-language retrieval claim is made.
