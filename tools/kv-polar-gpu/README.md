<!--
SPDX-License-Identifier: MIT
Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_polar_gpu; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
Origin: standard-engineering (Vulkan compute decoder tool for the PTQ v1 wire).
Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
Provenance note: author declaration observed on disk; not an independent legal attestation.
-->
# kv-polar-gpu

A real Vulkan compute decoder for **PolarTurboQuant (PTQ) v1** KV wires, running
on a discrete GPU (validated on an AMD Radeon RX 6600, RADV NAVI23 / RDNA2,
Mesa 25.2.8).

CLASSICAL ONLY: uniform scalar dequantization and orthogonal rotations. No
quantum algorithm, quantum speedup or hardware claim is made.

## What it does

The tool consumes the exact wire format produced by the read-only CPU codec
(`include/cyber_llama/kv_polar_codec.hpp`):

1. `ptq_wire_spans()` validates the envelope (length, magic, shape, checksum,
   SHA-256, padding) and exposes the metadata/code spans.
2. A host prefix walk over the metadata stream builds per-block
   `meta_off`/`code_off` tables (the layout the codec header documents as
   GPU-ready). The walk re-checks tags, bit widths, finite non-negative scales,
   code tiling and canonical LSB-first packing.
3. Three compute kernels run on the GPU:

| shader | work |
|---|---|
| `ptq_dequant.comp` | per block: parse the metadata record, extract LSB-first codes (1-8 bit), dequantize scalar / asymmetric / turbo-residual / raw f32 into the rotated-domain buffer, flag non-finite values |
| `ptq_rotate.comp` | baseline `x = R^T y` per (row, head), `R` built by `ptq_make_rotation()` (identity / Hadamard / polar / block-polar) |
| `ptq_rotate_tiled.comp` | tuned shared-memory tiled inverse rotation (see below) |
| `ptq_attention.comp` | `scores = K K^T / sqrt(dim)` on the dequantized keys (attention proxy) |

## Memory model

Compute buffers live in **device-local** memory by default; uploads and
readbacks go through transient host-visible staging buffers (`vkCmdCopyBuffer`
+ fence). The old always-mapped host-visible coherent path is kept as the
before/after baseline, and every validation row is cross-checked between the
two placements bit-for-bit (`cross_mode.device_vs_host_bit_exact`). The results
JSON records the allocation accounting (device-local vs host-visible bytes and
allocation counts, transient staging bytes, upload/readback bytes), so
"minimized host-visible allocations" is measured, not asserted.

## Rotate kernel tuning

`ptq_rotate_tiled.comp` is one source built at `ROT_LS` in {64, 128} and
`ROT_M` (rows per workgroup) in {1, 4, 8}; shared staging of the Y tile is a
runtime push constant (`tile` 0 or 64). Every combination is benchmarked and
the lowest p50 wins. The accumulation is one f32 accumulator per output with
`i` strictly ascending and no FMA contraction (`precise`), which is exactly the
CPU f32 twin's arithmetic - the result is bit-exact against the twin and
against the baseline shader (checked directly in the run). It is not the
codec's f64-accumulating `rotate_inverse()`; the Frobenius-relative error and
cosine against that f64 reference are reported too.

## Correctness contract

* **Dequant kernel**: bit-exact against the CPU scalar dequant replica
  (`ptq_dequant_block_scalar` arithmetic), every value, every fixture/config.
* **Rotate kernel**: bit-exact against an f32-accumulation CPU twin
  (`precise` in GLSL forbids FMA contraction, matching `-ffp-contract=off`),
  and bit-exact between the tuned and baseline shader variants. Against the
  shipped decoder (f64 accumulation) it differs by f32 rounding; the receipt
  reports Frobenius-relative error, cosine and per-element max ULP.
* **Memory placement**: device-local and host-visible runs must be
  bit-identical (probed per fixture/dim for decode, per attention row for
  scores).
* **Guards**: truncated wire, flipped code byte, checksum rewritten with a
  stale SHA-256, a resealed wire with a non-finite bf16 scale, and a resealed
  wire whose raw block holds a NaN (caught by the GPU's own non-finite flag).

## Captured bundles

Every `--extract` bundle is loaded in full (all pairs). Duplicates are detected
by SHA-256 and recorded (`bundles.skipped`, with the path of the kept copy)
instead of being silently re-validated. Polar runs at every `head_dim` the wire
format supports (`<= kPtqMaxDim`): above `kPtqMaxPolarDim` the codec uses its
documented bounded block-polar construction (normalized Hadamard plus small
polar groups) instead of the full `d x d` polar factor, so a 512-wide head is a
real polar row, not a typed NODATA. `--max-pairs N` can still bound a run for
smoke tests (0 = all, the default).

## Timing protocol

Perf rows are repeated interleaved rounds (default 5) of a GPU dispatch batch
followed by the CPU twin. Each round records `/proc/loadavg` and the GPU DPM
clock; rows report min/p10/p50/p90/max for GPU timestamp samples, wall time and
CPU time. `--wait-quiet SECONDS` polls for a quieter host first (bounded, never
unbounded), and the JSON records the wait, the load before/after and whether
the threshold was actually reached (`--quiet-load`). On a shared GPU the spread
is contention and is reported as such - no quiet-machine claim.

## Build

Private Makefile build (never the shared `build/`):

```bash
make OUT=/tmp/opencode/w13_polar_gpu_v2/build -j2
# ASan+UBSan:
make OUT=/tmp/opencode/w13_polar_gpu_v2/asan SAN=1 -j2
```

CMake: this directory is registered in `tools/CMakeLists.txt`
(`add_subdirectory(kv-polar-gpu)`) and builds the target `kv-polar-gpu`
whenever Vulkan, `glslc` and `xxd` are found:

```bash
cmake -S . -B /tmp/opencode/w13_polar_gpu_v2/cmake && \
  cmake --build /tmp/opencode/w13_polar_gpu_v2/cmake --target kv-polar-gpu -j2
```

Requires `g++`, the Vulkan loader and headers (`libvulkan-dev`) and `glslc`
(shaderc tools). SPIR-V is embedded at build time (`xxd -i`).

## Run

```bash
flock /tmp/opencode/gpu_rx6600.lock -c \
  './build/kv_polar_gpu --extract KVEX.bin --bench-iters 30 --json results.json'
```

Options: `--extract PATH` (repeatable KVEX0001 capture), `--json OUT`,
`--device NAME`, `--max-pairs N` (0 = all), `--bench-iters N`,
`--perf-rounds N`, `--wait-quiet SECONDS`, `--quiet-load AVG`, `--quick`,
`--no-bench`.

## Receipt

`seal_receipt.py` turns the results JSON into a sealed receipt
(`payload_sha256` over the canonical JSON) in
`cyber-harness/reports/receipts/plan43_polar_turboquant_vulkan_kernel_v2.json`,
and `--verify` re-checks an existing receipt (a tampered copy must fail).

## Limits

* Single host, shared GPU with other active lanes: timings are noisy; every
  row carries its load/clock regime and full distributions, not a
  quiet-machine claim.
* The attention proxy is one head, non-causal, on dequantized keys - it ranks
  the codec path, it is not a downstream quality claim.
* Staging transfers are outside the timestamped kernel window; their cost is
  measured separately and recorded.
