# `tools/kv-polar-bench`

Benchmark and quality harness for **PolarTurboQuant (PTQ v1)**
(`include/cyber_llama/kv_polar_codec.hpp`), with read-only comparisons against
the existing KV codecs.

Classical CPU only. No GPU kernel is built or executed; PTQ's GPU layout is
documented in its header and exposed by `ptq_wire_spans`, but this tool only
measures the CPU scalar/AVX2 paths.

## What it measures

For every fixture and codec, on each per-head K/V slice:

- actual wire bytes, compression ratio and bits/value;
- relative Frobenius reconstruction error and cosine;
- K self-key attention proxy: softmax KL (reference || reconstruction) and
  top-k attention overlap (k = min(5, tokens));
- V output relative error under the **reference** attention weights;
- encode and decode wall time (microseconds, `steady_clock`, single run).

Codecs compared:

| Label | Source | Configuration |
|---|---|---|
| `PTQ-8/4/3` | this codec | polar rotation, block 32, fixed bits |
| `PTQ-adaptive-5pct` | this codec | bit ladder 2..8 + up to 3 residual bits, target 5% |
| `PTQ-turbo-3+2` | this codec | 3-bit base + 2-bit residual |
| `KVQL-8/4/3` | `kv_quant_ladder` | Hadamard, block 32, fixed bits |
| `KVMP-4` | `kv_mixed_precision_codec` | forced 4-bit tiles, no raw |
| `KVMP-adaptive-5pct` | `kv_mixed_precision_codec` | target 5% |
| `KVRE-4` | `kv_rot_entropy_codec` | fixed 4-bit |
| `KVRE-adaptive-5pct` | `kv_rot_entropy_codec` | adaptive 2..8, target 5% |
| `STRKV-5pct` / `STRKV-2pct` | `str_kv_codec` | target 5% / 2%, bounded candidates |

The baselines are compiled from their own sources and called through their
public APIs; no baseline source is modified.

## Fixtures

- **OBSERVED-CAPTURED**: `KVEX0001` extract bundles produced by
  `tools/kv-capture` (read-only). The tool parses them itself, records the file
  SHA-256, and never writes raw KV or prompt text to its output. Pass them with
  `--extract PATH`.
- **SYNTHETIC**: deterministic LCG fixtures (`gauss`, `heavy`, `outlier`,
  `lowrank`) generated in the tool and explicitly labelled `SYNTHETIC`. They are
  not evidence of live-model quality.

## Build (private)

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -Iinclude tools/kv-polar-bench/kv_polar_bench.cpp \
  src/cyber/kv_polar_codec.cpp \
  src/cyber/kv_quant_ladder.cpp src/cyber/kv_mixed_precision_codec.cpp \
  src/cyber/kv_rot_entropy_codec.cpp src/cyber/kv_tensor_train_codec.cpp \
  src/cyber/kv_sensitivity_allocator.cpp src/cyber/spectral_kernels.cpp \
  src/cyber/str_kv_codec.cpp -o /tmp/opencode/w13_polar_codec/bin/kv_polar_bench
```

`CMakeLists.txt` in this directory is additive and self-contained; it is
deliberately **not** wired into `tools/CMakeLists.txt` while other lanes are
editing shared build files. To register it later, add one line to
`tools/CMakeLists.txt`:

```cmake
add_subdirectory(kv-polar-bench)
```

## Usage

```bash
kv_polar_bench [--extract KVEX.bin]... [--json OUT.json] \
               [--max-pairs N] [--quick] [--no-strkv] [--no-synthetic]
```

`--quick` limits pairs to 2 and skips STR-KV (the expensive baseline).
`--max-pairs` bounds how many heads are taken per observed capture.

## Honest limits

- Synthetic and small captured slices; not a full-model perplexity or
  needle-in-haystack evaluation.
- Attention proxies are single-layer, single-head and non-causal; they rank
  codecs, they do not prove downstream task quality.
- STR-KV is run with bounded candidate search, so its result is a lower bound
  on its own quality.
- Wall timings are one run on a possibly loaded machine; they are not a
  quiet-machine microbenchmark.
