# cyber-llama

`cyber-llama` is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) with a companion
runtime and C ABI extension surface for the cyber-harness stack. It keeps upstream `llama.cpp`
and `ggml` inference intact and adds:

- **Locked C extension ABI (`cyber_llama_*`, ABI v7, 32 exported symbols)** in
  `include/cyber_llama_ext.h` and `src/cyber_llama_ext.cpp` for host processes that load
  `libllama.so` at runtime.
- **Runtime auto-dial** (`scripts/cyber_llama_autodial.py`): deterministic selection of GPU
  layers, context, parallel slots, batch sizes, KV cache type and threads from GGUF metadata,
  measured host/GPU state and an explicit VRAM reserve envelope.
- **Multi-model router mode** (`scripts/launch_cyber_llama_router.sh`,
  `scripts/cyber_llama_model_router.py`): discovers local GGUF models, generates per-model
  presets with auto-dialed context windows, and launches `llama-server` with
  `--models-dir` / `--models-preset` / `--models-max 1` so only one model is resident and
  requests switch models on demand.
- **Single-model server launcher** (`scripts/launch_cyber_llama_server.sh`) with full-context
  defaults, quiet-hours guard, dev-mode override and runtime profile persistence.
- **Cyber extensions, tests and self-check** under `include/cyber_llama/`, `src/cyber/`,
  `tests/cyber/` and `tools/cyber-llama-self-check/` (KV codecs, looped-transformer/virtual
  compute, context/compression, reasoning and runtime helpers).

New cyber additions are distributed under the same MIT terms as the upstream base. See
[LICENSE](LICENSE) and [NOTICE](docs/NOTICE.md). Upstream `llama.cpp` documentation is
preserved in [docs/README.upstream.md](docs/README.upstream.md) and the `docs/` tree.

## Quick start

Build the library and server with CMake (Vulkan optional):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_TESTS=ON -DCYBER_LLAMA_BUILD_CYBER_TESTS=ON
cmake --build build -j"$(nproc)"
```

For a Vulkan build, add `-DGGML_VULKAN=ON` and any host-specific flags; see
[Building](docs/CYBER_LLAMA.md#building).

Start the local multi-model router (one resident model, models auto-switch on demand):

```bash
CYBER_LLAMA_DEV_MODE=1 scripts/launch_cyber_llama_router.sh --dev-mode
```

Start a single model with auto-dialing:

```bash
scripts/launch_cyber_llama_server.sh --model /path/to/model.gguf
```

Run the cyber test suite:

```bash
ctest --test-dir build -L cyber --output-on-failure
```

## Repository layout

| Path | Contents |
|---|---|
| `include/llama.h`, `src/`, `ggml/`, `common/` | Upstream `llama.cpp` / `ggml` inference engine |
| `include/cyber_llama_ext.h`, `src/cyber_llama_ext.cpp` | Stable host extension ABI (ABI v7) |
| `include/cyber_llama/`, `src/cyber/` | Cyber runtime, KV, looped-transformer and reasoning components |
| `tests/cyber/` | Standalone C++ cyber unit, integration and ABI tests |
| `tools/cyber-llama-self-check/` | Deterministic self-check and JSON receipt emitter |
| `scripts/` | Launchers, auto-dialer, router preset generator and dev-mode helper |
| `docs/` | Upstream docs plus [docs/CYBER_LLAMA.md](docs/CYBER_LLAMA.md) |

## Documentation

- [docs/CYBER_LLAMA.md](docs/CYBER_LLAMA.md) — architecture, ABI, auto-dial, router mode, building and tests
- [docs/README.upstream.md](docs/README.upstream.md) — upstream `llama.cpp` README
- [docs/architecture.md](docs/architecture.md), [docs/build.md](docs/build.md) — upstream docs
- [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) — upstream contribution and security policies

## Provenance and license

`cyber-llama` is a fork of `llama.cpp` by The ggml authors, used under the MIT License. See
[LICENSE](LICENSE) and [docs/NOTICE.md](docs/NOTICE.md). Local GGUF model weights are not
redistributed by this repository; their own licenses apply.
