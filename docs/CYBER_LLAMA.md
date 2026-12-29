# cyber-llama documentation

`cyber-llama` keeps the upstream `llama.cpp` engine and adds a companion runtime for local
inference servers and host integration. This document describes the public surface and how to
build, launch and test it.

## Architecture at a glance

| Layer | Location | Purpose |
|---|---|---|
| Base inference | `src/`, `ggml/`, `include/llama.h` | Unmodified upstream `llama.cpp` model loading and inference |
| Host ABI | `include/cyber_llama_ext.h`, `src/cyber_llama_ext.cpp` | C ABI v7, 32 exported `cyber_llama_*` symbols loaded via `dlopen` |
| Cyber components | `include/cyber_llama/`, `src/cyber/` | KV codecs/cache helpers, looped-transformer controls, context/compression, reasoning/runtime helpers |
| Tests | `tests/cyber/` | C++17 unit, integration and ABI tests registered with CTest label `cyber` |
| Self-check | `tools/cyber-llama-self-check/` | Deterministic contract/geometry/module/nextgen/KV checks and JSON receipt output |
| Launchers | `scripts/` | Runtime auto-dial, single-model server launcher, multi-model router launcher |

The host ABI is strictly additive over upstream `llama.h`: hosts load `libllama.so` and resolve
`cyber_llama_ext_abi_version()` (currently `7`). Check the exported surface with:

```bash
nm -D build/bin/libllama.so | grep -c cyber_llama_   # 32 on ABI v7
```

## Runtime auto-dial

`scripts/cyber_llama_autodial.py` reads GGUF metadata (stdlib only), host/GPU state from sysfs
and optional `llama-fit-params` memory breakdowns, then selects:

- GPU offload layers, context size, parallel slots
- logical/physical batch sizes, KV cache type, decode/prefill threads

The launcher applies explicit CLI overrides after auto-dial and persists the chosen profile to
`${XDG_CONFIG_HOME:-$HOME/.config}/cyber-llama/runtime_profile.json` (or `--profile-out`).
Missing inputs remain typed `NODATA` rather than invented values. Auto-dial is enabled by
default; disable it with `--no-auto-dial`.

## Multi-model router mode

`scripts/launch_cyber_llama_router.sh` discovers local GGUF files (default root
`~/.lmstudio/models`), creates symlinks under
`${XDG_CONFIG_HOME:-$HOME/.config}/cyber-llama/router/models`, generates per-model presets in
`models.ini` via `scripts/cyber_llama_model_router.py`, and starts `llama-server` with:

```text
--models-dir <managed symlink dir> --models-preset <models.ini> --models-max 1
```

Requests select a model with the OpenAI-compatible `model` field. With `--models-max 1` the
router keeps at most one model resident and unloads the least-recently-used model before loading
another, which fits single-GPU hosts. Useful options:

```bash
scripts/launch_cyber_llama_router.sh --help
scripts/launch_cyber_llama_router.sh --models-max 1 --reserve-mib 1024 --dev-mode
```

Generated files:

- `~/.config/cyber-llama/router/models/` — symlinks to discovered GGUFs (sharded models
  are linked as a managed subdirectory containing every shard)
- `~/.config/cyber-llama/router/models.ini` — router presets, including per-model context size
- `~/.config/cyber-llama/router/models.json` — manifest of models and chosen settings
- `~/.config/cyber-llama/router/models.overrides.ini` (optional) — operator-tuned preset
  overrides merged over auto-dial on every refresh. Sections use the model name; a `[*]`
  section applies to all models before per-model sections. Example:

```ini
[*]
threads = 4

[Qwen3.5-9B-Q4_K_M]
ctx-size = 73728
reasoning-budget = 0
parallel = 1
```

Overrides preserve any explicitly set option (`ctx-size`, `n-gpu-layers`, `parallel`,
`reasoning-budget`, etc.) across router refreshes; delete the file or a section to return
to auto-dialed defaults. Malformed override files fail before symlinks or presets are changed.

Auto-dial uses a two-point `llama-fit-params` calibration when available to separate fixed
recurrent/state memory from per-token KV memory (important for hybrid models such as
Qwen3.5, Nemotron-H, LFM2 and Dory2.0) and has an architecture-aware analytic fallback.

Quiet hours (`21:00–09:00` local) block local GPU launch unless `--dev-mode`,
`--force-hour`, or `CYBER_LLAMA_ALLOW_SLEEP_WINDOW=1` is set.

## Single-model launcher

`scripts/launch_cyber_llama_server.sh --model /path/to/model.gguf` starts `llama-server` with
full-context defaults (`--ctx 0` loads the model context), Vulkan device isolation
(`GGML_VK_VISIBLE_DEVICES=0`), auto-dial enabled and a quiet-hours guard. Use `--help` for
the complete option list (batch, KV type, thread split, parallel slots, loop controls).

## Building

Generic CMake build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_TESTS=ON -DCYBER_LLAMA_BUILD_CYBER_TESTS=ON
cmake --build build -j"$(nproc)"
```

Vulkan build (requires Vulkan headers/loader and a Vulkan-capable driver):

```bash
cmake -S . -B build -DGGML_VULKAN=ON -DGGML_NATIVE=ON \
  -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TESTS=ON -DCYBER_LLAMA_BUILD_CYBER_TESTS=ON
cmake --build build --target llama llama-server -j"$(nproc)"
```

Useful CMake options: `LLAMA_BUILD_TESTS`, `CYBER_LLAMA_BUILD_CYBER_TESTS`,
`LLAMA_BUILD_TOOLS`, `GGML_VULKAN`, `GGML_NATIVE`, `GGML_CPU_REPACK`, `GGML_LTO`.
See upstream [build.md](build.md) for platform-specific prerequisites.

## Tests and self-check

The cyber tests are standalone C++17 programs registered by `tests/cyber/CMakeLists.txt`:

```bash
ctest --test-dir build -L cyber --output-on-failure
ctest --test-dir build -R 'test_autotuner|test_runtime_profiles' --output-on-failure
```

Build and run the self-check (no model required for the deterministic modes):

```bash
cmake --build build --target cyber-llama-self-check -j"$(nproc)"
./build/bin/cyber-llama-self-check --mode contract
./build/bin/cyber-llama-self-check --mode modules
```

## License

The upstream `llama.cpp` engine remains under the MIT License (`LICENSE`). Cyber additions are
provided under the same MIT terms unless a separate written agreement states otherwise. Local
model weights are never redistributed here.
