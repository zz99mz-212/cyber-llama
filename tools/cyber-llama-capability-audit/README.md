# cyber-llama capability audit

Bounded, deterministic five-model capability/conformance audit for the local
GGUF fleet. It is a **metadata-only** evidence tool: it reads GGUF headers,
metadata tables and tokenizer metadata, composes the completed cyber-llama
metadata seams, introspects the existing `build/bin/libllama.so` ABI surface,
and seals a canonical JSON receipt with a SHA-256 payload digest.

It never loads model weights, never parses tensor payload bytes, never runs
inference, and never touches a GPU or the network. No quality, accuracy,
throughput or latency number is produced or implied.

## Files

| File | Role |
|---|---|
| `cyber_llama_capability_audit.cpp` | the audit tool (C++17, standard library + `dlopen`) |
| `README.md` | this document |
| `../../scripts/verify/run_cyber_llama_capability_audit.sh` | bounded driver: private compile, audit, receipt verify, tamper check |

## Seams composed

All are existing, completed cyber-llama sources linked privately from
`src/cyber/` (no shared build is touched):

- `gguf_probe` - bounded GGUF header/metadata/tensor-info probe
- `gguf_vocab` - tokenizer metadata adapter (`extract_tokenizer_metadata`,
  `adapt_tokenizer_metadata`, `adapt_probe`)
- `model_catalog` - observed descriptor resolution / generic fallback
- `dynamic_arch` - architecture-family probe + capability negotiation
- `fleet_conformance` - loop/hop/KV/RoPE/resource/registry composition and the
  sealed per-model + fleet report
- `model_onboarding` - onboarding receipt + `verify_receipt`

## Build (private scratch, single job)

From the `cyber-llama` repository root:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude \
  tools/cyber-llama-capability-audit/cyber_llama_capability_audit.cpp \
  src/cyber/fleet_conformance.cpp src/cyber/hop_compiler.cpp \
  src/cyber/model_catalog.cpp src/cyber/model_provenance.cpp \
  src/cyber/model_registry_runtime.cpp src/cyber/resource_planner.cpp \
  src/cyber/rope_context.cpp src/cyber/dynamic_arch.cpp \
  src/cyber/gguf_probe.cpp src/cyber/gguf_vocab.cpp \
  src/cyber/token_codec.cpp src/cyber/model_onboarding.cpp \
  -ldl -o /tmp/opencode/cyber-llama-capability-audit/cyber_llama_capability_audit
```

The driver script does this automatically into a private build directory.

## Usage

```bash
# audit the five declared models, write a sealed receipt
cyber_llama_capability_audit \
  --models-root "$HOME/.lmstudio/models" \
  --repo-root "$PWD" \
  --receipt /tmp/opencode/audit.json \
  --hash-scope header

# print the canonical payload instead of a summary
cyber_llama_capability_audit --models-root ... --json

# verify an existing receipt (recomputes the payload SHA-256)
cyber_llama_capability_audit --verify-receipt /tmp/opencode/audit.json

# ABI parser/classifier self-test (fixtures only, no models needed)
cyber_llama_capability_audit --self-test-abi

# audit a snapshot instead of the live tree (paths recorded in the receipt)
cyber_llama_capability_audit --models-root ... --repo-root . \
  --abi-header /tmp/opencode/snap/cyber_llama_ext.h \
  --abi-source /tmp/opencode/snap/cyber_llama_ext.cpp \
  --abi-binary /tmp/opencode/snap/libllama.so
```

`--hash-scope`:

- `header` (default) - SHA-256 over the first 16 MiB of each model file. Fast,
  deterministic, and enough to identify the GGUF header/metadata region.
- `full` - streamed SHA-256 over the whole file. It is a read-only streamed
  identity hash (never a model load), but on this host hashing all five files
  exceeds the 120 s runtime bound, so the driver keeps `header`.
- `none` - typed `NODATA:hash-scope-none`.

Exit codes: `0` sealed/verified, `1` bad arguments, `2` tamper (digest
mismatch), `3` malformed receipt, `4` internal seal failure or receipt IO
error, `5` receipt unavailable, `6` `--require-abi-ok` was set and the ABI
surface is not OK (the receipt is still sealed).

## What the receipt records

Per model (`models[]`):

- `file_identity` - size, SHA-256 and the hash scope/bytes actually hashed
- `gguf_probe` - architecture, geometry, quantization/file type, context,
  vocabulary size, RoPE fields, SSM/MoE flags, tensor/metadata counts
- `vocab` - adapter status, vocab kind (BPE/SPM/...), token/merge counts, byte
  fallback completeness, BPE base bytes, receipt SHA-256 (never token text)
- `model_catalog` - resolution status, matched-builtin/generic fallback,
  descriptor SHA vs the built-in descriptor, and the provenance cross-check
  (computed file SHA/size vs the recorded descriptor values)
- `dynamic_arch` - family, known-family/generic-fallback, loop/hop/KV policy,
  negotiation status
- `model_onboarding` - receipt code/stage, negotiated loop/hop/KV/context,
  tokenizer/template compatibility, missing-capability tokens, sealed receipt
  SHA-256 and `verify_receipt` result
- `fleet_conformance` - the full composed projection: geometry, loop, hop,
  RoPE/context, resource proxy, registry, read-only compatibility, entry SHA
- `nodata_reasons` - every typed absence observed for this model

Global sections:

- `abi` - the ABI surface derived at runtime, never from a hardcoded count:
  - declared names parsed from `include/cyber_llama_ext.h` (deduplicated),
  - exported names read from the ELF64 dynamic symbol table of the loaded
    shared object, resolved names via `dlsym`,
  - the contract version from the header's own annotations (doc comment,
    `vN:`/`ABI vN` tags) cross-checked against the ext source return value and
    the runtime `cyber_llama_ext_abi_version()` call,
  - per-symbol inferred versions, the version histogram, and a legacy
    baseline equal to the loaded binary's exported surface at its reported
    version (so "v7 legacy 32" is data, not an assumption; a rebuilt binary
    moves the baseline automatically),
  - additive/missing/undeclared/unresolved symbol name lists and surface
    SHA-256 digests,
  - `version_ok`, `symbols_ok`, `resolution_ok`, `surface_ok` and the full
    `blocking_reasons` list. Version mismatch, missing symbols, undeclared
    exports, unresolved symbols, header/binary changes during the audit, or
    version-source disagreement all fail closed (`RED`/`NODATA`, never `OK`).
- `controls[]` - matched-known and generic/absent fallback controls
- `summary` - counts and the sealed fleet report SHA-256
- `nodata[]` - bounded, deduplicated typed-absence list
- `limits[]` - the explicit evidence limits
- `provenance` - source hashes, model hashes, ABI header/binary names

Labels are `OBSERVED` (the GGUF metadata was actually read) or a typed
`NODATA:<reason>` / `RED:<reason>`. A stage is never silently promoted to OK.

## Seal and tamper check

The receipt is:

```json
{"schema":"cyber-llama.capability-audit.v1","payload_sha256":"<hex>","payload":{...}}
```

`payload_sha256` is the SHA-256 of the exact canonical payload bytes.
`--verify-receipt` re-extracts the payload and recomputes the digest; any
changed byte fails with `RED:tamper`. The driver additionally tampers a copy
and asserts that verification fails. This is an unkeyed digest for tamper
detection, not a signature.

## Observed snapshot (2026-12-22, five local GGUFs)

Sealed in `cyber-harness/reports/receipts/cyber_llama_capability_audit.json`.
Highlights only - the receipt is authoritative:

- 5/5 files probed, 5/5 descriptors matched the built-in catalog, 5/5 fleet
  entries `OK`, fleet report verified.
- ABI is derived dynamically: header declares v8 with 36 symbols (4 additive
  MPS-KV), the existing `libllama.so` exports v7 with the 32-symbol legacy
  baseline and resolves 32/36, so the audit reports
  `RED:abi-version-mismatch` (missing: the four v8 MPS-KV hooks) until the
  library is rebuilt. The header version tags, the ext source return value and
  the runtime version all agree (8/8/8), and the inferred v7 legacy set matches
  the binary exports exactly (32 = 32).
- 8/8 controls passed (known builtins, generic fallback, absent metadata,
  unknown builtin, catalog known/incomplete, onboarding generic fallback).
- Tokenizer adapter: 4/5 OK. LFM2.5 is `RED:malformed-merge`
  (`merges:merged-type`), so its vocabulary kind and byte-fallback fields are
  typed `NODATA`, not invented.
- Onboarding receipts are non-OK for all five (honest cross-seam findings):
  Nemotron and Gemma-4 E4B fail the `head_dim == n_embd / n_heads` geometry
  invariant (3136 % 40 != 0; 512 != 2560 / 8), rnj-1 is `unsupported-tokenizer`
  (BPE vs the Gemma SPM plugin), Qwen3.5 is `unsupported-rope-scaling` (M-RoPE
  is not modelled), LFM2.5 is `missing-tokenizer-type` (upstream of the
  malformed merge).
- Fleet NODATA: RoPE/context for Gemma-4 E4B and Qwen3.5 (unmodelled scaling),
  parallel cap and registry admission (memory deliberately unknown), and
  dynamic-arch loop negotiation for non-loop families.

## Limits

- Metadata only: no weights loaded, no inference, no quality or throughput.
- KV byte figures are deterministic metadata proxies, not measured VRAM.
- The header-scope hash identifies the file prefix, not the whole payload.
- The ABI check introspects the existing shared object only (ELF dynamic
  exports, `dlsym` resolution, and the `cyber_llama_ext_abi_version()` call);
  it runs no model or inference code. It is not a functional test of the ABI.
- Symbol versions beyond the header's annotations are inferred; the receipt
  marks that classification and cross-checks it against the binary's exports.
- Five local GGUF models only; nothing is downloaded.
- No raw GGUF metadata, tokenizer tokens, chat templates, prompts or secrets
  are written into the receipt.
