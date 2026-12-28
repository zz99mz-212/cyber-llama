# Offline GGUF metadata fixtures

`test-quant-type-selection` validates `llama_tensor_get_type` against the
committed `tests/snapshots/*.schema` files. Upstream originally fetched model
metadata from the live HuggingFace API on every run; on this host that API
returns HTTP 401, and remote model repos can also mutate (for example Qwen3.5
added an `nextn`/MTP layer, changing `block_count` from 64 to 65 and adding
`blk.64.*` tensors that the pinned schema does not cover).

These JSON fixtures pin the metadata (architecture, layer/head/expert counts,
and full tensor names/dims/types) extracted from real cached GGUF headers
(`~/.cache/llama.cpp/gguf-headers`), normalized to the base layer count recorded
in each schema header. The test loads them offline by default, so all assertions
run deterministically without network access.

- Regenerate from local cache: `python3 tests/snapshots/meta_offline/generate.py`
- Live HF path (maintainers): `test-quant-type-selection --live`
- Nemotron-Nano-3-30B-A3B has no cached header on this host, so its fixture is
  absent and the test reports `NODATA:fixture-absent` (typed skip) until a cached
  header is available to generate it. No snapshot assertions are removed.
