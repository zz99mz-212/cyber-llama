#!/usr/bin/env python3
"""Regenerate offline GGUF metadata fixtures for test-quant-type-selection.

Source: the local llama.cpp GGUF header cache populated by a previous live
gguf_fetch_model_meta run (~/.cache/llama.cpp/gguf-headers/*.partial). No
network call is made here. Each fixture stores the metadata fields plus the
GPUTensor list (name, ne, type) exactly as gguf-model-data.cpp parses them.

Normalization: HuggingFace model repositories can gain extra nextn/MTP layers
over time (e.g. Qwen3.5 block_count 65 -> snapshot n_layer 64 with
nextn_predict_layers=1). The committed .schema snapshots are pinned to the
base layer count recorded in their header; this generator sets n_layer from
that snapshot header and drops tensors for layers >= n_layer and any .nextn.
tensors, so the fixture remains aligned with the schema it tests.
"""
from __future__ import annotations

import glob
import json
import os
import re
import struct
import sys

SPECS = [
    ("ggml-org/Qwen3-0.6B-GGUF", "Q8_0"),
    ("ggml-org/GLM-4.6V-GGUF", "Q8_0"),
    ("ggml-org/Step-3.5-Flash-GGUF", "Q4_K"),
    ("ggml-org/Qwen3-Coder-Next-GGUF", "Q8_0"),
    ("ggml-org/Qwen3-14B-GGUF", "Q8_0"),
    ("ggml-org/Nemotron-Nano-3-30B-A3B-GGUF", "Q8_0"),
    ("ggml-org/gpt-oss-120b-GGUF", "mxfp4"),
    ("ggml-org/gemma-3-4b-it-GGUF", "Q8_0"),
    ("bartowski/Meta-Llama-3.1-70B-Instruct-GGUF", "Q4_K_M"),
    ("bartowski/deepseek-ai_DeepSeek-V3.1-GGUF", "IQ1_M"),
    ("bartowski/Qwen_Qwen3.5-397B-A17B-GGUF", "IQ1_S"),
    ("bartowski/Qwen_Qwen3.5-27B-GGUF", "Q8_0"),
]

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def model_name(repo: str) -> str:
    s = repo.split("/")[-1]
    if s.endswith("-GGUF"):
        s = s[: -len("-GGUF")]
    if "_" in s:
        s = s[s.find("_") + 1 :]
    return s


def sanitize(s: str) -> str:
    for ch in ("/", "\\", ":"):
        s = s.replace(ch, "_")
    return s


def rd(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def rstr(f):
    n = rd(f, "<Q")
    return f.read(n).decode("utf8", "replace")


def readval(f, vt):
    if vt == 8:
        return rstr(f)
    if vt == 9:
        et = rd(f, "<I")
        cnt = rd(f, "<Q")
        if et == 8:
            return [rstr(f) for _ in range(cnt)]
        if et == 9:
            out = []
            for _ in range(cnt):
                et2 = rd(f, "<I")
                c2 = rd(f, "<Q")
                out.append([readval(f, et2) for _ in range(c2)])
            return out
        if et in (4, 5):
            return [rd(f, "<I") for _ in range(cnt)]
        if et == 6:
            return [rd(f, "<f") for _ in range(cnt)]
        if et == 0:
            return list(f.read(cnt))
        if et == 7:
            return [rd(f, "<B") != 0 for _ in range(cnt)]
        if et == 10:
            return [rd(f, "<Q") for _ in range(cnt)]
        if et == 11:
            return [rd(f, "<q") for _ in range(cnt)]
        if et == 12:
            return [rd(f, "<d") for _ in range(cnt)]
        f.seek(cnt * SIZES[et], 1)
        return None
    if vt == 6:
        return rd(f, "<f")
    if vt == 10:
        return rd(f, "<Q")
    if vt == 11:
        return rd(f, "<q")
    if vt == 12:
        return rd(f, "<d")
    if vt == 0:
        return rd(f, "<B")
    if vt == 1:
        return rd(f, "<b")
    if vt == 2:
        return rd(f, "<H")
    if vt == 3:
        return rd(f, "<h")
    if vt == 4:
        return rd(f, "<I")
    if vt == 5:
        return rd(f, "<i")
    if vt == 7:
        return rd(f, "<B") != 0
    raise ValueError(f"unsupported GGUF value type {vt}")


def parse(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("bad magic")
        rd(f, "<I")
        tc = rd(f, "<Q")
        kc = rd(f, "<Q")
        kv = {}
        for _ in range(kc):
            k = rstr(f)
            vt = rd(f, "<I")
            kv[k] = readval(f, vt)
        tens = []
        for _ in range(tc):
            name = rstr(f)
            nd = rd(f, "<I")
            ne = [rd(f, "<Q") for _ in range(nd)]
            tt = rd(f, "<I")
            rd(f, "<Q")
            tens.append({"name": name, "ne": (ne + [1, 1, 1, 1])[:4], "type": tt})
        return kv, tens


def schema_header(path):
    d = {}
    for line in open(path):
        if not line.startswith("# "):
            continue
        m = re.search(
            r"n_embd=(\d+), n_ff=(\d+), n_vocab=(\d+), n_layer=(\d+), n_head=(\d+), n_head_kv=(\d+)",
            line,
        )
        if m:
            d.update(
                dict(
                    zip(
                        ["n_embd", "n_ff", "n_vocab", "n_layer", "n_head", "n_head_kv"],
                        map(int, m.groups()),
                    )
                )
            )
        m = re.search(r"n_expert=(\d+)", line)
        if m:
            d["n_expert"] = int(m.group(1))
    return d


def first_scalar(v, default=0):
    if isinstance(v, list):
        return v[0] if v else default
    return v


def main() -> int:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    cache_dir = os.environ.get("LLAMA_GGUF_HEADER_CACHE", os.path.expanduser("~/.cache/llama.cpp/gguf-headers"))
    out_dir = os.path.dirname(os.path.abspath(__file__))
    rc = 0
    for repo, _quant in SPECS:
        name = model_name(repo)
        slug = name.lower()
        files = sorted(glob.glob(os.path.join(cache_dir, sanitize(repo) + "--*")))
        if not files:
            print(f"MISSING {name} ({repo}) - no cached GGUF header; leaving fixture absent (test reports NODATA:fixture-absent)")
            rc = 1
            continue
        merged = None
        all_tensors = []
        for p in files:
            kv, tens = parse(p)
            if "general.architecture" in kv and merged is None:
                merged = kv
            all_tensors.extend(tens)
        if not merged:
            print(f"ERROR {name}: no header metadata in cache")
            rc = 1
            continue
        arch = merged["general.architecture"]

        def g(key, default=0):
            return first_scalar(merged.get(f"{arch}.{key}", default), default)

        n_vocab = 0
        for t in all_tensors:
            if t["name"] == "token_embd.weight":
                n_vocab = t["ne"][1]
                break
        meta = {
            "architecture": arch,
            "n_embd": g("embedding_length"),
            "n_ff": g("feed_forward_length"),
            "n_vocab": n_vocab,
            "n_layer": g("block_count"),
            "n_head": g("attention.head_count"),
            "n_head_kv": g("attention.head_count_kv"),
            "n_expert": g("expert_count"),
            "n_embd_head_k": g("attention.key_length"),
            "n_embd_head_v": g("attention.value_length"),
        }
        schema_path = os.path.join(repo_root, "tests", "snapshots", f"{slug}.schema")
        sh = schema_header(schema_path) if os.path.exists(schema_path) else {}
        nextn = first_scalar(merged.get(f"{arch}.nextn_predict_layers", 0), 0)
        if sh.get("n_layer") and sh["n_layer"] != meta["n_layer"]:
            print(f"NORM {name}: n_layer {meta['n_layer']} -> {sh['n_layer']} (nextn_predict_layers={nextn})")
            meta["n_layer"] = sh["n_layer"]
        nlayer = meta["n_layer"]
        norm = []
        dropped = 0
        for t in all_tensors:
            m = re.match(r"blk\.(\d+)\.", t["name"])
            if m and int(m.group(1)) >= nlayer:
                dropped += 1
                continue
            if ".nextn." in t["name"]:
                dropped += 1
                continue
            norm.append(t)
        meta["tensors"] = norm
        out_path = os.path.join(out_dir, f"{slug}.json")
        with open(out_path, "w") as f:
            json.dump(meta, f, separators=(",", ":"))
        print(f"WROTE {out_path} tensors={len(norm)} dropped={dropped}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
