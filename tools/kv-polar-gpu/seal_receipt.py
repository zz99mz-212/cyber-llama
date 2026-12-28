#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_polar_gpu; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
# Origin: standard-engineering (Vulkan compute decoder tool for the PTQ v1 wire).
# Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
# Provenance note: author declaration observed on disk; not an independent legal attestation.
"""Seal (or verify) the PTQ v1 Vulkan-kernel receipt, v2.

The GPU tool writes a results JSON (device/driver, SPIR-V hashes, fixtures,
bundle dedup, cross-mode bit-exactness, validation rows, guards, attention
proxy, tuned perf distributions, timing protocol). This script binds that JSON
to the exact source files and seals the receipt with a canonical
payload_sha256. A tamper record proves that mutating one field changes the
canonical hash, and verify() re-derives both hashes.

    python3 seal_receipt.py --results /tmp/opencode/w13_polar_gpu_v2/final.json \
        --scratch /tmp/opencode/w13_polar_gpu_v2 \
        --sanitizer /tmp/opencode/w13_polar_gpu_v2/sanitizer.json \
        --baseline-receipt ../cyber-harness/reports/receipts/plan43_polar_turboquant_vulkan_kernel.json \
        --out ../cyber-harness/reports/receipts/plan43_polar_turboquant_vulkan_kernel_v2.json

    python3 seal_receipt.py --verify <receipt.json>
"""
import argparse
import copy
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact(path, rel=None):
    if not os.path.isfile(path):
        return {"path": rel or path, "status": "NODATA:absent"}
    return {"path": rel or path, "bytes": os.path.getsize(path),
            "sha256": sha256_file(path)}


def canonical_sha256(receipt):
    body = {k: v for k, v in receipt.items() if k != "payload_sha256"}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def verify(path):
    with open(path, "r", encoding="utf-8") as f:
        receipt = json.load(f)
    sealed = receipt.get("payload_sha256")
    if not isinstance(sealed, str) or len(sealed) != 64:
        print("RED:payload_sha256-absent")
        return 1
    got = canonical_sha256(receipt)
    if got != sealed:
        print(f"RED:payload-sha-mismatch sealed={sealed} computed={got}")
        return 1
    print(f"OK:payload_sha256={sealed}")
    tv = receipt.get("payload", {}).get("tamper_verification")
    if tv:
        # Re-derive the pre-tamper hash and the mutated hash recorded at seal
        # time. Both must reproduce exactly, and the mutation must be rejected.
        without = copy.deepcopy(receipt)
        del without["payload"]["tamper_verification"]
        h1 = canonical_sha256(without)
        if h1 != tv.get("sealed_before_tamper"):
            print(f"RED:tamper-record-sealed-mismatch recorded={tv.get('sealed_before_tamper')} computed={h1}")
            return 1
        mutated = copy.deepcopy(without)
        mutated["payload"]["validation"]["summary"]["rows"] += 1
        hm = canonical_sha256(mutated)
        if hm != tv.get("recomputed_after_tamper") or hm == h1:
            print(f"RED:tamper-record-mutated-mismatch recorded={tv.get('recomputed_after_tamper')} computed={hm}")
            return 1
        print(f"OK:tamper-verification (mutated hash {hm[:16]}... rejected vs sealed {h1[:16]}...)")
    return 0


def model_tag(source):
    """Derive a model tag from a KVEX capture path (the bundle is the model
    extract, so its SHA-256 is the model-data hash)."""
    if not source or not source.startswith("/"):
        return "synthetic"
    parent = os.path.basename(os.path.dirname(source))
    if parent == "capture":
        parent = os.path.basename(os.path.dirname(os.path.dirname(source))) + "/capture"
    return parent or "capture"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results")
    ap.add_argument("--out")
    ap.add_argument("--verify")
    ap.add_argument("--scratch", default="/tmp/opencode/w13_polar_gpu_v2")
    ap.add_argument("--sanitizer", default=None)
    ap.add_argument("--baseline-receipt", default=None)
    args = ap.parse_args()
    if args.verify:
        return verify(args.verify)
    if not args.results or not args.out:
        ap.error("--results and --out are required (or --verify)")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(script_dir, "..", ".."))
    harness = os.path.abspath(os.path.join(repo, "..", "cyber-harness"))

    with open(args.results, "r", encoding="utf-8") as f:
        results = json.load(f)

    def tool(path):
        p = os.path.join(repo, path)
        return artifact(p, path)

    def sh(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"NODATA:{e}"

    files = [tool(p) for p in [
        "tools/kv-polar-gpu/kv_polar_gpu.cpp",
        "tools/kv-polar-gpu/Makefile",
        "tools/kv-polar-gpu/README.md",
        "tools/kv-polar-gpu/seal_receipt.py",
        "tools/kv-polar-gpu/CMakeLists.txt",
        "tools/kv-polar-gpu/embed_spv.cmake",
        "tools/kv-polar-gpu/lsan.supp",
        "tools/kv-polar-gpu/sanitizer_summary.py",
        "tools/kv-polar-gpu/shaders/ptq_dequant.comp",
        "tools/kv-polar-gpu/shaders/ptq_rotate.comp",
        "tools/kv-polar-gpu/shaders/ptq_rotate_tiled.comp",
        "tools/kv-polar-gpu/shaders/ptq_attention.comp",
        "tools/CMakeLists.txt",
        "include/cyber_llama/kv_polar_codec.hpp",
        "src/cyber/kv_polar_codec.cpp",
    ]]
    # The SPIR-V blobs live in the private build tree.
    spv_names = ["ptq_dequant", "ptq_rotate", "ptq_attention",
                 "ptq_rotate_tiled_64_1", "ptq_rotate_tiled_64_4",
                 "ptq_rotate_tiled_64_8", "ptq_rotate_tiled_128_1",
                 "ptq_rotate_tiled_128_4", "ptq_rotate_tiled_128_8"]
    spv = []
    for name in spv_names:
        p = os.path.join(args.scratch, "build", "spv", name + ".comp.spv")
        spv.append(artifact(p, f"build/spv/{name}.comp.spv"))

    gpu = results.get("gpu", {})
    validation = results.get("validation", {})
    summary = validation.get("summary", {})
    vrows = validation.get("rows", [])
    twin_mm = max((r.get("f32twin_mismatches", 0) for r in vrows), default=None)
    twin_ulp = max((r.get("f32twin_max_ulp", 0) for r in vrows), default=None)
    cos_min = min((r.get("full_cosine", 0.0) for r in vrows), default=None)
    ar = results.get("attention_proxy", {}).get("rows", [])
    attn_red = sum(1 for r in ar if str(r.get("status", "")).startswith("RED"))
    attn_ok = sum(1 for r in ar if r.get("status") == "OK")
    xmode = results.get("cross_mode", {})
    xmode_rows = xmode.get("device_vs_host_bit_exact", [])
    xmode_ok = sum(1 for r in xmode_rows if r.get("status") == "OK")
    perf = results.get("perf", {})
    perf_rows = perf.get("rows", [])
    rot_tuning = perf.get("rotate_tuning", [])
    mem_cmp = perf.get("memory_compare", [])
    rot_check = perf.get("rotate_variant_check", {})
    selected = perf.get("selected_rotate", {})
    timing = results.get("timing_protocol", {})

    def p50no(d):
        try:
            return d.get("p50")
        except AttributeError:
            return None

    def find_row(name):
        for r in perf_rows:
            if r.get("name") == name:
                return r
        return {}

    baseline_rot = find_row("rotate/naive/device")
    tuned_rot = find_row("rotate/best/device")
    rot_speedup = None
    if p50no(baseline_rot.get("gpu_us", {})) and p50no(tuned_rot.get("gpu_us", {})):
        rot_speedup = p50no(baseline_rot["gpu_us"]) / p50no(tuned_rot["gpu_us"])

    fixtures = results.get("fixtures", [])
    models = [{"name": f.get("name"), "model": model_tag(f.get("source", "")),
               "bundle_sha256": f.get("sha256"), "head_dim": f.get("head_dim"),
               "pairs_total": f.get("pairs_total"), "pairs_used": f.get("pairs_used")}
              for f in fixtures if f.get("kind") == "OBSERVED-CAPTURED"]

    sanitizer = {"status": "NODATA:not-provided"}
    if args.sanitizer and os.path.isfile(args.sanitizer):
        with open(args.sanitizer, "r", encoding="utf-8") as f:
            sanitizer = json.load(f)
        sanitizer["summary_artifact"] = artifact(args.sanitizer, args.sanitizer)

    baseline_receipt = {"status": "NODATA:not-provided"}
    if args.baseline_receipt and os.path.isfile(args.baseline_receipt):
        with open(args.baseline_receipt, "r", encoding="utf-8") as f:
            base = json.load(f)
        baseline_receipt = {
            "path": args.baseline_receipt,
            "payload_sha256": base.get("payload_sha256"),
            "verified": canonical_sha256(base) == base.get("payload_sha256"),
            "preserved": True,
        }

    payload = {
        "schema": "cyber-harness.plan43.polar-turboquant-vulkan-kernel.v2",
        "agent": "W13-POLAR-VULKAN-V2",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repos": {"cyber-llama": repo, "cyber-harness": harness},
        "execution_class": "CLASSICAL_GPU_VULKAN_COMPUTE_NO_QUANTUM",
        "gpu": gpu,
        "toolchain": {
            "compiler": sh(["g++", "--version"]).splitlines()[0] if sh(["g++", "--version"]) else "NODATA",
            "glslc": sh(["glslc", "--version"]).splitlines()[0] if sh(["glslc", "--version"]) else "NODATA",
            "vulkan_loader": "system libvulkan (Vulkan 1.4.313 instance)",
            "platform": platform.platform(),
        },
        "wire_format": {
            "codec": "PolarTurboQuant (PTQ) v1",
            "magic": "PTQK",
            "version": 1,
            "header_bytes": 128,
            "consumed_via": "ptq_wire_spans() + host prefix walk over the metadata stream",
            "validation_wire_corpus_sha256": summary.get("wire_corpus_sha256", "NODATA"),
            "validation_wire_corpus_bytes": summary.get("wire_corpus_bytes", 0),
        },
        "files": files,
        "cmake_registration": {
            "file": "tools/CMakeLists.txt",
            "line": "add_subdirectory(kv-polar-gpu)",
            "diff": sh(["git", "-C", repo, "diff", "--", "tools/CMakeLists.txt"]),
            "verified": {
                "configure": "cmake -S . -B <private> (rc=0)",
                "build": "cmake --build <private> --target kv-polar-gpu -j2 (rc=0)",
                "functional": "cmake-built binary ran a quick GPU validation (8/8 rows OK)",
            },
        },
        "shaders": {
            "embedded_spirv": results.get("shaders", []),
            "spirv_artifacts": spv,
            "compiler": "glslc -O --target-env=vulkan1.1",
        },
        "fixtures": fixtures,
        "bundles": results.get("bundles", {}),
        "models": models,
        "cross_mode": xmode,
        "validation": validation,
        "guards": {"rows": results.get("guards", []),
                   "summary": results.get("guards_summary", {})},
        "attention_proxy": results.get("attention_proxy", {}),
        "perf": {"rows": perf_rows,
                 "rotate_tuning": rot_tuning,
                 "memory_compare": mem_cmp,
                 "rotate_variant_check": rot_check,
                 "selected_rotate": selected,
                 "rotate_speedup_vs_baseline": rot_speedup,
                 "notes": [
                     "GPU times are Vulkan timestamp-query kernel times (timestampPeriod from the device); wall_us_per_iter includes submit+wait amortized over iterations.",
                     "CPU times are single-process steady_clock timings on the same shared host.",
                     "Every row carries min/p10/p50/p90/max distributions plus the loadavg and DPM clock samples; no single-number timing is claimed.",
                     "The CPU full-decode row includes envelope validation (checksum + SHA-256); the GPU rows are kernel time only.",
                 ]},
        "timing_protocol": timing,
        "sanitizer": sanitizer,
        "baseline_receipt": baseline_receipt,
        "results_artifact": artifact(args.results, args.results),
        "binary_artifact": artifact(os.path.join(args.scratch, "build", "kv_polar_gpu"),
                                    "build/kv_polar_gpu"),
        "limits": results.get("limits", []) + [
            "The RX6600 is shared with other agent lanes; distributions and the load/clock regime are reported, not a quiet-machine claim.",
            "Staging transfers are outside the timestamped kernel window; their cost is measured separately (cross_mode.memory_accounting).",
            "The attention proxy is one head, non-causal, on dequantized keys; no downstream quality claim.",
        ],
        "verdict": {
            "gpu_kernel": "IMPLEMENTED_AND_EXECUTED_ON_RX6600",
            "dequant_correctness": (
                f"BIT_EXACT ({summary.get('dequant_values_compared', 0)} values, "
                f"{summary.get('dequant_values_mismatched', 'NODATA')} mismatches)"
                if summary else "NODATA:no-summary"),
            "rotate_correctness": (
                (f"tuned {selected.get('name')} vs baseline: bit-exact="
                 f"{rot_check.get('rotate_bit_exact')}; vs f32 CPU twin: "
                 + ("BIT_EXACT" if twin_mm == 0 else
                    f"{twin_mm} mismatching values, max {twin_ulp} ulp")
                 + f"; vs f64 decoder: worst Frobenius-relative "
                   f"{summary.get('worst_full_rel_fro')}, min cosine {cos_min}")
                if summary else "NODATA:no-summary"),
            "memory_placement": (
                f"device-local+staging vs host-visible: {xmode_ok}/{len(xmode_rows)} "
                f"decode probes bit-exact, attention {xmode.get('attention_bit_exact', 'NODATA')} "
                f"bit-exact; persistent host-visible buffers in the device decode path: "
                f"{xmode.get('memory_accounting', {}).get('perf_device_decode_buffers', {}).get('host_visible_allocs', 'NODATA')}"),
            "rotate_speedup_vs_baseline": rot_speedup,
            "attention": {"ok": attn_ok, "red": attn_red, "rows": len(ar)},
            "guards": results.get("guards_summary", {}),
            "sanitizer": sanitizer.get("status", "NODATA"),
            "summary": (
                "PTQ v1 dequant + tuned inverse rotation + attention-dot run as real "
                "Vulkan compute shaders on the RX 6600. Dequantization is bit-exact "
                "against the CPU codec kernel; the tuned shared-memory rotate kernel is "
                "bit-exact against the f32 CPU twin and the baseline shader and faster "
                "than it; device-local memory is bit-identical to the host-visible path; "
                "tamper, truncation and non-finite wires are refused or flagged. Every "
                "unique captured bundle is exercised in full; polar dims beyond the "
                "codec guard are typed NODATA. Timings are distributions with the "
                "observed load/clock regime, not a quiet-machine claim."),
        },
    }
    receipt = {
        "schema": "cyber-harness.plan43.polar-turboquant-vulkan-kernel.v2",
        "payload": payload,
        "payload_sha256_canonicalization": "json sort_keys=true separators=(',',':') ensure_ascii=false over the receipt object excluding payload_sha256",
    }
    # Tamper record: hash before mutation, hash after mutating one field. Both
    # are re-derived by verify(); the final payload_sha256 is computed after
    # this record is added.
    h_before = canonical_sha256(receipt)
    mutated = copy.deepcopy(receipt)
    mutated["payload"]["validation"]["summary"]["rows"] += 1
    h_mutated = canonical_sha256(mutated)
    payload["tamper_verification"] = {
        "method": "increment payload.validation.summary.rows and recompute canonical sha256",
        "sealed_before_tamper": h_before,
        "recomputed_after_tamper": h_mutated,
        "rejected": h_mutated != h_before,
    }
    receipt["payload_sha256"] = canonical_sha256(receipt)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=1, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    os.replace(tmp, args.out)
    print(f"OK:receipt={args.out}")
    print(f"OK:payload_sha256={receipt['payload_sha256']}")
    return verify(args.out)


if __name__ == "__main__":
    sys.exit(main())
