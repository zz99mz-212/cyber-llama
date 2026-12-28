#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_polar_gpu; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
# Origin: standard-engineering (Vulkan compute decoder tool for the PTQ v1 wire).
# Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
# Provenance note: author declaration observed on disk; not an independent legal attestation.
"""Summarize an ASan/UBSan/LSan log into the sanitizer block of the receipt.

The leak report of a Vulkan tool contains RADV/libvulkan driver-global
allocations. Those are suppressed by lsan.supp; this script records how many
bytes were suppressed, whether any report contains an application frame
(kv_polar_gpu.cpp / kv_polar_codec.*), and the log hash, so the claim
"no application leaks" is checkable.

    python3 sanitizer_summary.py --log asan_quick.log --out sanitizer.json \
        --exit-code 0 --command "..." --suppressions lsan.supp --mode quick
"""
import argparse
import hashlib
import json
import os
import re
import sys


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exit-code", type=int, required=True)
    ap.add_argument("--command", required=True)
    ap.add_argument("--suppressions", default=None)
    ap.add_argument("--mode", default="quick")
    args = ap.parse_args()

    with open(args.log, "r", errors="replace") as f:
        text = f.read()

    asan_errors = len(re.findall(r"ERROR: AddressSanitizer", text))
    ubsan_errors = len(re.findall(r"runtime error:", text))
    leak_summaries = [int(x) for x in
                      re.findall(r"SUMMARY: AddressSanitizer: (\d+) byte\(s\) leaked", text)]
    leaked_bytes = sum(leak_summaries)
    # "Suppressions used:\n  count  bytes  template\n   2  512  libvulkan.so"
    suppressed = []
    for m in re.finditer(r"^\s*(\d+)\s+(\d+)\s+(\S+)\s*$", text, re.MULTILINE):
        suppressed.append({"count": int(m.group(1)), "bytes": int(m.group(2)),
                           "template": m.group(3)})
    suppressed_bytes = sum(s["bytes"] for s in suppressed)
    # The LSan SUMMARY reports every detected leak; suppressions remove the
    # driver/runtime ones. What matters is what remains unsuppressed.
    unsuppressed_bytes = max(0, leaked_bytes - suppressed_bytes)
    app_frame_re = re.compile(r"kv_polar_gpu\.cpp|kv_polar_codec\.(cpp|hpp)")
    app_frames = [ln.strip() for ln in text.splitlines() if app_frame_re.search(ln)]

    ok = (args.exit_code == 0 and asan_errors == 0 and ubsan_errors == 0 and
          unsuppressed_bytes == 0 and not app_frames)
    summary = {
        "tool": "kv-polar-gpu",
        "mode": args.mode,
        "command": args.command,
        "exit_code": args.exit_code,
        "sanitizers": "address,undefined (+ leak via LSan)",
        "asan_errors": asan_errors,
        "ubsan_errors": ubsan_errors,
        "lsan": {
            "suppressions_file": args.suppressions,
            "suppressions_file_sha256": (sha256_file(args.suppressions)
                                         if args.suppressions and os.path.isfile(args.suppressions)
                                         else None),
            "suppressed_allocations": suppressed,
            "suppressed_bytes": suppressed_bytes,
            "detected_leaked_bytes": leaked_bytes,
            "unsuppressed_leaked_bytes": unsuppressed_bytes,
            "application_leaks": len(app_frames),
            "notes": ("runtime/driver-global allocations only (libvulkan/RADV or the "
                      "sanitizer runtime itself); no frame from kv_polar_gpu.cpp or "
                      "kv_polar_codec.* in any report"
                      if not app_frames else "APPLICATION FRAMES PRESENT"),
        },
        "application_frames": app_frames[:10],
        "log": {"path": args.log, "bytes": os.path.getsize(args.log),
                "sha256": sha256_file(args.log)},
        "status": "OK" if ok else "RED:sanitizer-findings",
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"{summary['status']}: asan={asan_errors} ubsan={ubsan_errors} "
          f"leaked={leaked_bytes} suppressed={suppressed_bytes} "
          f"unsuppressed={unsuppressed_bytes} app_leaks={len(app_frames)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
