#!/usr/bin/env python3
"""cyber_llama_autodial.py - deterministic runtime dialer for cyber-llama server.

Reads the model GGUF header (stdlib only), measured host/GPU state from sysfs and
optional exact memory-breakdown output from llama-fit-params, then selects
n_gpu_layers / context / parallel slots / batch / ubatch / KV type / threads
inside a VRAM reserve envelope. It never launches a server and never invents
a measurement: when an input is missing the affected field is recorded as
NODATA and the caller can fall back to its static launcher defaults.

Usage:
  cyber_llama_autodial.py --model model.gguf [--json|--shell]

The caller (launch_cyber_llama_server.sh) applies explicit CLI overrides on top
of the returned values and persists the JSON profile for receipts.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

PROFILE_SCHEMA = "cyber_llama.runtime_autodial.v1"
GGUF_MAGIC = b"GGUF"
MIB = 1024 * 1024


# ---------------------------------------------------------------------------
# GGUF header parser (metadata only; streams past tokenizer/array values)
# ---------------------------------------------------------------------------
class GGUFError(RuntimeError):
    pass


def _read_exact(fh, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise GGUFError("truncated-gguf")
    return data


def _read_u32(fh) -> int:
    return struct.unpack("<I", _read_exact(fh, 4))[0]


def _read_u64(fh) -> int:
    return struct.unpack("<Q", _read_exact(fh, 8))[0]


def _read_string(fh, version: int) -> bytes:
    n = _read_u32(fh) if version == 1 else _read_u64(fh)
    if n > 64 * MIB:
        raise GGUFError("string-too-large")
    return _read_exact(fh, n)


_SCALAR_SIZE = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}
_SCALAR_FMT = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<B",
    10: "<Q",
    11: "<q",
    12: "<d",
}


def _skip_value(fh, vtype: int, version: int) -> None:
    if vtype in _SCALAR_SIZE:
        fh.seek(_SCALAR_SIZE[vtype], os.SEEK_CUR)
        return
    if vtype == 8:  # STRING
        n = _read_u32(fh) if version == 1 else _read_u64(fh)
        fh.seek(n, os.SEEK_CUR)
        return
    if vtype == 9:  # ARRAY
        elem_type = _read_u32(fh)
        count = _read_u64(fh)
        if elem_type in _SCALAR_SIZE:
            fh.seek(count * _SCALAR_SIZE[elem_type], os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(fh, elem_type, version)
        return
    raise GGUFError("unknown-gguf-value-type:%d" % vtype)


def _read_allowed_value(fh, vtype: int, version: int):
    """Return scalar/string values we care about; skip large arrays with a marker."""
    if vtype in _SCALAR_FMT:
        size = _SCALAR_SIZE[vtype]
        return struct.unpack(_SCALAR_FMT[vtype], _read_exact(fh, size))[0]
    if vtype == 8:
        raw = _read_string(fh, version)
        if len(raw) > 4096:
            return raw[:200].decode("utf-8", "replace") + "...<truncated>"
        return raw.decode("utf-8", "replace")
    if vtype == 9:
        # Keep small scalar arrays (some architectures store per-layer head
        # counts); skip big tokenizer arrays without materialising them.
        elem_type = _read_u32(fh)
        count = _read_u64(fh)
        if elem_type in _SCALAR_FMT and count <= 4096:
            out = []
            for _ in range(count):
                out.append(struct.unpack(_SCALAR_FMT[elem_type],
                                         _read_exact(fh, _SCALAR_SIZE[elem_type]))[0])
            return out
        if elem_type in _SCALAR_SIZE:
            fh.seek(count * _SCALAR_SIZE[elem_type], os.SEEK_CUR)
        elif elem_type == 8:
            for _ in range(count):
                n = _read_u32(fh) if version == 1 else _read_u64(fh)
                fh.seek(n, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(fh, elem_type, version)
        return None
    raise GGUFError("unknown-gguf-value-type:%d" % vtype)


def parse_gguf_metadata(path: Path) -> dict[str, Any]:
    """Read architecture/model metadata from a GGUF header, streaming arrays."""
    out: dict[str, Any] = {
        "valid": False,
        "error": None,
        "bytes": 0,
    }
    try:
        out["bytes"] = path.stat().st_size
        with path.open("rb") as fh:
            magic = _read_exact(fh, 4)
            if magic != GGUF_MAGIC:
                raise GGUFError("bad-magic")
            version = _read_u32(fh)
            if version < 1 or version > 3:
                raise GGUFError("unsupported-gguf-version:%d" % version)
            tensor_count = _read_u64(fh)
            kv_count = _read_u64(fh)
            if kv_count > 1_000_000 or tensor_count > 1_000_000:
                raise GGUFError("implausible-gguf-counts")
            values: dict[str, Any] = {}
            wanted_suffixes = (
                ".context_length", ".block_count", ".embedding_length",
                ".attention.head_count", ".attention.head_count_kv",
                ".attention.key_length", ".attention.value_length",
                ".attention.layer_indices", ".expert_count", ".name",
                ".file_type", ".vocab_size", ".rope.freq_base",
                ".attention.sliding_window", ".ssm.householder_count",
                ".ssm.inner_size", ".ssm.state_size", ".ssm.time_step_rank",
                ".ssm.group_count", ".ssm.conv_kernel",
                ".input_layer_count", ".recurrent_layer_count",
                ".output_layer_count", ".layer_pattern", ".num_loops",
                ".recurrent_kv_cache_mode",
            )
            for _ in range(kv_count):
                key = _read_string(fh, version).decode("utf-8", "replace")
                vtype = _read_u32(fh)
                keep = (
                    key in ("general.architecture", "general.name",
                            "general.basename", "general.context_length")
                    or any(key.endswith(sfx) for sfx in wanted_suffixes)
                )
                if keep:
                    values[key] = _read_allowed_value(fh, vtype, version)
                else:
                    _skip_value(fh, vtype, version)
            arch = str(values.get("general.architecture", "") or "")
            out.update({
                "valid": True,
                "version": version,
                "tensor_count": tensor_count,
                "metadata_count": kv_count,
                "architecture": arch,
                "name": values.get("general.name") or values.get("general.basename"),
                "context_length": values.get(f"{arch}.context_length",
                                             values.get("general.context_length")),
                "block_count": values.get(f"{arch}.block_count"),
                "embedding_length": values.get(f"{arch}.embedding_length"),
                "head_count": values.get(f"{arch}.attention.head_count"),
                "head_count_kv": values.get(f"{arch}.attention.head_count_kv"),
                "key_length": values.get(f"{arch}.attention.key_length"),
                "value_length": values.get(f"{arch}.attention.value_length"),
                "layer_indices": values.get(f"{arch}.attention.layer_indices"),
                "expert_count": values.get(f"{arch}.expert_count"),
                "sliding_window": values.get(f"{arch}.attention.sliding_window"),
                "ssm_householder_count": values.get(f"{arch}.ssm.householder_count"),
                "ssm_inner_size": values.get(f"{arch}.ssm.inner_size"),
                "ssm_state_size": values.get(f"{arch}.ssm.state_size"),
                "ssm_time_step_rank": values.get(f"{arch}.ssm.time_step_rank"),
                "ssm_group_count": values.get(f"{arch}.ssm.group_count"),
                "ssm_conv_kernel": values.get(f"{arch}.ssm.conv_kernel"),
                "input_layer_count": values.get(f"{arch}.input_layer_count"),
                "recurrent_layer_count": values.get(f"{arch}.recurrent_layer_count"),
                "output_layer_count": values.get(f"{arch}.output_layer_count"),
                "layer_pattern": values.get(f"{arch}.layer_pattern"),
                "num_loops": values.get(f"{arch}.num_loops"),
                "recurrent_kv_cache_mode": values.get(f"{arch}.recurrent_kv_cache_mode"),
                "metadata_keys_seen": sorted(values.keys()),
            })
    except (OSError, GGUFError, struct.error) as exc:
        out["error"] = f"{exc.__class__.__name__}:{exc}"
    return out


# ---------------------------------------------------------------------------
# Hardware detection (sysfs/procfs; typed NODATA when absent)
# ---------------------------------------------------------------------------
def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    t = _read_text(path)
    if t is None:
        return None
    try:
        return int(t, 0)
    except ValueError:
        return None


def detect_gpu() -> dict[str, Any]:
    info: dict[str, Any] = {
        "present": False,
        "state": "NODATA:gpu-absent",
        "devices": [],
    }
    drm = Path("/sys/class/drm")
    if not drm.is_dir():
        return info
    best = None
    for card in sorted(drm.glob("card[0-9]*")):
        dev = card / "device"
        vendor = _read_int(dev / "vendor")
        device = _read_int(dev / "device")
        total = _read_int(dev / "mem_info_vram_total")
        used = _read_int(dev / "mem_info_vram_used")
        if total is None and vendor is None:
            continue
        rec = {
            "card": card.name,
            "vendor_id": vendor,
            "device_id": device,
            "pci_id": (f"{vendor:04x}:{device:04x}"
                       if vendor is not None and device is not None else None),
            "vram_total_bytes": total,
            "vram_used_bytes": used,
            "is_amd": vendor == 0x1002,
            "is_rx6600": vendor == 0x1002 and device == 0x73FF,
        }
        hwmon_dir = None
        for hw in sorted(dev.glob("hwmon/hwmon*")):
            hwmon_dir = hw
            break
        if hwmon_dir is not None:
            rec["temp_edge_c"] = _optional_millideg(hwmon_dir / "temp1_input")
            rec["temp_junction_c"] = _optional_millideg(hwmon_dir / "temp3_input")
        info["devices"].append(rec)
        if total and (best is None or total > (best.get("vram_total_bytes") or 0)):
            best = rec
    if best is not None:
        info["present"] = True
        info["state"] = "MEASURED:sysfs"
        info.update(best)
    return info


def _optional_millideg(path: Path) -> float | None:
    v = _read_int(path)
    return round(v / 1000.0, 1) if v is not None else None


def detect_host() -> dict[str, Any]:
    out: dict[str, Any] = {
        "ram_total_bytes": None,
        "ram_available_bytes": None,
        "cpu_threads": os.cpu_count() or 1,
        "cpu_cores": None,
        "vulkan_icd_dir_present": Path("/usr/share/vulkan/icd.d").is_dir(),
    }
    meminfo = _read_text(Path("/proc/meminfo")) or ""
    for line in meminfo.splitlines():
        if line.startswith("MemTotal:"):
            out["ram_total_bytes"] = int(line.split()[1]) * 1024
        elif line.startswith("MemAvailable:"):
            out["ram_available_bytes"] = int(line.split()[1]) * 1024
    cores = set()
    cpu_root = Path("/sys/devices/system/cpu")
    if cpu_root.is_dir():
        for cpu in cpu_root.glob("cpu[0-9]*"):
            pkg = _read_int(cpu / "topology" / "physical_package_id")
            core = _read_int(cpu / "topology" / "core_id")
            if pkg is not None and core is not None:
                cores.add((pkg, core))
    out["cpu_cores"] = len(cores) if cores else out["cpu_threads"]
    return out


# ---------------------------------------------------------------------------
# Memory breakdown from llama-fit-params (exact measured estimate when present)
# ---------------------------------------------------------------------------
_FIT_LINE_RE = re.compile(
    r"Vulkan0\b.*?\|\s*(\d+)\s*=\s*(\d+)\s*\+\s*\(\s*(\d+)\s*=\s*(\d+)\s*\+\s*(\d+)\s*\+\s*(\d+)\)"
)


def query_fit_params(fit_bin: Path, model: Path, ctx: int, parallel: int,
                     batch: int, ubatch: int, kv_type: str) -> dict[str, Any] | None:
    if not fit_bin.is_file() or not os.access(fit_bin, os.X_OK):
        return None
    cmd = [
        str(fit_bin), "-m", str(model), "-fa", "on",
        "--cache-type-k", kv_type, "--cache-type-v", kv_type,
        "--parallel", str(parallel), "-b", str(batch), "-ub", str(ubatch),
        "-c", str(ctx), "--fit-print", "on",
    ]
    env = os.environ.copy()
    env.setdefault("GGML_VK_VISIBLE_DEVICES", "0")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45, env=env)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    text = proc.stdout + "\n" + proc.stderr
    for line in text.splitlines():
        m = _FIT_LINE_RE.search(line)
        if m:
            total_mib, free_mib, self_mib, model_mib, context_mib, compute_mib = map(int, m.groups())
            return {
                "total_mib": total_mib,
                "free_mib": free_mib,
                "self_mib": self_mib,
                "model_mib": model_mib,
                "context_mib": context_mib,
                "compute_mib": compute_mib,
                "probe_ctx": ctx,
                "probe_parallel": parallel,
                "probe_batch": batch,
                "probe_ubatch": ubatch,
                "source": "llama-fit-params:--fit-print",
            }
    return None


def _dory2_analytic(gguf: dict[str, Any], kv_type: str) -> dict[str, Any]:
    """Architecture-aware fallback for Dory 2.0 (hybrid looped Mamba/GDN)."""
    arch = str(gguf.get("architecture") or "")
    head_count = gguf.get("head_count") or 24
    embd = gguf.get("embedding_length") or 3072
    key_len = gguf.get("key_length") or max(1, int(embd) // max(1, int(head_count)))
    val_len = gguf.get("value_length") or key_len
    head_kv = gguf.get("head_count_kv")
    nk = int(head_kv) if isinstance(head_kv, int) and head_kv > 0 else 8
    pattern = gguf.get("layer_pattern")
    n_input = int(gguf.get("input_layer_count") or 14)
    n_rec = int(gguf.get("recurrent_layer_count") or 24)
    n_out = int(gguf.get("output_layer_count") or 14)
    loops = int(gguf.get("num_loops") or 1)
    mode = str(gguf.get("recurrent_kv_cache_mode") or "per_loop")
    if isinstance(pattern, str) and len(pattern) >= n_input + n_rec + n_out:
        pat_in = pattern[:n_input]
        pat_rec = pattern[n_input:n_input + n_rec]
        pat_out = pattern[n_input + n_rec:n_input + n_rec + n_out]
        star_in, star_rec, star_out = pat_in.count("*"), pat_rec.count("*"), pat_out.count("*")
        m_in, m_rec, m_out = pat_in.count("M"), pat_rec.count("M"), pat_out.count("M")
        if mode == "last_loop":
            attn_layers = star_in + star_rec + star_out
        else:
            attn_layers = star_in + star_rec * loops + star_out
        recr_layers = m_in + m_rec * loops + m_out
    else:
        attn_layers = max(1, int(gguf.get("block_count") or 1) // 3)
        recr_layers = max(1, int(gguf.get("block_count") or 1) * 2 // 3)
    per_elem = 1.0 if kv_type == "q8_0" else 2.0
    kv_bytes_per_token = attn_layers * nk * (int(key_len) + int(val_len)) * per_elem * 1.05
    # Fixed recurrent state memory (r + s, F32) per logical recurrent layer.
    sk = int(gguf.get("ssm_state_size") or 64)
    inner = int(gguf.get("ssm_inner_size") or int(embd))
    m_house = int(gguf.get("ssm_householder_count") or 3)
    group = int(gguf.get("ssm_group_count") or 8)
    d_conv = int(gguf.get("ssm_conv_kernel") or 4)
    conv_dim = m_house * inner + (m_house + 1) * group * sk
    state_floats = sk * inner
    conv_floats = max(0, d_conv - 1) * conv_dim
    fixed_mib = recr_layers * (state_floats + conv_floats) * 4.0 / MIB
    return {
        "context_mib_per_token": kv_bytes_per_token / MIB,
        "fixed_mib": fixed_mib,
        "compute_mib": 160 if recr_layers <= 32 else 256,
        "source": f"analytic-gguf-fallback:{arch}",
    }


def analytic_estimate(gguf: dict[str, Any], kv_type: str) -> dict[str, Any] | None:
    """Conservative fallback estimate when llama-fit-params is unavailable."""
    size = gguf.get("bytes") or 0
    block_count = gguf.get("block_count")
    if not size or not isinstance(block_count, int) or block_count <= 0:
        return None
    # Weights: include a small overhead (output/embedding buffers).
    model_mib = int(size / MIB * 1.05) + 64
    arch = str(gguf.get("architecture") or "")
    if arch == "dory2":
        d = _dory2_analytic(gguf, kv_type)
        return {
            "model_mib": model_mib,
            "context_mib_per_token": d["context_mib_per_token"],
            "fixed_mib": d["fixed_mib"],
            "compute_mib": d["compute_mib"],
            "source": d["source"],
        }
    head_kv = gguf.get("head_count_kv")
    if isinstance(head_kv, list):
        attn_layers = len(head_kv)
        kv_heads_total = sum(int(x) for x in head_kv)
    else:
        attn_layers = block_count
        kv_heads_total = (int(head_kv) if isinstance(head_kv, int) else 8) * block_count
    head_count = gguf.get("head_count")
    embd = gguf.get("embedding_length")
    key_len = gguf.get("key_length")
    val_len = gguf.get("value_length")
    if not (isinstance(key_len, int) and isinstance(val_len, int)):
        if isinstance(head_count, int) and head_count > 0 and isinstance(embd, int):
            key_len = val_len = max(1, embd // head_count)
        else:
            key_len = val_len = 64
    per_elem = 1.0 if kv_type == "q8_0" else 2.0
    # K + V bytes per token; 1.05 safety factor for block alignment.
    kv_bytes_per_token = kv_heads_total * (key_len + val_len) * per_elem * 1.05
    return {
        "model_mib": model_mib,
        "context_mib_per_token": kv_bytes_per_token / MIB,
        "fixed_mib": 0.0,
        "compute_mib": 160 if block_count <= 32 else 256,
        "source": "analytic-gguf-fallback",
    }


_HYBRID_ARCHS = {
    "dory2", "lfm2", "lfm2moe", "nemotron_h", "nemotron_h_moe",
    "qwen3next", "qwen35", "qwen35moe", "kimi_linear",
    "mamba", "mamba2", "jamba", "falcon_h1", "plamo2", "granite_hybrid",
}


def is_hybrid_gguf(gguf: dict[str, Any]) -> bool:
    arch = str(gguf.get("architecture") or "").lower()
    if arch in _HYBRID_ARCHS:
        return True
    if gguf.get("ssm_inner_size") or gguf.get("layer_pattern"):
        return True
    head_kv = gguf.get("head_count_kv")
    if isinstance(head_kv, list) and any(int(x) == 0 for x in head_kv):
        return True
    return False


# ---------------------------------------------------------------------------
# Dialer
# ---------------------------------------------------------------------------
def _round_down_ctx(v: int) -> int:
    if v >= 8192:
        return (v // 1024) * 1024
    return (v // 256) * 256


def autodial(args: argparse.Namespace) -> dict[str, Any]:
    model = Path(args.model)
    gguf = parse_gguf_metadata(model) if model.is_file() else {
        "valid": False, "error": "model-file-missing", "bytes": 0,
    }
    gpu = detect_gpu()
    host = detect_host()
    nodata: list[str] = []
    rationale: list[str] = []

    n_ctx_train = gguf.get("context_length") if gguf.get("valid") else None
    if not isinstance(n_ctx_train, int) or n_ctx_train <= 0:
        # fit-print at -c 0 can still resolve from model; mark NODATA
        nodata.append("NODATA:gguf-context-length")
        n_ctx_train = 0
    if not gguf.get("valid"):
        nodata.append("NODATA:gguf:" + str(gguf.get("error")))

    kv_type = args.kv_type
    if kv_type == "auto":
        kv_type = "q8_0"

    # Tuned policy constants grounded in RX6600 autotune/longctx receipts:
    # b1024/ub256 replicated best at 1k..64k, q8_0 KV + FA on; decode t4
    # inside one CCX, prefill t8. Non-RX6600 gets conservative CPU-derived
    # thread counts and the same shape-safe defaults.
    physical = host.get("cpu_cores") or host.get("cpu_threads") or 1
    threads_decode = args.threads or min(4, physical)
    threads_batch = args.threads_batch or min(8, physical)
    if args.threads:
        threads_decode = args.threads
    if args.threads_batch:
        threads_batch = args.threads_batch

    is_rx6600 = bool(gpu.get("is_rx6600"))
    batch = args.batch or (1024 if is_rx6600 else 512)
    ubatch = args.ubatch or (256 if is_rx6600 else 128)
    if ubatch > batch:
        ubatch = batch

    preferred_parallel = args.prefer_parallel
    if args.workload == "long_context":
        preferred_parallel = min(preferred_parallel, 2)
    elif args.workload == "batch":
        preferred_parallel = min(args.max_parallel, max(preferred_parallel, 8))
    preferred_parallel = max(1, min(preferred_parallel, args.max_parallel))
    min_slot_ctx = int(getattr(args, "min_slot_ctx", 32768))
    if min_slot_ctx < 1:
        min_slot_ctx = 32768

    reserve_mib = args.reserve_mib
    gpu_free_mib = None
    if gpu.get("present") and isinstance(gpu.get("vram_total_bytes"), int):
        used = gpu.get("vram_used_bytes")
        free_b = gpu["vram_total_bytes"] - used if isinstance(used, int) else None
        if isinstance(free_b, int) and free_b > 0:
            gpu_free_mib = free_b // MIB
        else:
            nodata.append("NODATA:vram-used-unreadable")
    else:
        nodata.append("NODATA:gpu-sysfs")

    # Calibrate memory with llama-fit-params when available; this is a
    # no-allocation breakdown printed by the installed cyber-llama tool.
    # A second probe separates fixed recurrent/state memory from per-token KV
    # memory (hybrid models would otherwise be under-estimated at short ctx).
    fit_bin = Path(args.fit_bin)
    fit: dict[str, Any] | None = None
    fit_cal: dict[str, Any] | None = None
    fixed_mib = 0.0
    cal_ctx: int | None = None
    probe_ctx = n_ctx_train if n_ctx_train >= 512 else 4096
    # Cap the probe at a reasonable size if a model claims an enormous context.
    if probe_ctx > 262144:
        probe_ctx = 262144
    if gpu.get("present"):
        fit = query_fit_params(fit_bin, model, probe_ctx, preferred_parallel,
                               batch, ubatch, kv_type)
        if fit is None and probe_ctx != 4096:
            fit = query_fit_params(fit_bin, model, 4096, preferred_parallel,
                                   batch, ubatch, kv_type)
            if fit is not None:
                # linear scale from the 4096 probe to the model context
                probe_ctx = 4096

    analytic = analytic_estimate(gguf, kv_type) if gpu.get("present") else None
    if fit is not None:
        model_mib = fit["model_mib"]
        compute_mib = fit["compute_mib"]
        fit_free_mib = fit["free_mib"]
        ctx_mib_per_token = (fit["context_mib"] / float(probe_ctx)) if probe_ctx > 0 else 0.0
        memory_source = fit["source"]
        # Calibrate fixed memory with a second smaller probe when possible.
        cal_ctx = 4096 if probe_ctx > 4096 else max(512, probe_ctx // 2)
        if probe_ctx > cal_ctx:
            fit_cal = query_fit_params(fit_bin, model, cal_ctx, preferred_parallel,
                                       batch, ubatch, kv_type)
        if fit_cal is not None and cal_ctx is not None and probe_ctx > cal_ctx:
            slope = (fit["context_mib"] - fit_cal["context_mib"]) / float(probe_ctx - cal_ctx)
            if slope < 0.0:
                slope = 0.0
            fixed_candidate = fit_cal["context_mib"] - slope * cal_ctx
            fixed_mib = fixed_candidate if fixed_candidate > 0.0 else 0.0
            ctx_mib_per_token = slope
            model_mib = max(fit["model_mib"], fit_cal["model_mib"])
            compute_mib = max(fit["compute_mib"], fit_cal["compute_mib"])
            fit_free_mib = min(fit["free_mib"], fit_cal["free_mib"])
            rationale.append(
                "memory_calibration: fixed=%.1fMiB slope=%.6fMiB/tok (ctx=%d..%d)" %
                (fixed_mib, ctx_mib_per_token, cal_ctx, probe_ctx))
        else:
            cal_ctx = None
            # Fallback to the analytic estimate for fixed state memory when the
            # architecture is known to keep recurrent state.
            if analytic is not None:
                fixed_mib = float(analytic.get("fixed_mib", 0.0) or 0.0)
        if gpu_free_mib is None:
            gpu_free_mib = fit_free_mib
        else:
            gpu_free_mib = min(gpu_free_mib, fit_free_mib)
        rationale.append("memory_breakdown=%s" % memory_source)
    elif analytic is not None:
        model_mib = analytic["model_mib"]
        compute_mib = analytic["compute_mib"]
        ctx_mib_per_token = analytic["context_mib_per_token"]
        fixed_mib = float(analytic.get("fixed_mib", 0.0) or 0.0)
        memory_source = analytic["source"]
        rationale.append("memory_breakdown=%s" % memory_source)
        nodata.append("NODATA:llama-fit-params-unavailable")
    else:
        model_mib = compute_mib = 0
        ctx_mib_per_token = 0.0
        memory_source = "NODATA:no-memory-model"
        nodata.append("NODATA:no-memory-model")

    selected: dict[str, Any] = {
        "ngl": 99,
        "ctx": n_ctx_train or 0,
        "parallel": preferred_parallel,
        "batch": batch,
        "ubatch": ubatch,
        "kv_type": kv_type,
        "flash_attn": True,
        "threads": threads_decode,
        "threads_batch": threads_batch,
        "vulkan_device": 0,
    }
    memory: dict[str, Any] = {
        "source": memory_source,
        "model_mib": model_mib,
        "compute_mib": compute_mib,
        "fixed_mib": round(fixed_mib, 1),
        "context_mib_per_token": round(ctx_mib_per_token, 6),
        "vram_free_mib": gpu_free_mib,
        "vram_reserve_mib": reserve_mib,
    }
    if cal_ctx is not None:
        memory["calibration_ctx"] = cal_ctx
        memory["probe_ctx"] = probe_ctx
    state = "OK:autodialed"
    ctx_cap = args.max_ctx if args.max_ctx and args.max_ctx > 0 else None
    target_full_ctx = n_ctx_train
    if ctx_cap:
        target_full_ctx = min(target_full_ctx, ctx_cap) if target_full_ctx else ctx_cap

    if not gpu.get("present") or not host.get("vulkan_icd_dir_present"):
        # CPU-only fallback (typed): no GPU layers, keep a conservative ctx.
        selected["ngl"] = 0
        selected["parallel"] = 1
        selected["ctx"] = min(target_full_ctx or args.min_ctx, max(args.min_ctx, min(8192, target_full_ctx or 8192)))
        selected["batch"] = min(selected["batch"], 512)
        selected["ubatch"] = min(selected["ubatch"], 128)
        state = "OK:cpu-only-fallback"
        rationale.append("no GPU/Vulkan -> CPU-only ngl=0")
        if not gpu.get("present"):
            nodata.append("NODATA:no-gpu")
    elif gpu_free_mib is None or (ctx_mib_per_token <= 0 and fixed_mib <= 0) or model_mib <= 0:
        state = "NODATA:insufficient-memory-inputs"
        nodata.append("NODATA:autodial-memory")
        selected["parallel"] = 1
        rationale.append("parallel=1: unknown memory inputs (conservative guard)")
    else:
        budget_mib = gpu_free_mib - reserve_mib
        if budget_mib <= 0:
            state = "NODATA:vram-reserve-exceeds-free"
            nodata.append("NODATA:vram-reserve-exceeds-free")
            selected["parallel"] = 1
            rationale.append("parallel=1: VRAM budget non-positive (conservative guard)")
        else:
            partial_offload = False
            blocks = gguf.get("block_count")
            blocks = blocks if isinstance(blocks, int) and blocks > 0 else 0
            # Try to keep full offload (partial offload is slower on this card).
            full_ctx = target_full_ctx if target_full_ctx > 0 else probe_ctx
            full_ctx_mib = fixed_mib + ctx_mib_per_token * full_ctx
            needed_full = model_mib + full_ctx_mib + compute_mib
            memory["full_ctx_needed_mib"] = round(needed_full, 1)
            memory["budget_mib"] = round(budget_mib, 1)
            if needed_full <= budget_mib and n_ctx_train > 0:
                selected["ctx"] = full_ctx
                selected["ngl"] = 99
                rationale.append(
                    "full-context fits: needs=%.1fMiB <= budget=%.1fMiB" %
                    (needed_full, budget_mib))
            else:
                avail_ctx = budget_mib - model_mib - fixed_mib - compute_mib
                if ctx_mib_per_token > 0:
                    max_ctx = int(avail_ctx / ctx_mib_per_token) if avail_ctx > 0 else 0
                    max_ctx = _round_down_ctx(max_ctx)
                else:
                    max_ctx = full_ctx if avail_ctx > 0 else 0
                if max_ctx >= args.min_ctx:
                    if ctx_cap:
                        max_ctx = min(max_ctx, ctx_cap)
                    selected["ctx"] = min(max_ctx, full_ctx)
                    selected["ngl"] = 99
                    rationale.append(
                        "context dialed to %d to fit budget %.1fMiB (reserve=%dMiB)" %
                        (selected["ctx"], budget_mib, reserve_mib))
                    if selected["ctx"] < full_ctx:
                        nodata.append("NODATA:context-reduced-from-%d-to-%d" %
                                      (full_ctx, selected["ctx"]))
                else:
                    # Not enough VRAM for full offload at min context; try
                    # partial offload based on per-layer estimate, else CPU.
                    min_ctx = args.min_ctx
                    if n_ctx_train > 0:
                        min_ctx = min(min_ctx, n_ctx_train)
                    # Keep partial-offload context usable but bounded.
                    min_ctx = max(512, min(min_ctx, 8192))
                    min_ctx_mib = fixed_mib + ctx_mib_per_token * min_ctx
                    avail_weights = budget_mib - min_ctx_mib - compute_mib
                    ngl = 0
                    if avail_weights > 0 and blocks > 0 and model_mib > 0:
                        ngl = int(blocks * (avail_weights / float(model_mib)))
                        ngl = max(0, min(blocks, ngl))
                    if ngl > 0:
                        selected["ngl"] = ngl
                        selected["ctx"] = min_ctx
                        selected["ubatch"] = min(selected["ubatch"], 128)
                        partial_offload = True
                        state = "OK:partial-offload-fallback"
                        rationale.append(
                            "partial offload ngl=%d/%d at min_ctx=%d (budget=%.1fMiB)" %
                            (ngl, blocks, min_ctx, budget_mib))
                        nodata.append("NODATA:partial-offload-slow-on-rx6600")
                    else:
                        selected["ngl"] = 0
                        selected["ctx"] = min_ctx
                        selected["parallel"] = 1
                        selected["ubatch"] = min(selected["ubatch"], 128)
                        state = "OK:cpu-only-fallback"
                        rationale.append("VRAM budget cannot fit any GPU layer at min_ctx")
                        nodata.append("NODATA:vram-budget-exhausted")

            # Choose parallel slots from headroom after the selected allocation.
            ctx_mib = fixed_mib + ctx_mib_per_token * max(1, selected["ctx"])
            if partial_offload and blocks > 0:
                eff_model_mib = model_mib * (selected["ngl"] / float(blocks))
                memory["offloaded_model_mib"] = round(eff_model_mib, 1)
                memory["cpu_offload_blocks"] = blocks - selected["ngl"]
            else:
                eff_model_mib = model_mib
            headroom = budget_mib - (eff_model_mib + ctx_mib + compute_mib)
            memory["headroom_after_mib"] = round(headroom, 1)
            if selected["ngl"] == 0 or partial_offload:
                # Partial/CPU offload must stay single-slot to avoid duplicated
                # recurrent/KV state above the measured VRAM budget.
                parallel = 1
                rationale.append(
                    "parallel=1 for %s offload (conservative guard)" %
                    ("partial" if partial_offload else "CPU"))
            else:
                # Full GPU offload with a known memory model. selected["ctx"]
                # is the shared total context across one unified KV allocation;
                # splitting it across parallel slots does not add total KV
                # memory. Pick as many equal slots as fit while each slot keeps
                # at least min_slot_ctx tokens:
                #   slots_by_ctx = max(1, selected_ctx // min_slot_ctx)
                #   per_slot_ctx = selected_ctx // parallel
                # Do not dial down to 1 just because headroom_after < 512 MiB;
                # total ctx memory is already inside the VRAM budget.
                slots_by_ctx = max(1, selected["ctx"] // min_slot_ctx)
                parallel = min(preferred_parallel, args.max_parallel, slots_by_ctx)
                rationale.append(
                    "parallel=%d from total_ctx=%d per_slot_ctx=%d "
                    "min_slot_ctx=%d (shared total context; slots_by_ctx=%d)" %
                    (parallel, selected["ctx"],
                     selected["ctx"] // max(1, parallel), min_slot_ctx,
                     slots_by_ctx))
            selected["parallel"] = max(1, min(parallel, args.max_parallel))
            if selected["parallel"] < preferred_parallel:
                rationale.append(
                    "parallel dialed %d->%d (total_ctx=%d per_slot_ctx=%d "
                    "min_slot_ctx=%d headroom=%.0fMiB)" %
                    (preferred_parallel, selected["parallel"], selected["ctx"],
                     selected["ctx"] // max(1, selected["parallel"]),
                     min_slot_ctx, headroom))
            per_slot_ctx = selected["ctx"] // max(1, selected["parallel"])
            if per_slot_ctx < min_slot_ctx:
                nodata.append(
                    "NODATA:per-slot-ctx-below-min-slot-ctx:%d<%d" %
                    (per_slot_ctx, min_slot_ctx))
            # Near-limit ubatch: use 128 when only a small headroom remains.
            if headroom < 512 and selected["ubatch"] > 128:
                selected["ubatch"] = 128
                rationale.append("ubatch reduced to 128 for low VRAM headroom")

    if selected["ctx"] <= 0:
        state = "NODATA:context-unresolved"
        nodata.append("NODATA:context-unresolved")

    profile = {
        "schema": PROFILE_SCHEMA,
        "state": state,
        "model": {
            "path": str(model),
            "name": gguf.get("name"),
            "architecture": gguf.get("architecture"),
            "bytes": gguf.get("bytes"),
            "n_ctx_train": n_ctx_train or None,
            "block_count": gguf.get("block_count"),
            "embedding_length": gguf.get("embedding_length"),
            "head_count": gguf.get("head_count"),
            "head_count_kv": gguf.get("head_count_kv"),
            "hybrid": is_hybrid_gguf(gguf),
            "layer_pattern": gguf.get("layer_pattern"),
            "num_loops": gguf.get("num_loops"),
            "recurrent_layer_count": gguf.get("recurrent_layer_count"),
            "recurrent_kv_cache_mode": gguf.get("recurrent_kv_cache_mode"),
            "ssm_householder_count": gguf.get("ssm_householder_count"),
            "gguf_valid": bool(gguf.get("valid")),
            "gguf_error": gguf.get("error"),
        },
        "hardware": {
            "gpu_present": bool(gpu.get("present")),
            "gpu_card": gpu.get("card"),
            "gpu_pci_id": gpu.get("pci_id"),
            "is_rx6600": is_rx6600,
            "vram_total_bytes": gpu.get("vram_total_bytes"),
            "vram_used_bytes": gpu.get("vram_used_bytes"),
            "temp_edge_c": gpu.get("temp_edge_c"),
            "temp_junction_c": gpu.get("temp_junction_c"),
            "cpu_cores": host.get("cpu_cores"),
            "cpu_threads": host.get("cpu_threads"),
            "ram_total_bytes": host.get("ram_total_bytes"),
            "ram_available_bytes": host.get("ram_available_bytes"),
            "vulkan_icd_dir_present": host.get("vulkan_icd_dir_present"),
        },
        "selected": selected,
        "memory": memory,
        "workload": args.workload,
        "rationale": rationale,
        "nodata": sorted(set(nodata)),
        "policy": {
            "reserve_mib": reserve_mib,
            "min_ctx": args.min_ctx,
            "min_slot_ctx": min_slot_ctx,
            "prefer_parallel": args.prefer_parallel,
            "max_parallel": args.max_parallel,
            "kv_type": kv_type,
            "preferred_full_offload": True,
            "tuned_defaults": "RX6600 autotune/longctx receipts: b1024/ub256, q8_0 KV + FA on, t4/tb8",
        },
        "producer": "scripts/cyber_llama_autodial.py",
    }
    if args.profile_out and state.startswith("OK"):
        try:
            out_path = Path(args.profile_out).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".runtime_profile.", dir=str(out_path.parent))
            with os.fdopen(fd, "w") as fh:
                json.dump(profile, fh, indent=2, sort_keys=True)
                fh.write("\n")
            os.replace(tmp, out_path)
            profile["profile_written"] = str(out_path)
        except OSError as exc:
            profile["nodata"].append("NODATA:profile-write:" + exc.__class__.__name__)
    return profile


def emit_shell(profile: dict[str, Any]) -> str:
    sel = profile.get("selected", {})
    ok = 1 if str(profile.get("state", "")).startswith("OK") else 0
    def q(v):
        return "'" + str(v).replace("'", "'\"'\"'") + "'"
    lines = [
        f"AUTODIAL_OK={ok}",
        f"AUTODIAL_STATE={q(profile.get('state', 'NODATA'))}",
        f"AUTODIAL_NGL={q(sel.get('ngl', 99))}",
        f"AUTODIAL_CTX={q(sel.get('ctx', 0))}",
        f"AUTODIAL_PARALLEL={q(sel.get('parallel', 4))}",
        f"AUTODIAL_BATCH={q(sel.get('batch', 512))}",
        f"AUTODIAL_UBATCH={q(sel.get('ubatch', 512))}",
        f"AUTODIAL_KV_TYPE={q(sel.get('kv_type', 'q8_0'))}",
        f"AUTODIAL_THREADS={q(sel.get('threads', 4))}",
        f"AUTODIAL_THREADS_BATCH={q(sel.get('threads_batch', 8))}",
        f"AUTODIAL_VULKAN_DEVICE={q(sel.get('vulkan_device', 0))}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="cyber-llama deterministic runtime auto-dialer")
    p.add_argument("--model", default="", help="GGUF model path")
    p.add_argument("--fit-bin", default=str(Path(__file__).resolve().parent.parent / "build/bin/llama-fit-params"))
    p.add_argument("--kv-type", choices=["auto", "q8_0", "f16"], default="auto")
    p.add_argument("--workload", choices=["balanced", "chat", "long_context", "batch"], default="balanced")
    p.add_argument("--min-ctx", type=int, default=4096)
    p.add_argument("--min-slot-ctx", type=int, default=32768,
                   help="minimum context tokens per parallel slot (default: 32768)")
    p.add_argument("--max-ctx", type=int, default=0)
    p.add_argument("--reserve-mib", type=int, default=1024)
    p.add_argument("--prefer-parallel", type=int, default=4)
    p.add_argument("--max-parallel", type=int, default=8)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--threads-batch", type=int, default=0)
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--ubatch", type=int, default=0)
    p.add_argument("--profile-out", default="")
    p.add_argument("--json", action="store_true")
    p.add_argument("--shell", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)

    if args.self_test:
        # Pure unit checks for metadata field selection and range logic.
        if _round_down_ctx(9999) != 9216 or _round_down_ctx(1023) != 768:
            print("SELF-TEST FAIL rounding", file=sys.stderr)
            return 1
        print("SELF-TEST PASS")
        return 0

    if not args.model:
        p.error("--model is required (except with --self-test)")
    if args.min_ctx < 512:
        print("invalid --min-ctx (must be >=512)", file=sys.stderr)
        return 2
    if args.max_parallel < 1 or args.prefer_parallel < 1:
        print("invalid parallel bounds", file=sys.stderr)
        return 2
    if args.min_slot_ctx < 1:
        print("invalid --min-slot-ctx (must be >=1)", file=sys.stderr)
        return 2

    profile = autodial(args)
    if args.json:
        print(json.dumps(profile, indent=2, sort_keys=True))
    elif args.shell:
        print(emit_shell(profile))
    else:
        sel = profile["selected"]
        print(f"state: {profile['state']}")
        slot_ctx = sel['ctx'] // max(1, sel['parallel'])
        print(f"selected: ngl={sel['ngl']} ctx={sel['ctx']} parallel={sel['parallel']} "
              f"per_slot_ctx={slot_ctx} "
              f"batch={sel['batch']} ubatch={sel['ubatch']} kv={sel['kv_type']} "
              f"threads={sel['threads']}/{sel['threads_batch']}")
        if profile["rationale"]:
            print("rationale: " + "; ".join(profile["rationale"]))
        if profile["nodata"]:
            print("nodata: " + ", ".join(profile["nodata"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
