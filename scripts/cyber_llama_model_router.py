#!/usr/bin/env python3
"""cyber_llama_model_router.py - build a multi-model router dir + auto-dialed presets.

Scans local GGUF model roots, runs cyber_llama_autodial.py per model (sized to
the currently available VRAM reserve), links each model into --models-dir, and
writes a llama-server router preset INI with per-model ngl/ctx/parallel/batch/
ubatch/kv/threads settings. The router then loads models on demand and routes
each request by its model name; models_max controls simultaneous residency.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cyber_llama_autodial as autodial  # noqa: E402


def find_models(roots: list[str]) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        rp = Path(root).expanduser()
        if not rp.exists():
            continue
        files = [rp] if rp.is_file() else sorted(rp.rglob("*.gguf"))
        for p in files:
            name = p.name.lower()
            if "mmproj" in name:
                continue
            if "-00002-of-" in name or "-00003-of-" in name:
                continue
            resolved = str(p.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            out.append(p)
    return out


def preset_section(name: str, selected: dict, state: str) -> str:
    lines = [
        f"[{name}]",
        f"n-gpu-layers = {selected['ngl']}",
        f"ctx-size = {selected['ctx']}",
        f"parallel = {selected['parallel']}",
        f"batch-size = {selected['batch']}",
        f"ubatch-size = {selected['ubatch']}",
        f"cache-type-k = {selected['kv_type']}",
        f"cache-type-v = {selected['kv_type']}",
        "flash-attn = on",
        f"threads = {selected['threads']}",
        f"threads-batch = {selected['threads_batch']}",
        "kv-unified = true",
        "cont-batching = true",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-root", action="append", default=[])
    ap.add_argument("--models-dir", default=str(Path.home() / ".config/cyber-llama/router/models"))
    ap.add_argument("--preset-out", default=str(Path.home() / ".config/cyber-llama/router/models.ini"))
    ap.add_argument("--fit-bin", default=str(HERE.parent / "build/bin/llama-fit-params"))
    ap.add_argument("--reserve-mib", type=int, default=1024)
    ap.add_argument("--kv-type", choices=["auto", "q8_0", "f16"], default="auto")
    ap.add_argument("--workload", choices=["balanced", "chat", "long_context", "batch"], default="balanced")
    ap.add_argument("--prefer-parallel", type=int, default=4)
    ap.add_argument("--max-parallel", type=int, default=8)
    ap.add_argument("--min-ctx", type=int, default=2048)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    roots = args.models_root or [str(Path.home() / ".lmstudio/models")]
    models = find_models(roots)
    models_dir = Path(args.models_dir).expanduser()
    preset_out = Path(args.preset_out).expanduser()
    models_dir.mkdir(parents=True, exist_ok=True)
    preset_out.parent.mkdir(parents=True, exist_ok=True)

    # Clean stale model symlinks in the managed dir.
    for p in models_dir.iterdir():
        if p.is_symlink() or p.is_file():
            if p.suffix == ".gguf":
                p.unlink()

    manifest = {"schema": "cyber_llama.router_models.v1", "models": []}
    sections = ["[*]", "version = 1", ""]
    for src in models:
        name = src.stem
        dst = models_dir / src.name
        try:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src.resolve())
        except OSError as exc:
            manifest["models"].append({"name": name, "path": str(src), "state": f"NODATA:link:{exc}"})
            continue
        ns = SimpleNamespace(
            model=str(src),
            fit_bin=args.fit_bin,
            kv_type=args.kv_type,
            workload=args.workload,
            min_ctx=args.min_ctx,
            max_ctx=0,
            reserve_mib=args.reserve_mib,
            prefer_parallel=args.prefer_parallel,
            max_parallel=args.max_parallel,
            threads=0,
            threads_batch=0,
            batch=0,
            ubatch=0,
            profile_out="",
        )
        profile = autodial.autodial(ns)
        state = profile.get("state", "NODATA:unknown")
        selected = profile.get("selected", {})
        entry = {
            "name": name,
            "path": str(src),
            "state": state,
            "selected": selected,
            "memory": profile.get("memory", {}),
            "rationale": profile.get("rationale", []),
            "nodata": profile.get("nodata", []),
            "ctx_train": profile.get("model", {}).get("n_ctx_train"),
            "architecture": profile.get("model", {}).get("architecture"),
        }
        manifest["models"].append(entry)
        if state.startswith("OK"):
            sections.append(preset_section(name, selected, state).rstrip())
            sections.append("")
        if not args.quiet:
            print(f"{name}: {state} ngl={selected.get('ngl')} ctx={selected.get('ctx')} "
                  f"parallel={selected.get('parallel')} batch={selected.get('batch')}/"
                  f"{selected.get('ubatch')} ctx_train={entry['ctx_train']}")
    preset_out.write_text("\n".join(sections).rstrip() + "\n")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"router models: {len(manifest['models'])} linked in {models_dir}; presets={preset_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
