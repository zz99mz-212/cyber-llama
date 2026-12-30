#!/usr/bin/env python3
"""cyber_llama_model_router.py - build a multi-model router dir + auto-dialed presets.

Scans local GGUF model roots, runs cyber_llama_autodial.py per model (sized to
the currently available VRAM reserve), links each model into --models-dir, and
writes a llama-server router preset INI with per-model ngl/ctx/parallel/batch/
ubatch/kv/threads settings. The router then loads models on demand and routes
each request by its model name; models_max controls simultaneous residency.

Operator preset overrides
-------------------------
An optional INI sidecar (default: sibling of --preset-out named
``<stem>.overrides.ini``, e.g. ``models.overrides.ini``) is merged on top of the
auto-dialed preset for each model. Sections use the exact model name (the GGUF
file stem, or the directory name for a sharded model)::

    [Qwen3.5-9B-Q4_K_M]
    ctx-size = 73728
    reasoning-budget = 0
    parallel = 1
    n-gpu-layers = 99

A ``[*]`` section is applied to every generated model preset before the
per-model section (per-model wins). Overridden keys replace the auto-dialed
values; additional keys (such as ``reasoning-budget``) are appended verbatim.
The overrides file is optional: when absent, behavior is identical to the
plain autodial output. Malformed override files fail before any symlink or
preset is modified. Because overrides are re-applied on every refresh, tuned
per-model options survive repeated router refreshes.

Parallel / slot-context policy
------------------------------
``ctx-size`` is the shared total context (unified KV allocation) and is fitted
to available VRAM by the autodialer. ``parallel`` is chosen so each equal slot
keeps at least ``--min-slot-ctx`` tokens (default 32768)::

    slots_by_ctx = max(1, ctx // min_slot_ctx)
    parallel     = min(prefer_parallel, max_parallel, slots_by_ctx)
    per_slot_ctx = ctx // parallel        # floor, matching llama.cpp split

Full GPU offload with a known memory model may use this per-slot split; partial
offload, CPU-only fallback and unknown memory inputs stay at ``parallel = 1``
as a conservative guard. Per-slot context is reported in the manifest
(``per_slot_ctx``) and console output for operator visibility. Per-model
overrides still win over the auto-dialed preset values.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cyber_llama_autodial as autodial  # noqa: E402

_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_MARKER = ".cyber_llama_managed"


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
            m = _SHARD_RE.search(p.name)
            if m and int(m.group(1)) != 1:
                # Only link the first shard; other shards are resolved from the
                # model directory (created by the router for sharded models).
                continue
            resolved = str(p.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            out.append(p)
    return out


def _model_base_name(src: Path) -> str:
    m = _SHARD_RE.search(src.name)
    if m:
        return src.name[:m.start()]
    return src.stem


def _allocate_names(models: list[Path]) -> dict[Path, str]:
    used: set[str] = set()
    names: dict[Path, str] = {}
    for src in models:
        base = _model_base_name(src)
        name = base
        if name in used:
            parent = src.parent.name or "dup"
            name = f"{base}__{parent}"
            idx = 2
            while name in used:
                name = f"{base}__{parent}_{idx}"
                idx += 1
        used.add(name)
        names[src] = name
    return names


def parse_overrides(path: Path | None) -> dict[str, dict[str, str]]:
    """Parse an optional override INI. Raises ValueError on malformed input."""
    if path is None or not path.is_file():
        return {}
    sections: dict[str, dict[str, str]] = {}
    current: str | None = None
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1].strip()
            if not name:
                raise ValueError(f"{path}:{lineno}: empty section name")
            current = name
            sections.setdefault(current, {})
            continue
        if "=" not in line:
            raise ValueError(f"{path}:{lineno}: expected 'key = value'")
        if current is None:
            raise ValueError(f"{path}:{lineno}: option outside a [section]")
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not _KEY_RE.match(key):
            raise ValueError(f"{path}:{lineno}: invalid option key {key!r}")
        if key == "version":
            continue
        sections[current][key] = value
    return sections


def _per_slot_ctx(selected: dict) -> int | None:
    """Nominal per-slot context: floor(ctx / parallel), matching llama.cpp."""
    try:
        ctx = int(selected.get("ctx", 0))
        parallel = int(selected.get("parallel", 0))
    except (TypeError, ValueError):
        return None
    if ctx <= 0 or parallel <= 0:
        return None
    return ctx // parallel


def _base_preset_options(selected: dict) -> dict[str, str]:
    return {
        "n-gpu-layers": str(selected["ngl"]),
        "ctx-size": str(selected["ctx"]),
        "parallel": str(selected["parallel"]),
        "batch-size": str(selected["batch"]),
        "ubatch-size": str(selected["ubatch"]),
        "cache-type-k": str(selected["kv_type"]),
        "cache-type-v": str(selected["kv_type"]),
        "flash-attn": "on",
        "threads": str(selected["threads"]),
        "threads-batch": str(selected["threads_batch"]),
        "kv-unified": "true",
        "cont-batching": "true",
    }


def preset_section(name: str, selected: dict, overrides: dict[str, dict[str, str]] | str | None = None) -> str:
    # Kept tolerant of the legacy preset_section(name, selected, state) call form.
    if not isinstance(overrides, dict):
        overrides = None
    opts = _base_preset_options(selected)
    if overrides:
        # Global [*] overrides apply to every model; per-model keys win.
        for k, v in overrides.get("*", {}).items():
            opts[k] = v
        for k, v in overrides.get(name, {}).items():
            opts[k] = v
    lines = [f"[{name}]"]
    lines.extend(f"{k} = {v}" for k, v in opts.items())
    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _replace_symlink(dst: Path, target: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    os.symlink(str(target.resolve()), str(tmp))
    os.replace(str(tmp), str(dst))


def _link_model(src: Path, models_dir: Path, name: str) -> tuple[Path, bool]:
    """Link a model into models_dir. Returns (visible path, is_sharded)."""
    m = _SHARD_RE.search(src.name)
    if m:
        base = src.name[:m.start()]
        shard_dir = models_dir / name
        if shard_dir.exists() and not (shard_dir.is_dir() and (shard_dir / _MARKER).exists()):
            raise OSError(f"managed shard path conflicts with existing entry: {shard_dir}")
        shard_dir.mkdir(parents=True, exist_ok=True)
        (shard_dir / _MARKER).write_text("managed by cyber_llama_model_router.py\n", encoding="utf-8")
        siblings = sorted(src.parent.glob(f"{base}-*-of-*.gguf"))
        if not siblings:
            siblings = [src]
        wanted = {s.name for s in siblings}
        for old in shard_dir.iterdir():
            if old.name != _MARKER and old.name not in wanted and (old.is_symlink() or old.suffix == ".gguf"):
                try:
                    old.unlink()
                except OSError:
                    pass
        for shard in siblings:
            _replace_symlink(shard_dir / shard.name, shard)
        return shard_dir, True
    dst = models_dir / f"{name}.gguf"
    _replace_symlink(dst, src)
    return dst, False


def _is_capable(state: str) -> bool:
    return state.startswith(("OK", "CAPABLE"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-root", action="append", default=[])
    ap.add_argument("--models-dir", default=str(Path.home() / ".config/cyber-llama/router/models"))
    ap.add_argument("--preset-out", default=str(Path.home() / ".config/cyber-llama/router/models.ini"))
    ap.add_argument("--overrides", default="",
                    help="optional per-model overrides INI (default: <preset-out stem>.overrides.ini)")
    ap.add_argument("--fit-bin", default=str(HERE.parent / "build/bin/llama-fit-params"))
    ap.add_argument("--reserve-mib", type=int, default=1024)
    ap.add_argument("--kv-type", choices=["auto", "q8_0", "f16"], default="auto")
    ap.add_argument("--workload", choices=["balanced", "chat", "long_context", "batch"], default="balanced")
    ap.add_argument("--prefer-parallel", type=int, default=4)
    ap.add_argument("--max-parallel", type=int, default=8)
    ap.add_argument("--min-ctx", type=int, default=2048)
    ap.add_argument("--min-slot-ctx", type=int, default=32768,
                    help="minimum context tokens per parallel slot (default: 32768)")
    ap.add_argument("--max-ctx", type=int, default=0)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    roots = args.models_root or [str(Path.home() / ".lmstudio/models")]
    models = find_models(roots)
    models_dir = Path(args.models_dir).expanduser()
    preset_out = Path(args.preset_out).expanduser()
    overrides_path = (Path(args.overrides).expanduser() if args.overrides
                      else preset_out.with_suffix(".overrides.ini"))

    try:
        overrides = parse_overrides(overrides_path)
    except (OSError, ValueError) as exc:
        print(f"router: invalid overrides file: {exc}", file=sys.stderr)
        return 2

    models_dir.mkdir(parents=True, exist_ok=True)
    preset_out.parent.mkdir(parents=True, exist_ok=True)

    names = _allocate_names(models)
    desired_paths = {}
    for src in models:
        name = names[src]
        if _SHARD_RE.search(src.name):
            desired_paths[src] = models_dir / name
        else:
            desired_paths[src] = models_dir / f"{name}.gguf"

    # Clean stale managed entries (never delete unmanaged user directories).
    desired_set = {str(p) for p in desired_paths.values()}
    for p in list(models_dir.iterdir()):
        if p.is_dir() and not p.is_symlink():
            if (p / _MARKER).exists() and str(p) not in desired_set:
                shutil.rmtree(p, ignore_errors=True)
            continue
        if (p.suffix == ".gguf" or p.is_symlink()) and str(p) not in desired_set:
            try:
                p.unlink()
            except OSError:
                pass

    manifest = {
        "schema": "cyber_llama.router_models.v1",
        "models": [],
        "models_dir": str(models_dir),
        "preset_out": str(preset_out),
        "overrides_file": str(overrides_path) if overrides_path.is_file() else None,
        "unmatched_overrides": [],
        "min_slot_ctx": args.min_slot_ctx,
    }
    sections = ["[*]", "version = 1", ""]
    for src in models:
        name = names[src]
        link_err: str | None = None
        try:
            _link_model(src, models_dir, name)
        except OSError as exc:
            link_err = str(exc)

        entry = {
            "name": name,
            "path": str(src),
        }
        if link_err is not None:
            entry.update({"state": f"NODATA:link:{link_err}", "selected": {},
                          "per_slot_ctx": None})
            manifest["models"].append(entry)
            if not args.quiet:
                print(f"{name}: NODATA:link:{link_err}")
            continue

        ns = SimpleNamespace(
            model=str(src),
            fit_bin=args.fit_bin,
            kv_type=args.kv_type,
            workload=args.workload,
            min_ctx=args.min_ctx,
            min_slot_ctx=args.min_slot_ctx,
            max_ctx=args.max_ctx,
            reserve_mib=args.reserve_mib,
            prefer_parallel=args.prefer_parallel,
            max_parallel=args.max_parallel,
            threads=0,
            threads_batch=0,
            batch=0,
            ubatch=0,
            profile_out="",
        )
        try:
            profile = autodial.autodial(ns)
            state = profile.get("state", "NODATA:unknown")
            selected = profile.get("selected", {})
            entry.update({
                "state": state,
                "selected": selected,
                "per_slot_ctx": _per_slot_ctx(selected),
                "memory": profile.get("memory", {}),
                "rationale": profile.get("rationale", []),
                "nodata": profile.get("nodata", []),
                "ctx_train": profile.get("model", {}).get("n_ctx_train"),
                "architecture": profile.get("model", {}).get("architecture"),
            })
        except Exception as exc:  # keep refreshing other models
            state = f"NODATA:autodial-exception:{exc.__class__.__name__}:{exc}"
            selected = {}
            entry.update({"state": state, "selected": {}, "per_slot_ctx": None,
                          "memory": {}, "rationale": [], "nodata": [state]})

        model_override_keys = sorted(set(overrides.get("*", {})) | set(overrides.get(name, {})))
        entry["overrides_applied"] = model_override_keys if _is_capable(state) else []
        if model_override_keys and not _is_capable(state):
            entry["overrides_unused"] = model_override_keys

        if _is_capable(state):
            sections.append(preset_section(name, selected, overrides).rstrip())
            sections.append("")
            entry["preset_written"] = True
        else:
            entry["preset_written"] = False
        manifest["models"].append(entry)
        if not args.quiet:
            slot_ctx = _per_slot_ctx(selected)
            print(f"{name}: {state} ngl={selected.get('ngl')} ctx={selected.get('ctx')} "
                  f"parallel={selected.get('parallel')} per_slot_ctx={slot_ctx} "
                  f"batch={selected.get('batch')}/"
                  f"{selected.get('ubatch')} ctx_train={entry.get('ctx_train')}"
                  + (f" overrides={','.join(model_override_keys)}" if model_override_keys else ""))

    # Mark override sections that did not match any discovered model.
    known_names = set(names.values())
    for sec in overrides:
        if sec == "*":
            continue
        if sec not in known_names:
            manifest["unmatched_overrides"].append(sec)

    _atomic_write(preset_out, "\n".join(sections).rstrip() + "\n")
    if args.json_out:
        _atomic_write(Path(args.json_out).expanduser(),
                      json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"router models: {len(manifest['models'])} linked in {models_dir}; presets={preset_out}")
    if overrides_path.is_file():
        print(f"router overrides: {overrides_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
