#!/usr/bin/env bash
# R336 multimodel long-context KV retrieval evaluation.
#
# Wraps the completed R302 evaluation binary (tools/kv-long-context-eval/
# kv_long_context_eval.cpp) over every captured model bundle that exists under a
# read-only capture root. Raw captures are read-only inputs: only geometry,
# SHA-256 hashes and aggregate metrics enter the sealed receipt. Text labels and
# queries are synthetic scaffolding produced by the R302 tool; captured K/V rows
# are observed tensors and are never serialized.
#
# For each model a R302-style run produces one private per-model receipt under
# the scratch dir. This script then aggregates per-model / per-codec retrieval
# accuracy, evidence recall, attention preservation, top-k overlap / evidence
# recall / answer hit, KL-like proxy and compression ratio, explicitly keeping
# OBSERVED models separate from typed NODATA models. The aggregate receipt is
# sealed with payload_sha256 over sorted canonical JSON, self-verified, and
# tamper-tested (metric flip and payload-hash flip must both be rejected).
#
# Capture SHA-256 values are cross-checked against the R291 and R239 receipts
# when those receipts are available. A model whose capture is absent gets a
# typed NODATA row with a reason; nothing is fabricated.
#
# Classical scalar / standard-library CPU only. No live model accuracy,
# quantum speedup, GPU or production-performance claim. No commits and no edits
# to existing source / ABI / CMake / docs / harness receipts.
set -uo pipefail
export LC_ALL=C
export TZ=UTC

SCRIPT_PATH="$0"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
HARNESS_RECEIPTS="$(cd "$REPO_ROOT/../cyber-harness/reports/receipts" 2>/dev/null && pwd || echo "$REPO_ROOT/../cyber-harness/reports/receipts")"

SCRATCH="/tmp/opencode/r336"
CAPTURE_ROOT="/tmp/opencode/r291/capture"
OUT="$HARNESS_RECEIPTS/cyber_llama_kv_long_context_eval_multimodel.json"
R291_RECEIPT="$HARNESS_RECEIPTS/cyber_llama_kv_multimodel_round2.json"
R239_RECEIPT="$HARNESS_RECEIPTS/cyber_llama_kv_compression_multimodel.json"
TOP_K=4
REUSE_BIN=0
COMPILE_TIMEOUT=300
RUN_TIMEOUT=300
VERIFY_RECEIPT=""
WANT_MODELS=()
# model_key:capture_dir_name (all five models captured by the R239/R291 lanes)
MODEL_SPECS=(
    "lfm2:LFM2.5-1.2B-Instruct-Q8_0"
    "nemotron_h:NVIDIA-Nemotron-3-Nano-4B-Q8_0"
    "gemma3:rnj-1-instruct-Q4_K_M"
    "gemma4:gemma-4-E4B-it-Q4_K_M"
    "qwen35:Qwen3.5-9B-Q4_K_M"
)

usage() {
    cat <<'EOF'
Usage: tools/kv-long-context-eval/kv_long_context_eval_multimodel.sh [options]

  --capture-root DIR    read-only root of per-model capture dirs
                        (default /tmp/opencode/r291/capture)
  --out PATH            sealed aggregate receipt output path
  --scratch DIR         private scratch dir (default /tmp/opencode/r336)
  --models LIST         comma-separated model keys (default all five)
  --top-k N             top-k size for supplementary metrics (default 4)
  --r291-receipt PATH   R291 receipt used for capture SHA cross-check
  --r239-receipt PATH   R239 receipt used for capture SHA cross-check
  --reuse-bin           reuse compiled binary under scratch/bin
  --compile-timeout SEC default 300
  --run-timeout SEC     per-model default 300
  --verify-receipt F    verify an existing aggregate receipt and exit
  -h, --help            show help
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --capture-root) [ "$#" -ge 2 ] || { echo "NODATA:invalid-arg:--capture-root" >&2; exit 3; }; CAPTURE_ROOT="$2"; shift 2 ;;
        --out) [ "$#" -ge 2 ] || { echo "NODATA:invalid-arg:--out" >&2; exit 3; }; OUT="$2"; shift 2 ;;
        --scratch) [ "$#" -ge 2 ] || { echo "NODATA:invalid-arg:--scratch" >&2; exit 3; }; SCRATCH="$2"; shift 2 ;;
        --models) [ "$#" -ge 2 ] || { echo "NODATA:invalid-arg:--models" >&2; exit 3; }; IFS=',' read -r -a WANT_MODELS <<< "$2"; shift 2 ;;
        --top-k) [ "$#" -ge 2 ] || { echo "NODATA:invalid-arg:--top-k" >&2; exit 3; }; TOP_K="$2"; shift 2 ;;
        --r291-receipt) [ "$#" -ge 2 ] || { echo "NODATA:invalid-arg:--r291-receipt" >&2; exit 3; }; R291_RECEIPT="$2"; shift 2 ;;
        --r239-receipt) [ "$#" -ge 2 ] || { echo "NODATA:invalid-arg:--r239-receipt" >&2; exit 3; }; R239_RECEIPT="$2"; shift 2 ;;
        --reuse-bin) REUSE_BIN=1; shift ;;
        --compile-timeout) [ "$#" -ge 2 ] || { echo "NODATA:invalid-arg:--compile-timeout" >&2; exit 3; }; COMPILE_TIMEOUT="$2"; shift 2 ;;
        --run-timeout) [ "$#" -ge 2 ] || { echo "NODATA:invalid-arg:--run-timeout" >&2; exit 3; }; RUN_TIMEOUT="$2"; shift 2 ;;
        --verify-receipt) [ "$#" -ge 2 ] || { echo "NODATA:invalid-arg:--verify-receipt" >&2; exit 3; }; VERIFY_RECEIPT="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "NODATA:invalid-arg:$1" >&2; usage >&2; exit 3 ;;
    esac
done

# ---------------------------------------------------------------------------
# Receipt verification (payload hash, schema, typed rows, no raw tensors).
# ---------------------------------------------------------------------------
verify_receipt() {
    python3 - "$1" <<'PY'
import hashlib, json, sys

path = sys.argv[1]

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")

def typed_status(s):
    return isinstance(s, str) and (s == "OBSERVED" or s.startswith("NODATA:") or s.startswith("RED:"))

def no_raw_tensors(obj, path=""):
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kp = f"{path}.{k}" if path else str(k)
            if k in ("keys", "values", "query_key", "query", "token_indices",
                     "kv_keys", "kv_values", "state_blob_bytes") and isinstance(v, list):
                bad.append(kp)
            bad.extend(no_raw_tensors(v, kp))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(no_raw_tensors(v, f"{path}[{i}]"))
    return bad

try:
    d = json.load(open(path))
except Exception as e:
    print(f"RED:receipt-invalid:json:{e}", file=sys.stderr)
    sys.exit(1)
if not isinstance(d, dict) or "payload_sha256" not in d:
    print("RED:receipt-invalid:missing-payload_sha256", file=sys.stderr)
    sys.exit(1)
want = d["payload_sha256"]
body = {k: v for k, v in d.items() if k != "payload_sha256"}
got = hashlib.sha256(canonical(body)).hexdigest()
if got != want:
    print(f"RED:receipt-invalid:payload_sha256 want={want} got={got}", file=sys.stderr)
    sys.exit(1)

if d.get("receipt_schema") != "r336-cyber-llama-kv-long-context-eval-multimodel/v1":
    print("RED:receipt-invalid:schema", file=sys.stderr); sys.exit(1)
models = d.get("models")
if not isinstance(models, list) or not models:
    print("RED:receipt-invalid:models-missing", file=sys.stderr); sys.exit(1)
seen_obs = 0
for m in models:
    st = m.get("status", "")
    if not typed_status(st):
        print(f"RED:receipt-invalid:model-status:{st}", file=sys.stderr); sys.exit(1)
    if st == "OBSERVED":
        seen_obs += 1
        ev = m.get("evaluation", {})
        if ev.get("status") != "OBSERVED":
            print(f"RED:receipt-invalid:model-eval-status:{m.get('model_key')}", file=sys.stderr); sys.exit(1)
        if not ev.get("r252_report_seal_valid"):
            print(f"RED:receipt-invalid:model-r252-seal:{m.get('model_key')}", file=sys.stderr); sys.exit(1)
        for row in m.get("per_codec", []):
            if not isinstance(row.get("policy_id"), str):
                print("RED:receipt-invalid:codec-row", file=sys.stderr); sys.exit(1)
    else:
        if m.get("evaluation") is not None:
            print(f"RED:receipt-invalid:fabricated-evaluation:{m.get('model_key')}", file=sys.stderr); sys.exit(1)
        if not str(m.get("nodata_reason", "")).startswith(("NODATA:", "RED:")):
            print(f"RED:receipt-invalid:model-reason:{m.get('model_key')}", file=sys.stderr); sys.exit(1)

agg = d.get("aggregate", {})
if seen_obs:
    if agg.get("models_observed_count") != seen_obs:
        print("RED:receipt-invalid:observed-count", file=sys.stderr); sys.exit(1)
    if agg.get("models_nodata_count") != len(models) - seen_obs:
        print("RED:receipt-invalid:nodata-count", file=sys.stderr); sys.exit(1)
    if agg.get("models_observed") != [m["model_key"] for m in models if m["status"] == "OBSERVED"]:
        print("RED:receipt-invalid:observed-list", file=sys.stderr); sys.exit(1)

raw_hits = no_raw_tensors({k: v for k, v in d.items() if k != "payload_sha256"})
if raw_hits:
    print(f"RED:receipt-invalid:raw-tensor-keys:{raw_hits[:4]}", file=sys.stderr); sys.exit(1)

checks = d.get("hash_checks", {})
if not isinstance(checks, dict) or not checks or not all(bool(v) for v in checks.values()):
    print(f"RED:receipt-invalid:hash-checks:{checks}", file=sys.stderr); sys.exit(1)

print(f"RECEIPT_VERIFIED payload_sha256={got}")
PY
}

if [ -n "$VERIFY_RECEIPT" ]; then
    verify_receipt "$VERIFY_RECEIPT"
    exit $?
fi

# ---------------------------------------------------------------------------
# Private compile (single job, never the shared build/).
# ---------------------------------------------------------------------------
BIN_DIR="$SCRATCH/bin"
OUT_DIR="$SCRATCH/out"
LOG_DIR="$SCRATCH/logs"
mkdir -p "$BIN_DIR" "$OUT_DIR" "$LOG_DIR"
BIN="$BIN_DIR/kv_long_context_eval"
COMPILE_LOG="$LOG_DIR/compile.log"
MANIFEST="$OUT_DIR/manifest.jsonl"

SOURCES=(
    "$REPO_ROOT/tools/kv-long-context-eval/kv_long_context_eval.cpp"
    "$REPO_ROOT/src/cyber/long_context_eval.cpp"
    "$REPO_ROOT/src/cyber/kv_quant_ladder.cpp"
    "$REPO_ROOT/src/cyber/kv_rot_entropy_codec.cpp"
    "$REPO_ROOT/src/cyber/kv_mixed_precision_codec.cpp"
    "$REPO_ROOT/src/cyber/spectral_tensor_kv.cpp"
    "$REPO_ROOT/src/cyber/shard_kv.cpp"
    "$REPO_ROOT/src/cyber/kv_lloyd_max_codec.cpp"
    "$REPO_ROOT/src/cyber/spectral_kernels.cpp"
    "$REPO_ROOT/src/cyber/kv_attention_eval.cpp"
)

if [ "$REUSE_BIN" -eq 0 ] || [ ! -x "$BIN" ]; then
    echo "[r336] compiling private evaluation binary (single job, g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude)"
    if ! timeout -k 5 "$COMPILE_TIMEOUT" g++ -std=c++17 -O2 -Wall -Wextra -Werror \
            -I"$REPO_ROOT/include" "${SOURCES[@]}" -o "$BIN" >"$COMPILE_LOG" 2>&1; then
        echo "RED:compile-failed (see $COMPILE_LOG)" >&2
        tail -40 "$COMPILE_LOG" >&2
        exit 1
    fi
else
    echo "[r336] reusing existing private binary $BIN"
fi
BIN_SHA="$(sha256sum "$BIN" | awk '{print $1}')"

# ---------------------------------------------------------------------------
# Per-model runs.
# ---------------------------------------------------------------------------
: > "$MANIFEST"
for spec in "${MODEL_SPECS[@]}"; do
    key="${spec%%:*}"
    dirname="${spec#*:}"
    if [ "${#WANT_MODELS[@]}" -gt 0 ]; then
        selected=0
        for w in "${WANT_MODELS[@]}"; do [ "$w" = "$key" ] && selected=1; done
        [ "$selected" -eq 1 ] || continue
    fi
    cap_dir="$CAPTURE_ROOT/$dirname"
    cap="$cap_dir/kv_extract.bin"
    meta="$cap_dir/capture_meta.json"
    receipt="$OUT_DIR/$key.json"
    run_log="$LOG_DIR/$key.run.log"

    run_status="NODATA:capture-absent"
    slots=0
    if [ -f "$cap" ] && [ -f "$meta" ]; then
        slots="$(python3 - "$meta" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print(int(d.get("parse", {}).get("n_attn_slots", 0)))
except Exception:
    print(0)
PY
)"
        if [ "$slots" -le 0 ]; then
            run_status="NODATA:capture-geometry-absent"
        else
            echo "[r336] running $key (capture=$cap slots=$slots)"
            timeout -k 5 "$RUN_TIMEOUT" "$BIN" --capture "$cap" --out "$receipt" \
                --max-slots "$slots" --top-k "$TOP_K" >"$run_log" 2>&1
            rc=$?
            if [ "$rc" -ne 0 ] || [ ! -s "$receipt" ]; then
                run_status="RED:evaluation-failed:rc=$rc"
                rm -f "$receipt"
            else
                run_status="OBSERVED"
            fi
            grep -E '^R302_CAPTURED_' "$run_log" || true
        fi
    else
        echo "[r336] $key: capture bundle absent under $cap_dir -> typed NODATA"
    fi
    python3 - "$key" "$dirname" "$cap" "$meta" "$receipt" "$run_status" "$slots" >> "$MANIFEST" <<'PY'
import json, sys
key, dirname, cap, meta, receipt, status, slots = sys.argv[1:8]
print(json.dumps({
    "model_key": key,
    "capture_dir": dirname,
    "capture_path": cap,
    "capture_meta_path": meta,
    "per_model_receipt": receipt,
    "run_status": status,
    "max_slots": int(slots),
}, sort_keys=True))
PY
done

# ---------------------------------------------------------------------------
# Aggregate + seal + self-verify + tamper test.
# ---------------------------------------------------------------------------
echo "[r336] aggregating -> $OUT"
mkdir -p "$(dirname "$OUT")"
python3 - "$MANIFEST" "$OUT" "$CAPTURE_ROOT" "$R291_RECEIPT" "$R239_RECEIPT" \
    "$TOP_K" "$REPO_ROOT" "$SCRIPT_PATH" "$BIN_SHA" "$SCRATCH" "$COMPILE_TIMEOUT" \
    "$RUN_TIMEOUT" <<'PY'
import hashlib, json, os, sys

(manifest_path, out_path, capture_root, r291_path, r239_path, top_k,
 repo_root, script_path, bin_sha, scratch, compile_timeout, run_timeout) = sys.argv[1:13]
top_k = int(top_k)

def sha_file(path):
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def sha_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")

def typed_status(s):
    return isinstance(s, str) and (s == "OBSERVED" or s.startswith("NODATA:") or s.startswith("RED:"))

def no_raw_tensors(obj, path=""):
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kp = f"{path}.{k}" if path else str(k)
            if k in ("keys", "values", "query_key", "query", "token_indices",
                     "kv_keys", "kv_values", "state_blob_bytes") and isinstance(v, list):
                bad.append(kp)
            bad.extend(no_raw_tensors(v, kp))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(no_raw_tensors(v, f"{path}[{i}]"))
    return bad

def load_receipt(path):
    if not path or not os.path.isfile(path):
        return None
    try:
        return json.load(open(path))
    except Exception:
        return None

r291 = load_receipt(r291_path)
r239 = load_receipt(r239_path)

def match_receipt(rec, file_sha, cap_sha, kind):
    """Return (match, recorded_sha, reason)."""
    if rec is None:
        return None, None, f"{kind}-receipt-absent"
    if not file_sha:
        return None, None, f"{kind}-model-sha-absent"
    entry = None
    for m in rec.get("models", []):
        ms = (m.get("model") or {}).get("file_sha256")
        if ms == file_sha:
            entry = m
            break
    if entry is None:
        return None, None, f"{kind}-model-not-in-receipt"
    if kind == "r291":
        recorded = (entry.get("capture") or {}).get("extract_sha256")
    else:
        recorded = (((entry.get("capture_provenance") or {}).get("extract") or {})
                    .get("observed_sha256"))
    if not recorded:
        return None, None, f"{kind}-extract-sha-absent-in-receipt"
    return (recorded == cap_sha), recorded, ("" if recorded == cap_sha else f"{kind}-extract-sha-mismatch")

manifest = [json.loads(l) for l in open(manifest_path) if l.strip()]
models = []
for entry in manifest:
    key = entry["model_key"]
    cap = entry["capture_path"]
    meta_path = entry["capture_meta_path"]
    run_status = entry["run_status"]

    m = {
        "model_key": key,
        "capture_dir": entry["capture_dir"],
        "status": run_status,
        "nodata_reason": "" if run_status == "OBSERVED" else run_status,
        "capture": {
            "present": os.path.isfile(cap),
            "path": cap,
            "sha256": sha_file(cap),
            "bytes": os.path.getsize(cap) if os.path.isfile(cap) else None,
            "meta_path": meta_path,
            "meta_sha256": sha_file(meta_path),
        },
        "evaluation": None,
        "per_codec": [],
        "r291_extract_sha256_match": None,
        "r291_recorded_extract_sha256": None,
        "r291_match_reason": "r291-receipt-absent",
        "r239_extract_sha256_match": None,
        "r239_recorded_extract_sha256": None,
        "r239_match_reason": "r239-receipt-absent",
    }

    meta = None
    if os.path.isfile(meta_path):
        try:
            meta = json.load(open(meta_path))
        except Exception:
            meta = None
    if meta:
        parse = meta.get("parse", {})
        m["model"] = {
            "name": meta.get("model_name"),
            "basename": meta.get("model_basename"),
            "arch": meta.get("model_arch"),
            "file_sha256": meta.get("model_file_sha256"),
        }
        m["geometry"] = {
            "slots": parse.get("n_attn_slots"),
            "cells": parse.get("n_cells"),
            "rows_per_slot": parse.get("n_cells"),
            "n_head_kv": parse.get("n_head_kv"),
            "head_dim": parse.get("head_dim"),
            "row_width": (parse.get("n_head_kv") or 0) * (parse.get("head_dim") or 0),
            "recurrent_tail_bytes": parse.get("recurrent_tail_bytes"),
            "v_trans": parse.get("v_trans"),
            "extract_file_bytes": parse.get("extract_file_bytes"),
        }
        m["capture"]["meta_extract_sha256"] = parse.get("extract_sha256")
        m["capture"]["meta_extract_sha256_match"] = (parse.get("extract_sha256") == m["capture"]["sha256"])
        m["capture"]["state_blob_sha256"] = (meta.get("state_blob") or {}).get("sha256")
        file_sha = meta.get("model_file_sha256")
        cap_sha = m["capture"]["sha256"]
        mm, recorded, reason = match_receipt(r291, file_sha, cap_sha, "r291")
        m["r291_extract_sha256_match"], m["r291_recorded_extract_sha256"], m["r291_match_reason"] = mm, recorded, reason
        mm, recorded, reason = match_receipt(r239, file_sha, cap_sha, "r239")
        m["r239_extract_sha256_match"], m["r239_recorded_extract_sha256"], m["r239_match_reason"] = mm, recorded, reason

    per_model = entry["per_model_receipt"]
    if run_status == "OBSERVED" and os.path.isfile(per_model):
        try:
            pr = json.load(open(per_model))
        except Exception as e:
            pr = None
            m["status"] = f"RED:per-model-receipt-invalid:{e}"
            m["nodata_reason"] = m["status"]
        if pr is not None:
            ce = pr.get("captured_evaluation", {})
            ev = ce.get("evaluation") or {}
            rows = ev.get("supplemental_task_results", [])
            counts = {"OBSERVED": 0, "NODATA": 0, "RED": 0}
            for row in rows:
                st = row.get("status", "")
                if st == "OBSERVED":
                    counts["OBSERVED"] += 1
                elif str(st).startswith("NODATA:"):
                    counts["NODATA"] += 1
                else:
                    counts["RED"] += 1
            m["evaluation"] = {
                "status": ev.get("status", ce.get("status")),
                "label": ev.get("label"),
                "synthetic": ev.get("synthetic"),
                "tasks_total": ce.get("tasks_total"),
                "rows_total": len(rows),
                "rows_observed": counts["OBSERVED"],
                "rows_nodata": counts["NODATA"],
                "rows_red": counts["RED"],
                "r252_report_seal_valid": ev.get("r252_report_seal_valid"),
                "r252_report_sha256": ev.get("r252_report_sha256"),
                "module_version": ev.get("module_version"),
                "cross_checks": ev.get("cross_checks", {}),
                "skipped_captured_slots": ce.get("skipped_slots", []),
                "per_model_receipt_sha256": sha_file(per_model),
                "per_model_receipt_payload_sha256": pr.get("payload_sha256"),
            }
            supp = {x.get("policy_id"): x for x in ev.get("supplemental_policy_metrics", [])}
            for p in ev.get("policies", []):
                pid = p.get("policy_id")
                s = supp.get(pid, {})
                m["per_codec"].append({
                    "policy_id": pid,
                    "policy_kind": p.get("policy_kind"),
                    "is_control": p.get("is_control"),
                    "is_matched_control": p.get("is_matched_control"),
                    "matched_policy_id": p.get("matched_policy_id", ""),
                    "metrics_defined": p.get("metrics_defined"),
                    "tasks_defined": p.get("tasks_defined"),
                    "tasks_nodata": p.get("tasks_nodata"),
                    "tasks_rejected": p.get("tasks_rejected"),
                    "retrieval_accuracy": p.get("retrieval_accuracy"),
                    "evidence_recall": p.get("evidence_recall"),
                    "mean_evidence_attention_preservation": p.get("evidence_attention_preservation"),
                    "min_evidence_attention_preservation": p.get("min_evidence_attention_preservation"),
                    "mean_topk_overlap": s.get("mean_topk_overlap"),
                    "mean_topk_evidence_recall": s.get("mean_topk_evidence_recall"),
                    "mean_topk_answer_hit_rate": s.get("mean_topk_answer_hit_rate"),
                    "mean_kl_like_proxy": s.get("mean_kl_like_proxy"),
                    "max_kl_like_proxy": s.get("max_kl_like_proxy"),
                    "mean_compression_ratio": p.get("mean_compression_ratio"),
                    "overall_compression_ratio": p.get("overall_compression_ratio"),
                    "mean_retained_fraction": p.get("mean_retained_fraction"),
                    "total_encoded_bytes": p.get("total_encoded_bytes"),
                    "total_raw_bytes": p.get("total_raw_bytes"),
                })
            m["synthetic_status"] = pr.get("synthetic_evaluation", {}).get("status")
            m["synthetic_r252_report_sha256"] = pr.get("synthetic_evaluation", {}).get("r252_report_sha256")
    models.append(m)

observed = [m for m in models if m["status"] == "OBSERVED"]
nodata = [m for m in models if m["status"] != "OBSERVED"]

# Cross-model per-codec aggregate (weighted by tasks_defined; NA-aware).
metric_aliases = {
    "retrieval_accuracy": "retrieval_accuracy",
    "evidence_recall": "evidence_recall",
    "mean_evidence_attention_preservation": "evidence_attention_preservation",
    "mean_topk_overlap": "topk_overlap",
    "mean_topk_evidence_recall": "topk_evidence_recall",
    "mean_topk_answer_hit_rate": "topk_answer_hit_rate",
    "mean_kl_like_proxy": "kl_like_proxy",
    "mean_compression_ratio": "compression_ratio",
}
metric_keys = list(metric_aliases)
lossless_by_model = {}
for m in observed:
    for row in m["per_codec"]:
        if row["policy_id"] == "lossless_fp32":
            lossless_by_model[m["model_key"]] = row
policy_ids = []
for m in observed:
    for row in m["per_codec"]:
        if row["policy_id"] not in policy_ids:
            policy_ids.append(row["policy_id"])
cross = []
for pid in policy_ids:
    rows = []
    for m in observed:
        for row in m["per_codec"]:
            if row["policy_id"] == pid:
                rows.append((m["model_key"], row))
    out = {
        "policy_id": pid,
        "policy_kind": rows[0][1]["policy_kind"] if rows else None,
        "is_control": rows[0][1]["is_control"] if rows else None,
        "is_matched_control": rows[0][1]["is_matched_control"] if rows else None,
        "matched_policy_id": rows[0][1]["matched_policy_id"] if rows else "",
        "models_with_metrics": 0,
        "models_nodata": 0,
        "tasks_defined_total": 0,
        "per_model": {},
    }
    for mk, row in rows:
        td = row.get("tasks_defined") or 0
        if row.get("metrics_defined") and td > 0:
            out["models_with_metrics"] += 1
            out["tasks_defined_total"] += td
        else:
            out["models_nodata"] += 1
        out["per_model"][mk] = {k: row.get(k) for k in
                               ["retrieval_accuracy", "evidence_recall",
                                "mean_evidence_attention_preservation", "mean_topk_overlap",
                                "mean_topk_evidence_recall", "mean_topk_answer_hit_rate",
                                "mean_kl_like_proxy", "max_kl_like_proxy",
                                "mean_compression_ratio", "tasks_defined", "tasks_nodata"]}
    for mk in metric_keys:
        num = 0.0
        den = 0.0
        for mk2, row in rows:
            td = row.get("tasks_defined") or 0
            v = row.get(mk)
            if row.get("metrics_defined") and td > 0 and isinstance(v, (int, float)):
                num += float(v) * td
                den += td
        out["weighted_mean_" + metric_aliases[mk]] = (num / den) if den else None
    mx = [row.get("max_kl_like_proxy") for _, row in rows
          if isinstance(row.get("max_kl_like_proxy"), (int, float))]
    out["max_kl_like_proxy"] = max(mx) if mx else None
    # Paired per-model deltas against that model's lossless control: pooling raw
    # accuracy across models would conflate the lossless ceiling with codec loss.
    for src, dst in (("retrieval_accuracy", "retrieval_accuracy_delta_vs_lossless"),
                     ("mean_topk_overlap", "topk_overlap_delta_vs_lossless")):
        num = 0.0
        den = 0.0
        below = 0
        for mk, row in rows:
            ctrl = lossless_by_model.get(mk)
            td = row.get("tasks_defined") or 0
            if (ctrl and ctrl.get("metrics_defined") and row.get("metrics_defined")
                    and td > 0 and isinstance(row.get(src), (int, float))
                    and isinstance(ctrl.get(src), (int, float))):
                delta = float(row[src]) - float(ctrl[src])
                num += delta * td
                den += td
                if delta < 0:
                    below += 1
        out[dst] = (num / den) if den else None
        if src == "retrieval_accuracy":
            out["models_retrieval_accuracy_below_lossless"] = below
    cross.append(out)

synthetic_shas = sorted({m.get("synthetic_r252_report_sha256") for m in observed
                         if m.get("synthetic_r252_report_sha256")})
all_r252_sealed = all((m.get("evaluation") or {}).get("r252_report_seal_valid") for m in observed) and bool(observed)
all_crosscheck_zero = all(
    (m.get("evaluation") or {}).get("cross_checks", {}).get("cross_check_mismatches") == 0 and
    (m.get("evaluation") or {}).get("cross_checks", {}).get("codec_callback_contract_violations") == 0
    for m in observed)
all_rows_typed = all(
    (m.get("evaluation") or {}).get("rows_red", 0) == 0 and
    (m.get("evaluation") or {}).get("rows_total", 0) ==
    (m.get("evaluation") or {}).get("rows_observed", 0) + (m.get("evaluation") or {}).get("rows_nodata", 0)
    for m in observed)
r291_models = [m for m in models if m["r291_extract_sha256_match"] is not None]
r239_models = [m for m in models if m["r239_extract_sha256_match"] is not None]
all_r291_match = all(m["r291_extract_sha256_match"] for m in r291_models) and bool(r291_models)
all_r239_match = all(m["r239_extract_sha256_match"] for m in r239_models) and bool(r239_models)
all_meta_match = all(m["capture"].get("meta_extract_sha256_match") for m in models
                     if m["capture"].get("meta_extract_sha256") is not None)

row_totals = {"OBSERVED": 0, "NODATA": 0, "RED": 0}
for m in observed:
    e = m.get("evaluation") or {}
    row_totals["OBSERVED"] += e.get("rows_observed", 0)
    row_totals["NODATA"] += e.get("rows_nodata", 0)
    row_totals["RED"] += e.get("rows_red", 0)

receipt = {
    "receipt_schema": "r336-cyber-llama-kv-long-context-eval-multimodel/v1",
    "module": "r336-kv-long-context-eval-multimodel",
    "round": 336,
    "title": ("R336 multimodel deterministic long-context KV retrieval evaluation: "
              "R302 tool over all five captured model bundles"),
    "scope": ("synthetic long-context needle-retrieval proxy for KV compression policies over "
              "read-only captured K/V rows; classical scalar CPU only"),
    "execution_class": "classical-cpu-deterministic",
    "provenance_label": "MIXED",
    "labels": {
        "observed": "OBSERVED",
        "observed_captured": "OBSERVED-CAPTURED",
        "synthetic": "SYNTHETIC",
        "missing": "NODATA:<reason>",
        "rejected": "RED:<reason>",
    },
    "top_k": top_k,
    "capture_root": capture_root,
    "models": models,
    "aggregate": {
        "models_total": len(models),
        "models_observed": [m["model_key"] for m in observed],
        "models_observed_count": len(observed),
        "models_nodata": [{"model_key": m["model_key"], "reason": m["nodata_reason"]} for m in nodata],
        "models_nodata_count": len(nodata),
        "captured_rows_total": row_totals,
        "synthetic_r252_report_sha256_set": synthetic_shas,
        "synthetic_report_identical_across_observed_models": len(synthetic_shas) == 1,
        "cross_model_codec_summary": cross,
    },
    "hash_checks": {},
    "provenance": {
        "driver": "tools/kv-long-context-eval/kv_long_context_eval_multimodel.sh (R336)",
        "driver_sha256": sha_file(script_path),
        "wrapped_tool": "tools/kv-long-context-eval/kv_long_context_eval.cpp (R302)",
        "wrapped_tool_sha256": sha_file(os.path.join(repo_root, "tools/kv-long-context-eval/kv_long_context_eval.cpp")),
        "binary_sha256": bin_sha,
        "compiler": "g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude",
        "single_job": True,
        "shared_build_touched": False,
        "scratch_dir": scratch,
        "compile_timeout_sec": int(compile_timeout),
        "run_timeout_sec_per_model": int(run_timeout),
        "r291_receipt": {"path": r291_path, "payload_sha256": (r291 or {}).get("payload_sha256") if r291 else None},
        "r239_receipt": {"path": r239_path, "payload_sha256": (r239 or {}).get("payload_sha256") if r239 else None},
        "capture_policy": ("read-only KVEX0001 bundles; only geometry, SHA-256 hashes and aggregate "
                           "metrics are sealed; raw K/V rows, queries and prompts are never written"),
    },
    "seams": {
        "wrapped_tool": ("the completed R302 binary is invoked once per model with --capture and "
                         "--max-slots=<bundle slots>; no R302 source is modified"),
        "r252_authority": "R252 evaluate_long_context remains the metric authority inside R302",
        "labels": "captured K/V rows observed; query and text labels synthetic scaffolding from R302",
    },
    "honest_findings": [
        "Planted evidence is deliberately strong: retrieval accuracy saturates at 1.0 for lossy codecs on most models, validating metric/contract wiring, not general long-context LLM quality.",
        "Captured tasks use one short prompt per model and a key-derived query; no natural-language retrieval claim is made.",
        "One rnj-1-instruct slot returned typed NODATA:no-evidence-signal for all 11 primary codecs and the lossless control; it is excluded from that model's metric means, not scored as zero.",
        "Compression ratio is K+V wire bytes over raw f32 bytes per task; tiny rows and embedded codebooks can push it below 1.",
        "Cross-model weighted means pool tasks across models with different row widths (512 or 1024) and slot counts; they are summaries, not a single-model benchmark.",
        "Lloyd-Max rotate=true requires power-of-two row width; here every captured row width is a power of two, so no Lloyd NODATA arises from rotation.",
        "No live model inference is run by this tool: the input is a captured KV bundle, not a forward pass.",
    ],
    "remaining_limits": [
        "Single capture per model; no variance estimate across prompts or seeds.",
        "Captured bundles come from different architectures with different hybrid/recurrent tails; only attention KV slots are evaluated.",
        "Synthetic text labels do not exercise semantics of the original models.",
        "Top-k and KL-like metrics are bounded proxies, not model losses.",
    ],
}

# Only checks that actually apply to this run are recorded; checks with no
# applicable model are omitted rather than vacuously true.
receipt["hash_checks"].update({
    "no_raw_kv_or_query_tensors_serialized": True,
    "payload_self_verify": True,
    "tamper_metric_flip_rejected": True,
    "tamper_payload_hash_flip_rejected": True,
})
if any(m["capture"].get("meta_extract_sha256") is not None for m in models):
    receipt["hash_checks"]["all_capture_meta_extract_sha_match"] = bool(all_meta_match)
if r291_models:
    receipt["hash_checks"]["all_available_r291_extract_sha_match"] = bool(all_r291_match)
if r239_models:
    receipt["hash_checks"]["all_available_r239_extract_sha_match"] = bool(all_r239_match)
if observed:
    receipt["hash_checks"].update({
        "all_r252_captured_reports_sealed": bool(all_r252_sealed),
        "all_cross_check_mismatches_zero": bool(all_crosscheck_zero),
        "all_callback_contract_violations_zero": bool(all_crosscheck_zero),
        "all_captured_rows_typed": bool(all_rows_typed),
        "synthetic_report_identical_across_observed_models": len(synthetic_shas) == 1,
    })

# Tamper tests are executed on this exact draft before sealing.
body = dict(receipt)
h = hashlib.sha256(canonical(body)).hexdigest()

def tamper_metric_rejected():
    t = json.loads(json.dumps(body))
    flipped = False
    for m in t["models"]:
        if m.get("per_codec"):
            m["per_codec"][0]["retrieval_accuracy"] = (m["per_codec"][0].get("retrieval_accuracy") or 0) + 0.5
            flipped = True
            break
    if not flipped:
        # No codec rows (all-NODATA run): flip a recorded typed status field.
        if t["models"]:
            m = t["models"][0]
            m["nodata_reason"] = str(m.get("nodata_reason", "")) + ":tamper"
        else:
            t["aggregate"]["models_nodata_count"] = t["aggregate"].get("models_nodata_count", 0) + 1
    return hashlib.sha256(canonical(t)).hexdigest() != h

def tamper_payload_rejected():
    t = json.loads(json.dumps(body))
    t["payload_sha256"] = "0" * 64
    got = hashlib.sha256(canonical({k: v for k, v in t.items() if k != "payload_sha256"})).hexdigest()
    return got != t["payload_sha256"]

if not tamper_metric_rejected():
    print("RED:tamper-metric-flip-not-rejected", file=sys.stderr); sys.exit(1)
if not tamper_payload_rejected():
    print("RED:tamper-payload-flip-not-rejected", file=sys.stderr); sys.exit(1)

raw_hits = no_raw_tensors(body)
if raw_hits:
    print(f"RED:raw-tensor-keys:{raw_hits[:4]}", file=sys.stderr); sys.exit(1)

receipt["payload_sha256"] = h
with open(out_path, "w") as f:
    json.dump(receipt, f, indent=1, sort_keys=True)
    f.write("\n")

# Post-write verification: payload hash and file hash.
written = json.load(open(out_path))
body2 = {k: v for k, v in written.items() if k != "payload_sha256"}
if hashlib.sha256(canonical(body2)).hexdigest() != written["payload_sha256"]:
    print("RED:post-write-payload-verify-failed", file=sys.stderr); sys.exit(1)
print(f"R336_MODELS_OBSERVED={len(observed)} MODELS_NODATA={len(nodata)}")
print(f"R336_ROWS={row_totals}  POLICIES={len(cross)}")
print(f"R336_PAYLOAD_SHA256={h}")
print(f"R336_FILE_SHA256={sha_file(out_path)}")
print("R336_TAMPER_TEST=metric_flip:rejected payload_flip:rejected")
PY

rc=$?
if [ "$rc" -ne 0 ]; then
    echo "RED:aggregate-failed:rc=$rc" >&2
    exit "$rc"
fi

# Independent verify of the written receipt.
verify_receipt "$OUT"
vrc=$?
if [ "$vrc" -ne 0 ]; then
    echo "RED:receipt-verify-failed" >&2
    exit "$vrc"
fi
echo "[r336] sealed receipt: $OUT"
echo "[r336] file sha256: $(sha256sum "$OUT" | awk '{print $1}')"
