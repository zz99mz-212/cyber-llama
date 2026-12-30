#!/usr/bin/env python3
"""P2-MR1 bounded live-model evaluation wrapper (owned new R&D script).

Reads the confirm driver JSON's live_prompts_manifest (48 fixed prompts =
12 confirm queries x 4 arms), writes prompts.tsv, runs the compiled minimal
generator under an exclusive flock with CPU-only greedy decoding, and writes
a scored result JSON. No network. Honest NODATA rows are preserved.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def nodata_like(s):
    t = s.lower()
    keys = ["nodata", "not enough", "insufficient", "unknown", "cannot determine",
            "can not determine", "ambiguous", "abstain", "no unique"]
    return any(k in t for k in keys)


def score_row(row, manifest_entry):
    truth = row.get("truth", "")
    text = row.get("text", "")
    exact = bool(truth) and norm(text) == norm(truth)
    contains = bool(truth) and norm(truth) in norm(text) and bool(norm(text))
    nod = nodata_like(text)
    if truth:
        correct = exact
    else:
        correct = nod
    # gated final answer if L-Gated
    gated_final = text
    if row.get("arm") == "L-Gated":
        gated_final = manifest_entry.get("router_gated_answer", "") if manifest_entry.get("router_gated_ok") else "NODATA"
    if truth:
        gated_correct = norm(gated_final) == norm(truth)
    else:
        gated_correct = nodata_like(gated_final)
    return {
        "exact_normalized_match": exact,
        "contains_truth": contains,
        "nodata_like": nod,
        "correct_by_rule": correct,
        "gated_final": gated_final,
        "gated_correct_by_rule": gated_correct,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--lock", default="/tmp/opencode/gpu_rx6600.lock")
    ap.add_argument("--lock-timeout", type=int, default=1800)
    ap.add_argument("--max-seconds", type=float, default=900.0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    conf = json.load(open(args.confirm_json, encoding="utf-8"))
    manifest = conf.get("live_prompts_manifest") or []
    if not isinstance(manifest, list) or not manifest:
        print(json.dumps({"status": "NODATA:no-live-prompts-manifest"}))
        return 2
    tsv_path = os.path.join(args.out_dir, "live_prompts.tsv")
    cols = ["prompt_id", "arm", "qid", "family", "family_name", "truth", "path",
            "est_tokens", "router_gated_ok", "router_gated_answer"]
    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for e in manifest:
            row = [
                e["prompt_id"], e["arm"], e["qid"], str(e["family"]),
                e["family_name"], e["truth"], e["path"], str(e["est_tokens"]),
                "1" if e.get("router_gated_ok") else "0",
                e.get("router_gated_answer", ""),
            ]
            row = [re.sub(r"[\t\r\n]+", " ", str(x)) for x in row]
            f.write("\t".join(row) + "\n")
    model_sha = sha256_file(args.model)
    bin_sha = sha256_file(args.binary)
    raw_out = os.path.join(args.out_dir, "live_raw.json")
    cmd = ["flock", "-w", str(args.lock_timeout), args.lock,
           "nice", "-n", "10", args.binary,
           "--model", args.model,
           "--prompts-tsv", tsv_path,
           "--out", raw_out,
           "--model-sha256", model_sha,
           "--ctx", "2048", "--max-new", "32", "--threads", "4",
           "--batch", "128", "--max-seconds", str(args.max_seconds)]
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": os.environ.get("HOME", "/home/mike"),
        "CYBER_LLAMA_DEV_MODE": "1",
    }
    run = subprocess.run(cmd, capture_output=True, text=True, env=env)
    scored_out = os.path.join(args.out_dir, "live_scored.json")
    result = {
        "schema": "p2mr1.live_model_eval.scored.v1",
        "command": cmd,
        "rc": run.returncode,
        "stderr_tail": run.stderr[-2000:],
        "model_path": args.model,
        "model_sha256": model_sha,
        "binary_path": args.binary,
        "binary_sha256": bin_sha,
        "prompts_tsv_sha256": sha256_file(tsv_path),
        "manifest_entries": len(manifest),
        "status": "NODATA:live-run-failed" if run.returncode != 0 else "OBSERVED",
        "rows": [],
        "summary_by_arm": {},
        "summary_by_arm_family": {},
    }
    if run.returncode == 0 and os.path.exists(raw_out):
        raw = json.load(open(raw_out, encoding="utf-8"))
        result["raw_meta"] = {k: v for k, v in raw.items() if k != "rows"}
        by_pid = {e["prompt_id"]: e for e in manifest}
        agg = {}
        agg_fam = {}
        for row in raw.get("rows", []):
            ent = by_pid.get(row.get("prompt_id"), {})
            sc = score_row(row, ent)
            merged = dict(row)
            merged.update(sc)
            merged["router_gated_ok"] = bool(ent.get("router_gated_ok"))
            merged["router_gated_answer"] = ent.get("router_gated_answer", "")
            result["rows"].append(merged)
            key = row.get("arm", "?")
            fkey = (key, row.get("family_name", "?"))
            for container, k in ((agg, key), (agg_fam, fkey)):
                d = container.setdefault(k, {
                    "n": 0, "observed": 0, "exact_normalized_match": 0,
                    "contains_truth": 0, "nodata_like": 0, "correct_by_rule": 0,
                    "gated_correct_by_rule": 0, "prompt_tokens": 0,
                    "gen_tokens": 0, "wall_ms": 0.0,
                })
                d["n"] += 1
                if row.get("status") == "OBSERVED":
                    d["observed"] += 1
                for fld in ("exact_normalized_match", "contains_truth", "nodata_like",
                            "correct_by_rule", "gated_correct_by_rule"):
                    if sc[fld]:
                        d[fld] += 1
                d["prompt_tokens"] += int(row.get("prompt_tokens", 0))
                d["gen_tokens"] += int(row.get("gen_tokens", 0))
                d["wall_ms"] += float(row.get("wall_ms", 0.0))
        result["summary_by_arm"] = agg
        result["summary_by_arm_family"] = {f"{k[0]}__{k[1]}": v for k, v in agg_fam.items()}
        result["status"] = "OBSERVED" if any(r.get("status") == "OBSERVED" for r in result["rows"]) else "NODATA:no-observed-rows"
    elif run.returncode != 0:
        result["status"] = f"NODATA:locked-or-run-failed:rc{run.returncode}"
    with open(scored_out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({
        "status": result["status"],
        "rc": run.returncode,
        "scored_out": scored_out,
        "n_rows": len(result["rows"]),
        "raw_meta": result.get("raw_meta", {}),
        "summary_by_arm": result["summary_by_arm"],
    }, indent=2, sort_keys=True))
    return 0 if result["status"] == "OBSERVED" else 1


if __name__ == "__main__":
    sys.exit(main())
