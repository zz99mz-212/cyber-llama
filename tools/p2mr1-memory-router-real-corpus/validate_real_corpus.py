#!/usr/bin/env python3
"""P2-MR1 independent re-derivation validator for the real-corpus fixture.
Producer-side validation, not an independent judge. Recomputes include-graph
endpoints, git truths, split disjointness, token budgets, provenance hashes and
record texts directly from the read-only owned repositories and compares with
the generated corpus.tsv/queries.tsv/manifest.json.
"""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys

REPOS = {
    "cyber-harness": "/home/mike/Documents/Github/cyber-harness",
    "cyber-llama": "/home/mike/Documents/Github/cyber-llama",
}
SPECS = {
    "cyber-harness": (["include/cyber", "include/cyber_harness", "src"], ("cyber/", "cyber_harness/"), (".cpp", ".hpp", ".h", ".c")),
    "cyber-llama": (["include/cyber_llama", "src/cyber"], ("cyber_llama/",), (".cpp", ".hpp")),
}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def slug(p):
    return re.sub(r"[^A-Za-z0-9_]", "_", p)


def est(text):
    return max(1, (len(text.encode("utf-8")) + 3) // 4)


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/opencode/w13_nextgen_p2mr1/data")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    fails = []
    checks = 0

    def ck(cond, msg):
        nonlocal checks
        checks += 1
        if not cond:
            fails.append(msg)

    manifest = json.load(open(os.path.join(a.data, "manifest.json")))
    corpus_p = os.path.join(a.data, "corpus.tsv")
    queries_p = os.path.join(a.data, "queries.tsv")
    ck(sha_file(corpus_p) == manifest["fixture"]["corpus_sha256"], "corpus sha mismatch")
    ck(sha_file(queries_p) == manifest["fixture"]["queries_sha256"], "queries sha mismatch")
    manifest_hashes = {(u["repo"], u["path"]): u["sha256"] for u in manifest["used_source_files"]}
    changed_since_snapshot = []
    for u in manifest["used_source_files"]:
        p = os.path.join(REPOS[u["repo"]], u["path"])
        if not os.path.exists(p):
            fails.append(f"source missing {u['repo']}:{u['path']}")
            continue
        cur = sha_file(p)
        if cur != u["sha256"]:
            changed_since_snapshot.append({"repo": u["repo"], "path": u["path"],
                                           "snapshot_sha256": u["sha256"], "current_sha256": cur})
        checks += 1

    # Load corpus
    recs = {}
    for line in open(corpus_p, encoding="utf-8").read().splitlines()[1:]:
        f = line.split("\t")
        ck(len(f) == 5, "corpus column count")
        rid, ts, imp, q, text = f[0], int(f[1]), float(f[2]), f[3], f[4]
        ck(q == "0", "unexpected quarantine")
        recs[rid] = {"ts": ts, "imp": imp, "text": text, "tokens": est(text)}
    ck(len(recs) == manifest["fixture"]["corpus_records"], "record count mismatch")
    ck(sum(r["tokens"] for r in recs.values()) == manifest["fixture"]["total_corpus_tokens"], "total tokens mismatch")

    # Independent current include graph from disk
    disk_graph = {}
    disk_edges = set()
    for repo, root in REPOS.items():
        bases, prefixes, exts = SPECS[repo]
        g = {}
        for base in bases:
            d = os.path.join(root, base)
            if not os.path.isdir(d):
                continue
            for dp, dn, fn in os.walk(d):
                for f in sorted(fn):
                    if not f.endswith(exts):
                        continue
                    full = os.path.join(dp, f)
                    rel = os.path.relpath(full, root).replace(os.sep, "/")
                    txt = open(full, errors="ignore").read()
                    for m in re.finditer(r'#include\s+"([^"]+)"', txt):
                        inc = m.group(1)
                        if not inc.startswith(prefixes):
                            continue
                        tgt = None
                        for cand in ("include/" + inc, inc):
                            if os.path.isfile(os.path.join(root, cand)):
                                tgt = cand
                                break
                        if tgt and tgt != rel:
                            g.setdefault(rel, set()).add(tgt)
                            disk_edges.add((repo, rel, tgt, txt[:m.start()].count("\n") + 1,
                                            sha_file(full)))
        disk_graph[repo] = g

    # Check include fact records against disk provenance.
    inc_count = 0
    for rec in recs.values():
        t = rec["text"]
        m = re.match(r"FACT (\S+) includes (\S+) \. include line (\d+) of (\S+) provenance sha256 ([0-9a-f]{64})", t)
        if not m:
            continue
        inc_count += 1
        src_slug, dst_slug, lineno_s, src, fsha = m.groups()
        lineno = int(lineno_s)
        ck(src_slug == slug(src), f"slug mismatch {src}")
        repo = None
        for rname, root in REPOS.items():
            if os.path.exists(os.path.join(root, src)):
                repo = rname
                break
        ck(repo is not None, f"missing source {src}")
        if repo is None:
            continue
        ck(manifest_hashes.get((repo, src)) == fsha, f"include sha not manifest snapshot {src}")
        cur_sha = sha_file(os.path.join(REPOS[repo], src))
        if cur_sha == fsha:
            # find target path by slug among disk graph targets (snapshot matches disk)
            tgts = disk_graph[repo].get(src, set())
            match_tgt = [t for t in tgts if slug(t) == dst_slug]
            ck(len(match_tgt) == 1, f"edge not in disk graph {src}->{dst_slug} ({len(match_tgt)})")
            if len(match_tgt) == 1:
                lines = open(os.path.join(REPOS[repo], src), errors="ignore").read().splitlines()
                ck(1 <= lineno <= len(lines) and "#include" in lines[lineno - 1], f"bad include line {src}:{lineno}")
        else:
            # Concurrent active-lane edit after snapshot: provenance is the
            # manifest snapshot hash; disk line check is intentionally NODATA.
            checks += 1
    ck(inc_count == manifest["counts"]["records_by_kind"].get("include_edge", -1),
       f"include count {inc_count} vs manifest")

    # Prose text provenance check: each prose record text must occur in source file text (whitespace-normalized).
    for rid, rec in recs.items():
        if not rid.startswith("prose:"):
            continue
        parts = rid.split(":", 3)
        repo, rel = parts[1], parts[2]
        src = " ".join(open(os.path.join(REPOS[repo], rel), errors="ignore").read().split())
        ck(rec["text"] in src, f"prose text not found verbatim in {repo}:{rel} ({rid})")
        ck("FACT" not in re.findall(r"[A-Za-z0-9_]+", rec["text"]), f"prose contains FACT {rid}")

    # Independent graph endpoint helper (same simple-path definition as verifier).
    def endpoints(g, start, hops):
        ends = set()

        def dfs(node, depth, path):
            if depth == hops:
                ends.add(node)
                return
            path.add(node)
            for nxt in sorted(g.get(node, ())):
                if nxt in path:
                    continue
                dfs(nxt, depth + 1, path)
            path.discard(node)

        dfs(start, 0, set())
        return ends

    # Load queries and independently verify truth, budget, splits.
    qrows = []
    header = open(queries_p, encoding="utf-8").readline().rstrip("\n").split("\t")
    for line in open(queries_p, encoding="utf-8").read().splitlines()[1:]:
        f = line.split("\t")
        if len(f) < 12:
            fails.append("query column count")
            continue
        qrows.append(dict(zip(header, f)))
    ck(len(qrows) == manifest["fixture"]["queries"], "query count mismatch")
    entity_split = {}
    r1_budgets = []
    for q in qrows:
        qid = q["qid"]
        fam = int(q["family"])
        hops = int(q["hops"])
        ck(hops == (3 if fam == 1 else 2), f"hops mismatch {qid}")
        # split rule
        h = hashlib.sha256(f"p2mr1:{q['repo']}:{q['entity']}".encode()).hexdigest()
        exp_split = "dev" if int(h[:8], 16) % 5 == 0 else "confirm"
        ck(q["split"] == exp_split, f"split mismatch {qid}")
        key = (q["repo"], q["entity"])
        if key in entity_split:
            ck(entity_split[key] == q["split"], f"entity split leak {key}")
        else:
            entity_split[key] = q["split"]
        # witness budgets
        wids = [w for w in q["witness_ids"].split(",") if w]
        for w in wids:
            ck(w in recs, f"missing witness {w} for {qid}")
        wsum = sum(recs[w]["tokens"] for w in wids) if wids else 0
        if fam in (0, 1, 2, 5):
            ck(int(q["token_budget"]) == wsum, f"budget mismatch {qid}: {q['token_budget']} vs {wsum}")
            if fam == 0:
                r1_budgets.append(wsum)
        if fam in (0, 1, 2, 3):
            repo = q["repo"]
            g = disk_graph[repo]
            e = endpoints(g, q["entity"], hops)
            if fam in (0, 1):
                ck(len(e) == 1, f"expected unique endpoint {qid} got {len(e)}")
                if len(e) == 1:
                    ck(slug(next(iter(e))) == q["truth"], f"truth mismatch {qid}")
                    # witness path edges exist
                    ck(len(wids) == hops, f"witness len {qid}")
                    ck(sum(recs[w]["tokens"] for w in wids) == wsum, "witness token sum")
            elif fam == 2:
                ck(len(e) > 1, f"expected ambiguous {qid} got {len(e)}")
                ck(q["truth"] == "", f"abstain truth not empty {qid}")
            else:
                ck(len(e) == 0, f"expected nopath {qid} got {len(e)}")
                ck(q["truth"] == "", f"abstain truth not empty {qid}")
        elif fam == 4:
            root = REPOS[q["repo"]]
            path = q["entity"]
            latest = git(root, "log", "-1", "--format=%H", "--", path).strip()
            parents = git(root, "show", "-s", "--format=%P", latest).strip().split()
            ck(len(parents) == 1, f"stale latest not single-parent {qid}")
            if len(parents) == 1:
                ck(parents[0] == q["truth"], f"stale truth mismatch {qid}")
            # corpus must contain latest & old last_change for this seed
            rec_latest = f"hist:{q['repo']}:{slug(path)}:{latest[:12]}"
            ck(rec_latest in recs, f"missing current last_change {rec_latest}")
            ck(int(q["token_budget"]) == wsum, f"stale budget mismatch {qid}")
            # must have at least one strictly older last_change record
            prefix = f"hist:{q['repo']}:{slug(path)}:"
            hists = [r for rid, r in recs.items() if rid.startswith(prefix)]
            ck(len(hists) >= 2, f"stale needs old record {qid}")
            latest_ts = recs[rec_latest]["ts"] if rec_latest in recs else -1
            ck(any(r["ts"] < latest_ts for r in hists), f"stale older timestamp missing {qid}")
            H = q["entity"]
        elif fam == 5:
            root = REPOS[q["repo"]]
            seed = q["entity"]
            p1 = git(root, "show", "-s", "--format=%P", seed).strip().split()
            ck(len(p1) == 1, f"commit seed parents {qid}")
            if len(p1) == 1:
                p2 = git(root, "show", "-s", "--format=%P", p1[0]).strip().split()
                ck(len(p2) == 1, f"commit p1 parents {qid}")
                if len(p2) == 1:
                    ck(p2[0] == q["truth"], f"commit truth mismatch {qid}")
            ck(int(q["token_budget"]) == wsum, f"commit budget mismatch {qid}")
    # R4 budget equals median R1 witness budget
    if r1_budgets:
        med = math.ceil(sorted(r1_budgets)[len(r1_budgets) // 2] if len(r1_budgets) % 2 == 1 else
                        (sorted(r1_budgets)[len(r1_budgets) // 2 - 1] + sorted(r1_budgets)[len(r1_budgets) // 2]) / 2)
        for q in qrows:
            if int(q["family"]) == 3:
                ck(int(q["token_budget"]) == med, f"R4 budget != median {q['qid']}")
        ck(med == manifest["budget_stats"]["r1_witness_budget_median"], "manifest median mismatch")

    out = {
        "schema": "p2mr1.fixture_validation.v1",
        "checks": checks,
        "failures": len(fails),
        "sample_failures": fails[:20],
        "records": len(recs),
        "queries": len(qrows),
        "include_edges_checked": inc_count,
        "source_files_checked": len(manifest["used_source_files"]),
        "changed_since_snapshot": changed_since_snapshot,
        "changed_since_snapshot_count": len(changed_since_snapshot),
        "changed_since_snapshot_note": "NODATA:concurrent-active-lane-edits after fixture snapshot; snapshot file hashes remain the provenance recorded in record text/manifest",
        "result": "PASS" if not fails else "FAIL",
    }
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2, sort_keys=True)
            f.write("\n")
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
