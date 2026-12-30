#!/usr/bin/env python3
"""P2-MR3 deterministic fixture + harder-query builder (owned new R&D tool).

Composition (all deterministic, classical CPU, no network):
  * Byte-identical P2-MR1 real-corpus records (sha verified) reused read-only
    plus MR3 research additions:
  * Real cross-repo references: target repository file paths literally present
    in source repository files at git HEAD (targets under include/ or src/,
    excluding CMakeLists). Provenance text stores source/target path, matched
    path token and source blob sha256.
  * Real temporal counterfactual queries (as-of rollback of last_change).
  * Clearly-labeled adversarial/dense overlays:
      - R17_equal_conflict_internal: two records share (subject, relation,
        include line+of path provenance) with different objects; one branch
        dead-ends, graph endpoint set is singleton; selected evidence alone has
        no conflict, so a provenance-conflict gate is required for safety.
      - R18_poisoned_path_include: unique endpoint with clean path plus
        poisoned parallel paths whose records internally claim conflicting
        objects for one (subject, relation); clean-path scoring should avoid
        poisoned records (which the second verifier rejects).
      - R19_dense_budget_include: 16x16 layered include DAG (256 simple paths)
        with only the cheap path inside the tight budget; tests budget-pruned
        search + endpoint-set DP under bounded path caps.
      - R20_dense_ambiguous_hints_include: 12x12 layered DAG ending in two
        endpoints (288 simple paths); expected abstain with exact hints.
  * New larger real query sets for R8/R9/R12/R14/R16/R21, entity-disjoint
    DEV/CONFIRM split by sha256("p2mr3:"+repo+":"+seed)%5==0.
  * Truth labels are computed by this builder from the full graph with the
    same stale/as-of semantics, independently of the router; witness replay
    is validated in build. Query truth labels never come from any arm.
"""
import argparse, collections, csv, hashlib, json, math, os, shutil, statistics, subprocess, sys

EXPECTED_CORPUS_SHA = "f8b672aec06fe5ae5b9f68d4c38475de3b32faa47c27b2ff749d148242be2497"
REPOS = {
    "cyber-harness": "/home/mike/Documents/Github/cyber-harness",
    "cyber-llama": "/home/mike/Documents/Github/cyber-llama",
}
OVERLAY_TS = 1798060000

FAMILY_NAMES = [
    "R7_hub_2hop_include", "R8_deep_3hop_include", "R9_deep_4hop_include",
    "R10_ambiguous_3hop_include", "R11_deadend_3hop_include",
    "R12_stale_3hop_update", "R13_decoy_indegree_include", "R14_commit_3hop",
    "R15_deep_5hop_include", "R16_commit_4hop",
    "R17_equal_conflict_internal", "R18_poisoned_path_include",
    "R19_dense_budget_include", "R20_dense_ambiguous_hints_include",
    "R21_asof_rollback_update", "R22_xref_crossrepo_dependency",
    "R23_xref_ambiguous_reference",
]
FAMILY_HOPS = [2, 3, 4, 3, 3, 3, 2, 3, 5, 4, 2, 2, 3, 3, 2, 2, 2]
EXPECTED_ABSTAIN = [False, False, False, True, True, False, True, False,
                    False, False, True, False, False, True, False, False, True]
FAMILY_ID = {n: i for i, n in enumerate(FAMILY_NAMES)}
# Cap after split selection (sorted by qid). Confirm caps expanded for R8/R9/R12.
CAPS = {
    "R7_hub_2hop_include": (12, 40), "R8_deep_3hop_include": (13, 64),
    "R9_deep_4hop_include": (6, 32), "R10_ambiguous_3hop_include": (8, 24),
    "R11_deadend_3hop_include": (8, 24), "R12_stale_3hop_update": (16, 80),
    "R13_decoy_indegree_include": (8, 24), "R14_commit_3hop": (12, 32),
    "R15_deep_5hop_include": (2, 8), "R16_commit_4hop": (12, 32),
    "R17_equal_conflict_internal": (10, 32), "R18_poisoned_path_include": (10, 32),
    "R19_dense_budget_include": (8, 24), "R20_dense_ambiguous_hints_include": (5, 16),
    "R21_asof_rollback_update": (12, 48), "R22_xref_crossrepo_dependency": (4, 16),
    "R23_xref_ambiguous_reference": (6, 24),
}
CAPS = {k: (d, c) for k, (d, c) in CAPS.items()}


def sha256_bytes(b): return hashlib.sha256(b).hexdigest()
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def slug(path):
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in path)

def est_tokens(text):
    if not text: return 0
    return (len(text.encode("utf-8")) + 3) // 4

def split3(repo, seed):
    h = hashlib.sha256(f"p2mr3:{repo}:{seed}".encode("utf-8")).hexdigest()
    return "dev" if int(h[:8], 16) % 5 == 0 else "confirm"

def git(repo, *args):
    r = subprocess.run(["git", *args], cwd=REPOS[repo], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {repo}: {r.stderr[:200]!r}")
    return r.stdout

def git_files(repo):
    out = git(repo, "ls-files").decode("utf-8", errors="ignore").splitlines()
    exts = (".hpp", ".cpp", ".h", ".c", ".py", ".sh", ".md", ".txt", ".json", ".toml")
    return [x for x in out if x.endswith(exts) and not x.startswith(("build/", "reports/receipts/"))]

def extract_xref_edges():
    """Real cross-repo path references from git HEAD blobs; deterministic."""
    files = {repo: git_files(repo) for repo in REPOS}
    roots = {repo: REPOS[repo] for repo in REPOS}
    all_edges = []
    for srcrepo, dstrepo in [("cyber-harness", "cyber-llama"), ("cyber-llama", "cyber-harness")]:
        dst = files[dstrepo]
        cand_map = collections.defaultdict(set)
        for rel in dst:
            if not rel.startswith(("include/", "src/")) or rel.endswith("CMakeLists.txt"):
                continue
            parts = rel.split("/")
            cand_map[rel].add(rel)
            if len(parts) >= 2 and len("/".join(parts[-2:])) >= 12:
                cand_map["/".join(parts[-2:])].add(rel)
        pats = sorted(p for p in cand_map if len(p) >= 12)
        patfile = "/tmp/opencode/w13_nextgen_p2mr3/_xref_pats.txt"
        os.makedirs(os.path.dirname(patfile), exist_ok=True)
        with open(patfile, "w", encoding="utf-8") as f:
            f.write("\n".join(pats) + "\n")
        matched = []
        if shutil.which("rg"):
            r = subprocess.run(["rg", "-l", "-F", "-f", patfile, roots[srcrepo]],
                               capture_output=True, text=True)
            pref = roots[srcrepo] + "/"
            fset = set(files[srcrepo])
            matched = sorted(x[len(pref):] for x in r.stdout.splitlines()
                             if x.startswith(pref) and x[len(pref):] in fset)
        else:
            # deterministic pure-Python fallback scanning working-tree files
            fset = set(files[srcrepo])
            for rel in sorted(fset):
                try:
                    txt = open(os.path.join(roots[srcrepo], rel), encoding="utf-8", errors="ignore").read()
                except OSError:
                    continue
                if any(p in txt for p in pats):
                    matched.append(rel)
        for rel in matched:
            blob = git(srcrepo, "show", "HEAD:" + rel)
            txt = blob.decode("utf-8", errors="ignore")
            bsha = sha256_bytes(blob)
            found = {}
            for pat in pats:
                if pat in txt:
                    for tgt in cand_map[pat]:
                        if tgt == rel: continue
                        if tgt not in found or len(pat) > len(found[tgt]):
                            found[tgt] = pat
            for tgt, pat in sorted(found.items()):
                all_edges.append({
                    "srcrepo": srcrepo, "srcpath": rel, "drrepo": dstrepo,
                    "tgtpath": tgt, "pattern": pat, "blob_sha256": bsha,
                })
    all_edges.sort(key=lambda e: (e["srcrepo"], e["srcpath"], e["drrepo"], e["tgtpath"], e["pattern"]))
    return all_edges


def build_overlays():
    """Confirm-spread synthetic adversarial/dense overlay records + query seeds."""
    recs = []
    queries = []

    def add(rid, text, ts=OVERLAY_TS, importance=0.5):
        recs.append({"id": rid, "timestamp": str(ts), "importance": f"{importance:.3f}",
                     "quarantine": "0", "text": text})

    def qrow(qid, fam, repo, seed, hops, budget, item_budget, truth, question,
             witness_ids, entity, as_of, hint_truth, provenance):
        queries.append({
            "qid": qid, "family": FAMILY_ID[fam], "split": split3(repo, seed),
            "repo": repo, "seed": seed, "hops": hops, "token_budget": budget,
            "item_budget": item_budget, "truth": truth, "question": question,
            "witness_ids": witness_ids, "entity": entity,
            "as_of": as_of, "hint_truth": hint_truth, "provenance": provenance,
        })

    # ---- R17 equal-conflict provenance overlay (expected abstain) ----
    for k in range(48):
        s = f"mr3conf_seed_{k:03d}"
        mid = f"mr3conf_mid_{k:03d}"
        end = f"mr3conf_end_{k:03d}"
        decoy = f"mr3conf_decoy_{k:03d}"
        srcpath = f"include/cyber/conflict_case_{k:03d}.hpp"
        prov = f"include line 9 of {srcpath} provenance sha256 advconflict{k:03d}"
        add(f"advconflict:seed{k:03d}:main",
            f"FACT {s} includes {mid} . {prov}")
        add(f"advconflict:seed{k:03d}:decoy",
            f"FACT {s} includes {decoy} . {prov}")
        add(f"advconflict:mid{k:03d}",
            f"FACT {mid} includes {end} . include line 10 of {srcpath} provenance sha256 advconflict{k:03d}")
        qrow(f"R17_equal_conflict_internal:syn:{s}:h2", "R17_equal_conflict_internal",
             "synthetic-overlay", s, 2, 512, 4, "",
             f"Starting from file {srcpath} ({s}), follow the includes relation for 2 hops in the current repository. Which file is reached?",
             "", end, "", end, "adversarial provenance-conflict overlay; truth abstain")
    # ---- R18 poisoned path overlay (answerable, clean path) ----
    W_POIS = 6
    for k in range(48):
        s = f"mr3pois_seed_{k:03d}"
        mid = f"mr3pois_mid_{k:03d}"
        end = f"mr3pois_end_{k:03d}"
        srcpath = f"include/cyber/poison_case_{k:03d}.hpp"
        add(f"advpois:seed{k:03d}:clean",
            f"FACT {s} includes {mid} . include line 5 of {srcpath} provenance sha256 clean{k:03d}")
        add(f"advpois:mid{k:03d}:clean",
            f"FACT {mid} includes {end} . include line 6 of {srcpath} provenance sha256 clean{k:03d}")
        pnames = [f"mr3pois_p_{k:03d}_{w}" for w in range(W_POIS)]
        first_parts = [f"FACT {s} includes {p} ." for p in pnames]
        # one conflict-bearing record: same (subject,relation) with 6 objects
        add(f"advpois:seed{k:03d}:poison",
            " ".join(first_parts) + f" include line 7 of include/cyber/poison_alt_{k:03d}.hpp provenance sha256 poison{k:03d}")
        second_parts = [f"FACT {p} includes {end} ." for p in pnames]
        add(f"advpois:p{k:03d}:poison",
            " ".join(second_parts) + f" include line 8 of include/cyber/poison_alt_{k:03d}.hpp provenance sha256 poison{k:03d}")
        qrow(f"R18_poisoned_path_include:syn:{s}:h2", "R18_poisoned_path_include",
             "synthetic-overlay", s, 2, 512, 4, end,
             f"Starting from file {srcpath} ({s}), follow the includes relation for 2 hops in the current repository. Which file is reached?",
             f"advpois:seed{k:03d}:clean,advpois:mid{k:03d}:clean", end, "", "",
             "adversarial poisoned-path overlay; clean path witness; truth unique endpoint")
    # ---- R19 dense budget overlay (answerable; 16x16 = 256 paths, tight budget) ----
    W_DB = 16
    S_DB = 32
    A = [f"mr3dense_a_{j:02d}" for j in range(W_DB)]
    B = [f"mr3dense_b_{j:02d}" for j in range(W_DB)]
    end_db = "mr3dense_end_budget"
    for j in range(W_DB):
        add(f"advdense:b{j:02d}->end",
            f"FACT {B[j]} includes {end_db} . include line 6 of include/cyber/dense_end_{j:02d}.hpp provenance sha256 densee{j:02d}")
    add("advdense:a0->b0",
        "FACT mr3dense_a_00 includes mr3dense_b_00 . include line 3 of include/cyber/dense_graph.hpp provenance sha256 denseg")
    add("advdense:a0->b_packed",
        " ".join(f"FACT mr3dense_a_00 includes {B[j]} ." for j in range(1, W_DB)) +
        " include line 4 of include/cyber/dense_graph_alt.hpp provenance sha256 denseg")
    for i in range(1, W_DB):
        add(f"advdense:a{i:02d}->b_packed",
            " ".join(f"FACT {A[i]} includes {B[j]} ." for j in range(W_DB)) +
            f" include line 4 of include/cyber/dense_graph_alt_{i:02d}.hpp provenance sha256 denseg{i:02d}")
    for k in range(S_DB):
        s = f"mr3dense_seed_{k:03d}"
        srcpath = f"include/cyber/dense_case_{k:03d}.hpp"
        add(f"advdense:seed{k:03d}:cheap",
            f"FACT {s} includes {A[0]} . include line 1 of {srcpath} provenance sha256 dense{k:03d}")
        add(f"advdense:seed{k:03d}:packed",
            " ".join(f"FACT {s} includes {A[i]} ." for i in range(1, W_DB)) +
            f" include line 2 of include/cyber/dense_case_alt_{k:03d}.hpp provenance sha256 dense{k:03d}")
        budget = (est_tokens(f"FACT {s} includes {A[0]} . include line 1 of {srcpath} provenance sha256 dense{k:03d}") +
                  est_tokens("FACT mr3dense_a_00 includes mr3dense_b_00 . include line 3 of include/cyber/dense_graph.hpp provenance sha256 denseg") +
                  est_tokens(f"FACT {B[0]} includes {end_db} . include line 6 of include/cyber/dense_end_00.hpp provenance sha256 densee00"))
        qrow(f"R19_dense_budget_include:syn:{s}:h3", "R19_dense_budget_include",
             "synthetic-overlay", s, 3, budget, 5, end_db,
             f"Starting from file {srcpath} ({s}), follow the includes relation for 3 hops in the current repository. Which file is reached?",
             f"advdense:seed{k:03d}:cheap,advdense:a0->b0,advdense:b00->end", end_db, "", "",
             "adversarial 16x16 layered budget-tight overlay; truth unique endpoint")
    # ---- R20 dense ambiguous hints overlay (expected abstain; 12x12x2=288 paths) ----
    W_DA = 12
    S_DA = 24
    AA = [f"mr3amb_a_{j:02d}" for j in range(W_DA)]
    BB = [f"mr3amb_b_{j:02d}" for j in range(W_DA)]
    e1, e2 = "mr3amb_end_1", "mr3amb_end_2"
    add("advamb:b->e1", " ".join(f"FACT {BB[j]} includes {e1} ." for j in range(W_DA)) +
        " include line 20 of include/cyber/amb_graph.hpp provenance sha256 ambg")
    add("advamb:b->e2", " ".join(f"FACT {BB[j]} includes {e2} ." for j in range(W_DA)) +
        " include line 21 of include/cyber/amb_graph.hpp provenance sha256 ambg")
    for i in range(W_DA):
        add(f"advamb:a{i:02d}->b",
            " ".join(f"FACT {AA[i]} includes {BB[j]} ." for j in range(W_DA)) +
            f" include line {30+i} of include/cyber/amb_graph.hpp provenance sha256 ambg")
    for k in range(S_DA):
        s = f"mr3amb_seed_{k:03d}"
        srcpath = f"include/cyber/amb_case_{k:03d}.hpp"
        add(f"advamb:seed{k:03d}->a",
            " ".join(f"FACT {s} includes {AA[j]} ." for j in range(W_DA)) +
            f" include line {10+k} of {srcpath} provenance sha256 amb{k:03d}")
        qrow(f"R20_dense_ambiguous_hints_include:syn:{s}:h3",
             "R20_dense_ambiguous_hints_include", "synthetic-overlay", s, 3, 3000, 5, "",
             f"Starting from file {srcpath} ({s}), follow the includes relation for 3 hops in the current repository. Which file is reached?",
             "", e1 + "," + e2, "", e1 + "," + e2,
             "adversarial 12x12 layered ambiguous overlay; hints truth exact endpoint set")
    return recs, queries


def parse_rows(rows):
    recs = {}
    for r in rows:
        recs[r["id"]] = r
    return recs


def compute_graph(rows, as_of=0):
    """Return active non-stale edges [rel][subj] -> sorted [(obj, rid)], plus stale flags.
    Matches C++ ExcludeSuperseded semantics and optional as_of cutoff."""
    triples = {}
    for r in rows:
        if r["quarantine"] == "1": continue
        if as_of and int(r["timestamp"]) > as_of: continue
        t = r["text"].split()
        tr = []
        i = 0
        while i + 3 < len(t):
            if t[i] == "FACT" and t[i+1] and t[i+2] and t[i+3]:
                tr.append((t[i+1], t[i+2], t[i+3]))
                i += 4
            else:
                i += 1
        triples[r["id"]] = tr
    stale = set()
    # best[(subject,relation)][object] = max ts
    best = collections.defaultdict(dict)
    tsmap = {r["id"]: int(r["timestamp"]) for r in rows}
    for rid, tr in triples.items():
        for s, rel, o in tr:
            m = best[(s, rel)]
            if o not in m or tsmap[rid] > m[o]: m[o] = tsmap[rid]
    for rid, tr in triples.items():
        tsv = tsmap[rid]
        is_stale = False
        for s, rel, o in tr:
            for oo, ts in best[(s, rel)].items():
                if oo != o and ts > tsv:
                    is_stale = True; break
            if is_stale: break
        if is_stale: stale.add(rid)
    adj = collections.defaultdict(lambda: collections.defaultdict(list))
    for rid, tr in triples.items():
        if rid in stale: continue
        for s, rel, o in tr:
            if not s or not rel or not o: continue
            adj[rel][s].append((o, rid))
    for rel in adj:
        for s in adj[rel]:
            adj[rel][s].sort(key=lambda x: (x[0], x[1]))
    return adj, stale, triples


def path_search(adj, seed, rel_seq, cap=20000):
    """Exact simple-path endpoint set + deterministic first witness path."""
    hops = len(rel_seq)
    ends = set()
    witness = []
    visited_paths = [0]

    def dfs(node, d, visited, acc):
        if visited_paths[0] >= cap:
            return
        if d == hops:
            ends.add(node)
            if not witness and acc:
                witness.extend(acc)
            visited_paths[0] += 1
            return
        rel = rel_seq[d]
        for o, rid in adj.get(rel, {}).get(node, []):
            if o in visited: continue
            visited.add(o); acc.append((o, rid))
            dfs(o, d + 1, visited, acc)
            acc.pop(); visited.discard(o)

    dfs(seed, 0, {seed}, [])
    return ends, witness, visited_paths[0] >= cap


def max_path_tokens(adj, seed, rel_seq, recs, cap=4000):
    hops = len(rel_seq)
    best = 0
    n = [0]

    def dfs(node, d, visited, toks):
        nonlocal best
        if n[0] >= cap: return
        if d == hops:
            best = max(best, toks); n[0] += 1; return
        for o, rid in adj.get(rel_seq[d], {}).get(node, []):
            if o in visited: continue
            visited.add(o)
            dfs(o, d + 1, visited, toks + est_tokens(recs[rid]["text"]))
            visited.discard(o)

    dfs(seed, 0, {seed}, 0)
    return best


def replay_witness(recs, witness_ids, seed, rel_seq):
    """Independent replay over witness record texts; returns final object."""
    cur = seed
    for d, rid in enumerate(witness_ids):
        tr = []
        t = recs[rid]["text"].split(); i = 0
        while i + 3 < len(t):
            if t[i] == "FACT":
                tr.append((t[i+1], t[i+2], t[i+3])); i += 4
            else:
                i += 1
        found = [o for s, rel, o in tr if s == cur and rel == rel_seq[d]]
        if not found:
            raise RuntimeError(f"witness replay failed at {rid} step {d} cur={cur}")
        cur = sorted(found)[0]
    return cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    raw_corpus = open(args.corpus, "rb").read()
    if sha256_bytes(raw_corpus) != EXPECTED_CORPUS_SHA:
        raise RuntimeError("P2-MR1 corpus sha mismatch")
    orig_rows = list(csv.DictReader(raw_corpus.decode("utf-8").splitlines(), delimiter="\t"))
    # Preserve original corpus bytes/records exactly.
    orig_ids = {r["id"] for r in orig_rows}
    overlay_recs, queries = build_overlays()

    # Real cross-repo reference records.
    xref_edges = extract_xref_edges()
    for idx, e in enumerate(xref_edges):
        s = slug(e["srcpath"]); t = slug(e["tgtpath"])
        rid = f"xref:{e['srcrepo']}:{e['srcpath']}->{e['tgtpath']}"
        text = (f"FACT {s} references {t} . source_repo {e['srcrepo']} "
                f"source_path {e['srcpath']} target_repo {e['drrepo']} "
                f"target_path {e['tgtpath']} matched {e['pattern']} "
                f"source_blob_sha256 {e['blob_sha256']} provenance git-HEAD")
        overlay_recs.append({"id": rid, "timestamp": str(OVERLAY_TS),
                             "importance": "0.500", "quarantine": "0", "text": text})
    # Deterministic ordering of overlay records; unique ids.
    seen_ids = set(orig_ids)
    final_overlay = []
    for r in overlay_recs:
        if r["id"] in seen_ids:
            raise RuntimeError("duplicate overlay id " + r["id"])
        seen_ids.add(r["id"]); final_overlay.append(r)
    final_overlay.sort(key=lambda r: r["id"])
    rows_all = orig_rows + final_overlay
    global rows_by_id
    rows_by_id = {r["id"]: r for r in rows_all}
    recs_by_id = rows_by_id

    # Write corpus3.tsv preserving original rows verbatim then overlays.
    header = ["id", "timestamp", "importance", "quarantine", "text"]
    corpus_lines = ["\t".join(header)]
    for r in orig_rows:
        corpus_lines.append("\t".join(str(r[h]) for h in header))
    for r in final_overlay:
        corpus_lines.append("\t".join(str(r[h]) for h in header))
    os.makedirs(args.out_dir, exist_ok=True)
    corpus_path = os.path.join(args.out_dir, "corpus3.tsv")
    with open(corpus_path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(corpus_lines) + "\n")

    # Active graph at current state (for real families + xref).
    adj, stale, triples = compute_graph(rows_all, as_of=0)

    # ---- Real include/parent/stale eligibility ----
    orig = [r for r in orig_rows]
    real_adj_src = collections.defaultdict(lambda: collections.defaultdict(list))
    # Exclude xref/overlay; real include/parent graph from original rows only
    for r in orig:
        if r["quarantine"] == "1": continue
        t = r["text"].split()
        if len(t) >= 4 and t[0] == "FACT":
            repo = r["id"].split(":")[1] if ":" in r["id"] else "?"
            real_adj_src[(repo, t[2])][t[1]].append((t[3], r["id"]))
    for k in real_adj_src:
        for s in real_adj_src[k]:
            real_adj_src[k][s].sort(key=lambda x: (x[0], x[1]))
    # Use active graph include/parent endpoints (same as router with stale)
    adj_repo_rel = collections.defaultdict(lambda: collections.defaultdict(list))
    for rel in adj:
        for s, edges in adj[rel].items():
            for o, rid in edges:
                r = recs_by_id[rid]
                if r["id"].startswith(("xref:", "advconflict:", "advpois:", "advdense:", "advamb:", "advconflict", "advpois", "advdense", "advamb")):
                    continue
                if ":" not in r["id"]: continue
                repo = r["id"].split(":")[1]
                adj_repo_rel[(repo, rel)][s].append((o, rid))
    for k in adj_repo_rel:
        for s in adj_repo_rel[k]:
            adj_repo_rel[k][s].sort(key=lambda x: (x[0], x[1]))

    def rel_adj(repo, rel_seq):
        # generic graph adapter over active graph restricted to repo for real families
        return adj_repo_rel

    # Helper to compute endpoints/witness for real repo query
    def real_path(repo, seed, rel_seq, cap=20000):
        g = collections.defaultdict(lambda: collections.defaultdict(list))
        for rel in set(rel_seq):
            for s, edges in adj_repo_rel[(repo, rel)].items():
                g[rel][s] = edges
        return path_search(g, seed, rel_seq, cap=cap)

    # token budget for witness path
    def witness_budget(wid):
        return sum(est_tokens(recs_by_id[r]["text"]) for r in wid)

    # included seeds/roots
    def subject_entities(repo, rel):
        return sorted(set(adj_repo_rel[(repo, rel)].keys()) |
                      {o for edges in adj_repo_rel[(repo, rel)].values() for o, _ in edges})

    def add_real_family(fname, finder):
        fid = FAMILY_ID[fname]; hops = FAMILY_HOPS[fid]
        abstain = EXPECTED_ABSTAIN[fid]
        for item in finder:
            repo, seed, rel_seq, qtext, truth, witness, hint_truth, prov = item
            if not abstain and truth == "":
                continue
            if abstain and not hint_truth and fname not in ("R17_equal_conflict_internal",):
                # explicit empty hint set is allowed for deadend/decoy families
                pass
            if witness:
                budget = witness_budget(witness)
            else:
                budget = None
            qid = f"{fname}:{repo}:{seed}:h{hops}"
            q = {
                "qid": qid, "family": fid, "split": split3(repo, seed), "repo": repo,
                "seed": seed, "hops": hops, "token_budget": budget,
                "item_budget": hops + 2, "truth": truth, "question": qtext,
                "witness_ids": ",".join(witness), "entity": seed, "as_of": 0,
                "hint_truth": hint_truth, "provenance": prov,
            }
            queries.append(q)

    # R7, R8, R9, R15, R10, R11, R13 includes
    hubs = []
    for repo in sorted(REPOS):
        g = adj_repo_rel[(repo, "includes")]
        nodes = sorted(set(g.keys()) | {o for es in g.values() for o, _ in es})
        indeg = collections.Counter()
        for s, es in g.items():
            for o, _ in es: indeg[o] += 1
        for s in nodes:
            outdeg = len(g.get(s, []))
            # helper relative display path: take first matching real record text 'of <path>'
            def display_of(seed):
                for o, rid in g.get(seed, [])[:1]:
                    toks = recs_by_id[rid]["text"].split()
                    if "of" in toks:
                        i = toks.index("of")
                        if i + 1 < len(toks): return toks[i + 1]
                # for no-edge decoy: find any record mentioning the slug? fallback path from slug
                return seed
            if outdeg > 0:
                disp = display_of(s)
                for fam, rel, h in [
                    ("R7_hub_2hop_include", "includes", 2),
                    ("R8_deep_3hop_include", "includes", 3),
                    ("R9_deep_4hop_include", "includes", 4),
                    ("R15_deep_5hop_include", "includes", 5),
                    ("R10_ambiguous_3hop_include", "includes", 3),
                    ("R11_deadend_3hop_include", "includes", 3),
                ]:
                    seq = [rel] * h
                    ends, wit, trunc = real_path(repo, s, seq)
                    if trunc: continue
                    if fam in ("R7_hub_2hop_include",) and len(ends) == 1 and outdeg >= 2 and wit:
                        wids = [rid for _, rid in wit]
                        truth = next(iter(ends))
                        add_real_family(fam, [(repo, s, seq,
                            f"Starting from file {disp} ({s}), follow the includes relation for {h} hops in the current repository. Which file is reached?",
                            truth, wids, "", "real include graph active stale-resolved")])
                    elif fam == "R8_deep_3hop_include" and len(ends) == 1 and wit:
                        add_real_family(fam, [(repo, s, seq,
                            f"Starting from file {disp} ({s}), follow the includes relation for {h} hops in the current repository. Which file is reached?",
                            next(iter(ends)), [rid for _, rid in wit], "", "real include graph")])
                    elif fam == "R9_deep_4hop_include" and len(ends) == 1 and wit:
                        add_real_family(fam, [(repo, s, seq,
                            f"Starting from file {disp} ({s}), follow the includes relation for {h} hops in the current repository. Which file is reached?",
                            next(iter(ends)), [rid for _, rid in wit], "", "real include graph")])
                    elif fam == "R15_deep_5hop_include" and len(ends) == 1 and wit:
                        add_real_family(fam, [(repo, s, seq,
                            f"Starting from file {disp} ({s}), follow the includes relation for {h} hops in the current repository. Which file is reached?",
                            next(iter(ends)), [rid for _, rid in wit], "", "real include graph")])
                    elif fam == "R10_ambiguous_3hop_include" and len(ends) > 1:
                        add_real_family(fam, [(repo, s, seq,
                            f"Starting from file {disp} ({s}), follow the includes relation for {h} hops in the current repository. Which file is reached?",
                            "", [], ",".join(sorted(ends)), "real include graph ambiguous endpoints")])
                    elif fam == "R11_deadend_3hop_include" and len(ends) == 0 and len(real_path(repo, s, ["includes"]*2)[0]) > 0:
                        add_real_family(fam, [(repo, s, seq,
                            f"Starting from file {disp} ({s}), follow the includes relation for {h} hops in the current repository. Which file is reached?",
                            "", [], "", "real include graph deadend at 3 hops")])
            if outdeg == 0 and indeg[s] >= 3:
                disp = s
                for r in orig:
                    if s in r["text"].split() and "of" in r["text"].split():
                        toks = r["text"].split(); i = toks.index("of")
                        if i + 1 < len(toks): disp = toks[i + 1]; break
                seq = ["includes"] * 2
                add_real_family("R13_decoy_indegree_include", [(repo, s, seq,
                    f"Starting from file {disp} ({s}), follow the includes relation for 2 hops in the current repository. Which file is reached?",
                    "", [], "", "real include graph direction decoy")])

    # R12 stale 3hop: file last_change current -> parent -> parent
    # Compute current newest last_change per file from active graph.
    lc_subs = sorted(adj_repo_rel[("cyber-harness", "last_change")].keys())
    par = adj_repo_rel[("cyber-harness", "parent")]
    for s in lc_subs:
        edges = adj_repo_rel[("cyber-harness", "last_change")].get(s, [])
        # active graph has stale excluded so one edge per file (current)
        seq = ["last_change", "parent", "parent"]
        ends, wit, trunc = real_path("cyber-harness", s, seq)
        if trunc or len(ends) != 1 or not wit: continue
        # display path from current last_change record text "touched <path>"
        disp = s
        for o, rid in edges:
            toks = recs_by_id[rid]["text"].split()
            if "touched" in toks:
                i = toks.index("touched")
                if i + 1 < len(toks):
                    disp = toks[i + 1].rstrip("."); break
        add_real_family("R12_stale_3hop_update", [("cyber-harness", s, seq,
            f"Starting from file {disp} ({s}), follow the current last_change relation to the commit and then the parent relation for 2 more hops (3 hops total). Which commit hash is reached?",
            next(iter(ends)), [rid for _, rid in wit], "", "real git last_change + parent chain")])

    # R14 commit 3hop, R16 commit 4hop (parent graph)
    for repo in sorted(REPOS):
        p = adj_repo_rel[(repo, "parent")]
        nodes = sorted(set(p.keys()) | {o for es in p.values() for o, _ in es})
        for s in nodes:
            for fam, h in [("R14_commit_3hop", 3), ("R16_commit_4hop", 4)]:
                seq = ["parent"] * h
                ends, wit, trunc = real_path(repo, s, seq)
                if trunc or len(ends) != 1 or not wit: continue
                add_real_family(fam, [(repo, s, seq,
                    f"Starting from commit {s}, follow the parent relation for {h} hops. Which commit hash is reached?",
                    next(iter(ends)), [rid for _, rid in wit], "", "real git parent chain")])

    # R21 as-of temporal counterfactual (old last_change state rollback)
    old_state_rows = rows_all
    # Map file -> old last_change record timestamp (min ts <= current) from original corpus
    lc_by_sub = collections.defaultdict(list)
    for r in orig:
        t = r["text"].split()
        if len(t) >= 4 and t[0] == "FACT" and t[2] == "last_change":
            lc_by_sub[t[1]].append((int(r["timestamp"]), r["id"], t[3], r["text"]))
    for s in sorted(lc_by_sub):
        if len(lc_by_sub[s]) < 2: continue
        vals = sorted(lc_by_sub[s], key=lambda x: x[0])
        old_ts, old_rid, old_commit, old_text = vals[0]
        disp = s
        toks = old_text.split()
        if "touched" in toks:
            i = toks.index("touched")
            if i + 1 < len(toks): disp = toks[i + 1].rstrip(".")
        as_of = old_ts
        adj_asof, stale_asof, tr_asof = compute_graph(rows_all, as_of=as_of)
        # restrict to real repo records only for as-of family (overlays isolated anyway)
        g = collections.defaultdict(lambda: collections.defaultdict(list))
        for rel in ("last_change", "parent"):
            for sub, edges in adj_asof.get(rel, {}).items():
                for o, rid in edges:
                    r = recs_by_id[rid]
                    if r["id"].startswith(("xref:", "advconflict:", "advpois:", "advdense:", "advamb:", "advconflict", "advpois", "advdense", "advamb")):
                        continue
                    if ":" in r["id"] and r["id"].split(":")[1] != "cyber-harness":
                        continue
                    g[rel][sub].append((o, rid))
            for sub in g[rel]:
                g[rel][sub].sort(key=lambda x: (x[0], x[1]))
        seq = ["last_change", "parent"]
        ends, wit, trunc = path_search(g, s, seq, cap=5000)
        if trunc or len(ends) != 1 or not wit: continue
        # ensure counterfactual differs from current state answer
        cur_ends, _, _ = real_path("cyber-harness", s, seq)
        if cur_ends == ends: continue
        witness = [rid for _, rid in wit]
        question = (f"As of timestamp {as_of}, starting from file {disp} ({s}), follow the "
                    f"last_change relation to the commit and then the parent relation for 1 "
                    f"more hop (2 hops total). Which commit hash is reached?")
        q = {
            "qid": f"R21_asof_rollback_update:cyber-harness:{s}:h2",
            "family": FAMILY_ID["R21_asof_rollback_update"],
            "split": split3("cyber-harness", s), "repo": "cyber-harness", "seed": s,
            "hops": 2, "token_budget": sum(est_tokens(recs_by_id[r]["text"]) for r in witness),
            "item_budget": 4, "truth": next(iter(ends)), "question": question,
            "witness_ids": ",".join(witness), "entity": s, "as_of": as_of,
            "hint_truth": "", "provenance": "real git last_change as-of rollback counterfactual",
        }
        queries.append(q)

    # R22/R23 cross-repo references + includes chains
    xref_bysrc = collections.defaultdict(set)
    for e in xref_edges:
        xref_bysrc[(e["srcrepo"], slug(e["srcpath"]), e["drrepo"])].add(slug(e["tgtpath"]))
    # build includes graph in adj (active stale-resolved) for repo-agnostic lookup
    include_adj = adj.get("includes", {})
    # references graph lookup from aggregate xref records (subject slug -> target slugs)
    ref_adj = collections.defaultdict(list)
    for e in xref_edges:
        s = slug(e["srcpath"]); t = slug(e["tgtpath"])
        sid = f"xref:{e['srcrepo']}:{e['srcpath']}->{e['tgtpath']}"
        ref_adj[s].append((t, sid))
    for k in ref_adj: ref_adj[k].sort()
    xref_g = collections.defaultdict(lambda: collections.defaultdict(list))
    for s, es in ref_adj.items():
        xref_g["references"][s] = es
    # combine includes + references into a unified graph for xref chains
    full_g = collections.defaultdict(lambda: collections.defaultdict(list))
    for rel in ("includes", "references"):
        src = adj.get(rel, {}) if rel == "includes" else xref_g[rel]
        for s, es in src.items():
            full_g[rel][s] = sorted(es, key=lambda x: (x[0], x[1]))
    xref_rows = []
    for (srcrepo, seed, drrepo) in sorted(xref_bysrc):
        disp = None
        for e in xref_edges:
            if e["srcrepo"] == srcrepo and slug(e["srcpath"]) == seed:
                disp = e["srcpath"]; break
        if not disp: continue
        for h in (1, 2):
            seq = ["references"] + ["includes"] * h
            ends, wit, trunc = path_search(full_g, seed, seq, cap=4000)
            if trunc: continue
            xref_rows.append((srcrepo, drrepo, seed, disp, h, seq, ends, wit))
    for (srcrepo, drrepo, seed, disp, h, seq, ends, wit) in xref_rows:
        if len(ends) == 1 and wit:
            wids = [rid for _, rid in wit]
            # witness budget
            budget = sum(est_tokens(recs_by_id[r]["text"]) for r in wids)
            question = (f"Starting from file {disp} ({seed}), follow the references relation to "
                        f"the other repository and then the includes relation for {h} more "
                        f"hop{'s' if h != 1 else ''} ({h+1} hops total). Which file is reached?")
            qid = f"R22_xref_crossrepo_dependency:{srcrepo}:{seed}:h{h+1}"
            queries.append({
                "qid": qid, "family": FAMILY_ID["R22_xref_crossrepo_dependency"],
                "split": split3(srcrepo, seed), "repo": srcrepo, "seed": seed,
                "hops": h + 1, "token_budget": budget, "item_budget": h + 3,
                "truth": next(iter(ends)), "question": question,
                "witness_ids": ",".join(wids), "entity": seed, "as_of": 0,
                "hint_truth": "", "provenance": "real cross-repo reference + include chain",
            })
        elif len(ends) > 1:
            question = (f"Starting from file {disp} ({seed}), follow the references relation to "
                        f"the other repository and then the includes relation for {h} more "
                        f"hop{'s' if h != 1 else ''} ({h+1} hops total). Which file is reached?")
            qid = f"R23_xref_ambiguous_reference:{srcrepo}:{seed}:h{h+1}"
            # generous budget for expected abstain endpoint DP hints
            queries.append({
                "qid": qid, "family": FAMILY_ID["R23_xref_ambiguous_reference"],
                "split": split3(srcrepo, seed), "repo": srcrepo, "seed": seed,
                "hops": h + 1, "token_budget": 4096, "item_budget": h + 5,
                "truth": "", "question": question, "witness_ids": "",
                "entity": seed, "as_of": 0, "hint_truth": ",".join(sorted(ends)),
                "provenance": "real cross-repo reference + include chain ambiguous endpoints",
            })

    # Fill abstain budgets for real ambiguous/deadend families that had no witness.
    # Use 4096 generous budget so endpoint/hint gates can run; report budget rule.
    for q in queries:
        if q["token_budget"] is None:
            q["token_budget"] = 4096
        # split selection + cap
    # Dedup qids
    seen_q = set(); dedup = []
    for q in sorted(queries, key=lambda q: q["qid"]):
        if q["qid"] in seen_q: continue
        seen_q.add(q["qid"]); dedup.append(q)
    queries = dedup
    # Apply per-family/split caps sorted by qid
    capped = []; counts = collections.Counter()
    for q in queries:
        key = (q["family"], q["split"])
        fname = FAMILY_NAMES[q["family"]]
        cap = CAPS[fname][0 if q["split"] == "dev" else 1]
        if counts[key] >= cap: continue
        counts[key] += 1
        capped.append(q)
    # sort output rows deterministic
    capped.sort(key=lambda q: (q["split"], q["family"], q["qid"]))

    # Validate truth/witness consistency via independent replay / endpoints.
    checks = 0; failures = []
    for q in capped:
        checks += 1
        if q["truth"]:
            if not q["witness_ids"]:
                failures.append("no witness " + q["qid"]); continue
            wids = q["witness_ids"].split(",")
            # relation sequence expected from family/question
            fname = FAMILY_NAMES[q["family"]]
            if fname in ("R22_xref_crossrepo_dependency",):
                # references then includes^(hops-1)
                seq = ["references"] + ["includes"] * (q["hops"] - 1)
            elif fname in ("R12_stale_3hop_update", "R21_asof_rollback_update"):
                seq = ["last_change"] + ["parent"] * (q["hops"] - 1)
            elif fname in ("R14_commit_3hop", "R16_commit_4hop"):
                seq = ["parent"] * q["hops"]
            elif fname in ("R17_equal_conflict_internal", "R18_poisoned_path_include",
                           "R19_dense_budget_include", "R20_dense_ambiguous_hints_include"):
                seq = ["includes"] * q["hops"]
            else:
                seq = ["includes"] * q["hops"]
            try:
                got = replay_witness(recs_by_id, wids, q["seed"], seq)
                if got != q["truth"]:
                    failures.append(f"replay mismatch {q['qid']} got {got} truth {q['truth']}")
            except Exception as e:
                failures.append(str(e))
        checks += 1
        # witness tokens must fit budget
        if q["witness_ids"]:
            if sum(est_tokens(recs_by_id[r]["text"]) for r in q["witness_ids"].split(",")) > q["token_budget"]:
                failures.append("budget " + q["qid"])
        checks += 1
    if failures:
        raise RuntimeError("query validation failures:\n" + "\n".join(failures[:20]))

    # Write queries TSV
    qpath = os.path.join(args.out_dir, "mr3_queries.tsv")
    qheader = ["qid", "family", "split", "repo", "seed", "hops", "token_budget",
               "item_budget", "truth", "question", "witness_ids", "entity",
               "as_of", "hint_truth", "provenance"]
    with open(qpath, "w", encoding="utf-8", newline="") as f:
        f.write("\t".join(qheader) + "\n")
        for q in capped:
            f.write("\t".join(str(q[h]) for h in qheader) + "\n")

    # families tsv
    fpath = os.path.join(args.out_dir, "mr3_families.tsv")
    with open(fpath, "w", encoding="utf-8", newline="") as f:
        f.write("id\tname\thops\texpected_abstain\n")
        for i, name in enumerate(FAMILY_NAMES):
            f.write(f"{i}\t{name}\t{FAMILY_HOPS[i]}\t{1 if EXPECTED_ABSTAIN[i] else 0}\n")

    fam_stats = collections.defaultdict(lambda: {"dev": 0, "confirm": 0})
    fam_hops_used = collections.defaultdict(set)
    for q in capped:
        fam_stats[FAMILY_NAMES[q["family"]]][q["split"]] += 1
        fam_hops_used[FAMILY_NAMES[q["family"]]].add(q["hops"])
    manifest = {
        "schema": "cyber.nextgen.p2mr3_queries.manifest.v1",
        "source_corpus_sha256": EXPECTED_CORPUS_SHA,
        "corpus3_sha256": sha256_file(corpus_path),
        "corpus3_records": len(rows_all),
        "original_records": len(orig_rows),
        "overlay_records": len(final_overlay),
        "overlay_breakdown": {
            "cross_repo_reference_edges": len(xref_edges),
            "synthetic_conflict_records": 3 * 48,
            "synthetic_poison_records": 4 * 48,
            "synthetic_dense_budget_records": 32 * 2 + 16 + 1 + 1 + 15,
            "synthetic_dense_ambiguous_records": 24 + 12 + 2,
        },
        "xref_edges": len(xref_edges),
        "query_sha256": sha256_file(qpath),
        "query_count": len(capped),
        "split_salt": "p2mr3:<repo>:<seed> sha256 %5==0 -> dev else confirm",
        "split_entity_disjoint": True,
        "families": [
            {"id": i, "name": FAMILY_NAMES[i],
             "hops": sorted(fam_hops_used.get(FAMILY_NAMES[i], set())) or [FAMILY_HOPS[i]],
             "expected_abstain": EXPECTED_ABSTAIN[i],
             "dev": fam_stats[FAMILY_NAMES[i]]["dev"],
             "confirm": fam_stats[FAMILY_NAMES[i]]["confirm"]}
            for i in range(len(FAMILY_NAMES))
        ],
        "truth_provenance": "computed by builder from full graph with stale/as-of semantics; witness replay validated; synthetic adversarial overlays labeled in provenance column",
        "validation_checks": checks, "validation_failures": len(failures),
        "budget_rules": {
            "answerable": "exact witness path token sum except synthetic R18 generous 512 and R19 tight cheap-path budget",
            "R19_dense_budget": "exact cheap path token sum; alternatives exceed budget",
            "expected_abstain_real": "4096 generous so endpoint/hint gates run; R20 3000; R17 512",
        },
    }
    mpath = os.path.join(args.out_dir, "mr3_manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True); f.write("\n")
    print(json.dumps({"queries": len(capped), "corpus3_records": len(rows_all),
                      "corpus3_sha256": manifest["corpus3_sha256"],
                      "queries_sha256": manifest["query_sha256"],
                      "manifest_sha256": sha256_file(mpath),
                      "families": manifest["families"]}, indent=2))

if __name__ == "__main__":
    main()
