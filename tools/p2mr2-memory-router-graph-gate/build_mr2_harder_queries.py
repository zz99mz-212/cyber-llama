#!/usr/bin/env python3
"""P2-MR2 deterministic harder-query builder (owned new R&D tool).

Reads the P2-MR1 real-corpus snapshot (read-only, sha256 verified) and emits
new, harder DEV/CONFIRM queries from the SAME real records, with truth computed
independently by this builder (never from any router arm):

  F0 R7_hub_2hop_include       unique depth-2 endpoint, seed outdegree >= 2
  F1 R8_deep_3hop_include      unique depth-3 endpoint
  F2 R9_deep_4hop_include      unique depth-4 endpoint
  F3 R10_ambiguous_3hop_include multi depth-3 endpoints (truth abstain)
  F4 R11_deadend_3hop_include  depth-2 path exists but depth-3 dead-end (abstain)
  F5 R12_stale_3hop_update     last_change -> parent -> parent (3 hops)
  F6 R13_decoy_indegree_include indegree>=3, outdegree 0 (direction decoy, abstain)
  F7 R14_commit_3hop           unique depth-3 parent ancestor

New seeds are excluded from all P2-MR1 CONFIRM query seeds (held-out relative
to the P2-MR1 confirmatory split) and split dev/confirm by sha256("p2mr2:"+repo+":"+entity)%5==0.
"""
import argparse, collections, csv, hashlib, json, math, statistics, sys

EXPECTED_CORPUS_SHA = "f8b672aec06fe5ae5b9f68d4c38475de3b32faa47c27b2ff749d148242be2497"
EXPECTED_QUERIES_SHA = "8ced0de76d15e6afd23013f3822fd542d38edb208c8e5a2ccf41682c8c187941"

FAMILY_NAMES = [
    "R7_hub_2hop_include", "R8_deep_3hop_include", "R9_deep_4hop_include",
    "R10_ambiguous_3hop_include", "R11_deadend_3hop_include",
    "R12_stale_3hop_update", "R13_decoy_indegree_include", "R14_commit_3hop",
]
FAMILY_HOPS = [2, 3, 4, 3, 3, 3, 2, 3]
EXPECTED_ABSTAIN = [False, False, False, True, True, False, True, False]
FAMILY_ID = {name: i for i, name in enumerate(FAMILY_NAMES)}

def sha256_bytes(b): return hashlib.sha256(b).hexdigest()
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def est_tokens(text):
    n = len(text.encode("utf-8"))
    return max(1, (n + 3) // 4)

def slug(relpath):
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in relpath)

def split2(repo, entity):
    h = hashlib.sha256(f"p2mr2:{repo}:{entity}".encode("utf-8")).hexdigest()
    return "dev" if int(h[:8], 16) % 5 == 0 else "confirm"

def simple_paths(adj, start, hops, cap=4000):
    ends, paths = set(), []
    def dfs(node, depth, visited, acc):
        if len(paths) >= cap: return
        if depth == hops:
            ends.add(node); paths.append(list(acc)); return
        visited.add(node)
        for obj, rid, _ts in sorted(adj.get(node, []), key=lambda x: (x[0], x[1])):
            if obj in visited: continue
            acc.append((obj, rid)); dfs(obj, depth + 1, visited, acc); acc.pop()
        visited.discard(node)
    dfs(start, 0, set(), [])
    return ends, paths

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--mr1-queries", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    corpus_bytes = open(args.corpus, "rb").read()
    q1_bytes = open(args.mr1_queries, "rb").read()
    if sha256_bytes(corpus_bytes) != EXPECTED_CORPUS_SHA:
        raise RuntimeError("P2-MR1 corpus sha mismatch")
    if sha256_bytes(q1_bytes) != EXPECTED_QUERIES_SHA:
        raise RuntimeError("P2-MR1 queries sha mismatch")

    rows = list(csv.DictReader(corpus_bytes.decode("utf-8").splitlines(), delimiter="\t"))
    q1 = list(csv.DictReader(q1_bytes.decode("utf-8").splitlines(), delimiter="\t"))
    recs = {}
    inc = collections.defaultdict(lambda: collections.defaultdict(list))
    par = collections.defaultdict(lambda: collections.defaultdict(list))
    lc = collections.defaultdict(lambda: collections.defaultdict(list))
    indeg = collections.defaultdict(lambda: collections.defaultdict(int))
    for r in rows:
        rid, ts, text = r["id"], int(r["timestamp"]), r["text"]
        recs[rid] = {"id": rid, "timestamp": ts, "text": text,
                     "tokens": max(1, (len(text.encode()) + 3) // 4)}
        t = text.split()
        if len(t) >= 4 and t[0] == "FACT":
            s, rel, o = t[1], t[2], t[3]
            repo = rid.split(":")[1] if ":" in rid else "?"
            if rel == "includes":
                inc[repo][s].append((o, rid, ts)); indeg[repo][o] += 1
            elif rel == "parent":
                par[repo][s].append((o, rid, ts))
            elif rel == "last_change":
                lc[repo][s].append((o, rid, ts))
    mr1_confirm_seeds = {(q["repo"], q["seed"]) for q in q1 if q["split"] == "confirm"}

    def nodes_of(adj_repo):
        nodes = set(adj_repo.keys())
        for v in adj_repo.values():
            for o, _, _ in v: nodes.add(o)
        return sorted(nodes)

    # Discover eligible records per family.
    elig = {k: [] for k in FAMILY_NAMES}
    for repo in sorted(inc.keys()):
        for s in nodes_of(inc[repo]):
            if (repo, s) in mr1_confirm_seeds: continue
            deg = len(inc[repo].get(s, []))
            e2, p2 = simple_paths(inc[repo], s, 2, cap=300)
            if len(e2) == 1 and deg >= 2:
                elig["R7_hub_2hop_include"].append((repo, s, p2[0], list(e2)[0]))
            if len(e2) > 0:
                e3, p3 = simple_paths(inc[repo], s, 3, cap=1200)
                if len(e3) == 1:
                    elig["R8_deep_3hop_include"].append((repo, s, p3[0], list(e3)[0]))
                elif len(e3) > 1 and len(p3) <= 256:
                    elig["R10_ambiguous_3hop_include"].append((repo, s, p3[0], ""))
                elif len(e3) == 0:
                    elig["R11_deadend_3hop_include"].append((repo, s, p2[0], ""))
            elif deg > 0:
                # d1 has outgoing but no d2 endpoints: also a dead-end shape
                e3, _ = simple_paths(inc[repo], s, 3, cap=500)
                if len(e3) == 0:
                    elig["R11_deadend_3hop_include"].append((repo, s, [], ""))
            e4, p4 = simple_paths(inc[repo], s, 4, cap=2000)
            if len(e4) == 1:
                elig["R9_deep_4hop_include"].append((repo, s, p4[0], list(e4)[0]))
            if deg == 0 and indeg[repo].get(s, 0) >= 3:
                elig["R13_decoy_indegree_include"].append((repo, s, [], ""))
    for repo in sorted(lc.keys()):
        for s, edges in sorted(lc[repo].items()):
            if (repo, s) in mr1_confirm_seeds: continue
            # current = strictly newest last_change record; tie deterministic
            cur = max(edges, key=lambda x: (x[2], x[1]))
            p1s = sorted(set(o for o, _, _ in par[repo].get(cur[0], [])))
            if len(p1s) != 1: continue
            p1 = p1s[0]
            p2s = sorted(set(o for o, _, _ in par[repo].get(p1, [])))
            if len(p2s) != 1: continue
            p2 = p2s[0]
            par_rec1 = [rid for o, rid, _ in par[repo][cur[0]] if o == p1][0]
            par_rec2 = [rid for o, rid, _ in par[repo][p1] if o == p2][0]
            witness = [cur[1], par_rec1, par_rec2]
            elig["R12_stale_3hop_update"].append((repo, s, witness, p2))
    for repo in sorted(par.keys()):
        for s in nodes_of(par[repo]):
            if (repo, s) in mr1_confirm_seeds: continue
            e3, p3 = simple_paths(par[repo], s, 3, cap=2000)
            if len(e3) == 1:
                elig["R14_commit_3hop"].append((repo, s, p3[0], list(e3)[0]))

    # Expand path tuples into witness record-id lists and query rows.
    queries = []
    include_fams = {"R7_hub_2hop_include", "R8_deep_3hop_include", "R9_deep_4hop_include",
                    "R10_ambiguous_3hop_include", "R11_deadend_3hop_include",
                    "R13_decoy_indegree_include"}
    for fname in FAMILY_NAMES:
        fid = FAMILY_ID[fname]; hops = FAMILY_HOPS[fid]
        for item in sorted(elig[fname], key=lambda x: (x[0], x[1])):
            repo, seed_slug, path_or_wid, truth = item
            sp = split2(repo, seed_slug)
            if fname in include_fams:
                qid = f"{fname}:{repo}:{seed_slug}:h{hops}"
                # reconstruct real entity path from provenance? seed slug is entity;
                # question uses path when available from record text of first edge
                path_display = ""
                if path_or_wid:
                    # first path edge tuple (obj, rid); its text has 'of <srcpath>'
                    tok = recs[path_or_wid[0][1]]["text"].split()
                    if "of" in tok:
                        idx = tok.index("of")
                        if idx + 1 < len(tok): path_display = tok[idx + 1]
                if not path_display:
                    # decoy/deadend: search any record mentioning seed in FORMAT id path
                    path_display = seed_slug
                witness_ids = [rid for _, rid in path_or_wid] if path_or_wid else []
                question = (f"Starting from file {path_display} ({seed_slug}), follow the includes "
                            f"relation for {hops} hops in the current repository. Which file is reached?")
                truth_slug = slug(truth) if truth else ""
                queries.append({
                    "qid": qid, "family": fid, "split": sp, "repo": repo,
                    "seed": seed_slug, "hops": hops, "truth": truth_slug,
                    "question": question, "witness_ids": witness_ids,
                    "path_display": path_display,
                })
            elif fname == "R12_stale_3hop_update":
                # recover source path for display from last_change record text
                toks = recs[path_or_wid[0]]["text"].split()
                path_display = seed_slug
                if "touched" in toks:
                    path_display = toks[toks.index("touched") + 1]
                clean_path = path_display[:-1] if path_display.endswith(".") else path_display
                question = (f"Starting from file {clean_path} ({seed_slug}), follow the current "
                            f"last_change relation to the commit and then the parent relation "
                            f"for 2 more hops (3 hops total). Which commit hash is reached?")
                queries.append({
                    "qid": f"{fname}:{repo}:{seed_slug}:h3", "family": fid, "split": sp,
                    "repo": repo, "seed": seed_slug, "hops": hops, "truth": truth,
                    "question": question, "witness_ids": path_or_wid,
                    "path_display": clean_path,
                })
            else:  # R14_commit_3hop
                question = (f"Starting from commit {seed_slug}, follow the parent relation for "
                            f"{hops} hops. Which commit hash is reached?")
                queries.append({
                    "qid": f"{fname}:{repo}:{seed_slug}:h3", "family": fid, "split": sp,
                    "repo": repo, "seed": seed_slug, "hops": hops, "truth": truth,
                    "question": question, "witness_ids": [rid for _, rid in path_or_wid],
                    "path_display": seed_slug,
                })

    # Deterministic per-family/split caps (same scale as P2-MR1: <=64 confirm,
    # <=16 dev), ordered by qid.
    capped = []
    seen_cap = collections.defaultdict(int)
    for q in sorted(queries, key=lambda x: x["qid"]):
        key = (q["family"], q["split"])
        lim = 16 if q["split"] == "dev" else 64
        if seen_cap[key] < lim:
            seen_cap[key] += 1
            capped.append(q)
    queries = capped

    # Budgets: exact witness token sum when witness exists; median R7 budget for
    # abstain families without witness (same convention as P2-MR1 R4).
    for q in queries:
        if q["witness_ids"]:
            q["token_budget"] = sum(recs[w]["tokens"] for w in q["witness_ids"])
        else:
            q["token_budget"] = None
    r7_budgets = [q["token_budget"] for q in queries if q["family"] == 0 and q["token_budget"]]
    if not r7_budgets: raise RuntimeError("no R7 witnesses")
    med = int(math.ceil(statistics.median(r7_budgets)))
    for q in queries:
        if q["token_budget"] is None: q["token_budget"] = med
        q["item_budget"] = q["hops"] + 2
        q["witness_ids_str"] = ",".join(q["witness_ids"])

    # Validate determinism / uniqueness / truth consistency.
    seen_q = set()
    for q in queries:
        if q["qid"] in seen_q: raise RuntimeError("dup qid " + q["qid"])
        seen_q.add(q["qid"])
        for w in q["witness_ids"]:
            if w not in recs: raise RuntimeError("missing witness " + w)
    # prove witness chain yields truth for answerable families via independent replay
    for q in queries:
        if q["truth"]:
            if not q["witness_ids"]: raise RuntimeError("no witness for truth " + q["qid"])
            cur = q["seed"]
            for wid in q["witness_ids"]:
                t = recs[wid]["text"].split()
                if t[0] != "FACT" or t[1] != cur:
                    raise RuntimeError("witness chain discontinuity " + q["qid"])
                cur = t[3]
            if cur != q["truth"]:
                raise RuntimeError("witness truth mismatch " + q["qid"])

    out_rows = []
    for q in sorted(queries, key=lambda x: (x["split"], x["family"], x["qid"])):
        out_rows.append([q["qid"], q["family"], q["split"], q["repo"], q["seed"],
                         q["hops"], q["token_budget"], q["item_budget"], q["truth"],
                         q["question"], q["witness_ids_str"], q["path_display"]])
    header = ["qid", "family", "split", "repo", "seed", "hops", "token_budget",
              "item_budget", "truth", "question", "witness_ids", "entity"]
    import os
    os.makedirs(args.out_dir, exist_ok=True)
    qpath = os.path.join(args.out_dir, "mr2_harder_queries.tsv")
    with open(qpath, "w", encoding="utf-8", newline="") as f:
        f.write("\t".join(header) + "\n")
        for r in out_rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    counts = collections.defaultdict(lambda: {"dev": 0, "confirm": 0})
    for q in queries:
        counts[FAMILY_NAMES[q["family"]]][q["split"]] += 1
    manifest = {
        "schema": "cyber.nextgen.p2mr2_harder_queries.manifest.v1",
        "source_corpus_sha256": EXPECTED_CORPUS_SHA,
        "source_mr1_queries_sha256": EXPECTED_QUERIES_SHA,
        "query_sha256": sha256_file(qpath),
        "query_count": len(queries),
        "split_salt": "p2mr2:<repo>:<entity> sha256 %5==0 -> dev",
        "heldout_rule": "seeds exclude all P2-MR1 CONFIRM query seeds",
        "families": [{"id": i, "name": FAMILY_NAMES[i], "hops": FAMILY_HOPS[i],
                      "expected_abstain": EXPECTED_ABSTAIN[i],
                      "dev": counts[FAMILY_NAMES[i]]["dev"],
                      "confirm": counts[FAMILY_NAMES[i]]["confirm"]} for i in range(len(FAMILY_NAMES))],
        "r7_witness_budget_median": med,
        "truth_provenance": "computed by this builder from P2-MR1 corpus triples; witness replay validated",
    }
    mpath = os.path.join(args.out_dir, "mr2_harder_manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({"queries": len(queries), "manifest_sha256": sha256_file(mpath),
                      "queries_sha256": manifest["query_sha256"],
                      "families": manifest["families"]}, indent=2))

if __name__ == "__main__":
    main()
