#!/usr/bin/env python3
"""P2-MR3 independent fixture/query validator: corpus3 prefix identity,
split/entity disjointness, caps, hashes, witness replay, independent graph
truth + hint-endpoint recomputation, budget checks."""
import argparse, collections, csv, hashlib, json, os, sys

EXPECTED_CORPUS_SHA = "f8b672aec06fe5ae5b9f68d4c38475de3b32faa47c27b2ff749d148242be2497"

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def est_tokens(t):
    if not t: return 0
    return (len(t.encode("utf-8")) + 3) // 4

def parse_facts(text):
    toks = text.split(); out = []; i = 0
    while i + 3 < len(toks):
        if toks[i] == "FACT" and toks[i+1] and toks[i+2] and toks[i+3]:
            out.append((toks[i+1], toks[i+2], toks[i+3])); i += 4
        else:
            i += 1
    return out

def active_graph(rows, as_of):
    ts = {r["id"]: int(r["timestamp"]) for r in rows}
    tr = {}
    for r in rows:
        if r["quarantine"] == "1": continue
        if as_of and ts[r["id"]] > as_of: continue
        tr[r["id"]] = parse_facts(r["text"])
    best = collections.defaultdict(dict)
    for rid, facts in tr.items():
        for s, rel, o in facts:
            m = best[(s, rel)]
            if o not in m or ts[rid] > m[o]: m[o] = ts[rid]
    stale = set()
    for rid, facts in tr.items():
        for s, rel, o in facts:
            if any(oo != o and t > ts[rid] for oo, t in best[(s, rel)].items()):
                stale.add(rid); break
    adj = collections.defaultdict(lambda: collections.defaultdict(list))
    for rid, facts in tr.items():
        if rid in stale: continue
        for s, rel, o in facts:
            adj[rel][s].append((o, rid))
    for rel in adj:
        for s in adj[rel]: adj[rel][s].sort()
    return adj, stale, tr, ts

def infer_relations(question, known, hops):
    seq = []
    for tok in question.replace("_", "_").split():
        clean = "".join(ch for ch in tok if ch.isalnum() or ch == "_")
        if clean in known and clean not in seq:
            seq.append(clean)
    if not seq: return []
    out = []
    for d in range(hops):
        out.append(seq[d] if d < len(seq) else seq[-1])
    return out

def endpoints(adj, seed, rel_seq, cap=15000):
    ends = set(); n = [0]
    def dfs(node, d, vis):
        if n[0] >= cap: return
        if d == len(rel_seq):
            ends.add(node); n[0] += 1; return
        for o, _ in adj.get(rel_seq[d], {}).get(node, []):
            if o in vis: continue
            vis.add(o); dfs(o, d+1, vis); vis.discard(o)
    dfs(seed, 0, {seed})
    return ends

def replay(rows_by_id, wids, seed, rel_seq):
    cur = seed
    for d, rid in enumerate(wids):
        facts = parse_facts(rows_by_id[rid]["text"])
        cand = sorted(o for s, rel, o in facts if s == cur and rel == rel_seq[d])
        if not cand: return None, f"step {d} rid {rid} cur {cur} rel {rel_seq[d]}"
        cur = cand[0]
    return cur, None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--repeat-dir", required=True)
    ap.add_argument("--mr1-corpus", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    checks = 0; failures = []
    def ck(cond, msg):
        nonlocal checks
        checks += 1
        if not cond: failures.append(msg)

    man = json.load(open(os.path.join(args.dir, "mr3_manifest.json")))
    cpath = os.path.join(args.dir, "corpus3.tsv")
    qpath = os.path.join(args.dir, "mr3_queries.tsv")
    fpath = os.path.join(args.dir, "mr3_families.tsv")
    ck(man["corpus3_sha256"] == sha_file(cpath), "corpus3 sha mismatch")
    ck(man["query_sha256"] == sha_file(qpath), "queries sha mismatch")
    # Original prefix identity
    orig = open(args.mr1_corpus, "rb").read()
    c3 = open(cpath, "rb").read()
    orig_lines = orig.splitlines()
    c3_lines = c3.splitlines()
    ck(c3_lines[:len(orig_lines)] == orig_lines, "corpus3 base prefix not byte-identical to MR1 corpus")
    ck(sha_file(args.mr1_corpus) == EXPECTED_CORPUS_SHA, "MR1 corpus sha mismatch")
    # Family metadata
    fams = [l.split("\t") for l in open(fpath).read().splitlines()[1:] if l]
    ck(len(fams) == 17, "family count")
    fam_map = {int(f[0]): {"name": f[1], "hops": int(f[2]), "abstain": f[3] == "1"} for f in fams}
    # Queries
    qlines = open(qpath, encoding="utf-8").read().splitlines()
    ck(qlines[0].split("\t") == ["qid","family","split","repo","seed","hops","token_budget",
        "item_budget","truth","question","witness_ids","entity","as_of","hint_truth","provenance"],
       "query header")
    queries = [dict(zip(qlines[0].split("\t"), l.split("\t"))) for l in qlines[1:] if l]
    ck(len(queries) == man["query_count"], "manifest query_count")
    ck(len({q["qid"] for q in queries}) == len(queries), "duplicate qid")
    # Corpus rows
    rows = [dict(zip(["id","timestamp","importance","quarantine","text"], l.split("\t")))
            for l in open(cpath, encoding="utf-8").read().splitlines()[1:] if l]
    ck(len(rows) == man["corpus3_records"], "corpus3 records")
    rows_by_id = {r["id"]: r for r in rows}
    ck(len(rows_by_id) == len(rows), "duplicate record id")
    # known relations from corpus
    known_rel = set()
    for r in rows:
        for s, rel, o in parse_facts(r["text"]): known_rel.add(rel)
    # split disjointness: seeds by repo across splits
    dev_seeds = {(q["repo"], q["seed"]) for q in queries if q["split"] == "dev"}
    con_seeds = {(q["repo"], q["seed"]) for q in queries if q["split"] == "confirm"}
    ck(not (dev_seeds & con_seeds), "dev/confirm seed not disjoint")
    fam_counts = collections.Counter()
    # cache graphs by as_of
    graphs = {}
    for q in queries:
        qid = q["qid"]; fid = int(q["family"])
        ck(fid in fam_map, f"bad family {qid}")
        fam = fam_map[fid]
        ck(q["split"] in ("dev", "confirm"), f"bad split {qid}")
        h = hashlib.sha256(f"p2mr3:{q['repo']}:{q['seed']}".encode()).hexdigest()
        ck(q["split"] == ("dev" if int(h[:8], 16) % 5 == 0 else "confirm"), f"split mismatch {qid}")
        as_of = int(q["as_of"] or 0)
        if as_of not in graphs:
            graphs[as_of] = active_graph(rows, as_of)
        adj, stale, tr, ts = graphs[as_of]
        hops = int(q["hops"])
        ck(hops == fam["hops"] or (fam["name"] in ("R22_xref_crossrepo_dependency","R23_xref_ambiguous_reference") and hops in (2,3)),
           f"hops mismatch {qid}")
        ck(int(q["item_budget"]) >= hops + 2, f"item budget {qid}")
        rel_seq = infer_relations(q["question"], known_rel, hops)
        ck(len(rel_seq) == hops, f"relation inference {qid}: {rel_seq}")
        ends = endpoints(adj, q["seed"], rel_seq)
        hint_truth = set(x for x in q["hint_truth"].split(",") if x)
        if fam["abstain"]:
            ck(q["truth"] == "", f"abstain truth nonempty {qid}")
            ck(ends == hint_truth, f"hint truth mismatch {qid} ends={sorted(ends)[:5]} hint={sorted(hint_truth)[:5]}")
        else:
            ck(len(ends) == 1 and q["truth"] == next(iter(ends)), f"answerable endpoint mismatch {qid} ends={sorted(ends)[:5]} truth={q['truth']}")
            wids = [w for w in q["witness_ids"].split(",") if w]
            ck(len(wids) == hops, f"witness length {qid}")
            ck(all(w in rows_by_id for w in wids), f"missing witness id {qid}")
            if len(wids) == hops and all(w in rows_by_id for w in wids):
                got, err = replay(rows_by_id, wids, q["seed"], rel_seq)
                ck(err is None, f"witness replay {qid}: {err}")
                ck(got == q["truth"], f"witness truth {qid} got {got} truth {q['truth']}")
                wtok = sum(est_tokens(rows_by_id[w]["text"]) for w in wids)
                ck(wtok <= int(q["token_budget"]), f"witness over budget {qid} {wtok}>{q['token_budget']}")
        ck(len(q["provenance"]) > 0, f"missing provenance {qid}")
        fam_counts[(fid, q["split"])] += 1
    # caps + manifest family counts
    from_caps = {
        "R7_hub_2hop_include": (12,40), "R8_deep_3hop_include": (13,64),
        "R9_deep_4hop_include": (6,32), "R10_ambiguous_3hop_include": (8,24),
        "R11_deadend_3hop_include": (8,24), "R12_stale_3hop_update": (16,80),
        "R13_decoy_indegree_include": (8,24), "R14_commit_3hop": (12,32),
        "R15_deep_5hop_include": (2,8), "R16_commit_4hop": (12,32),
        "R17_equal_conflict_internal": (10,32), "R18_poisoned_path_include": (10,32),
        "R19_dense_budget_include": (8,24), "R20_dense_ambiguous_hints_include": (5,16),
        "R21_asof_rollback_update": (12,48), "R22_xref_crossrepo_dependency": (4,16),
        "R23_xref_ambiguous_reference": (6,24),
    }
    for fm in man["families"]:
        fid = fm["id"]; name = fm["name"]
        d, c = from_caps[name]
        ck(fam_counts[(fid, "dev")] <= d, f"dev cap {name}")
        ck(fam_counts[(fid, "confirm")] <= c, f"confirm cap {name}")
        ck(fm["dev"] == fam_counts[(fid, "dev")], f"manifest dev {name}")
        ck(fm["confirm"] == fam_counts[(fid, "confirm")], f"manifest confirm {name}")
    # repeat determinism
    for fn in ("corpus3.tsv", "mr3_queries.tsv", "mr3_families.tsv", "mr3_manifest.json"):
        p1 = os.path.join(args.dir, fn); p2 = os.path.join(args.repeat_dir, fn)
        ck(os.path.exists(p2) and sha_file(p1) == sha_file(p2), f"repeat build differs {fn}")
    res = {"schema": "cyber.nextgen.p2mr3_query_validation.v1",
           "checks": checks, "failures": len(failures),
           "status": "PASS" if not failures else "FAIL",
           "failure_samples": failures[:50],
           "queries": len(queries), "corpus3_records": len(rows),
           "families": len(fams)}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, sort_keys=True); f.write("\n")
    print(json.dumps(res, indent=2))
    sys.exit(0 if not failures else 1)

if __name__ == "__main__":
    main()
