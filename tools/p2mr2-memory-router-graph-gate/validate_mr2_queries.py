#!/usr/bin/env python3
"""Independent validator for P2-MR2 harder held-out queries."""
import argparse, collections, csv, hashlib, json, os, sys

EXPECTED_CORPUS_SHA = "f8b672aec06fe5ae5b9f68d4c38475de3b32faa47c27b2ff749d148242be2497"
EXPECTED_MR1_Q_SHA = "8ced0de76d15e6afd23013f3822fd542d38edb208c8e5a2ccf41682c8c187941"
EXPECTED_MR2_Q_SHA = "6ba965559b1dd439e2497bfbbc0b5c766c9cd8f1bcfa95ad8b92618d3eb6ad31"
FAMILY_HOPS = [2, 3, 4, 3, 3, 3, 2, 3]
EXPECTED_ABSTAIN = [False, False, False, True, True, False, True, False]

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def slug(relpath):
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in relpath)

def endpoints(adj, start, hops, cap=100000):
    cur = {start}
    for _ in range(hops):
        nxt = set()
        for n in cur:
            for o, _rid in adj.get(n, []): nxt.add(o)
        cur = nxt
        if not cur: break
    return cur

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--mr1-queries", required=True)
    ap.add_argument("--mr2-queries", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    checks = 0; fails = []
    def ck(cond, msg):
        nonlocal checks
        checks += 1
        if not cond: fails.append(msg)
    ck(sha_file(args.corpus) == EXPECTED_CORPUS_SHA, "corpus sha mismatch")
    ck(sha_file(args.mr1_queries) == EXPECTED_MR1_Q_SHA, "mr1 queries sha mismatch")
    ck(sha_file(args.mr2_queries) == EXPECTED_MR2_Q_SHA, "mr2 queries sha mismatch")
    corpus_rows = list(csv.DictReader(open(args.corpus, encoding="utf-8"), delimiter="\t"))
    q1 = list(csv.DictReader(open(args.mr1_queries, encoding="utf-8"), delimiter="\t"))
    q2 = list(csv.DictReader(open(args.mr2_queries, encoding="utf-8"), delimiter="\t"))
    recs = {r["id"]: r for r in corpus_rows}
    inc = collections.defaultdict(lambda: collections.defaultdict(list))
    par = collections.defaultdict(lambda: collections.defaultdict(list))
    lc = collections.defaultdict(lambda: collections.defaultdict(list))
    indeg = collections.defaultdict(lambda: collections.defaultdict(int))
    for r in corpus_rows:
        t = r["text"].split()
        if len(t) >= 4 and t[0] == "FACT":
            s, rel, o = t[1], t[2], t[3]
            rid = r["id"]; repo = rid.split(":")[1] if ":" in rid else "?"
            if rel == "includes":
                inc[repo][s].append((o, rid)); indeg[repo][o] += 1
            elif rel == "parent": par[repo][s].append((o, rid))
            elif rel == "last_change": lc[repo][s].append((o, rid))
    mr1_conf = {(q["repo"], q["seed"]) for q in q1 if q["split"] == "confirm"}
    e2cnt = collections.Counter()
    split_entities = {"dev": set(), "confirm": set()}
    for q in q2:
        rid_q = q["qid"]; fam = int(q["family"]); repo = q["repo"]; seed = q["seed"]
        hops = int(q["hops"]); split = q["split"]
        ck(0 <= fam < 8, f"bad family {q['qid']}")
        ck(hops == FAMILY_HOPS[fam], f"bad hops {rid_q}")
        ck(int(q["item_budget"]) == hops + 2, f"bad item budget {rid_q}")
        ck(split in ("dev", "confirm"), f"bad split {rid_q}")
        split_entities[split].add((repo, seed))
        ck(not (split == "confirm" and (repo, seed) in mr1_conf),
           f"heldout violation seed in MR1 confirm: {repo}/{seed}")
        h = hashlib.sha256(f"p2mr2:{repo}:{seed}".encode()).hexdigest()
        want_split = "dev" if int(h[:8], 16) % 5 == 0 else "confirm"
        ck(split == want_split, f"split hash mismatch {rid_q}")
        # witness replay
        wids = [w for w in q["witness_ids"].split(",") if w]
        if q["truth"]:
            ck(bool(wids), f"missing witness for answerable {rid_q}")
            cur = seed
            for w in wids:
                ck(w in recs, f"missing witness record {w}")
                if w in recs:
                    t = recs[w]["text"].split()
                    ck(t[:4] == ["FACT", cur, t[2] if len(t) > 2 else "", t[3] if len(t) > 3 else ""],
                       f"witness subject discontinuity {rid_q} at {w}")
                    cur = t[3]
            ck(cur == q["truth"], f"witness replay truth mismatch {rid_q}")
            ck(int(q["token_budget"]) == sum(max(1, (len(recs[w]["text"].encode()) + 3) // 4) for w in wids),
               f"budget != witness token sum {rid_q}")
        else:
            ck(q["truth"] == "", f"abstain truth nonempty {rid_q}")
            ck(int(q["token_budget"]) > 0, f"nonpositive budget {rid_q}")
        # graph family property independently recomputed
        if fam in (0, 1, 2, 7):
            adj = inc if fam in (0, 1, 2) else par
            ep = endpoints(adj[repo], seed, hops)
            ck(len(ep) == 1, f"answerable family expected unique endpoint {rid_q} got {len(ep)}")
            if len(ep) == 1:
                ck(next(iter(ep)) == q["truth"], f"recomputed endpoint != truth {rid_q}")
            if fam == 0:
                ck(len(inc[repo].get(seed, [])) >= 2, f"R7 seed outdeg<2 {rid_q}")
            if fam == 2:
                # 4-hop graph could have zero if intermediate cycles; verify property via builder counts only
                pass
        elif fam == 3:
            ep = endpoints(inc[repo], seed, 3)
            ck(len(ep) > 1, f"R10 expected >1 endpoints {rid_q} got {len(ep)}")
        elif fam == 4:
            ep3 = endpoints(inc[repo], seed, 3)
            ck(len(ep3) == 0, f"R11 expected 0 depth3 endpoints {rid_q} got {len(ep3)}")
            ck(len(inc[repo].get(seed, [])) > 0, f"R11 seed has no outgoing {rid_q}")
        elif fam == 5:
            # stale3 witness has 3 records and last_change then parent then parent
            ck(len(wids) == 3, f"R12 expected 3 witness records {rid_q}")
            if len(wids) == 3:
                for i in range(3):
                    t = recs[wids[i]]["text"].split()
                    want_rel = "last_change" if i == 0 else "parent"
                    ck(t[2] == want_rel, f"R12 witness relation wrong {rid_q} i={i}")
        elif fam == 6:
            ck(len(inc[repo].get(seed, [])) == 0 and indeg[repo].get(seed, 0) >= 3,
               f"R13 decoy property wrong {rid_q}")
        ck(q["question"].find(seed) >= 0 or q["question"].find(slug(q["entity"])) >= 0,
           f"question missing seed mention {rid_q}")
    # entity-disjoint dev/confirm
    overlap = split_entities["dev"] & split_entities["confirm"]
    ck(not overlap, f"dev/confirm entity overlap {len(overlap)}")
    # family caps and counts
    fam_counts = collections.defaultdict(lambda: {"dev": 0, "confirm": 0})
    names = ["R7_hub_2hop_include", "R8_deep_3hop_include", "R9_deep_4hop_include",
             "R10_ambiguous_3hop_include", "R11_deadend_3hop_include",
             "R12_stale_3hop_update", "R13_decoy_indegree_include", "R14_commit_3hop"]
    for q in q2:
        fam_counts[names[int(q["family"])]][q["split"]] += 1
    for i, n in enumerate(names):
        ck(fam_counts[n]["dev"] <= 16, f"dev cap exceeded {n}")
        ck(fam_counts[n]["confirm"] <= 64, f"confirm cap exceeded {n}")
        ck(fam_counts[n]["confirm"] > 0, f"empty confirm family {n}")
    out = {
        "schema": "cyber.nextgen.p2mr2_query_validation.v1",
        "status": "PASS" if not fails else "FAIL",
        "checks": checks, "failures": len(fails),
        "failure_examples": fails[:20],
        "corpus_sha256": sha_file(args.corpus),
        "mr1_queries_sha256": sha_file(args.mr1_queries),
        "mr2_queries_sha256": sha_file(args.mr2_queries),
        "queries": len(q2),
        "family_counts": {k: dict(v) for k, v in fam_counts.items()},
        "dev_confirm_entity_overlap": len(overlap),
        "heldout_vs_mr1_confirm": True if not fails else None,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True); f.write("\n")
    print(json.dumps({k: out[k] for k in ("status", "checks", "failures", "queries")}, indent=2))
    return 0 if not fails else 1

if __name__ == "__main__":
    sys.exit(main())
