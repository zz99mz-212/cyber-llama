#!/usr/bin/env python3
"""Bridge prior P2-MR1/P2-MR2 CONFIRM queries into the generic MR3 driver
TSV schema for same-gate search isolation (read-only on prior fixtures)."""
import argparse, hashlib, json, os

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mr1-queries", required=True)
    ap.add_argument("--mr2-queries", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    fam_names = [
        "R1_2hop_include", "R2_3hop_include", "R3_ambiguous_include",
        "R4_nochain_include", "R5_stale_update", "R6_commit_2hop",
        "R7_hub_2hop_include", "R8_deep_3hop_include", "R9_deep_4hop_include",
        "R10_ambiguous_3hop_include", "R11_deadend_3hop_include",
        "R12_stale_3hop_update", "R13_decoy_indegree_include", "R14_commit_3hop",
    ]
    fam_hops = [2, 3, 2, 2, 2, 2, 2, 3, 4, 3, 3, 3, 2, 3]
    fam_abstain = [0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0]
    def read(path, shift):
        lines = open(path, encoding="utf-8").read().splitlines()
        hdr = lines[0].split("\t")
        out = []
        for l in lines[1:]:
            if not l: continue
            f = l.split("\t")
            if len(f) < 12: continue
            d = dict(zip(hdr, f))
            if d.get("split") != "confirm": continue
            fam = int(d["family"]) + shift
            out.append([
                d["qid"], fam, d["split"], d["repo"], d["seed"], d["hops"],
                d["token_budget"], d["item_budget"], d["truth"], d["question"],
                d["witness_ids"], d["entity"], 0, "", "prior_confirm_bridge",
            ])
        return out
    rows = read(args.mr1_queries, 0) + read(args.mr2_queries, 6)
    os.makedirs(args.out_dir, exist_ok=True)
    qpath = os.path.join(args.out_dir, "legacy_confirm_mr3.tsv")
    hdr = ["qid","family","split","repo","seed","hops","token_budget","item_budget",
           "truth","question","witness_ids","entity","as_of","hint_truth","provenance"]
    with open(qpath, "w", encoding="utf-8", newline="") as f:
        f.write("\t".join(hdr) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    fpath = os.path.join(args.out_dir, "legacy_families.tsv")
    with open(fpath, "w", encoding="utf-8", newline="") as f:
        f.write("id\tname\thops\texpected_abstain\n")
        for i, n in enumerate(fam_names):
            f.write(f"{i}\t{n}\t{fam_hops[i]}\t{fam_abstain[i]}\n")
    counts = {}
    for r in rows:
        k = fam_names[int(r[1])]
        counts[k] = counts.get(k, 0) + 1
    manifest = {
        "schema": "cyber.nextgen.p2mr3_legacy_bridge.manifest.v1",
        "mr1_queries_sha256": hashlib.sha256(open(args.mr1_queries, "rb").read()).hexdigest(),
        "mr2_queries_sha256": hashlib.sha256(open(args.mr2_queries, "rb").read()).hexdigest(),
        "queries_sha256": hashlib.sha256(open(qpath, "rb").read()).hexdigest(),
        "families_sha256": hashlib.sha256(open(fpath, "rb").read()).hexdigest(),
        "query_count": len(rows), "per_family": counts,
        "note": "MR1/MR2 CONFIRM queries bridged for same-gate isolation; hint_truth empty (NODATA for legacy hint metric)",
    }
    mpath = os.path.join(args.out_dir, "legacy_bridge_manifest.json")
    json.dump(manifest, open(mpath, "w"), indent=2, sort_keys=True)
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
