#!/usr/bin/env python3
"""P2-MR1 deterministic real-corpus fixture builder (owned new write-only R&D tool).

Extracts REAL facts from owned local repositories (no network, read-only):
  * project-local #include edges (line + source file sha256)
  * git commit parent facts (commit/tree/repo sha256 provenance)
  * git file-history last_change facts (current + real stale earlier commits)
  * verbatim prose paragraphs from owned docs (path+sha256+byte span)
and emits deterministic corpus.tsv / queries.tsv / manifest.json with
dev/confirm entity-disjoint splits and independently computed truth labels.
Neither the router nor any arm contributes to truth labels.
"""
import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys

REPOS = {
    "cyber-harness": "/home/mike/Documents/Github/cyber-harness",
    "cyber-llama": "/home/mike/Documents/Github/cyber-llama",
}
INCLUDE_SPECS = {
    "cyber-harness": {
        "bases": ["include/cyber", "include/cyber_harness", "src"],
        "prefixes": ("cyber/", "cyber_harness/"),
        "exts": (".cpp", ".hpp", ".h", ".c"),
    },
    "cyber-llama": {
        "bases": ["include/cyber_llama", "src/cyber"],
        "prefixes": ("cyber_llama/",),
        "exts": (".cpp", ".hpp"),
    },
}
COMMIT_WINDOW = {"cyber-harness": 40, "cyber-llama": 120}
PROSE_SPECS = {
    "cyber-harness": {
        "dirs": ["docs/adr", "reports/audits"],
        "files": [
            "AGENTS.md",
            "plans/MASTER-ARCHITECTURE-AND-PRODUCTION-LOOP.md",
        ],
        "max_paragraphs": 320,
    },
    "cyber-llama": {
        "dirs": [],
        "files": [
            "README.cyber.md",
            "AGENTS.md",
            "docs/CYBER_LLAMA_ARCHITECTURE.md",
            "docs/VULKAN_HPC_ARCHITECTURE.md",
        ],
        "max_paragraphs": 200,
    },
}
FAMILIES = [
    ("R1_2hop_include", 0, 2),
    ("R2_3hop_include", 1, 3),
    ("R3_ambiguous_include", 2, 2),
    ("R4_nochain_include", 3, 2),
    ("R5_stale_update", 4, 2),
    ("R6_commit_2hop", 5, 2),
]
FAMILY_NAME = {i: n for n, i, _ in FAMILIES}
FAMILY_HOPS = {i: h for _, i, h in FAMILIES}
CONFIRM_CAP = 64
DEV_CAP = 16


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(root, *args):
    r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {root}: {r.stderr}")
    return r.stdout


def slug(relpath):
    return re.sub(r"[^A-Za-z0-9_]", "_", relpath)


def est_tokens(text):
    n = len(text.encode("utf-8"))
    return max(1, (n + 3) // 4)


def flatten(text):
    return re.sub(r"[\t\r\n]+", " ", text).strip()


def split_for(repo, entity):
    h = hashlib.sha256(f"p2mr1:{repo}:{entity}".encode("utf-8")).hexdigest()
    return "dev" if int(h[:8], 16) % 5 == 0 else "confirm"


class Window:
    def __init__(self, root, n):
        self.root = root
        out = git(root, "log", "-n", str(n), "--format=%x1e%H%x09%ct%x09%P%x09%T%x09%s",
                  "--name-only")
        self.commits = {}
        self.order = []
        self.file_touches = {}
        for block in out.split("\x1e"):
            block = block.strip("\n")
            if not block.strip():
                continue
            lines = block.split("\n")
            head = lines[0]
            parts = head.split("\t", 4)
            if len(parts) < 4:
                continue
            h, ct, parents, tree = parts[0], int(parts[1]), parts[2], parts[3]
            subject = parts[4] if len(parts) > 4 else ""
            info = {
                "hash": h,
                "ct": ct,
                "parents": parents.split() if parents.strip() else [],
                "tree": tree,
                "subject": subject,
            }
            self.commits[h] = info
            self.order.append(h)
            files = sorted({ln.strip() for ln in lines[1:] if ln.strip()})
            info["files"] = files
            for f in files:
                self.file_touches.setdefault(f, []).append(h)

    def touches(self, path):
        return list(self.file_touches.get(path, []))


def get_commit(root, cache, h):
    if h in cache:
        return cache[h]
    out = git(root, "show", "-s", "--format=%H%x09%ct%x09%P%x09%T%x09%s", h).strip()
    parts = out.split("\t", 4)
    info = {
        "hash": parts[0],
        "ct": int(parts[1]),
        "parents": parts[2].split() if parts[2].strip() else [],
        "tree": parts[3],
        "subject": parts[4] if len(parts) > 4 else "",
        "files": [],
    }
    cache[h] = info
    return info


def path_timestamp(root, path, ts_cache, win_ct):
    if path in ts_cache:
        return ts_cache[path]
    try:
        out = git(root, "log", "-1", "--format=%ct", "--", path).strip()
        ct = int(out) if out else None
    except Exception:
        ct = None
    if ct is None:
        full = os.path.join(root, path)
        ct = int(os.path.getmtime(full)) if os.path.exists(full) else 0
    ts_cache[path] = ct
    return ct


def extract_include_graph(repo, root, spec, records, provenance):
    edges = {}
    nodes = set()
    scanned = {}
    for base in spec["bases"]:
        d = os.path.join(root, base)
        if not os.path.isdir(d):
            continue
        for dp, dn, fn in os.walk(d):
            dn.sort()
            for f in sorted(fn):
                if not f.endswith(spec["exts"]):
                    continue
                full = os.path.join(dp, f)
                rel = os.path.relpath(full, root).replace(os.sep, "/")
                nodes.add(rel)
                with open(full, "r", errors="ignore") as fh:
                    txt = fh.read()
                src_sha = sha256_file(full)
                scanned[rel] = src_sha
                for m in re.finditer(r'#include\s+"([^"]+)"', txt):
                    inc = m.group(1)
                    if not inc.startswith(spec["prefixes"]):
                        continue
                    target = None
                    for cand in ("include/" + inc, inc):
                        if os.path.isfile(os.path.join(root, cand)):
                            target = cand
                            break
                    if target is None or target == rel:
                        continue
                    lineno = txt[:m.start()].count("\n") + 1
                    key = (rel, target)
                    if key not in edges:
                        edges[key] = lineno
    ts_cache = {}
    recs = {}
    for (src, dst), lineno in sorted(edges.items()):
        s_slug, d_slug = slug(src), slug(dst)
        sha = scanned[src]
        text = (f"FACT {s_slug} includes {d_slug} . include line {lineno} of {src} "
                f"provenance sha256 {sha}")
        text = flatten(text)
        ts = path_timestamp(root, src, ts_cache, None)
        rid = f"inc:{repo}:{s_slug}->{d_slug}"
        recs[rid] = {
            "id": rid,
            "timestamp": ts,
            "importance": 0.5,
            "text": text,
            "tokens": est_tokens(text),
            "prov": {
                "kind": "include_edge",
                "repo": repo,
                "src": src,
                "dst": dst,
                "line": lineno,
                "file_sha256": sha,
            },
        }
    records.update(recs)
    provenance.extend({
        "kind": "include_edge",
        "repo": repo,
        "record_id": r["id"],
        "src": r["prov"]["src"],
        "dst": r["prov"]["dst"],
        "line": r["prov"]["line"],
        "file_sha256": r["prov"]["file_sha256"],
        "timestamp": r["timestamp"],
    } for r in recs.values())
    # adjacency on (repo, node) keyed by relpath
    adj = {}
    for (src, dst) in edges:
        adj.setdefault(src, set()).add(dst)
    return nodes, adj, scanned


def simple_endpoints(adj, start, hops):
    ends = set()
    paths = []

    def dfs(node, depth, path, acc):
        if depth == hops:
            ends.add(node)
            paths.append(list(acc))
            return
        path.add(node)
        for nxt in sorted(adj.get(node, ())):
            if nxt in path:
                continue
            acc.append(nxt)
            dfs(nxt, depth + 1, path, acc)
            acc.pop()
        path.discard(node)

    dfs(start, 0, set(), [])
    return ends, paths


def extract_prose(repo, root, spec, records, provenance):
    files = []
    for d in spec["dirs"]:
        full = os.path.join(root, d)
        if os.path.isdir(full):
            for f in sorted(os.listdir(full)):
                if f.endswith(".md"):
                    files.append(os.path.join(d, f))
    for f in spec["files"]:
        if os.path.isfile(os.path.join(root, f)):
            files.append(f)
    files = sorted(set(files))
    ts_cache = {}
    para_count = 0
    sources = {}
    for rel in files:
        if para_count >= spec["max_paragraphs"]:
            break
        full = os.path.join(root, rel)
        raw = open(full, "rb").read()
        sha = sha256_bytes(raw)
        txt = raw.decode("utf-8", errors="ignore")
        ts = path_timestamp(root, rel, ts_cache, None)
        sources[rel] = {"sha256": sha, "bytes": len(raw)}
        # split into paragraphs on blank lines; remove fenced code blocks
        lines = txt.splitlines()
        in_fence = False
        clean_lines = []
        for ln in lines:
            if re.match(r"^\s*(```|~~~)", ln):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            clean_lines.append(ln)
        clean = "\n".join(clean_lines)
        # track byte offset approximately by locating paragraph text in raw
        for para in re.split(r"\n\s*\n", clean):
            if para_count >= spec["max_paragraphs"]:
                break
            p = " ".join(x.strip() for x in para.splitlines() if x.strip())
            if not p or p.startswith(("#", "|", "-", "*", ">", "1.", "2.", "3.")):
                continue
            words = p.split()
            if not (40 <= len(words) <= 120):
                continue
            alpha = sum(1 for w in words if re.search(r"[A-Za-z]", w))
            if alpha < 0.7 * len(words):
                continue
            # never inject facts from prose
            toks = re.findall(r"[A-Za-z0-9_]+", p)
            if "FACT" in toks:
                continue
            if any(toks[i] == "FACT" for i in range(len(toks))):
                continue
            text = flatten(p)
            if est_tokens(text) > 320:
                continue
            off = raw.find(p.split()[0].encode("utf-8"))
            para_count += 1
            rid = f"prose:{repo}:{rel}:{para_count}"
            rec = {
                "id": rid,
                "timestamp": ts,
                "importance": 0.3,
                "text": text,
                "tokens": est_tokens(text),
                "prov": {
                    "kind": "prose_paragraph",
                    "repo": repo,
                    "path": rel,
                    "file_sha256": sha,
                    "words": len(words),
                    "first_word_offset": off if off >= 0 else 0,
                },
            }
            records[rid] = rec
            provenance.append({
                "kind": "prose_paragraph",
                "repo": repo,
                "record_id": rid,
                "path": rel,
                "file_sha256": sha,
                "timestamp": ts,
                "words": len(words),
            })
    return sources


def commit_record(rid, h, parent, info, repo, text_prefix="FACT"):
    text = (f"{text_prefix} {h} parent {parent} . {info['subject']} date {info['ct']} "
            f"provenance git {repo} commit {h} tree {info['tree']}")
    text = flatten(text)
    return {
        "id": rid,
        "timestamp": info["ct"],
        "importance": 0.5,
        "text": text,
        "tokens": est_tokens(text),
        "prov": {
            "kind": "commit_parent",
            "repo": repo,
            "commit": h,
            "parent": parent,
            "tree": info["tree"],
            "subject": info["subject"],
        },
    }


def last_change_record(repo, path, commit_hash, ct, text_kind="current"):
    fs = slug(path)
    text = (f"FACT {fs} last_change {commit_hash} . commit {commit_hash} touched {path} "
            f"at {ct} provenance git log {repo} -- {path}")
    text = flatten(text)
    rid = f"hist:{repo}:{fs}:{commit_hash[:12]}"
    return {
        "id": rid,
        "timestamp": ct,
        "importance": 0.5,
        "text": text,
        "tokens": est_tokens(text),
        "prov": {
            "kind": "file_last_change",
            "repo": repo,
            "path": path,
            "commit": commit_hash,
            "ct": ct,
            "text_kind": text_kind,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/opencode/w13_nextgen_p2mr1/data")
    args = ap.parse_args()
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    records = {}
    provenance = []
    manifest = {
        "schema": "p2mr1.real_corpus.manifest.v1",
        "repos": {r: {"head": git(p, "rev-parse", "HEAD").strip(),
                      "dirty_expected": True}
                  for r, p in REPOS.items()},
        "include_graphs": {},
        "prose_sources": {},
        "git_commits": {},
        "counts": {},
        "splits": {},
    }
    graph = {}       # repo -> (nodes, adj)
    scanned_all = {}
    for repo, root in REPOS.items():
        nodes, adj, scanned = extract_include_graph(
            repo, root, INCLUDE_SPECS[repo], records, provenance)
        graph[repo] = (nodes, adj)
        scanned_all[repo] = scanned
        manifest["include_graphs"][repo] = {
            "nodes": len(nodes),
            "edges": sum(len(v) for v in adj.values()),
            "source_files": len(scanned),
        }
        prose_sources = extract_prose(repo, root, PROSE_SPECS[repo], records, provenance)
        manifest["prose_sources"][repo] = prose_sources

    # Git windows and commit parent facts.
    windows = {}
    commit_info = {}
    for repo, root in REPOS.items():
        w = Window(root, COMMIT_WINDOW[repo])
        windows[repo] = w
        for h, info in w.commits.items():
            commit_info[(repo, h)] = info
            for p in info["parents"]:
                rid = f"commit:{repo}:{h}->parent:{p}"
                rec = commit_record(rid, h, p, info, repo)
                records[rid] = rec
                provenance.append({
                    "kind": "commit_parent", "repo": repo, "record_id": rid,
                    "commit": h, "parent": p, "tree": info["tree"], "ct": info["ct"],
                })
        manifest["git_commits"][repo] = {
            "window": COMMIT_WINDOW[repo],
            "commits_in_window": len(w.commits),
            "head": w.order[0] if w.order else "",
        }

    # Family queries (built after records; budgets computed at end).
    queries = []  # dicts
    used_splits = {}  # (repo, entity) -> split

    def split_of(repo, entity):
        if (repo, entity) not in used_splits:
            used_splits[(repo, entity)] = split_for(repo, entity)
        return used_splits[(repo, entity)]

    def sample_entities(items, cap_confirm=CONFIRM_CAP, cap_dev=DEV_CAP):
        dev, confirm = [], []
        for it in sorted(items):
            sp = split_of(it[0], it[1])
            (dev if sp == "dev" else confirm).append(it)
        return dev[:cap_dev], confirm[:cap_confirm]

    # Compute endpoints per node (memoized per repo/node/hops).
    ep_cache = {}
    path_cache = {}

    def endpoints(repo, node, hops):
        key = (repo, node, hops)
        if key not in ep_cache:
            ends, paths = simple_endpoints(graph[repo][1], node, hops)
            ep_cache[key] = ends
            path_cache[key] = paths
        return ep_cache[key], path_cache[key]

    # R1/R2/R3/R4 eligible
    r1 = []
    r2 = []
    r3 = []
    r4 = []
    for repo in REPOS:
        nodes, adj = graph[repo]
        for node in sorted(nodes):
            e2, _ = endpoints(repo, node, 2)
            e3, _ = endpoints(repo, node, 3)
            if len(e2) == 1:
                r1.append((repo, node))
            elif len(e2) > 1:
                r3.append((repo, node))
            elif len(e2) == 0:
                r4.append((repo, node))
            if len(e3) == 1:
                r2.append((repo, node))

    # R5 eligible file-history stale seeds from git windows.
    r5_elig = []  # (repo, path, latest_hash, old_hashes)
    for repo, root in REPOS.items():
        w = windows[repo]
        for path, touches in sorted(w.file_touches.items()):
            # distinct commits newest first in window order (log order)
            uniq = []
            seen = set()
            for h in touches:
                if h not in seen:
                    seen.add(h)
                    uniq.append(h)
            if len(uniq) < 2:
                continue
            latest = uniq[0]
            linfo = w.commits.get(latest)
            if linfo is None or len(linfo["parents"]) != 1:
                continue
            olds = []
            for h in uniq[1:]:
                oinfo = w.commits.get(h)
                if oinfo is None:
                    continue
                if not oinfo["parents"]:
                    continue
                if oinfo["ct"] >= linfo["ct"]:
                    continue
                olds.append(h)
                if len(olds) >= 2:
                    break
            if not olds:
                continue
            r5_elig.append((repo, path, latest, tuple(olds)))

    # R6 commit 2-hop eligible from window parent graph.
    r6_elig = []
    for repo, w in windows.items():
        for h in w.order:
            info = w.commits[h]
            if len(info["parents"]) != 1:
                continue
            p1 = info["parents"][0]
            if p1 not in w.commits:
                continue
            p1info = w.commits[p1]
            # only paths where p1->p2 edge yields exactly one depth-2 endpoint
            p2s = sorted(set(p1info["parents"]))
            if len(p2s) != 1:
                continue
            p2 = p2s[0]
            r6_elig.append((repo, h, p1, p2))

    # Select dev/confirm query seeds per family (entity-disjoint by split hash).
    sel = {}
    sel["R1"] = sample_entities(r1)
    sel["R2"] = sample_entities(r2)
    sel["R3"] = sample_entities(r3)
    sel["R4"] = sample_entities(r4)
    sel["R5"] = sample_entities([(r, p) for (r, p, l, o) in r5_elig])
    sel["R6"] = sample_entities([(r, h) for (r, h, p1, p2) in r6_elig])
    manifest["splits"] = {k: {"dev": len(v[0]), "confirm": len(v[1])}
                          for k, v in sel.items()}

    # Index lookups
    r5_map = {(r, p): (r, p, l, o) for (r, p, l, o) in r5_elig}
    r6_map = {(r, h): (r, h, p1, p2) for (r, h, p1, p2) in r6_elig}

    # Add last_change records only for R5 selected files (dev+confirm).
    required_commits = {}  # repo -> {hash: info}
    for repo in REPOS:
        for h, info in windows[repo].commits.items():
            required_commits.setdefault(repo, {})[h] = info
    for split_idx, split in enumerate(("dev", "confirm")):
        for (repo, path) in sel["R5"][split_idx]:
            _, _, latest, olds = r5_map[(repo, path)]
            w = windows[repo]
            for h in [latest] + list(olds):
                info = w.commits[h]
                required_commits.setdefault(repo, {})[h] = info
                kind = "current" if h == latest else "stale_old"
                rid = f"hist:{repo}:{slug(path)}:{h[:12]}"
                records[rid] = last_change_record(repo, path, h, info["ct"], kind)
                provenance.append({
                    "kind": "file_last_change", "repo": repo, "record_id": rid,
                    "path": path, "commit": h, "ct": info["ct"], "text_kind": kind,
                })
                for p in info["parents"]:
                    pinfo = get_commit(REPOS[repo], required_commits[repo], p)
                    required_commits[repo][p] = pinfo
    # Add parent records for required commits fetched outside window.
    for repo, cmap in required_commits.items():
        for h, info in sorted(cmap.items()):
            for p in info["parents"]:
                rid = f"commit:{repo}:{h}->parent:{p}"
                if rid not in records:
                    records[rid] = commit_record(rid, h, p, info, repo)
                    provenance.append({
                        "kind": "commit_parent", "repo": repo, "record_id": rid,
                        "commit": h, "parent": p, "tree": info["tree"], "ct": info["ct"],
                    })

    query_seq = 0
    question_templates = {}
    for fam_name, fam_id, hops in FAMILIES:
        for split_idx, split in enumerate(("dev", "confirm")):
            if fam_id == 0:
                seeds = sel["R1"][split_idx]
            elif fam_id == 1:
                seeds = sel["R2"][split_idx]
            elif fam_id == 2:
                seeds = sel["R3"][split_idx]
            elif fam_id == 3:
                seeds = sel["R4"][split_idx]
            elif fam_id == 4:
                seeds = sel["R5"][split_idx]
            else:
                seeds = sel["R6"][split_idx]
            for repo, entity in sorted(seeds):
                query_seq += 1
                seed_slug = slug(entity)
                if fam_id in (0, 1, 2, 3):
                    ends, paths = endpoints(repo, entity, hops)
                    truth = next(iter(ends)) if (fam_id in (0, 1)) else ""
                    truth_slug = slug(truth) if truth else ""
                    witness_ids = []
                    if paths:
                        seq = [entity] + paths[0]
                        witness_ids = [
                            f"inc:{repo}:{slug(seq[i])}->{slug(seq[i + 1])}"
                            for i in range(len(seq) - 1)
                        ]
                    question = (
                        f"Starting from file {entity} ({seed_slug}), follow the includes "
                        f"relation for {hops} hops in the current repository. Which file is reached?"
                    )
                    qid = f"{fam_name}:{repo}:{seed_slug}:h{hops}"
                    q = {
                        "qid": qid, "family": fam_id, "family_name": fam_name,
                        "split": split, "repo": repo, "seed": seed_slug,
                        "hops": hops, "truth": truth_slug, "question": question,
                        "witness_ids": ",".join(witness_ids), "entity": entity,
                    }
                    queries.append(q)
                elif fam_id == 4:
                    _, _, latest, olds = r5_map[(repo, entity)]
                    linfo = required_commits[repo][latest]
                    if len(linfo["parents"]) != 1:
                        raise RuntimeError(f"stale latest commit not single-parent: {latest}")
                    truth = linfo["parents"][0]
                    cur_rec = records[f"hist:{repo}:{slug(entity)}:{latest[:12]}"]
                    par_rid = f"commit:{repo}:{latest}->parent:{truth}"
                    witness_ids = [cur_rec["id"], par_rid]
                    question = (
                        f"Starting from file {entity} ({seed_slug}), follow the current "
                        f"last_change relation to the commit and then its parent relation "
                        f"for 2 hops. Which commit hash is reached?"
                    )
                    qid = f"{fam_name}:{repo}:{seed_slug}:h2"
                    queries.append({
                        "qid": qid, "family": fam_id, "family_name": fam_name,
                        "split": split, "repo": repo, "seed": seed_slug,
                        "hops": 2, "truth": truth, "question": question,
                        "witness_ids": ",".join(witness_ids), "entity": entity,
                    })
                else:
                    _, h, p1, p2 = r6_map[(repo, entity)]
                    witness_ids = [
                        f"commit:{repo}:{h}->parent:{p1}",
                        f"commit:{repo}:{p1}->parent:{p2}",
                    ]
                    question = (
                        f"Starting from commit {h}, follow the parent relation for 2 hops. "
                        f"Which commit hash is reached?"
                    )
                    qid = f"{fam_name}:{repo}:{h}:h2"
                    queries.append({
                        "qid": qid, "family": fam_id, "family_name": fam_name,
                        "split": split, "repo": repo, "seed": seed_slug,
                        "hops": 2, "truth": p2, "question": question,
                        "witness_ids": ",".join(witness_ids), "entity": entity,
                    })

    # Budgets from witness records (all present).
    missing_witness = 0
    for q in queries:
        fam = q["family"]
        wids = [x for x in q["witness_ids"].split(",") if x]
        if wids:
            for wid in wids:
                if wid not in records:
                    missing_witness += 1
                    raise RuntimeError(f"missing witness record {wid} for {q['qid']}")
            q["token_budget"] = sum(records[w]["tokens"] for w in wids)
        else:
            q["token_budget"] = 0
    r1_budgets = [q["token_budget"] for q in queries if q["family"] == 0]
    if not r1_budgets:
        raise RuntimeError("no R1 witnesses for median budget")
    median_r1 = math.ceil(statistics.median(r1_budgets))
    for q in queries:
        if q["family"] == 3:
            q["token_budget"] = median_r1
        q["item_budget"] = q["hops"] + 2
        q["bytes_budget"] = None

    # Deduplicate/validate records and queries determinism.
    record_ids = set()
    for rid, rec in records.items():
        if rec["tokens"] != est_tokens(rec["text"]):
            raise RuntimeError(f"token mismatch {rid}")
        if any(ch in rec["text"] for ch in "\t\n\r"):
            raise RuntimeError(f"bad whitespace in {rid}")
        if rid in record_ids:
            raise RuntimeError(f"dup id {rid}")
        record_ids.add(rid)
    qids = set()
    for q in queries:
        if q["qid"] in qids:
            raise RuntimeError(f"dup qid {q['qid']}")
        qids.add(q["qid"])
        if q["family"] in (2, 3):
            if q["truth"] != "":
                raise RuntimeError("abstain truth should be empty")
        else:
            if not q["truth"]:
                raise RuntimeError(f"missing truth {q['qid']}")

    # Write corpus.tsv canonical row order (by id) and queries.tsv (sorted by qid).
    corpus_path = os.path.join(out_dir, "corpus.tsv")
    with open(corpus_path, "w", encoding="utf-8") as f:
        f.write("id\ttimestamp\timportance\tquarantine\ttext\n")
        for rid in sorted(records):
            r = records[rid]
            f.write(f"{r['id']}\t{r['timestamp']}\t{r['importance']:.3f}\t0\t{r['text']}\n")
    queries_path = os.path.join(out_dir, "queries.tsv")
    qcols = ["qid", "family", "split", "repo", "seed", "hops", "token_budget",
             "item_budget", "truth", "question", "witness_ids", "entity"]
    with open(queries_path, "w", encoding="utf-8") as f:
        f.write("\t".join(qcols) + "\n")
        for q in sorted(queries, key=lambda x: x["qid"]):
            row = []
            for c in qcols:
                v = q.get(c, "")
                v = flatten(str(v))
                row.append(v)
            f.write("\t".join(row) + "\n")

    # Manifest provenance summary + source hashes.
    used_sources = {}
    for p in provenance:
        if p["kind"] == "include_edge":
            key = (p["repo"], p["src"])
            used_sources[key] = p["file_sha256"]
        elif p["kind"] == "prose_paragraph":
            key = (p["repo"], p["path"])
            used_sources[key] = p["file_sha256"]
    manifest["counts"] = {
        "records": len(records),
        "queries_total": len(queries),
        "queries_dev": sum(1 for q in queries if q["split"] == "dev"),
        "queries_confirm": sum(1 for q in queries if q["split"] == "confirm"),
        "by_family_split": {
            fam_name: {
                "dev": sum(1 for q in queries if q["family"] == fid and q["split"] == "dev"),
                "confirm": sum(1 for q in queries if q["family"] == fid and q["split"] == "confirm"),
            } for fam_name, fid, _ in FAMILIES
        },
        "records_by_kind": {},
    }
    for r in records.values():
        k = r["prov"]["kind"]
        manifest["counts"]["records_by_kind"][k] = manifest["counts"]["records_by_kind"].get(k, 0) + 1
    manifest["used_source_files"] = [
        {"repo": repo, "path": path, "sha256": sha}
        for (repo, path), sha in sorted(used_sources.items())
    ]
    manifest["budget_stats"] = {
        "r1_witness_budget_median": median_r1,
        "per_family_mean_witness_budget": {
            fam_name: round(statistics.mean(
                [q["token_budget"] for q in queries if q["family"] == fid]), 2)
            for fam_name, fid, _ in FAMILIES
            if any(q["family"] == fid for q in queries)
        },
    }
    manifest["fixture"] = {
        "corpus_sha256": sha256_file(corpus_path),
        "queries_sha256": sha256_file(queries_path),
        "corpus_bytes": os.path.getsize(corpus_path),
        "queries_bytes": os.path.getsize(queries_path),
        "corpus_records": len(records),
        "queries": len(queries),
        "total_corpus_tokens": sum(r["tokens"] for r in records.values()),
    }
    manifest["provenance_entries_sha256"] = sha256_bytes(
        json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({
        "records": len(records),
        "queries": len(queries),
        "confirm": manifest["counts"]["queries_confirm"],
        "dev": manifest["counts"]["queries_dev"],
        "total_corpus_tokens": manifest["fixture"]["total_corpus_tokens"],
        "corpus_sha256": manifest["fixture"]["corpus_sha256"],
        "queries_sha256": manifest["fixture"]["queries_sha256"],
        "manifest_sha256": sha256_file(manifest_path),
        "by_family_split": manifest["counts"]["by_family_split"],
        "records_by_kind": manifest["counts"]["records_by_kind"],
        "budget_stats": manifest["budget_stats"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
