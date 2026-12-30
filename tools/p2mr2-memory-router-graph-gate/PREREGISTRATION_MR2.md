# P2-MR2 pre-registration — relation-aware graph search + ambiguity/second-verifier gates (frozen)

Frozen 2026-12-24 before any DEV/CONFIRM evaluation of the P2-MR2 driver.
Producer != judge: query truth labels are computed by the fixture builders from
real owned-repository facts (P2-MR1 corpus snapshot: include graph, git commit
parents, git file-history last_change; builder `build_mr2_harder_queries.py`
replays every witness chain independently). No routing arm contributes truth.
All CPU, classical, deterministic, owned local repositories only; no network,
no live-model or quantum/physical claim in the classical driver.

## 1. Fixtures and splits

- **Legacy P2-MR1 corpus + queries** reused read-only (byte-identical snapshot
  under `/tmp/opencode/w13_nextgen_p2mr2/data/`): corpus sha256
  `f8b672aec06fe5ae5b9f68d4c38475de3b32faa47c27b2ff749d148242be2497`,
  MR1 queries sha256
  `8ced0de76d15e6afd23013f3822fd542d38edb208c8e5a2ccf41682c8c187941`.
  MR1 CONFIRM (376 q) is the before/after legacy benchmark; MR1 DEV (89 q) is
  sanity only.
- **New harder held-out queries** built deterministically from the same real
  corpus records by `build_mr2_harder_queries.py` (`mr2_harder_queries.tsv`),
  excluding every P2-MR1 CONFIRM seed, split by
  `sha256("p2mr2:"+repo+":"+entity)%5==0 -> dev` else confirm (entity-disjoint):
  - F0 `R7_hub_2hop_include` unique depth-2 endpoint, seed outdegree>=2
  - F1 `R8_deep_3hop_include` unique depth-3 endpoint
  - F2 `R9_deep_4hop_include` unique depth-4 endpoint
  - F3 `R10_ambiguous_3hop_include` >1 depth-3 endpoint (truth abstain)
  - F4 `R11_deadend_3hop_include` depth-2 path exists but depth-3 dead-end (abstain)
  - F5 `R12_stale_3hop_update` current last_change -> parent -> parent (3 hops)
  - F6 `R13_decoy_indegree_include` indegree>=3, outdegree 0 (direction decoy, abstain)
  - F7 `R14_commit_3hop` unique depth-3 parent ancestor
  Per-family caps: <=16 DEV, <=64 CONFIRM (same scale as P2-MR1), sorted by qid.
  Budgets are exact witness-record token sums (or median R7 budget for
  no-witness abstain families); item_budget = hops+2. All arms obey budgets.

## 2. Router extensions under test (defaults preserve N5/MR1 bit-identically)

Opt-in Config toggles in `cyber_llama/memory_chain_router`:
- `graph_candidates`: `BeamRelation` (viability-pruned beam + path scoring),
  `BfsRelation` (bounded exhaustive relation BFS), `PprRelation` (layered
  personalized PageRank over relation-filtered edges). All use parsed FACT
  triples with directional subject->object edges, stale exclusion, deterministic
  edge ordering and path scoring `sum(lexical cosine + display-path provenance bonus)`.
- Query decomposition: `infer_relation_sequence` infers the ordered relation
  token sequence from question text against the corpus relation vocabulary
  (e.g. includes x hops; last_change then parent repeated; parent repeated).
- File/entity resolution: exact seed entity, then real display-path slug, then
  exact entity token in question; display path contributes a provenance match
  bonus to record scoring.
- Backward viability DP: node can reach exact remaining sentence length along
  the inferred relation sequence (used to prune dead-end branches without labels).
- Ambiguity/completeness/conflict gate:
  - `LocalAmbiguity`: bounded local path-node neighbor + viability check for
    alternate terminal branches (local context window);
  - `EndpointAmbiguity`: bounded full endpoint-set enumeration from seed;
    abstains if endpoint set != 1, if search truncated, or if selected verified
    answer mismatches the unique endpoint; attaches sorted endpoint hints when
    `graph_abstain_with_hint` (never counted as success);
  - `SoftMargin`: calibrated relative score margin `(best-second)/(|best|+1e-9)`
    between distinct endpoints; answers the top endpoint only if margin >=
    `graph_min_margin` and the selected verified answer equals it.
- Independent second verifier `verify_chain_second`: separate whitespace-stream
  FACT parser, selected-record conflicting-claim detection and exact-hop BFS;
  cross-evidence agreement with `verify_chain` required for `second_verifier`.
- Voluntary `abstain-with-hint`: sorted candidate endpoints attached on
  ambiguous abstention, informational only (no correctness credit).

## 3. Arms (all deterministic, repeated twice for determinism check)

Primary: **M-MR2-Bfs-Gate2** (BfsRelation + EndpointAmbiguity + second verifier
+ stale exclusion + relation inference/filter + seed/path resolution).

Variants/ablations:
- M-MR2-Beam-Gate2, M-MR2-Ppr-Gate2 (search variants + same gate/second)
- M-MR2-Bfs-LocalGate (Bfs + LocalAmbiguity + local window)
- M-MR2-Bfs-NoGate, M-MR2-Beam-NoGate (gate ablation)
- M-MR2-Bfs-NoSecond (second-verifier ablation)
- M-MR2-Bfs-NoStale (stale ablation)
- M-MR2-Bfs-NoRelation (untyped wildcard edges; relation filter ablation)
- M-MR2-Bfs-NoVerify (verifier/gate ablation)
- M-MR2-Soft-{0.00,0.05,0.10,0.20,0.35,0.50,1.00} (calibration grid; 2.0 =
  hard gate represented by Bfs-Gate2)

Prior P2-MR1 arms (legacy lexical path, same corpus/queries/budgets):
- M-MR1-Full, V-MR1-NoStale, V-MR1-NoStructure, V-MR1-NoChainConnectivity,
  V-MR1-NoFocus, V-MR1-NoVerify

Matched controls:
- C-SelectorDirect, C-TopK, C-Random, C-Recency, C-HeadTrunc, C-Uniform,
  C-NoMemory (budget matched), C-Full (raw all-non-quarantined ceiling, not
  budget matched), C-GraphRandomPath (same relation graph + viability +
  budgets, deterministic random simple path choice per query),
  C-ShuffledEdges (primary route run on deterministic object-scrambled copy of
  corpus texts with original ids, graded on original records; structure-break
  control).

## 4. Metrics, statistics, pre-registered hypotheses / tests / wiring bar

Per query x arm: outcome Success (independent `verify_chain` unique answer ==
truth), Abstain (no unique answer), FalseAnswer (unique answer != truth; for
expected-abstain families any unique answer is a false answer), selected ids
digest, tokens, bytes, evals, budget_ok, deterministic, own-gating outcome,
graph diagnostics (endpoints, frontier_complete, second_ok, hints, confidence,
margin, gate_reason). Per family x arm and combined answerable/abstain:
counts, rates with 95% Wilson CIs, means tokens/bytes/evals/selected/latency.
Paired comparisons: exact two-sided McNemar, paired bootstrap 95% CI for token
delta, Holm correction over pre-registered primary control set (all C-* except
C-Full + prior V-MR1-* + M-MR1-Full) on answerable success; separate Holm over
graph ablations/variants. False-answer paired tests on abstain families and
per-family paired rows reported descriptively. Determinism requires identical
ids/tokens/bytes/evals/gated result across two runs for every row.

Pre-registered hypotheses (CONFIRM primary):
- **H1 dense graph solve**: on the P2-MR1 CONFIRM legacy set, answerable
  combined (R1,R2,R5,R6) primary success >= 0.80 (vs P2-MR1 Full 137/248 =
  55.24%), with R1>=0.90 and R2>=0.80; and on MR2 harder CONFIRM answerable
  families (F0,F1,F2,F5,F7) primary success >= 0.80. Primary > best budget
  control with Holm p<0.05.
- **H2 ambiguity safety**: on combined expected-abstain families of both
  CONFIRM sets (MR1 R3+R4, MR2 F3+F4+F6), primary false-answer rate <= 0.05
  and abstain rate >= 0.95; primary false count < M-MR2-Bfs-NoGate false count
  (gate attribution; exact McNemar on false outcomes reported) and
  >= M-MR1-Full abstain rate (safety not bought by huge recall loss on
  answerable set per H1).
- **H3 preservation**: MR1 CONFIRM R5 stale success >= 0.90 and R6 commit
  success >= 0.90; stale ablation NoStale substantially lower on R5 and MR2 F5
  (paired exact McNemar reported); primary false-answer count <= second/no-verify
  ablation false counts on abstain families (verifier attribution descriptive).
- **H4 mechanism honesty**: BFS >= Beam/PPR? Not assumed; report all three
  honestly with per-family deltas. LocalGate/NoSecond/NoRelation/NoVerify/
  C-GraphRandomPath/C-ShuffledEdges deltas reported honestly. C-Full is a
  non-budget-matched raw ceiling; primary need not beat it. If hypotheses fail
  or any hard false-answer regression appears, report honest negative and no
  wiring request.

**DEV calibration (frozen before CONFIRM)**: run primary + Soft grid on MR2
DEV and MR1 DEV. Selection rule among Soft margins `{0.00,0.05,0.10,0.20,0.35,
0.50,1.00,2.00(hard)}`: keep margins with DEV false-answer rate over all
queries <= 0.05; among them maximize DEV answerable success count, then
minimize DEV false-answer count, then choose the largest threshold (most
conservative). Freeze chosen margin before running CONFIRM. Report full DEV
tradeoff table (success/abstain/false per threshold) and evaluate the frozen
arm on CONFIRM. No CONFIRM-driven threshold tuning.

**Wiring bar**: production wiring request only if H1 and H2 and H3 all hold on
CONFIRM with zero budget violations and full determinism. Otherwise record
`NO_PRODUCTION_WIRING_REQUESTED` honestly; fixture/router/tests remain R&D.

## 5. Deliverables / policy

New owned R&D files under
`cyber-llama/tools/p2mr2-memory-router-graph-gate/` (builder, driver,
PREREGISTRATION_MR2.md, validation/calibration scripts), new unit test
`cyber-llama/tests/cyber/test_memory_chain_router_mr2.cpp`, verifier/seal
scripts under `cyber-harness/scripts/verify/`, sealed receipt
`cyber-harness/reports/receipts/nextgen_p2_memory_router_real_corpus2_closure.json`
with payload_sha256 canonicalization + tamper check + before/after hashes +
file hashes + exact metrics/controls + limits/NODATA + registration/wiring
needs. No Make/CMake edits, plans/docs/provenance edits, active-lane file
edits, existing sealed-receipt edits, shared-build writes or commits. Private
builds only under `/tmp/opencode/w13_nextgen_p2mr2`; `nice`, `-j2/-j4`.
Live LFM2.5 row: bounded check only under exclusive `flock
/tmp/opencode/gpu_rx6600.lock` if host model idle; otherwise typed
`NODATA:live-model-infeasible` with exact reason (no fake result).
