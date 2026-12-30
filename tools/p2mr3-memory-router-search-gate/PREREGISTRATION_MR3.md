# P2-MR3 pre-registration — strict search/gate dominance, bounded endpoint-set DP, provenance-conflict gate, clean-path search, temporal counterfactuals, larger held-out sets (frozen)

Frozen 2026-12-24 before any official P2-MR3 DEV calibration or CONFIRM
evaluation. A 34-query (2 per family, mixed split) implementation smoke run
was executed only to check code paths/no crashes; it is not used for threshold
selection and its results are not part of the confirmatory analysis.

Producer != judge: all truth labels and hint-truth sets are computed by the
fixture/query builder `build_mr3_corpus_and_queries.py` from the corpus
triples with independent stale/as-of graph semantics and witness replay; no
router arm contributes truth. Classical CPU only; no live-model, network,
quantum or physical-speedup claim in this driver. No Make/CMake, plans/docs/
provenance/fitness, active-lane or existing sealed-receipt edits; private
builds under `/tmp/opencode/w13_nextgen_p2mr3`.

## 1. Fixture, additions, splits and budgets

- Base: byte-identical P2-MR1 real corpus snapshot (2451 records, sha256
  `f8b672aec06fe5ae5b9f68d4c38475de3b32faa47c27b2ff749d148242be2497`) plus:
  - 309 real cross-repo `references` records extracted deterministically from
    git HEAD blobs: target repository paths under `include/`/`src/` (excluding
    CMakeLists) literally found in the other repository's files, with source/
    target path and blob sha256 in provenance text. No network.
  - Clearly-labeled adversarial/dense synthetic overlays (all provenance text
    says adversarial/overlay; timestamps constant):
    - F10 R17_equal_conflict_internal: 2-hop chain with two records claiming
      different objects with the SAME `(subject, relation, include line N of
      path)` provenance; one branch dead-ends so the graph endpoint set is a
      singleton, and selected-record evidence alone is conflict-free. Truth:
      expected abstain (conflicting source-line provenance).
    - F11 R18_poisoned_path_include: unique endpoint with 1 clean path and 6
      poisoned parallel paths whose first record internally claims 6 objects
      for `(seed, includes)`; truth unique endpoint; clean path is witness.
    - F12 R19_dense_budget_include: 16x16 layered include DAG (256 simple
      paths), unique endpoint, token budget = exact cheap-path token sum so
      only the cheap path fits budget; truth cheap-path endpoint.
    - F13 R20_dense_ambiguous_hints_include: 12x12 layered DAG ending in two
      endpoints (288 simple paths); truth expected abstain, hint-truth is the
      exact two-endpoint set.
  - Real temporal counterfactual F14 R21_asof_rollback_update: `as of
    <old_ts>` before the newest `last_change` update, so the stale/updated
    fact reverts to the real old commit; truth is the parent of the old commit
    (verified to differ from the current-state answer). Real query text
    contains `as of timestamp <old_ts>` and TSV carries `as_of`.
- Corpus3: 3231 records (2451 base + 780 overlay/xref).
- Splits: new entity/seed salt `sha256("p2mr3:"+repo+":"+seed)%5==0 -> dev
  else confirm`; DEV/CONFIRM entity-disjoint within MR3. Because all available
  real seeds are used to enlarge held-out samples for R8/R9/R12/R14/R16/R21,
  MR3 CONFIRM intentionally overlaps prior P2-MR1/MR2 query seeds; it is held
  out from MR3 DEV calibration only. This cross-round overlap is reported in
  the receipt limits (not an independent replication of MR1/MR2).
- Family caps (dev/confirm): F0 R7 12/40; F1 R8 13/64; F2 R9 6/32; F3 R10 8/24;
  F4 R11 8/24; F5 R12 16/80; F6 R13 8/24; F7 R14 12/32; F8 R15 deep 5-hop 2/8;
  F9 R16 commit 4-hop 12/32; F10 R17 conflict 10/32; F11 R18 poison 10/32;
  F12 R19 dense budget 8/24; F13 R20 dense ambiguous 5/16; F14 R21 as-of 12/48;
  F15 R22 cross-repo answerable 4/16; F16 R23 cross-repo ambiguous 6/24.
  Expected total: DEV 148 / CONFIRM 505 queries (653).
- Budgets: answerable families use exact witness-path token sum except R18
  generous 512 (all paths fit so gate/verifier attribution is not budget
  censoring) and R19 tight exact cheap-path sum. Expected-abstain real
  families use generous 4096 (so endpoint/hint gates run); R17 512; R20 3000.
  item_budget = hops+2 (R20 +4). All non-ceiling arms must obey budgets.
- Query TSV extended columns: qid,family,split,repo,seed,hops,token_budget,
  item_budget,truth,question,witness_ids,entity,as_of,hint_truth,provenance.

## 2. MR3 router extensions under test (defaults preserve N5/MR1/MR2)

Opt-in Config flags in `cyber_llama/memory_chain_router`:
- `GraphGateMode::EndpointSetDp`: layered exact-hop endpoint-set DP over walks;
  singleton walk set + chosen simple path certifies unique simple endpoint;
  layer-disjoint graphs make the walk set exact for hints/completeness
  (`frontier_complete`), otherwise bounded simple-path enumeration resolves or
  abstains fail-closed; DP state cap 200000.
- `graph_budget_prune`: prune candidate search prefixes whose token/item cost
  exceeds budget in BFS/Beam/PPR candidate generation (gate endpoint DP stays
  budget-independent so over-budget paths still contribute to endpoint
  semantics when enumerated/dp).
- `graph_clean_path` + `graph_conflict_penalty`: subtract penalty from record
  edge score when the record itself contains >1 distinct object for one
  `(subject,relation)` (record-internal conflict). Legitimate branching across
  separate records is not treated as conflict.
- `graph_conflict_gate`: fail-closed conflict gate on chosen evidence:
  internal-conflict record or conflicting claims across chosen records, plus
  provenance-keyed active contradiction: same `(subject,relation,line N of
  path)` provenance signature with >1 active object anywhere in the graph
  (catches unselected conflicting source-line claims that the selected-evidence
  second verifier cannot see).
- `Query::as_of` + `graph_honor_as_of` (+ optional `graph_parse_as_of`):
  temporal cutoff; records with timestamp > as_of are excluded before staleness
  resolution and graph construction. `graph_honor_as_of=false` is the
  NoTemporal ablation.
- Same-gate matched search controls implemented as router modes
  `RandomPathRelation` (deterministic seed-hash random simple viable path, up
  to 32 budget retries) and `RandomEdgeRelation` (random edge without
  viability, simple-path filtered). They share the exact MR3 DP gate, conflict
  gate, second verifier, temporal/stale semantics, hints and budgets; they do
  not use clean-path scoring.
- MR3 config caps for bounded production stress: `graph_max_paths=128`,
  `graph_gate_max_paths=128`. Prior MR2 arm runs with its original caps
  1024/4096; the EnumGate MR3 ablation uses the MR3 caps.

## 3. Arms (all repeated twice for determinism)

Primary: **M-MR3-BfsDpClean** (BFS + budget prune + EndpointSetDp + conflict
gate + clean-path scoring with DEV-calibrated penalty + second verifier +
stale exclusion + as-of honored + hints).

Search/gate variants and ablations (full arm list):
- M-MR3-BeamDpClean, M-MR3-PprDpClean (search policy variants, same gate)
- C-SameGate-RandomPath, C-SameGate-RandomEdge (same safety gate, random
  search policy; matched controls)
- M-MR3-BfsEnumClean (old bounded enumeration gate without DP, same search)
- M-MR3-BfsDpNoConflictGate, M-MR3-BfsDpNoClean, M-MR3-BfsDpNoSecond,
  M-MR3-BfsDpNoSecondNoConflict, M-MR3-BfsDpNoStale, M-MR3-BfsDpNoTemporal,
  M-MR3-BfsDpNoBudgetPrune, M-MR3-BfsDpNoGate, M-MR3-BfsDpNoVerify,
  M-MR3-BfsDpNoRelation
- Calibration grid arms M-MR3-Calib-P{0.00,0.10,0.25,0.50,1.00,2.00} (exact
  BfsDpClean with each penalty; Primary uses the frozen chosen penalty via
  `--primary-penalty` on CONFIRM)
- Prior arms: M-MR2-Bfs-Gate2 (prior primary, original caps/flags), M-MR1-Full
  (legacy lexical router, stale exclude)
- Matched controls/ceilings: C-Full (raw all-non-quarantined context, budget
  violations expected, non-budget-matched ceiling); C-ShuffledEdges (primary
  route on deterministic object-scrambled corpus, graded on original records;
  structure-break control)
Oracle is reported analytically as a non-arm ceiling: 100% answerable success,
0 false answers, exact hints; it is not a competitor.

## 4. Metrics, statistics, calibration, hypotheses, wiring bar

Per query x arm: Success (f2 verify_chain unique answer == truth), Abstain (no
unique answer), FalseAnswer (unique answer != truth; for expected-abstain
families any unique answer is false), selected ids digest, tokens, bytes,
evals, selected count, budget_ok, deterministic across two runs, gated outcome,
graph diagnostics (endpoints, frontier_complete, second_ok, hints, dp_used,
dp_exact, path_conflict, confidence, margin, gate_reason), hint metrics
computed against builder `hint_truth`: exact-set match, recall, precision,
emitted; all family/combined counts, rates with 95% Wilson CIs, means
tokens/bytes/evals/selected/latency. Paired exact two-sided McNemar,
paired bootstrap 95% CI (2000 resamples) for token delta; Holm correction over
pre-registered primary control set {C-SameGate-RandomPath,
C-SameGate-RandomEdge, M-MR2-Bfs-Gate2, M-MR1-Full} on answerable success;
separate Holm over MR3 ablations/variants (excluding Calib grid). Determinism
requires identical ids/tokens/bytes/evals/gated result/diagnostics/hints/dp/
path_conflict/receipt across two runs for every row.

DEV calibration (frozen before CONFIRM): run full arm set on MR3 DEV (148 q).
Selection among grid arms {P0.00,P0.10,P0.25,P0.50,P1.00,P2.00}: restrict to
arms with minimum DEV false-answer count on expected-abstain families (prefer
0); among those maximize DEV answerable success count; tie-break largest
conflict penalty (most conservative clean-path avoidance). Freeze chosen
penalty, then run CONFIRM with Primary configured to that penalty. No
CONFIRM-driven tuning. Full DEV grid table reported.

Pre-registered hypotheses (CONFIRM):
- **H1 strict search/gate dominance**: Primary answerable success >=0.90
  overall; >=0.90 on R8, >=0.80 on R9, >=0.90 on R12, >=0.90 on R18, >=0.90 on
  R19, >=0.90 on R21, >=0.80 on R22; and strictly greater paired answerable
  success than EVERY primary control (C-SameGate-RandomPath,
  C-SameGate-RandomEdge, M-MR2-Bfs-Gate2, M-MR1-Full) with exact McNemar raw
  p<0.05 and Holm-adjusted p<0.05 over the 4 controls; Primary false answers
  on expected-abstain families <= every primary control's false count.
  (C-Full is a single non-budget-matched ceiling and excluded from dominance
  bars; reported separately.)
- **H2 gate/conflict safety**: combined CONFIRM expected-abstain families
  (F3,F4,F6,F10,F13,F16) Primary false-answer rate <=0.05 and abstain rate
  >=0.95; Primary false count strictly less than M-MR3-BfsDpNoGate false
  (exact McNemar) and strictly less than M-MR2-Bfs-Gate2 false on R17
  provenance-conflict family (exact McNemar); Primary false count <=
  NoConflictGate/NoSecond/NoSecondNoConflict false counts. Report second
  verifier vs conflict gate attribution honestly.
- **H3 hint correctness/coverage**: on CONFIRM expected-abstain queries with
  non-empty hint_truth, Primary hint exact-set rate >=0.90, hint recall
  >=0.95 and hint precision >=0.95; Primary hint exact rate strictly greater
  than M-MR3-BfsEnumClean on F13 dense ambiguous hints (exact McNemar).
- **H4 preservation, temporal and cross-repo**: R12 stale success >=0.90 and
  strictly greater than NoStale on R12 (exact McNemar); R21 as-of success
  >=0.90 and strictly greater than NoTemporal; R22 cross-repo success >=0.80
  and strictly greater than M-MR1-Full; conflict/stale/as-of combinations
  handled without false answers on expected abstain.
- **H5 mechanism honesty/controls**: report all arms including Prior MR2/MR1,
  BFS/Beam/PPR, gate/second/clean/stale/temporal/budget/relation ablations,
  same-gate random-path/random-edge controls, C-Full ceiling, C-ShuffledEdges,
  oracle analytic ceiling, per-family deltas, exact token/byte/eval/latency
  means and all NODATA/limits honestly; no superiority assumed for Beam/PPR/
  second verifier/clean penalty beyond measured evidence.

**Wiring bar**: production wiring request recommended only if H1, H2, H3, H4
all SUPPORTED on CONFIRM, zero budget violations outside C-Full, and full
determinism across all arms/rows. Otherwise record
`NO_PRODUCTION_WIRING_REQUESTED` honestly. Even if supported, Make/CMake and
active-lane production call-path edits are out of scope for this lane; receipt
lists registration/wiring needs and operator approval; no production wiring is
performed or claimed by this lane.

## 5. Deliverables / policy

New owned MR3 files under `cyber-llama/tools/p2mr3-memory-router-search-gate/`
(builder, driver, PREREGISTRATION_MR3.md, validator/calibration/seal scripts)
and new unit test `cyber-llama/tests/cyber/test_memory_chain_router_mr3.cpp`;
new harness verifier/sealer scripts under `cyber-harness/scripts/verify/`;
sealed receipt
`cyber-harness/reports/receipts/nextgen_p2_memory_router_real_corpus3_closure.json`
with payload_sha256 canonicalization + tamper verification + before/after
hashes + all file hashes + exact metrics/controls + limits/NODATA +
registration/wiring needs. Legacy/MR1/MR2 unit tests must remain PASS. Live
LFM2.5 row: bounded check only if host idle and exclusive GPU lock available;
otherwise typed `NODATA:live-model-infeasible-host-model-busy` with exact busy
PIDs; no fake result. Private builds only; nice 10; -j2/-j4; one model/GPU
process at a time; no commits; no shared build touches.
