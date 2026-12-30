# P2-MR1 pre-registration — real-corpus memory-centric reasoning router (frozen)

Frozen 2026-12-24 before any dev/confirm evaluation of the P2-MR1 driver.
Producer != judge: query answers are computed by the corpus builder directly
from owned repository ground truth (real `#include` graph and real git
history), never from any routing arm. The routing arms select records; a
shared independent text-graph reader (`memory_chain::verify_chain`) grades the
selected context. An additional self-gating row records each M-MHR arm's own
`RouteResult` answer/abstain for the chain-verifier ablation.

All CPU, classical, deterministic, owned local repositories only. No network,
no live quantum/physical claim. No production wiring is claimed by this lane.

## 1. Real-corpus fixture (all facts extracted from owned repos, no invention)

Repositories (read-only):
- `/home/mike/Documents/Github/cyber-harness` (git HEAD at freeze: 8f5e630)
- `/home/mike/Documents/Github/cyber-llama` (git HEAD at freeze: 128a487c7)

Fact sources with provenance hashes:
1. **Include graph** (`cyber_harness` + `cyber_llama`): every project-local
   `#include "cyber/..."`, `#include "cyber_harness/..."`, or
   `#include "cyber_llama/..."` line in owned `include/` and `src/` trees whose
   target resolves to an existing owned header/source. Entity id = path slug
   (non-alnum -> `_`), relation `includes`, record text:
   `FACT <src_slug> includes <dst_slug> . include line <lineno> of <src_relpath> provenance sha256 <file_sha256>`.
   Real provenance = source relative path, 1-based line number, full file
   SHA-256, repo. Timestamp = real git last-commit time of source file
   (`git log -1 --format=%ct -- path`), falling back to file mtime for
   uncommitted/untracked files. Importance 0.5. Records: all current edges.
2. **Git commit parent facts** (`cyber_llama` last 120 commits at HEAD +
   `cyber_harness` all 20 commits at HEAD, plus any parent commit required by
   queried chains): one record per parent:
   `FACT <commit> parent <parent_commit> . <subject> date <ct> provenance git <repo> commit <commit> tree <tree>`.
   Real provenance = git commit/tree hash and subject. Timestamp = commit time;
   importance 0.5. Merge commits have multiple parent records.
3. **File last-change history facts** (stale/updated family): for each file
   selected as a stale-family seed (files touched by >=2 commits in the git
   window whose latest touching commit has exactly one parent), one record per
   touching commit in the window (latest + up to 2 most recent earlier touches):
   `FACT <file_slug> last_change <commit> . commit <commit> touched <path> at <ct> provenance git log <repo> -- <path>`.
   Timestamp = commit time; importance 0.5 (identical to current fact so only
   real timestamp distinguishes current vs superseded; no label leakage).
4. **Natural-text long-context filler**: verbatim paragraphs (40-120 words,
   clean prose, deterministic file/byte order) from owned markdown docs:
   `cyber-harness/docs/adr/*.md`, `reports/audits/*.md`, `AGENTS.md`,
   `plans/MASTER-ARCHITECTURE-AND-PRODUCTION-LOOP.md`;
   `cyber-llama/README.cyber.md`, `docs/CYBER_LLAMA_ARCHITECTURE.md`,
   `docs/VULKAN_HPC_ARCHITECTURE.md`, `AGENTS.md`. Provenance = path + SHA-256
   + byte span in fixture manifest. Paragraphs containing a standalone `FACT`
   token or any parsable triple are excluded so filler never injects facts.
   Importance 0.3; timestamp = real git last-commit time (fallback mtime).

All records are non-quarantined (owned, rights-clean). Record embedding =
`features_from_tokens(tokenize(text))`; tokens = `estimate_tokens(text, 4)`.
Fixture file hashes and per-source provenance are recorded in the sealed
receipt; source files are unmodified.

## 2. Query families, splits, truth labels (from builder, never from an arm)

Eligible query seeds are partitioned deterministically into DEV/CONFIRM by
`sha256("p2mr1:" + repo + ":" + entity) % 5 == 0 -> dev`, else confirm
(approximate 20/80). DEV and CONFIRM never share an entity. DEV is sanity only
(no tuning); all reported confirmatory statistics use CONFIRM.

Families (entity-disjoint split, up to 64 confirm and up to 16 dev per family,
deterministically ordered by query id):
- **R1_2hop_include**: include-graph seed with unique depth-2 endpoint.
  Truth = that endpoint slug. Witness = the 2 real include records.
- **R2_3hop_include**: include-graph seed with unique depth-3 endpoint (seeds
  already used by R1 are allowed as distinct query ids only if same split;
  query ids/hops differ). Truth = depth-3 endpoint.
- **R3_ambiguous_include**: seed with >1 distinct depth-2 endpoints. Truth =
  abstain (empty). Any unique answer is a false answer. Budget = token sum of
  the lexicographically first real depth-2 witness path.
- **R4_nochain_include**: seed with no length-2 include path. Truth = abstain.
  Budget = fixed median token sum of R1 witness paths (rounded up to integer),
  recorded in fixture.
- **R5_stale_update**: file seed whose latest touching commit has one parent,
  with >=1 real earlier touching commit in window. Truth = parent hash of the
  latest touching commit (`last_change` then `parent`, 2 hops). Witness =
  current last_change record + latest commit parent record. Earlier
  last_change records are real stale records with strictly older timestamps.
- **R6_commit_2hop**: recent commit seed (from the windows) with a unique
  depth-2 ancestor path (single parent at each step). Truth = grandparent
  commit hash. Witness = 2 real parent records.

Hops: 2 for R1/R3/R4/R5/R6, 3 for R2. `item_budget = hops + 2`.
`token_budget` = exact token sum of the ground-truth witness records for
answerable families; R3 as above; R4 fixed median R1 witness budget. All
budgeted arms (including M-MHR variants and controls) obey the same per-query
token and item budgets. C-Full is the oracle ceiling (not budget matched).

Question text (natural): states start entity/real path, relation to follow
(`includes`, `last_change` then parent, or `parent`), exact hop count, and that
the current repository state is asked. Query embedding = weighted sparse
features over tokenized question tokens (weight 1.0 each) plus the seed entity
(weight 2.0). No witness/label is passed to any arm.

## 3. Routing arms (all deterministic, same records/query/budget)

New Config toggles in `memory_chain_router` preserve N5 defaults (all legacy
tests unmodified); full real-corpus config = N5 mhr weights with
`max_hops = query.hops` (router bounded by the asked hop count) and
`stale_policy = ExcludeSuperseded`:
- **M-MHR-Full**: hop expansion + frontier focus + chain-connectivity
  relevance + structural source-fact selection + stale exclusion + chain
  verifier.
- **V-NoStale**: `stale_policy = Off` (all else Full).
- **V-NoStructure**: `use_structural_selection = false` (record lexical
  embedding used for selector coverage).
- **V-NoChainConnectivity**: `use_chain_connectivity = false`.
- **V-NoFocus**: `frontier_focus = false` (accumulate query terms).
- **V-NoVerify**: `verify_chain = false` (unverified first endpoint; selection
  identical to Full; own-gating row expected to false-answer on ambiguous).

Matched controls (budget and item matched to each query; corpus order/ids as
built):
- **C-SelectorDirect**: context_selector::select on full corpus with original
  query and raw record embeddings (same selector weights as Full).
- **C-TopK** / **C-Random**: context_selector::select_control TopK / Random.
- **C-Recency**: records newest timestamp first until budget/item cap.
- **C-HeadTrunc**: corpus-order records until budget/item cap.
- **C-Uniform**: static uniform strata across corpus order.
- **C-NoMemory**: empty selection.
- **C-Full**: all non-quarantined records (ceiling, not budget matched).

Grading: shared independent reader `verify_chain(records, selected_ids, seed,
hops)` parses FACT triples from selected record text only and enumerates
simple paths of exactly `hops` edges from seed. OK+unique answer == truth =>
Success; not unique => Abstain; unique answer != truth => FalseAnswer
(for R3/R4 truth is empty, so any unique answer is a FalseAnswer). Each arm is
run twice; determinism requires identical ids/tokens/evals/answer digest.
For M-MHR arms also record own-gating status (`route.ok/answer/status`) vs
truth to measure chain-verifier gating (Full vs V-NoVerify).

## 4. Metrics, statistics, frozen hypotheses / kill lines

Per query x arm: outcome, selected ids digest, selected count, tokens, bytes,
record evals, budget_ok, deterministic, status code. Per family x arm:
n, success/abstain/false counts and rates with 95% Wilson CIs, mean tokens,
bytes, evals, selected, budget_ok_all, deterministic_all. Per-query rows kept
in payload; per-family CIs and paired comparisons reported.

Primary hypotheses (CONFIRM only, alpha 0.05, exact two-sided McNemar with Holm
correction over primary control set {SelectorDirect, TopK, Random, Recency,
HeadTrunc, Uniform, NoMemory}):
- **H1** (answerable combined R1+R2+R5+R6): M-MHR-Full success rate -
  best budget-matched control success rate >= +15 pp AND McNemar p<0.05 after
  Holm AND Full > C-NoMemory. Also report per-family.
- **H2** (R5 stale): M-MHR-Full success rate - V-NoStale >= +15 pp (paired
  exact McNemar reported; stale-handling mechanism attribution) AND Full
  false-answer rate <= 0.10.
- **H3** (R3+R4 abstain): M-MHR-Full abstain rate >= 0.90 and false-answer
  rate <= 0.05; V-NoVerify own-gating false-answer rate >= Full own-gating
  false-answer rate (verifier ablation; report raw counts).
- **H4** (ceiling / honest negatives): C-Full is the ceiling (not budget
  matched); Full is not required to beat it. If H1 fails, or Full does not
  beat the best budget-matched control, record an honest negative and do not
  request wiring. Ablations (NoStructure, NoChainConnectivity, NoFocus) are
  reported honestly as deltas vs Full on answerable combined (descriptive;
  n per family fixed).
- Parity band: |delta| < 5 pp. Token budgets: any budgeted arm token >
  budget is a real violation reported; all reported CIs are exact/Wilson as
  labeled; latency informational only (loaded host).

## 5. Bounded live-model evaluation (separate, exploratory)

Model: local `LFM2.5-1.2B-Instruct-Q8_0.gguf` (sha256
c40c8a9239dbc2d8874c5508110b9b1f3d325376eecffdba7bce2dcb49a0207c), CPU only
(no GPU), greedy/temp 0, fixed seed, max 32 new tokens, ctx 2048, <= 12 fixed
CONFIRM queries (first 2 per family, deterministic), run under exclusive model
process coordination (`flock /tmp/opencode/gpu_rx6600.lock`, no other model
process). Prompt arms at fixed bounded tokens:
- **L-Plain**: corpus-order context truncated to 1800 tokens + question.
- **L-Trunc**: corpus-order head truncated to the router's retrieved token
  budget for that query + question.
- **L-Retrieved**: M-MHR-Full selected records within the same budget + question.
- **L-Gated**: L-Retrieved prompt with strict "answer NODATA if evidence is
  insufficient" instruction; final answer additionally overridden to NODATA
  when the router chain verifier is not unique.
Score exact normalized answer match to truth (R3/R4 correct if NODATA-like);
report per-query generated text, prefill/gen tokens/tokens/s, wall ms, exact
match. n=12 exploratory only (no significance/green claim). If the local
model/binary cannot run under one-process/lock/time budget, record typed
`NODATA:live-model-infeasible` with the exact reason; no fabricated result.

## 6. Deliverables / wiring

New owned R&D files under `cyber-llama/tools/p2mr1-memory-router-real-corpus/`
(`build_real_corpus.py`, driver, live-eval runner, this prereg), new unit test
`cyber-llama/tests/cyber/test_memory_chain_router_real_corpus.cpp`, new
verifier/seal scripts under `cyber-harness/scripts/verify/`, sealed receipt
`cyber-harness/reports/receipts/nextgen_p2_memory_router_real_corpus_closure.json`
with payload_sha256 canonicalization + tamper check + before/after + file
hashes + limits/NODATA + registration/wiring needs. No Make/CMake, plans,
docs, provenance or existing sealed-receipt edits; no commits; private builds
only under `/tmp/opencode/w13_nextgen_p2mr1`.
