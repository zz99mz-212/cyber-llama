// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module program_synthesis; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic bounded symbolic program synthesis prototype
// (clean-room, R176).
//
// Standalone, model-agnostic C++17 prototype that synthesizes small typed
// functional programs over a tiny DSL (integers, strings, integer sequences)
// from input/output examples, then verifies the candidate on held-out examples.
//
// Properties enforced by this module:
//   * typed AST/value domain (int, str, bool, seq<int>) with guarded total
//     semantics (division by zero, overflow, index and length caps are typed
//     evaluation errors, never UB);
//   * size-ordered enumerative search with a typed grammar, per-node budgets,
//     depth caps and observational-equivalence pruning on a fixed finite probe
//     set (a documented heuristic: it can lose recall, it never adds soundness);
//   * train examples drive search, held-out examples verify it; a candidate
//     that matches train but fails held-out is reported as RED:holdout-fail with
//     a refutation witness (program, input, expected, actual);
//   * a synthesis certificate that covers the FINITE example domain only. It is
//     never a proof over the infinite input domain (`infinite_domain_proven`
//     is always false and the claim token says so);
//   * deterministic tie-break (canonical enumeration order) and a report when
//     more than one behaviour fits the finite domain (NODATA:ambiguous);
//   * matched random-search control over the same examples and limits, driven
//     by a deterministic splitmix64 PRNG (no wall clock, no OS randomness);
//   * typed NODATA/RED for empty, invalid, insufficient examples, ambiguity,
//     exhausted budget, depth/size limits, held-out failure and tampering;
//   * canonical JSON certificate with a self-contained SHA-256 receipt as the
//     last field, plus an integrity-only JSON verifier.
//
// There is NO filesystem, network, llama/ggml header, GPU or external library
// dependency, and no randomness outside the explicitly seeded control. All
// arithmetic is classical scalar CPU logic: no quantum, plasma or
// physical-spacetime claim is made. Test fixtures in the accompanying unit test
// are SYNTHETIC.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace program_synthesis {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr std::string_view kSchemaId =
    "cyber-llama-program-synthesis/1";
inline constexpr std::string_view kClaim = "finite-example-domain-only";

// "classical-cpu-deterministic" (explicitly contains no quantum claim).
const char * execution_class() noexcept;
// Audit note stating the synthetic/prototype scope and classical-only claim.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Typed value domain
// ---------------------------------------------------------------------------

enum class Type : int32_t {
    Int = 0,
    Str = 1,
    Bool = 2,
    SeqInt = 3,
};

const char * type_name(Type type) noexcept;

struct Value {
    Type type = Type::Int;
    int64_t int_value = 0;
    bool bool_value = false;
    std::string str_value;
    std::vector<int64_t> seq_value;
};

Value make_int(int64_t value);
Value make_bool(bool value);
Value make_str(std::string value);
Value make_seq_int(std::vector<int64_t> value);

bool operator==(const Value & a, const Value & b) noexcept;
bool operator!=(const Value & a, const Value & b) noexcept;

// Canonical compact JSON object for the value: {"t":...,"v":...}.
std::string value_json(const Value & value);

struct Example {
    Value input;
    Value expected;
};

// ---------------------------------------------------------------------------
// Limits and options
// ---------------------------------------------------------------------------

struct Limits {
    size_t max_examples = 16u;
    size_t max_value_seq = 64u;
    size_t max_value_str = 256u;
    uint32_t max_program_nodes = 6u;
    uint32_t max_depth = 5u;
    uint32_t max_lambda_nodes = 3u;
    size_t max_bucket_entries = 128u;
    uint64_t max_generated = 30000u;
    uint64_t max_eval_steps = 200000u;
    size_t max_json_bytes = 1u << 16;
};

enum class SearchMode : int32_t {
    Enumerative = 0,
    RandomUniform = 1,
};

const char * search_mode_name(SearchMode mode) noexcept;

struct Options {
    Limits limits;
    SearchMode mode = SearchMode::Enumerative;
    uint64_t random_seed = 0x9e3779b97f4a7c15ull;
    uint64_t random_trials = 512u;
    size_t min_train_examples = 2u;
    size_t min_heldout_examples = 1u;
};

// ---------------------------------------------------------------------------
// Status / typed tokens
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    NoDataEmpty = -1,
    NoDataInvalid = -2,
    NoDataInsufficientExamples = -3,
    NoDataAmbiguous = -4,
    NoDataBudget = -5,
    NoDataNoSolution = -6,
    NoDataLimit = -7,
    RedHoldoutFail = -10,
    RedTamper = -11,
    RedEval = -12,
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "NODATA:<reason>" or "RED:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

// ---------------------------------------------------------------------------
// Search accounting and certificate
// ---------------------------------------------------------------------------

struct SearchStats {
    uint64_t generated = 0u;          // expressions constructed
    uint64_t pruned_equivalent = 0u;  // dropped by probe equivalence
    uint64_t evaluated = 0u;         // complete programs checked
    uint64_t eval_steps = 0u;         // evaluation steps consumed
    uint64_t random_trials = 0u;      // random control only
    bool truncated = false;          // a cap was hit during enumeration
    bool depth_limit_hit = false;     // a candidate was rejected by depth
};

struct Witness {
    std::string program_text;
    Value input;
    Value expected;
    Value actual;
    std::string reason; // "mismatch" or "eval:<reason>"
};

struct Certificate {
    uint32_t schema_version = kSchemaVersion;
    Status status = Status::NoDataEmpty;
    std::string reason = "empty";
    std::string claim = "finite-example-domain-only";
    bool infinite_domain_proven = false;
    std::string execution_class = "classical-cpu-deterministic";
    SearchMode mode = SearchMode::Enumerative;
    bool types_known = false;
    Type input_type = Type::Int;
    Type output_type = Type::Int;
    size_t train_examples = 0u;
    size_t heldout_examples = 0u;
    std::string domain_sha256;
    Limits limits;
    SearchStats stats;
    bool found = false;
    std::string program_text;
    uint32_t program_size = 0u;
    uint32_t program_depth = 0u;
    std::string program_sha256;
    size_t equivalent_programs = 0u;
    size_t verified_train = 0u;
    size_t verified_heldout = 0u;
    std::vector<Witness> refutations;
    std::string receipt_sha256;
};

struct Problem {
    std::vector<Example> train;
    std::vector<Example> heldout;
    Options options;
};

// Deterministic bounded synthesis. The returned certificate is always sealed.
Certificate synthesize(const Problem & problem);
Certificate synthesize(const std::vector<Example> & train,
                        const std::vector<Example> & heldout,
                        const Options & options = {});

// Matched control: same examples and limits, different search order. The random
// control is deterministic for a fixed seed and never claims a program that
// failed held-out verification.
Certificate run_control(const Problem & problem, SearchMode mode,
                        uint64_t seed = 0x9e3779b97f4a7c15ull);

// ---------------------------------------------------------------------------
// Canonical JSON / SHA-256 receipt
// ---------------------------------------------------------------------------

// Canonical JSON of the certificate without receipt_sha256 (fixed field order).
std::string certificate_preimage(const Certificate & certificate);
// Canonical JSON including the receipt as the last field. If the stored
// receipt is empty it is derived; a stale receipt is emitted unchanged so the
// verifier can detect it.
std::string certificate_json(const Certificate & certificate);
// Computes and stores the receipt; returns it.
std::string seal_certificate(Certificate & certificate);
// Integrity-only check of canonical JSON: recomputes the receipt over the
// canonical preimage. It does not re-validate the semantics of the fields.
// Returns Ok, RedTamper or NoDataInvalid.
Status verify_certificate_json(std::string_view json,
                               std::string * reason = nullptr);
Status verify_certificate(const Certificate & certificate,
                          std::string * reason = nullptr);

// Self-contained FIPS 180-4 SHA-256, lowercase hex.
std::string sha256_hex(std::string_view data);

} // namespace program_synthesis
} // namespace cyber_llama
