// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module query_planner; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Clean-room deterministic hierarchical query/task planner prototype (R177).
// Classical CPU scalar logic only; no quantum algorithm or speedup claim.
// See include/cyber_llama/query_planner.hpp for the contract.

#include "cyber_llama/query_planner.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace query_planner {

// ---------------------------------------------------------------------------
// Public scope helpers
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "clean-room synthetic query/task planner prototype; classical CPU "
           "only; token/latency/cost figures are caller-supplied hints and "
           "deterministic estimates, not wall-clock measurements; no quantum "
           "or physical-spacetime claim";
}

// ---------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok:
        return "Ok";
    case Status::RedCycle:
        return "Cycle";
    case Status::RedBudgetExceeded:
        return "BudgetExceeded";
    case Status::RedTamper:
        return "Tamper";
    case Status::RedCancelled:
        return "Cancelled";
    case Status::RedStepFailed:
        return "StepFailed";
    case Status::RedDependencyOrder:
        return "DependencyOrder";
    case Status::RedVerificationFailed:
        return "VerificationFailed";
    case Status::NoDataEmptyQuery:
        return "EmptyQuery";
    case Status::NoDataEmptyGoals:
        return "EmptyGoals";
    case Status::NoDataAmbiguousQuery:
        return "AmbiguousQuery";
    case Status::NoDataMissingCapability:
        return "MissingCapability";
    case Status::NoDataMissingTool:
        return "MissingTool";
    case Status::NoDataMissingEvidence:
        return "MissingEvidence";
    case Status::NoDataUnknownAnchor:
        return "UnknownAnchor";
    case Status::NoDataUnknownDependency:
        return "UnknownDependency";
    case Status::NoDataUnknownStep:
        return "UnknownStep";
    case Status::NoDataInvalidGoal:
        return "InvalidGoal";
    case Status::NoDataInvalidConfig:
        return "InvalidConfig";
    case Status::NoDataLimit:
        return "Limit";
    }
    return "UnknownStatus";
}

const char * status_token(Status status) noexcept {
    switch (status) {
    case Status::Ok:
        return "OK";
    case Status::RedCycle:
        return "RED:cycle";
    case Status::RedBudgetExceeded:
        return "RED:budget-exceeded";
    case Status::RedTamper:
        return "RED:tamper";
    case Status::RedCancelled:
        return "RED:cancelled";
    case Status::RedStepFailed:
        return "RED:step-failed";
    case Status::RedDependencyOrder:
        return "RED:dependency-order";
    case Status::RedVerificationFailed:
        return "RED:verification-failed";
    case Status::NoDataEmptyQuery:
        return "NODATA:empty-query";
    case Status::NoDataEmptyGoals:
        return "NODATA:empty-goals";
    case Status::NoDataAmbiguousQuery:
        return "NODATA:ambiguous-query";
    case Status::NoDataMissingCapability:
        return "NODATA:missing-capability";
    case Status::NoDataMissingTool:
        return "NODATA:missing-tool";
    case Status::NoDataMissingEvidence:
        return "NODATA:missing-evidence";
    case Status::NoDataUnknownAnchor:
        return "NODATA:unknown-anchor";
    case Status::NoDataUnknownDependency:
        return "NODATA:unknown-dependency";
    case Status::NoDataUnknownStep:
        return "NODATA:unknown-step";
    case Status::NoDataInvalidGoal:
        return "NODATA:invalid-goal";
    case Status::NoDataInvalidConfig:
        return "NODATA:invalid-config";
    case Status::NoDataLimit:
        return "NODATA:limit";
    }
    return "NODATA:invalid-config";
}

bool status_is_ok(Status status) noexcept { return status == Status::Ok; }

bool status_is_nodata(Status status) noexcept {
    switch (status) {
    case Status::NoDataEmptyQuery:
    case Status::NoDataEmptyGoals:
    case Status::NoDataAmbiguousQuery:
    case Status::NoDataMissingCapability:
    case Status::NoDataMissingTool:
    case Status::NoDataMissingEvidence:
    case Status::NoDataUnknownAnchor:
    case Status::NoDataUnknownDependency:
    case Status::NoDataUnknownStep:
    case Status::NoDataInvalidGoal:
    case Status::NoDataInvalidConfig:
    case Status::NoDataLimit:
        return true;
    default:
        return false;
    }
}

bool status_is_red(Status status) noexcept {
    switch (status) {
    case Status::RedCycle:
    case Status::RedBudgetExceeded:
    case Status::RedTamper:
    case Status::RedCancelled:
    case Status::RedStepFailed:
    case Status::RedDependencyOrder:
    case Status::RedVerificationFailed:
        return true;
    default:
        return false;
    }
}

const char * subgoal_kind_name(SubgoalKind kind) noexcept {
    switch (kind) {
    case SubgoalKind::Retrieve:
        return "retrieve";
    case SubgoalKind::Compute:
        return "compute";
    case SubgoalKind::ToolCall:
        return "tool_call";
    case SubgoalKind::Verify:
        return "verify";
    case SubgoalKind::Synthesize:
        return "synthesize";
    case SubgoalKind::Subplan:
        return "subplan";
    }
    return "unknown";
}

const char * verifier_kind_name(VerifierKind kind) noexcept {
    switch (kind) {
    case VerifierKind::None:
        return "none";
    case VerifierKind::ToolSucceeded:
        return "tool_succeeded";
    case VerifierKind::EvidencePresent:
        return "evidence_present";
    case VerifierKind::OutputNonEmpty:
        return "output_nonempty";
    case VerifierKind::Predicate:
        return "predicate";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), self-contained
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

uint32_t rotr32(uint32_t value, uint32_t shift) noexcept {
    return (value >> shift) | (value << (32u - shift));
}

void sha256_compress(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (uint32_t i = 0u; i < 16u; ++i) {
        const size_t base = static_cast<size_t>(i) * 4u;
        w[i] = (static_cast<uint32_t>(block[base]) << 24u) |
               (static_cast<uint32_t>(block[base + 1u]) << 16u) |
               (static_cast<uint32_t>(block[base + 2u]) << 8u) |
               static_cast<uint32_t>(block[base + 3u]);
    }
    for (uint32_t i = 16u; i < 64u; ++i) {
        const uint32_t s0 = rotr32(w[i - 15u], 7u) ^
                            rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2u], 17u) ^
                            rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];
    uint32_t e = state[4];
    uint32_t f = state[5];
    uint32_t g = state[6];
    uint32_t h = state[7];
    for (uint32_t i = 0u; i < 64u; ++i) {
        const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + s1 + ch + kSha256K[i] + w[i];
        const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

std::string sha256_hex_impl(std::string_view data) {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t block[64];
    size_t offset = 0u;
    while (data.size() - offset >= 64u) {
        for (size_t i = 0u; i < 64u; ++i) {
            block[i] = static_cast<uint8_t>(data[offset + i]);
        }
        sha256_compress(state, block);
        offset += 64u;
    }
    const size_t remaining = data.size() - offset;
    for (size_t i = 0u; i < remaining; ++i) {
        block[i] = static_cast<uint8_t>(data[offset + i]);
    }
    block[remaining] = 0x80u;
    size_t total = remaining + 1u;
    if (total > 56u) {
        for (size_t i = total; i < 64u; ++i) block[i] = 0u;
        sha256_compress(state, block);
        total = 0u;
    }
    for (size_t i = total; i < 56u; ++i) block[i] = 0u;
    const uint64_t bit_length = static_cast<uint64_t>(data.size()) * 8u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        block[56u + i] =
                static_cast<uint8_t>((bit_length >> (56u - 8u * i)) & 0xffu);
    }
    sha256_compress(state, block);

    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (size_t i = 0u; i < 8u; ++i) {
        for (size_t j = 0u; j < 4u; ++j) {
            const uint8_t byte =
                    static_cast<uint8_t>((state[i] >> (24u - 8u * j)) & 0xffu);
            out[(i * 4u + j) * 2u] = kHex[byte >> 4u];
            out[(i * 4u + j) * 2u + 1u] = kHex[byte & 0x0fu];
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Validation / canonicalization helpers
// ---------------------------------------------------------------------------

bool is_valid_id(std::string_view value) noexcept {
    if (value.empty() || value.size() > kMaxIdBytes) return false;
    for (const char raw : value) {
        const char c = raw;
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-' ||
                        c == '.' || c == ':' || c == '/';
        if (!ok) return false;
    }
    return true;
}

bool is_safe_text(std::string_view value, size_t max_bytes) noexcept {
    if (value.size() > max_bytes) return false;
    for (const char raw : value) {
        const unsigned char c = static_cast<unsigned char>(raw);
        if (c < 0x20u || c == 0x7fu) return false;
    }
    return true;
}

bool is_blank(std::string_view value) noexcept {
    for (const char c : value) {
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') return false;
    }
    return true;
}

bool is_valid_subgoal_kind(SubgoalKind kind) noexcept {
    const int32_t value = static_cast<int32_t>(kind);
    return value >= static_cast<int32_t>(SubgoalKind::Retrieve) &&
           value <= static_cast<int32_t>(SubgoalKind::Subplan);
}

bool is_valid_verifier_kind(VerifierKind kind) noexcept {
    const int32_t value = static_cast<int32_t>(kind);
    return value >= static_cast<int32_t>(VerifierKind::None) &&
           value <= static_cast<int32_t>(VerifierKind::Predicate);
}

bool is_digit_hex(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

bool is_digest(std::string_view value) noexcept {
    if (value.size() != 64u) return false;
    for (const char c : value) {
        if (!is_digit_hex(c)) return false;
    }
    return true;
}

uint64_t sat_add_u64(uint64_t lhs, uint64_t rhs) noexcept {
    if (rhs > std::numeric_limits<uint64_t>::max() - lhs) {
        return std::numeric_limits<uint64_t>::max();
    }
    return lhs + rhs;
}

uint32_t sat_inc_u32(uint32_t value) noexcept {
    return value == std::numeric_limits<uint32_t>::max() ? value : value + 1u;
}

std::string normalized_condition_text(const VerifierSpec & verifier) {
    if (!verifier.condition.empty()) return verifier.condition;
    switch (verifier.kind) {
    case VerifierKind::ToolSucceeded:
        return "tool-ok";
    case VerifierKind::EvidencePresent:
        return "evidence-present";
    case VerifierKind::OutputNonEmpty:
        return "output-nonempty";
    case VerifierKind::Predicate:
        return "predicate";
    case VerifierKind::None:
        return "";
    }
    return "";
}

void sort_unique(std::vector<std::string> & values) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
}

SubgoalSpec normalize_subgoal_copy(const SubgoalSpec & input) {
    SubgoalSpec out = input;
    sort_unique(out.depends_on);
    sort_unique(out.required_evidence);
    sort_unique(out.context_anchor_ids);
    out.verifier.condition = normalized_condition_text(out.verifier);
    if (out.verifier.kind == VerifierKind::EvidencePresent &&
        out.verifier.evidence_ids.empty()) {
        out.verifier.evidence_ids = out.required_evidence;
    }
    sort_unique(out.verifier.evidence_ids);
    if (out.verifier.kind == VerifierKind::EvidencePresent) {
        sort_unique(out.verifier.evidence_ids);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Small ordered lookup helpers
// ---------------------------------------------------------------------------

const ToolSpec * find_tool(const QueryRequest & request, std::string_view id) {
    for (const ToolSpec & tool : request.tools) {
        if (tool.id == id) return &tool;
    }
    return nullptr;
}

const EvidenceSpec * find_evidence(const QueryRequest & request,
                                   std::string_view id) {
    for (const EvidenceSpec & evidence : request.evidence) {
        if (evidence.id == id) return &evidence;
    }
    return nullptr;
}

const ContextAnchor * find_anchor(const QueryRequest & request,
                                  std::string_view id) {
    for (const ContextAnchor & anchor : request.anchors) {
        if (anchor.id == id) return &anchor;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Request validation
// ---------------------------------------------------------------------------

struct ValidationResult {
    Status status = Status::Ok;
    std::string detail;
};

ValidationResult invalid(Status status, std::string detail) {
    return ValidationResult{status, std::move(detail)};
}

ValidationResult validate_verifier(const VerifierSpec & verifier,
                                   const SubgoalSpec & goal) {
    if (!is_valid_verifier_kind(verifier.kind)) {
        return invalid(Status::NoDataInvalidGoal,
                       "verifier-kind:" + goal.id);
    }
    if (!is_safe_text(verifier.condition, kMaxTextBytes)) {
        return invalid(Status::NoDataInvalidGoal,
                       "verifier-condition:" + goal.id);
    }
    if (verifier.required) {
        if (verifier.kind == VerifierKind::None) {
            return invalid(Status::NoDataInvalidGoal,
                           "verifier-required-none:" + goal.id);
        }
        if (verifier.condition.empty()) {
            return invalid(Status::NoDataInvalidGoal,
                           "verifier-condition-empty:" + goal.id);
        }
    }
    for (const std::string & evidence_id : verifier.evidence_ids) {
        if (!is_valid_id(evidence_id)) {
            return invalid(Status::NoDataInvalidGoal,
                           "verifier-evidence-id:" + goal.id);
        }
    }
    if (verifier.required && verifier.kind == VerifierKind::EvidencePresent &&
        verifier.evidence_ids.empty() && goal.required_evidence.empty()) {
        return invalid(Status::NoDataInvalidGoal,
                       "verifier-evidence-empty:" + goal.id);
    }
    return {};
}

ValidationResult validate_request(const QueryRequest & request) {
    if (request.query.empty() || is_blank(request.query)) {
        return invalid(Status::NoDataEmptyQuery, "query-blank");
    }
    if (!is_safe_text(request.query, kMaxTextBytes)) {
        return invalid(Status::NoDataLimit, "query-bytes-or-control");
    }
    if (!is_valid_id(request.query_id)) {
        return invalid(Status::NoDataInvalidConfig, "query-id");
    }
    if (!is_safe_text(request.provenance, kMaxProvenanceBytes)) {
        return invalid(Status::NoDataInvalidConfig, "provenance");
    }
    if (request.linear_react_overhead_tokens_per_step > kHardMaxTokens) {
        return invalid(Status::NoDataLimit, "linear-overhead");
    }
    if (request.tools.size() > kHardMaxTools ||
        request.evidence.size() > kHardMaxEvidence ||
        request.anchors.size() > kHardMaxAnchors ||
        request.subgoals.size() > kHardMaxSubgoals) {
        return invalid(Status::NoDataLimit, "request-container-limit");
    }
    const Budget & budget = request.budget;
    if (budget.max_depth > kHardMaxBudget ||
        budget.max_nodes > kHardMaxBudget ||
        budget.max_steps > kHardMaxBudget ||
        budget.max_tools > kHardMaxBudget ||
        budget.max_tokens > kHardMaxTokens) {
        return invalid(Status::NoDataLimit, "budget-hard-limit");
    }
    if (request.subgoals.empty()) {
        return invalid(Status::NoDataEmptyGoals, "no-subgoals");
    }

    std::set<std::string> tool_ids;
    for (const ToolSpec & tool : request.tools) {
        if (!is_valid_id(tool.id)) {
            return invalid(Status::NoDataInvalidConfig, "tool-id");
        }
        if (!tool_ids.insert(tool.id).second) {
            return invalid(Status::NoDataAmbiguousQuery,
                           "duplicate-tool-id:" + tool.id);
        }
        if (!is_valid_id(tool.capability)) {
            return invalid(Status::NoDataInvalidConfig,
                           "tool-capability:" + tool.id);
        }
        if (!is_safe_text(tool.provenance, kMaxProvenanceBytes)) {
            return invalid(Status::NoDataInvalidConfig,
                           "tool-provenance:" + tool.id);
        }
        if (tool.token_cost > kHardMaxTokens ||
            tool.latency_units > kHardMaxTokens) {
            return invalid(Status::NoDataLimit, "tool-cost:" + tool.id);
        }
    }

    std::set<std::string> evidence_ids;
    for (const EvidenceSpec & evidence : request.evidence) {
        if (!is_valid_id(evidence.id)) {
            return invalid(Status::NoDataInvalidConfig, "evidence-id");
        }
        if (!evidence_ids.insert(evidence.id).second) {
            return invalid(Status::NoDataAmbiguousQuery,
                           "duplicate-evidence-id:" + evidence.id);
        }
        if (!is_valid_id(evidence.kind)) {
            return invalid(Status::NoDataInvalidConfig,
                           "evidence-kind:" + evidence.id);
        }
        if (!evidence.anchor_id.empty() && !is_valid_id(evidence.anchor_id)) {
            return invalid(Status::NoDataInvalidConfig,
                           "evidence-anchor-id:" + evidence.id);
        }
        if (!is_safe_text(evidence.provenance, kMaxProvenanceBytes)) {
            return invalid(Status::NoDataInvalidConfig,
                           "evidence-provenance:" + evidence.id);
        }
    }

    std::set<std::string> anchor_ids;
    for (const ContextAnchor & anchor : request.anchors) {
        if (!is_valid_id(anchor.id)) {
            return invalid(Status::NoDataInvalidConfig, "anchor-id");
        }
        if (!anchor_ids.insert(anchor.id).second) {
            return invalid(Status::NoDataAmbiguousQuery,
                           "duplicate-anchor-id:" + anchor.id);
        }
        if (!is_valid_id(anchor.source)) {
            return invalid(Status::NoDataInvalidConfig,
                           "anchor-source:" + anchor.id);
        }
        if (!anchor.digest.empty() && !is_digest(anchor.digest)) {
            return invalid(Status::NoDataInvalidConfig,
                           "anchor-digest:" + anchor.id);
        }
        if (!is_safe_text(anchor.provenance, kMaxProvenanceBytes)) {
            return invalid(Status::NoDataInvalidConfig,
                           "anchor-provenance:" + anchor.id);
        }
    }
    for (const EvidenceSpec & evidence : request.evidence) {
        if (!evidence.anchor_id.empty() &&
            anchor_ids.find(evidence.anchor_id) == anchor_ids.end()) {
            return invalid(Status::NoDataUnknownAnchor,
                           "evidence-anchor-missing:" + evidence.id);
        }
    }

    std::set<std::string> subgoal_ids;
    for (const SubgoalSpec & raw_goal : request.subgoals) {
        if (!is_valid_id(raw_goal.id)) {
            return invalid(Status::NoDataInvalidGoal, "subgoal-id");
        }
        if (!subgoal_ids.insert(raw_goal.id).second) {
            return invalid(Status::NoDataAmbiguousQuery,
                           "duplicate-subgoal-id:" + raw_goal.id);
        }
    }

    for (const SubgoalSpec & raw_goal : request.subgoals) {
        const SubgoalSpec goal = normalize_subgoal_copy(raw_goal);
        if (!is_safe_text(goal.description, kMaxTextBytes) ||
            goal.description.empty()) {
            return invalid(Status::NoDataInvalidGoal,
                           "description:" + goal.id);
        }
        if (!is_valid_subgoal_kind(goal.kind)) {
            return invalid(Status::NoDataInvalidGoal, "kind:" + goal.id);
        }
        if (!goal.required_capability.empty() &&
            !is_valid_id(goal.required_capability)) {
            return invalid(Status::NoDataInvalidGoal,
                           "capability:" + goal.id);
        }
        if (!goal.required_tool.empty() && !is_valid_id(goal.required_tool)) {
            return invalid(Status::NoDataInvalidGoal, "tool:" + goal.id);
        }
        if (goal.estimated_tokens > kHardMaxTokens) {
            return invalid(Status::NoDataLimit, "tokens:" + goal.id);
        }
        if (!is_safe_text(goal.provenance, kMaxProvenanceBytes)) {
            return invalid(Status::NoDataInvalidGoal,
                           "goal-provenance:" + goal.id);
        }
        for (const std::string & dep : goal.depends_on) {
            if (!is_valid_id(dep) || subgoal_ids.find(dep) == subgoal_ids.end()) {
                return invalid(Status::NoDataUnknownDependency,
                               "dep:" + goal.id + "->" + dep);
            }
        }
        for (const std::string & evidence_id : goal.required_evidence) {
            const EvidenceSpec * evidence = find_evidence(request, evidence_id);
            if (evidence == nullptr || !evidence->available) {
                return invalid(Status::NoDataMissingEvidence,
                               "evidence=" + evidence_id + ":goal=" + goal.id);
            }
        }
        for (const std::string & anchor_id : goal.context_anchor_ids) {
            if (anchor_ids.find(anchor_id) == anchor_ids.end()) {
                return invalid(Status::NoDataUnknownAnchor,
                               "anchor=" + anchor_id + ":goal=" + goal.id);
            }
        }
        const ValidationResult verifier_check = validate_verifier(goal.verifier, goal);
        if (verifier_check.status != Status::Ok) return verifier_check;

        if (!goal.required_tool.empty()) {
            const ToolSpec * tool = find_tool(request, goal.required_tool);
            if (tool == nullptr || !tool->available) {
                return invalid(Status::NoDataMissingTool,
                               "tool=" + goal.required_tool + ":goal=" + goal.id);
            }
            if (!goal.required_capability.empty() &&
                tool->capability != goal.required_capability) {
                return invalid(Status::NoDataAmbiguousQuery,
                               "tool-capability-conflict:" + goal.id);
            }
        } else if (!goal.required_capability.empty()) {
            bool found = false;
            for (const ToolSpec & tool : request.tools) {
                if (tool.available && tool.capability == goal.required_capability) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                return invalid(Status::NoDataMissingCapability,
                               "capability=" + goal.required_capability +
                                       ":goal=" + goal.id);
            }
        } else if (goal.kind == SubgoalKind::ToolCall) {
            return invalid(Status::NoDataMissingCapability,
                           "toolcall-without-capability:" + goal.id);
        }
    }

    if (request.require_single_root) {
        uint32_t roots = 0u;
        for (const SubgoalSpec & goal : request.subgoals) {
            if (goal.depends_on.empty()) ++roots;
        }
        if (roots != 1u) {
            return invalid(Status::NoDataAmbiguousQuery,
                           "root-count=" + std::to_string(roots));
        }
    }
    return {};
}

// ---------------------------------------------------------------------------
// Tool selection
// ---------------------------------------------------------------------------

using ExclusionMap = std::map<std::string, std::vector<std::string>>;

bool tool_excluded(const ExclusionMap & exclusions, std::string_view step_id,
                   std::string_view tool_id) {
    const auto it = exclusions.find(std::string(step_id));
    if (it == exclusions.end()) return false;
    return std::find(it->second.begin(), it->second.end(), tool_id) !=
           it->second.end();
}

bool tool_rank_less(const ToolSpec & lhs, const ToolSpec & rhs) noexcept {
    if (lhs.priority != rhs.priority) return lhs.priority < rhs.priority;
    if (lhs.token_cost != rhs.token_cost) return lhs.token_cost < rhs.token_cost;
    if (lhs.latency_units != rhs.latency_units) {
        return lhs.latency_units < rhs.latency_units;
    }
    return lhs.id < rhs.id;
}

struct ToolSelection {
    const ToolSpec * tool = nullptr;
    Status status = Status::Ok;
    std::string detail;
};

ToolSelection select_tool(const QueryRequest & request, const SubgoalSpec & goal,
                          const ExclusionMap & exclusions) {
    if (!goal.required_tool.empty()) {
        const ToolSpec * explicit_tool = find_tool(request, goal.required_tool);
        if (explicit_tool == nullptr || !explicit_tool->available ||
            tool_excluded(exclusions, goal.id, explicit_tool->id)) {
            return ToolSelection{nullptr, Status::NoDataMissingTool,
                                 "tool=" + goal.required_tool + ":goal=" + goal.id};
        }
        return ToolSelection{explicit_tool, Status::Ok, {}};
    }
    if (goal.required_capability.empty()) {
        return ToolSelection{nullptr, Status::Ok, {}};
    }
    const ToolSpec * best = nullptr;
    for (const ToolSpec & tool : request.tools) {
        if (!tool.available) continue;
        if (tool.capability != goal.required_capability) continue;
        if (tool_excluded(exclusions, goal.id, tool.id)) continue;
        if (best == nullptr || tool_rank_less(tool, *best)) best = &tool;
    }
    if (best == nullptr) {
        return ToolSelection{nullptr, Status::NoDataMissingCapability,
                             "capability=" + goal.required_capability +
                                     ":goal=" + goal.id};
    }
    return ToolSelection{best, Status::Ok, {}};
}

// ---------------------------------------------------------------------------
// Canonical JSON helpers
// ---------------------------------------------------------------------------

void append_json_string(std::string & out, std::string_view value) {
    out.push_back('"');
    for (const char raw : value) {
        const unsigned char byte = static_cast<unsigned char>(raw);
        switch (byte) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (byte < 0x20u) {
                char buffer[8];
                std::snprintf(buffer, sizeof buffer, "\\u%04x",
                              static_cast<unsigned int>(byte));
                out += buffer;
            } else {
                out.push_back(raw);
            }
            break;
        }
    }
    out.push_back('"');
}

void append_u64(std::string & out, uint64_t value) {
    out += std::to_string(value);
}

void append_u32(std::string & out, uint32_t value) {
    out += std::to_string(value);
}

void append_bool(std::string & out, bool value) { out += value ? "true" : "false"; }

void append_string_array(std::string & out,
                         const std::vector<std::string> & values) {
    out.push_back('[');
    for (size_t i = 0u; i < values.size(); ++i) {
        if (i != 0u) out.push_back(',');
        append_json_string(out, values[i]);
    }
    out.push_back(']');
}

void append_verifier_json(std::string & out, const VerifierSpec & verifier) {
    out += "{\"kind\":";
    append_u32(out, static_cast<uint32_t>(verifier.kind));
    out += ",\"kind_name\":";
    append_json_string(out, verifier_kind_name(verifier.kind));
    out += ",\"condition\":";
    append_json_string(out, verifier.condition);
    out += ",\"evidence_ids\":";
    append_string_array(out, verifier.evidence_ids);
    out += ",\"required\":";
    append_bool(out, verifier.required);
    out.push_back('}');
}

void append_tool_json(std::string & out, const ToolSpec & tool) {
    out += "{\"id\":";
    append_json_string(out, tool.id);
    out += ",\"capability\":";
    append_json_string(out, tool.capability);
    out += ",\"available\":";
    append_bool(out, tool.available);
    out += ",\"token_cost\":";
    append_u64(out, tool.token_cost);
    out += ",\"latency_units\":";
    append_u64(out, tool.latency_units);
    out += ",\"priority\":";
    append_u32(out, tool.priority);
    out += ",\"provenance\":";
    append_json_string(out, tool.provenance);
    out.push_back('}');
}

void append_evidence_json(std::string & out, const EvidenceSpec & evidence) {
    out += "{\"id\":";
    append_json_string(out, evidence.id);
    out += ",\"kind\":";
    append_json_string(out, evidence.kind);
    out += ",\"available\":";
    append_bool(out, evidence.available);
    out += ",\"anchor_id\":";
    append_json_string(out, evidence.anchor_id);
    out += ",\"provenance\":";
    append_json_string(out, evidence.provenance);
    out.push_back('}');
}

void append_anchor_json(std::string & out, const ContextAnchor & anchor) {
    out += "{\"id\":";
    append_json_string(out, anchor.id);
    out += ",\"source\":";
    append_json_string(out, anchor.source);
    out += ",\"digest\":";
    append_json_string(out, anchor.digest);
    out += ",\"provenance\":";
    append_json_string(out, anchor.provenance);
    out.push_back('}');
}

void append_subgoal_json(std::string & out, const SubgoalSpec & goal) {
    out += "{\"id\":";
    append_json_string(out, goal.id);
    out += ",\"description\":";
    append_json_string(out, goal.description);
    out += ",\"kind\":";
    append_u32(out, static_cast<uint32_t>(goal.kind));
    out += ",\"kind_name\":";
    append_json_string(out, subgoal_kind_name(goal.kind));
    out += ",\"depends_on\":";
    append_string_array(out, goal.depends_on);
    out += ",\"required_capability\":";
    append_json_string(out, goal.required_capability);
    out += ",\"required_tool\":";
    append_json_string(out, goal.required_tool);
    out += ",\"required_evidence\":";
    append_string_array(out, goal.required_evidence);
    out += ",\"verifier\":";
    append_verifier_json(out, goal.verifier);
    out += ",\"context_anchor_ids\":";
    append_string_array(out, goal.context_anchor_ids);
    out += ",\"tie_rank\":";
    append_u32(out, goal.tie_rank);
    out += ",\"estimated_tokens\":";
    append_u64(out, goal.estimated_tokens);
    out += ",\"provenance\":";
    append_json_string(out, goal.provenance);
    out.push_back('}');
}

void append_budget_json(std::string & out, const Budget & budget) {
    out += "{\"max_depth\":";
    append_u32(out, budget.max_depth);
    out += ",\"max_nodes\":";
    append_u32(out, budget.max_nodes);
    out += ",\"max_steps\":";
    append_u32(out, budget.max_steps);
    out += ",\"max_tokens\":";
    append_u64(out, budget.max_tokens);
    out += ",\"max_tools\":";
    append_u32(out, budget.max_tools);
    out.push_back('}');
}

void append_plan_step_json(std::string & out, const PlanStep & step) {
    out += "{\"order\":";
    append_u32(out, step.order);
    out += ",\"level\":";
    append_u32(out, step.level);
    out += ",\"id\":";
    append_json_string(out, step.id);
    out += ",\"description\":";
    append_json_string(out, step.description);
    out += ",\"kind\":";
    append_u32(out, static_cast<uint32_t>(step.kind));
    out += ",\"kind_name\":";
    append_json_string(out, subgoal_kind_name(step.kind));
    out += ",\"depends_on\":";
    append_string_array(out, step.depends_on);
    out += ",\"tool_id\":";
    append_json_string(out, step.tool_id);
    out += ",\"capability\":";
    append_json_string(out, step.capability);
    out += ",\"tool_calls\":";
    append_u32(out, step.tool_calls);
    out += ",\"required_evidence\":";
    append_string_array(out, step.required_evidence);
    out += ",\"verifier\":";
    append_verifier_json(out, step.verifier);
    out += ",\"context_anchor_ids\":";
    append_string_array(out, step.context_anchor_ids);
    out += ",\"tie_rank\":";
    append_u32(out, step.tie_rank);
    out += ",\"tokens\":";
    append_u64(out, step.tokens);
    out += ",\"latency_units\":";
    append_u64(out, step.latency_units);
    out += ",\"provenance\":";
    append_json_string(out, step.provenance);
    out.push_back('}');
}

} // namespace

// ---------------------------------------------------------------------------
// Public hashing helpers
// ---------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) { return sha256_hex_impl(data); }

bool is_hex_sha256(std::string_view value) noexcept { return is_digest(value); }

std::string canonical_input_json(const QueryRequest & request,
                                 std::string_view control) {
    std::vector<ToolSpec> tools = request.tools;
    std::sort(tools.begin(), tools.end(),
              [](const ToolSpec & lhs, const ToolSpec & rhs) {
                  return lhs.id < rhs.id;
              });
    std::vector<EvidenceSpec> evidence = request.evidence;
    std::sort(evidence.begin(), evidence.end(),
              [](const EvidenceSpec & lhs, const EvidenceSpec & rhs) {
                  return lhs.id < rhs.id;
              });
    std::vector<ContextAnchor> anchors = request.anchors;
    std::sort(anchors.begin(), anchors.end(),
              [](const ContextAnchor & lhs, const ContextAnchor & rhs) {
                  return lhs.id < rhs.id;
              });
    std::vector<SubgoalSpec> subgoals;
    subgoals.reserve(request.subgoals.size());
    for (const SubgoalSpec & goal : request.subgoals) {
        subgoals.push_back(normalize_subgoal_copy(goal));
    }
    std::sort(subgoals.begin(), subgoals.end(),
              [](const SubgoalSpec & lhs, const SubgoalSpec & rhs) {
                  return lhs.id < rhs.id;
              });

    std::string out;
    out += "{\"schema_version\":";
    append_u32(out, kSchemaVersion);
    out += ",\"schema_id\":";
    append_json_string(out, kSchemaId);
    out += ",\"control\":";
    append_json_string(out, control);
    out += ",\"query_id\":";
    append_json_string(out, request.query_id);
    out += ",\"query\":";
    append_json_string(out, request.query);
    out += ",\"provenance\":";
    append_json_string(out, request.provenance);
    out += ",\"require_single_root\":";
    append_bool(out, request.require_single_root);
    out += ",\"linear_react_overhead_tokens_per_step\":";
    append_u32(out, request.linear_react_overhead_tokens_per_step);
    out += ",\"budget\":";
    append_budget_json(out, request.budget);
    out += ",\"tools\":[";
    for (size_t i = 0u; i < tools.size(); ++i) {
        if (i != 0u) out.push_back(',');
        append_tool_json(out, tools[i]);
    }
    out += "],\"evidence\":[";
    for (size_t i = 0u; i < evidence.size(); ++i) {
        if (i != 0u) out.push_back(',');
        append_evidence_json(out, evidence[i]);
    }
    out += "],\"anchors\":[";
    for (size_t i = 0u; i < anchors.size(); ++i) {
        if (i != 0u) out.push_back(',');
        append_anchor_json(out, anchors[i]);
    }
    out += "],\"subgoals\":[";
    for (size_t i = 0u; i < subgoals.size(); ++i) {
        if (i != 0u) out.push_back(',');
        append_subgoal_json(out, subgoals[i]);
    }
    out += "]}";
    return out;
}

std::string compute_input_sha256(const QueryRequest & request,
                                 std::string_view control) {
    return sha256_hex(canonical_input_json(request, control));
}

std::string canonical_plan_json(const Plan & plan) {
    std::string out;
    out += "{\"schema_version\":";
    append_u32(out, plan.schema_version);
    out += ",\"schema_id\":";
    append_json_string(out, plan.schema_id);
    out += ",\"synthetic\":";
    append_bool(out, plan.synthetic);
    out += ",\"execution_class\":";
    append_json_string(out, plan.execution_class);
    out += ",\"control\":";
    append_json_string(out, plan.control);
    out += ",\"status\":";
    append_u32(out, static_cast<uint32_t>(plan.status));
    out += ",\"status_token\":";
    append_json_string(out, status_token(plan.status));
    out += ",\"reason\":";
    append_json_string(out, plan.reason);
    out += ",\"detail\":";
    append_json_string(out, plan.detail);
    out += ",\"feasible\":";
    append_bool(out, plan.feasible);
    out += ",\"query_id\":";
    append_json_string(out, plan.query_id);
    out += ",\"provenance\":";
    append_json_string(out, plan.provenance);
    out += ",\"revision\":";
    append_u32(out, plan.revision);
    out += ",\"replanned_from_sha256\":";
    append_json_string(out, plan.replanned_from_sha256);
    out += ",\"replanned_step_id\":";
    append_json_string(out, plan.replanned_step_id);
    out += ",\"excluded_tools\":[";
    for (size_t i = 0u; i < plan.excluded_tools.size(); ++i) {
        if (i != 0u) out.push_back(',');
        out += "{\"step_id\":";
        append_json_string(out, plan.excluded_tools[i].step_id);
        out += ",\"tool_id\":";
        append_json_string(out, plan.excluded_tools[i].tool_id);
        out.push_back('}');
    }
    out += "],\"node_count\":";
    append_u32(out, plan.node_count);
    out += ",\"step_count\":";
    append_u32(out, plan.step_count);
    out += ",\"edge_count\":";
    append_u32(out, plan.edge_count);
    out += ",\"depth\":";
    append_u32(out, plan.depth);
    out += ",\"wave_count\":";
    append_u32(out, plan.wave_count);
    out += ",\"parallel_width\":";
    append_u32(out, plan.parallel_width);
    out += ",\"estimated_tokens\":";
    append_u64(out, plan.estimated_tokens);
    out += ",\"estimated_tool_calls\":";
    append_u32(out, plan.estimated_tool_calls);
    out += ",\"estimated_latency_units\":";
    append_u64(out, plan.estimated_latency_units);
    out += ",\"sequential_latency_units\":";
    append_u64(out, plan.sequential_latency_units);
    out += ",\"budget\":";
    append_budget_json(out, plan.budget);
    out += ",\"steps\":[";
    for (size_t i = 0u; i < plan.steps.size(); ++i) {
        if (i != 0u) out.push_back(',');
        append_plan_step_json(out, plan.steps[i]);
    }
    out += "],\"waves\":[";
    for (size_t i = 0u; i < plan.waves.size(); ++i) {
        if (i != 0u) out.push_back(',');
        append_string_array(out, plan.waves[i]);
    }
    out += "],\"initial_frontier\":";
    append_string_array(out, plan.initial_frontier);
    out += ",\"tools_used\":";
    append_string_array(out, plan.tools_used);
    out += ",\"evidence_used\":";
    append_string_array(out, plan.evidence_used);
    out += ",\"context_anchors\":[";
    for (size_t i = 0u; i < plan.context_anchors.size(); ++i) {
        if (i != 0u) out.push_back(',');
        append_anchor_json(out, plan.context_anchors[i]);
    }
    out += "],\"input_sha256\":";
    append_json_string(out, plan.input_sha256);
    out += "}";
    return out;
}

std::string compute_plan_sha256(const Plan & plan) {
    return sha256_hex(canonical_plan_json(plan));
}

// ---------------------------------------------------------------------------
// Decomposition
// ---------------------------------------------------------------------------

Decomposition decompose_query(const QueryRequest & request) {
    const ValidationResult validation = validate_request(request);
    if (validation.status != Status::Ok) {
        return Decomposition{validation.status, status_token(validation.status),
                             validation.detail, {}};
    }
    Decomposition out;
    out.status = Status::Ok;
    out.reason = "OK";
    out.subgoals.reserve(request.subgoals.size());
    for (const SubgoalSpec & goal : request.subgoals) {
        out.subgoals.push_back(normalize_subgoal_copy(goal));
    }
    std::sort(out.subgoals.begin(), out.subgoals.end(),
              [](const SubgoalSpec & lhs, const SubgoalSpec & rhs) {
                  return lhs.id < rhs.id;
              });
    return out;
}

// ---------------------------------------------------------------------------
// Planning internals
// ---------------------------------------------------------------------------

namespace {

struct ResolvedGoal {
    SubgoalSpec spec;
    const ToolSpec * tool = nullptr;
    uint64_t base_tokens = 0u;
    uint64_t latency_units = 1u;
    uint32_t tool_calls = 0u;
};

struct WaveOrder {
    bool cycle = false;
    std::vector<uint32_t> order;            // indices into goals
    std::vector<uint32_t> levels;           // per original goal index
    std::vector<std::vector<uint32_t>> waves; // indices per wave
    std::vector<std::string> cycle_ids;
};

WaveOrder compute_wave_order(const std::vector<ResolvedGoal> & goals) {
    WaveOrder out;
    const size_t count = goals.size();
    std::map<std::string, uint32_t> index_by_id;
    for (uint32_t i = 0u; i < count; ++i) {
        index_by_id[goals[i].spec.id] = i;
    }
    std::vector<uint32_t> indegree(count, 0u);
    std::vector<std::vector<uint32_t>> children(count);
    for (uint32_t i = 0u; i < count; ++i) {
        for (const std::string & dep : goals[i].spec.depends_on) {
            const auto it = index_by_id.find(dep);
            if (it == index_by_id.end()) {
                // Validation guarantees this cannot happen; fail closed by
                // reporting the node as a cycle/invalid frontier member.
                out.cycle = true;
                out.cycle_ids.push_back(goals[i].spec.id);
                continue;
            }
            children[it->second].push_back(i);
            indegree[i] = sat_inc_u32(indegree[i]);
        }
    }
    std::vector<uint8_t> placed(count, 0u);
    size_t placed_count = 0u;
    out.levels.assign(count, 0u);
    uint32_t wave_index = 0u;
    while (placed_count < count) {
        std::vector<uint32_t> ready;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!placed[i] && indegree[i] == 0u) ready.push_back(i);
        }
        if (ready.empty()) {
            out.cycle = true;
            for (uint32_t i = 0u; i < count; ++i) {
                if (!placed[i]) out.cycle_ids.push_back(goals[i].spec.id);
            }
            std::sort(out.cycle_ids.begin(), out.cycle_ids.end());
            return out;
        }
        std::sort(ready.begin(), ready.end(),
                  [&goals](uint32_t lhs, uint32_t rhs) {
                      const SubgoalSpec & a = goals[lhs].spec;
                      const SubgoalSpec & b = goals[rhs].spec;
                      if (a.tie_rank != b.tie_rank) return a.tie_rank < b.tie_rank;
                      return a.id < b.id;
                  });
        std::vector<uint32_t> wave = ready;
        out.waves.push_back(wave);
        for (const uint32_t idx : ready) {
            placed[idx] = 1u;
            out.levels[idx] = wave_index;
            out.order.push_back(idx);
            ++placed_count;
        }
        for (const uint32_t idx : ready) {
            for (const uint32_t child : children[idx]) {
                if (indegree[child] > 0u) --indegree[child];
            }
        }
        ++wave_index;
    }
    return out;
}

Plan make_error_plan(const QueryRequest & request, std::string_view control,
                     Status status, const std::string & detail) {
    Plan out;
    out.control = std::string(control);
    out.status = status;
    out.reason = status_token(status);
    out.detail = detail;
    out.feasible = false;
    out.query_id = request.query_id;
    out.provenance = request.provenance;
    out.budget = request.budget;
    out.node_count = static_cast<uint32_t>(request.subgoals.size());
    out.input_sha256 = compute_input_sha256(request, control);
    out.plan_sha256 = compute_plan_sha256(out);
    return out;
}

struct PlanBuildOptions {
    bool linear = false;
    ExclusionMap exclusions;
    uint32_t revision = 1u;
    std::string replanned_from_sha256;
    std::string replanned_step_id;
};

Plan build_plan(const QueryRequest & request, const PlanBuildOptions & options) {
    const std::string control =
            options.linear ? std::string(kLinearControl)
                           : std::string(kHierarchicalControl);
    const ValidationResult validation = validate_request(request);
    if (validation.status != Status::Ok) {
        return make_error_plan(request, control, validation.status,
                               validation.detail);
    }

    // Normalize goals in input/declaration order, resolving tools with the
    // caller's exclusions. Tool resolution is independent of DAG ordering.
    std::vector<ResolvedGoal> goals;
    goals.reserve(request.subgoals.size());
    for (const SubgoalSpec & raw_goal : request.subgoals) {
        SubgoalSpec normalized = normalize_subgoal_copy(raw_goal);
        const ToolSelection selection =
                select_tool(request, normalized, options.exclusions);
        if (selection.status != Status::Ok) {
            return make_error_plan(request, control, selection.status,
                                   selection.detail);
        }
        ResolvedGoal resolved;
        resolved.spec = std::move(normalized);
        resolved.tool = selection.tool;
        resolved.base_tokens = resolved.spec.estimated_tokens;
        if (resolved.tool != nullptr) {
            resolved.base_tokens =
                    sat_add_u64(resolved.base_tokens, resolved.tool->token_cost);
            resolved.latency_units = std::max<uint64_t>(1u, resolved.tool->latency_units);
            resolved.tool_calls = 1u;
        } else {
            resolved.latency_units = 1u;
            resolved.tool_calls = 0u;
        }
        goals.push_back(std::move(resolved));
    }

    // Cycle detection always uses the logical DAG, including for the linear
    // control (a cycle is RED:cycle regardless of declaration order).
    const WaveOrder logical_order = compute_wave_order(goals);
    if (logical_order.cycle) {
        std::string detail = "cycle-nodes=";
        for (size_t i = 0u; i < logical_order.cycle_ids.size(); ++i) {
            if (i != 0u) detail.push_back(',');
            detail += logical_order.cycle_ids[i];
        }
        Plan failed = make_error_plan(request, control, Status::RedCycle, detail);
        failed.edge_count = 0u;
        for (const ResolvedGoal & goal : goals) {
            failed.edge_count += static_cast<uint32_t>(goal.spec.depends_on.size());
        }
        failed.plan_sha256 = compute_plan_sha256(failed);
        return failed;
    }

    Plan out;
    out.control = control;
    out.query_id = request.query_id;
    out.provenance = request.provenance;
    out.budget = request.budget;
    out.revision = options.revision;
    out.replanned_from_sha256 = options.replanned_from_sha256;
    out.replanned_step_id = options.replanned_step_id;
    for (const auto & entry : options.exclusions) {
        for (const std::string & tool_id : entry.second) {
            if (!tool_id.empty()) {
                out.excluded_tools.push_back(ExcludedTool{entry.first, tool_id});
            }
        }
    }
    std::sort(out.excluded_tools.begin(), out.excluded_tools.end(),
              [](const ExcludedTool & lhs, const ExcludedTool & rhs) {
                  if (lhs.step_id != rhs.step_id) return lhs.step_id < rhs.step_id;
                  return lhs.tool_id < rhs.tool_id;
              });
    out.excluded_tools.erase(
            std::unique(out.excluded_tools.begin(), out.excluded_tools.end(),
                        [](const ExcludedTool & lhs, const ExcludedTool & rhs) {
                            return lhs.step_id == rhs.step_id &&
                                   lhs.tool_id == rhs.tool_id;
                        }),
            out.excluded_tools.end());
    out.node_count = static_cast<uint32_t>(goals.size());
    out.step_count = static_cast<uint32_t>(goals.size());

    std::set<std::string> tools_used;
    std::set<std::string> evidence_used;
    std::set<std::string> anchor_used;
    uint32_t edge_count = 0u;

    if (!options.linear) {
        out.steps.reserve(goals.size());
        for (size_t wave_index = 0u; wave_index < logical_order.waves.size();
             ++wave_index) {
            std::vector<std::string> wave_ids;
            for (const uint32_t idx : logical_order.waves[wave_index]) {
                const ResolvedGoal & resolved = goals[idx];
                PlanStep step;
                step.order = static_cast<uint32_t>(out.steps.size());
                step.level = wave_index;
                step.id = resolved.spec.id;
                step.description = resolved.spec.description;
                step.kind = resolved.spec.kind;
                step.depends_on = resolved.spec.depends_on;
                step.tool_id = resolved.tool == nullptr ? "" : resolved.tool->id;
                step.capability = resolved.tool == nullptr
                                          ? resolved.spec.required_capability
                                          : resolved.tool->capability;
                step.tool_calls = resolved.tool_calls;
                step.required_evidence = resolved.spec.required_evidence;
                step.verifier = resolved.spec.verifier;
                step.context_anchor_ids = resolved.spec.context_anchor_ids;
                step.tie_rank = resolved.spec.tie_rank;
                step.tokens = resolved.base_tokens;
                step.latency_units = resolved.latency_units;
                step.provenance = resolved.spec.provenance.empty()
                                          ? request.provenance
                                          : resolved.spec.provenance;
                edge_count += static_cast<uint32_t>(step.depends_on.size());
                wave_ids.push_back(step.id);
                out.steps.push_back(std::move(step));
            }
            out.waves.push_back(std::move(wave_ids));
        }
    } else {
        // Linear control: check declaration order is a valid topological order
        // of the logical DAG, then serialize into a single chain.
        std::set<std::string> seen;
        for (const ResolvedGoal & resolved : goals) {
            for (const std::string & dep : resolved.spec.depends_on) {
                if (seen.find(dep) == seen.end()) {
                    return make_error_plan(
                            request, control, Status::RedDependencyOrder,
                            "linear-order:" + resolved.spec.id + "->" + dep);
                }
            }
            seen.insert(resolved.spec.id);
        }
        out.steps.reserve(goals.size());
        std::string previous_id;
        for (size_t i = 0u; i < goals.size(); ++i) {
            const ResolvedGoal & resolved = goals[i];
            PlanStep step;
            step.order = static_cast<uint32_t>(i);
            step.level = static_cast<uint32_t>(i);
            step.id = resolved.spec.id;
            step.description = resolved.spec.description;
            step.kind = resolved.spec.kind;
            step.depends_on = resolved.spec.depends_on;
            if (!previous_id.empty()) step.depends_on.push_back(previous_id);
            sort_unique(step.depends_on);
            step.tool_id = resolved.tool == nullptr ? "" : resolved.tool->id;
            step.capability = resolved.tool == nullptr
                                      ? resolved.spec.required_capability
                                      : resolved.tool->capability;
            step.tool_calls = resolved.tool_calls;
            step.required_evidence = resolved.spec.required_evidence;
            step.verifier = resolved.spec.verifier;
            step.context_anchor_ids = resolved.spec.context_anchor_ids;
            step.tie_rank = resolved.spec.tie_rank;
            step.tokens = sat_add_u64(resolved.base_tokens,
                                      request.linear_react_overhead_tokens_per_step);
            step.latency_units = resolved.latency_units;
            step.provenance = resolved.spec.provenance.empty()
                                      ? request.provenance
                                      : resolved.spec.provenance;
            edge_count += static_cast<uint32_t>(step.depends_on.size());
            previous_id = step.id;
            out.waves.push_back({step.id});
            out.steps.push_back(std::move(step));
        }
    }

    out.edge_count = edge_count;
    out.wave_count = static_cast<uint32_t>(out.waves.size());
    out.depth = out.wave_count;
    out.parallel_width = 0u;
    for (const std::vector<std::string> & wave : out.waves) {
        out.parallel_width =
                std::max(out.parallel_width, static_cast<uint32_t>(wave.size()));
    }
    if (!out.waves.empty()) out.initial_frontier = out.waves.front();

    uint64_t total_tokens = 0u;
    uint32_t total_tool_calls = 0u;
    uint64_t sequential_latency = 0u;
    for (const PlanStep & step : out.steps) {
        total_tokens = sat_add_u64(total_tokens, step.tokens);
        if (step.tool_calls != 0u) total_tool_calls = sat_inc_u32(total_tool_calls);
        sequential_latency = sat_add_u64(sequential_latency, step.latency_units);
        if (!step.tool_id.empty()) tools_used.insert(step.tool_id);
        for (const std::string & evidence_id : step.required_evidence) {
            evidence_used.insert(evidence_id);
        }
        for (const std::string & anchor_id : step.context_anchor_ids) {
            anchor_used.insert(anchor_id);
        }
    }
    out.estimated_tokens = total_tokens;
    out.estimated_tool_calls = total_tool_calls;
    out.sequential_latency_units = sequential_latency;

    uint64_t scheduled_latency = 0u;
    for (const std::vector<std::string> & wave : out.waves) {
        uint64_t wave_max = 0u;
        for (const std::string & step_id : wave) {
            for (const PlanStep & step : out.steps) {
                if (step.id == step_id) {
                    wave_max = std::max(wave_max, step.latency_units);
                    break;
                }
            }
        }
        scheduled_latency = sat_add_u64(scheduled_latency, wave_max);
    }
    out.estimated_latency_units = scheduled_latency;
    out.tools_used.assign(tools_used.begin(), tools_used.end());
    out.evidence_used.assign(evidence_used.begin(), evidence_used.end());
    for (const std::string & anchor_id : anchor_used) {
        const ContextAnchor * anchor = find_anchor(request, anchor_id);
        if (anchor != nullptr) out.context_anchors.push_back(*anchor);
    }
    std::sort(out.context_anchors.begin(), out.context_anchors.end(),
              [](const ContextAnchor & lhs, const ContextAnchor & rhs) {
                  return lhs.id < rhs.id;
              });

    out.input_sha256 = compute_input_sha256(request, control);

    // Budget assessment happens after the plan shape is known so failure
    // receipts retain useful metrics and diagnostics.
    const Budget & budget = request.budget;
    std::string budget_detail;
    if (out.node_count > budget.max_nodes) {
        budget_detail = "max-nodes";
    } else if (out.step_count > budget.max_steps) {
        budget_detail = "max-steps";
    } else if (out.depth > budget.max_depth) {
        budget_detail = "max-depth";
    } else if (out.estimated_tokens > budget.max_tokens) {
        budget_detail = "max-tokens";
    } else if (out.estimated_tool_calls > budget.max_tools) {
        budget_detail = "max-tools";
    }
    if (!budget_detail.empty()) {
        out.status = Status::RedBudgetExceeded;
        out.reason = status_token(Status::RedBudgetExceeded);
        out.detail = budget_detail;
        out.feasible = false;
    } else {
        out.status = Status::Ok;
        out.reason = "OK";
        out.detail.clear();
        out.feasible = true;
    }
    out.plan_sha256 = compute_plan_sha256(out);
    return out;
}

// ---------------------------------------------------------------------------
// Plan verification helpers
// ---------------------------------------------------------------------------

bool fail_verify(std::string * error, const std::string & detail) {
    if (error != nullptr) *error = detail;
    return false;
}

} // namespace

// ---------------------------------------------------------------------------
// Public planning entry points
// ---------------------------------------------------------------------------

Plan plan(const QueryRequest & request) {
    PlanBuildOptions options;
    return build_plan(request, options);
}

Plan plan_linear_control(const QueryRequest & request) {
    PlanBuildOptions options;
    options.linear = true;
    return build_plan(request, options);
}

// ---------------------------------------------------------------------------
// Replanning
// ---------------------------------------------------------------------------

ReplanResult replan_after_failure(const QueryRequest & request,
                                  const Plan & previous,
                                  const ReplanRequest & event) {
    ReplanResult out;
    std::string error;
    if (!verify_plan(previous, request, &error)) {
        out.status = Status::RedTamper;
        out.reason = status_token(Status::RedTamper);
        out.detail = "previous-invalid:" + error;
        const std::string control = previous.control == kLinearControl
                                            ? std::string(kLinearControl)
                                            : std::string(kHierarchicalControl);
        out.plan = make_error_plan(request, control, Status::RedTamper,
                                   out.detail);
        return out;
    }
    if (previous.control != kHierarchicalControl) {
        out.status = Status::NoDataInvalidConfig;
        out.reason = status_token(out.status);
        out.detail = "replan-requires-hierarchical-plan";
        out.plan = make_error_plan(request, kHierarchicalControl, out.status,
                                   out.detail);
        return out;
    }
    if (previous.status != Status::Ok || !previous.feasible) {
        out.status = Status::NoDataInvalidConfig;
        out.reason = status_token(out.status);
        out.detail = "previous-not-feasible";
        out.plan = previous;
        return out;
    }
    const PlanStep * failed_step = nullptr;
    for (const PlanStep & step : previous.steps) {
        if (step.id == event.failed_step_id) {
            failed_step = &step;
            break;
        }
    }
    if (failed_step == nullptr) {
        out.status = Status::NoDataUnknownStep;
        out.reason = status_token(out.status);
        out.detail = "failed-step=" + event.failed_step_id;
        out.plan = make_error_plan(request, previous.control, out.status,
                                   out.detail);
        return out;
    }
    std::set<std::string> previous_ids;
    for (const PlanStep & step : previous.steps) previous_ids.insert(step.id);
    for (const std::string & completed_id : event.completed_step_ids) {
        if (previous_ids.find(completed_id) == previous_ids.end()) {
            out.status = Status::NoDataUnknownStep;
            out.reason = status_token(out.status);
            out.detail = "completed-step=" + completed_id;
            out.plan = make_error_plan(request, previous.control, out.status,
                                       out.detail);
            return out;
        }
    }

    PlanBuildOptions options;
    options.revision = previous.revision + 1u;
    options.replanned_from_sha256 = previous.plan_sha256;
    options.replanned_step_id = event.failed_step_id;
    for (const ExcludedTool & excluded : previous.excluded_tools) {
        options.exclusions[excluded.step_id].push_back(excluded.tool_id);
    }
    if (!failed_step->tool_id.empty()) {
        options.exclusions[event.failed_step_id].push_back(failed_step->tool_id);
    }
    if (!event.failed_tool_id.empty() &&
        std::find(options.exclusions[event.failed_step_id].begin(),
                  options.exclusions[event.failed_step_id].end(),
                  event.failed_tool_id) ==
                options.exclusions[event.failed_step_id].end()) {
        options.exclusions[event.failed_step_id].push_back(event.failed_tool_id);
    }
    Plan next = build_plan(request, options);
    out.plan = std::move(next);
    out.status = out.plan.status;
    out.reason = out.plan.reason;
    out.detail = out.plan.detail;
    if (out.status == Status::Ok) {
        out.replanned = true;
        out.detail.clear();
    }
    return out;
}

// ---------------------------------------------------------------------------
// Execution simulator
// ---------------------------------------------------------------------------

namespace {

RunReport make_run_error(const Plan & plan, Status status,
                         const std::string & detail) {
    RunReport report;
    report.status = status;
    report.reason = status_token(status);
    report.detail = detail;
    report.ok = status == Status::Ok;
    report.plan_revision = plan.revision;
    report.final_plan = plan;
    return report;
}

bool check_step_outcome(const PlanStep & step, const StepExecution & execution,
                        std::string * detail) {
    if (!execution.success) {
        *detail = execution.detail.empty() ? "runner-failure" : execution.detail;
        return false;
    }
    if (!step.verifier.required) return true;
    if (!execution.verifier_passed) {
        *detail = execution.detail.empty() ? "verifier-rejected" : execution.detail;
        return false;
    }
    switch (step.verifier.kind) {
    case VerifierKind::None:
        *detail = "verifier-none";
        return false;
    case VerifierKind::ToolSucceeded:
        return true;
    case VerifierKind::EvidencePresent: {
        std::set<std::string> available(execution.evidence_ids.begin(),
                                        execution.evidence_ids.end());
        for (const std::string & required : step.required_evidence) {
            available.insert(required);
        }
        for (const std::string & evidence_id : step.verifier.evidence_ids) {
            if (available.find(evidence_id) == available.end()) {
                *detail = "verifier-evidence-missing:" + evidence_id;
                return false;
            }
        }
        return true;
    }
    case VerifierKind::OutputNonEmpty:
        if (!execution.output_nonempty) {
            *detail = "output-empty";
            return false;
        }
        return true;
    case VerifierKind::Predicate:
        if (!execution.output_nonempty || !execution.verifier_passed) {
            *detail = "predicate-failed";
            return false;
        }
        return true;
    }
    *detail = "verifier-kind-invalid";
    return false;
}

void record_attempt(RunReport & report, const PlanStep & step, uint32_t attempt,
                    const StepExecution & execution, bool step_ok,
                    bool verifier_ok, const std::string & detail) {
    StepAttempt entry;
    entry.step_id = step.id;
    entry.attempt = attempt;
    entry.tool_id = step.tool_id;
    entry.success = step_ok;
    entry.verifier_passed = verifier_ok;
    entry.recoverable = execution.recoverable;
    entry.tokens_used = execution.tokens_used;
    entry.tool_calls = execution.tool_calls;
    entry.detail = detail;
    report.attempts.push_back(std::move(entry));
    report.execution_order.push_back(step.id);
    report.step_attempts = sat_inc_u32(report.step_attempts);
    report.tokens_used = sat_add_u64(report.tokens_used, execution.tokens_used);
    const uint64_t tool_total =
            static_cast<uint64_t>(report.tool_calls) + execution.tool_calls;
    report.tool_calls = tool_total > std::numeric_limits<uint32_t>::max()
                                ? std::numeric_limits<uint32_t>::max()
                                : static_cast<uint32_t>(tool_total);
}

RunReport execute_impl(const QueryRequest & request, const Plan & plan,
                       const StepRunner & runner, const RunConfig & config,
                       CancelToken * cancel, bool linear) {
    if (!runner) {
        return make_run_error(plan, Status::NoDataInvalidConfig,
                              "runner-missing");
    }
    std::string verify_error;
    if (!verify_plan(plan, request, &verify_error)) {
        return make_run_error(plan, Status::RedTamper, verify_error);
    }
    const std::string expected_control =
            linear ? std::string(kLinearControl)
                   : std::string(kHierarchicalControl);
    if (plan.control != expected_control) {
        return make_run_error(plan, Status::NoDataInvalidConfig,
                              "control-mismatch");
    }
    if (!plan.feasible || plan.status != Status::Ok) {
        return make_run_error(plan, plan.status,
                              plan.detail.empty() ? plan.reason : plan.detail);
    }
    const Budget budget = config.override_budget ? config.budget : plan.budget;
    if (plan.node_count > budget.max_nodes) {
        RunReport report = make_run_error(plan, Status::RedBudgetExceeded,
                                          "max-nodes");
        report.budget_exceeded = true;
        report.cancelled = true;
        return report;
    }
    if (plan.depth > budget.max_depth) {
        RunReport report = make_run_error(plan, Status::RedBudgetExceeded,
                                          "max-depth");
        report.budget_exceeded = true;
        report.cancelled = true;
        return report;
    }

    RunReport report;
    report.final_plan = plan;
    report.plan_revision = plan.revision;
    Plan current_plan = plan;
    std::set<std::string> completed;
    std::map<std::string, uint32_t> attempt_counts;

    auto finish = [&report, &current_plan](Status status,
                                           const std::string & detail) {
        report.status = status;
        report.reason = status_token(status);
        report.detail = detail;
        report.ok = status == Status::Ok;
        report.final_plan = current_plan;
        report.plan_revision = current_plan.revision;
        if (status == Status::RedCancelled ||
            status == Status::RedBudgetExceeded) {
            report.cancelled = true;
        }
        if (status == Status::RedBudgetExceeded) report.budget_exceeded = true;
        return report;
    };

    auto check_runtime_budget = [&budget, &report](std::string * detail) {
        if (report.step_attempts > budget.max_steps) {
            *detail = "max-steps";
            return false;
        }
        if (report.tokens_used > budget.max_tokens) {
            *detail = "max-tokens";
            return false;
        }
        if (report.tool_calls > budget.max_tools) {
            *detail = "max-tools";
            return false;
        }
        return true;
    };

    auto execute_one = [&](const PlanStep & step, uint32_t attempt,
                           StepExecution * execution, bool * step_ok,
                           bool * verifier_ok, std::string * detail) {
        *execution = runner(step, attempt);
        *verifier_ok = check_step_outcome(step, *execution, detail);
        *step_ok = execution->success && *verifier_ok;
        record_attempt(report, step, attempt, *execution, *step_ok,
                       *verifier_ok, *detail);
    };

    if (linear) {
        for (const PlanStep & step : current_plan.steps) {
            if (cancel != nullptr && cancel->cancelled) {
                return finish(Status::RedCancelled,
                              cancel->reason.empty() ? "caller" : cancel->reason);
            }
            ++report.frontier_rounds;
            const uint32_t attempt = ++attempt_counts[step.id];
            StepExecution execution;
            bool step_ok = false;
            bool verifier_ok = false;
            std::string detail;
            execute_one(step, attempt, &execution, &step_ok, &verifier_ok,
                        &detail);
            if (cancel != nullptr && cancel->cancelled) {
                return finish(Status::RedCancelled,
                              cancel->reason.empty() ? "caller" : cancel->reason);
            }
            std::string budget_detail;
            if (!check_runtime_budget(&budget_detail)) {
                return finish(Status::RedBudgetExceeded, budget_detail);
            }
            if (!step_ok) {
                report.failed_step_id = step.id;
                return finish(Status::RedStepFailed,
                              step.id + ":" +
                                      (detail.empty() ? "failed" : detail));
            }
            completed.insert(step.id);
            report.completed_step_ids.push_back(step.id);
            report.steps_completed = sat_inc_u32(report.steps_completed);
        }
        return finish(Status::Ok, "");
    }

    while (completed.size() < current_plan.steps.size()) {
        if (cancel != nullptr && cancel->cancelled) {
            return finish(Status::RedCancelled,
                          cancel->reason.empty() ? "caller" : cancel->reason);
        }
        std::vector<size_t> ready;
        for (size_t i = 0u; i < current_plan.steps.size(); ++i) {
            const PlanStep & step = current_plan.steps[i];
            if (completed.find(step.id) != completed.end()) continue;
            bool deps_done = true;
            for (const std::string & dep : step.depends_on) {
                if (completed.find(dep) == completed.end()) {
                    deps_done = false;
                    break;
                }
            }
            if (deps_done) ready.push_back(i);
        }
        if (ready.empty()) {
            return finish(Status::RedCycle, "no-ready-frontier");
        }
        ++report.frontier_rounds;
        bool replanned_restart = false;
        for (const size_t index : ready) {
            const PlanStep step = current_plan.steps[index];
            if (cancel != nullptr && cancel->cancelled) {
                return finish(Status::RedCancelled,
                              cancel->reason.empty() ? "caller" : cancel->reason);
            }
            const uint32_t attempt = ++attempt_counts[step.id];
            StepExecution execution;
            bool step_ok = false;
            bool verifier_ok = false;
            std::string detail;
            execute_one(step, attempt, &execution, &step_ok, &verifier_ok,
                        &detail);
            if (cancel != nullptr && cancel->cancelled) {
                return finish(Status::RedCancelled,
                              cancel->reason.empty() ? "caller" : cancel->reason);
            }
            std::string budget_detail;
            if (!check_runtime_budget(&budget_detail)) {
                return finish(Status::RedBudgetExceeded, budget_detail);
            }
            if (!step_ok) {
                if (!config.allow_replan || !execution.recoverable ||
                    report.replans >= config.max_replans) {
                    report.failed_step_id = step.id;
                    return finish(Status::RedStepFailed,
                                  step.id + ":" +
                                          (detail.empty() ? "failed" : detail));
                }
                report.replan_attempted = true;
                ReplanRequest event;
                event.failed_step_id = step.id;
                event.failed_tool_id = step.tool_id;
                event.completed_step_ids.assign(report.completed_step_ids.begin(),
                                                report.completed_step_ids.end());
                const ReplanResult replanned =
                        replan_after_failure(request, current_plan, event);
                if (!replanned.ok()) {
                    report.failed_step_id = step.id;
                    const Status status = replanned.status;
                    const std::string replan_detail =
                            replanned.detail.empty() ? replanned.reason
                                                     : replanned.detail;
                    if (status == Status::NoDataMissingCapability ||
                        status == Status::NoDataMissingTool ||
                        status == Status::NoDataUnknownStep ||
                        status == Status::RedTamper ||
                        status == Status::RedDependencyOrder ||
                        status == Status::RedCycle ||
                        status == Status::RedBudgetExceeded ||
                        status == Status::RedCancelled) {
                        if (replanned.plan.plan_sha256.empty()) {
                            report.final_plan = current_plan;
                        } else {
                            current_plan = replanned.plan;
                        }
                        return finish(status, "replan:" + replan_detail);
                    }
                    return finish(Status::RedStepFailed,
                                  "replan-failed:" + replan_detail);
                }
                current_plan = replanned.plan;
                report.plan_revision = current_plan.revision;
                report.final_plan = current_plan;
                ++report.replans;
                report.replan_succeeded = true;
                replanned_restart = true;
                break;
            }
            completed.insert(step.id);
            report.completed_step_ids.push_back(step.id);
            report.steps_completed = sat_inc_u32(report.steps_completed);
        }
        if (replanned_restart) continue;
    }
    return finish(Status::Ok, "");
}

} // namespace

// ---------------------------------------------------------------------------
// Public execution entry points
// ---------------------------------------------------------------------------

void CancelToken::cancel(std::string why) {
    if (!cancelled) {
        cancelled = true;
        reason = std::move(why);
    }
}

RunReport execute_hierarchical(const QueryRequest & request, const Plan & plan,
                               const StepRunner & runner,
                               const RunConfig & config,
                               CancelToken * cancel) {
    return execute_impl(request, plan, runner, config, cancel, false);
}

RunReport execute_linear_control(const QueryRequest & request, const Plan & plan,
                                 const StepRunner & runner,
                                 const RunConfig & config,
                                 CancelToken * cancel) {
    return execute_impl(request, plan, runner, config, cancel, true);
}

// ---------------------------------------------------------------------------
// Matched control comparison
// ---------------------------------------------------------------------------

ControlComparison compare_linear_control(const QueryRequest & request) {
    ControlComparison out;
    out.hierarchical = plan(request);
    out.linear = plan_linear_control(request);
    out.hierarchical_waves = out.hierarchical.wave_count;
    out.linear_waves = out.linear.wave_count;
    out.hierarchical_tokens = out.hierarchical.estimated_tokens;
    out.linear_tokens = out.linear.estimated_tokens;
    out.token_delta = static_cast<int64_t>(out.hierarchical_tokens) -
                      static_cast<int64_t>(out.linear_tokens);
    out.hierarchical_latency_units = out.hierarchical.estimated_latency_units;
    out.linear_latency_units = out.linear.estimated_latency_units;
    out.latency_delta = static_cast<int64_t>(out.hierarchical_latency_units) -
                        static_cast<int64_t>(out.linear_latency_units);
    out.sequential_latency_units = out.hierarchical.sequential_latency_units;
    if (out.linear_latency_units > 0u &&
        out.hierarchical_latency_units <= out.linear_latency_units) {
        out.latency_improvement_pct =
                (static_cast<double>(out.linear_latency_units -
                                     out.hierarchical_latency_units) *
                 100.0) /
                static_cast<double>(out.linear_latency_units);
    }
    out.both_feasible = out.hierarchical.feasible && out.linear.feasible;
    out.hierarchical_only =
            out.hierarchical.feasible && !out.linear.feasible;
    out.linear_budget_rejected =
            out.hierarchical.feasible &&
            out.linear.status == Status::RedBudgetExceeded;

    if (out.hierarchical.feasible && out.linear.feasible) {
        if (out.hierarchical.estimated_tokens < out.linear.estimated_tokens ||
            out.hierarchical.estimated_latency_units <
                    out.linear.estimated_latency_units) {
            out.verdict = "hierarchical-cheaper";
        } else {
            out.verdict = "equivalent";
        }
    } else if (out.hierarchical_only) {
        out.verdict = out.linear_budget_rejected
                              ? "hierarchical-succeeds-linear-budget-rejected"
                              : "hierarchical-succeeds-linear-rejected";
    } else if (out.hierarchical.feasible) {
        out.verdict = "hierarchical-only";
    } else if (out.linear.feasible) {
        out.verdict = "linear-only";
    } else {
        out.verdict = "both-infeasible";
    }
    return out;
}

// ---------------------------------------------------------------------------
// Plan verification
// ---------------------------------------------------------------------------

bool verify_plan(const Plan & plan, std::string * error) {
    if (plan.schema_version != kSchemaVersion) {
        return fail_verify(error, "schema-version");
    }
    if (plan.schema_id != kSchemaId) {
        return fail_verify(error, "schema-id");
    }
    if (!plan.synthetic) return fail_verify(error, "not-synthetic");
    if (plan.execution_class != execution_class()) {
        return fail_verify(error, "execution-class");
    }
    if (plan.control != kHierarchicalControl &&
        plan.control != kLinearControl) {
        return fail_verify(error, "control");
    }
    if (plan.reason != status_token(plan.status)) {
        return fail_verify(error, "reason-status-mismatch");
    }
    if (plan.feasible != (plan.status == Status::Ok)) {
        return fail_verify(error, "feasible-status-mismatch");
    }
    if (plan.input_sha256.empty() || !is_hex_sha256(plan.input_sha256)) {
        return fail_verify(error, "input-sha256-format");
    }
    if (plan.plan_sha256.empty() || !is_hex_sha256(plan.plan_sha256)) {
        return fail_verify(error, "plan-sha256-format");
    }
    if (plan.plan_sha256 != compute_plan_sha256(plan)) {
        return fail_verify(error, "tamper:plan-sha256");
    }
    if (plan.node_count > kHardMaxSubgoals ||
        plan.step_count > kHardMaxSubgoals) {
        return fail_verify(error, "hard-limit");
    }
    if (plan.status != Status::Ok && plan.steps.empty()) {
        if (plan.step_count != 0u || !plan.waves.empty() ||
            !plan.initial_frontier.empty()) {
            return fail_verify(error, "failure-plan-shape");
        }
        return true; // failure receipt with a valid digest/shape
    }
    if (plan.revision == 0u) return fail_verify(error, "revision-zero");
    if (plan.step_count != plan.steps.size()) {
        return fail_verify(error, "step-count");
    }
    if (plan.node_count == 0u || plan.steps.empty()) {
        return fail_verify(error, "empty-steps");
    }
    if (plan.node_count != plan.step_count) {
        return fail_verify(error, "node-step-count");
    }
    if (plan.wave_count != plan.waves.size() ||
        plan.depth != plan.wave_count || plan.wave_count == 0u) {
        return fail_verify(error, "wave-count");
    }
    if (plan.initial_frontier != plan.waves.front()) {
        return fail_verify(error, "initial-frontier");
    }
    if (plan.replanned_from_sha256.empty() !=
        plan.replanned_step_id.empty()) {
        return fail_verify(error, "replan-metadata");
    }
    if (!plan.replanned_from_sha256.empty() &&
        !is_hex_sha256(plan.replanned_from_sha256)) {
        return fail_verify(error, "replanned-from-format");
    }

    std::map<std::string, uint32_t> step_index_by_id;
    for (size_t i = 0u; i < plan.steps.size(); ++i) {
        const PlanStep & step = plan.steps[i];
        if (step.order != i) return fail_verify(error, "step-order");
        if (!is_valid_id(step.id)) return fail_verify(error, "step-id");
        if (!step_index_by_id.emplace(step.id, static_cast<uint32_t>(i)).second) {
            return fail_verify(error, "duplicate-step-id");
        }
        if (!step.depends_on.empty() && step.depends_on !=
                [&step]() {
                    std::vector<std::string> sorted = step.depends_on;
                    sort_unique(sorted);
                    return sorted;
                }()) {
            return fail_verify(error, "depends-not-normalized");
        }
        for (const std::string & dep : step.depends_on) {
            const auto it = step_index_by_id.find(dep);
            if (it == step_index_by_id.end() || it->second >= i) {
                return fail_verify(error, "dependency-order");
            }
        }
    }

    for (size_t i = 0u; i < plan.excluded_tools.size(); ++i) {
        const ExcludedTool & excluded = plan.excluded_tools[i];
        if (!is_valid_id(excluded.step_id) || !is_valid_id(excluded.tool_id)) {
            return fail_verify(error, "excluded-tool-id");
        }
        if (i != 0u) {
            const ExcludedTool & prev = plan.excluded_tools[i - 1u];
            if (prev.step_id > excluded.step_id ||
                (prev.step_id == excluded.step_id &&
                 prev.tool_id >= excluded.tool_id)) {
                return fail_verify(error, "excluded-tools-order");
            }
        }
        const auto step_it = step_index_by_id.find(excluded.step_id);
        if (step_it == step_index_by_id.end()) {
            return fail_verify(error, "excluded-step-unknown");
        }
        if (plan.steps[step_it->second].tool_id == excluded.tool_id) {
            return fail_verify(error, "excluded-tool-in-use");
        }
    }

    uint32_t expected_edges = 0u;
    uint32_t computed_depth = 0u;
    uint32_t computed_width = 0u;
    uint64_t total_tokens = 0u;
    uint64_t sequential_latency = 0u;
    uint32_t total_tool_calls = 0u;
    std::set<std::string> expected_tools;
    std::set<std::string> expected_evidence;
    std::set<std::string> expected_anchors;
    std::map<std::string, uint64_t> latency_by_id;

    for (const PlanStep & step : plan.steps) {
        expected_edges += static_cast<uint32_t>(step.depends_on.size());
        uint32_t expected_level = 0u;
        for (const std::string & dep : step.depends_on) {
            const auto it = step_index_by_id.find(dep);
            if (it == step_index_by_id.end()) {
                return fail_verify(error, "dependency-missing");
            }
            const PlanStep & dep_step = plan.steps[it->second];
            expected_level = std::max(expected_level, dep_step.level + 1u);
        }
        if (step.level != expected_level) {
            return fail_verify(error, "level-mismatch");
        }
        computed_depth = std::max(computed_depth, step.level + 1u);
        if (step.tool_calls > 1u) {
            return fail_verify(error, "tool-calls-range");
        }
        if ((step.tool_calls == 1u) != !step.tool_id.empty()) {
            return fail_verify(error, "tool-calls-shape");
        }
        if (step.tool_calls == 1u) {
            total_tool_calls = sat_inc_u32(total_tool_calls);
            expected_tools.insert(step.tool_id);
        }
        if (step.latency_units == 0u) {
            return fail_verify(error, "latency-zero");
        }
        total_tokens = sat_add_u64(total_tokens, step.tokens);
        sequential_latency =
                sat_add_u64(sequential_latency, step.latency_units);
        latency_by_id[step.id] = step.latency_units;
        for (const std::string & evidence_id : step.required_evidence) {
            expected_evidence.insert(evidence_id);
        }
        for (const std::string & anchor_id : step.context_anchor_ids) {
            expected_anchors.insert(anchor_id);
        }
        if (step.depends_on != [&step]() {
                std::vector<std::string> sorted = step.depends_on;
                sort_unique(sorted);
                return sorted;
            }()) {
            return fail_verify(error, "depends-not-sorted");
        }
    }
    if (expected_edges != plan.edge_count) {
        return fail_verify(error, "edge-count");
    }
    if (computed_depth != plan.depth) {
        return fail_verify(error, "depth-mismatch");
    }
    if (total_tokens != plan.estimated_tokens ||
        sequential_latency != plan.sequential_latency_units ||
        total_tool_calls != plan.estimated_tool_calls) {
        return fail_verify(error, "metric-mismatch");
    }
    if (plan.control == kLinearControl) {
        if (plan.wave_count != plan.step_count) {
            return fail_verify(error, "linear-wave-count");
        }
        for (const std::vector<std::string> & wave : plan.waves) {
            if (wave.size() != 1u) return fail_verify(error, "linear-wave-size");
        }
        for (size_t i = 1u; i < plan.steps.size(); ++i) {
            const std::vector<std::string> & deps = plan.steps[i].depends_on;
            if (std::find(deps.begin(), deps.end(), plan.steps[i - 1u].id) ==
                deps.end()) {
                return fail_verify(error, "linear-chain");
            }
        }
    }

    // Reconstruct waves from step levels and verify exact contents/order.
    std::vector<std::vector<std::string>> expected_waves(plan.wave_count);
    for (const PlanStep & step : plan.steps) {
        if (step.level >= expected_waves.size()) {
            return fail_verify(error, "wave-level-range");
        }
        expected_waves[step.level].push_back(step.id);
    }
    if (expected_waves != plan.waves) {
        return fail_verify(error, "waves-mismatch");
    }
    for (const std::vector<std::string> & wave : plan.waves) {
        computed_width = std::max(computed_width,
                                  static_cast<uint32_t>(wave.size()));
        for (size_t i = 1u; i < wave.size(); ++i) {
            const PlanStep * lhs = nullptr;
            const PlanStep * rhs = nullptr;
            for (const PlanStep & step : plan.steps) {
                if (step.id == wave[i - 1u]) lhs = &step;
                if (step.id == wave[i]) rhs = &step;
            }
            if (lhs == nullptr || rhs == nullptr) {
                return fail_verify(error, "wave-unknown-step");
            }
            if (rhs->tie_rank < lhs->tie_rank ||
                (rhs->tie_rank == lhs->tie_rank && rhs->id < lhs->id)) {
                return fail_verify(error, "wave-tie-break");
            }
        }
    }
    if (computed_width != plan.parallel_width) {
        return fail_verify(error, "parallel-width");
    }
    uint64_t scheduled_latency = 0u;
    for (const std::vector<std::string> & wave : plan.waves) {
        uint64_t wave_max = 0u;
        for (const std::string & step_id : wave) {
            const auto it = latency_by_id.find(step_id);
            if (it == latency_by_id.end()) {
                return fail_verify(error, "wave-latency-missing");
            }
            wave_max = std::max(wave_max, it->second);
        }
        scheduled_latency = sat_add_u64(scheduled_latency, wave_max);
    }
    if (scheduled_latency != plan.estimated_latency_units) {
        return fail_verify(error, "latency-mismatch");
    }
    const std::vector<std::string> tools(plan.tools_used.begin(),
                                         plan.tools_used.end());
    const std::vector<std::string> evidence(plan.evidence_used.begin(),
                                            plan.evidence_used.end());
    const std::vector<std::string> anchors(expected_anchors.begin(),
                                           expected_anchors.end());
    if (tools != std::vector<std::string>(expected_tools.begin(),
                                          expected_tools.end()) ||
        evidence != std::vector<std::string>(expected_evidence.begin(),
                                             expected_evidence.end()) ||
        plan.tools_used != tools || plan.evidence_used != evidence) {
        return fail_verify(error, "usage-lists");
    }
    std::vector<std::string> anchor_ids;
    for (const ContextAnchor & anchor : plan.context_anchors) {
        anchor_ids.push_back(anchor.id);
    }
    if (anchor_ids != anchors || !std::is_sorted(anchor_ids.begin(),
                                                 anchor_ids.end())) {
        return fail_verify(error, "context-anchors");
    }
    return true;
}

bool verify_plan(const Plan & plan, const QueryRequest & input,
                 std::string * error) {
    if (!verify_plan(plan, error)) return false;
    if (plan.control != kHierarchicalControl &&
        plan.control != kLinearControl) {
        return fail_verify(error, "control");
    }
    const std::string expected =
            compute_input_sha256(input, plan.control);
    if (plan.input_sha256 != expected) {
        return fail_verify(error, "tamper:input-sha256");
    }
    return true;
}

} // namespace query_planner
} // namespace cyber_llama
