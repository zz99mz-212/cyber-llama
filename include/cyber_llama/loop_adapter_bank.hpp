// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_adapter_bank; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (W13 per-loop low-rank adapter bank artifact and runtime design).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// loop_adapter_bank.hpp - portable, versioned artifact for a trained per-loop
// low-rank adapter bank (W13 loop-aware training production closure).
//
// What this is
// ------------
// The trained adapter bank of the looped core
//     q_k = W h_k + U x + b + B_k (A_k h_k),  f_k = tanh(q_k)
// is exported as a self-describing canonical text artifact:
//
//     cyber-llama.loop-adapter-bank <version>
//     feature_dim <n>
//     hidden_dim <n>
//     num_classes <n>
//     n_loops <n>
//     adapter_rank <n>
//     alpha <hex-float>
//     provenance_parameters_sha256 <hex|none>
//     provenance_config_sha256 <hex|none>
//     provenance_dataset_sha256 <hex|none>
//     loop <p> a <hex-float>...
//     loop <p> b <hex-float>...
//     body_sha256 <hex>
//     bank_sha256 <hex>
//
// `body_sha256` covers every byte before its own line; `bank_sha256` covers the
// body plus the body_sha256 line. Both are recomputed on load and on every
// application: a tampered artifact is a typed RED, never silently used.
//
// Runtime application contract (deterministic, classical CPU):
//     out = h + tanh(B_p (A_p h))          for loop index p
// with a fixed accumulation order. This is the bounded residual realisation of
// the per-loop factor pair; the training objective uses the same factors inside
// the loop core pre-activation. No quantum mechanism or speedup is claimed.
//
// Failure taxonomy
// ----------------
//   NODATA:bank-empty            no bytes / empty artifact
//   NODATA:bank-missing          file does not exist or is unreadable
//   NODATA:adapter-loop-out-of-range  loop index has no trained factor pair
//   RED:bank-malformed           syntax / unknown key / non-canonical order
//   RED:bank-version             unsupported schema version
//   RED:bank-shape               dimension mismatch or invalid bounds
//   RED:bank-nonfinite           non-finite weight or input
//   RED:bank-tamper              body/bank checksum mismatch
//   RED:adapter-dim-mismatch     latent width != bank hidden_dim
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace loop_adapter {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr uint32_t kMinSupportedVersion = 1u;
inline constexpr uint32_t kMaxSupportedVersion = 1u;

inline constexpr uint32_t kMaxLoops = 16u;
inline constexpr uint32_t kMaxRank = 16u;
inline constexpr uint32_t kMaxHiddenDim = 256u;
inline constexpr uint32_t kMaxFeatureDim = 512u;
inline constexpr uint32_t kMaxClasses = 64u;
inline constexpr double kMaxAbsWeight = 1.0e12;
inline constexpr std::size_t kMaxBankBytes = 16u << 20;

enum class Status : int32_t {
    Ok = 0,
    NoData = 1,
    Red = 2,
};

const char * status_name(Status status) noexcept;
// "OBSERVED" | "NODATA:<reason>" | "RED:<reason>".
std::string status_token(Status status, const std::string & reason);

// FIPS 180-4 SHA-256, lowercase hex (self-contained clean-room).
std::string sha256_hex(std::string_view bytes);
bool is_sha256_hex(std::string_view value) noexcept;

// ---------------------------------------------------------------------------
// Bank
// ---------------------------------------------------------------------------

struct Bank {
    uint32_t schema_version = kSchemaVersion;
    uint32_t feature_dim = 0;
    uint32_t hidden_dim = 0;
    uint32_t num_classes = 0;
    uint32_t n_loops = 0;
    uint32_t adapter_rank = 0;
    double alpha = 1.0;
    // Per-loop low-rank factors: a is n_loops x rank x hidden (row-major),
    // b is n_loops x hidden x rank (row-major).
    std::vector<double> adapter_a;
    std::vector<double> adapter_b;
    // Provenance digests of the training inputs (never weights themselves).
    std::string provenance_parameters_sha256 = "none";
    std::string provenance_config_sha256 = "none";
    std::string provenance_dataset_sha256 = "none";
    // Sealed checksums. Empty until seal_bank()/deserialize_bank().
    std::string body_sha256;
    std::string bank_sha256;

    bool empty() const noexcept { return n_loops == 0; }
};

struct Report {
    Status status = Status::NoData;
    std::string token = "NODATA:uninitialized";
    std::string detail;
    Bank bank;

    bool ok() const noexcept { return status == Status::Ok; }
};

// Builds and seals a bank. Invalid shapes / non-finite weights are typed RED.
Report make_bank(uint32_t feature_dim, uint32_t hidden_dim, uint32_t num_classes,
                 uint32_t n_loops, uint32_t adapter_rank, double alpha,
                 const std::vector<double> & adapter_a,
                 const std::vector<double> & adapter_b,
                 const std::string & provenance_parameters_sha256 = "none",
                 const std::string & provenance_config_sha256 = "none",
                 const std::string & provenance_dataset_sha256 = "none");

// Fills body_sha256/bank_sha256. Returns RED:bank-shape on invalid fields.
Report seal_bank(Bank & bank);
// Recomputes both checksums and the structural invariants; never trusts the
// embedded digests. Returns RED:bank-tamper on a checksum mismatch.
Report verify_bank(const Bank & bank);

// Canonical body (every line before body_sha256) and its digest.
std::string bank_body(const Bank & bank);
std::string bank_body_sha256(const Bank & bank);
// Full canonical text including both checksum lines.
std::string serialize_bank(const Bank & bank);

// Strict parser: unknown keys, duplicate keys, wrong order, trailing bytes and
// out-of-range values are typed RED. Empty text is NODATA:bank-empty.
Report deserialize_bank(std::string_view text);

// Metadata-only canonical JSON (no weight values) for receipts.
std::string bank_receipt_json(const Bank & bank);

// ---------------------------------------------------------------------------
// File helpers (canonical text; no weights are ever logged)
// ---------------------------------------------------------------------------

// NODATA:bank-missing when the file does not exist.
Report load_bank_file(const std::string & path);
// Writes the canonical text atomically (tmp + rename).
Report save_bank_file(const std::string & path, const Bank & bank);

// ---------------------------------------------------------------------------
// Runtime application
// ---------------------------------------------------------------------------

// out = h + tanh(B_p (A_p h)), fixed accumulation order (j ascending, then k).
// Verifies the bank checksums and dimensions first; `hidden` must hold exactly
// hidden_dim finite values. loop_index >= n_loops is NODATA (no trained pair).
Report apply_adapter(const Bank & bank, uint32_t loop_index,
                     const double * hidden, std::size_t count,
                     std::vector<double> & out);
Report apply_adapter_inplace(const Bank & bank, uint32_t loop_index,
                             std::vector<double> & hidden);

}  // namespace loop_adapter
}  // namespace cyber_llama
