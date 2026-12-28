#pragma once

// -----------------------------------------------------------------------------
// multi_timescale_loop.hpp - deterministic multi-timescale latent-memory loop.
//
// CLAIM BOUNDARY (read this first):
//   This is a purely CLASSICAL CPU numerical prototype written in C++17. It
//   owns no threads, performs no I/O, calls no model and touches neither the
//   llama.cpp KV cache nor the C ABI. "Floquet" and "phase locking" here name
//   ordinary classical periodically-driven oscillator mathematics used as a
//   dispatch cadence. They are NOT evidence of a time crystal, a quantum
//   phase, plasma computing or any quantum/thermodynamic speedup. Every
//   fixture in the test is SYNTHETIC.
//
// Architecture sketch (all quantities bounded and deterministic):
//
//   hidden state h in R^d  (fast timescale)
//   associative memory M in R^{m x m}, m = d/2  (slow timescale)
//
//   For each input token x and each outer loop l = 0..L-1:
//     1. a multi-frequency phase feature vector
//            e_j = cos/sin(2*pi*(f_k*l/L + (t+1)/token_period) + phi_k)
//        (fixed rational frequencies f_k, deterministic phases phi_k) sets
//            - the fast step size (bounded scale),
//            - the memory write gate,
//            - the memory read gate,
//            - the selected diagonal adapter from a small adapter bank.
//     2. inner passes p = 0..I-1 run the fast recurrence
//            h <- (1-a) h + a tanh(W_rec D_a h + W_in x + b)
//        with a in (0,1] and D_a a bounded diagonal adapter.
//     3. a classical Floquet-like subharmonic cadence (macro tick when
//        l mod K == 0) decides whether the slow memory may be written. This is
//        a periodic k:1 cadence, not a physical time crystal.
//     4. the slow memory performs a gated linear-associative fast-weight
//            write:  M <- gamma M + eta g_w v k^T      (bounded Frobenius norm)
//            read :  r <- M q,  h_value <- h_value + g_r r
//        with k the key channel, v the value channel and q an optional
//        key/query projection channel.
//
//   Every token is a transaction: on a non-finite or over-norm intermediate the
//   hidden state and memory are rolled back to the token snapshot and the run
//   returns a typed status. A work budget and a residual threshold halt the
//   loop early without pretending the work happened.
//
//   The receipt is canonical text over the configuration, the token stream, the
//   final state/memory and every counter, sealed with a clean-room SHA-256.
//
// Controls are first-class configuration: phase mode Off/Static/MultiFrequency,
// memory on/off and the subharmonic cadence on/off give the matched ablations
// used by the test (full, memory-only, phase-only, no-memory/plain, and the
// intermediate memory+cadence arm).
// -----------------------------------------------------------------------------

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace mtl {

// Internal prototype version. This is not the libllama C ABI version.
constexpr uint32_t kPrototypeVersion = 1;

// Hard bounds that keep every run bounded and allocation overflow-free.
constexpr uint32_t kMaxDim          = 512;
constexpr uint32_t kMaxLoops        = 64;
constexpr uint32_t kMaxInnerPasses  = 32;
constexpr uint32_t kMaxAdapters     = 16;
constexpr uint32_t kMaxHarmonics    = 5;

// One-line, test-checkable claim boundary.
const char * boundary_notice() noexcept;

// -----------------------------------------------------------------------------
// 1. Typed status vocabulary
// -----------------------------------------------------------------------------

enum class Status : int32_t {
    Ok              = 0,
    InvalidArgument = -1, // RED: bad configuration or token
    NonFinite       = -2, // RED: NaN/Inf escaped a guarded step
    ShapeMismatch   = -3, // RED: token width != dim
    BudgetExceeded  = -4, // work budget halted the loop early (partial state)
    GuardTripped    = -5, // RED: norm/finiteness guard rolled the token back
    Tampered        = -6, // RED: receipt digest mismatch
    NoData          = -7, // NODATA: empty sequence
};

const char * status_name(Status status) noexcept;
// "OK", "RED:<reason>" or "NODATA:<reason>".
const char * status_tag(Status status) noexcept;

// -----------------------------------------------------------------------------
// 2. Phase modes and configuration
// -----------------------------------------------------------------------------

enum class PhaseMode : int32_t {
    Off            = 0, // e = 0: no phase conditioning (matched control)
    Static         = 1, // e fixed at the l=0,t=0 feature: phase parameters, no variation
    MultiFrequency = 2, // e varies with loop index and token index
};

const char * phase_mode_name(PhaseMode mode) noexcept;

struct Config {
    uint32_t dim            = 64; // even, [8, kMaxDim]; memory is (dim/2)^2
    uint32_t n_loops        = 6;  // outer loops per token, [1, kMaxLoops]
    uint32_t inner_passes   = 3;  // fast recurrence passes per loop, [1, kMaxInnerPasses]
    uint32_t n_adapters     = 4;  // diagonal adapter bank, [1, kMaxAdapters]
    uint32_t phase_harmonics = 3; // [0, kMaxHarmonics] sin/cos pairs
    uint32_t token_period   = 4;  // phase advance per token, >= 1

    double fast_step        = 0.35; // a in (0,1]
    double mem_decay        = 0.98; // gamma in (0,1]
    double mem_write_gain   = 0.6;  // eta >= 0
    double mem_read_gain    = 0.5;  // g_r >= 0
    double mem_max_norm     = 64.0; // Frobenius bound of M, > 0
    double mem_read_max_norm = 32.0; // L2 bound of one memory read vector, > 0
    double state_max_norm   = 64.0; // L2 bound of h, > 0
    double residual_tol     = 0.0;  // 0 disables residual early halt
    uint32_t max_residual_halts = 2;
    uint64_t budget_work_units  = 0; // 0 = unlimited
    bool     fill_budget        = false; // spend leftover budget on extra core passes

    bool      enable_memory  = true;
    PhaseMode phase_mode     = PhaseMode::MultiFrequency;
    bool      enable_floquet = true; // subharmonic write cadence
    uint32_t  floquet_subharmonic = 2; // K, [1, kMaxLoops]
    bool      use_query_channel   = true; // q = P_q k instead of q = k
    bool      normalize_keys      = true;

    uint64_t seed = 0x9e3779b97f4a7c15ULL;
};

// Validates fail-closed. On failure returns a negative Status and, when
// `reason` is non-null, a stable short reason token.
Status validate_config(const Config & config, std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// 3. Receipt
// -----------------------------------------------------------------------------

struct Receipt {
    Status      status      = Status::Ok;
    std::string reason;
    bool        rolled_back = false;
    bool        memory_enabled = false;
    bool        phase_enabled  = false;
    bool        floquet_enabled = false;

    uint64_t work_units       = 0;
    uint32_t tokens           = 0;
    uint32_t loops_run        = 0;
    uint32_t inner_passes_run = 0;
    uint32_t memory_writes    = 0;
    uint32_t memory_reads     = 0;
    uint32_t memory_clips     = 0;
    uint32_t read_clips       = 0;
    uint32_t guard_trips      = 0;
    uint32_t budget_halts     = 0;
    uint32_t residual_halts   = 0;

    double final_residual = 0.0;
    double memory_norm    = 0.0;
    double state_norm     = 0.0;

    // Canonical text that was hashed, and its lowercase SHA-256 hex digest.
    std::string canonical_bytes;
    std::string sha256;

    bool ok() const noexcept { return status == Status::Ok; }
};

// Recomputes SHA-256 over canonical_bytes and compares it with sha256.
bool verify_receipt(const Receipt & receipt) noexcept;

// -----------------------------------------------------------------------------
// 4. Deterministic helpers
// -----------------------------------------------------------------------------

// Self-contained clean-room SHA-256, lowercase 64-char hex.
std::string sha256_hex(std::string_view data);

// Deterministic +/-1 synthetic pattern of length dim (the task fixture
// generator; no model weights are derived from it).
std::vector<double> pattern_vector(uint32_t dim, uint64_t seed, uint32_t id);

// -----------------------------------------------------------------------------
// 5. Engine
// -----------------------------------------------------------------------------

struct RunResult {
    Status              status = Status::Ok;
    std::string         reason;
    std::vector<double> output; // final hidden state (value half carries recall)
    std::vector<double> read;   // last memory read vector (empty without memory)
    Receipt             receipt;
};

class Engine {
public:
    explicit Engine(const Config & config);

    const Config & config() const noexcept { return config_; }
    bool valid() const noexcept { return config_ok_; }
    const std::string & invalid_reason() const noexcept { return config_reason_; }

    // Clears hidden state, memory and the token clock. Keeps the weights.
    void reset();

    // Processes the token stream as one transaction stream. Each token must
    // have exactly config().dim finite entries.
    RunResult run(const std::vector<std::vector<double>> & tokens);

    const std::vector<double> & hidden() const noexcept { return h_; }
    const std::vector<double> & memory() const noexcept { return memory_; }
    const std::vector<double> & last_read() const noexcept { return last_read_; }
    uint64_t work_units() const noexcept { return work_units_; }

private:
    bool charge(uint64_t cost);
    void init_weights();
    void phase_features(uint32_t loop, uint32_t token, std::vector<double> & out) const;
    double sigmoid(double x) noexcept;
    void core_pass(const std::vector<double> & x, uint32_t adapter, double step, double scale);
    // Returns true when the bounded read-norm clip was applied.
    bool memory_read(const std::vector<double> & query, double gate);
    // Returns true when the bounded-norm clip was applied.
    bool memory_write(const std::vector<double> & key, const std::vector<double> & value,
                      double gate);
    // Spends leftover work budget on extra fast passes; returns passes run.
    uint32_t spend_remaining_budget(const std::vector<double> & last_token);
    void seal_receipt(Receipt & receipt, uint64_t token_fingerprint) const;

    Config config_;
    bool   config_ok_ = true;
    std::string config_reason_;

    uint32_t d_       = 0;
    uint32_t half_    = 0;
    uint32_t harm_    = 0;
    uint32_t n_adap_  = 0;

    std::vector<double> W_rec_; // d x d
    std::vector<double> W_in_;  // d x d
    std::vector<double> bias_;  // d
    std::vector<double> P_k_;   // half x half
    std::vector<double> P_q_;   // half x half (= P_k^T)
    std::vector<double> adapter_; // n_adap x d diagonal scales
    std::vector<double> phase_phi_;    // harmonics
    std::vector<double> w_write_, w_read_, w_scale_, w_adapter_; // phase weights
    double b_write_ = 0.0;
    double b_read_  = 0.0;

    std::vector<double> h_;         // d
    std::vector<double> memory_;    // half x half, row-major
    std::vector<double> last_read_; // half
    std::vector<double> scratch_;   // d

    uint64_t work_units_ = 0;
    uint64_t run_work_   = 0;
    uint32_t token_tick_ = 0;
};

// Convenience wrapper: constructs an Engine from config and runs the tokens.
RunResult run_sequence(const Config & config, const std::vector<std::vector<double>> & tokens);

} // namespace mtl
} // namespace cyber_llama
