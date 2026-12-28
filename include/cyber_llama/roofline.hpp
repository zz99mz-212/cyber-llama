// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module roofline; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (analytical roofline cost model (standard performance formula, no external citation)).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// roofline.hpp - deterministic inference roofline / cost model (R251).
//
// CLAIM BOUNDARY (read first):
//   This is a CLASSICAL, deterministic, analytical cost model over synthetic
//   descriptors. It performs no hardware measurement, no live benchmark and no
//   learning. Every time, throughput and energy value is a MODEL output, never
//   a measurement of a real device or model. Compression and decompression are
//   ordinary data-movement primitives. No quantum algorithm, quantum device,
//   quantum speedup or physical-spacetime claim is made.
//
// Roofline:
//   attainable throughput = min(compute peak, memory peak)
//   => predicted time     = max(compute time, memory time) + launch overhead
//   arithmetic intensity  = FLOPs / bytes moved                    [FLOP/byte]
//   ridge point           = compute peak / memory peak             [FLOP/byte]
//   A workload left of the ridge is memory-bound; right of it is compute-bound.
//
// Ops (per call):
//   MatVec         one d_model x d_model projection
//   Attention      one attention block: QKV+O projections, QK and AV scores
//   Ffn            one feed-forward block (up/gate + down projections)
//   Prefill        full-model pass: layers * (Attention + Ffn) over `tokens`
//   Decode         full-model pass: layers * (Attention + Ffn) over `tokens`
//                  with an already-populated KV of `context_tokens`
//   Compression    payload compression (read io_bytes, write io_bytes/ratio)
//   Decompression  payload expansion   (read io_bytes/ratio, write io_bytes)
//
// Guards are typed:
//   missing / non-finite / invalid / unknown inputs -> NODATA:<reason>
//   over-capacity working set or caller time limit  -> RED:<reason>
// A NODATA estimate carries no numeric prediction. A RED estimate keeps the
// model numbers but is a refusal, not a pass. Nothing is ever reported GREEN.
//
// Receipts are canonical text (fixed field order, doubles as %.17g) hashed with
// a self-contained FIPS 180-4 SHA-256, lowercase hex. A digest that does not
// verify is NODATA:tampered-receipt.
//
// Integration seams (this model is a leaf, not a scheduler):
//   - scheduler / autotuner: rank candidate kernels or configurations by
//     predicted time under one hardware descriptor and pick the least time;
//   - resource planner: consume required_memory_bytes / memory_fits before
//     admission;
//   - server diagnostics: feed measured microbenchmark points to
//     roofline_calibrate and surface bottleneck, controls and typed status.
//
// Dependencies: C++17 standard library only.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace roofline {

inline constexpr uint32_t kRooflineReportVersion = 1u;

// Relative gap under which compute and memory bounds count as balanced.
inline constexpr double kRooflineBalanceTolerance = 0.05;

// Synthetic coder work: one MAC per this many payload bytes (compression and
// decompression). A modelling assumption, not a measured codec cost.
inline constexpr uint64_t kRooflineCodecBytesPerMac = 2u;

// -----------------------------------------------------------------------------
// Typed outcomes
// -----------------------------------------------------------------------------

enum class RooflineCode : int32_t {
    Ok                = 0,  // OK
    InvalidArgument   = -1,  // NODATA:invalid-argument
    MissingHardware   = -2,  // NODATA:missing-hardware
    MissingModel      = -3,  // NODATA:missing-model
    UnknownHardware   = -4,  // NODATA:unknown-hardware
    InvalidHardware   = -5,  // NODATA:invalid-hardware
    InvalidShape      = -6,  // NODATA:invalid-shape
    InvalidDtype      = -7,  // NODATA:invalid-dtype
    NonFinite         = -8,  // NODATA:non-finite
    NoData            = -9,  // NODATA:no-data
    Overflow          = -10, // NODATA:overflow
    InsufficientMemory = -11, // RED:insufficient-memory
    ComputeLimit      = -12, // RED:compute-limit
    TamperedReceipt   = -13, // NODATA:tampered-receipt
};

const char * roofline_code_name(RooflineCode code) noexcept;
const char * roofline_code_reason(RooflineCode code) noexcept;
bool roofline_code_is_red(RooflineCode code) noexcept;

// -----------------------------------------------------------------------------
// Dtype descriptor
// -----------------------------------------------------------------------------

enum class RooflineDtype : uint8_t {
    F32 = 0, F16 = 1, BF16 = 2, Q8_0 = 3, Q6_K = 4, Q5_K = 5, Q4_K = 6,
    Q4_0 = 7, Q2_K = 8, I8 = 9, Unknown = 255,
};

struct RooflineDtypeSpec {
    const char * name = "unknown";
    double bytes_per_element = 0.0;
    double bits_per_element = 0.0;
    bool quantized = false;
    bool known = false;
};

// Unknown (including out-of-range cast) dtypes return known == false.
RooflineDtypeSpec roofline_dtype_spec(RooflineDtype dtype) noexcept;

// -----------------------------------------------------------------------------
// Hardware descriptor (all values are caller-supplied MODEL inputs)
// -----------------------------------------------------------------------------

enum class RooflineHardwareKind : uint8_t { Cpu = 0, Gpu = 1, Npu = 2, Unknown = 255 };
const char * roofline_hardware_kind_name(RooflineHardwareKind kind) noexcept;

struct RooflineHardware {
    std::string name;
    RooflineHardwareKind kind = RooflineHardwareKind::Unknown;
    bool present = false;
    double compute_tflops = 0.0;      // dense peak for the modelled dtype
    double bandwidth_gbps = 0.0;      // RAM or VRAM, decimal GB/s
    double kernel_efficiency = 0.7;   // (0, 1]
    double launch_overhead_us = 0.0;  // per kernel launch
    uint64_t memory_bytes = 0;        // capacity; 0 = unknown (no capacity guard)
    double energy_pj_per_flop = 1.0;  // energy model coefficients
    double energy_pj_per_byte = 5.0;
    double energy_pj_per_launch = 2000.0;
};

// Synthetic reference points for tests and diagnostics. They are NOT
// measurements of any real device.
RooflineHardware roofline_reference_cpu();
RooflineHardware roofline_reference_gpu();

// -----------------------------------------------------------------------------
// Model descriptor
// -----------------------------------------------------------------------------

struct RooflineModel {
    std::string name;
    bool present = false;
    uint64_t layers = 32;
    uint64_t d_model = 4096;
    uint64_t d_ff = 11008;
    uint64_t n_heads = 32;
    uint64_t n_kv_heads = 8;
    uint64_t head_dim = 128;
    RooflineDtype weight_dtype = RooflineDtype::Q4_0;
    RooflineDtype activation_dtype = RooflineDtype::F16;
    RooflineDtype kv_dtype = RooflineDtype::F16;
};

// Synthetic reference model shape (not a real checkpoint).
RooflineModel roofline_reference_model();

// -----------------------------------------------------------------------------
// Workload descriptor and derived work
// -----------------------------------------------------------------------------

enum class RooflineOp : uint8_t {
    MatVec = 0, Attention = 1, Ffn = 2, Prefill = 3, Decode = 4,
    Compression = 5, Decompression = 6,
};
const char * roofline_op_name(RooflineOp op) noexcept;

struct RooflineWorkload {
    RooflineOp op = RooflineOp::MatVec;
    uint64_t batch = 1;
    uint64_t tokens = 1;          // total new tokens processed by this call
    uint64_t context_tokens = 0;  // attended KV length; 0 -> tokens
    uint64_t io_bytes = 0;        // compression/decompression payload bytes
    double compression_ratio = 4.0; // >= 1
    // Optional explicit overrides (0 = derive). Applied before byte totals.
    uint64_t macs_override = 0;
    uint64_t weight_bytes_override = 0;
    uint64_t kv_bytes_override = 0;
};

struct RooflineWork {
    RooflineCode code = RooflineCode::Ok;
    uint64_t macs = 0;
    uint64_t flops = 0;
    uint64_t weight_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t activation_bytes = 0;
    uint64_t io_bytes = 0;
    uint64_t total_bytes = 0;
    uint32_t launches = 1;
    bool valid() const noexcept { return code == RooflineCode::Ok; }
};

// Derives deterministic operation counts and bytes for one call. On a typed
// error every count stays zero and `code` says why.
RooflineWork roofline_derive_work(const RooflineModel & model,
                                 const RooflineWorkload & workload) noexcept;

// -----------------------------------------------------------------------------
// Roofline estimate
// -----------------------------------------------------------------------------

enum class RooflineBottleneck : uint8_t {
    Unknown = 0, Compute = 1, Memory = 2, Launch = 3, Balanced = 4,
};
const char * roofline_bottleneck_name(RooflineBottleneck bottleneck) noexcept;

struct RooflineEstimate {
    RooflineCode code = RooflineCode::Ok;
    RooflineOp op = RooflineOp::MatVec;
    RooflineBottleneck bottleneck = RooflineBottleneck::Unknown;
    uint64_t macs = 0;
    uint64_t flops = 0;
    uint64_t weight_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t activation_bytes = 0;
    uint64_t io_bytes = 0;
    uint64_t total_bytes = 0;
    uint32_t launches = 0;
    double arithmetic_intensity = 0.0; // FLOP/byte
    double ridge_point = 0.0;          // FLOP/byte
    double compute_time_us = 0.0;
    double memory_time_us = 0.0;
    double launch_time_us = 0.0;
    double predicted_time_us = 0.0;    // max(compute, memory) + launch
    double compute_utilization = 0.0;  // achieved / peak
    double memory_utilization = 0.0;   // achieved / peak
    double energy_pj = 0.0;
    double energy_nj = 0.0;
    double required_memory_bytes = 0.0;
    bool memory_fits = true;
};

// `time_limit_us` <= 0 disables the limit; a negative value is invalid.
RooflineEstimate roofline_estimate(const RooflineHardware & hardware,
                                  const RooflineModel & model,
                                  const RooflineWorkload & workload,
                                  double time_limit_us = 0.0);

// -----------------------------------------------------------------------------
// Canonical receipts (SHA-256, tamper-evident)
// -----------------------------------------------------------------------------

std::string roofline_estimate_canonical(const RooflineEstimate & estimate);
std::string roofline_estimate_digest(const RooflineEstimate & estimate);
bool roofline_estimate_verify(const RooflineEstimate & estimate,
                             const std::string & digest);

struct RooflineReport {
    RooflineEstimate estimate;
    std::string canonical;
    std::string digest;
};

RooflineReport roofline_make_report(const RooflineEstimate & estimate);
// Returns TamperedReceipt when the stored digest no longer matches the
// estimate, otherwise the estimate's own code.
RooflineCode roofline_report_status(const RooflineReport & report);

// -----------------------------------------------------------------------------
// Measured-vs-predicted calibration with matched naive controls
// -----------------------------------------------------------------------------
//
// Each control keeps the same launch overhead and descriptors; it only drops
// one bound: `flops-only` predicts compute time + launch, `bytes-only`
// predicts memory time + launch. The roofline control keeps both.

struct RooflineMicrobenchPoint {
    std::string label;
    RooflineWorkload workload;
    double measured_us = 0.0; // SYNTHETIC fixture, never a live benchmark here
};

struct RooflineControl {
    std::string name;
    double mean_rel_error = 0.0;
    double max_rel_error = 0.0;
};

struct RooflineCalibration {
    RooflineCode code = RooflineCode::Ok;
    uint32_t points = 0;
    uint32_t valid_points = 0;
    double tolerance = 0.25;
    double roofline_mean_rel_error = 0.0;
    double roofline_max_rel_error = 0.0;
    RooflineControl flops_only;
    RooflineControl bytes_only;
    bool roofline_within_tolerance = false;
    bool roofline_beats_flops_only = false;
    bool roofline_beats_bytes_only = false;
    bool roofline_beats_both = false;
    std::string canonical;
    std::string digest;
};

RooflineCalibration roofline_calibrate(
        const RooflineHardware & hardware,
        const RooflineModel & model,
        const std::vector<RooflineMicrobenchPoint> & points,
        double tolerance = 0.25);

bool roofline_calibration_verify(const RooflineCalibration & result,
                                const std::string & digest);

// -----------------------------------------------------------------------------
// Claim boundary helper
// -----------------------------------------------------------------------------

// "classical-cpu-deterministic-roofline-model" - no quantum claim.
const char * roofline_execution_class() noexcept;

} // namespace roofline
} // namespace cyber_llama
