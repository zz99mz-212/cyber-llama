// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module weight_codec; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Unit test for the cyber-llama weight codec prototype (R164).
// All matrices are SYNTHETIC. Classical CPU only; no quantum claim.

#include "cyber_llama/weight_codec.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace cyber_llama::weight_codec;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,        \
                         #cond);                                               \
            ++g_failures;                                                      \
        }                                                                      \
    } while (false)

#define CHECK_NEAR(actual, expected, tolerance)                                 \
    do {                                                                       \
        const double check_a = static_cast<double>(actual);                    \
        const double check_b = static_cast<double>(expected);                  \
        const double check_t = static_cast<double>(tolerance);                 \
        if (!(std::fabs(check_a - check_b) <= check_t)) {                       \
            std::fprintf(stderr,                                                \
                         "FAIL %s:%d: %s=%.17g not near %.17g (tol %.3g)\n",    \
                         __FILE__, __LINE__, #actual, check_a, check_b,         \
                         check_t);                                             \
            ++g_failures;                                                      \
        }                                                                      \
    } while (false)

struct Rng {
    uint64_t state;

    explicit Rng(uint64_t seed)
        : state(seed == 0u ? 0x9e3779b97f4a7c15ull : seed) {}

    uint64_t next() {
        uint64_t x = state;
        x ^= x << 13u;
        x ^= x >> 7u;
        x ^= x << 17u;
        state = x;
        return x;
    }

    // Uniform in [0,1).
    double uniform() {
        return static_cast<double>(next() >> 11u) *
               (1.0 / 9007199254740992.0);
    }

    double symmetric() { return 2.0 * uniform() - 1.0; }
};

TensorDesc make_desc(uint32_t rows, uint32_t cols) {
    return TensorDesc{rows, cols, DType::F32, true};
}

std::vector<float> random_matrix(uint32_t rows, uint32_t cols, uint64_t seed) {
    Rng rng(seed);
    std::vector<float> out(static_cast<size_t>(rows) * cols, 0.0f);
    for (float & value : out) {
        value = static_cast<float>(rng.symmetric());
    }
    return out;
}

// Two planted rank-1 components plus a small deterministic ripple.
std::vector<float> structured_matrix(uint32_t rows, uint32_t cols) {
    std::vector<float> out(static_cast<size_t>(rows) * cols, 0.0f);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            const double u1 = std::sin(0.31 * i + 0.1);
            const double v1 = std::cos(0.23 * j);
            const double u2 = std::cos(0.17 * i);
            const double v2 = std::sin(0.29 * j + 0.4);
            out[static_cast<size_t>(i) * cols + j] =
                static_cast<float>(1.5 * u1 * v1 + 0.7 * u2 * v2);
        }
    }
    return out;
}

std::vector<float> outlier_matrix(uint32_t rows, uint32_t cols, uint64_t seed) {
    std::vector<float> out = random_matrix(rows, cols, seed);
    for (float & value : out) {
        value *= 0.1f;
    }
    out[3] = 50.0f;
    return out;
}

// ---------------------------------------------------------------------------
// Descriptor and status surface
// ---------------------------------------------------------------------------

void test_descriptor_guards() {
    CHECK(element_count(make_desc(3, 5)) == 15u);
    CHECK(element_count(make_desc(0, 5)) == 0u);
    CHECK(element_count(TensorDesc{0xFFFFFFFFu, 0xFFFFFFFFu, DType::F32, true}) >
          0u);

    CHECK(validate_tensor_desc(make_desc(4, 4)) == Status::Ok);
    CHECK(validate_tensor_desc(make_desc(0, 4)) == Status::NoDataEmptyTensor);
    CHECK(validate_tensor_desc(make_desc(4, 0)) == Status::NoDataEmptyTensor);
    CHECK(validate_tensor_desc(TensorDesc{2, 2, DType::F32, false}) ==
          Status::NoDataInvalidConfig);
    CHECK(validate_tensor_desc(TensorDesc{2, 2, DType::F16, true}) ==
          Status::NoDataUnsupportedDtype);
    CHECK(validate_tensor_desc(
              TensorDesc{0xFFFFFFFFu, 0xFFFFFFFFu, DType::F32, true}) ==
          Status::NoDataShapeOverflow);

    CHECK(std::string(dtype_name(DType::F32)) == "f32");
    CHECK(std::string(dtype_name(DType::F16)) == "f16");
    CHECK(std::string(dtype_name(DType::BF16)) == "bf16");
    CHECK(dtype_element_size(DType::F32) == 4u);
    CHECK(dtype_element_size(DType::F16) == 2u);

    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(scope_note()).find("SYNTHETIC") != std::string::npos);
    CHECK(std::string(scope_note()).find("no quantum") != std::string::npos);

    CHECK(status_is_ok(Status::Ok));
    CHECK(status_is_red(Status::RedErrorBudget));
    CHECK(status_is_nodata(Status::NoDataInvalidConfig));
    CHECK(!status_is_nodata(Status::Ok));
    CHECK(std::string(status_token(Status::Ok)) == "OK");
    CHECK(std::string(status_token(Status::RedErrorBudget)) ==
          "RED:error-budget");
    CHECK(std::string(status_token(Status::NoDataChecksumMismatch)) ==
          "NODATA:checksum-mismatch");
}

// ---------------------------------------------------------------------------
// Quantization quality, packing and guards
// ---------------------------------------------------------------------------

void test_quant_roundtrip_and_monotonic() {
    const uint32_t rows = 16;
    const uint32_t cols = 12;
    const TensorDesc desc = make_desc(rows, cols);
    const std::vector<float> data = random_matrix(rows, cols, 0xC0FFEEu);

    BlockQuantConfig cfg8;
    cfg8.bits = 8;
    cfg8.scheme = QuantScheme::Symmetric;
    cfg8.block_size = 16;
    QuantizedTensor q8;
    CHECK(quantize(desc, data.data(), data.size(), cfg8, &q8, nullptr) ==
          Status::Ok);
    CHECK(q8.num_blocks == 12u);
    CHECK(q8.scales.size() == 12u);
    CHECK(q8.zeros.empty());
    CHECK(q8.packed.size() == data.size());
    std::vector<float> d8;
    CHECK(dequantize(q8, &d8, nullptr) == Status::Ok);
    CHECK(d8.size() == data.size());
    ErrorMetrics m8;
    CHECK(compute_error_metrics(data.data(), d8.data(), data.size(), &m8,
                                nullptr) == Status::Ok);
    CHECK(m8.compared == data.size());
    CHECK(m8.relative_frobenius < 0.02);
    CHECK(m8.mae >= 0.0 && m8.max_abs >= m8.mae);
    CHECK(m8.finite);

    BlockQuantConfig cfg4 = cfg8;
    cfg4.bits = 4;
    QuantizedTensor q4;
    CHECK(quantize(desc, data.data(), data.size(), cfg4, &q4, nullptr) ==
          Status::Ok);
    CHECK(q4.packed.size() == (data.size() + 1u) / 2u);
    std::vector<float> d4;
    CHECK(dequantize(q4, &d4, nullptr) == Status::Ok);
    ErrorMetrics m4;
    CHECK(compute_error_metrics(data.data(), d4.data(), data.size(), &m4,
                                nullptr) == Status::Ok);
    CHECK(m4.relative_frobenius < 0.2);
    // More bits must not be worse on the same synthetic matrix.
    CHECK(m8.relative_frobenius <= m4.relative_frobenius + 1.0e-12);

    BlockQuantConfig asym8 = cfg8;
    asym8.scheme = QuantScheme::Asymmetric;
    asym8.block_size = 7; // last block is partial
    QuantizedTensor qa;
    CHECK(quantize(desc, data.data(), data.size(), asym8, &qa, nullptr) ==
          Status::Ok);
    CHECK(qa.num_blocks == (data.size() + 6u) / 7u);
    CHECK(qa.zeros.size() == qa.num_blocks);
    std::vector<float> da;
    CHECK(dequantize(qa, &da, nullptr) == Status::Ok);
    ErrorMetrics ma;
    CHECK(compute_error_metrics(data.data(), da.data(), data.size(), &ma,
                                nullptr) == Status::Ok);
    CHECK(ma.relative_frobenius < 0.02);

    BlockQuantConfig asym4 = asym8;
    asym4.bits = 4;
    QuantizedTensor qa4;
    CHECK(quantize(desc, data.data(), data.size(), asym4, &qa4, nullptr) ==
          Status::Ok);
    std::vector<float> da4;
    CHECK(dequantize(qa4, &da4, nullptr) == Status::Ok);
    ErrorMetrics ma4;
    CHECK(compute_error_metrics(data.data(), da4.data(), data.size(), &ma4,
                                nullptr) == Status::Ok);
    CHECK(ma4.relative_frobenius < 0.2);

    // High-bit control: per-element int8 should be near-lossless.
    BlockQuantConfig per_element = cfg8;
    per_element.block_size = 1;
    QuantizedTensor qpe;
    CHECK(quantize(desc, data.data(), data.size(), per_element, &qpe, nullptr) ==
          Status::Ok);
    std::vector<float> dpe;
    CHECK(dequantize(qpe, &dpe, nullptr) == Status::Ok);
    ErrorMetrics mpe;
    CHECK(compute_error_metrics(data.data(), dpe.data(), data.size(), &mpe,
                                nullptr) == Status::Ok);
    CHECK(mpe.relative_frobenius < 0.01);

    // 4-bit packing is low nibble first: code 8 (zero) -> 0x88.
    const std::vector<float> zeros4(4, 0.0f);
    QuantizedTensor qz;
    CHECK(quantize(make_desc(1, 4), zeros4.data(), zeros4.size(), cfg4, &qz,
                   nullptr) == Status::Ok);
    CHECK(qz.packed.size() == 2u);
    CHECK(qz.packed[0] == 0x88u);
    CHECK(qz.packed[1] == 0x88u);

    // Constant and all-zero blocks stay finite and accurate.
    const std::vector<float> constant(9, 0.25f);
    for (QuantScheme scheme : {QuantScheme::Symmetric,
                               QuantScheme::Asymmetric}) {
        for (uint32_t bits : {4u, 8u}) {
            BlockQuantConfig cfg;
            cfg.bits = bits;
            cfg.scheme = scheme;
            cfg.block_size = 4;
            QuantizedTensor qc;
            CHECK(quantize(make_desc(3, 3), constant.data(), constant.size(),
                           cfg, &qc, nullptr) == Status::Ok);
            std::vector<float> dc;
            CHECK(dequantize(qc, &dc, nullptr) == Status::Ok);
            for (float value : dc) {
                CHECK_NEAR(value, 0.25, 1.0e-6);
            }
        }
    }
    const std::vector<float> zero_block(8, 0.0f);
    QuantizedTensor qzero;
    CHECK(quantize(make_desc(2, 4), zero_block.data(), zero_block.size(), cfg4,
                   &qzero, nullptr) == Status::Ok);
    std::vector<float> dzero;
    CHECK(dequantize(qzero, &dzero, nullptr) == Status::Ok);
    for (float value : dzero) {
        CHECK(value == 0.0f);
    }
}

void test_quant_guards() {
    const TensorDesc desc = make_desc(4, 4);
    const std::vector<float> data(16, 0.5f);
    QuantizedTensor out;

    BlockQuantConfig bad;
    bad.bits = 3;
    CHECK(quantize(desc, data.data(), data.size(), bad, &out, nullptr) ==
          Status::NoDataInvalidConfig);
    bad.bits = 8;
    bad.block_size = 0;
    CHECK(quantize(desc, data.data(), data.size(), bad, &out, nullptr) ==
          Status::NoDataInvalidConfig);
    bad.block_size = kHardMaxBlockSize + 1u;
    CHECK(quantize(desc, data.data(), data.size(), bad, &out, nullptr) ==
          Status::NoDataInvalidConfig);
    bad.block_size = 4;
    bad.scheme = static_cast<QuantScheme>(42);
    CHECK(quantize(desc, data.data(), data.size(), bad, &out, nullptr) ==
          Status::NoDataInvalidConfig);

    BlockQuantConfig ok;
    CHECK(quantize(make_desc(0, 4), data.data(), 0, ok, &out, nullptr) ==
          Status::NoDataEmptyTensor);
    CHECK(quantize(desc, data.data(), 15, ok, &out, nullptr) ==
          Status::NoDataInvalidShape);
    CHECK(quantize(desc, nullptr, data.size(), ok, &out, nullptr) ==
          Status::NoDataNullBuffer);
    CHECK(quantize(TensorDesc{4, 4, DType::F16, true}, data.data(), data.size(),
                   ok, &out, nullptr) == Status::NoDataUnsupportedDtype);

    std::vector<float> nonfinite = data;
    nonfinite[5] = std::numeric_limits<float>::quiet_NaN();
    CHECK(quantize(desc, nonfinite.data(), nonfinite.size(), ok, &out,
                   nullptr) == Status::NoDataNonFinite);

    // Asymmetric int4 over the full float range cannot represent its clamped
    // zero-point extent without exceeding FLT_MAX.
    const std::vector<float> extreme = {
        std::numeric_limits<float>::max(),
        -std::numeric_limits<float>::max()};
    BlockQuantConfig asym4;
    asym4.bits = 4;
    asym4.scheme = QuantScheme::Asymmetric;
    asym4.block_size = 2;
    CHECK(quantize(make_desc(1, 2), extreme.data(), extreme.size(), asym4, &out,
                   nullptr) == Status::NoDataOverflow);

    // Structural corruption of a valid container is rejected on dequant.
    QuantizedTensor valid;
    CHECK(quantize(desc, data.data(), data.size(), ok, &valid, nullptr) ==
          Status::Ok);
    std::vector<float> dequantized;

    QuantizedTensor corrupt = valid;
    corrupt.packed.pop_back();
    CHECK(dequantize(corrupt, &dequantized, nullptr) ==
          Status::NoDataInvalidHeader);
    corrupt = valid;
    corrupt.scales[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(dequantize(corrupt, &dequantized, nullptr) ==
          Status::NoDataInvalidHeader);
    corrupt = valid;
    corrupt.num_blocks += 1u;
    CHECK(dequantize(corrupt, &dequantized, nullptr) ==
          Status::NoDataInvalidHeader);
    corrupt = valid;
    corrupt.desc.rows += 1u;
    CHECK(dequantize(corrupt, &dequantized, nullptr) ==
          Status::NoDataInvalidHeader);
    corrupt = valid;
    corrupt.zeros.push_back(0);
    CHECK(dequantize(corrupt, &dequantized, nullptr) ==
          Status::NoDataInvalidHeader);
    CHECK(quantized_encoded_bytes(corrupt) == 0u);

    CHECK(dequantize(valid, nullptr, nullptr) == Status::NoDataNullBuffer);
}

// ---------------------------------------------------------------------------
// Serialization, checksums and memory accounting
// ---------------------------------------------------------------------------

void test_serialization_and_tamper() {
    const TensorDesc desc = make_desc(8, 6);
    const std::vector<float> data = outlier_matrix(8, 6, 0xBADC0DEu);
    BlockQuantConfig cfg;
    cfg.bits = 4;
    cfg.scheme = QuantScheme::Asymmetric;
    cfg.block_size = 8;
    QuantizedTensor original;
    CHECK(quantize(desc, data.data(), data.size(), cfg, &original, nullptr) ==
          Status::Ok);

    std::vector<uint8_t> blob;
    CHECK(serialize_quantized(original, &blob, nullptr) == Status::Ok);
    CHECK(blob.size() == quantized_encoded_bytes(original));
    CHECK(blob.size() > kHeaderBytes);
    CHECK(blob[0] == 'C' && blob[1] == 'Y' && blob[2] == 'W' && blob[3] == 'C');
    CHECK((static_cast<uint32_t>(blob[4]) |
           (static_cast<uint32_t>(blob[5]) << 8u)) == kSchemaVersion);

    QuantizedTensor parsed;
    CHECK(parse_quantized(blob.data(), blob.size(), &parsed, nullptr) ==
          Status::Ok);
    CHECK(parsed.desc.rows == original.desc.rows);
    CHECK(parsed.desc.cols == original.desc.cols);
    CHECK(parsed.bits == original.bits);
    CHECK(parsed.scheme == original.scheme);
    CHECK(parsed.block_size == original.block_size);
    CHECK(parsed.num_blocks == original.num_blocks);
    CHECK(parsed.scales == original.scales);
    CHECK(parsed.zeros == original.zeros);
    CHECK(parsed.packed == original.packed);
    std::vector<uint8_t> reserialized;
    CHECK(serialize_quantized(parsed, &reserialized, nullptr) == Status::Ok);
    CHECK(reserialized == blob);

    std::vector<uint8_t> truncated = blob;
    truncated.resize(truncated.size() - 1u);
    CHECK(parse_quantized(truncated.data(), truncated.size(), &parsed, nullptr) ==
          Status::NoDataTruncated);
    std::vector<uint8_t> too_short = blob;
    too_short.resize(10);
    CHECK(parse_quantized(too_short.data(), too_short.size(), &parsed, nullptr) ==
          Status::NoDataTruncated);
    std::vector<uint8_t> extended = blob;
    extended.push_back(0u);
    CHECK(parse_quantized(extended.data(), extended.size(), &parsed, nullptr) ==
          Status::NoDataInvalidHeader);
    std::vector<uint8_t> bad_magic = blob;
    bad_magic[0] = 'X';
    CHECK(parse_quantized(bad_magic.data(), bad_magic.size(), &parsed, nullptr) ==
          Status::NoDataInvalidHeader);
    std::vector<uint8_t> bad_version = blob;
    bad_version[4] = 2u;
    CHECK(parse_quantized(bad_version.data(), bad_version.size(), &parsed,
                          nullptr) == Status::NoDataInvalidHeader);
    std::vector<uint8_t> header_tamper = blob;
    header_tamper[16] ^= 0x01u; // rows
    CHECK(parse_quantized(header_tamper.data(), header_tamper.size(), &parsed,
                          nullptr) == Status::NoDataChecksumMismatch);
    std::vector<uint8_t> payload_tamper = blob;
    payload_tamper.back() ^= 0xFFu;
    CHECK(parse_quantized(payload_tamper.data(), payload_tamper.size(), &parsed,
                          nullptr) == Status::NoDataChecksumMismatch);
    CHECK(parse_quantized(nullptr, 0, &parsed, nullptr) ==
          Status::NoDataNullBuffer);

    // Determinism: repeated encoding is byte-identical.
    QuantizedTensor again;
    CHECK(quantize(desc, data.data(), data.size(), cfg, &again, nullptr) ==
          Status::Ok);
    std::vector<uint8_t> blob_again;
    CHECK(serialize_quantized(again, &blob_again, nullptr) == Status::Ok);
    CHECK(blob_again == blob);
    CHECK(again.scales == original.scales);
    CHECK(again.packed == original.packed);

    // Memory ratio is the actual encoded size, not a nominal bit count.
    const MemoryReport mem = quantized_memory(original);
    CHECK(mem.raw_bytes == data.size() * 4u);
    CHECK(mem.compressed_bytes == blob.size());
    CHECK_NEAR(mem.ratio,
               static_cast<double>(blob.size()) /
                   static_cast<double>(data.size() * 4u),
               1.0e-12);
    CHECK(mem.ratio < 0.75);
    CHECK_NEAR(mem.bits_per_weight,
               static_cast<double>(blob.size()) * 8.0 /
                   static_cast<double>(data.size()),
               1.0e-12);

    BlockQuantConfig int8 = cfg;
    int8.bits = 8;
    int8.scheme = QuantScheme::Symmetric;
    QuantizedTensor q8;
    CHECK(quantize(desc, data.data(), data.size(), int8, &q8, nullptr) ==
          Status::Ok);
    std::vector<uint8_t> blob8;
    CHECK(serialize_quantized(q8, &blob8, nullptr) == Status::Ok);
    CHECK(q8.packed.size() > original.packed.size()); // int4 payload is smaller

    QuantizedTensor broken = original;
    broken.packed.pop_back();
    std::vector<uint8_t> unused;
    CHECK(serialize_quantized(broken, &unused, nullptr) ==
          Status::NoDataInvalidHeader);
}

// ---------------------------------------------------------------------------
// Low-rank approximation
// ---------------------------------------------------------------------------

void test_low_rank_structured() {
    const uint32_t rows = 12;
    const uint32_t cols = 10;
    const TensorDesc desc = make_desc(rows, cols);
    const std::vector<float> data = structured_matrix(rows, cols);

    LowRankConfig cfg;
    cfg.max_rank = 6;
    cfg.error_budget = 1.0e-4;
    cfg.max_sweeps = 50;
    cfg.jacobi_tolerance = 1.0e-14;
    LowRankApprox approx;
    CHECK(low_rank_approximate(desc, data.data(), data.size(), cfg, &approx,
                               nullptr) == Status::Ok);
    CHECK(approx.status == Status::Ok);
    CHECK(approx.budget_met);
    CHECK(approx.rank >= 1u && approx.rank <= 2u);
    CHECK(approx.singular_values.size() == std::min(rows, cols));
    CHECK(approx.u.size() == static_cast<size_t>(rows) * approx.rank);
    CHECK(approx.vt.size() == static_cast<size_t>(cols) * approx.rank);
    CHECK(approx.metrics.relative_frobenius < 1.0e-4);
    for (size_t i = 1; i < approx.singular_values.size(); ++i) {
        CHECK(approx.singular_values[i] <= approx.singular_values[i - 1] + 1e-12);
    }
    CHECK(approx.converged);

    std::vector<float> reconstruction;
    CHECK(reconstruct_low_rank(approx, &reconstruction, nullptr) == Status::Ok);
    ErrorMetrics metrics;
    CHECK(compute_error_metrics(data.data(), reconstruction.data(), data.size(),
                                &metrics, nullptr) == Status::Ok);
    CHECK(metrics.relative_frobenius < 1.0e-4);

    // Pure rank-1 outer product is captured by rank 1.
    std::vector<float> rank1(static_cast<size_t>(rows) * cols, 0.0f);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            rank1[static_cast<size_t>(i) * cols + j] =
                static_cast<float>((0.5 + 0.1 * i) * std::cos(0.2 * j));
        }
    }
    LowRankConfig rank1_cfg = cfg;
    rank1_cfg.error_budget = 1.0e-6;
    LowRankApprox rank1_approx;
    CHECK(low_rank_approximate(desc, rank1.data(), rank1.size(), rank1_cfg,
                               &rank1_approx, nullptr) == Status::Ok);
    CHECK(rank1_approx.rank == 1u);
    CHECK(rank1_approx.metrics.relative_frobenius < 1.0e-6);

    // Too-small rank budget is an explicit RED, not silent success.
    LowRankConfig tight = cfg;
    tight.max_rank = 1;
    tight.error_budget = 1.0e-6;
    LowRankApprox red;
    CHECK(low_rank_approximate(desc, data.data(), data.size(), tight, &red,
                               nullptr) == Status::RedErrorBudget);
    CHECK(status_is_red(red.status));
    CHECK(!red.budget_met);
    CHECK(red.rank == 1u);
    CHECK(red.reason == "RED:error-budget");

    // Budget 1.0 admits rank 0 (the zero approximation).
    LowRankConfig loose = cfg;
    loose.error_budget = 1.0;
    LowRankApprox zero_rank;
    CHECK(low_rank_approximate(desc, data.data(), data.size(), loose,
                               &zero_rank, nullptr) == Status::Ok);
    CHECK(zero_rank.rank == 0u);
    CHECK(zero_rank.u.empty());
    CHECK(zero_rank.vt.empty());
    std::vector<float> zero_reconstruction;
    CHECK(reconstruct_low_rank(zero_rank, &zero_reconstruction, nullptr) ==
          Status::Ok);
    for (float value : zero_reconstruction) {
        CHECK(value == 0.0f);
    }

    // Zero matrix: rank 0 meets any budget.
    const std::vector<float> zeros(static_cast<size_t>(rows) * cols, 0.0f);
    LowRankApprox zero_matrix;
    CHECK(low_rank_approximate(desc, zeros.data(), zeros.size(), cfg,
                               &zero_matrix, nullptr) == Status::Ok);
    CHECK(zero_matrix.rank == 0u);

    // Wide and tall shapes exercise both Gram branches.
    const std::vector<float> wide = structured_matrix(3, 8);
    const std::vector<float> tall = structured_matrix(8, 3);
    LowRankConfig small = cfg;
    small.max_rank = 3;
    LowRankApprox wide_approx;
    CHECK(low_rank_approximate(make_desc(3, 8), wide.data(), wide.size(), small,
                               &wide_approx, nullptr) == Status::Ok);
    CHECK(wide_approx.u.size() ==
          static_cast<size_t>(3) * wide_approx.rank);
    CHECK(wide_approx.vt.size() ==
          static_cast<size_t>(8) * wide_approx.rank);
    LowRankApprox tall_approx;
    CHECK(low_rank_approximate(make_desc(8, 3), tall.data(), tall.size(), small,
                               &tall_approx, nullptr) == Status::Ok);
    CHECK(tall_approx.u.size() ==
          static_cast<size_t>(8) * tall_approx.rank);
    CHECK(tall_approx.vt.size() ==
          static_cast<size_t>(3) * tall_approx.rank);

    // Ranking beyond the smaller dimension clamps to k.
    LowRankConfig huge = cfg;
    huge.max_rank = 50;
    huge.error_budget = 0.0;
    LowRankApprox clamped;
    const Status clamped_status =
        low_rank_approximate(desc, data.data(), data.size(), huge, &clamped,
                             nullptr);
    CHECK(clamped_status == Status::Ok ||
          clamped_status == Status::RedErrorBudget);
    CHECK(clamped.rank <= std::min(rows, cols));
    CHECK(clamped.u.size() == static_cast<size_t>(rows) * clamped.rank);
    CHECK(clamped.vt.size() == static_cast<size_t>(cols) * clamped.rank);

    // Memory report for the low-rank factors.
    const MemoryReport mem = low_rank_memory(approx);
    CHECK(mem.raw_bytes == data.size() * 4u);
    CHECK(mem.compressed_bytes ==
          static_cast<uint64_t>(kHeaderBytes) +
              static_cast<uint64_t>(approx.rank) * (rows + cols + 1u) * 4u);
    CHECK(mem.ratio > 0.0 && mem.ratio < 1.0);
}

void test_low_rank_monotonic_and_guards() {
    const TensorDesc desc = make_desc(10, 8);
    const std::vector<float> data = random_matrix(10, 8, 0x12345678u);
    LowRankConfig cfg;
    cfg.error_budget = 0.0; // force the requested rank
    cfg.max_sweeps = 40;
    cfg.jacobi_tolerance = 1.0e-13;

    double previous = 2.0;
    for (uint32_t rank : {1u, 2u, 4u, 6u}) {
        cfg.max_rank = rank;
        LowRankApprox approx;
        const Status status =
            low_rank_approximate(desc, data.data(), data.size(), cfg, &approx,
                                 nullptr);
        CHECK(status == Status::Ok || status == Status::RedErrorBudget);
        CHECK(approx.rank == rank);
        CHECK(approx.metrics.relative_frobenius <= previous + 1.0e-9);
        previous = approx.metrics.relative_frobenius;
    }

    LowRankConfig bad;
    bad.max_rank = 0;
    LowRankApprox unused;
    CHECK(low_rank_approximate(desc, data.data(), data.size(), bad, &unused,
                               nullptr) == Status::NoDataInvalidConfig);
    bad.max_rank = kHardMaxRank + 1u;
    CHECK(low_rank_approximate(desc, data.data(), data.size(), bad, &unused,
                               nullptr) == Status::NoDataInvalidConfig);
    bad.max_rank = 4;
    bad.error_budget = -0.1;
    CHECK(low_rank_approximate(desc, data.data(), data.size(), bad, &unused,
                               nullptr) == Status::NoDataInvalidConfig);
    bad.error_budget = 1.1;
    CHECK(low_rank_approximate(desc, data.data(), data.size(), bad, &unused,
                               nullptr) == Status::NoDataInvalidConfig);
    bad.error_budget = std::numeric_limits<double>::quiet_NaN();
    CHECK(low_rank_approximate(desc, data.data(), data.size(), bad, &unused,
                               nullptr) == Status::NoDataInvalidConfig);
    bad.error_budget = 0.1;
    bad.max_sweeps = 0;
    CHECK(low_rank_approximate(desc, data.data(), data.size(), bad, &unused,
                               nullptr) == Status::NoDataInvalidConfig);
    bad.max_sweeps = 201;
    CHECK(low_rank_approximate(desc, data.data(), data.size(), bad, &unused,
                               nullptr) == Status::NoDataInvalidConfig);
    bad.max_sweeps = 10;
    bad.jacobi_tolerance = 0.0;
    CHECK(low_rank_approximate(desc, data.data(), data.size(), bad, &unused,
                               nullptr) == Status::NoDataInvalidConfig);

    std::vector<float> nonfinite = data;
    nonfinite[0] = std::numeric_limits<float>::infinity();
    LowRankConfig ok;
    CHECK(low_rank_approximate(desc, nonfinite.data(), nonfinite.size(), ok,
                               &unused, nullptr) == Status::NoDataNonFinite);
    CHECK(low_rank_approximate(desc, data.data(), data.size() - 1u, ok,
                               &unused, nullptr) == Status::NoDataInvalidShape);

    // The Jacobi working dimension is bounded.
    const uint32_t big = kHardMaxRank + 1u;
    const std::vector<float> big_data(static_cast<size_t>(big) * big, 0.0f);
    CHECK(low_rank_approximate(make_desc(big, big), big_data.data(),
                               big_data.size(), ok, &unused,
                               nullptr) == Status::NoDataRankOutOfRange);
    CHECK(low_rank_approximate(
              TensorDesc{0xFFFFFFFFu, 0xFFFFFFFFu, DType::F32, true}, nullptr,
              0, ok, &unused, nullptr) == Status::NoDataShapeOverflow);

    // select_rank direct guards and behaviour.
    const std::vector<double> sv = {4.0, 3.0, 0.0};
    uint32_t rank = 0;
    double error = 0.0;
    CHECK(select_rank(sv, 0, 0.5, &rank, &error, nullptr) ==
          Status::NoDataRankOutOfRange);
    CHECK(select_rank(sv, 4, 0.5, &rank, &error, nullptr) ==
          Status::NoDataRankOutOfRange);
    CHECK(select_rank(sv, 3, -0.1, &rank, &error, nullptr) ==
          Status::NoDataInvalidConfig);
    CHECK(select_rank(sv, 3, 0.7, &rank, &error, nullptr) == Status::Ok);
    CHECK(rank == 1u);
    CHECK_NEAR(error, 0.6, 1.0e-12);
    CHECK(select_rank(sv, 3, 0.5, &rank, &error, nullptr) == Status::Ok);
    CHECK(rank == 2u);
    CHECK(select_rank(sv, 3, 0.0, &rank, &error, nullptr) == Status::Ok);
    CHECK(rank == 2u);
    CHECK_NEAR(error, 0.0, 1.0e-12);
    const std::vector<double> sv_red = {1.0, 1.0};
    CHECK(select_rank(sv_red, 1, 0.0, &rank, &error, nullptr) ==
          Status::RedErrorBudget);
    CHECK(rank == 1u);
    CHECK_NEAR(error, std::sqrt(0.5), 1.0e-12);
    const std::vector<double> sv_bad = {-1.0, 0.0};
    CHECK(select_rank(sv_bad, 1, 0.5, &rank, &error, nullptr) ==
          Status::NoDataInvalidConfig);
    const std::vector<double> sv_nonfinite = {
        std::numeric_limits<double>::infinity()};
    CHECK(select_rank(sv_nonfinite, 1, 0.5, &rank, &error, nullptr) ==
          Status::NoDataNonFinite);
}

// ---------------------------------------------------------------------------
// Comparison: direct quantization vs quantized factors
// ---------------------------------------------------------------------------

void test_comparison() {
    const uint32_t rows = 24;
    const uint32_t cols = 16;
    const TensorDesc desc = make_desc(rows, cols);
    const std::vector<float> data = structured_matrix(rows, cols);

    BlockQuantConfig baseline;
    baseline.bits = 8;
    baseline.scheme = QuantScheme::Symmetric;
    baseline.block_size = 16;
    LowRankConfig lr;
    lr.max_rank = 2;
    lr.error_budget = 1.0e-4;
    lr.max_sweeps = 50;
    lr.jacobi_tolerance = 1.0e-14;

    CodecComparison comparison;
    CHECK(compare_low_rank_plus_quant_vs_baseline(
              desc, data.data(), data.size(), baseline, lr, &comparison,
              nullptr) == Status::Ok);
    CHECK(comparison.status == Status::Ok);
    CHECK(comparison.low_rank.rank == 2u);
    CHECK(comparison.baseline_error.relative_frobenius > 0.0);
    CHECK(comparison.baseline_error.relative_frobenius < 0.02);
    CHECK(comparison.hybrid_error.relative_frobenius < 0.1);
    CHECK(comparison.hybrid_error.finite);
    CHECK(comparison.hybrid_memory.raw_bytes == data.size() * 4u);
    CHECK(comparison.hybrid_memory.compressed_bytes <
          comparison.baseline_memory.compressed_bytes);
    CHECK(comparison.hybrid_beats_baseline_memory);
    CHECK(comparison.hybrid_beats_baseline_error ==
          (comparison.hybrid_error.relative_frobenius <=
           comparison.baseline_error.relative_frobenius + 1.0e-12));
    CHECK(comparison.factor_u_quantized.desc.rows == rows);
    CHECK(comparison.factor_u_quantized.desc.cols == 2u);
    CHECK(comparison.factor_vt_quantized.desc.rows == 2u);
    CHECK(comparison.factor_vt_quantized.desc.cols == cols);

    Receipt receipt = build_comparison_receipt(desc, data.data(), data.size(),
                                               baseline, lr, comparison);
    CHECK(receipt.status == Status::Ok);
    CHECK(receipt.rank == 2u);
    CHECK(receipt.compressed_bytes == comparison.hybrid_memory.compressed_bytes);
    CHECK(receipt.control_compressed_bytes ==
          comparison.baseline_memory.compressed_bytes);
    CHECK_NEAR(receipt.control_relative_frobenius,
               comparison.baseline_error.relative_frobenius, 0.0);
    std::string error;
    CHECK(verify_receipt(receipt, &error));
    CHECK(error.empty());

    // A random matrix still produces a well-formed comparison.
    const std::vector<float> noisy = random_matrix(rows, cols, 7u);
    LowRankConfig noisy_lr = lr;
    noisy_lr.max_rank = 6;
    CodecComparison noisy_comparison;
    const Status noisy_status = compare_low_rank_plus_quant_vs_baseline(
        desc, noisy.data(), noisy.size(), baseline, noisy_lr,
        &noisy_comparison, nullptr);
    CHECK(noisy_status == Status::Ok || noisy_status == Status::RedErrorBudget);
    CHECK(std::isfinite(noisy_comparison.hybrid_error.relative_frobenius));
    CHECK(noisy_comparison.hybrid_memory.compressed_bytes > 0u);

    BlockQuantConfig invalid = baseline;
    invalid.bits = 5;
    CodecComparison rejected;
    CHECK(compare_low_rank_plus_quant_vs_baseline(
              desc, data.data(), data.size(), invalid, lr, &rejected,
              nullptr) == Status::NoDataInvalidConfig);
    CHECK(rejected.status == Status::NoDataInvalidConfig);
    CHECK(rejected.reason == "NODATA:invalid-config");
}

// ---------------------------------------------------------------------------
// Receipts and hashing
// ---------------------------------------------------------------------------

void test_receipts() {
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    const TensorDesc desc = make_desc(8, 6);
    const std::vector<float> data = random_matrix(8, 6, 0xFEEDu);
    CHECK(tensor_sha256(desc, data.data(), data.size()).size() == 64u);
    CHECK(tensor_sha256(desc, data.data(), data.size()) ==
          tensor_sha256(desc, data.data(), data.size()));
    std::vector<float> changed = data;
    changed[0] += 1.0f;
    CHECK(tensor_sha256(desc, changed.data(), changed.size()) !=
          tensor_sha256(desc, data.data(), data.size()));

    BlockQuantConfig cfg;
    cfg.bits = 8;
    cfg.scheme = QuantScheme::Asymmetric;
    cfg.block_size = 8;
    QuantizedTensor quantized;
    CHECK(quantize(desc, data.data(), data.size(), cfg, &quantized, nullptr) ==
          Status::Ok);
    std::vector<float> dequantized;
    CHECK(dequantize(quantized, &dequantized, nullptr) == Status::Ok);

    Receipt receipt = build_quant_receipt(desc, data.data(), data.size(), cfg,
                                          quantized, dequantized);
    CHECK(receipt.status == Status::Ok);
    CHECK(receipt.synthetic);
    CHECK(receipt.operation == "quantize-roundtrip");
    CHECK(receipt.reason == "OK");
    CHECK(receipt.compared == data.size());
    CHECK(receipt.receipt_sha256.size() == 64u);
    std::string error;
    CHECK(verify_receipt(receipt, &error));
    CHECK(error.empty());

    const std::string json = canonical_receipt_json(receipt);
    CHECK(json.find("\"synthetic\":true") != std::string::npos);
    CHECK(json.find("\"operation\":\"quantize-roundtrip\"") !=
          std::string::npos);
    CHECK(json.find("\"reason\":\"OK\"") != std::string::npos);
    CHECK(json.find("\"receipt_sha256\"") == std::string::npos);
    CHECK(canonical_receipt_json(receipt) == json);
    CHECK(compute_receipt_sha256(receipt) == receipt.receipt_sha256);

    Receipt tampered = receipt;
    tampered.relative_frobenius += 1.0;
    CHECK(!verify_receipt(tampered, &error));
    CHECK(!error.empty());
    tampered = receipt;
    tampered.reason = "NODATA:invalid-config";
    CHECK(!verify_receipt(tampered, &error));
    tampered = receipt;
    tampered.input_sha256[0] = tampered.input_sha256[0] == '0' ? '1' : '0';
    CHECK(!verify_receipt(tampered, &error));

    LowRankConfig lr;
    lr.max_rank = 4;
    lr.error_budget = 1.0e-4;
    LowRankApprox approx;
    const std::vector<float> structured = structured_matrix(8, 6);
    CHECK(low_rank_approximate(desc, structured.data(), structured.size(), lr,
                               &approx, nullptr) == Status::Ok);
    Receipt lr_receipt = build_low_rank_receipt(desc, structured.data(),
                                               structured.size(), lr, approx);
    CHECK(lr_receipt.status == Status::Ok);
    CHECK(lr_receipt.rank == approx.rank);
    CHECK(lr_receipt.operation == "low-rank-approx");
    CHECK(verify_receipt(lr_receipt, &error));

    // Deterministic receipt for repeated identical work.
    QuantizedTensor again;
    CHECK(quantize(desc, data.data(), data.size(), cfg, &again, nullptr) ==
          Status::Ok);
    std::vector<float> again_dequantized;
    CHECK(dequantize(again, &again_dequantized, nullptr) == Status::Ok);
    const Receipt again_receipt = build_quant_receipt(
        desc, data.data(), data.size(), cfg, again, again_dequantized);
    CHECK(again_receipt.receipt_sha256 == receipt.receipt_sha256);
}

// ---------------------------------------------------------------------------
// Determinism across the whole surface
// ---------------------------------------------------------------------------

void test_determinism() {
    const TensorDesc desc = make_desc(9, 7);
    const std::vector<float> data = random_matrix(9, 7, 42u);
    BlockQuantConfig cfg;
    cfg.bits = 4;
    cfg.scheme = QuantScheme::Asymmetric;
    cfg.block_size = 5;

    QuantizedTensor first;
    QuantizedTensor second;
    CHECK(quantize(desc, data.data(), data.size(), cfg, &first, nullptr) ==
          Status::Ok);
    CHECK(quantize(desc, data.data(), data.size(), cfg, &second, nullptr) ==
          Status::Ok);
    CHECK(first.scales == second.scales);
    CHECK(first.zeros == second.zeros);
    CHECK(first.packed == second.packed);
    std::vector<uint8_t> blob_first;
    std::vector<uint8_t> blob_second;
    CHECK(serialize_quantized(first, &blob_first, nullptr) == Status::Ok);
    CHECK(serialize_quantized(second, &blob_second, nullptr) == Status::Ok);
    CHECK(blob_first == blob_second);

    LowRankConfig lr;
    lr.max_rank = 5;
    lr.error_budget = 1.0e-3;
    LowRankApprox a;
    LowRankApprox b;
    const Status a_status =
        low_rank_approximate(desc, data.data(), data.size(), lr, &a, nullptr);
    const Status b_status =
        low_rank_approximate(desc, data.data(), data.size(), lr, &b, nullptr);
    CHECK(a_status == b_status);
    CHECK(a_status == Status::Ok || a_status == Status::RedErrorBudget);
    CHECK(a.rank == b.rank);
    CHECK(a.u == b.u);
    CHECK(a.vt == b.vt);
    CHECK(a.singular_values == b.singular_values);
    CHECK(a.sweeps_used == b.sweeps_used);
    CHECK(a.metrics.relative_frobenius == b.metrics.relative_frobenius);
}

} // namespace

int main() {
    test_descriptor_guards();
    test_quant_roundtrip_and_monotonic();
    test_quant_guards();
    test_serialization_and_tamper();
    test_low_rank_structured();
    test_low_rank_monotonic_and_guards();
    test_comparison();
    test_receipts();
    test_determinism();

    if (g_failures != 0) {
        std::fprintf(stderr, "%d weight_codec check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all weight_codec checks passed\n");
    return 0;
}
